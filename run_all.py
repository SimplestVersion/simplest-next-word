"""Run every experiment for `simplest-next-word` and save JSON results to `exports/`.

Usage:
    uv run run_all.py            # full reproducible run (~15-25s on CPU)
    uv run run_all.py --quick    # tiny 2-epoch smoke test into exports/quick/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

import config
from predictor.corpus import load_corpus_split
from predictor.experiments import (
    analyze_embeddings,
    compute_context_miss_curve,
    run_unseen_prompt_showdown,
    run_v1_generation_demos,
    run_v2_verbatim_demos,
    run_v3_long_passages,
)
from predictor.neural import train_neural_model
from predictor.ngram import (
    NgramTableModel,
    evaluate_interpolated_5gram_reference,
    evaluate_ngram_ids,
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_pipeline(*, quick: bool = False, output_dir: Path | None = None) -> dict:
    t_total = time.perf_counter()
    out_dir = output_dir or (config.EXPORTS_DIR / "quick" if quick else config.EXPORTS_DIR)
    epochs = 2 if quick else config.EPOCHS

    print("1/5 Loading & splitting Sherlock Holmes (Stories 1-10 train, 11-12 held-out test)...")
    corpus = load_corpus_split(
        config.DATA_FILE,
        train_story_count=config.TRAIN_STORY_COUNT,
        vocab_size=config.VOCAB_SIZE,
        context_window=config.CONTEXT_WINDOW,
        unk_token=config.UNK_TOKEN,
    )

    train_words = [w for s in corpus.train_stories for w in s.words]
    test_words = [w for s in corpus.test_stories for w in s.words]
    train_known = sum(1 for w in train_words if w in corpus.vocab.stoi)
    test_known = sum(1 for w in test_words if w in corpus.vocab.stoi)

    miss_curve = compute_context_miss_curve(
        corpus.train_stories, corpus.test_stories, max_order=config.CONTEXT_WINDOW
    )

    corpus_stats = {
        "source": "The Adventures of Sherlock Holmes by Arthur Conan Doyle (Project Gutenberg #1661)",
        "seed": config.SEED,
        "train_story_count": len(corpus.train_stories),
        "test_story_count": len(corpus.test_stories),
        "train_stories": [{"index": s.index, "title": s.title, "words": len(s.words)} for s in corpus.train_stories],
        "test_stories": [{"index": s.index, "title": s.title, "words": len(s.words)} for s in corpus.test_stories],
        "train_total_words": len(train_words),
        "train_unique_words": len(set(train_words)),
        "test_total_words": len(test_words),
        "test_unique_words": len(set(test_words)),
        "vocab_size": len(corpus.vocab),
        "vocab_known_words": len(corpus.vocab) - 1,
        "train_vocab_coverage": train_known / len(train_words),
        "test_vocab_coverage": test_known / len(test_words),
        "context_window": config.CONTEXT_WINDOW,
        "train_windows": int(len(corpus.train_x)),
        "test_windows": int(len(corpus.test_x)),
        "possible_4word_contexts_in_vocab": int(len(corpus.vocab) ** config.CONTEXT_WINDOW),
        "raw_word_miss_curve": miss_curve,
    }
    write_json(out_dir / "corpus_stats.json", corpus_stats)

    print("2/5 Building & evaluating v1 (Goldfish, 1-word) and v2 (Parrot, 4-word)...")
    v1_raw = NgramTableModel.fit_word_stories([s.words for s in corpus.train_stories], order=1)
    v2_raw = NgramTableModel.fit_word_stories([s.words for s in corpus.train_stories], order=config.CONTEXT_WINDOW)

    v1_ids = NgramTableModel.fit_ids(corpus.train_x, corpus.train_y, order=1, vocab_size=len(corpus.vocab))
    v2_ids = NgramTableModel.fit_ids(
        corpus.train_x, corpus.train_y, order=config.CONTEXT_WINDOW, vocab_size=len(corpus.vocab)
    )

    v1_eval = evaluate_ngram_ids(v1_ids, corpus.test_x, corpus.test_y, laplace_alpha=config.LAPLACE_ALPHA)
    v2_eval = evaluate_ngram_ids(v2_ids, corpus.test_x, corpus.test_y, laplace_alpha=config.LAPLACE_ALPHA)
    backoff_ref = evaluate_interpolated_5gram_reference(
        corpus.train_x, corpus.train_y, corpus.test_x, corpus.test_y, vocab_size=len(corpus.vocab)
    )

    print(
        f"    v1 Goldfish: vocab miss={v1_eval['context_miss_rate']:.2%}, raw miss={miss_curve[0]['miss_rate']:.2%}, "
        f"Laplace PPL={v1_eval['laplace_perplexity']:.2f}, top1={v1_eval['top1_accuracy']:.2%}"
    )
    print(
        f"    v2 Parrot:   vocab miss={v2_eval['context_miss_rate']:.2%}, raw miss={miss_curve[-1]['miss_rate']:.2%}, "
        f"Laplace PPL={v2_eval['laplace_perplexity']:.2f}, top1={v2_eval['top1_accuracy']:.2%}"
    )

    print(f"3/5 Training v3 (Probability Machine, pure NumPy Bengio MLP, {epochs} epochs)...")
    v3_model, v3_history, v3_train_seconds = train_neural_model(
        corpus.train_x,
        corpus.train_y,
        corpus.test_x,
        corpus.test_y,
        vocab_size=len(corpus.vocab),
        context_window=config.CONTEXT_WINDOW,
        embed_dim=config.EMBED_DIM,
        hidden_dim=config.HIDDEN_DIM,
        epochs=epochs,
        batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        min_learning_rate=config.MIN_LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        seed=config.SEED,
    )
    v3_eval = v3_model.evaluate(corpus.test_x, corpus.test_y)
    print(
        f"    v3 Neural:   miss=0.00%, PPL={v3_eval['perplexity']:.2f}, "
        f"top1={v3_eval['top1_accuracy']:.2%}, top5={v3_eval['top5_accuracy']:.2%} "
        f"({v3_train_seconds:.2f}s)"
    )

    print("4/5 Running generation demos, unseen-prompt showdown, and embedding probes...")
    v1_demos = run_v1_generation_demos(
        v1_raw,
        greedy_prompts=config.V1_GREEDY_PROMPTS,
        greedy_steps=config.V1_GREEDY_STEPS,
        sample_prompt=config.V1_SAMPLE_PROMPT,
        sample_steps=config.V1_SAMPLE_STEPS,
        seed=config.SEED,
    )
    v2_demos = run_v2_verbatim_demos(
        v2_raw,
        train_stories=corpus.train_stories,
        prompts=config.V2_TRAINING_PROMPTS,
        steps=config.V2_COPY_STEPS,
        seed=config.SEED,
    )
    unseen_showdown = run_unseen_prompt_showdown(
        corpus,
        v1_ids=v1_ids,
        v2_ids=v2_ids,
        v2_raw=v2_raw,
        v3_model=v3_model,
        prompts=config.UNSEEN_PROMPTS,
    )
    v3_passages = run_v3_long_passages(
        corpus,
        v3_model=v3_model,
        prompts=config.V3_LONG_PROMPTS,
        steps=config.V3_LONG_STEPS,
        temperature=config.V3_TEMPERATURE,
        seed=config.SEED,
    )
    embeddings = analyze_embeddings(corpus, v3_model, probe_words=config.EMBEDDING_PROBES)

    total_seconds = time.perf_counter() - t_total

    scoreboard = {
        "settings": {
            "seed": config.SEED,
            "vocab_size": len(corpus.vocab),
            "context_window": config.CONTEXT_WINDOW,
            "laplace_alpha": config.LAPLACE_ALPHA,
            "embed_dim": config.EMBED_DIM,
            "hidden_dim": config.HIDDEN_DIM,
            "epochs": epochs,
            "batch_size": config.BATCH_SIZE,
            "learning_rate": config.LEARNING_RATE,
            "min_learning_rate": config.MIN_LEARNING_RATE,
            "weight_decay": config.WEIGHT_DECAY,
            "quick": quick,
        },
        "eval_split": {
            "train_windows": int(len(corpus.train_x)),
            "test_windows": int(len(corpus.test_x)),
            "non_unk_test_windows": int(np.sum(corpus.test_y != 0)),
        },
        "v1_goldfish": {
            **v1_eval,
            "raw_word_context_miss_rate": miss_curve[0]["miss_rate"],
            "raw_word_unique_contexts": miss_curve[0]["unique_train_contexts"],
        },
        "v2_parrot": {
            **v2_eval,
            "raw_word_context_miss_rate": miss_curve[-1]["miss_rate"],
            "raw_word_unique_contexts": miss_curve[-1]["unique_train_contexts"],
            "raw_word_single_continuation_contexts": miss_curve[-1]["single_continuation_contexts"],
            "raw_word_single_continuation_rate": miss_curve[-1]["single_continuation_rate"],
        },
        "v3_neural": {
            **v3_eval,
            "num_parameters": v3_model.num_parameters,
            "train_seconds": round(v3_train_seconds, 2),
            "training_history": v3_history,
        },
        "reference_interpolated_5gram": backoff_ref,
        "unseen_prompt_summary": {
            "num_prompts": unseen_showdown["num_prompts"],
            "v2_crash_count": unseen_showdown["v2_crash_count"],
            "v3_crash_count": unseen_showdown["v3_crash_count"],
        },
        "total_runtime_seconds": round(total_seconds, 2),
    }

    samples = {
        "seed": config.SEED,
        "v1_goldfish": v1_demos,
        "v2_parrot_verbatim": v2_demos,
        "v3_neural_long_passages": v3_passages,
    }

    print(f"5/5 Saving JSON exports to {out_dir}...")
    write_json(out_dir / "scoreboard.json", scoreboard)
    write_json(out_dir / "samples.json", samples)
    write_json(out_dir / "unseen_prompts.json", unseen_showdown)
    write_json(out_dir / "embeddings.json", embeddings)

    print(f"Done in {total_seconds:.2f}s!")
    return {
        "corpus_stats": corpus_stats,
        "scoreboard": scoreboard,
        "samples": samples,
        "unseen_prompts": unseen_showdown,
        "embeddings": embeddings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all simplest-next-word experiments.")
    parser.add_argument("--quick", action="store_true", help="Fast 2-epoch smoke test into exports/quick/")
    args = parser.parse_args()
    run_pipeline(quick=args.quick)


if __name__ == "__main__":
    main()
