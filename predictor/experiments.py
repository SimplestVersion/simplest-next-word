"""Experiment runners that produce all JSON exports for the episode and notebook."""

from __future__ import annotations

import numpy as np

from predictor.corpus import CorpusSplit, Story
from predictor.ngram import NgramTableModel
from predictor.neural import NeuralNextWordModel


def compute_context_miss_curve(
    train_stories: list[Story],
    test_stories: list[Story],
    max_order: int = 4,
) -> list[dict]:
    """Measure exact-match crash rate on raw words as context length grows 1 -> 4."""
    train_lists = [s.words for s in train_stories]
    test_lists = [s.words for s in test_stories]
    curve: list[dict] = []

    for order in range(1, max_order + 1):
        table = NgramTableModel.fit_word_stories(train_lists, order=order)
        total = 0
        misses = 0
        for words in test_lists:
            for i in range(order, len(words)):
                total += 1
                if tuple(words[i - order : i]) not in table.counts:
                    misses += 1
        curve.append(
            {
                "context_words": order,
                "unique_train_contexts": table.num_contexts,
                "single_continuation_contexts": table.single_continuation_contexts,
                "single_continuation_rate": table.single_continuation_contexts / max(table.num_contexts, 1),
                "test_windows": total,
                "test_hits": total - misses,
                "test_misses": misses,
                "miss_rate": misses / total,
            }
        )
    return curve


def detect_repeating_cycle(words: list[str]) -> list[str] | None:
    """Find the shortest repeating suffix cycle in a greedy generation sequence."""
    n = len(words)
    for period in range(1, n // 2 + 1):
        cycle = words[n - period :]
        if words[n - 2 * period : n - period] == cycle:
            return cycle
    return None


def run_v1_generation_demos(
    v1_raw: NgramTableModel,
    greedy_prompts: list[str],
    greedy_steps: int,
    sample_prompt: str,
    sample_steps: int,
    seed: int,
) -> dict:
    """Record v1's real greedy loops and sampled Sherlock gibberish."""
    greedy_runs = []
    for prompt in greedy_prompts:
        seq, crashed = v1_raw.generate([prompt], greedy_steps, greedy=True)
        greedy_runs.append(
            {
                "prompt": prompt,
                "generated": " ".join(seq),
                "words": seq,
                "crashed": crashed,
                "repeating_cycle": detect_repeating_cycle(seq),
            }
        )

    rng = np.random.default_rng(seed + 101)
    sampled_seq, sampled_crashed = v1_raw.generate([sample_prompt], sample_steps, greedy=False, rng=rng)
    return {
        "greedy_loops": greedy_runs,
        "sampled": {
            "prompt": sample_prompt,
            "steps": sample_steps,
            "crashed": sampled_crashed,
            "generated": " ".join(sampled_seq),
            "words": sampled_seq,
        },
    }


def measure_verbatim_copy_length(seq: list[str], train_joined: list[str]) -> tuple[int, int | None]:
    """Return `(longest_verbatim_prefix_words, matching_story_index_1based)`."""
    for length in range(len(seq), 3, -1):
        candidate = " ".join(seq[:length])
        for idx, text in enumerate(train_joined, start=1):
            if candidate in text:
                return length, idx
    return 0, None


def run_v2_verbatim_demos(
    v2_raw: NgramTableModel,
    train_stories: list[Story],
    prompts: list[str],
    steps: int,
    seed: int,
) -> list[dict]:
    """Measure how many consecutive words v2 copies word-for-word from Conan Doyle."""
    train_joined = [" ".join(s.words) for s in train_stories]
    story_titles = {s.index: s.title for s in train_stories}
    rng = np.random.default_rng(seed + 202)
    demos: list[dict] = []

    for prompt in prompts:
        prompt_words = prompt.split()
        greedy_seq, greedy_crashed = v2_raw.generate(prompt_words, steps, greedy=True)
        g_verbatim, g_story = measure_verbatim_copy_length(greedy_seq, train_joined)

        sample_seq, sample_crashed = v2_raw.generate(prompt_words, steps, greedy=False, rng=rng)
        s_verbatim, s_story = measure_verbatim_copy_length(sample_seq, train_joined)

        demos.append(
            {
                "prompt": prompt,
                "total_words_generated": len(greedy_seq),
                "greedy_verbatim_words": g_verbatim,
                "greedy_verbatim_ratio": g_verbatim / len(greedy_seq),
                "greedy_source_story": story_titles.get(g_story),
                "greedy_crashed": greedy_crashed,
                "greedy_preview": " ".join(greedy_seq[:36]),
                "greedy_full": " ".join(greedy_seq),
                "sampled_verbatim_words": s_verbatim,
                "sampled_verbatim_ratio": s_verbatim / len(sample_seq),
                "sampled_source_story": story_titles.get(s_story),
                "sampled_crashed": sample_crashed,
                "sampled_preview": " ".join(sample_seq[:36]),
            }
        )
    return demos


def run_unseen_prompt_showdown(
    corpus: CorpusSplit,
    v1_ids: NgramTableModel,
    v2_ids: NgramTableModel,
    v2_raw: NgramTableModel,
    v3_model: NeuralNextWordModel,
    prompts: list[str],
    top_k: int = 5,
) -> dict:
    """Compare v1, v2, and v3 on the exact same 10 unseen natural Sherlock prompts."""
    vocab = corpus.vocab
    rows: list[dict] = []
    v2_crashes = 0
    v3_crashes = 0

    for prompt in prompts:
        words = prompt.split()
        if len(words) != v3_model.context_window:
            raise ValueError(f"Prompt '{prompt}' must have {v3_model.context_window} words")
        if not all(w in vocab.stoi for w in words):
            missing = [w for w in words if w not in vocab.stoi]
            raise ValueError(f"Prompt '{prompt}' contains out-of-vocab words: {missing}")

        ids = vocab.encode(words)
        raw_matches = v2_raw.lookup(tuple(words))
        id_matches = v2_ids.lookup(tuple(ids))
        v2_match_count = int(sum(raw_matches.values())) if raw_matches else 0
        v2_id_match_count = int(sum(id_matches.values())) if id_matches else 0
        v2_crashed = v2_id_match_count == 0
        v2_crashes += int(v2_crashed)

        # v1 (only sees the single last word)
        v1_ranked = v1_ids.ranked_next((ids[-1],), top_k=top_k)
        v1_top5 = [
            {"word": vocab.itos[tok_id], "prob": round(float(prob), 5)}
            for tok_id, _, prob in v1_ranked
        ]

        # v3 (neural softmax over all V tokens)
        probs = v3_model.predict_probs(ids)
        all_idx = np.argsort(-probs)[:top_k]
        v3_top5_all = [
            {"word": vocab.itos[int(i)], "prob": round(float(probs[int(i)]), 5)}
            for i in all_idx
        ]

        # Also provide top-5 real known words (excluding <unk>) with BOTH raw softmax prob
        # and renormalized probability over known words, for transparent bar-chart plotting.
        probs_no_unk = probs.copy()
        probs_no_unk[vocab.unk_id] = -1.0
        known_mass = float(1.0 - probs[vocab.unk_id])
        word_idx = np.argsort(-probs_no_unk)[:top_k]
        v3_top5_words = [
            {
                "word": vocab.itos[int(i)],
                "prob": round(float(probs[int(i)]), 5),
                "prob_given_known": round(float(probs[int(i)] / max(known_mass, 1e-12)), 5),
            }
            for i in word_idx
        ]

        rows.append(
            {
                "prompt": prompt,
                "all_words_in_vocab": True,
                "v2_raw_match_count": v2_match_count,
                "v2_vocab_match_count": v2_id_match_count,
                "v2_crashed": v2_crashed,
                "v1_last_word": words[-1],
                "v1_top5": v1_top5,
                "v3_crashed": False,
                "v3_unk_prob": round(float(probs[vocab.unk_id]), 5),
                "v3_top5_all": v3_top5_all,
                "v3_top5_words": v3_top5_words,
            }
        )

    return {
        "num_prompts": len(prompts),
        "v2_crash_count": v2_crashes,
        "v2_crash_rate": v2_crashes / len(prompts),
        "v3_crash_count": v3_crashes,
        "v3_crash_rate": v3_crashes / len(prompts),
        "prompts": rows,
    }


def run_v3_long_passages(
    corpus: CorpusSplit,
    v3_model: NeuralNextWordModel,
    prompts: list[str],
    steps: int,
    temperature: float,
    seed: int,
) -> list[dict]:
    """Generate 40-word passages from v3 to expose its real remaining 4-word memory flaw."""
    vocab = corpus.vocab
    rng = np.random.default_rng(seed + 303)
    passages: list[dict] = []

    for prompt in prompts:
        ids = vocab.encode(prompt.split())
        sampled_ids = v3_model.generate(
            ids, steps, greedy=False, temperature=temperature, allow_unk=False, rng=rng
        )
        greedy_ids = v3_model.generate(ids, steps, greedy=True, allow_unk=False)
        passages.append(
            {
                "prompt": prompt,
                "temperature": temperature,
                "total_words": len(sampled_ids),
                "sampled": " ".join(vocab.decode(sampled_ids)),
                "greedy": " ".join(vocab.decode(greedy_ids)),
            }
        )
    return passages


def analyze_embeddings(
    corpus: CorpusSplit,
    v3_model: NeuralNextWordModel,
    probe_words: list[str],
    top_k: int = 5,
) -> dict:
    """Extract real nearest-neighbor pairs and a 2D PCA map from v3's embedding matrix."""
    vocab = corpus.vocab
    E = v3_model.E.astype(np.float64)
    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    En = E / norms

    probes = []
    for word in probe_words:
        if word not in vocab.stoi:
            continue
        wid = vocab.stoi[word]
        sims = En @ En[wid]
        sims[wid] = -2.0
        sims[vocab.unk_id] = -2.0
        top_idx = np.argsort(-sims)[:top_k]
        probes.append(
            {
                "word": word,
                "neighbors": [
                    {"word": vocab.itos[int(j)], "cosine": round(float(sims[int(j)]), 4)}
                    for j in top_idx
                ],
            }
        )

    # Global top closest pairs among the 500 most frequent real words (IDs 1..500)
    top_n = min(500, len(vocab) - 1)
    sub = En[1 : top_n + 1]
    sim_mat = sub @ sub.T
    iu, ju = np.triu_indices(top_n, k=1)
    pair_sims = sim_mat[iu, ju]
    best_order = np.argsort(-pair_sims)[:20]
    top_pairs = [
        {
            "word_a": vocab.itos[int(iu[k]) + 1],
            "word_b": vocab.itos[int(ju[k]) + 1],
            "cosine": round(float(pair_sims[k]), 4),
        }
        for k in best_order
    ]

    # 2D PCA projection of curated semantic clusters for plotting in notebook & Remotion
    clusters = {
        "numbers": ["two", "three", "four", "five", "few", "several"],
        "pronouns_people": ["he", "she", "holmes", "watson", "lestrade", "man", "woman"],
        "door_actions": ["opened", "closed", "walked", "stepped", "looked", "turned"],
        "colors_size": ["black", "white", "red", "small", "large", "long"],
    }
    map_words = []
    map_groups = []
    for group, wlist in clusters.items():
        for w in wlist:
            if w in vocab.stoi:
                map_words.append(w)
                map_groups.append(group)

    vec_ids = [vocab.stoi[w] for w in map_words]
    mat = En[vec_ids]
    centered = mat - mat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords_2d = centered @ vt[:2].T
    # Fix sign deterministically so PCA axes never flip across platforms
    for col in range(2):
        if coords_2d[0, col] < 0:
            coords_2d[:, col] *= -1.0

    pca_points = [
        {
            "word": w,
            "group": g,
            "x": round(float(coords_2d[i, 0]), 4),
            "y": round(float(coords_2d[i, 1]), 4),
        }
        for i, (w, g) in enumerate(zip(map_words, map_groups))
    ]

    return {
        "embed_dim": v3_model.embed_dim,
        "vocab_size": v3_model.vocab_size,
        "probes": probes,
        "top_pairs_in_top500": top_pairs,
        "pca_2d_map": pca_points,
    }
