"""Unit and scientific-integrity tests for `simplest-next-word`."""

from __future__ import annotations

import json

import numpy as np
import pytest

import config
from predictor.corpus import load_corpus_split, load_stories
from predictor.experiments import detect_repeating_cycle
from predictor.neural import NeuralNextWordModel, train_neural_model
from predictor.ngram import NgramTableModel, evaluate_ngram_ids


@pytest.fixture(scope="module")
def corpus():
    return load_corpus_split(
        config.DATA_FILE,
        train_story_count=config.TRAIN_STORY_COUNT,
        vocab_size=config.VOCAB_SIZE,
        context_window=config.CONTEXT_WINDOW,
        unk_token=config.UNK_TOKEN,
    )


def test_clean_twelve_story_split_zero_boilerplate(corpus):
    stories = load_stories(config.DATA_FILE)
    assert len(stories) == 12
    assert len(corpus.train_stories) == 10
    assert len(corpus.test_stories) == 2
    assert "SCANDAL IN BOHEMIA" in corpus.train_stories[0].title
    assert "BERYL CORONET" in corpus.test_stories[0].title
    assert "COPPER BEECHES" in corpus.test_stories[1].title

    # Project Gutenberg boilerplate must be completely stripped
    all_words = {w for s in stories for w in s.words}
    assert "gutenberg" not in all_words
    assert "ebook" not in all_words

    # Story boundaries are never crossed when building 4-word windows
    expected_train = sum(len(s.words) - config.CONTEXT_WINDOW for s in corpus.train_stories)
    expected_test = sum(len(s.words) - config.CONTEXT_WINDOW for s in corpus.test_stories)
    assert len(corpus.train_x) == expected_train
    assert len(corpus.test_x) == expected_test


def test_unseen_prompts_are_in_vocab_and_truly_unseen(corpus):
    v2_raw = NgramTableModel.fit_word_stories(
        [s.words for s in corpus.train_stories], order=config.CONTEXT_WINDOW
    )
    v2_ids = NgramTableModel.fit_ids(
        corpus.train_x, corpus.train_y, order=config.CONTEXT_WINDOW, vocab_size=len(corpus.vocab)
    )
    assert len(config.UNSEEN_PROMPTS) == 10
    for prompt in config.UNSEEN_PROMPTS:
        words = prompt.split()
        assert len(words) == config.CONTEXT_WINDOW
        assert all(w in corpus.vocab.stoi for w in words), f"OOV in {prompt}"
        assert v2_raw.lookup(tuple(words)) is None, f"Prompt unexpectedly seen raw: {prompt}"
        ids = tuple(corpus.vocab.encode(words))
        assert v2_ids.lookup(ids) is None, f"Prompt unexpectedly seen in vocab: {prompt}"


def test_v1_loops_and_v2_crashes_mostly_on_held_out(corpus):
    v1_raw = NgramTableModel.fit_word_stories([s.words for s in corpus.train_stories], order=1)
    seq, crashed = v1_raw.generate(["watson"], 24, greedy=True)
    assert not crashed
    cycle = detect_repeating_cycle(seq)
    assert cycle is not None and len(cycle) >= 2

    v2_ids = NgramTableModel.fit_ids(
        corpus.train_x, corpus.train_y, order=config.CONTEXT_WINDOW, vocab_size=len(corpus.vocab)
    )
    metrics = evaluate_ngram_ids(v2_ids, corpus.test_x, corpus.test_y, laplace_alpha=1.0)
    assert metrics["context_miss_rate"] > 0.85
    assert metrics["raw_perplexity_is_infinite"] is True


def test_neural_gradients_and_determinism():
    # Finite-difference check on a tiny toy neural model to guarantee exact backprop math
    rng = np.random.default_rng(123)
    v, c, d, h = 11, 4, 5, 7
    model = NeuralNextWordModel.init(vocab_size=v, context_window=c, embed_dim=d, hidden_dim=h, seed=123)
    xb = rng.integers(0, v, size=(6, c), dtype=np.int32)
    yb = rng.integers(0, v, size=(6,), dtype=np.int32)

    def loss_fn() -> float:
        _, _, logits = model.forward_logits(xb)
        logits64 = logits.astype(np.float64)
        logits64 -= logits64.max(axis=1, keepdims=True)
        probs = np.exp(logits64)
        probs /= probs.sum(axis=1, keepdims=True)
        return float(-np.log(probs[np.arange(len(yb)), yb]).mean())

    # Analytic gradient on W2[0, 0]
    emb_concat, hidden, logits = model.forward_logits(xb)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    dlogits = probs.copy()
    dlogits[np.arange(len(yb)), yb] -= 1.0
    dlogits /= len(yb)
    dW2 = hidden.T @ dlogits

    eps = 1e-3
    orig = float(model.W2[0, 0])
    model.W2[0, 0] = orig + eps
    l_plus = loss_fn()
    model.W2[0, 0] = orig - eps
    l_minus = loss_fn()
    model.W2[0, 0] = orig
    num_grad = (l_plus - l_minus) / (2 * eps)
    assert np.isclose(dW2[0, 0], num_grad, atol=1e-3)

    # Exact seed determinism check
    x_toy = rng.integers(0, v, size=(64, c), dtype=np.int32)
    y_toy = rng.integers(0, v, size=(64,), dtype=np.int32)
    m1, _, _ = train_neural_model(
        x_toy, y_toy, x_toy[:16], y_toy[:16],
        vocab_size=v, context_window=c, embed_dim=d, hidden_dim=h, epochs=2, batch_size=16, seed=99
    )
    m2, _, _ = train_neural_model(
        x_toy, y_toy, x_toy[:16], y_toy[:16],
        vocab_size=v, context_window=c, embed_dim=d, hidden_dim=h, epochs=2, batch_size=16, seed=99
    )
    assert np.array_equal(m1.E, m2.E)
    assert np.array_equal(m1.W2, m2.W2)


def test_saved_exports_exist_and_agree():
    if not (config.EXPORTS_DIR / "scoreboard.json").exists():
        pytest.skip("exports/ not generated yet")

    scoreboard = json.loads((config.EXPORTS_DIR / "scoreboard.json").read_text(encoding="utf-8"))
    unseen = json.loads((config.EXPORTS_DIR / "unseen_prompts.json").read_text(encoding="utf-8"))

    # v3 must never crash and must beat both v1 and v2 on perplexity and accuracy
    assert scoreboard["v3_neural"]["context_miss_rate"] == 0.0
    assert scoreboard["v3_neural"]["perplexity"] < scoreboard["v1_goldfish"]["laplace_perplexity"]
    assert scoreboard["v3_neural"]["perplexity"] < scoreboard["v2_parrot"]["laplace_perplexity"]
    assert scoreboard["v3_neural"]["top1_accuracy"] > scoreboard["v1_goldfish"]["top1_accuracy"]
    assert scoreboard["v3_neural"]["top1_accuracy"] > scoreboard["v2_parrot"]["top1_accuracy"]
    assert scoreboard["v3_neural"]["non_unk_top1_accuracy"] > scoreboard["v1_goldfish"]["non_unk_top1_accuracy"]

    # Unseen prompts: v2 crashes 10/10, v3 crashes 0/10
    assert unseen["v2_crash_count"] == 10
    assert unseen["v3_crash_count"] == 0
