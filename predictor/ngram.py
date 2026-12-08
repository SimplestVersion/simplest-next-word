"""Exact lookup-table next-word predictors: v1 ("The Goldfish") and v2 ("The Parrot").

Both models do the simplest imaginable thing: memorize a table of counts.
- v1 ("The Goldfish", order=1 / bigram table): looks ONLY at the previous 1 word.
- v2 ("The Parrot", order=4 / 5-gram table): looks at the previous 4 exact words.

Neither model learns what words mean. If a context is in the table, it counts
what followed it in training; if a context is NOT in the table, an exact lookup
returns 0 matches (a crash!).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class NgramTableModel:
    """Exact n-gram lookup table over integer token IDs (or raw string tokens)."""

    order: int
    vocab_size: int | None
    counts: dict[tuple, Counter]
    totals: dict[tuple, int]

    @classmethod
    def fit_ids(
        cls,
        x_train: np.ndarray,
        y_train: np.ndarray,
        order: int,
        vocab_size: int,
    ) -> "NgramTableModel":
        """Build an exact lookup table using the last `order` context tokens."""
        counts: dict[tuple[int, ...], Counter] = defaultdict(Counter)
        for row, target in zip(x_train, y_train):
            ctx = tuple(int(v) for v in row[-order:])
            counts[ctx][int(target)] += 1
        totals = {ctx: sum(c.values()) for ctx, c in counts.items()}
        return cls(order=order, vocab_size=vocab_size, counts=dict(counts), totals=totals)

    @classmethod
    def fit_word_stories(cls, stories_words: list[list[str]], order: int) -> "NgramTableModel":
        """Build an exact lookup table directly on raw (un-bucketed) word strings."""
        counts: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        for words in stories_words:
            for i in range(order, len(words)):
                ctx = tuple(words[i - order : i])
                counts[ctx][words[i]] += 1
        totals = {ctx: sum(c.values()) for ctx, c in counts.items()}
        return cls(order=order, vocab_size=None, counts=dict(counts), totals=totals)

    @property
    def num_contexts(self) -> int:
        return len(self.counts)

    @property
    def num_entries(self) -> int:
        return sum(len(c) for c in self.counts.values())

    @property
    def single_continuation_contexts(self) -> int:
        """How many memorized contexts only EVER had 1 unique next word."""
        return sum(1 for c in self.counts.values() if len(c) == 1)

    def lookup(self, context: tuple) -> Counter | None:
        """Return exact next-token counts for `context`, or None on a crash (0 matches)."""
        key = tuple(context[-self.order :])
        return self.counts.get(key)

    def ranked_next(self, context: tuple, top_k: int = 5) -> list[tuple]:
        """Return deterministic top-k `(token, count, raw_prob)` sorted by (-count, token)."""
        counter = self.lookup(context)
        if not counter:
            return []
        total = self.totals[tuple(context[-self.order :])]
        ordered = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [(tok, cnt, cnt / total) for tok, cnt in ordered]

    def greedy_next(self, context: tuple):
        """Return the single most frequent next token, or None on a crash."""
        ranked = self.ranked_next(context, top_k=1)
        return ranked[0][0] if ranked else None

    def sample_next(self, context: tuple, rng: np.random.Generator):
        """Sample a next token proportional to observed training counts, or None on a crash."""
        counter = self.lookup(context)
        if not counter:
            return None
        items = sorted(counter.items(), key=lambda kv: kv[0])
        tokens = [k for k, _ in items]
        weights = np.array([v for _, v in items], dtype=np.float64)
        probs = weights / weights.sum()
        choice = int(rng.choice(len(tokens), p=probs))
        return tokens[choice]

    def generate(
        self,
        prompt: list,
        steps: int,
        *,
        greedy: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[list, bool]:
        """Generate up to `steps` tokens. Returns `(tokens, crashed)`."""
        seq = list(prompt)
        if len(seq) < self.order:
            raise ValueError(f"Prompt length {len(seq)} < model order {self.order}")
        for _ in range(steps):
            ctx = tuple(seq[-self.order :])
            nxt = self.greedy_next(ctx) if greedy else self.sample_next(ctx, rng)
            if nxt is None:
                return seq, True
            seq.append(nxt)
        return seq, False


def evaluate_ngram_ids(
    model: NgramTableModel,
    x_test: np.ndarray,
    y_test: np.ndarray,
    laplace_alpha: float = 1.0,
) -> dict:
    """Evaluate an n-gram lookup table on held-out windows over the shared vocabulary.

    Reports BOTH:
    - Raw exact lookup: context crash rate, transition miss rate, and raw top-1/top-5
      accuracy (where a 0-match crash counts as wrong). Raw perplexity is infinite
      whenever any held-out transition has count 0.
    - Laplace (add-alpha) smoothed perplexity: finite reference perplexity over the
      exact same vocabulary so we can compare directly against v3.
    """
    if model.vocab_size is None:
        raise ValueError("evaluate_ngram_ids requires a vocabulary-indexed NgramTableModel")

    v = model.vocab_size
    n = len(x_test)
    context_misses = 0
    transition_misses = 0
    top1_hits = 0
    top5_hits = 0
    nll_laplace = 0.0

    non_unk_total = 0
    non_unk_top1 = 0
    non_unk_top5 = 0
    non_unk_nll_laplace = 0.0

    for row, target_raw in zip(x_test, y_test):
        target = int(target_raw)
        ctx = tuple(int(val) for val in row[-model.order :])
        counter = model.counts.get(ctx)
        if counter is None:
            context_misses += 1
            transition_misses += 1
            prob_laplace = laplace_alpha / (laplace_alpha * v)
            hit1 = False
            hit5 = False
        else:
            count = counter.get(target, 0)
            if count == 0:
                transition_misses += 1
            prob_laplace = (count + laplace_alpha) / (model.totals[ctx] + laplace_alpha * v)
            ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
            top5 = [tok for tok, _ in ranked[:5]]
            hit1 = top5[0] == target
            hit5 = target in top5

        nll = float(-np.log(prob_laplace))
        nll_laplace += nll
        top1_hits += int(hit1)
        top5_hits += int(hit5)

        if target != 0:
            non_unk_total += 1
            non_unk_nll_laplace += nll
            non_unk_top1 += int(hit1)
            non_unk_top5 += int(hit5)

    return {
        "order": model.order,
        "num_examples": n,
        "num_contexts_memorized": model.num_contexts,
        "num_table_entries": model.num_entries,
        "single_continuation_contexts": model.single_continuation_contexts,
        "single_continuation_rate": model.single_continuation_contexts / max(model.num_contexts, 1),
        "context_miss_count": context_misses,
        "context_miss_rate": context_misses / n,
        "transition_miss_count": transition_misses,
        "transition_miss_rate": transition_misses / n,
        "raw_perplexity_is_infinite": transition_misses > 0,
        "laplace_alpha": laplace_alpha,
        "laplace_perplexity": float(np.exp(nll_laplace / n)),
        "top1_accuracy": top1_hits / n,
        "top5_accuracy": top5_hits / n,
        "non_unk_examples": non_unk_total,
        "non_unk_laplace_perplexity": float(np.exp(non_unk_nll_laplace / non_unk_total)),
        "non_unk_top1_accuracy": non_unk_top1 / non_unk_total,
        "non_unk_top5_accuracy": non_unk_top5 / non_unk_total,
    }


def evaluate_interpolated_5gram_reference(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    vocab_size: int,
    weights: tuple[float, float, float, float, float] = (0.10, 0.35, 0.35, 0.15, 0.05),
) -> dict:
    """Reference baseline: linear interpolation of 1-gram through 5-gram tables.

    Included purely for scientific honesty — so we can check whether v3's neural
    generalization still beats a multi-order backoff/interpolated n-gram table,
    not just an unsmoothed lookup table.
    """
    unigram = Counter(int(y) for y in y_train)
    unigram_total = sum(unigram.values())
    tables = [
        NgramTableModel.fit_ids(x_train, y_train, order=k, vocab_size=vocab_size)
        for k in (1, 2, 3, 4)
    ]

    n = len(x_test)
    nll_sum = 0.0
    non_unk_nll = 0.0
    non_unk_total = 0

    for row, target_raw in zip(x_test, y_test):
        target = int(target_raw)
        prob = weights[0] * (unigram.get(target, 0) + 1.0) / (unigram_total + vocab_size)
        for w, table in zip(weights[1:], tables):
            ctx = tuple(int(v) for v in row[-table.order :])
            counter = table.counts.get(ctx)
            if counter is not None:
                prob += w * (counter.get(target, 0) / table.totals[ctx])
            else:
                prob += w * (1.0 / vocab_size)
        nll = float(-np.log(max(prob, 1e-12)))
        nll_sum += nll
        if target != 0:
            non_unk_total += 1
            non_unk_nll += nll

    return {
        "weights": list(weights),
        "perplexity": float(np.exp(nll_sum / n)),
        "non_unk_perplexity": float(np.exp(non_unk_nll / non_unk_total)),
    }
