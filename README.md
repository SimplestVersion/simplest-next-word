# simplest-next-word

Companion repo for the **Simplest Version** episode **"How Autocomplete Turns Into ChatGPT"**.

People hear *"ChatGPT is just fancy autocomplete predicting the next word."* So why doesn't it get stuck in loops like a phone keyboard, and how can it answer a prompt it has literally never seen before?

We build three real next-word predictors from scratch in pure Python + NumPy on *The Adventures of Sherlock Holmes* (Stories 1–10 train, Stories 11–12 held-out test — zero leakage):

1. **v1 — The Goldfish** (`predictor/ngram.py`, `order=1`): 1-word exact lookup table. Greedy decoding falls into an infinite `"the door and the door and..."` loop from almost any starting word; sampling produces 2-word Sherlock word salad.
2. **v2 — The Parrot** (`predictor/ngram.py`, `order=4`): 4-word exact lookup table. **98.4%** of memorized 4-word windows have only one continuation — so on seen prompts it copies Conan Doyle word-for-word (124/124 words verbatim!), while on the two unseen Sherlock stories it **crashes (0 matches) on 95.6%** of real 4-word windows (and **10/10** on natural unseen prompts).
3. **v3 — The Probability Machine** (`predictor/neural.py`): A tiny Bengio-2003-style neural next-word predictor (**338,512 trainable weights**, pure NumPy + Adam, ~29s on CPU). Same 4-word window, **0% crash rate** on held-out stories and **0/10** crashes on the unseen prompts, **84.3 perplexity** (vs 304.2 for v1 Laplace, 1,958.9 for v2 Laplace, and 123.2 for an interpolated 5-gram baseline) — because it automatically learns word embeddings (`two ↔ three ↔ four`, `he ↔ she`, `opened ↔ closed`). Then we generate 40-word passages to expose v3's real remaining flaw: with a 4-word window, it still forgets the plot two sentences later.

## Repo Layout

```
config.py                 all tweakable settings in one place (# TRY THIS)
run_all.py                reproduces every number and writes exports/*.json
notebook.py               interactive marimo notebook (reads saved exports/)
data/pg1661.txt           The Adventures of Sherlock Holmes (Project Gutenberg #1661)
predictor/
  corpus.py               strips Gutenberg boilerplate, splits 10 train / 2 test stories
  ngram.py                v1 (1-word Goldfish), v2 (4-word Parrot), interpolated reference
  neural.py               v3 (Bengio-style neural predictor in pure NumPy)
  experiments.py          miss curves, verbatim copy check, unseen prompts, embeddings
exports/                  saved JSON traces from the episode run
tests/test_predictor.py   data-leakage, prompt-integrity, gradient, and determinism tests
```

## Quick Start

Requires [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12+. No GPU or PyTorch needed — pure NumPy only.

Open the interactive notebook (loads immediately from saved `exports/` without retraining):

```bash
uv run marimo edit notebook.py
```

Reproduce every number from scratch (~25–35 seconds on CPU):

```bash
uv run run_all.py
```

Run a fast 2-epoch smoke test into `exports/quick/`:

```bash
uv run run_all.py --quick
```

Run the test suite and notebook lint check:

```bash
uv run pytest
uv run marimo check notebook.py
```

## Things to Try (`config.py`)

Every knob lives in `config.py` with `# TRY THIS` comments:

- **`CONTEXT_WINDOW`** (default `4`): Drop it to `2` or `3` and watch v2's raw crash rate drop from **95.6%** to **80.1%** (3-word) or **40.5%** (2-word), while its verbatim copy runs shorten.
- **`TRAIN_STORY_COUNT`** (default `10`): Train on only the first `4` stories and watch v2's crash rate climb even higher while v3 still generalizes across unseen prompts.
- **`EPOCHS`** (default `6`): Raise to `12` to watch training perplexity keep dropping while held-out test perplexity starts creeping back up (overfitting!).
- **`EMBED_DIM`** / **`HIDDEN_DIM`** (defaults `32` / `128`): Shrink to `8` / `32` to see how a smaller bottleneck affects nearest-neighbor word clusters and perplexity.
- **`UNSEEN_PROMPTS`**: Add your own 4-word Sherlock-style prompt (using words from the top-1,999 vocabulary) and watch v2 crash while v3 ranks the next word.

## Data Attribution & License

- Corpus: *The Adventures of Sherlock Holmes* by Arthur Conan Doyle, public domain via [Project Gutenberg (eBook #1661)](https://www.gutenberg.org/ebooks/1661). Project Gutenberg's legal header and footer are stripped before tokenization.
- Code: MIT License (see `LICENSE`).
