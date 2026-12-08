import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="Simplest Next-Word Predictor: How Autocomplete Turns Into ChatGPT",
)

with app.setup:
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt

    import config


@app.function
def load_export(name: str) -> dict | None:
    """Load one saved JSON export from `exports/` (written by `uv run run_all.py`)."""
    path: Path = config.EXPORTS_DIR / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@app.function
def missing_callout(name: str) -> mo.Html:
    return mo.callout(
        mo.md(f"`exports/{name}.json` not found. Run `uv run run_all.py` first."),
        kind="warn",
    )


@app.cell
def _():
    mo.md(r"""
    # How Autocomplete Turns Into ChatGPT
    ### Companion notebook for **Simplest Version** (`simplest-next-word`)

    People often hear *"ChatGPT is just fancy autocomplete predicting the next word."*
    So why doesn't it get stuck in loops like a phone keyboard, and how can it answer a prompt
    it has literally never seen before?

    In this notebook we walk through three real next-word predictors built from scratch in pure
    Python + NumPy and trained on *The Adventures of Sherlock Holmes* (Stories 1–10 train,
    Stories 11–12 held-out test — zero leakage):

    1. **v1 — The Goldfish** (1-word exact lookup / bigram table)
    2. **v2 — The Parrot** (4-word exact lookup / 5-gram table)
    3. **v3 — The Probability Machine** (tiny Bengio-2003 neural network with word embeddings)

    Everything below loads directly from the saved JSON files in `exports/`, so you can explore
    immediately without waiting for training. Want to tweak the knobs? Edit `config.py` and re-run
    `uv run run_all.py`.
    """)


@app.cell
def _():
    corpus_stats = load_export("corpus_stats")
    scoreboard = load_export("scoreboard")
    samples = load_export("samples")
    unseen = load_export("unseen_prompts")
    embeddings = load_export("embeddings")
    return corpus_stats, embeddings, samples, scoreboard, unseen


@app.cell
def _(corpus_stats):
    if corpus_stats is None:
        mo.stop(True, missing_callout("corpus_stats"))

    mo.md(
        f"""
    ## 1. The Dataset: Sherlock Holmes (Zero-Leakage Story Split)

    - **Training set:** First **{corpus_stats["train_story_count"]} stories** —
      **{corpus_stats["train_total_words"]:,} words** ({corpus_stats["train_unique_words"]:,} unique words,
      {corpus_stats["train_windows"]:,} four-word windows).
    - **Held-out test set:** Last **{corpus_stats["test_story_count"]} unseen stories**
      (*The Adventure of the Beryl Coronet* & *The Adventure of the Copper Beeches*) —
      **{corpus_stats["test_total_words"]:,} words** ({corpus_stats["test_windows"]:,} four-word windows).
    - **Shared vocabulary:** Top **{corpus_stats["vocab_known_words"]:,}** training words + `<unk>`
      (**{corpus_stats["vocab_size"]:,} tokens**, covering {corpus_stats["train_vocab_coverage"]:.1%} of training
      and {corpus_stats["test_vocab_coverage"]:.1%} of held-out words).
    - **The combinatorial cliff:** With {corpus_stats["vocab_size"]:,} words, there are
      **{corpus_stats["possible_4word_contexts_in_vocab"]:,}** (16 trillion!) possible 4-word windows —
      more than 190 million times bigger than the entire book.
    """
    )


@app.cell
def _(samples):
    if samples is None:
        mo.stop(True, missing_callout("samples"))

    _v1_prompts = [_r["prompt"] for _r in samples["v1_goldfish"]["greedy_loops"]]
    v1_picker = mo.ui.dropdown(options=_v1_prompts, value=_v1_prompts[0], label="v1 starting word")
    mo.md(
        """
    ## 2. v1 — "The Goldfish" (1-Word Lookup Table)

    v1 only looks at the **single previous word** and picks whatever followed it most often in Sherlock Holmes.
    Pick any starting word below: no matter where you start, greedy decoding gets sucked into the exact same
    3-word infinite loop.
    """
    )
    return (v1_picker,)


@app.cell
def _(samples, v1_picker):
    if samples is None:
        mo.stop(True, missing_callout("samples"))

    _chosen = next(
        _r for _r in samples["v1_goldfish"]["greedy_loops"] if _r["prompt"] == v1_picker.value
    )
    _sampled = samples["v1_goldfish"]["sampled"]
    _cycle = " ".join(_chosen["repeating_cycle"]) if _chosen["repeating_cycle"] else "none"

    mo.vstack(
        [
            v1_picker,
            mo.callout(
                mo.md(
                    f"**Greedy output from `{_chosen['prompt']}`:**\n\n"
                    f"> `{_chosen['generated']}`\n\n"
                    f"Detected infinite loop: **`{_cycle}`** repeating forever."
                ),
                kind="danger",
            ),
            mo.md(
                f"**What if v1 rolls dice instead of always picking #1 (sampling from `{_sampled['prompt']}`)?**\n\n"
                f"> *\"{_sampled['generated']}\"*\n\n"
                "The loop disappears, but every 2-word pair forgets everything from 2 words ago — pure Sherlock word salad."
            ),
        ]
    )


@app.cell
def _(corpus_stats, samples):
    if corpus_stats is None or samples is None:
        mo.stop(True, missing_callout("corpus_stats"))

    _curve = corpus_stats["raw_word_miss_curve"]
    _xs = [_r["context_words"] for _r in _curve]
    _ys = [_r["miss_rate"] * 100.0 for _r in _curve]

    _fig, _ax = plt.subplots(figsize=(6.4, 3.6))
    _bars = _ax.bar(
        _xs,
        _ys,
        color=["#3A86FF", "#FFD23F", "#F77F00", "#E63946"],
        edgecolor="#111111",
        linewidth=1.4,
    )
    for _bar, _val in zip(_bars, _ys):
        _ax.text(
            _bar.get_x() + _bar.get_width() / 2,
            _val + 2.0,
            f"{_val:.1f}%",
            ha="center",
            fontweight="bold",
        )
    _ax.set_xticks(_xs)
    _ax.set_xticklabels([f"{_k}-word" for _k in _xs])
    _ax.set_ylim(0, 108)
    _ax.set_ylabel("Exact-match crash / miss rate (%)")
    _ax.set_title("Why Longer Lookup Tables Break on Unseen Sherlock Stories")
    _ax.spines["top"].set_visible(False)
    _ax.spines["right"].set_visible(False)
    _fig.tight_layout()

    _v2_prompts = [_r["prompt"] for _r in samples["v2_parrot_verbatim"]]
    v2_picker = mo.ui.dropdown(options=_v2_prompts, value=_v2_prompts[0], label="v2 training prompt")

    mo.vstack(
        [
            mo.md(
                f"""
    ## 3. v2 — "The Parrot" (4-Word Lookup Table)

    Obvious fix: look **4 words back** instead of 1! Two things immediately go wrong:

    1. **On unseen Sherlock stories:** **{_curve[-1]['miss_rate']:.2%}** of real 4-word windows
       ({_curve[-1]['test_misses']:,} / {_curve[-1]['test_windows']:,}) have **zero exact matches** in the table!
    2. **On seen training phrases:** **{_curve[-1]['single_continuation_rate']:.2%}**
       ({_curve[-1]['single_continuation_contexts']:,} / {_curve[-1]['unique_train_contexts']:,}) of all
       memorized 4-word windows have **only one continuation** — so v2 doesn't write, it plagiarizes
       Conan Doyle word-for-word.
    """
            ),
            _fig,
        ]
    )
    return (v2_picker,)


@app.cell
def _(samples, v2_picker):
    if samples is None:
        mo.stop(True, missing_callout("samples"))

    _row = next(_r for _r in samples["v2_parrot_verbatim"] if _r["prompt"] == v2_picker.value)
    mo.vstack(
        [
            v2_picker,
            mo.callout(
                mo.md(
                    f"**Prompt from training:** `{_row['prompt']}`  \n"
                    f"**Greedy verbatim copy:** **{_row['greedy_verbatim_words']} / {_row['total_words_generated']} words** "
                    f"({_row['greedy_verbatim_ratio']:.0%}) copied straight from *{_row['greedy_source_story']}*!  \n"
                    f"**Random-sampling verbatim copy:** **{_row['sampled_verbatim_words']} / {_row['total_words_generated']} words** "
                    f"({_row['sampled_verbatim_ratio']:.0%})\n\n"
                    f"> *\"{_row['greedy_preview']} ...\"*"
                ),
                kind="warn",
            ),
        ]
    )


@app.cell
def _(scoreboard, unseen):
    if scoreboard is None or unseen is None:
        mo.stop(True, missing_callout("scoreboard"))

    _v1 = scoreboard["v1_goldfish"]
    _v2 = scoreboard["v2_parrot"]
    _v3 = scoreboard["v3_neural"]
    _ref = scoreboard["reference_interpolated_5gram"]

    _prompt_options = [_r["prompt"] for _r in unseen["prompts"]]
    prompt_picker = mo.ui.dropdown(
        options=_prompt_options,
        value="he walked into the",
        label="Pick an unseen 4-word prompt (0 exact matches in training!)",
    )

    mo.md(
        f"""
    ## 4. v3 — "The Probability Machine" (Tiny Neural Predictor)

    Instead of memorizing exact 4-word strings, v3 gives every word a 32-number **embedding**
    (coordinates in meaning space), passes the 4 vectors through one tiny hidden layer
    ({_v3['num_parameters']:,} trainable knobs, trained in {_v3['train_seconds']:.1f}s in pure NumPy),
    and outputs a live probability distribution over all 2,000 words.

    | Model | Held-out Crash Rate (vocab / raw) | Held-out Perplexity (↓ better) | Top-1 Acc | Top-5 Acc | Unseen Prompts Crashed |
    |---|---:|---:|---:|---:|---:|
    | **v1 Goldfish** (1-word table) | {_v1['context_miss_rate']:.1%} / {_v1['raw_word_context_miss_rate']:.1%} | ∞ *(Laplace: {_v1['laplace_perplexity']:.1f})* | {_v1['top1_accuracy']:.1%} | {_v1['top5_accuracy']:.1%} | 0 / 10 *(only sees last word)* |
    | **v2 Parrot** (4-word table) | {_v2['context_miss_rate']:.1%} / {_v2['raw_word_context_miss_rate']:.1%} | ∞ *(Laplace: {_v2['laplace_perplexity']:.1f})* | {_v2['top1_accuracy']:.1%} | {_v2['top5_accuracy']:.1%} | **10 / 10 (100%)** |
    | **v3 Neural** (338K knobs) | **0.0%** | **{_v3['perplexity']:.1f}** | **{_v3['top1_accuracy']:.1%}** | **{_v3['top5_accuracy']:.1%}** | **0 / 10 (0%)** |

    *(Reference check: even a multi-order interpolated 5-gram backoff table only reaches perplexity **{_ref['perplexity']:.1f}** — v3 beats it handily at **{_v3['perplexity']:.1f}**.)*
    """
    )
    return (prompt_picker,)


@app.cell
def _(prompt_picker, unseen):
    if unseen is None:
        mo.stop(True, missing_callout("unseen_prompts"))

    _item = next(_r for _r in unseen["prompts"] if _r["prompt"] == prompt_picker.value)
    _words = [_e["word"] for _e in _item["v3_top5_words"]][::-1]
    _probs = [_e["prob"] * 100.0 for _e in _item["v3_top5_words"]][::-1]

    _fig, _ax = plt.subplots(figsize=(6.4, 3.2))
    _bars = _ax.barh(_words, _probs, color="#06D6A0", edgecolor="#111111", linewidth=1.3)
    for _bar, _val in zip(_bars, _probs):
        _ax.text(
            _val + max(_probs) * 0.03,
            _bar.get_y() + _bar.get_height() / 2,
            f"{_val:.1f}%",
            va="center",
            fontweight="bold",
        )
    _ax.set_xlim(0, max(_probs) * 1.25)
    _ax.set_xlabel("v3 raw probability (%)")
    _ax.set_title(f'v3 Top-5 Next Words for: "{_item["prompt"]} ___"  (v2: 0 matches — CRASH!)')
    _ax.spines["top"].set_visible(False)
    _ax.spines["right"].set_visible(False)
    _fig.tight_layout()

    _v1_str = ", ".join(f"`{_e['word']}` ({_e['prob']:.1%})" for _e in _item["v1_top5"][:3])
    mo.vstack(
        [
            prompt_picker,
            _fig,
            mo.md(
                f"- **v2 (4-word table):** `0 matches` → **CRASH**\n"
                f"- **v1 (1-word table, only sees `{_item['v1_last_word']}`):** {_v1_str}\n"
                f"- **v3 (`<unk>` probability):** {_item['v3_unk_prob']:.1%} (excluded from bars above so real words are easy to read; raw softmax percentages shown)."
            ),
        ]
    )


@app.cell
def _(embeddings):
    if embeddings is None:
        mo.stop(True, missing_callout("embeddings"))

    _points = embeddings["pca_2d_map"]
    _group_colors = {
        "numbers": "#3A86FF",
        "pronouns_people": "#E63946",
        "door_actions": "#06D6A0",
        "colors_size": "#F77F00",
    }
    _group_labels = {
        "numbers": "Numbers",
        "pronouns_people": "People & Pronouns",
        "door_actions": "Actions",
        "colors_size": "Colors & Size",
    }

    _fig, _ax = plt.subplots(figsize=(6.6, 4.4))
    for _grp, _color in _group_colors.items():
        _subset = [_p for _p in _points if _p["group"] == _grp]
        _ax.scatter(
            [_p["x"] for _p in _subset],
            [_p["y"] for _p in _subset],
            color=_color,
            edgecolor="#111111",
            s=75,
            label=_group_labels[_grp],
            zorder=3,
        )
        for _p in _subset:
            _ax.annotate(
                _p["word"],
                (_p["x"], _p["y"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=9,
            )
    _ax.axhline(0, color="#CCCCCC", linewidth=0.8, zorder=1)
    _ax.axvline(0, color="#CCCCCC", linewidth=0.8, zorder=1)
    _ax.set_title("Why v3 Generalizes: Learned Word Embeddings (2D PCA)")
    _ax.set_xlabel("PC 1")
    _ax.set_ylabel("PC 2")
    _ax.legend(frameon=True, fontsize=8)
    _fig.tight_layout()

    _pair_lines = "\n".join(
        f"- `{_p['word_a']}` ↔ `{_p['word_b']}` (cosine **{_p['cosine']:.2f}**)"
        for _p in embeddings["top_pairs_in_top500"][:8]
    )
    mo.vstack(
        [
            mo.md(
                f"""
    ## 5. Why v3 Works: It Learned What Words Are Similar

    Nobody gave v3 a dictionary or thesaurus. Purely by trying to predict the next word in
    Sherlock Holmes, it automatically placed interchangeable words right next to each other:

    {_pair_lines}
    """
            ),
            _fig,
        ]
    )


@app.cell
def _(samples):
    if samples is None:
        mo.stop(True, missing_callout("samples"))

    _blocks = [
        (
            f"**Prompt:** `{_r['prompt']}`  \n"
            f"- *Sampled (T={_r['temperature']}):* \"{_r['sampled']}\"  \n"
            f"- *Greedy:* \"{_r['greedy']}\""
        )
        for _r in samples["v3_neural_long_passages"]
    ]

    mo.md(
        "## 6. v3's Real Remaining Flaw: The 4-Word Horizon\n\n"
        "v3 solves unseen prompts, beats every lookup table, and learns real word similarity — "
        "yet watch what happens when we let it write **40 words in a row**. Because its window is "
        "still only **4 words wide**, it starts coherently and then completely forgets who was in the "
        "room two sentences ago:\n\n"
        + "\n\n".join(_blocks)
        + "\n\n**That** is the exact gap between our 2003-era neural predictor and ChatGPT: "
        "modern Transformers replace this tiny 4-word sliding window with **Attention** over thousands "
        "of tokens (and add **KV caching** so reading that long history stays fast!)."
    )


if __name__ == "__main__":
    app.run()
