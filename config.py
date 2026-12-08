"""All tweakable settings for `simplest-next-word`, in one place.

Edit any value marked `# TRY THIS`, then re-run `uv run python run_all.py`
(or open `notebook.py`) to see what changes.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_FILE = ROOT_DIR / "data" / "pg1661.txt"
EXPORTS_DIR = ROOT_DIR / "exports"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# TRY THIS: change SEED to any integer to verify the story holds across fresh
# random initializations and sampling draws.
SEED = 42

# ---------------------------------------------------------------------------
# Corpus & Vocabulary
# ---------------------------------------------------------------------------
# The Adventures of Sherlock Holmes has 12 stories.
# First 10 stories = training set; last 2 stories = held-out test set (zero leakage).
# TRY THIS: change TRAIN_STORY_COUNT to 4 to train on less than half the book
# and watch v2's crash rate climb even higher while v3 still generalizes.
TRAIN_STORY_COUNT = 10

# Shared vocabulary size across v1, v2, and v3 (top VOCAB_SIZE - 1 words + "<unk>").
# TRY THIS: shrink VOCAB_SIZE to 500 (faster, more "<unk>") or raise to 3000.
VOCAB_SIZE = 2000
UNK_TOKEN = "<unk>"

# Context window (how many previous words v2 and v3 look back at).
# TRY THIS: drop CONTEXT_WINDOW to 2 or 3 and watch v2's crash rate fall
# (while its copying gets shorter and noisier).
CONTEXT_WINDOW = 4

# Laplace (add-alpha) smoothing used ONLY when computing finite reference
# perplexity for the raw lookup tables v1 and v2.
LAPLACE_ALPHA = 1.0

# ---------------------------------------------------------------------------
# v3: Tiny Neural Next-Word Predictor (Bengio et al. 2003 style, pure NumPy)
# ---------------------------------------------------------------------------
# TRY THIS: shrink EMBED_DIM to 8 or HIDDEN_DIM to 32 to see a smaller brain
# struggle, or raise EPOCHS to 12 to watch held-out perplexity start overfitting!
EMBED_DIM = 32
HIDDEN_DIM = 128
EPOCHS = 6
BATCH_SIZE = 512
LEARNING_RATE = 0.008
MIN_LEARNING_RATE = 0.001
WEIGHT_DECAY = 3e-4

# ---------------------------------------------------------------------------
# Prompts & Generation Settings
# ---------------------------------------------------------------------------
# Natural single-word prompts to expose v1's greedy loop & sampled gibberish.
V1_GREEDY_PROMPTS = ["watson", "holmes", "she", "the"]
V1_GREEDY_STEPS = 24
V1_SAMPLE_PROMPT = "holmes"
V1_SAMPLE_STEPS = 40

# Real 4-word phrases taken directly from the training stories to measure v2
# verbatim copying from Arthur Conan Doyle.
V2_TRAINING_PROMPTS = [
    "to sherlock holmes she",
    "i rang the bell",
    "at three o'clock precisely",
    "he was pacing the",
    "the red headed league",
]
V2_COPY_STEPS = 120

# 10 natural 4-word Sherlock-style prompts where:
#   (a) EVERY word is inside the 2,000-word training vocabulary, AND
#   (b) the exact 4-word sequence appears ZERO times in the training stories.
# v2 crashes on 10/10 of these; v3 answers 10/10 with ranked probabilities.
UNSEEN_PROMPTS = [
    "watson opened the red",
    "holmes picked up the",
    "a strange letter came",
    "the detective closed the",
    "she looked across the",
    "he walked into the",
    "my dear watson i",
    "the old man spoke",
    "we sat beside the",
    "holmes stepped into the",
]

# Prompts for v3's 40-word generation test (exposing its 4-word memory limit).
V3_LONG_PROMPTS = [
    "holmes picked up the",
    "the detective closed the",
    "a strange letter came",
    "my dear watson i",
]
V3_LONG_STEPS = 36
V3_TEMPERATURE = 0.70

# Probe words for inspecting v3's learned embedding neighborhood.
EMBEDDING_PROBES = [
    "holmes",
    "watson",
    "she",
    "opened",
    "two",
    "man",
    "black",
    "room",
    "london",
]
