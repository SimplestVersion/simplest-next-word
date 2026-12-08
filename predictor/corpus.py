"""Load, clean, split, and tokenize The Adventures of Sherlock Holmes.

Clean train/test discipline:
- Strip the Project Gutenberg header and footer completely.
- Split strictly along story boundaries (Stories I–X train, Stories XI–XII test)
  so there is zero overlap or leakage between training and held-out evaluation.
- Never build context windows across the boundary between two stories.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

# Matches the 12 story titles ("I. A SCANDAL IN BOHEMIA", ..., "XII. THE ADVENTURE OF THE COPPER BEECHES")
# Note: uses literal spaces (" +") rather than "\s+" so internal section headings like "I.\n\n" are ignored.
_STORY_HEADER_RE = re.compile(
    r"^(I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\. +[A-Z][^\r\n]+$",
    re.MULTILINE,
)

# Matches standalone Roman-numeral sub-section headings inside a story (e.g., "I.", "II.", "III.").
_SECTION_MARKER_RE = re.compile(
    r"^\s*(I|II|III|IV|V|VI|VII|VIII|IX|X)\.\s*$",
    re.MULTILINE,
)

# Simple, transparent word tokenizer: lowercase alphabetic words plus internal apostrophes.
_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


@dataclass(frozen=True)
class Story:
    index: int
    title: str
    words: list[str]


@dataclass(frozen=True)
class Vocabulary:
    itos: list[str]
    stoi: dict[str, int]
    unk_token: str = "<unk>"
    unk_id: int = 0

    def __len__(self) -> int:
        return len(self.itos)

    def encode_word(self, word: str) -> int:
        return self.stoi.get(word, self.unk_id)

    def encode(self, words: list[str]) -> list[int]:
        return [self.stoi.get(w, self.unk_id) for w in words]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.itos[i] for i in ids]


@dataclass(frozen=True)
class CorpusSplit:
    stories: list[Story]
    train_stories: list[Story]
    test_stories: list[Story]
    vocab: Vocabulary
    train_x: np.ndarray
    train_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray


def strip_gutenberg_boilerplate(raw_text: str) -> str:
    """Remove Project Gutenberg's legal header and footer."""
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
    start_idx = raw_text.index(start_marker)
    start_idx = raw_text.index("\n", start_idx) + 1
    end_idx = raw_text.index(end_marker)
    return raw_text[start_idx:end_idx]


def tokenize_words(text: str) -> list[str]:
    """Turn raw story prose into lowercase word tokens."""
    cleaned = _SECTION_MARKER_RE.sub("", text)
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'")
    return _WORD_RE.findall(cleaned.lower())


def load_stories(path: Path) -> list[Story]:
    """Parse pg1661.txt into its 12 individual Sherlock Holmes stories."""
    raw = path.read_text(encoding="utf-8-sig")
    body = strip_gutenberg_boilerplate(raw)
    matches = list(_STORY_HEADER_RE.finditer(body))
    if len(matches) != 12:
        raise ValueError(f"Expected 12 Sherlock Holmes stories, found {len(matches)}")

    stories: list[Story] = []
    for idx, match in enumerate(matches):
        s_start = match.end()
        s_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        title = match.group(0).strip()
        words = tokenize_words(body[s_start:s_end])
        stories.append(Story(index=idx + 1, title=title, words=words))
    return stories


def build_vocabulary(
    train_stories: list[Story],
    vocab_size: int,
    unk_token: str = "<unk>",
) -> Vocabulary:
    """Build a deterministic word vocabulary from the training stories ONLY.

    Ties in frequency are broken alphabetically so vocabulary IDs are 100% reproducible.
    """
    counts = Counter(w for story in train_stories for w in story.words)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top_words = [w for w, _ in ranked[: vocab_size - 1]]
    itos = [unk_token] + top_words
    stoi = {w: i for i, w in enumerate(itos)}
    return Vocabulary(itos=itos, stoi=stoi, unk_token=unk_token, unk_id=0)


def make_windows(
    stories: list[Story],
    vocab: Vocabulary,
    context_window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create (context, next_word) pairs without ever crossing story boundaries."""
    xs: list[list[int]] = []
    ys: list[int] = []
    for story in stories:
        ids = vocab.encode(story.words)
        for i in range(context_window, len(ids)):
            xs.append(ids[i - context_window : i])
            ys.append(ids[i])
    return np.array(xs, dtype=np.int32), np.array(ys, dtype=np.int32)


def load_corpus_split(
    path: Path,
    train_story_count: int = 10,
    vocab_size: int = 2000,
    context_window: int = 4,
    unk_token: str = "<unk>",
) -> CorpusSplit:
    """Load Sherlock Holmes, split by story, build shared vocab, and slice windows."""
    stories = load_stories(path)
    if not (1 <= train_story_count < len(stories)):
        raise ValueError(f"train_story_count must be between 1 and {len(stories) - 1}")

    train_stories = stories[:train_story_count]
    test_stories = stories[train_story_count:]
    vocab = build_vocabulary(train_stories, vocab_size=vocab_size, unk_token=unk_token)
    train_x, train_y = make_windows(train_stories, vocab, context_window)
    test_x, test_y = make_windows(test_stories, vocab, context_window)
    return CorpusSplit(
        stories=stories,
        train_stories=train_stories,
        test_stories=test_stories,
        vocab=vocab,
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
    )
