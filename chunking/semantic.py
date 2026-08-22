"""
chunking/semantic.py — Strategy 2: Sentence / semantic-boundary splitting.

Splits passages at sentence boundaries rather than a fixed character count.
Sentences are detected via Unicode punctuation (「।」「.」「!」「?」「॥」) which
covers both Tamil and English text in the corpus.

Adjacent sentences are merged into chunks that stay within max_chars,
preserving semantic coherence better than the fixed-size strategy.

No external NLP library required — uses a simple regex so it runs at CPU
speed without a spaCy/NLTK download.
"""
from __future__ import annotations

import re

# Tamil sentence endings: ் + full-stop, ?, !, or the Indic danda ।
_SENT_SPLIT = re.compile(r"(?<=[.!?।॥\u0964\u0965])\s+")


def split_sentences(text: str) -> list[str]:
    """Split *text* into sentences using Unicode-aware punctuation regex."""
    raw = _SENT_SPLIT.split(text.strip())
    return [s.strip() for s in raw if s.strip()]


def semantic_chunks(
    text: str,
    max_chars: int = 512,
) -> list[str]:
    """Merge sentences into chunks not exceeding *max_chars*.

    If a single sentence exceeds max_chars it is kept as-is (not split
    further) to preserve meaning.

    Args:
        text: Source passage text.
        max_chars: Soft character limit per chunk.

    Returns:
        List of chunk strings.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentences = split_sentences(text)
    if not sentences:
        return [text]

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for sent in sentences:
        extra = len(sent) + (1 if current_parts else 0)  # +1 for space separator
        if current_len + extra > max_chars and current_parts:
            chunks.append(" ".join(current_parts))
            current_parts = [sent]
            current_len = len(sent)
        else:
            current_parts.append(sent)
            current_len += extra

    if current_parts:
        chunks.append(" ".join(current_parts))

    return [c for c in chunks if c]


def chunk_passages(
    passages: list[str],
    max_chars: int = 512,
) -> list[tuple[int, str]]:
    """Chunk a list of passages using sentence-boundary splitting.

    Returns:
        List of (original_passage_index, chunk_text) tuples.
    """
    out: list[tuple[int, str]] = []
    for i, p in enumerate(passages):
        for chunk in semantic_chunks(p, max_chars=max_chars):
            out.append((i, chunk))
    return out
