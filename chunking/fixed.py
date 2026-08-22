"""
chunking/fixed.py — Strategy 1: Fixed-size chunking with overlap.

Splits a passage into chunks of at most `max_chars` characters, with
`overlap_chars` characters of overlap between adjacent chunks so context
is not lost at split boundaries.

This is the baseline strategy — simple, deterministic, fast.
"""
from __future__ import annotations


def fixed_size_chunks(
    text: str,
    max_chars: int = 512,
    overlap_chars: int = 64,
) -> list[str]:
    """Split *text* into overlapping fixed-size chunks.

    Args:
        text: Source text (Tamil or English).
        max_chars: Maximum characters per chunk (default 512).
        overlap_chars: Character overlap between consecutive chunks (default 64).

    Returns:
        List of chunk strings.  Always contains at least one element.

    Notes:
        • Tries to break at whitespace to avoid splitting mid-word.
        • If the whole text fits within max_chars, returns a single chunk.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    step = max_chars - overlap_chars
    if step <= 0:
        raise ValueError(f"overlap_chars ({overlap_chars}) must be < max_chars ({max_chars})")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]

        # Try to break at the last whitespace inside the window.
        if end < len(text):
            last_ws = chunk.rfind(" ")
            if last_ws > max_chars // 2:
                chunk = chunk[:last_ws]
                end = start + last_ws

        chunks.append(chunk.strip())
        start = end - overlap_chars  # slide back by overlap

    # Deduplicate tiny trailing duplicates.
    return [c for c in chunks if c]


def chunk_passages(
    passages: list[str],
    max_chars: int = 512,
    overlap_chars: int = 64,
) -> list[tuple[int, str]]:
    """Chunk a list of passages.

    Returns:
        List of (original_passage_index, chunk_text) tuples.
        The original index is stored in Qdrant payload so eval can trace back
        to the is_selected label on the source passage.
    """
    out: list[tuple[int, str]] = []
    for i, p in enumerate(passages):
        for chunk in fixed_size_chunks(p, max_chars=max_chars, overlap_chars=overlap_chars):
            out.append((i, chunk))
    return out
