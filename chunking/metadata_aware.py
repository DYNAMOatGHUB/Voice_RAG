"""
chunking/metadata_aware.py — Strategy 3: Metadata-aware chunking.

Like the fixed-size strategy, but each chunk is tagged with the source
passage's query_type and language code as Qdrant payload metadata.

This enables filtered retrieval (e.g., "only look in description-type
passages") and lets eval_chunking.py break down recall by query_type.

Metadata tags carried on each chunk:
  query_type  : str  — from the MS MARCO query_type field
                       (e.g. "description", "numeric", "entity", "location")
  language    : str  — "ta" for Tamil passages (primary), "en" for English
"""
from __future__ import annotations

from dataclasses import dataclass

from chunking.fixed import fixed_size_chunks


@dataclass
class MetadataChunk:
    """A text chunk with its associated metadata."""

    passage_index: int   # index into the original passages list
    chunk_text: str
    query_type: str
    language: str


def metadata_aware_chunks(
    text: str,
    passage_index: int,
    query_type: str,
    language: str = "ta",
    max_chars: int = 512,
    overlap_chars: int = 64,
) -> list[MetadataChunk]:
    """Chunk *text* and attach *query_type* + *language* metadata.

    Args:
        text: Source passage text.
        passage_index: Index of this passage in the parent query's passage list.
        query_type: MS MARCO query_type string (e.g. "description").
        language: Language code, "ta" for Tamil passages.
        max_chars: Max chars per chunk (passed to fixed_size_chunks).
        overlap_chars: Overlap chars (passed to fixed_size_chunks).

    Returns:
        List of MetadataChunk objects.
    """
    raw_chunks = fixed_size_chunks(text, max_chars=max_chars, overlap_chars=overlap_chars)
    return [
        MetadataChunk(
            passage_index=passage_index,
            chunk_text=chunk,
            query_type=query_type or "unknown",
            language=language,
        )
        for chunk in raw_chunks
    ]


def chunk_passages(
    passages: list[str],
    query_type: str,
    language: str = "ta",
    max_chars: int = 512,
    overlap_chars: int = 64,
) -> list[MetadataChunk]:
    """Chunk a list of passages, tagging each chunk with *query_type* and *language*.

    Returns:
        List of MetadataChunk objects ready for Qdrant upsert
        (use .chunk_text as the text to embed, .query_type/.language as payload).
    """
    out: list[MetadataChunk] = []
    for i, p in enumerate(passages):
        out.extend(
            metadata_aware_chunks(
                text=p,
                passage_index=i,
                query_type=query_type,
                language=language,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        )
    return out
