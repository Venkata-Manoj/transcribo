"""
Merge Service — Audio Transcription Studio
============================================

Takes a list of chunk transcription results (each with free-form text and
segmented timestamps) and merges them into a single coherent transcript.
Overlap regions between consecutive chunks are deduplicated so that
boundary text appears only once.

Typical usage::

    from backend.services.merge import merge_transcripts

    chunks = [
        {"text": "...", "segments": [{"start": 0.0, "end": 2.1, "text": "Hello"}, ...]},
        {"text": "...", "segments": [{"start": 0.0, "end": 1.8, "text": "Hello world"}, ...]},
    ]
    result = merge_transcripts(chunks)
    print(result["full_text"])
"""

from __future__ import annotations

import logging
from typing import Any

from backend.config.settings import settings

logger = logging.getLogger(__name__)


def _normalise_text(text: str) -> str:
    """Lower-case, strip, and collapse whitespace for comparison."""
    import re
    # Strip punctuation for comparison so "planning." == "planning"
    clean = re.sub(r"[^\w\s]", "", text).strip().lower()
    return re.sub(r"\s+", " ", clean)


def _find_word_overlap(words_a: list[str], words_b: list[str]) -> int:
    """Return the length (in words) of the longest suffix of *words_a*
    that exactly matches the prefix of *words_b*.

    This is the core deduplication heuristic: if both chunks independently
    transcribed the overlapping audio we expect their word streams to
    converge on the same text.
    """
    max_possible = min(len(words_a), len(words_b))
    for n in range(max_possible, 0, -1):
        suffix = words_a[-n:]
        prefix = words_b[:n]
        if suffix == prefix:
            return n
    return 0


def _compute_chunk_offset(index: int) -> float:
    """Return the absolute start time (in seconds) for chunk *index*.

    Chunks are non-overlapping except for the configured overlap window.
    The offset for chunk *i* is::

        i * (CHUNK_DURATION_SECONDS - CHUNK_OVERLAP_SECONDS)
    """
    step = settings.CHUNK_DURATION_SECONDS - settings.CHUNK_OVERLAP_SECONDS
    return index * step


def merge_transcripts(
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Merge a list of chunk transcription results into a single transcript.

    Parameters
    ----------
    chunks : list[dict]
        Each element must have at least the keys ``text`` (str) and
        ``segments`` (list[dict]).  Every segment must contain ``start``
        (float, seconds), ``end`` (float, seconds) and ``text`` (str).
        The list is assumed to be in chronological order.

    Returns
    -------
    dict
        ``full_text`` — the complete, deduplicated transcript as a single
        string.

        ``segments`` — a list of merged segment dicts.  Each contains
        ``index``, ``start``, ``end``, and ``text``.  Timestamps are
        absolute (relative to the start of the original audio).

        ``timestamps`` — a compact list of ``{index, start, text}``
        entries (one per segment, without the ``end`` field) for clients
        that only need word-level timing.

    Raises
    ------
    ValueError
        If *chunks* is empty or any chunk lacks the required fields.
    """
    if not chunks:
        raise ValueError("At least one chunk is required to merge.")

    # ── Validate input ──────────────────────────────────────────────
    for i, chunk in enumerate(chunks):
        if "text" not in chunk or "segments" not in chunk:
            raise ValueError(
                f"Chunk {i} is missing required key(s). "
                "Each chunk must contain 'text' and 'segments'."
            )

    # ── Edge case: single chunk — just normalise timestamps ─────────
    if len(chunks) == 1:
        segments = _relocate_segments(chunks[0]["segments"], offset=0.0)
        full_text = " ".join(s["text"] for s in segments)
        timestamps = _build_timestamps(segments)
        return {
            "full_text": full_text,
            "segments": segments,
            "timestamps": timestamps,
        }

    # ── Multi-chunk merge ───────────────────────────────────────────
    merged_segments: list[dict[str, Any]] = []

    for i, chunk in enumerate(chunks):
        offset = _compute_chunk_offset(i)
        segments = _relocate_segments(chunk["segments"], offset=offset)

        if i == 0:
            # First chunk — keep everything
            merged_segments.extend(segments)
        else:
            # Chunks after the first — deduplicate the overlap region
            prev_chunk = chunks[i - 1]
            overlap_text_prev = _normalise_text(prev_chunk["text"])
            overlap_text_curr = _normalise_text(chunk["text"])

            words_prev = overlap_text_prev.split()
            words_curr = overlap_text_curr.split()

            overlap_word_count = _find_word_overlap(words_prev, words_curr)

            if overlap_word_count > 0:
                # Build the text of the overlap region from the previous
                # chunk so we can figure out how many *segments* to
                # drop from the current chunk.
                overlap_text_prev_words = words_prev[-overlap_word_count:]
                overlap_text_str = " ".join(overlap_text_prev_words)

                # Count how many segments from the *current* chunk fall
                # inside the duplicate region by comparing their text
                # against the overlap boundary.
                # We align words: find where the overlap starts in the
                # current chunk's word stream and drop everything before
                # it (those words duplicate the previous chunk's end).
                words_to_drop = overlap_word_count
                drop_segments = 0
                running_words = 0

                for seg in segments:
                    seg_words = len(_normalise_text(seg["text"]).split())
                    if running_words + seg_words <= words_to_drop:
                        drop_segments += 1
                        running_words += seg_words
                    else:
                        # Partial overlap — trim the segment's text
                        # and break.
                        seg_text_words = _normalise_text(seg["text"]).split()
                        keep_idx = words_to_drop - running_words
                        if keep_idx > 0 and keep_idx < len(seg_text_words):
                            kept_words = seg_text_words[keep_idx:]
                            # Only keep the original-capitalisation words
                            orig_words = seg["text"].split()
                            if keep_idx < len(orig_words):
                                seg["text"] = " ".join(orig_words[keep_idx:])
                                # Recalculate end time proportionally
                                overlap_ratio = keep_idx / len(seg_text_words)
                                seg["start"] += (
                                    (seg["end"] - seg["start"]) * overlap_ratio
                                )
                        break

                # Keep only segments that are not duplicates
                segments = segments[drop_segments:]

            merged_segments.extend(segments)

    # ── Re-index ────────────────────────────────────────────────────
    for idx, seg in enumerate(merged_segments):
        seg["index"] = idx

    # ── Build output ────────────────────────────────────────────────
    full_text = " ".join(s["text"] for s in merged_segments)
    timestamps = _build_timestamps(merged_segments)

    return {
        "full_text": full_text,
        "segments": merged_segments,
        "timestamps": timestamps,
    }


# ── Internal helpers ────────────────────────────────────────────────

def _relocate_segments(
    segments: list[dict[str, Any]],
    offset: float,
) -> list[dict[str, Any]]:
    """Return a shallow copy of *segments* with ``start`` and ``end``
    shifted by *offset* seconds."""
    relocated: list[dict[str, Any]] = []
    for seg in segments:
        relocated.append({
            "start": seg.get("start", 0.0) + offset,
            "end": seg.get("end", 0.0) + offset,
            "text": seg.get("text", ""),
        })
    return relocated


def _build_timestamps(
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build a compact timestamp-only list for clients that only need
    word-level timing (skipping the ``end`` field)."""
    return [
        {
            "index": s.get("index", i),
            "start": s.get("start", 0.0),
            "text": s.get("text", ""),
        }
        for i, s in enumerate(segments)
    ]
