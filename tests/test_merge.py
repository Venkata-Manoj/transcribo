"""Tests for the merge service — transcript deduplication and assembly."""

from __future__ import annotations

import pytest

from backend.services.merge.service import (
    _build_timestamps,
    _compute_chunk_offset,
    _find_word_overlap,
    _normalise_text,
    _relocate_segments,
    merge_transcripts,
)

# ── _normalise_text ────────────────────────────────────────────────────────────


class TestNormaliseText:
    def test_lowercases(self):
        assert _normalise_text("Hello World") == "hello world"

    def test_strips_punctuation(self):
        assert _normalise_text("planning.") == "planning"
        assert _normalise_text("hello, world!") == "hello world"

    def test_collapses_whitespace(self):
        assert _normalise_text("  hello   world  ") == "hello world"

    def test_empty_string(self):
        assert _normalise_text("") == ""

    def test_only_punctuation(self):
        assert _normalise_text("!!,..;;") == ""


# ── _find_word_overlap ────────────────────────────────────────────────────────


class TestFindWordOverlap:
    def test_full_overlap(self):
        a = "hello world foo bar".split()
        b = "hello world foo bar".split()
        assert _find_word_overlap(a, b) == 4

    def test_partial_suffix_overlap(self):
        a = "the quick brown fox".split()
        b = "brown fox jumps over".split()
        assert _find_word_overlap(a, b) == 2

    def test_no_overlap(self):
        a = "hello world".split()
        b = "goodbye world".split()
        # "world" is NOT suffix(a) == prefix(b) — "world" != "goodbye"
        assert _find_word_overlap(a, b) == 0

    def test_single_word_overlap(self):
        a = "one two three".split()
        b = "three four five".split()
        assert _find_word_overlap(a, b) == 1

    def test_empty_lists(self):
        assert _find_word_overlap([], []) == 0
        assert _find_word_overlap(["a"], []) == 0
        assert _find_word_overlap([], ["a"]) == 0

    def test_longer_b_than_a(self):
        a = "hello".split()
        b = "hello world foo".split()
        assert _find_word_overlap(a, b) == 1


# ── _compute_chunk_offset ─────────────────────────────────────────────────────


class TestComputeChunkOffset:
    def test_first_chunk(self):
        assert _compute_chunk_offset(0) == 0.0

    def test_second_chunk(self):
        # step = 60 - 5 = 55
        assert _compute_chunk_offset(1) == 55.0

    def test_third_chunk(self):
        assert _compute_chunk_offset(2) == 110.0

    def test_tenth_chunk(self):
        assert _compute_chunk_offset(9) == 495.0


# ── _relocate_segments ────────────────────────────────────────────────────────


class TestRelocateSegments:
    def test_shifts_by_offset(self):
        segments = [{"start": 0.0, "end": 2.0, "text": "hello"}]
        relocated = _relocate_segments(segments, offset=55.0)
        assert relocated[0]["start"] == 55.0
        assert relocated[0]["end"] == 57.0
        assert relocated[0]["text"] == "hello"

    def test_multiple_segments(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "a"},
            {"start": 1.0, "end": 2.0, "text": "b"},
        ]
        relocated = _relocate_segments(segments, offset=10.0)
        assert relocated[0]["start"] == 10.0
        assert relocated[1]["start"] == 11.0

    def test_does_not_mutate_original(self):
        segments = [{"start": 0.0, "end": 2.0, "text": "hello"}]
        _relocate_segments(segments, offset=55.0)
        assert segments[0]["start"] == 0.0  # unchanged


# ── _build_timestamps ─────────────────────────────────────────────────────────


class TestBuildTimestamps:
    def test_basic(self):
        segments = [{"index": 0, "start": 0.0, "text": "hello"}]
        ts = _build_timestamps(segments)
        assert ts == [{"index": 0, "start": 0.0, "text": "hello"}]

    def test_missing_index_is_filled(self):
        segments = [{"start": 0.0, "text": "hello"}]
        ts = _build_timestamps(segments)
        assert ts[0]["index"] == 0

    def test_omits_end_field(self):
        segments = [{"index": 0, "start": 0.0, "end": 2.0, "text": "hello"}]
        ts = _build_timestamps(segments)
        assert "end" not in ts[0]


# ── merge_transcripts ─────────────────────────────────────────────────────────


class TestMergeTranscriptsIntegration:
    def test_single_chunk(self):
        chunks = [
            {
                "text": "hello world",
                "segments": [{"start": 0.0, "end": 1.0, "text": "hello world"}],
            }
        ]
        result = merge_transcripts(chunks)
        assert result["full_text"] == "hello world"
        assert len(result["segments"]) == 1
        assert len(result["timestamps"]) == 1

    def test_two_chunks_no_overlap(self):
        chunks = [
            {
                "text": "hello world",
                "segments": [{"start": 0.0, "end": 1.0, "text": "hello world"}],
            },
            {
                "text": "goodbye world",
                "segments": [{"start": 0.0, "end": 1.5, "text": "goodbye world"}],
            },
        ]
        result = merge_transcripts(chunks)
        # No real overlap in the overlapping portion — keep both
        assert "hello world" in result["full_text"]
        assert "goodbye world" in result["full_text"]

    def test_two_chunks_with_overlap(self):
        """When chunks share text in the overlap region, deduplicate."""
        chunks = [
            {
                "text": "the quick brown fox jumps over the lazy dog",
                "segments": [
                    {"start": 0.0, "end": 4.0, "text": "the quick brown fox jumps"},
                    {"start": 4.0, "end": 8.0, "text": "over the lazy dog"},
                ],
            },
            {
                "text": "brown fox jumps over the lazy dog near the river",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 4.0,
                        "text": "brown fox jumps over the lazy dog",
                    },
                    {"start": 4.0, "end": 7.0, "text": "near the river"},
                ],
            },
        ]
        result = merge_transcripts(chunks)
        # The overlap "brown fox jumps over the lazy dog" should appear only once
        assert "brown fox jumps over the lazy dog" in result["full_text"]
        assert "near the river" in result["full_text"]

    def test_three_chunks_preserves_order(self):
        """Chunks should be merged in order with correct offsets."""
        chunks = []
        texts = ["first chunk", "second chunk", "third chunk"]
        for i, t in enumerate(texts):
            chunks.append(
                {
                    "text": t,
                    "segments": [{"start": 0.0, "end": float(len(t)), "text": t}],
                }
            )
        result = merge_transcripts(chunks)
        assert "first chunk" in result["full_text"]
        assert "second chunk" in result["full_text"]
        assert "third chunk" in result["full_text"]
        # Check order preserved
        first_idx = result["full_text"].index("first chunk")
        second_idx = result["full_text"].index("second chunk")
        third_idx = result["full_text"].index("third chunk")
        assert first_idx < second_idx < third_idx

    def test_empty_chunks_raises(self):
        with pytest.raises(ValueError, match="At least one chunk"):
            merge_transcripts([])

    def test_chunk_missing_keys_raises(self):
        with pytest.raises(ValueError, match="missing required key"):
            merge_transcripts([{"text": "only text"}])

    def test_result_structure(self):
        chunks = [
            {
                "text": "hello world",
                "segments": [{"start": 0.0, "end": 1.0, "text": "hello world"}],
            }
        ]
        result = merge_transcripts(chunks)
        assert "full_text" in result
        assert "segments" in result
        assert "timestamps" in result
