"""Tests for the transcription service — payload building, segment normalisation,
and input validation."""

from __future__ import annotations

from unittest.mock import MagicMock, PropertyMock

import pytest

from backend.services.transcription.service import (
    _build_transcription_payload,
    _get_client,
    _normalise_segments,
    batch_transcribe,
    transcribe_chunk,
)

# ── _build_transcription_payload ──────────────────────────────────────────────


class TestBuildTranscriptionPayload:
    def test_returns_dict(self, tmp_path):
        chunk = tmp_path / "chunk.wav"
        chunk.write_bytes(b"\x00\x00" * 100)  # minimal WAV-like bytes
        payload = _build_transcription_payload(str(chunk))
        assert isinstance(payload, dict)
        assert payload["model"] == "whisper-large-v3-turbo"
        assert payload["response_format"] == "verbose_json"
        assert payload["temperature"] == 0.0
        assert payload["language"] is None
        assert payload["timestamp_granularities"] == ["segment"]

    def test_file_tuple_format(self, tmp_path):
        chunk = tmp_path / "test.wav"
        chunk.write_bytes(b"\x00\x00" * 100)
        payload = _build_transcription_payload(str(chunk))
        file_tuple = payload["file"]
        assert file_tuple[0] == "chunk.wav"
        assert callable(getattr(file_tuple[1], "__len__", None))  # bytes-like
        assert file_tuple[2] == "audio/wav"

    def test_file_not_found_raises(self):
        """Payload reads file bytes, so it raises on missing file."""
        with pytest.raises(FileNotFoundError):
            _build_transcription_payload("/nonexistent/chunk.wav")


# ── _get_client ───────────────────────────────────────────────────────────────


class TestGetClient:
    def test_no_api_key_raises(self, monkeypatch):
        monkeypatch.setattr(
            "backend.services.transcription.service.settings.GROQ_API_KEY", ""
        )
        with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
            _get_client()


# ── _normalise_segments ───────────────────────────────────────────────────────


class TestNormaliseSegments:
    def test_with_segments_list_of_dicts(self):
        """When response.segments is a list of dicts."""
        response = MagicMock()
        response.text = "hello world"
        type(response).segments = PropertyMock(
            return_value=[
                {"start": 0.0, "end": 1.0, "text": "hello"},
                {"start": 1.0, "end": 2.0, "text": "world"},
            ]
        )
        segments = _normalise_segments(response)
        assert len(segments) == 2
        assert segments[0]["text"] == "hello"
        assert segments[1]["start"] == 1.0

    def test_no_segments_fallback(self):
        """When response.segments is None or empty, create fallback from text."""
        response = MagicMock()
        response.text = "complete transcript"
        type(response).segments = PropertyMock(return_value=None)
        segments = _normalise_segments(response)
        assert len(segments) == 1
        assert segments[0]["text"] == "complete transcript"

    def test_empty_segments_list(self):
        response = MagicMock()
        response.text = "just text"
        type(response).segments = PropertyMock(return_value=[])
        segments = _normalise_segments(response)
        assert len(segments) == 1
        assert segments[0]["text"] == "just text"

    def test_segments_with_missing_keys(self):
        response = MagicMock()
        response.text = "text"
        type(response).segments = PropertyMock(
            return_value=[{"start": 0.0}]  # missing end, text
        )
        segments = _normalise_segments(response)
        assert segments[0]["end"] == 0.0  # default
        assert segments[0]["text"] == ""  # default


# ── batch_transcribe ──────────────────────────────────────────────────────────


class TestBatchTranscribe:
    def test_empty_chunks_raises(self):
        with pytest.raises(ValueError, match="No chunks"):
            batch_transcribe([], "session-1")

    def test_chunk_missing_path_caught_gracefully(self):
        """A chunk without chunk_path should produce an error result, not crash."""
        chunks = [{"chunk_index": 0}]  # missing chunk_path
        results = batch_transcribe(chunks, "session-1")
        assert len(results) == 1
        assert "error" in results[0]


# ── transcribe_chunk ──────────────────────────────────────────────────────────


class TestTranscribeChunk:
    def test_nonexistent_file_raises(self):
        with pytest.raises(FileNotFoundError, match="not found"):
            transcribe_chunk("/nonexistent/path.wav", 0)
