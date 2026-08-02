"""Integration-style tests for the transcription service with a mocked Groq client.

These tests exercise the full ``transcribe_chunk`` pipeline — client
singleton, payload construction, retry-with-backoff, segment
normalisation — plus ``batch_transcribe`` end-to-end with progress
reporting and partial-failure recovery.  The external Groq API is always
mocked; no network calls are made.
"""

from __future__ import annotations

import math
import struct
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import pytest

from backend.services.transcription import service as transcription_service

# ---------------------------------------------------------------------------
# Helpers & fixtures
# ---------------------------------------------------------------------------


def make_wav(path, duration_s: float = 0.2, sample_rate: int = 16000) -> str:
    """Write a small valid mono WAV file and return its path as a string."""
    frame_count = int(duration_s * sample_rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        frames = b"".join(
            struct.pack(
                "<h",
                int(3000 * math.sin(2 * math.pi * 440 * t / sample_rate)),
            )
            for t in range(frame_count)
        )
        wav.writeframes(frames)
    return str(path)


def make_response(text: str = "hello world", segments=None) -> MagicMock:
    """Build a fake Groq ``Transcription`` response object."""
    response = MagicMock()
    response.text = text
    if segments is None:
        segments = [{"start": 0.0, "end": 1.5, "text": text}]
    response.segments = segments
    return response


@pytest.fixture(autouse=True)
def _isolate_client():
    """Reset the module-level client singleton before and after every test.

    Keeps this file independent of test ordering and prevents leaked
    mocks from affecting unit tests elsewhere in the suite.
    """
    transcription_service._client = None
    yield
    transcription_service._client = None


@pytest.fixture
def mock_client() -> MagicMock:
    """Inject a mocked Groq client into the service singleton."""
    client = MagicMock()
    transcription_service._client = client
    return client


# ---------------------------------------------------------------------------
# Client singleton
# ---------------------------------------------------------------------------


class TestClientSingleton:
    def test_returns_existing_client(self, mock_client):
        assert transcription_service._get_client() is mock_client

    def test_initialises_when_key_present(self, monkeypatch):
        monkeypatch.setattr(transcription_service.settings, "GROQ_API_KEY", "test-key")
        transcription_service._client = None
        client = transcription_service._get_client()
        assert client is not None
        assert transcription_service._client is client

    def test_missing_api_key_raises(self, monkeypatch):
        monkeypatch.setattr(transcription_service.settings, "GROQ_API_KEY", "")
        transcription_service._client = None
        with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
            transcription_service._get_client()


# ---------------------------------------------------------------------------
# transcribe_chunk — full pipeline with mocked client
# ---------------------------------------------------------------------------


class TestTranscribeChunkPipeline:
    def test_success_returns_normalised_result(self, mock_client, tmp_path):
        chunk = make_wav(tmp_path / "chunk.wav")
        response = make_response(
            text="hello world",
            segments=[
                {"start": 0.0, "end": 1.0, "text": "hello"},
                {"start": 1.0, "end": 2.0, "text": "world"},
            ],
        )
        mock_client.audio.transcriptions.create.return_value = response

        result = transcription_service.transcribe_chunk(chunk, chunk_index=7)

        assert result["chunk_index"] == 7
        assert result["text"] == "hello world"
        assert result["segments"] == [
            {"start": 0.0, "end": 1.0, "text": "hello"},
            {"start": 1.0, "end": 2.0, "text": "world"},
        ]

    def test_success_sends_expected_payload(self, mock_client, tmp_path):
        chunk = make_wav(tmp_path / "audio.wav")
        mock_client.audio.transcriptions.create.return_value = make_response()

        transcription_service.transcribe_chunk(chunk, chunk_index=0)

        create = mock_client.audio.transcriptions.create
        assert create.call_count == 1
        kwargs = create.call_args.kwargs
        assert kwargs["model"] == "whisper-large-v3-turbo"
        assert kwargs["response_format"] == "verbose_json"
        assert kwargs["timestamp_granularities"] == ["segment"]
        assert kwargs["language"] is None
        assert kwargs["temperature"] == 0.0
        filename, file_bytes, content_type = kwargs["file"]
        assert filename == "chunk.wav"
        assert content_type == "audio/wav"
        assert len(file_bytes) > 0

    def test_success_with_non_dict_segments(self, mock_client, tmp_path):
        """Segments arriving as model objects (not dicts) are normalised too."""
        chunk = make_wav(tmp_path / "chunk.wav")
        response = make_response(
            text="hello world",
            segments=[
                SimpleNamespace(start=0.0, end=1.0, text="hello"),
                SimpleNamespace(start=1.0, end=2.0, text="world"),
            ],
        )
        mock_client.audio.transcriptions.create.return_value = response

        result = transcription_service.transcribe_chunk(chunk, chunk_index=0)

        assert result["segments"] == [
            {"start": 0.0, "end": 1.0, "text": "hello"},
            {"start": 1.0, "end": 2.0, "text": "world"},
        ]

    def test_retries_on_rate_limit_then_succeeds(
        self, mock_client, tmp_path, monkeypatch
    ):
        chunk = make_wav(tmp_path / "chunk.wav")
        sleeps: list[float] = []
        monkeypatch.setattr(transcription_service.time, "sleep", sleeps.append)

        mock_client.audio.transcriptions.create.side_effect = [
            groq.RateLimitError("rate limited", response=MagicMock(), body=None),
            make_response(text="recovered"),
        ]

        result = transcription_service.transcribe_chunk(chunk, chunk_index=0)

        assert result["text"] == "recovered"
        assert mock_client.audio.transcriptions.create.call_count == 2
        assert sleeps == [2.0]

    def test_retries_on_api_timeout_then_succeeds(
        self, mock_client, tmp_path, monkeypatch
    ):
        chunk = make_wav(tmp_path / "chunk.wav")
        sleeps: list[float] = []
        monkeypatch.setattr(transcription_service.time, "sleep", sleeps.append)

        mock_client.audio.transcriptions.create.side_effect = [
            groq.APITimeoutError(request=MagicMock()),
            make_response(text="recovered"),
        ]

        result = transcription_service.transcribe_chunk(chunk, chunk_index=0)

        assert result["text"] == "recovered"
        assert sleeps == [2.0]

    def test_retries_on_connection_error_then_succeeds(
        self, mock_client, tmp_path, monkeypatch
    ):
        chunk = make_wav(tmp_path / "chunk.wav")
        sleeps: list[float] = []
        monkeypatch.setattr(transcription_service.time, "sleep", sleeps.append)

        mock_client.audio.transcriptions.create.side_effect = [
            groq.APIConnectionError(request=MagicMock()),
            make_response(text="recovered"),
        ]

        result = transcription_service.transcribe_chunk(chunk, chunk_index=0)

        assert result["text"] == "recovered"
        assert sleeps == [2.0]

    def test_exhausts_retries_and_raises_runtime_error(
        self, mock_client, tmp_path, monkeypatch
    ):
        chunk = make_wav(tmp_path / "chunk.wav")
        sleeps: list[float] = []
        monkeypatch.setattr(transcription_service.time, "sleep", sleeps.append)

        mock_client.audio.transcriptions.create.side_effect = [
            groq.RateLimitError("rl1", response=MagicMock(), body=None),
            groq.RateLimitError("rl2", response=MagicMock(), body=None),
            groq.RateLimitError("rl3", response=MagicMock(), body=None),
        ]

        with pytest.raises(RuntimeError, match="after 3 attempts"):
            transcription_service.transcribe_chunk(chunk, chunk_index=0)

        assert sleeps == [2.0, 4.0, 8.0]
        assert mock_client.audio.transcriptions.create.call_count == 3


# ---------------------------------------------------------------------------
# batch_transcribe — end-to-end with progress reporting
# ---------------------------------------------------------------------------


class TestBatchTranscribePipeline:
    def test_transcribes_all_chunks_and_reports_progress(self, mock_client, tmp_path):
        chunk_a = make_wav(tmp_path / "a.wav")
        chunk_b = make_wav(tmp_path / "b.wav")
        mock_client.audio.transcriptions.create.side_effect = [
            make_response(
                text="first", segments=[{"start": 0.0, "end": 0.5, "text": "first"}]
            ),
            make_response(
                text="second", segments=[{"start": 0.0, "end": 0.5, "text": "second"}]
            ),
        ]
        progress: list[tuple[int, int]] = []

        results = transcription_service.batch_transcribe(
            [
                {"chunk_path": chunk_a, "chunk_index": 0},
                {"chunk_path": chunk_b, "chunk_index": 1},
            ],
            session_id="session-test",
            progress_callback=lambda done, total: progress.append((done, total)),
        )

        assert [r["text"] for r in results] == ["first", "second"]
        assert [r["chunk_index"] for r in results] == [0, 1]
        assert progress == [(1, 2), (2, 2)]

    def test_works_without_progress_callback(self, mock_client, tmp_path):
        chunk = make_wav(tmp_path / "a.wav")
        mock_client.audio.transcriptions.create.return_value = make_response(text="ok")

        results = transcription_service.batch_transcribe(
            [{"chunk_path": chunk, "chunk_index": 0}], session_id="s"
        )

        assert results[0]["text"] == "ok"
        assert "error" not in results[0]

    def test_partial_failure_preserves_successful_results(self, mock_client, tmp_path):
        chunk_a = make_wav(tmp_path / "a.wav")
        chunk_b = make_wav(tmp_path / "b.wav")
        mock_client.audio.transcriptions.create.side_effect = [
            make_response(text="first"),
            RuntimeError("non-retriable boom"),
        ]

        results = transcription_service.batch_transcribe(
            [
                {"chunk_path": chunk_a, "chunk_index": 0},
                {"chunk_path": chunk_b, "chunk_index": 1},
            ],
            session_id="s",
        )

        assert results[0]["text"] == "first"
        assert "error" not in results[0]
        assert results[1]["chunk_index"] == 1
        assert results[1]["text"] == ""
        assert results[1]["segments"] == []
        assert "non-retriable boom" in results[1]["error"]
