"""
Tests for the audio chunking service — synthetic WAV generation, chunk
boundary math (overlap), file artifacts, and cleanup.

These tests generate small synthetic WAV files with the stdlib ``wave``
module (no external fixtures, no network) and verify:

- the number of chunks and their start/end offsets against the
  CHUNK_DURATION_SECONDS / CHUNK_OVERLAP_SECONDS settings
- that exported chunk files are valid, non-empty WAVs whose playback
  duration matches the requested slice
- error paths (missing file, invalid step size)
- that ``clean_chunks`` removes artifacts safely
"""

from __future__ import annotations

import math
import wave

import pytest
from pydub import AudioSegment

from backend.config.settings import settings
from backend.services.chunking.service import chunk_audio, clean_chunks

FRAME_RATE = 16_000
SAMPLE_WIDTH = 2  # 16-bit PCM mono


def make_wav(path, duration_sec: float) -> None:
    """Write a silent 16-bit PCM mono WAV of *duration_sec* seconds."""
    n_frames = int(round(duration_sec * FRAME_RATE))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(SAMPLE_WIDTH)
        w.setframerate(FRAME_RATE)
        w.writeframes(b"\x00\x00" * n_frames)


def wav_duration_sec(path) -> float:
    """Read a WAV's true playback duration using pydub (via ffmpeg)."""
    segment = AudioSegment.from_file(str(path), format="wav")
    return len(segment) / 1000.0


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    """Redirect PROCESSED_DIR to a temp dir so tests never touch repo data/."""
    monkeypatch.setattr(settings, "PROCESSED_DIR", tmp_path / "processed")
    return settings


def expected_chunks(total_sec: float, duration: int, overlap: int) -> int:
    """Reference implementation of the chunk count formula."""
    step = duration - overlap
    return max(1, math.ceil((total_sec - duration) / step) + 1)


# ── chunk_audio: error paths ──────────────────────────────────────────────────


class TestChunkAudioErrors:
    def test_missing_file_raises(self, isolated_settings, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            chunk_audio(str(tmp_path / "nope.wav"), "session-1")

    def test_invalid_step_raises(self, isolated_settings, tmp_path, monkeypatch):
        """Overlap >= duration makes the step non-positive."""
        monkeypatch.setattr(settings, "CHUNK_DURATION_SECONDS", 30)
        monkeypatch.setattr(settings, "CHUNK_OVERLAP_SECONDS", 30)
        wav = tmp_path / "in.wav"
        make_wav(wav, 60)
        with pytest.raises(ValueError, match="must be greater than"):
            chunk_audio(str(wav), "session-1")


# ── chunk_audio: boundary math ────────────────────────────────────────────────


class TestChunkBoundaries:
    def test_short_file_single_chunk(self, isolated_settings, tmp_path):
        """Files shorter than one chunk produce exactly one chunk covering
        the full file — no empty tail chunk."""
        wav = tmp_path / "short.wav"
        make_wav(wav, 10)
        chunks = chunk_audio(str(wav), "session-1")

        assert len(chunks) == 1
        assert chunks[0]["index"] == 0
        assert chunks[0]["start_offset_sec"] == 0
        assert chunks[0]["end_offset_sec"] == pytest.approx(10, abs=0.05)

    def test_exact_chunk_duration_single_chunk(self, isolated_settings, tmp_path):
        """A file exactly one chunk long must NOT produce a redundant
        overlapping tail chunk (regression for the ceil(total/step) bug)."""
        wav = tmp_path / "exact.wav"
        make_wav(wav, settings.CHUNK_DURATION_SECONDS)
        chunks = chunk_audio(str(wav), "session-1")

        assert len(chunks) == 1
        assert chunks[0]["start_offset_sec"] == 0
        assert chunks[0]["end_offset_sec"] == pytest.approx(
            settings.CHUNK_DURATION_SECONDS, abs=0.05
        )

    def test_overlap_offsets_default_settings(self, isolated_settings, tmp_path):
        """125s file with 60s/5s config -> chunks [0,60) [55,115) [110,125)."""
        wav = tmp_path / "long.wav"
        make_wav(wav, 125)
        chunks = chunk_audio(str(wav), "session-1")

        assert len(chunks) == 3
        assert [c["start_offset_sec"] for c in chunks] == [0, 55, 110]
        assert [c["end_offset_sec"] for c in chunks] == pytest.approx(
            [60, 115, 125], abs=0.05
        )

    def test_exact_multiple_of_step_no_stub(
        self, isolated_settings, tmp_path, monkeypatch
    ):
        """110s file with 60s/5s config (step=55) -> 2 chunks, no 5s stub.
        Regression for ceil(total/step) emitting [110,115) garbage."""
        wav = tmp_path / "multiple.wav"
        make_wav(wav, 110)
        chunks = chunk_audio(str(wav), "session-1")

        assert len(chunks) == 2
        assert chunks[-1]["end_offset_sec"] == pytest.approx(110, abs=0.05)

    def test_custom_duration_overlap(self, isolated_settings, tmp_path, monkeypatch):
        monkeypatch.setattr(settings, "CHUNK_DURATION_SECONDS", 30)
        monkeypatch.setattr(settings, "CHUNK_OVERLAP_SECONDS", 5)
        wav = tmp_path / "custom.wav"
        make_wav(wav, 65)
        chunks = chunk_audio(str(wav), "session-1")

        # step = 25 -> [0,30) [25,55) [50,65)
        assert len(chunks) == 3
        assert [c["start_offset_sec"] for c in chunks] == [0, 25, 50]
        assert [c["end_offset_sec"] for c in chunks] == pytest.approx(
            [30, 55, 65], abs=0.05
        )

    @pytest.mark.parametrize(
        "total_sec",
        [1, 5, 30, 59, 60, 61, 100, 110, 115, 125, 170, 200, 600],
    )
    def test_chunk_count_matches_reference_formula(
        self, isolated_settings, tmp_path, total_sec
    ):
        """Chunk count equals the reference formula for a spread of durations."""
        wav = tmp_path / f"f{total_sec}.wav"
        make_wav(wav, total_sec)
        chunks = chunk_audio(str(wav), "session-1")

        expected = expected_chunks(
            total_sec,
            settings.CHUNK_DURATION_SECONDS,
            settings.CHUNK_OVERLAP_SECONDS,
        )
        assert len(chunks) == expected

    @pytest.mark.parametrize(
        "total_sec",
        [10, 60, 110, 125, 200],
    )
    def test_chunks_cover_full_file(self, isolated_settings, tmp_path, total_sec):
        """Last chunk always ends at the true file duration (full coverage)."""
        wav = tmp_path / f"cov{total_sec}.wav"
        make_wav(wav, total_sec)
        chunks = chunk_audio(str(wav), "session-1")

        assert chunks[0]["start_offset_sec"] == 0
        assert chunks[-1]["end_offset_sec"] == pytest.approx(total_sec, abs=0.05)
        # No chunk may start at or past the end of the file
        for c in chunks:
            assert c["start_offset_sec"] < total_sec


# ── chunk_audio: artifacts on disk ────────────────────────────────────────────


class TestChunkArtifacts:
    def test_chunk_dir_created(self, isolated_settings, tmp_path):
        wav = tmp_path / "in.wav"
        make_wav(wav, 100)
        chunk_audio(str(wav), "sess-art")

        chunk_dir = settings.PROCESSED_DIR / "sess-art" / "chunks"
        assert chunk_dir.is_dir()

    def test_chunk_files_exist_and_valid_wav(self, isolated_settings, tmp_path):
        wav = tmp_path / "in.wav"
        make_wav(wav, 125)
        chunks = chunk_audio(str(wav), "sess-art")

        for c in chunks:
            path = c["chunk_path"]
            assert path.startswith(str(settings.PROCESSED_DIR))
            p = __import__("pathlib").Path(path)
            assert p.exists()
            assert p.stat().st_size > 44  # WAV header + at least silence
            # Real playback duration of the exported slice matches the
            # descriptor (within encoding tolerance)
            actual = wav_duration_sec(str(p))
            expected = c["end_offset_sec"] - c["start_offset_sec"]
            assert actual == pytest.approx(expected, abs=0.1)

    def test_chunk_descriptor_keys(self, isolated_settings, tmp_path):
        wav = tmp_path / "in.wav"
        make_wav(wav, 100)
        chunks = chunk_audio(str(wav), "sess-keys")

        assert set(chunks[0].keys()) == {
            "index",
            "start_offset_sec",
            "end_offset_sec",
            "chunk_path",
        }
        assert isinstance(chunks[0]["index"], int)

    def test_chunks_do_not_overlap_more_than_configured(
        self, isolated_settings, tmp_path
    ):
        """Consecutive chunks may only overlap by the configured window."""
        wav = tmp_path / "in.wav"
        make_wav(wav, 200)
        chunks = chunk_audio(str(wav), "sess-ov")

        for a, b in zip(chunks, chunks[1:]):
            overlap = a["end_offset_sec"] - b["start_offset_sec"]
            assert overlap <= settings.CHUNK_OVERLAP_SECONDS + 0.1
            assert overlap >= 0


# ── clean_chunks ──────────────────────────────────────────────────────────────


class TestCleanChunks:
    def test_removes_chunk_dir(self, isolated_settings, tmp_path):
        wav = tmp_path / "in.wav"
        make_wav(wav, 100)
        chunk_audio(str(wav), "sess-clean")

        chunk_dir = settings.PROCESSED_DIR / "sess-clean" / "chunks"
        assert chunk_dir.is_dir()

        clean_chunks("sess-clean")
        assert not chunk_dir.exists()
        # Parent session dir survives (other artifacts may live there)
        assert (settings.PROCESSED_DIR / "sess-clean").is_dir()

    def test_no_error_when_missing(self, isolated_settings):
        clean_chunks("no-such-session")
