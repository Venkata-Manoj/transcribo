"""
Audio Chunking Service

Splits large audio files into smaller overlapping chunks suitable for
parallel transcription, then cleans up chunk artifacts after processing.

Overlap strategy:
  Each chunk starts at index * step seconds, where
  step = CHUNK_DURATION_SECONDS - CHUNK_OVERLAP_SECONDS.

  Example (60 s chunks, 5 s overlap -> step = 55 s):
    Chunk 0: [  0,  60)
    Chunk 1: [ 55, 115)
    Chunk 2: [110, 170)
    …
"""

import math
import shutil
from pathlib import Path
from typing import Any

from pydub import AudioSegment

from backend.config.settings import settings

# ── pydub ffmpeg configuration ───────────────────────────────────────────────
AudioSegment.converter = "/usr/bin/ffmpeg"
AudioSegment.ffprobe = "/usr/bin/ffprobe"


def _ensure_chunk_dir(session_id: str) -> Path:
    """Create and return the per-session chunk directory."""
    chunk_dir = settings.PROCESSED_DIR / session_id / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    return chunk_dir


def _export_chunk(
    segment: AudioSegment,
    chunk_dir: Path,
    index: int,
    start_ms: int,
    end_ms: int,
) -> Path:
    """Export a single chunk segment to a WAV file in *chunk_dir*."""
    chunk_path = chunk_dir / f"chunk_{index:04d}.wav"
    # Export as WAV (universal, uncompressed, fast to read back)
    segment.export(str(chunk_path), format="wav")
    return chunk_path


def chunk_audio(file_path: str, session_id: str) -> list[dict[str, Any]]:
    """
    Split an audio file into overlapping chunks.

    Parameters
    ----------
    file_path : str
        Absolute or relative path to the source audio file.
    session_id : str
        Unique session identifier. Chunks are stored under
        ``<PROCESSED_DIR>/<session_id>/chunks/``.

    Returns
    -------
    list[dict]
        A list of chunk descriptors, each containing:
            - index           : int  — zero-based chunk index
            - start_offset_sec : float — start time in seconds (relative to
                                 original file)
            - end_offset_sec   : float — end time in seconds
            - chunk_path       : str   — absolute path to the exported WAV file

    Raises
    ------
    FileNotFoundError
        If *file_path* does not exist.
    """
    src = Path(file_path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    # ── load audio ────────────────────────────────────────────────────────
    audio: AudioSegment = AudioSegment.from_file(str(src))
    total_duration_ms = len(audio)
    total_duration_sec = total_duration_ms / 1000.0

    duration_sec = settings.CHUNK_DURATION_SECONDS
    overlap_sec = settings.CHUNK_OVERLAP_SECONDS
    step_sec = duration_sec - overlap_sec

    if step_sec <= 0:
        raise ValueError(
            f"CHUNK_DURATION_SECONDS ({duration_sec}) must be greater than "
            f"CHUNK_OVERLAP_SECONDS ({overlap_sec})"
        )

    # ── compute number of chunks ──────────────────────────────────────────
    # Chunk i covers [i*step, i*step + duration). We need the last chunk to
    # reach the end of the file, so count = ceil((total - duration) / step) + 1.
    # (max(1, ...) guards files shorter than one chunk; this also avoids
    # emitting a redundant pure-overlap tail chunk when the file length is an
    # exact multiple of the step.)
    num_chunks = max(1, math.ceil((total_duration_sec - duration_sec) / step_sec) + 1)

    chunk_dir = _ensure_chunk_dir(session_id)
    chunks: list[dict[str, Any]] = []

    for i in range(num_chunks):
        start_sec = i * step_sec
        end_sec = min(start_sec + duration_sec, total_duration_sec)

        # Guard against a zero-length final chunk (shouldn't happen, but be safe)
        if start_sec >= total_duration_sec:
            break

        start_ms = int(start_sec * 1000)
        end_ms = int(end_sec * 1000)

        segment = audio[start_ms:end_ms]
        chunk_path = _export_chunk(segment, chunk_dir, i, start_ms, end_ms)

        chunks.append(
            {
                "index": i,
                "start_offset_sec": start_sec,
                "end_offset_sec": end_sec,
                "chunk_path": str(chunk_path.resolve()),
            }
        )

    return chunks


def clean_chunks(session_id: str) -> None:
    """
    Remove all chunk files for a given session.

    Deletes the entire ``<PROCESSED_DIR>/<session_id>/chunks/`` directory
    along with its contents. Does **not** remove the parent session
    directory, which may still hold other processed artifacts.

    It is safe to call this function even if the directory does not exist
    (no error is raised).
    """
    chunk_dir = settings.PROCESSED_DIR / session_id / "chunks"
    if chunk_dir.exists():
        shutil.rmtree(str(chunk_dir))
