"""
Transcribo — Groq Transcription Service

Transcribes audio chunks using Groq's speech-to-text API (Whisper).
Provides per-chunk transcription and batch processing with progress
reporting and automatic retry with exponential backoff.

Usage:
    >>> from backend.services.transcription import transcribe_chunk, batch_transcribe

    >>> result = transcribe_chunk(chunk_path="/path/to/chunk.wav", chunk_index=0)
    >>> result
    {
        "chunk_index": 0,
        "text": "Hello world",
        "segments": [{"start": 0.0, "end": 1.5, "text": "Hello world"}],
    }

    >>> results = batch_transcribe(
    ...     chunks=[{"chunk_path": "...", "chunk_index": 0}, ...],
    ...     session_id="abc123",
    ...     progress_callback=lambda done, total: print(f"{done}/{total}"),
    ... )
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional

import groq

from backend.config.settings import settings

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RETRY_MAX_ATTEMPTS = 3
"""Number of times to retry a failed transcription request."""

RETRY_BASE_DELAY_S = 2.0
"""Initial delay (seconds) before the first retry; doubles each attempt."""

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

_client: Optional[groq.Groq] = None


def _get_client() -> groq.Groq:
    """Return a lazily-initialised Groq client singleton.

    The client is created once and reused for all subsequent calls.  The
    API key is read from the project settings at creation time.

    Raises
    ------
    RuntimeError
        If ``settings.GROQ_API_KEY`` is empty or ``None``.
    """
    global _client
    if _client is not None:
        return _client

    api_key = settings.GROQ_API_KEY
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set.  "
            "Add it to your .env file or export it as an environment variable."
        )

    _client = groq.Groq(api_key=api_key)
    logger.debug("Groq client initialised")
    return _client


# ---------------------------------------------------------------------------
# Transcription helpers
# ---------------------------------------------------------------------------


def _build_transcription_payload(chunk_path: str) -> dict:
    """Build keyword arguments for ``client.audio.transcriptions.create()``.

    Parameters
    ----------
    chunk_path : str
        Absolute or relative path to the audio chunk file.

    Returns
    -------
    dict
        Keyword arguments ready to be unpacked into the create call.
    """
    return {
        "model": settings.TRANSCRIPTION_MODEL,
        "file": ("chunk.wav", Path(chunk_path).read_bytes(), "audio/wav"),
        "response_format": "verbose_json",
        "timestamp_granularities": ["segment"],
        "language": None,
        "temperature": 0.0,
    }


def _retry_with_backoff(
    fn, max_attempts: int = RETRY_MAX_ATTEMPTS
) -> groq.types.audio.Transcription:
    """Call *fn* repeatedly with exponential backoff on failure.

    Parameters
    ----------
    fn : callable
        Zero-argument callable that returns a Groq ``Transcription``.
    max_attempts : int
        Maximum number of attempts before giving up (default 3).

    Returns
    -------
    groq.types.audio.Transcription
        The successful transcription response.

    Raises
    ------
    groq.RateLimitError
        If the API rate-limit is exceeded on every attempt.
    groq.APIError
        If the API returns an error on every attempt (non-rate-limit).
    RuntimeError
        If all retry attempts are exhausted.
    """
    last_exception: Optional[Exception] = None

    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except groq.RateLimitError as exc:
            last_exception = exc
            delay = RETRY_BASE_DELAY_S * (2 ** (attempt - 1))
            logger.warning(
                "Rate limited on attempt %d/%d — retrying in %.1fs",
                attempt,
                max_attempts,
                delay,
            )
            time.sleep(delay)
        except (groq.APIError, groq.APITimeoutError, groq.APIConnectionError) as exc:
            last_exception = exc
            delay = RETRY_BASE_DELAY_S * (2 ** (attempt - 1))
            logger.warning(
                "Groq API error on attempt %d/%d: %s — retrying in %.1fs",
                attempt,
                max_attempts,
                exc,
                delay,
            )
            time.sleep(delay)

    # All attempts exhausted
    raise RuntimeError(
        f"Transcription failed after {max_attempts} attempts. "
        f"Last error: {last_exception}"
    ) from last_exception


def _normalise_segments(response) -> list[dict]:
    """Extract and normalise segments from a Groq transcription response.

    When ``response_format="verbose_json"`` is used, the response may
    include a ``segments`` list.  Each segment is a dict (or pydantic
    model) with at least ``start``, ``end``, and ``text`` keys.

    Parameters
    ----------
    response : groq.types.audio.Transcription
        The raw response from the Groq API.

    Returns
    -------
    list[dict]
        Normalised segments, each as ``{"start": float, "end": float, "text": str}``.
    """
    # Pydantic v2 with extra='allow' populates extra fields as dict items
    # when accessed via model_dump(); raw attribute access also works.
    raw_segments = getattr(response, "segments", None)

    if not raw_segments:
        # Fallback: create a single segment from the full text
        return [{"start": 0.0, "end": 0.0, "text": response.text}]

    normalised = []
    for seg in raw_segments:
        # seg may be a pydantic model or a plain dict
        if isinstance(seg, dict):
            normalised.append(
                {
                    "start": float(seg.get("start", 0)),
                    "end": float(seg.get("end", 0)),
                    "text": seg.get("text", ""),
                }
            )
        else:
            normalised.append(
                {
                    "start": float(getattr(seg, "start", 0)),
                    "end": float(getattr(seg, "end", 0)),
                    "text": str(getattr(seg, "text", "")),
                }
            )

    return normalised


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def transcribe_chunk(chunk_path: str, chunk_index: int) -> dict:
    """Transcribe a single audio chunk via the Groq API.

    The chunk file is read into memory and sent to the Groq transcription
    endpoint.  The request is retried up to ``RETRY_MAX_ATTEMPTS`` (3)
    times with exponential backoff on rate-limit or API errors.

    Parameters
    ----------
    chunk_path : str
        Path to the audio chunk file (e.g. ``/data/chunks/0000.wav``).
    chunk_index : int
        Ordinal index of this chunk in the overall session (used for
        assembling the final transcription in order).

    Returns
    -------
    dict
        A dictionary with keys:

        - **chunk_index** (int): The index provided on input.
        - **text** (str): The transcribed text for this chunk.
        - **segments** (list[dict]): Timestamped segments, each with
          ``start`` (float, seconds), ``end`` (float, seconds), and
          ``text`` (str).

    Raises
    ------
    FileNotFoundError
        If *chunk_path* does not exist.
    RuntimeError
        If the API key is missing or all retry attempts fail.
    groq.BadRequestError
        If the audio file is empty, unsupported format, or too large.
    """
    chunk_path = str(chunk_path)

    # Validate the file exists before spending an API call
    if not Path(chunk_path).is_file():
        raise FileNotFoundError(f"Audio chunk not found: {chunk_path}")

    client = _get_client()
    payload = _build_transcription_payload(chunk_path)

    logger.info(
        "Transcribing chunk %d (%s) with model=%s",
        chunk_index,
        Path(chunk_path).name,
        settings.TRANSCRIPTION_MODEL,
    )

    def _do_transcribe():
        return client.audio.transcriptions.create(**payload)

    response = _retry_with_backoff(_do_transcribe)

    segments = _normalise_segments(response)

    result = {
        "chunk_index": chunk_index,
        "text": response.text,
        "segments": segments,
    }

    logger.debug(
        "Chunk %d transcribed: %d chars, %d segments",
        chunk_index,
        len(response.text),
        len(segments),
    )

    return result


def batch_transcribe(
    chunks: list[dict],
    session_id: str,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> list[dict]:
    """Transcribe a list of audio chunks sequentially.

    Each chunk dict must contain at least ``chunk_path`` and
    ``chunk_index`` keys.  Chunks are processed one at a time.  If a
    single chunk fails after all retries the error is caught and
    recorded in the result so that partial progress is not lost.

    Parameters
    ----------
    chunks : list[dict]
        Each dict should have:

        - ``chunk_path`` (str): Path to the audio chunk file.
        - ``chunk_index`` (int): Ordinal index of this chunk.
        - Other keys (if any) are ignored.
    session_id : str
        Opaque identifier for the overall transcription session; used
        exclusively for logging context.
    progress_callback : Callable[[int, int], None] or None
        Optional callback invoked after each chunk completes.  Receives
        ``(completed_count, total_count)``.

    Returns
    -------
    list[dict]
        One result per chunk (in order), each as returned by
        :func:`transcribe_chunk`.  On failure the result dict contains
        the keys ``chunk_index``, ``error`` (the exception message),
        and ``text`` (empty string).

    Raises
    ------
    ValueError
        If *chunks* is empty.
    """
    if not chunks:
        raise ValueError("No chunks to transcribe — 'chunks' list is empty")

    total = len(chunks)
    results: list[dict] = []

    logger.info(
        "Batch transcribe started — session=%s, chunks=%d, model=%s",
        session_id,
        total,
        settings.TRANSCRIPTION_MODEL,
    )

    for idx, chunk in enumerate(chunks):
        chunk_path = chunk.get("chunk_path", "")
        chunk_index = chunk.get("chunk_index", idx)

        try:
            result = transcribe_chunk(
                chunk_path=chunk_path,
                chunk_index=chunk_index,
            )
        except Exception as exc:
            logger.error(
                "Chunk %d failed in session %s: %s",
                chunk_index,
                session_id,
                exc,
            )
            result = {
                "chunk_index": chunk_index,
                "text": "",
                "segments": [],
                "error": str(exc),
            }

        results.append(result)

        if progress_callback is not None:
            progress_callback(len(results), total)

    logger.info(
        "Batch transcribe finished — session=%s, completed=%d/%d",
        session_id,
        len([r for r in results if "error" not in r]),
        total,
    )

    return results
