"""Audio Conversion Service — converts various formats to standard WAV."""

import logging
import subprocess
from pathlib import Path

from backend.config.settings import settings

logger = logging.getLogger("audio-studio.convert")

SUPPORTED_INPUT_FORMATS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".ogg",
    ".webm",
    ".mp4",
    ".flac",
}


def convert_to_wav(input_path_str: str, session_id: str) -> str:
    """Convert audio to 16kHz mono WAV using ffmpeg. Returns path to converted file."""
    input_path = Path(input_path_str)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if input_path.suffix.lower() not in SUPPORTED_INPUT_FORMATS:
        raise ValueError(
            f"Unsupported format: {input_path.suffix}. "
            f"Supported: {SUPPORTED_INPUT_FORMATS}"
        )

    session_dir = settings.PROCESSED_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    output_path = session_dir / "converted.wav"

    cmd = [
        "ffmpeg",
        "-y",  # Overwrite output
        "-i",
        str(input_path),
        "-ar",
        str(settings.TARGET_SAMPLE_RATE),  # Sample rate
        "-ac",
        str(settings.TARGET_CHANNELS),  # Mono
        "-f",
        "wav",
        str(output_path),
    ]

    logger.info(f"Converting {input_path} -> {output_path}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    if result.returncode != 0:
        error_msg = result.stderr.strip() or "Unknown conversion error"
        logger.error(f"FFmpeg conversion failed: {error_msg}")
        raise RuntimeError(f"Audio conversion failed: {error_msg}")

    if not output_path.exists():
        raise RuntimeError("Conversion produced no output file")

    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"Conversion OK: {output_path} ({size_mb:.1f} MB)")

    return str(output_path)
