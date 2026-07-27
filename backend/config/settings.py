# Transcribo
# Configuration module — loads from .env with sensible defaults

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


class Settings:
    # Groq
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    TRANSCRIPTION_MODEL: str = os.getenv(
        "TRANSCRIPTION_MODEL", "whisper-large-v3-turbo"
    )
    LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

    # Audio processing
    CHUNK_DURATION_SECONDS: int = int(os.getenv("CHUNK_DURATION_SECONDS", "60"))
    CHUNK_OVERLAP_SECONDS: int = int(os.getenv("CHUNK_OVERLAP_SECONDS", "5"))
    TARGET_SAMPLE_RATE: int = int(os.getenv("TARGET_SAMPLE_RATE", "16000"))
    TARGET_CHANNELS: int = int(os.getenv("TARGET_CHANNELS", "1"))

    # Retention
    FILE_RETENTION_DAYS: int = int(os.getenv("FILE_RETENTION_DAYS", "30"))

    # Paths
    UPLOAD_DIR: Path = ROOT_DIR / "data" / "uploads"
    PROCESSED_DIR: Path = ROOT_DIR / "data" / "processed"
    EXPORTS_DIR: Path = ROOT_DIR / "data" / "exports"
    LOG_DIR: Path = ROOT_DIR / "logs"

    # Server
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # Allowed audio extensions
    ALLOWED_EXTENSIONS: set = {
        ".mp3",
        ".wav",
        ".m4a",
        ".aac",
        ".ogg",
        ".webm",
        ".mp4",
        ".flac",
    }
    MAX_UPLOAD_SIZE_MB: int = 200

    def __init__(self):
        # Ensure directories exist
        for d in [self.UPLOAD_DIR, self.PROCESSED_DIR, self.EXPORTS_DIR, self.LOG_DIR]:
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
