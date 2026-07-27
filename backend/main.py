"""FastAPI application — Transcribo main entry point."""

import logging
import os
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from backend.config.settings import settings

# ─── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(settings.LOG_DIR / "app.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("audio-studio")

# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(title="Transcribo", version="1.0.0")

# In-memory session store
sessions: dict[str, dict] = {}


def _get_session(session_id: str) -> dict:
    """Get or create a processing session."""
    if session_id not in sessions:
        sessions[session_id] = {
            "id": session_id,
            "status": "idle",
            "progress": 0.0,
            "stage": "",
            "file_name": "",
            "file_path": "",
            "converted_path": "",
            "chunks": [],
            "transcript_data": [],
            "merged_text": "",
            "summary": "",
            "key_points": [],
            "telugu_explanation": "",
            "timestamps": [],
            "exports": {},
            "error": "",
            "created_at": datetime.now().isoformat(),
            "session_dir": settings.PROCESSED_DIR / session_id,
        }
    return sessions[session_id]


def _update_progress(session: dict, progress: float, stage: str):
    """Update session progress."""
    session["progress"] = min(round(progress, 2), 100.0)
    session["stage"] = stage
    logger.info(f"Session {session['id']}: {stage} ({progress:.0f}%)")


# ─── API Routes ───────────────────────────────────────────────────────────────


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/upload")
async def upload_audio(file: UploadFile = File(...)):
    """Upload an audio file and start processing."""
    # Validate extension
    ext = Path(file.filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext}'. "
                f"Supported: {', '.join(settings.ALLOWED_EXTENSIONS)}"
            ),
        )

    # Validate size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.MAX_UPLOAD_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=(
                f"File too large ({size_mb:.1f} MB). "
                f"Maximum: {settings.MAX_UPLOAD_SIZE_MB} MB."
            ),
        )

    # Create session
    session_id = uuid.uuid4().hex[:12]
    session = _get_session(session_id)
    session_dir = session["session_dir"]
    session_dir.mkdir(parents=True, exist_ok=True)

    # Save file
    file_path = session_dir / f"{session_id}{ext}"
    file_path.write_bytes(content)
    session["file_path"] = str(file_path)
    session["file_name"] = file.filename
    session["status"] = "uploaded"

    _update_progress(session, 5, "Upload complete")

    return {
        "session_id": session_id,
        "file_name": file.filename,
        "file_size_mb": round(size_mb, 2),
        "message": "File uploaded successfully. Use /api/process to start.",
    }


@app.post("/api/process/{session_id}")
async def process_audio(session_id: str, auto: bool = Form(True)):
    """Run the full processing pipeline."""
    session = _get_session(session_id)

    if session["status"] in ("processing", "completed"):
        return JSONResponse(
            content={"session_id": session_id, "status": session["status"]}
        )

    # Lazy imports — services are loaded when needed
    try:
        # ─── Step 1: Convert to WAV ─────────────────────────────────────
        session["status"] = "processing"
        _update_progress(session, 10, "Converting audio")

        from backend.services.audio_convert.service import convert_to_wav

        converted = convert_to_wav(session["file_path"], session_id)
        session["converted_path"] = converted
        _update_progress(session, 20, "Conversion done")

        # ─── Step 2: Chunk ──────────────────────────────────────────────
        _update_progress(session, 25, "Chunking audio")
        from backend.services.chunking.service import chunk_audio

        chunks = chunk_audio(converted, session_id)
        session["chunks"] = chunks
        _update_progress(session, 35, f"Created {len(chunks)} chunks")

        # ─── Step 3: Transcribe ─────────────────────────────────────────
        _update_progress(session, 40, "Transcribing")
        from backend.services.transcription.service import batch_transcribe

        transcript_data = batch_transcribe(chunks, session_id)
        session["transcript_data"] = transcript_data
        _update_progress(session, 65, "Transcription complete")

        # ─── Step 4: Merge ──────────────────────────────────────────────
        _update_progress(session, 70, "Merging transcript")
        from backend.services.merge.service import merge_transcripts

        merged = merge_transcripts(transcript_data)
        session["merged_text"] = merged["full_text"]
        session["timestamps"] = merged["timestamps"]
        _update_progress(session, 80, "Transcript ready")

        # ─── Step 5: Summarize ──────────────────────────────────────────
        _update_progress(session, 85, "Generating summary")
        from backend.services.summary.service import generate_summary

        summary_data = generate_summary(merged["full_text"])
        session["summary"] = summary_data["summary"]
        session["key_points"] = summary_data["key_points"]
        session["telugu_explanation"] = summary_data["telugu_explanation"]
        _update_progress(session, 95, "Summary ready")

        # ─── Done ───────────────────────────────────────────────────────
        session["status"] = "completed"
        _update_progress(session, 100, "Complete")

        return JSONResponse(
            content={
                "session_id": session_id,
                "status": "completed",
                "summary": session["summary"],
                "key_points": session["key_points"],
                "telugu_explanation": session["telugu_explanation"],
                "transcript": session["merged_text"],
                "timestamps": session["timestamps"],
            }
        )

    except Exception as e:
        session["status"] = "error"
        session["error"] = str(e)
        logger.exception(f"Session {session_id} failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/status/{session_id}")
async def get_status(session_id: str):
    """Get current processing status."""
    session = _get_session(session_id)
    return {
        "session_id": session_id,
        "status": session["status"],
        "progress": session["progress"],
        "stage": session["stage"],
        "error": session.get("error", ""),
    }


@app.get("/api/result/{session_id}")
async def get_result(session_id: str):
    """Get the full processing result."""
    session = _get_session(session_id)
    if session["status"] != "completed":
        raise HTTPException(400, "Processing not completed yet.")
    return {
        "session_id": session_id,
        "transcript": session["merged_text"],
        "summary": session["summary"],
        "key_points": session["key_points"],
        "telugu_explanation": session["telugu_explanation"],
        "timestamps": session["timestamps"],
    }


@app.post("/api/update-transcript/{session_id}")
async def update_transcript(session_id: str, transcript: str = Form(...)):
    """Update the transcript before LLM processing."""
    session = _get_session(session_id)
    if session["status"] not in ("idle", "uploaded", "completed"):
        raise HTTPException(400, "Cannot edit transcript during processing.")
    session["merged_text"] = transcript

    # Re-summarize with edited transcript
    if transcript.strip():
        from backend.services.summary.service import generate_summary

        summary_data = generate_summary(transcript)
        session["summary"] = summary_data["summary"]
        session["key_points"] = summary_data["key_points"]
        session["telugu_explanation"] = summary_data["telugu_explanation"]

    return {"status": "updated", "summary": session["summary"]}


@app.post("/api/export/{session_id}")
async def export_audio(
    session_id: str,
    formats: str = Form("txt,docx,pdf"),
):
    """Generate export files."""
    session = _get_session(session_id)
    if session["status"] != "completed":
        raise HTTPException(400, "Processing not completed yet.")

    fmt_list = [f.strip() for f in formats.split(",") if f.strip()]

    from backend.services.export.service import export_all

    exports = export_all(
        transcript=session["merged_text"],
        summary=session["summary"],
        key_points=session["key_points"],
        telugu_explanation=session["telugu_explanation"],
        timestamps=session["timestamps"],
        formats=fmt_list,
    )
    session["exports"] = exports
    return {"session_id": session_id, "exports": exports}


@app.get("/api/download/{session_id}/{fmt}")
async def download(session_id: str, fmt: str):
    """Download an export file."""
    session = _get_session(session_id)
    file_path = session.get("exports", {}).get(fmt)
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(404, f"Export not found for format '{fmt}'.")
    media_type_map = {
        "txt": "text/plain",
        "docx": (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
        "pdf": "application/pdf",
    }
    return FileResponse(
        path=file_path,
        filename=f"transcript_{session.get('file_name', session_id)}.{fmt}",
        media_type=media_type_map.get(fmt, "application/octet-stream"),
    )


# ─── Frontend ────────────────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main UI."""
    html_path = Path(__file__).resolve().parent.parent / "app" / "ui" / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Transcribo</h1><p>UI not built yet.</p>")


# ─── Startup ────────────────────────────────────────────────────────────


@app.on_event("startup")
async def startup():
    logger.info("Transcribo starting...")
    logger.info(f"GROQ_API_KEY set: {bool(settings.GROQ_API_KEY)}")
    if not settings.GROQ_API_KEY:
        logger.warning("GROQ_API_KEY not set! Transcription and LLM will fail.")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host=settings.HOST, port=settings.PORT, reload=True)
