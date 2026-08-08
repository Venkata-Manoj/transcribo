# Transcribo 🎤

**Local-first AI audio pipeline** — upload audio, get transcripts, summaries, Telugu explanations in English letters, and downloadable exports (TXT/DOCX/PDF).

Built for single-user local use. No sign-in, no cloud storage, no complexity.

[![CI - Lint](https://github.com/Venkata-Manoj/transcribo/actions/workflows/ci.yml/badge.svg)](https://github.com/Venkata-Manoj/transcribo/actions/workflows/ci.yml)
[![Tests](https://github.com/Venkata-Manoj/transcribo/actions/workflows/ci.yml/badge.svg?job=test)](https://github.com/Venkata-Manoj/transcribo/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Groq](https://img.shields.io/badge/powered_by-Groq-F55036)](https://groq.com)

---

## ✨ Features

| Capability | Detail |
|------------|--------|
| **Audio Input** | MP3, WAV, M4A, AAC, OGG, FLAC + more via ffmpeg |
| **Transcription** | Groq Whisper API (whisper-large-v3-turbo) |
| **Smart Chunking** | Overlapping 60s chunks with dedup merge — no lost words |
| **Summary** | Concise English summary of the audio content |
| **Telugu Explanation** | Meaning explained in Telugu using English letters (Roman transliteration) |
| **Editable Transcript** | Edit before final LLM processing |
| **Exports** | TXT, DOCX, PDF — timestamps on a separate page |
| **UI** | Glassmorphism design, drag-and-drop, auto-process, progress bar |

---

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone <your-repo-url>
cd transcribo
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add Your Groq API Key

```bash
cp .env.example .env
```

Edit `.env` and set your key:

```
GROQ_API_KEY=gsk_your_key_here
```

Get a free key at [console.groq.com/keys](https://console.groq.com/keys).

### 3. Run

```bash
source .venv/bin/activate
python -m backend.main
```

Open **http://localhost:8000** in your browser.

### 4. Run with Docker (containerized)

```bash
# Build & start (uses .env for GROQ_API_KEY, persists data/ and logs/)
docker compose up -d --build
```

- Open **http://localhost:8000**
- Stop: `docker compose down`
- Data (`data/`) and logs (`logs/`) persist in named volumes across restarts
- Health check: `docker inspect --format='{{.State.Health.Status}}' transcribo` → `healthy`
- No Docker Compose? Build and run directly:

```bash
docker build -t transcribo .
docker run -d --name transcribo \
  -p 8000:8000 \
  --env-file .env \
  -v transcribo_data:/app/data \
  -v transcribo_logs:/app/logs \
  transcribo
```

> The image installs `ffmpeg` automatically — no host system dependency needed.

---

## 📁 Project Structure

```
transcribo/
├── app/                        # Frontend
│   └── ui/index.html           # Glassmorphism UI
├── backend/
│   ├── config/settings.py      # Configuration from .env
│   ├── main.py                 # FastAPI app + API routes
│   └── services/
│       ├── audio_convert/      # ffmpeg conversion to WAV
│       ├── chunking/           # Overlapping audio chunks
│       ├── transcription/      # Groq speech-to-text
│       ├── merge/              # Transcript dedup & merge
│       ├── summary/            # Groq LLM → summary + Telugu
│       └── export/             # TXT/DOCX/PDF generation
├── data/
│   ├── uploads/                # Raw uploads (temp)
│   ├── processed/              # Converted files & chunks
│   └── exports/                # Generated export files
├── logs/                       # Application logs
├── tests/                      # Test suite
├── .env.example                # Environment template
├── Dockerfile                  # Container image (includes ffmpeg)
├── docker-compose.yml          # Local deployment (data/logs volumes)
├── requirements.txt
└── README.md
```

---

## 🎯 How It Works

1. **Upload** — Drag & drop or select an audio file (up to 200 MB)
2. **Convert** — ffmpeg normalizes to 16kHz mono WAV
3. **Chunk** — Split into 60s segments with 5s overlap
4. **Transcribe** — Each chunk sent to Groq Whisper API
5. **Merge** — Transcripts stitched together, overlap deduplicated
6. **Summarize** — Groq LLM generates summary, key points, Telugu explanation
7. **Export** — Download as TXT, DOCX, or PDF (timestamps on separate page)

---

## 🔧 Configuration

All settings in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | — | Groq API key (required) |
| `TRANSCRIPTION_MODEL` | whisper-large-v3-turbo | Groq STT model |
| `LLM_MODEL` | llama-3.3-70b-versatile | Groq LLM for summarization |
| `CHUNK_DURATION_SECONDS` | 60 | Audio chunk length |
| `CHUNK_OVERLAP_SECONDS` | 5 | Overlap between chunks |
| `TARGET_SAMPLE_RATE` | 16000 | WAV sample rate (Hz) |
| `FILE_RETENTION_DAYS` | 30 | Auto-cleanup age |

---

## 🧪 Testing

```bash
source .venv/bin/activate
python -m pytest tests/ -v
```

---

## 📦 Dependencies

- **FastAPI** + **Uvicorn** — Web server
- **Groq** — Speech-to-text + LLM API
- **Pydub** + **ffmpeg** — Audio processing
- **python-docx** — DOCX export
- **fpdf2** — PDF export

---

## 📝 License

MIT — free to use, modify, and share.

---