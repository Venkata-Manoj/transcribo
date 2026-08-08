# syntax=docker/dockerfile:1
FROM python:3.12-slim

WORKDIR /app

# Install system dependencies (ffmpeg for audio conversion, ca-certificates for HTTPS)
RUN apt-get update && apt-get install --no-install-recommends -y \
    ffmpeg \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files first (layer caching)
COPY requirements.txt pyproject.toml ./

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY backend/ ./backend/
COPY app/ ./app/

# Create data & log directories (persist via volumes)
RUN mkdir -p /app/data/uploads /app/data/processed /app/data/exports /app/logs

# Health check — verifies the API responds
HEALTHCHECK --interval=60s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5)" || exit 1

EXPOSE 8000

# Run the FastAPI app (no reload — production mode)
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
