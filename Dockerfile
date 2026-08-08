# CoDirector AI — Multi-stage Docker build (Python 3.10 + FFmpeg)
#
# Stage 1 (builder): install Python dependencies into a dedicated venv.
# Stage 2 (runtime): slim image with FFmpeg + venv only, so the final image
# stays small and layer-cached across CI/CD image tags.

# ---------- Stage 1: build Python venv --------------------------------------
FROM python:3.10-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ---------- Stage 2: runtime ------------------------------------------------
FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

# System deps: FFmpeg (render engine), curl (healthcheck), git (pip deps from git)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the prebuilt venv from the builder stage, then the source code
COPY --from=builder /opt/venv /opt/venv
COPY . .

# Create writable runtime directories (also bind-mounted via docker-compose)
RUN mkdir -p temp data outputs

EXPOSE 8501

# Healthcheck hits Streamlit's internal health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
