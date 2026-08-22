# ── Stage 1: build ────────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# System deps for torch + sentence-transformers on slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ git curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency manifest first for layer caching
COPY pyproject.toml ./
# Dummy package to allow pip install -e . without full source
RUN mkdir -p app && touch app/__init__.py

# Install all deps (no dev extras)
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -e "."

# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source
COPY app/ ./app/
COPY chunking/ ./chunking/

# Non-root user for security
RUN useradd -m -u 1000 appuser
USER appuser

# Qdrant URL defaults to external Docker service; override via env
ENV QDRANT_URL=http://qdrant:6333
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

# Pre-download model weights at build time so the container starts fast.
# Comment this out if you prefer smaller images and are okay with ~60 s cold start.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
    SentenceTransformer('intfloat/multilingual-e5-large'); \
    CrossEncoder('cross-encoder/nli-deberta-v3-base')" || true

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
