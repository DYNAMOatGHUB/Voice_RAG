# Voice-Enabled Tamil RAG — HH Goa 2026 Open Trials Task 2

A single-pass, voice-in / JSON-out Retrieval-Augmented Generation system over Tamil MS MARCO passages.

## Stack

| Layer | Technology |
|---|---|
| STT | Sarvam `saaras:v3-realtime` (`stream_type=fast`) |
| Embedding | `intfloat/multilingual-e5-large` (CPU) |
| Vector DB | Qdrant (self-hosted Docker) |
| Generation | Groq `openai/gpt-oss-20b` |
| Orchestration | LangGraph (stateless linear graph) |
| API | FastAPI POST `/query` |

## Prerequisites

- Python 3.11+
- Docker + Docker Compose
- `SARVAM_API_KEY` and `GROQ_API_KEY`

## Quick Start

```bash
# 1. Clone and enter the repo
cd "Voice RAG"

# 2. Set up secrets
cp .env.example .env
# Edit .env and fill in SARVAM_API_KEY and GROQ_API_KEY

# 3. Start Qdrant
docker compose up -d
# Verify: http://localhost:6333/dashboard

# 4. Install Python deps
pip install -e ".[dev]"

# 5. Ingest Tamil MS MARCO (default 5 000 passages, ~3-5 min on CPU)
python ingest.py
# or for a larger subset:
python ingest.py --rows 20000

# 6. Start the API server
uvicorn app.main:app --reload --port 8000

# 7. Test with a WAV file
curl -X POST http://localhost:8000/query \
     -F "file=@sample_tamil.wav" | python -m json.tool
```

## API

### `POST /query`

**Request:** `multipart/form-data`
- `file` — WAV audio file (16 kHz, 16-bit mono recommended; server accepts any format)

**Response:** JSON
```json
{
  "answer": "...",
  "passages": [
    { "text_tamil": "...", "text_english": "...", "score": 0.87, "is_selected": true }
  ],
  "timings": {
    "ms_stt": 320,
    "ms_embed": 45,
    "ms_retrieve": 12,
    "ms_generate": 890,
    "ms_groundedness": 28,
    "ms_total": 1295
  },
  "metadata": {
    "top_score": 0.87,
    "is_grounded": true,
    "query_tamil": "...",
    "model_used": "openai/gpt-oss-20b"
  },
  "refused": false,
  "refusal_reason": null
}
```

### `GET /health`

Returns Qdrant status and model load state.

## Evaluation

```bash
# Text-mode (no audio files needed) — runs full retrieve+generate pipeline
python eval.py --text-mode --limit 200

# Audio-mode (requires WAV files in eval_audio/)
python eval.py --audio-dir eval_audio/ --limit 200
```

Outputs P50 / P70 / P100 latency per stage, plus MRR and Recall@5 using `is_selected` ground truth.

## Guardrails

Both guardrails are **non-generative** (no second LLM call):

1. **Relevance gate** (pre-generation): refuses if top Qdrant cosine score < `RELEVANCE_THRESHOLD` (default 0.45).
2. **Groundedness gate** (post-generation): refuses if NLI entailment score between top passages and generated answer < `GROUNDEDNESS_THRESHOLD` (default 0.50). Uses `cross-encoder/nli-deberta-v3-base`.

## Latency Notes

- `ms_stt` covers Sarvam WebSocket round-trip (network-dependent, not in 200 ms budget).
- The 200 ms target covers `ms_embed + ms_retrieve + ms_generate` only.
- All stages are individually instrumented; `ms_total` is wall-clock end-to-end.

## Project Structure

```
Voice RAG/
├── .env.example
├── docker-compose.yml
├── pyproject.toml
├── README.md
├── ingest.py          # one-shot indexing script
├── eval.py            # offline evaluation + latency benchmarking
├── app/
│   ├── config.py      # Pydantic settings from .env
│   ├── main.py        # FastAPI app + /query endpoint
│   ├── models.py      # Pydantic request/response schemas
│   ├── pipeline.py    # LangGraph graph (6 nodes, stateless)
│   ├── stt.py         # Sarvam WebSocket client
│   ├── embedder.py    # E5-large singleton
│   ├── retriever.py   # Qdrant client wrapper
│   ├── generator.py   # Groq client wrapper (streaming)
│   └── guardrails.py  # relevance + NLI groundedness checks
├── chunking/
│   ├── fixed.py           # Strategy 1: fixed-size with overlap
│   ├── semantic.py        # Strategy 2: sentence-boundary splitting
│   └── metadata_aware.py  # Strategy 3: tagged with query_type + language
├── data/
│   └── prepare_subset.py  # save Tamil split → parquet
├── scripts/
│   ├── smoke_groq.py      # Day 1: Groq TTFT benchmark (10 runs)
│   ├── smoke_sarvam.py    # Day 1: Sarvam WS latency
│   ├── eval_chunking.py   # Day 5: Recall@3/5 across 3 chunking strategies
│   └── bench_latency.py   # Day 6: 50+ real queries, P50/P70/P100 CSV
└── tests/
    ├── test_guardrails.py
    └── test_pipeline.py
```

---

## Day 1 — Smoke Tests

Run these **before** building anything else to get real latency numbers:

```bash
# Groq: 10 runs, prints TTFT + full-completion min/median/max
python scripts/smoke_groq.py

# Sarvam: streams a 3 s synthetic tone, prints first-chunk → first-partial latency
python scripts/smoke_sarvam.py
# or with a real WAV:
python scripts/smoke_sarvam.py --wav sample_tamil.wav
```

---

## Day 5 — Chunking Comparison

```bash
# 1. Prepare parquet (if not already done by ingest.py)
python data/prepare_subset.py --n 5000

# 2. Run comparison (builds 3 Qdrant collections, takes ~10-20 min on CPU)
python scripts/eval_chunking.py

# Output: table with Strategy | Chunks | Build(s) | Recall@3 | Recall@5
```

---

## Day 6 — Deploy & Benchmark

### Build and run with Docker

```bash
# Build image (downloads model weights into image layer — ~5 min first time)
docker build -t voice-rag .

# Run with Qdrant sidecar
docker compose -f docker-compose.yml up -d          # Qdrant
docker run --rm -p 8000:8000 \
  --env-file .env \
  -e QDRANT_URL=http://host.docker.internal:6333 \
  voice-rag
```

### Deploy to Railway

1. Push repo to GitHub.
2. New Railway project → Deploy from GitHub → select this repo.
3. Add env vars: `SARVAM_API_KEY`, `GROQ_API_KEY`, `QDRANT_URL` (point to a hosted Qdrant instance).
4. Set start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.

### Deploy to Render

1. New Web Service → connect repo → Runtime: Docker.
2. Add env vars as above. Render auto-detects `Dockerfile`.
3. Note: free tier sleeps after inactivity — use a paid instance for benchmarking.

### Deploy to Fly.io

```bash
fly launch --name voice-rag --dockerfile Dockerfile
fly secrets set SARVAM_API_KEY=... GROQ_API_KEY=... QDRANT_URL=...
fly deploy
```

### Benchmark against deployed URL

```bash
# Against localhost (development)
python scripts/bench_latency.py --n 50

# Against deployed URL (honest number including real network)
python scripts/bench_latency.py --url https://your-app.fly.dev --n 50

# Output: P50/P70/P100 per stage + 200 ms budget check + bench_results.csv
```
