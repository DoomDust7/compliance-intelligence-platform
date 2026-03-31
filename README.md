# Compliance Intelligence Platform

A production-grade RAG-based system for answering regulatory and policy questions with **citation-backed, time-aware responses** over a corpus of financial policy documents.

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Compliance Intelligence Platform                  │
│                                                                     │
│  User Query                                                         │
│      │                                                              │
│      ▼                                                              │
│  ┌──────────┐    ┌─────────────────────────────────┐               │
│  │ FastAPI  │───▶│         Hybrid Retrieval         │               │
│  │  /query  │    │  ┌────────────┐ ┌─────────────┐ │               │
│  └──────────┘    │  │   Qdrant   │ │ElasticSearch│ │               │
│                  │  │ (dense vec)│ │  (BM25 kw)  │ │               │
│                  │  └─────┬──────┘ └──────┬──────┘ │               │
│                  │        └──────┬─────────┘        │               │
│                  │           RRF Fusion              │               │
│                  │               │                   │               │
│                  │      Cross-Encoder Rerank         │               │
│                  └───────────────┼───────────────────┘               │
│                                  │                                   │
│                      ┌───────────▼──────────┐                       │
│                      │  GPT-4o-mini (OpenAI) │                       │
│                      │  Citation Prompting   │                       │
│                      └───────────┬──────────┘                       │
│                                  │                                   │
│  ┌──────────┐         ┌──────────▼──────────┐                       │
│  │  MLflow  │◀────────│  Structured Response │                       │
│  │ Tracking │         │  answer + citations  │                       │
│  └──────────┘         └─────────────────────┘                       │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Architecture

| Component | Technology | Purpose |
|---|---|---|
| API | FastAPI (Python) | REST endpoints, async request handling |
| Embeddings | OpenAI `text-embedding-3-small` | 1536-dim dense vectors |
| Vector store | Qdrant | Dense similarity search |
| Keyword search | ElasticSearch 8.x | BM25 lexical search |
| Fusion | Reciprocal Rank Fusion (RRF) | Combine dense + sparse rankings |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Precision reordering |
| Generation | OpenAI `gpt-4o-mini` | Citation-grounded answer synthesis |
| Evaluation | MLflow | Latency, faithfulness, retrieval metrics |
| Containers | Docker Compose | All services orchestrated locally |

---

## Prerequisites

- **Docker** ≥ 24 with Docker Compose v2
- **Python** ≥ 3.11 (for running the CLI ingestion tool outside Docker)
- **OpenAI API key**

---

## Quick Start

### 1. Clone and configure

```bash
git clone <repo-url>
cd compliance-platform
cp .env.example .env
```

Edit `.env` and set your OpenAI API key:

```
OPENAI_API_KEY=sk-...
```

### 2. Start all services

```bash
docker compose up --build
```

This starts:
- **API** → http://localhost:8000
- **Qdrant** → http://localhost:6333
- **ElasticSearch** → http://localhost:9200
- **MLflow** → http://localhost:5000

Wait ~30 seconds for ElasticSearch to initialise. Check health:

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

---

## Ingest a Document

### Via CLI (outside Docker)

```bash
# Install dependencies first
pip install -r requirements.txt

# Ingest a plain text file
python ingestion/ingest.py \
  --file path/to/kyc_policy_v2.1.txt \
  --policy-version v2.1 \
  --effective-date 2024-01-01

# Ingest a PDF (version extracted from filename if --policy-version omitted)
python ingestion/ingest.py --file regulations/aml_policy_v3.0.pdf
```

When running outside Docker, set these env vars to point at localhost:
```bash
export QDRANT_HOST=localhost
export ES_HOST=localhost
export OPENAI_API_KEY=sk-...
```

### Via API (multipart upload)

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@kyc_policy_v2.1.txt" \
  -F "policy_version=v2.1" \
  -F "effective_date=2024-01-01"

# Response:
# {"status":"ok","chunks_ingested":12}
```

---

## Query the System

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the KYC policy for high-risk clients?",
    "top_k": 5,
    "filters": {
      "policy_version": "v2.1",
      "effective_before": "2024-06-01"
    }
  }'
```

**Response:**

```json
{
  "answer": "High-risk clients must undergo Enhanced Due Diligence (EDD) [1]. Quarterly transaction reviews are mandatory, and transactions exceeding $50,000 trigger a SAR within 24 hours [2].",
  "citations": [
    {
      "chunk_index": 0,
      "source_filename": "kyc_policy_v2.1.txt",
      "policy_version": "v2.1",
      "effective_date": "2024-01-01",
      "chunk_text": "All high-risk clients must provide government-issued photo identification..."
    }
  ],
  "retrieval_latency_ms": 120.5,
  "generation_latency_ms": 890.2,
  "faithfulness_score": 1.0
}
```

### Filter options

| Filter | Type | Description |
|---|---|---|
| `policy_version` | `string` | Exact version, e.g. `"v2.1"` |
| `effective_before` | `string` | ISO date — only include policies effective ≤ this date |
| `effective_after` | `string` | ISO date — only include policies effective > this date |

---

## View MLflow Runs

Open http://localhost:5000 in your browser.

Every query is logged as an MLflow run under the **`compliance_rag_eval`** experiment with:
- `retrieval_latency_ms`, `generation_latency_ms`, `total_latency_ms`
- `num_chunks_retrieved`, `faithfulness_score`
- `model_used`, `policy_version_filter`

---

## Run Tests

Ensure Docker Compose services are running, then:

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Tests are automatically skipped if services are unavailable. To run unit-level metric tests only (no services needed):

```bash
pytest tests/ -v -k "not (ingest or query or mlflow or health or filter)"
```

---

## Project Structure

```
compliance-platform/
├── docker-compose.yml          # All services: api, qdrant, elasticsearch, mlflow
├── Dockerfile                  # Python 3.11 API image
├── requirements.txt
├── .env.example                # Environment variable template
│
├── ingestion/
│   ├── chunker.py              # Token-aware sliding window chunking (tiktoken)
│   ├── embedder.py             # OpenAI text-embedding-3-small wrapper
│   └── ingest.py               # CLI + reusable ingestion function
│
├── retrieval/
│   ├── vector_search.py        # Qdrant dense search with metadata filters
│   ├── bm25_search.py          # ElasticSearch BM25 with metadata filters
│   ├── hybrid.py               # Reciprocal Rank Fusion (RRF)
│   └── reranker.py             # Cross-encoder reranking (sentence-transformers)
│
├── generation/
│   └── generator.py            # GPT-4o-mini with citation prompting
│
├── evaluation/
│   ├── metrics.py              # precision@k, MRR, latency, faithfulness
│   └── logger.py               # MLflow run logging
│
├── api/
│   ├── main.py                 # FastAPI app + lifespan + logging
│   ├── models.py               # Pydantic v2 schemas
│   └── routes/
│       ├── query.py            # POST /query
│       └── ingest.py           # POST /ingest
│
└── tests/
    └── test_pipeline.py        # Integration tests (pytest-asyncio)
```

---

## Filename Convention for Auto-Version Extraction

Documents named following the pattern `<name>_vX.Y.<ext>` will have their policy version extracted automatically:

```
kyc_policy_v2.1.txt     → policy_version = "v2.1"
aml_regulations_v1.0.pdf → policy_version = "v1.0"
```

Otherwise, supply `--policy-version` explicitly.

---

## Environment Variables

| Variable | Default (Docker) | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | OpenAI API key |
| `QDRANT_HOST` | `qdrant` | Qdrant hostname |
| `QDRANT_PORT` | `6333` | Qdrant port |
| `ES_HOST` | `elasticsearch` | ElasticSearch hostname |
| `ES_PORT` | `9200` | ElasticSearch port |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | MLflow server URI |
| `TOP_K_RETRIEVAL` | `10` | Chunks retrieved per source before reranking |
| `RERANK_TOP_K` | `5` | Final chunks after reranking |
| `CHUNK_SIZE` | `512` | Tokens per chunk |
| `CHUNK_OVERLAP` | `64` | Token overlap between consecutive chunks |
