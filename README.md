# COBAC Regulatory RAG

An enterprise Retrieval-Augmented Generation (RAG) platform for banks and microfinance institutions (MFIs) covering **COBAC, CEMAC, and BEAC** financial regulations. It answers strictly from indexed regulatory texts and cites the source document and page(s) for every regulatory claim.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full phased roadmap and architecture.

## How it works

```
PDF / Official Web Source
  ──► loader (pdfplumber + tables + optional OCR / trafilatura)
  ──► chunking v2 (E5 token-aware + French hierarchy)
  ──► embedding (intfloat/multilingual-e5-small, passage:)
  ──► PostgreSQL 16 + pgvector (HNSW cosine + French tsvector FTS)
                                            │
Question ──► embedding (query:) ──► hybrid retriever (RRF, excludes abrogated)
                                            │
                                      prompt builder (system + user <context>)
                                            │
                                      generator (NVIDIA Build / OpenAI SDK)
                                            │
                                      grounded answer + citations
```

1. **Authenticate & Authorize**: All application endpoints require httpOnly cookie sessions, `X-CSRF-Token` validation on non-safe methods, and 3-tier RBAC (`user`, `admin`, `superadmin`) with Argon2id passwords, invite-only onboarding, admin TOTP 2FA, rate limiting, and an append-only PostgreSQL `audit_log`.
2. **Store & Ingest**: Regulatory PDFs are stored content-addressed (`documents/<sha256>.pdf`) via the `Storage` abstraction (local filesystem or S3/MinIO) with SHA-256 deduplication, async background ingest jobs, and official web source ingestion (`robots.txt` + `trafilatura`).
3. **Load & Chunk**: PDFs are extracted with `pdfplumber` (including structured table extraction and optional OCR fallback for scanned pages) and split by Chunking v2 into E5 token-bounded, hierarchy-aware chunks (`Titre` / `Chapitre` / `Section` / `Article`).
4. **Embed & Index**: Chunks are embedded with `intfloat/multilingual-e5-small` (384-dim, normalized, `passage:` / `query:` prefixes) and persisted in PostgreSQL 16 + `pgvector` with an HNSW cosine index and French `tsvector` full-text search index.
5. **Route, Rewrite, Retrieve & Generate**: `IntentRouter` classifies each query before retrieval (`regulatory_query`, `translation_or_language`, `chitchat_or_greeting`, `off_topic_or_injection`) and short-circuits non-RAG requests with zero citations. For multi-turn regulatory follow-ups, `QueryRewriter` condenses the question into a standalone search query (skipped on turn 1). Hybrid retrieval combines vector similarity and French FTS via Reciprocal Rank Fusion (RRF), excluding `abrogated` documents. `build_messages()` constructs XML-escaped `system`, bounded `(user, assistant)` history, and `<context>` messages sent to the NVIDIA Build OpenAI-compatible API (`enable_thinking: False`) in both synchronous and streaming modes.

## Project structure

```
COBAC-Regulatory-RAG/
├── app/
│   ├── main.py                  # FastAPI entry point, CORS, security-headers middleware, routers
│   ├── dependencies.py          # Singleton embedder, intent router, query rewriter, generator, storage, RAG service
│   ├── api/
│   │   ├── auth_deps.py         # Cookie session auth, CSRF enforcement & RBAC dependencies
│   │   └── v1/
│   │       ├── admin.py         # Superadmin user invites, roles, and lifecycle management
│   │       ├── auth.py          # Login, logout, password change, accept-invite, TOTP 2FA
│   │       ├── ask.py           # Authenticated RAG Q&A endpoint + audit logging
│   │       ├── documents.py     # Regulatory Document Library & PDF streaming API
│   │       └── ingest.py        # Sync/async PDF upload & web ingestion endpoints
│   ├── core/
│   │   ├── config.py            # Pydantic Settings anchored to BASE_DIR/.env
│   │   └── security.py          # Argon2id, session tokens, HMAC audit helpers, TOTP
│   ├── db/
│   │   ├── models.py            # SQLAlchemy 2.0 models (users, sessions, documents, chunks, audit_log, ...)
│   │   └── session.py           # Engine & session factory
│   ├── schemas/                 # Pydantic v2 request/response schemas
│   └── services/
│       ├── auth_service.py        # Authentication, sessions & append-only audit helpers
│       ├── invite_service.py      # Invite-only onboarding token lifecycle
│       ├── totp_service.py        # Admin TOTP 2FA enrollment & verification
│       ├── rate_limit.py          # Fixed-window rate limiter
│       ├── loader.py              # PDF text, table extraction, and optional OCR
│       ├── ocr_service.py         # Optional OCRmyPDF/Tesseract fallback
│       ├── web_loader.py          # Official regulatory website loader
│       ├── chunking.py            # Structure-aware, E5 token-bounded Chunking v2
│       ├── embedding.py           # Sentence-transformers E5 wrapper
│       ├── storage.py             # Local & S3 content-addressed PDF storage
│       ├── document_service.py    # Document library & indexing service
│       ├── ingest_job_service.py  # Async background ingestion job orchestration
│       ├── intent_router.py       # Pre-RAG intent classifier with safe fallback
│       ├── query_rewriter.py      # Multi-turn follow-up query condenser (skipped on turn 1)
│       ├── retriever.py           # Hybrid pgvector + French FTS (RRF) retriever
│       ├── prompt_builder.py      # Grounded system, bounded history & streaming prompt messages
│       ├── generator.py           # NVIDIA Build OpenAI-compatible LLM client (sync & streaming)
│       └── rag_service.py         # Orchestrates intent → rewrite → retrieve → prompt → generate/stream
├── migrations/                  # Alembic migrations (pgvector, FTS, audit triggers)
├── tests/                       # Pytest unit & PostgreSQL integration suite
├── docker-compose.yml           # Local PostgreSQL 16 + pgvector service (port 5433)
├── pyproject.toml
└── uv.lock
```

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- Docker (for PostgreSQL 16 + `pgvector`)
- An NVIDIA Build API key from [build.nvidia.com](https://build.nvidia.com/)

## Getting started

```powershell
# 1. Install dependencies from uv.lock
uv sync

# 2. Start PostgreSQL 16 + pgvector (localhost:5433)
docker compose up -d

# 3. Copy .env.example to .env at the repository root and fill in secrets (never commit .env)
Copy-Item .env.example .env
#    Required: DATABASE_URL, NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL,
#              EMBEDDING_DIM, EMBEDDING_MODEL, SECRET_KEY, AUDIT_HMAC_KEY

# 4. Run database migrations
uv run python -m alembic upgrade head

# 5. Start the API server
#    On a fresh machine without a cached embedding model, allow the initial download once:
#    $env:HF_HUB_OFFLINE = "0"
uv run python -m uvicorn app.main:app --reload
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

> On Windows hosts where Application Control blocks `.venv\Scripts\*.exe`, invoke tools as Python modules (`uv run python -m uvicorn ...`, `uv run python -m pytest -v`, `uv run python -m alembic ...`, `uv run python -m ruff check .`).
> `app/main.py` sets `HF_HUB_OFFLINE=1` by default at import time so cached embeddings load without Hugging Face Hub calls. On a fresh machine where `intfloat/multilingual-e5-small` is not yet cached, set `$env:HF_HUB_OFFLINE = "0"` (or `HF_HUB_OFFLINE=0`) for the initial run.

## Core API endpoints

All endpoints below require an authenticated session cookie (and `X-CSRF-Token` on `POST`/`PATCH`/`DELETE`), except `/api/v1/auth/login` and `/api/v1/auth/accept-invite`.

- **Auth & Users**: `POST /api/v1/auth/login`, `POST /api/v1/auth/logout`, `GET /api/v1/auth/me`, `POST /api/v1/auth/accept-invite`, `POST /api/v1/admin/users/invite` (superadmin), TOTP 2FA endpoints.
- **Documents**: `GET /api/v1/documents`, `GET /api/v1/documents/{id}`, `GET /api/v1/documents/{id}/file` (PDF stream), `PATCH /api/v1/documents/{id}` (admin), `DELETE /api/v1/documents/{id}` (admin).
- **Ingestion**: `POST /api/v1/ingest` (admin, supports `?async=true`), `GET /api/v1/ingest/jobs/{job_id}` (admin), `POST /api/v1/ingest/web` (admin).
- **Compliance Q&A**: `POST /api/v1/ask`

Example request (`POST /api/v1/ask`):

```json
{ "question": "Quelles sont les exigences de capital minimum pour une institution de microfinance ?" }
```

Example response:

```json
{
  "response": "…answer grounded in the retrieved articles…",
  "citations": [
    { "source": "regulation.pdf", "page": 12, "page_end": 13, "snippet": "Article 7 …" }
  ],
  "intent": "regulatory_query",
  "answerable": true,
  "rewritten_query": null
}
```

If a query is classified as non-RAG, no relevant chunks meet `MIN_SCORE`, or the indexed texts do not support an answer (`answerable: false`), the API returns an empty `citations` list.

## Configuration

Settings are loaded by `app/core/config.py` from `<repo_root>/.env` (`utf-8-sig`) and environment variables:

| Setting | Default / Example | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://cobac:CHANGE_ME@127.0.0.1:5433/cobac_rag` | PostgreSQL + pgvector connection string |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Sentence-Transformers embedding model |
| `EMBEDDING_DIM` | `384` | Vector dimension matching `pgvector` schema |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | OpenAI-compatible LLM endpoint |
| `NVIDIA_MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Generator model identifier |
| `INTENT_MODEL` | *(defaults to `NVIDIA_MODEL`)* | Lightweight model for intent routing & query rewriting |
| `INTENT_TIMEOUT_SECONDS` | `15` | Timeout (seconds) for intent router & query rewriter calls |
| `NVIDIA_API_KEY` | *(required, non-empty)* | NVIDIA Build API key |
| `SECRET_KEY` | *(required, >= 32 chars)* | Session & cryptographic secret |
| `AUDIT_HMAC_KEY` | *(required, >= 32 chars, distinct from `SECRET_KEY`)* | HMAC key for query audit hashes |
| `COOKIE_SECURE` | `True` (`False` for local HTTP dev) | `Secure` flag on session cookies |
| `STORAGE_BACKEND` | `local` (`local` or `s3`) | Document storage backend |
| `TOP_K` / `MIN_SCORE` | `5` / `0.78` | Retrieval depth and relevance threshold |

## Development & testing

```powershell
# Run the full test suite (uses isolated cobac_rag_test DB with rollback fixtures)
uv run python -m pytest -v

# Lint with Ruff
uv run python -m ruff check .
```

## Disclaimer

This tool assists with navigating COBAC, CEMAC, and BEAC regulatory texts. It does not replace official publications or professional legal advice. Always verify answers against the cited source document and page.
