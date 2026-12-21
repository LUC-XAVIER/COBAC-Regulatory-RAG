# COBAC Regulatory RAG — Modular Architecture & Project Plan

## 1. Executive Summary & Evolved Product Vision

**COBAC Regulatory RAG** has evolved from a single-user FAISS Q&A prototype into a **bank- and microfinance-grade regulatory intelligence platform** covering **COBAC, CEMAC, and BEAC** financial regulations.

### Core Product Pillars
1. **Banking-Grade Security & RBAC**: 3-tier accounts (`user`, `admin`, `superadmin`), Argon2id passwords, server-side `httpOnly` cookie sessions with `X-CSRF-Token`, brute-force lockout/rate limiting, invite-only onboarding, admin TOTP 2FA, and an immutable database-enforced `audit_log`.
2. **Library-First User Experience**: Upon login, compliance officers land on a **searchable, filterable Regulatory Document Library** to browse, filter, and read ingested PDFs directly—with seamless navigation into the **AI Compliance Chat** workspace.
3. **Intent-Routed, Hybrid Grounded RAG**: A dedicated lightweight **Intent Router** classifies prompts *before* retrieval (`regulatory_query`, `translation_or_language`, `chitchat_or_greeting`, `off_topic_or_injection`) so irrelevant chunks never reach the answering LLM and refusals return zero citations. Retrieval uses **PostgreSQL 16 + pgvector + French FTS hybrid search (RRF)** excluding `abrogated` documents.
4. **Persisted Conversations & Admin Governance**: All user conversations, follow-up turns, intent classifications, rewritten queries, retrieved citations, and model responses are persisted in PostgreSQL so users retain history and **administrators can audit and monitor every prompt and response**.
5. **Scalable Multi-Source Ingestion**: Progressing from synchronous PDF upload to structure/table-aware Chunking v2, OCR for scanned PDFs, async background ingestion jobs, and `robots.txt`-compliant official website ingestion.

---

## 2. Modular Architecture (Modular Monolith)

Rather than one monolithic list of tasks or premature microservices, the platform is structured as a **7-module Modular Monolith** (single FastAPI backend + PostgreSQL 16/pgvector + React/Vite frontend).

### Why These 7 Modules (Including How Security Fits)
- **Security is both a module AND a cross-cutting discipline**: Authentication, RBAC, sessions, CSRF, 2FA, invitations, and rate limiting belong in **Module 1 (Identity, Access & Security)**, while authorization checks, IDOR isolation, `%PDF-` validation, prompt-injection boundaries, and audit logging are enforced across *every* other module.
- **Document Management is separate from the RAG Engine**: Because your Library-First UX lets users browse, filter, and read PDFs without ever calling the LLM, document storage, metadata, PDF streaming, OCR, and web ingestion form their own domain (**Module 2**).
- **Conversations are separate from the RAG Engine**: **Module 3 (RAG Engine)** is the stateless NLP/ML brain (intent routing, query rewriting, hybrid retrieval, prompt building, generation), whereas **Module 4 (Conversations)** owns stateful multi-turn persistence, user ownership/IDOR boundaries, and SSE HTTP delivery.
- **Governance & Admin Monitoring** (**Module 5**) is its own domain because bank/MFI compliance oversight (cross-user prompt/answer monitoring, audit exploration, CSV/JSON exports, usage metrics) cuts across user conversations and system events.
- **Web Frontend** (**Module 6**) has its own React/TypeScript/Vite runtime, and **Evaluation & QA** (**Module 7**) owns repeatable retrieval/intent/groundedness benchmarks separate from per-slice unit tests.

```mermaid
flowchart TB
    FE["Module 6: Web Application Frontend<br/>(React + TS + Vite — Library-First, Chat, Admin Console)"]
    IAM["Module 1: Identity, Access & Security<br/>(Auth, 3-Tier RBAC, CSRF, Invites, 2FA, Rate Limits)"]
    DOC["Module 2: Document Management & Ingestion<br/>(Library API, PDF Streaming, Chunking v2, OCR, Jobs, Web Loader)"]
    CONV["Module 4: Conversations & Chat<br/>(Persisted History, Ownership/IDOR, SSE Delivery)"]
    RAG["Module 3: RAG & Intelligence Engine<br/>(Intent Router, Query Rewriter, Hybrid pgvector+FTS, Grounded LLM)"]
    GOV["Module 5: Governance & Admin Monitoring<br/>(Prompt/Answer Monitor, Immutable Audit Log, Metrics, Export)"]
    EVAL["Module 7: Evaluation & QA Harness<br/>(Golden Dataset, Recall/Intent/Refusal Benchmarks)"]

    FE --> IAM
    FE --> DOC
    FE --> CONV
    FE --> GOV
    CONV --> RAG
    RAG --> DOC
    GOV --> CONV
    GOV --> IAM
    EVAL -.benchmarks.-> RAG
    EVAL -.benchmarks.-> DOC
```

---

## 3. Current Baseline & Commit Policy

### Baseline Status on Disk (Verified)
- **Built**: PostgreSQL 16 + `pgvector` (`127.0.0.1:5433`), Alembic `0001`–`0004`, content-addressed `LocalStorage`, `intfloat/multilingual-e5-small` hybrid RRF retriever, article-aware chunker v1, Argon2id + `httpOnly` sessions + CSRF + lockout + append-only `audit_log` trigger.
- **WIP Defects to Clear First**:
  1. `app/db/models.py`, `app/api/auth_deps.py`, and `create_user.py` are out of sync with migration `0004_superadmin_role.py` and `tests/test_roles.py` (missing `ROLE_SUPERADMIN` & `require_superadmin`).
  2. `POST /api/v1/ask` is missing `Depends(get_current_user)` and audit logging.
  3. `Generator.generate()` still wraps its input as `messages=[{"role": "user", "content": prompt}]`, breaking `build_messages()` (`list[dict]`).
  4. `pyproject.toml` still lists unused `anthropic`, `langchain`, `langchain-community`; `README.md` is outdated; `Settings` does not anchor `.env` to `BASE_DIR / ".env"` or reject an empty `NVIDIA_API_KEY`.

### Mandatory GitHub Workflow, Commit & TDD Policy

Follow this hierarchical workflow for **every** GitHub issue:
1. **Hierarchical Branching & PR Flow** *(never push directly to `main`)*:
   - **Module branch** (branched from `main`): `module/<module-issue>-<short-slug>` (e.g., `module/1-identity-access-security`).
   - **Slice branch** (branched from its parent **Module branch**): `<type>/<slice-issue>-<short-slug>` (e.g., `fix/8-complete-superadmin-rbac`).
   - **Sub-slice branch** (branched from its parent **Slice branch**): `<type>/<subslice-issue>-<short-slug>` (e.g., `feat/22-invite-onboarding`).
   - **PR Targets**: `Sub-slice` → PR to `Slice` branch → PR to `Module` branch → PR to **`main`**. **Only a Module branch opens a PR targeting `main`**, after all of its child slices are merged into it.
2. **Test-Driven Development (TDD)**:
   - **Red**: Write unit and integration tests covering acceptance criteria and edge cases first, and run `uv run python -m pytest -v` to confirm they fail.
   - **Green**: Implement the feature/fix until all new and existing tests pass (never weaken or delete assertions).
   - **Refactor & Final Check**: Refactor for clarity and run the full test suite and linter (`uv run python -m ruff check .`) before pushing.
3. **Conventional Commits**: Commit after every completed task or slice using:
   - Completed task/slice: `<type>: <concise message>` (e.g., `feat: add pre-rag intent router`, `fix: align superadmin role constraint`)
   - Unfinished feature: `<type>: (WIP) <concise message>`
   - Allowed `<type>` values: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `perf`, `security`, `build`.
4. **Pre-push Hygiene**: Check `git status` (never stage `.env` or `data/`) and run `git grep --cached -n -E "nvapi-|sk-ant"` (must return nothing).
5. **Pull Request & Review**: Open a PR targeting the parent issue's branch (or `main` ONLY for a Module branch) including `Closes #<issue-number>`, a concise summary of changes, and verification results. **Do not merge the PR yourself** — notify the user when ready for review.

> **GitHub Issue Tracker**: Modules are tracked as parent issues (`#1`–`#7`), Slices as sub-issues (`#8`–`#21`), and Sub-slices as nested sub-issues (`#22`–`#27`) in `LUC-XAVIER/COBAC-Regulatory-RAG`.

> **Windows Execution Convention**: Run all Python CLI tools via `uv run python -m ...` (`pytest`, `alembic`, `uvicorn`, `ruff`) to avoid Windows Application Control blocking `.venv\Scripts\*.exe`. Start PostgreSQL via `docker compose up -d` before DB tests.

---

## 4. Modules & Vertical Testable Slices

---

### Module 1 — Identity, Access & Security (`auth` / IAM & RBAC)
*Owns accounts, 3-tier RBAC (`user`, `admin`, `superadmin`), Argon2id passwords, sessions, CSRF, invite onboarding, admin 2FA, and API rate limiting.*

#### Slice 1.1 — Complete 3-Tier RBAC & Protect `/ask` (Baseline Stabilization)
**Owner(s)**: `security-auth-engineer`, `api-backend-developer`, `test-qa-engineer`
- **Files Touched**:
  - `[modify]` `app/db/models.py` — add `ROLE_SUPERADMIN = "superadmin"`, update `ck_users_role` constraint to match migration `0004`.
  - `[modify]` `app/api/auth_deps.py` — export `require_superadmin` and update `require_admin = require_roles(ROLE_ADMIN, ROLE_SUPERADMIN)`.
  - `[modify]` `app/api/v1/ask.py` — require `user: User = Depends(get_current_user)` and write an `audit_log` entry (`ask_query`).
  - `[modify]` `create_user.py` — allow `--role superadmin`.
  - `[modify]` `tests/test_ask_endpoint.py` — add unauthenticated `401` and missing-CSRF `403` regression tests.
- **Acceptance Criteria**:
  - `tests/test_roles.py` collects and passes all 6 parameterized cases (`user`, `admin`, `superadmin`).
  - `POST /api/v1/ask` returns `401` without a session cookie, `403` without a valid `X-CSRF-Token`, and `200` for any authenticated role.
  - Every `/ask` invocation writes an immutable `audit_log` entry.
- **Verification**:
  ```powershell
  uv run python -m pytest tests/test_roles.py tests/test_security.py tests/test_auth_endpoint.py tests/test_ask_endpoint.py -v
  uv run python -m ruff check app/ tests/
  ```
- **Suggested Commit**: `fix: complete superadmin RBAC wiring and protect ask endpoint`

#### Slice 1.2 — Invite-Only Onboarding, User Lifecycle, Admin TOTP 2FA & API Rate Limiting
**Owner(s)**: `security-auth-engineer`, `api-backend-developer`, `test-qa-engineer`
- **Files Touched**:
  - `[new]` `migrations/versions/0006_invites_and_totp.py` — reversible migration adding `user_invitations` (hashed single-use token, email, role, expiry, `accepted_at`, `invited_by`) and encrypted TOTP columns on `users`.
  - `[modify]` `app/db/models.py` — add `UserInvitation` model and TOTP columns on `User`.
  - `[modify]` `pyproject.toml` — add `pyotp` and `cryptography`.
  - `[new]` `app/services/invite_service.py` — invite creation, hashed token verification, expiry/single-use enforcement.
  - `[new]` `app/services/totp_service.py` — TOTP provisioning URI, verification, encrypted secret storage, recovery codes.
  - `[modify]` `app/services/rate_limit.py` & `app/core/config.py` — add per-user/IP rate limits (`ASK_RATE_LIMIT_PER_MINUTE`, `INGEST_RATE_LIMIT_PER_HOUR`) behind a Redis-ready limiter interface.
  - `[modify]` `app/api/v1/auth.py` — add `POST /api/v1/auth/accept-invite`, `POST /api/v1/auth/2fa/setup`, `POST /api/v1/auth/2fa/verify`, and enforce 2FA step on login when enabled.
  - `[modify]` `app/api/v1/admin.py` — add `require_superadmin` user lifecycle endpoints (`GET /admin/users`, `POST /admin/users/invite`, `PATCH /admin/users/{id}`, `POST /admin/users/{id}/revoke-sessions`).
  - `[modify]` `app/api/v1/ask.py` & `app/api/v1/ingest.py` — enforce rate limiting (`429`).
  - `[new]` `tests/test_user_lifecycle_and_2fa.py` — tests for invite expiry/single-use, superadmin-only user management, session revocation on deactivation, TOTP login/recovery, and `/ask` rate limit.
- **Acceptance Criteria**:
  - Only `superadmin` can invite users, change roles, deactivate/unlock accounts, or revoke sessions (`admin` and `user` receive `403`).
  - Expired or reused invite tokens fail (`400`/`410`); raw tokens are never stored in PostgreSQL.
  - Users with TOTP enabled cannot obtain a full session without a valid TOTP or single-use recovery code.
  - Deactivating a user revokes all active sessions immediately; exceeding `/ask` quota returns `429`.
- **Verification**:
  ```powershell
  uv run python -m alembic upgrade head
  uv run python -m pytest tests/test_user_lifecycle_and_2fa.py tests/test_auth_endpoint.py tests/test_security.py -v
  ```
- **Suggested Commit**: `feat: add invite onboarding, user lifecycle, admin 2FA, and API rate limits`

---

### Module 2 — Document Management & Ingestion (`documents` & `ingestion`)
*Owns the Regulatory Document Library, secure PDF streaming, metadata management, structure/table-aware chunking, OCR, async batch jobs, and official website ingestion.*

#### Slice 2.1 — Regulatory Document Library & Secure PDF Streaming API
**Owner(s)**: `api-backend-developer`, `security-auth-engineer`, `test-qa-engineer`
- **Files Touched**:
  - `[new]` `app/schemas/documents.py` — `DocumentSummary`, `DocumentDetail`, `DocumentOutlineItem`, `DocumentListResponse`, `DocumentUpdateRequest` (strictly omitting `storage_key`).
  - `[modify]` `app/services/document_service.py` — add `list_documents(...)` (keyword search + `issuer`, `doc_type`, `status`, `language`, `year_from`/`year_to`, pagination), `get_document_detail(...)`, `update_document_metadata(...)`, and atomic `delete_document(...)` (DB + `Storage.delete()`).
  - `[new]` `app/api/v1/documents.py` — authenticated read routes (`GET /api/v1/documents`, `GET /api/v1/documents/{id}`, `GET /api/v1/documents/{id}/file` streaming inline PDF + `audit_log`) and `require_admin` write routes (`PATCH /api/v1/documents/{id}`, `DELETE /api/v1/documents/{id}`).
  - `[modify]` `app/main.py` — register `documents.router` under `/api/v1`.
  - `[new]` `tests/test_documents_endpoint.py` — DB + `LocalStorage` tests for filtering, pagination, PDF streaming headers/bytes, `storage_key` non-disclosure, RBAC (`403` for `user` on `PATCH`/`DELETE`), and atomic deletion.
- **Acceptance Criteria**:
  - Authenticated `user` can list, search, filter, view outline, and stream PDFs; raw filesystem paths and `storage_key` never appear in responses.
  - Marking a document `abrogated` via `PATCH` immediately excludes its chunks from `Retriever.retrieve()`.
  - `DELETE` removes the DB row, cascaded chunks, and PDF object on disk atomically and records an `audit_log` entry.
- **Verification**:
  ```powershell
  uv run python -m pytest tests/test_documents_endpoint.py tests/test_retriever.py -v
  uv run python -m ruff check app/ tests/
  ```
- **Suggested Commit**: `feat: add regulatory document library and secure PDF streaming API`

#### Slice 2.2 — Structure-Aware Chunking v2, Table Extraction & OCR Pipeline
**Owner(s)**: `rag-ml-engineer`, `test-qa-engineer`
- **Files Touched**:
  - `[modify]` `app/services/loader.py` — extract both text and structured tables (`pdfplumber.extract_tables()`) per page, rendering tables as Markdown without duplicating raw cell lines.
  - `[new]` `app/services/ocr_service.py` — optional OCR fallback (OCRmyPDF / Tesseract, gracefully disabled with warning if binary is absent) for scanned PDFs with sparse text layers.
  - `[modify]` `app/services/chunking.py` — replace char cap with E5 tokenizer counts (`MAX_TOKENS`, `OVERLAP_TOKENS`), prefer numbered sub-item split boundaries (`1.`, `2.`, `a)`), support `TITRE`/`CHAPITRE`/`SECTION` hierarchies and non-article circulars/decisions, isolate closing signature blocks, keep tables intact with their heading, and remove unused `embedding_text`.
  - `[modify]` `app/core/config.py` — add `MAX_TOKENS: int = 440`, `OVERLAP_TOKENS: int = 50`, `OCR_ENABLED: bool = False`, `OCR_MIN_CHARS_PER_PAGE: int = 40`.
  - `[modify]` `app/services/document_service.py` — trigger optional OCR fallback when extracted text is empty/below threshold.
  - `[modify]` `tests/test_chunking.py` & `[new]` `tests/test_table_and_ocr.py` — regression tests for `<= 512` E5 token cap, numbered splits, `TITRE`/`CHAPITRE`/`SECTION`, Markdown tables, signature blocks, and OCR fallback.
- **Acceptance Criteria**:
  - Every generated chunk stays strictly under `512` E5 tokens.
  - Multi-page articles, circulars/decisions (`TITRE`/`CHAPITRE`/`SECTION`), and embedded financial tables preserve logical boundaries.
  - Scanned PDFs invoke OCR when `OCR_ENABLED=True` and return a clear failure reason when `OCR_ENABLED=False`.
- **Verification**:
  ```powershell
  uv run python -m pytest tests/test_chunking.py tests/test_table_and_ocr.py -v
  uv run python count_tokens.py
  ```
- **Suggested Commit**: `feat: upgrade chunking v2 with token caps, hierarchies, tables, and OCR fallback`

#### Slice 2.3 — Async Background Ingestion Jobs, Official Web Loaders & Storage Portability
**Owner(s)**: `api-backend-developer`, `rag-ml-engineer`, `test-qa-engineer`
- **Files Touched**:
  - `[new]` `migrations/versions/0007_ingest_jobs_and_web_sources.py` — reversible migration adding `ingest_jobs`, `web_sources`, and optional `source_url` / `fetched_at` columns on `documents`.
  - `[modify]` `app/db/models.py` — add `IngestJob` and `WebSource` models and `Document` web fields.
  - `[new]` `app/services/ingest_job_service.py` — background worker queue with batched embeddings (`batch_size=32`) and per-file progress tracking.
  - `[modify]` `app/api/v1/ingest.py` & `app/schemas/ingest.py` — async batch mode (`202 Accepted` + `job_id`), `GET /api/v1/ingest/jobs/{id}`, and `POST /api/v1/ingest/web` (`require_admin`).
  - `[new]` `app/services/web_loader.py` — polite `robots.txt`-compliant official COBAC/BEAC/CEMAC web loader (`trafilatura` + PDF link discovery) reusing the core ingest pipeline.
  - `[modify]` `app/services/storage.py` & `app/core/config.py` — add optional `S3Storage` (MinIO/S3/Azure Blob) toggled via `STORAGE_BACKEND=local|s3`.
  - `[new]` `tests/test_ingest_jobs_and_web.py` — tests for async job state transitions, `robots.txt` blocking, duplicate web skip, and `S3Storage` parity.
- **Acceptance Criteria**:
  - Batch PDF uploads return `202` with `job_id` and transition cleanly (`queued` → `running` → `completed`/`partial`/`failed`).
  - Web ingestion respects `robots.txt`, deduplicates by SHA-256, records `source_url` + `fetched_at`, and feeds the same PostgreSQL/pgvector pipeline.
- **Verification**:
  ```powershell
  uv run python -m alembic upgrade head
  uv run python -m pytest tests/test_ingest_jobs_and_web.py tests/test_ingest_endpoint.py tests/test_storage.py -v
  ```
- **Suggested Commit**: `feat: add async ingest jobs, robots-compliant web loader, and S3 storage adapter`

---

### Module 3 — RAG & Intelligence Engine (`rag`)
*Owns stateless NLP/ML intelligence: LLM client contract, pre-RAG intent classification, follow-up query rewriting, hybrid retrieval, grounded prompt engineering, and streaming generation.*

#### Slice 3.1 — Generator Multi-Message Contract Fix, Config Hardening & Repo Hygiene (Baseline Stabilization)
**Owner(s)**: `rag-ml-engineer`, `api-backend-developer`, `test-qa-engineer`
- **Files Touched**:
  - `[modify]` `app/services/generator.py` — refactor `generate(messages: list[dict]) -> str` so `build_messages()` is passed directly to OpenAI/NVIDIA without double-wrapping.
  - `[modify]` `app/core/config.py` — anchor `env_file=BASE_DIR / ".env"` with `env_file_encoding="utf-8-sig"`, add non-empty validator for `NVIDIA_API_KEY`.
  - `[modify]` `pyproject.toml` & `uv.lock` — remove unused `anthropic`, `langchain`, `langchain-community`.
  - `[modify]` `README.md` — update documentation to reflect PostgreSQL/pgvector, NVIDIA Build, and auth.
  - `[new]` `tests/test_generator.py` — unit tests confirming `system` + `user` message forwarding, `enable_thinking: False`, and `APIStatusError` logging.
- **Acceptance Criteria**:
  - `Generator.generate(build_messages(...))` forwards valid OpenAI role/content message dicts cleanly.
  - Empty or whitespace-only `NVIDIA_API_KEY` fails fast at startup regardless of current working directory.
  - Unused packages are removed and `pytest` + `ruff` pass cleanly.
- **Verification**:
  ```powershell
  uv run python -m pytest tests/test_generator.py tests/test_ask_endpoint.py -v
  uv run python -m ruff check .
  ```
- **Suggested Commit**: `fix: accept message list in generator, harden settings, and clean unused deps`

#### Slice 3.2 — Pre-RAG Intent Routing & Zero-Citation Refusal Guardrails
**Owner(s)**: `rag-ml-engineer`, `test-qa-engineer`
- **Files Touched**:
  - `[modify]` `app/core/config.py` — add `INTENT_MODEL: str` (separate lightweight classifier model) and `INTENT_TIMEOUT_SECONDS: int = 15`.
  - `[new]` `app/services/intent_router.py` — `Intent` enum (`regulatory_query`, `translation_or_language`, `chitchat_or_greeting`, `off_topic_or_injection`) and `IntentRouter.classify(question, recent_turns)` with strict JSON parsing and safe fallback.
  - `[modify]` `app/services/prompt_builder.py` — add direct-response prompt for `translation_or_language` and structured `answerable` guidance for regulatory RAG.
  - `[modify]` `app/services/rag_service.py` — classify before retrieval; skip `Retriever.retrieve()` for non-RAG intents; guarantee `citations == []` when `answerable=False` or intent is non-RAG.
  - `[modify]` `app/schemas/ask.py` — add `intent: str`, `answerable: bool` on `AskResponse`, and `page_end: int | None` on `Citation`.
  - `[modify]` `app/dependencies.py` — wire `get_intent_router()` singleton.
  - `[new]` `tests/test_intent_router.py` — tests covering every intent class, prompt-injection deflection, fallback handling, and zero citations on refusals.
- **Acceptance Criteria**:
  - Off-topic, chitchat, translation, and prompt-injection prompts never call `Retriever.retrieve()` and return `citations == []`.
  - Unanswerable regulatory questions return `answerable == False` and `citations == []`.
  - Answered regulatory questions return `answerable == True` with grounded citations including page ranges.
- **Verification**:
  ```powershell
  uv run python -m pytest tests/test_intent_router.py tests/test_ask_endpoint.py -v
  uv run python -m ruff check app/ tests/
  ```
- **Suggested Commit**: `feat: add pre-RAG intent router and zero-citation refusal guardrails`

#### Slice 3.3 — Follow-Up Query Rewriting & Streaming Generation Engine
**Owner(s)**: `rag-ml-engineer`, `test-qa-engineer`
- **Files Touched**:
  - `[new]` `app/services/query_rewriter.py` — `QueryRewriter.rewrite(question, history)` turning context-dependent follow-ups (*"Et pour la durée ?"*) into standalone search queries; bypassed when history is empty.
  - `[modify]` `app/services/prompt_builder.py` — accept bounded prior `(user, assistant)` turns as real chat messages (excluding old retrieved chunks to protect token budget and resist history injection).
  - `[modify]` `app/services/generator.py` — add `generate_stream(messages: list[dict]) -> Iterator[str]` with `stream=True` and `enable_thinking: False`.
  - `[modify]` `app/services/rag_service.py` — integrate `QueryRewriter` into `answer(...)` and add `answer_stream(...)` yielding typed events (`intent`, `token`, `citations`, `done`, `error`).
  - `[new]` `tests/test_query_rewriter_and_stream.py` — unit tests for first-turn rewrite skip, follow-up condensation, history windowing, and streaming event order/refusal citation suppression.
- **Acceptance Criteria**:
  - Single-turn queries incur zero rewrite LLM calls; multi-turn follow-ups rewrite accurately before hybrid retrieval.
  - `answer_stream(...)` yields tokens progressively and suppresses citations on non-RAG or unanswerable responses.
- **Verification**:
  ```powershell
  uv run python -m pytest tests/test_query_rewriter_and_stream.py tests/test_intent_router.py -v
  uv run python -m ruff check app/services/ tests/
  ```
- **Suggested Commit**: `feat: add follow-up query rewriter and streaming RAG generation`

---

### Module 4 — Conversations & Chat Experience (`conversations`)
*Owns stateful multi-turn persistence, strict per-user ownership/IDOR isolation, conversation CRUD, and synchronous + SSE chat HTTP delivery.*

#### Slice 4.1 — Persisted Conversation History & Multi-Turn `/ask` Wiring
**Owner(s)**: `api-backend-developer`, `security-auth-engineer`, `test-qa-engineer`
- **Files Touched**:
  - `[new]` `migrations/versions/0005_conversations_and_messages.py` — reversible migration creating `conversations`, `messages` (`intent`, `rewritten_query`, `answerable`, `model_name`, `latency_ms`), and `message_citations`.
  - `[modify]` `app/db/models.py` — add `Conversation`, `Message`, and `MessageCitation` ORM models matching migration `0005`.
  - `[new]` `app/schemas/conversations.py` — conversation list/detail/rename and message/citation schemas.
  - `[new]` `app/services/conversation_service.py` — user-scoped CRUD (`create`, `list`, `get_owned`, `rename`, `archive`, `append_turn`) with strict `user_id` ownership enforcement.
  - `[new]` `app/api/v1/conversations.py` — authenticated routes (`GET/POST /api/v1/conversations`, `GET/PATCH/DELETE /api/v1/conversations/{id}`).
  - `[modify]` `app/schemas/ask.py`, `app/api/v1/ask.py`, `app/main.py` — accept optional `conversation_id`, auto-create conversation when omitted, load bounded recent turns, persist both user and assistant messages + citations + latency, return `conversation_id` and `message_id`, and register router.
  - `[new]` `tests/test_conversations.py` — DB-backed integration tests for multi-turn persistence, citation linkage, and cross-user IDOR `404`/`403` isolation.
- **Acceptance Criteria**:
  - Migration `0005` upgrades, downgrades to `0004`, and re-upgrades cleanly.
  - Every `/ask` call persists user prompt, assistant reply, intent, rewritten query, answerability, latency, and citations in PostgreSQL.
  - A `user` can never read, rename, delete, or append to another user's conversation.
- **Verification**:
  ```powershell
  uv run python -m alembic upgrade head
  uv run python -m alembic downgrade 0004
  uv run python -m alembic upgrade head
  uv run python -m pytest tests/test_conversations.py tests/test_ask_endpoint.py -v
  ```
- **Suggested Commit**: `feat: persist conversations, messages, and citations with multi-turn ask`

#### Slice 4.2 — Streaming Compliance Chat HTTP Endpoint (SSE)
**Owner(s)**: `api-backend-developer`, `test-qa-engineer`
- **Files Touched**:
  - `[modify]` `app/api/v1/ask.py` — add authenticated + CSRF-checked `POST /api/v1/ask/stream` returning `StreamingResponse(..., media_type="text/event-stream")` and persisting the completed turn atomically on stream finish.
  - `[new]` `tests/test_ask_stream.py` — integration tests verifying SSE framing (`intent` → `token`* → `citations` → `done`), DB persistence after completion, zero citations on refusal, and structured `error` SSE event on upstream `OpenAIError`.
- **Acceptance Criteria**:
  - `POST /api/v1/ask/stream` enforces session cookie + CSRF token and streams valid SSE JSON payloads in order.
  - Completed turns are saved in `messages` / `message_citations`; mid-stream upstream failures emit a structured `error` event without corrupting DB state.
- **Verification**:
  ```powershell
  uv run python -m pytest tests/test_ask_stream.py tests/test_conversations.py -v
  uv run python -m ruff check app/ tests/
  ```
- **Suggested Commit**: `feat: add SSE streaming compliance chat endpoint`

---

### Module 5 — Governance, Monitoring & Compliance Audit (`admin` / `governance`)
*Owns bank/MFI compliance oversight: inspecting all user prompts, intent decisions, citations, and model answers, exploring the immutable `audit_log`, exporting reports, and viewing usage metrics.*

#### Slice 5.1 — Admin Prompt/Answer Monitoring, Audit Log Explorer & Metrics API
**Owner(s)**: `api-backend-developer`, `security-auth-engineer`, `test-qa-engineer`
- **Files Touched**:
  - `[new]` `app/schemas/admin.py` — `InteractionRecord`, `InteractionListResponse`, `AuditLogRecord`, `AuditLogListResponse`, `AdminMetricsResponse`.
  - `[new]` `app/services/admin_monitoring_service.py` — paginated cross-user interaction queries (joining `messages`, `conversations`, `users`, `message_citations`), CSV/JSON compliance export serializer, filterable `audit_log` queries, and aggregate compliance metrics.
  - `[new]` `app/api/v1/admin.py` — `require_admin` routes:
    - `GET /api/v1/admin/interactions` (filters: `user_id`, `intent`, `answerable`, `date_from`, `date_to`, `q`, pagination)
    - `GET /api/v1/admin/interactions/export` (`format=csv|json`, writes `interactions_exported` audit record)
    - `GET /api/v1/admin/audit-logs` (filters: `user_id`, `action`, `date_from`, `date_to`, pagination)
    - `GET /api/v1/admin/metrics`
  - `[modify]` `app/main.py` — register `admin.router` under `/api/v1`.
  - `[new]` `tests/test_admin_monitoring.py` — tests verifying `user` receives `403`, `admin`/`superadmin` can inspect and export all prompts/answers/citations, audit export is logged, and no secrets/hashes leak.
- **Acceptance Criteria**:
  - `admin` and `superadmin` can filter and inspect every user prompt, intent classification, rewritten query, model answer, citations, and latency across all users.
  - Regular `user` receives `403` on every `/api/v1/admin/*` route.
  - `audit_log` remains strictly append-only (enforced by PostgreSQL trigger).
- **Verification**:
  ```powershell
  uv run python -m pytest tests/test_admin_monitoring.py tests/test_roles.py -v
  uv run python -m ruff check app/ tests/
  ```
- **Suggested Commit**: `feat: add admin prompt/answer monitoring, audit explorer, and metrics API`

---

### Module 6 — Web Application Frontend (`frontend`)
*Owns the institutional React + TypeScript + Vite + Tailwind CSS web app (`http://localhost:5173`): cookie/CSRF auth, Library-First post-login UX, streaming chat with PDF citation jumps, and Admin Console.*

#### Slice 6.1 — Frontend Shell, Cookie/CSRF Auth & Library-First Document Explorer
**Owner(s)**: `ui-builder`, `code-reviewer`
- **Files Touched**:
  - `[new]` `frontend/package.json`, `frontend/vite.config.ts`, `frontend/tsconfig.json`, `frontend/index.html`, `frontend/tailwind.config.ts`
  - `[new]` `frontend/src/api/client.ts` — fetch client enforcing `credentials: "include"`, automatic `X-CSRF-Token` on mutating calls, and `401` redirect; zero `localStorage` secret storage.
  - `[new]` `frontend/src/api/auth.ts`, `frontend/src/api/documents.ts`, `frontend/src/types/api.ts`
  - `[new]` `frontend/src/context/AuthContext.tsx` & `frontend/src/components/AppShell.tsx`
  - `[new]` `frontend/src/pages/LoginPage.tsx` & `frontend/src/pages/AcceptInvitePage.tsx`
  - `[new]` `frontend/src/pages/LibraryPage.tsx` & `frontend/src/components/PdfViewerDrawer.tsx` — **default post-login landing view** with search, multi-facet filters (`issuer`, `doc_type`, `status`, year), status badges, inline PDF viewer, and *"Ask AI about this document"* action.
  - `[new]` `frontend/src/__tests__/LibraryPage.test.tsx`
- **Acceptance Criteria**:
  - Logging in navigates directly to `/library` (Regulatory Document Library).
  - Filtering queries `/api/v1/documents` accurately and opening a regulation renders its PDF via `/api/v1/documents/{id}/file`.
  - TypeScript type-check, lint, Vitest tests, and Vite production build all pass.
- **Verification**:
  ```powershell
  Set-Location frontend; npm run typecheck; npm run lint; npm run test -- --run; npm run build
  ```
- **Suggested Commit**: `feat: scaffold frontend with cookie/CSRF auth and library-first PDF explorer`

#### Slice 6.2 — Frontend Compliance Chat Workspace & Admin Monitoring Console
**Owner(s)**: `ui-builder`, `test-qa-engineer`, `code-reviewer`
- **Files Touched**:
  - `[new]` `frontend/src/api/chat.ts` & `frontend/src/api/admin.ts`
  - `[new]` `frontend/src/pages/ChatPage.tsx`, `frontend/src/components/MessageBubble.tsx`, `frontend/src/components/CitationChip.tsx` — persisted conversation sidebar, SSE streaming safe-Markdown rendering (no `dangerouslySetInnerHTML`), intent/refusal indicators, and clickable citations jumping to the exact PDF page.
  - `[new]` `frontend/src/pages/admin/AdminMonitorPage.tsx` — cross-user Prompt & Answer Monitor with filters and CSV/JSON export.
  - `[new]` `frontend/src/pages/admin/AdminDocumentsPage.tsx` — multi-PDF drag-and-drop uploader, metadata/status editor, confirmed deletion.
  - `[new]` `frontend/src/pages/admin/AdminUsersAuditPage.tsx` — user invite/role/unlock/deactivate (`superadmin`) + immutable `audit_log` explorer (`admin`+).
  - `[modify]` `frontend/src/App.tsx` — role-guarded routes for `/chat` and `/admin/*`.
  - `[new]` `frontend/src/__tests__/ChatPage.test.tsx` & `frontend/src/__tests__/AdminMonitorPage.test.tsx`
- **Acceptance Criteria**:
  - Users can start, resume, rename, and delete persisted conversations with live SSE streaming; clicking any citation opens the PDF at the cited page; refusals show zero citations.
  - Role guards hide and block `/admin/*` from regular `user` accounts while giving `admin`/`superadmin` full prompt monitoring, document management, and audit access.
- **Verification**:
  ```powershell
  Set-Location frontend; npm run typecheck; npm run lint; npm run test -- --run; npm run build
  ```
- **Suggested Commit**: `feat: add streaming compliance chat and admin monitoring console UI`

---

### Module 7 — Evaluation & QA Harness (`evaluation` / `qa`)
*Owns versioned regulatory Q&A benchmarks measuring retrieval recall, intent routing accuracy, refusal precision, and cross-provider comparisons (including future Azure AI Foundry benchmarking).*

#### Slice 7.1 — Automated Retrieval, Intent & Groundedness Evaluation Suite
**Owner(s)**: `test-qa-engineer`, `rag-ml-engineer`
- **Files Touched**:
  - `[new]` `tests/evals/dataset.json` — versioned benchmark covering direct lookup, vague phrasing, multi-part reasoning, preamble lookup, multi-turn follow-ups, FR↔EN translation, near-topic unanswerable traps, off-topic queries, and prompt-injection attempts.
  - `[new]` `tests/evals/run_eval.py` — CLI runner supporting `--mode retrieval | intent | e2e` outputting Top-1/Top-3/Top-5 recall, intent classification accuracy, refusal zero-citation compliance, and a Markdown/JSON scorecard.
  - `[new]` `tests/test_eval_harness.py` — unit test verifying `run_eval.py` metric calculation and threshold gate behavior against deterministic stubs (no live API calls).
- **Acceptance Criteria**:
  - `run_eval.py --mode retrieval` runs offline against PostgreSQL + pgvector and verifies baseline recall (`>= 23/24` on the liquidation regulation, tracking preamble improvement).
  - Scorecard captures intent accuracy, refusal zero-citation rate (target `100%`), and latency for objective comparison across chunker/model/Azure AI Foundry experiments.
- **Verification**:
  ```powershell
  uv run python -m pytest tests/test_eval_harness.py -v
  uv run python tests/evals/run_eval.py --mode retrieval
  ```
- **Suggested Commit**: `test: add versioned retrieval, intent, and groundedness evaluation suite`

---

## 5. Recommended Cross-Module Execution Order

While modules keep ownership cleanly separated, build slices in this dependency order (items on the same stage can run in parallel across specialist agents):

| Stage | Slices | Milestone Unlocked |
| :--- | :--- | :--- |
| **Stage A — Green Baseline** | `1.1` + `3.1` | 3-tier RBAC fixed, `/ask` protected, Generator message bug fixed, all tests & lint green |
| **Stage B — Smart Grounded RAG** | `3.2` → `3.3` | Pre-RAG intent router, zero-citation refusals, follow-up rewriting, streaming engine |
| **Stage C — Stateful Chat & Library** | `4.1` → `4.2` *(parallel with `2.1`)* | Persisted multi-turn conversations, SSE `/ask/stream`, Document Library & PDF streaming API |
| **Stage D — Enterprise Governance** | `5.1` *(parallel with `1.2`)* | Admin Prompt/Answer Monitor, Audit Explorer, Invite Onboarding, Admin 2FA, Rate Limiting |
| **Stage E — Library-First Web App** | `6.1` → `6.2` | Complete end-to-end web platform (Login → Document Library → Streaming Chat → Admin Console) |
| **Stage F — Ingestion Scale & Evals** | `2.2` → `2.3` *(parallel with `7.1`)* | Chunking v2 (tables/hierarchies/OCR), Async Jobs, Official Web Loader, Formal Eval Benchmark |
