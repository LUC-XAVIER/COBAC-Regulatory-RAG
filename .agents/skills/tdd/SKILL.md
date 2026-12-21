---
name: tdd
description: >-
  Strict Red-Green-Refactor Test-Driven Development workflow tailored to COBAC Regulatory RAG
  (pytest + PostgreSQL cobac_rag_test rollback fixtures + Vitest). Use before writing any
  implementation code for an issue, bug fix, or feature slice.
---

# Test-Driven Development (`tdd`)

Follow strict Red-Green-Refactor for every backend and frontend change in this repository.

## Phase 1: Red (Write Failing Tests First)
1. Translate every acceptance criterion and edge case from the issue/spec into concrete tests **before** editing application code:
   - **Backend**: `tests/test_<feature>.py`
   - **Frontend**: `frontend/src/__tests__/<Component>.test.tsx`
2. Cover both happy paths and mandatory banking/RAG failure modes where applicable:
   - Auth & RBAC: unauthenticated `401`, missing/invalid `X-CSRF-Token` `403`, wrong role `403` (`user` vs `admin` vs `superadmin`), cross-user IDOR `403`/`404`.
   - RAG & Intent: zero citations on refusals and non-RAG intents, `abrogated` documents excluded, upstream `openai.OpenAIError` mapped to `502`.
   - Storage & Ingest: `%PDF-` magic-byte check, size cap, SHA-256 duplicate skip, atomic rollback cleanup on DB failure, `storage_key` never leaked.
3. Follow repository test fixtures & isolation rules:
   - Use `db_session` from `tests/conftest.py` for PostgreSQL tests (isolated `cobac_rag_test` database with per-test savepoint rollback).
   - Never make live NVIDIA API calls in pytest—mock `Generator`, `IntentRouter`, and `QueryRewriter` deterministically.
   - Write mutation-resistant assertions that genuinely fail if the core behavior is broken.
4. Run the targeted test file and **verify the new tests fail for the right reason**:
   ```powershell
   uv run python -m pytest tests/test_<feature>.py -v
   ```

## Phase 2: Green (Minimal Implementation)
1. Write the smallest clean implementation needed to satisfy all new tests and acceptance criteria.
2. Re-run the targeted test file frequently until every test passes:
   ```powershell
   uv run python -m pytest tests/test_<feature>.py -v
   ```
3. **Never** weaken, skip, or delete assertions just to make tests pass.

## Phase 3: Refactor & Final Verification
1. Refactor for readability, type safety, and adherence to `AGENTS.md` (explicit `encoding="utf-8"`, lowercase `settings`, plain `def` for blocking routes).
2. Run the full test suite and linter once before committing:
   ```powershell
   uv run python -m pytest -v
   uv run python -m ruff check .
   ```
   *(For frontend changes, also run `Set-Location frontend; npm run typecheck; npm run lint; npm run test -- --run`.)*
