---
name: db-migration
description: >-
  Safe SQLAlchemy 2.0 + Alembic + pgvector schema migration runbook for COBAC Regulatory RAG.
  Use whenever adding or modifying tables, columns, indexes, check constraints, or triggers in
  app/db/models.py and migrations/versions/.
---

# Database & Alembic Migration Runbook (`db-migration`)

Keep `app/db/models.py` and `migrations/versions/` in strict 1:1 parity on PostgreSQL 16 + `pgvector`.

## Rules
1. **Strict Model/Migration Parity**: Every table, column, `CheckConstraint`, index, and default in `app/db/models.py` must match the latest Alembic migration (remembering that `tests/conftest.py` builds `cobac_rag_test` from `Base.metadata`, while production uses Alembic).
2. **Non-Empty Table Safety**: When adding a `nullable=False` column to an existing table, supply a temporary `server_default` and then drop it with `op.alter_column(..., server_default=None)` so existing rows migrate cleanly while new inserts must set the field explicitly.
3. **Preserve Audit Immutability**: Never drop or weaken the `audit_log_no_change` trigger (`BEFORE UPDATE OR DELETE ON audit_log`).
4. **Always Reversible**: Every migration must implement both `upgrade()` and a clean, working `downgrade()`.
5. **Sequential Naming**: Number migrations sequentially (`0005_<short_slug>.py`, `0006_...`) with explicit `revision` and `down_revision`.

## Procedure
1. Ensure PostgreSQL container is running:
   ```powershell
   docker compose up -d
   docker compose ps
   ```
2. Update `app/db/models.py` and write/generate the migration in `migrations/versions/`.
   *(If using autogenerate: `uv run python -m alembic revision --autogenerate -m "<desc>"`, then inspect and hand-verify every line—especially pgvector `Vector`, `TSVECTOR`, `JSONB`, and `CheckConstraint` diffs.)*
3. Verify full forward, rollback, and re-apply cycle:
   ```powershell
   uv run python -m alembic current
   uv run python -m alembic upgrade head
   uv run python -m alembic downgrade <previous_revision>
   uv run python -m alembic upgrade head
   uv run python db_check.py
   ```
4. Run DB-backed tests to confirm `Base.metadata` and migrations agree:
   ```powershell
   uv run python -m pytest -v
   ```
