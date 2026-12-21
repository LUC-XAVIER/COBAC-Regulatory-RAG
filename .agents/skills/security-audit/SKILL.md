---
name: security-audit
description: >-
  Banking-grade security, RBAC, CSRF, IDOR, upload, audit-log, and LLM prompt-injection audit
  checklist for COBAC Regulatory RAG. Use before opening any PR touching auth, endpoints,
  database access, document uploads, or LLM prompts.
---

# Banking & Compliance Security Audit (`security-audit`)

Audit changed files against the non-negotiable security invariants required for regulated COBAC/CEMAC/BEAC banks and MFIs.

## Checklist

### 1. Authentication, RBAC & Session Controls
- [ ] Every route except `/`, `/docs`, `/openapi.json`, `/api/v1/auth/login`, and `/api/v1/auth/accept-invite` depends on `get_current_user`, `require_admin` (`admin` + `superadmin`), or `require_superadmin` (`superadmin` only).
- [ ] Mutating endpoints (`POST`, `PUT`, `PATCH`, `DELETE`) validate `X-CSRF-Token`.
- [ ] Session cookies keep `httponly=True`, `samesite="lax"`, `secure=settings.COOKIE_SECURE`.
- [ ] CORS never uses `allow_origins=["*"]` with `allow_credentials=True`.
- [ ] Login errors stay generic (no email/account enumeration), timing attacks mitigated via `verify_dummy`, and failed attempts locked with `with_for_update()`.

### 2. IDOR & Data Disclosure
- [ ] User-scoped resources (e.g., `conversations`, `messages`) always filter by `user_id == current_user.id` for regular users.
- [ ] Admin-only oversight (`/api/v1/admin/*`) enforces `require_admin` or `require_superadmin`.
- [ ] API responses never expose `password_hash`, `token_hash`, `storage_key`, raw filesystem paths, raw invite tokens, or TOTP secrets.

### 3. Document Uploads, Web Loader & Storage
- [ ] PDF uploads verify extension, `MAX_UPLOAD_MB` cap, and `%PDF-` magic bytes, and store under content-addressed `documents/<sha256>.pdf` keys with path-traversal protection.
- [ ] Web loaders enforce `robots.txt` and block SSRF targets (loopback, link-local, RFC1918 private IPs).

### 4. Immutable Audit Trail & Secrets Hygiene
- [ ] Sensitive actions (login/logout/password change, ingest, document view/update/delete, ask, admin export, user/role changes) append to `audit_log`; zero `UPDATE`/`DELETE` calls on `audit_log`.
- [ ] Run secret scan against staged changes:
  ```powershell
  git status --short
  git grep --cached -n -E "nvapi-|sk-ant|SECRET_KEY="
  ```
  *(Confirm zero real secrets and neither `.env` nor `data/` is staged.)*

### 5. LLM & RAG Safety
- [ ] Retrieved document text and prior conversation history are treated as untrusted data inside explicit `<context>` boundaries.
- [ ] Non-RAG intents and unanswerable regulatory refusals return `citations == []`.
- [ ] `abrogated` documents remain excluded from retrieval.

## Output
Summarize findings by severity (**Blocker**, **High**, **Medium**, **Nit**) with exact `file:line` references and clear fixes. Block PR submission if any **Blocker** or **High** item remains unresolved.
