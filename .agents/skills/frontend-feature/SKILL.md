---
name: frontend-feature
description: >-
  React + TypeScript + Vite + Tailwind CSS frontend development workflow for COBAC Regulatory
  RAG (frontend/, port 5173). Use when scaffolding or adding pages, components, SSE streaming
  chat UI, PDF viewer, or Admin Console views.
---

# Frontend Feature Workflow (`frontend-feature`)

Build and verify UI slices in `frontend/` aligned with the backend's cookie/CSRF security model and Library-First compliance UX.

## Architecture & Security Rules
1. **Cookie + CSRF Auth**:
   - Route all API calls through `frontend/src/api/client.ts` with `credentials: "include"`.
   - Attach `X-CSRF-Token` (read from the `csrf_token` cookie or `/api/v1/auth/me`) on every `POST`, `PUT`, `PATCH`, and `DELETE` call.
   - Never store session tokens, passwords, or secrets in `localStorage` or `sessionStorage`.
   - Redirect cleanly to `/login` on HTTP `401`.
2. **Library-First UX**:
   - Post-login default route is `/library` (Regulatory Document Library with issuer/type/status/year filters and inline PDF viewer fetching `/api/v1/documents/{id}/file`).
   - Compliance Chat (`/chat`) supports persisted conversation history, SSE streaming (`/api/v1/ask/stream`), zero citations on refusals/non-RAG turns, and clickable citations jumping directly to the cited PDF page.
   - Admin Console (`/admin/*`) is strictly role-gated (`admin`/`superadmin`) in both navigation and route guards.
3. **XSS & Rendering Safety**:
   - Render LLM Markdown responses with a safe Markdown renderer; never use `dangerouslySetInnerHTML` on LLM output or document snippets.
4. **Type Alignment**:
   - Keep `frontend/src/types/api.ts` strictly aligned with backend Pydantic v2 schemas in `app/schemas/`.

## TDD & Verification
1. Write failing Vitest + Testing Library tests in `frontend/src/__tests__/` first (Red).
2. Implement components/API hooks until tests pass (Green).
3. Run full frontend verification before committing:
   ```powershell
   Set-Location frontend; npm run typecheck; npm run lint; npm run test -- --run; npm run build
   ```
