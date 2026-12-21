---
name: pr-ship
description: >-
  Standard GitHub commit, secret-scan, branch push, and Pull Request workflow for COBAC
  Regulatory RAG. Use whenever committing a completed task/slice or opening a PR for review.
---

# Commit & Open Pull Request (`pr-ship`)

Ship verified changes cleanly while strictly enforcing branch protection, Conventional Commits, secret hygiene, and human PR review.

## Hard Rules
- **Never push directly to `main`.**
- **Hierarchical PR targets ONLY**:
  - `Sub-slice` branch (`<type>/<subslice-id>-<slug>`) → PR targeting its **parent Slice branch**
  - `Slice` branch (`<type>/<slice-id>-<slug>`) → PR targeting its **parent Module branch** (after all of its sub-slices, if any, are merged into the Slice branch)
  - `Module` branch (`module/<module-id>-<slug>`) → PR targeting **`main`** (ONLY after all Slices of the Module are merged into the Module branch)
  - Never open a Slice or Sub-slice PR directly against `main`.
- **Never merge a PR yourself** — always notify the user when the PR is ready for review.
- **Never stage or commit `.env`, `data/`, or secrets.**

## Step 1: Verify Branch & Workspace Hygiene
```powershell
git branch --show-current
git status --short
```
- Confirm branch matches `<type>/<issue-number>-<short-slug>` (e.g., `fix/8-complete-superadmin-rbac`).
- Confirm `.env` and `data/` are NOT listed.

## Step 2: Run Final Tests & Linter
```powershell
uv run python -m pytest -v
uv run python -m ruff check .
```
If `frontend/` was modified:
```powershell
Set-Location frontend; npm run typecheck; npm run lint; npm run test -- --run; npm run build
```

## Step 3: Stage, Scan for Secrets & Commit (Fine-Grained Atomic Commits)
1. Do **not** bundle an entire issue into one monolithic commit. Group changes into small, self-contained logical units (typically **1–3 tightly related files** per commit, e.g. dependencies, config/interface, service logic, API router, tests) and stage/commit each unit in dependency order so every commit is cleanly reviewable.
2. Before each commit, scan staged diff for leaked keys (must return zero real secrets):
   ```powershell
   git grep --cached -n -E "nvapi-|sk-ant"
   ```
3. Commit each logical unit using Conventional Commits:
   - Completed logical unit: `<type>: <concise message>`
   - Intentionally unfinished feature: `<type>: (WIP) <concise message>`
   - Allowed types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `perf`, `security`, `build`.

## Step 4: Push Branch & Open Pull Request
1. Ensure the parent target branch (`module/<id>-<slug>` or parent slice branch) exists on `origin`; if not, create it from its own parent and push it first.
2. Push the feature branch (`git push -u origin <branch-name>`).
3. Open a Pull Request targeting the **parent branch** (`base: "<parent-branch>"`; `base: "main"` ONLY for a completed Module branch) via `github:create_pull_request` (owner `LUC-XAVIER`, repo `COBAC-Regulatory-RAG`):
   - **Title**: `<type>: <concise summary> (#<issue-number>)`
   - **Body**:
     - `Closes #<issue-number>` (and `Parent: #<parent-issue>` when targeting a Module or Slice branch)
     - Concise summary of changes
     - Exact verification commands run and pass/fail counts
     - Any migration or `.env.example` notes
4. Share the PR link with the user and wait for their review and merge.
5. **Post-merge Issue Housekeeping**: Once the user approves and the PR is merged (especially for Sub-slice/Slice PRs targeting non-default branches where GitHub does not auto-close `Closes #<n>`), tick all completed acceptance/checklist items and close the issue on GitHub (`github:update_issue`), and tick the corresponding child item on its parent issue (closing the parent once its own PR is merged and all children are complete).
