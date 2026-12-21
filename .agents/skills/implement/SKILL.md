---
name: implement
description: >-
  End-to-end implementation workflow for a GitHub issue, vertical slice, or feature spec in
  COBAC Regulatory RAG. Use whenever the user asks to implement an issue (e.g. "implement #8",
  "work on Slice 1.1", "build issue #14"), execute a ticket, or ship a planned slice from start to PR.
---

# Implement Ticket / Vertical Slice

Execute a GitHub issue or spec end-to-end following this repository's strict TDD, security, and GitHub PR workflow.

## Step 1: Fetch & Confirm the Ticket
1. If the user passes a GitHub issue number (e.g., `#8`) or slice name (e.g., `Slice 1.1`), fetch the issue from `LUC-XAVIER/COBAC-Regulatory-RAG` via `github:get_issue` (or `github:list_issues` if given a slice title).
2. If the reference is ambiguous or matches multiple open issues, stop and ask the user to clarify.
3. State clearly before starting:
   - Issue number and exact title
   - Parent Module (and Parent Slice, if sub-slice)
   - Acceptance criteria and files to touch

## Step 2: Create a Dedicated Issue Branch (Hierarchical Flow)
- Never work on or push directly to `main`.
- Determine the parent branch from the issue hierarchy (`main` ← `module/<module-id>-<slug>` ← `<type>/<slice-id>-<slug>` ← `<type>/<subslice-id>-<slug>`):
  - For a **Slice**: base off its parent **Module branch** (e.g., `module/1-identity-access-security`). If that Module branch does not exist yet on `origin`, create it from `main` and push it first.
  - For a **Sub-slice**: base off its parent **Slice branch** (e.g., `feat/9-enterprise-user-lifecycle`). If that Slice branch does not exist yet on `origin`, create it from its parent Module branch and push it first.
  - For a **Module** PR: only opened into `main` once all child Slices are merged into the Module branch.
- Ensure working tree is clean of unrelated staged files (`git status`), then create and switch to `<type>/<issue-number>-<short-slug>`.

## Step 3: Follow TDD at Pre-Agreed Seams
- Load and follow the `tdd` skill (`.agents/skills/tdd/SKILL.md`):
  1. **Red**: Write unit and integration tests covering every acceptance criterion and security edge case first; run the targeted test file (`uv run python -m pytest tests/<file>.py -v`) and confirm the new tests fail as expected.
  2. **Green**: Implement the minimal clean changes (applying `db-migration` if models/schema change, or `frontend-feature` if touching `frontend/`). Never weaken or delete assertions to make tests pass.
  3. **Refactor**: Clean up code while keeping tests green.
- Delegate specialist sub-tasks to the matching custom agent in `.agents/agents/` when helpful (`rag-ml-engineer`, `api-backend-developer`, `security-auth-engineer`, `ui-builder`, `test-qa-engineer`).

## Step 4: Verify Incrementally, Then Full Suite
- During implementation: run targeted test files (`uv run python -m pytest tests/<target>.py -v`) and linter (`uv run python -m ruff check <changed paths>`) regularly.
- For frontend changes: run `npm run typecheck`, `npm run lint`, `npm run test -- --run`, and `npm run build` in `frontend/`.
- If retrieval, chunking, or prompts changed: load and run the `rag-eval` skill (`.agents/skills/rag-eval/SKILL.md`).
- Once implementation is complete: run the **full** suite once:
  ```powershell
  uv run python -m pytest -v
  uv run python -m ruff check .
  ```

## Step 5: Code & Security Review Gate
- Run a review of the branch diff using the `code-reviewer` subagent (and the `security-audit` skill `.agents/skills/security-audit/SKILL.md` for auth/API/data changes).
- Resolve every **Blocker** and **High** finding before shipping, re-running tests after fixes.

## Step 6: Commit & Open Pull Request
- Load and follow the `pr-ship` skill (`.agents/skills/pr-ship/SKILL.md`):
  - Verify zero leaked secrets (`git grep --cached -n -E "nvapi-|sk-ant"`).
  - Commit incrementally in **fine-grained atomic Conventional Commits** (typically 1–3 related files per logical unit, never one monolithic commit for an entire issue).
  - Push the issue branch and open a PR targeting its **parent issue's branch** (`Sub-slice` → `Slice branch`; `Slice` → `Module branch`; **ONLY a `Module branch` targets `main`** once all its slices are merged), with `Closes #<issue-number>`, a summary of changes, and exact verification results.
  - **Do not merge the PR yourself** — notify the user that the PR is ready for review.
