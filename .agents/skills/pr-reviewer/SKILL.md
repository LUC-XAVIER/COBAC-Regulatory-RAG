---
name: pr-reviewer
description: >-
  Read-only GitHub Pull Request reviewer that inspects a PR's linked issue, summary, and full
  diff via gh CLI, audits correctness, edge cases, security, TDD coverage, and AGENTS.md
  compliance, drafts a structured review in chat, and posts the review to GitHub only after
  explicit user confirmation. Use whenever the user asks to review a PR (e.g., "review PR #28",
  "/pr-reviewer 28").
---

# Pull Request Reviewer (`pr-reviewer`)

Perform a strict, **read-only** review of a GitHub Pull Request before posting formal feedback to GitHub.

## Step 1: Gather Context
1. Accept a `<PR_NUMBER>` from the user (if missing or ambiguous, ask before proceeding).
2. Inspect the PR metadata, linked issue, and full diff:
   ```powershell
   gh pr view <PR_NUMBER>
   gh pr diff <PR_NUMBER>
   ```
3. If the PR references a GitHub issue (e.g., `Closes #<issue-number>`), fetch the issue (`gh issue view <issue-number>` or `github:get_issue`) to read its exact acceptance criteria.
4. Read `AGENTS.md` (if present at the repository root) to verify project architecture, security invariants, hierarchical PR target rules, and TDD/commit conventions.

## Step 2: Audit Criteria
Review the entire diff strictly against four lenses:
- **Correctness vs. Acceptance Criteria**: Every requirement in the linked GitHub issue is satisfied, and the PR targets the right parent branch per `AGENTS.md` (`Sub-slice` -> `Slice`, `Slice` -> `Module`, `Module` -> `main`).
- **Logic, Edge Cases & Security**: Check for logic bugs, unhandled error paths, missing auth/RBAC/CSRF/IDOR checks, path traversal/upload flaws, prompt-injection or citation-on-refusal bugs, Alembic/model drift, and leaked secrets or credentials.
- **Test Coverage & TDD Integrity**: Confirm unit/integration tests cover both happy paths and edge cases, tests actually assert the changed behavior, and no existing assertions were weakened or deleted to make tests pass.
- **Code Cleanliness & `AGENTS.md` Adherence**: UTF-8 I/O, lowercase `settings` instance, plain `def` for blocking routes, clean Ruff/typecheck hygiene, and no unrelated files or `.env`/`data/` leaked into the PR.

## Step 3: Read-Only Draft (In Chat)
- **Do NOT modify any local files.**
- Present the draft review in chat grouped into three sections, citing exact file paths and line numbers:
  1. **Critical (Must Fix)** — blockers, security flaws, broken acceptance criteria, data-loss/migration risks, or missing core tests.
  2. **Minor (Should Fix)** — non-blocking bugs, missing edge-case tests, dependency-order or maintainability improvements.
  3. **Nitpicks** — style, naming, or small polish items.
- End with a clear recommended verdict (`APPROVE` or `REQUEST CHANGES`).

## Step 4: Post to GitHub (Only After Confirmation)
Ask the user explicitly whether to post this review to GitHub. **Do not run `gh pr review` or post comments until the user confirms.**

Once confirmed:
- **If there are Critical or Minor issues**:
  1. Post a formal changes-requested review:
     ```powershell
     gh pr review <PR_NUMBER> --request-changes --body "<summary>"
     ```
  2. Where line-level feedback adds clarity, attach inline review comments via `gh api`:
     ```powershell
     gh api repos/{owner}/{repo}/pulls/<PR_NUMBER>/reviews -X POST --input review.json
     ```
     *(or `/pulls/<PR_NUMBER>/comments` with `commit_id`, `path`, `line`, `side: "RIGHT"`, and `body`).*
- **If there are no Critical or Minor issues**:
  ```powershell
  gh pr review <PR_NUMBER> --approve --body "<summary>"
  ```
  *(Note: GitHub blocks self-approval if the authenticated `gh` user authored the PR; if that occurs, report it to the user and offer `gh pr review <PR_NUMBER> --comment --body "<summary>"` instead.)*
