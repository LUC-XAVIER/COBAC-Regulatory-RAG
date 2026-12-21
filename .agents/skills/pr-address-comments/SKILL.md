---
name: pr-address-comments
description: >-
  Checks out an existing GitHub Pull Request branch, fetches all general and inline review
  comments, plans fixes with the user, implements each fix using strict TDD (Red-Green-Refactor),
  commits with Conventional Commits, pushes to the PR branch, and posts a resolution summary
  comment on GitHub. Use whenever the user asks to address PR feedback or fix review comments
  (e.g., "address comments on PR #28", "/pr-address-comments 28").
---

# Address Pull Request Review Comments (`pr-address-comments`)

Resolve GitHub PR review feedback systematically using TDD without skipping verification or self-merging.

## Step 1: Sync Branch & Read Feedback
1. Accept a `<PR_NUMBER>` from the user (if missing, ask before proceeding).
2. Check out the PR branch locally:
   ```powershell
   gh pr checkout <PR_NUMBER>
   ```
3. Fetch **all** review feedback—general PR comments, review bodies, and inline line-level comments:
   ```powershell
   gh pr view <PR_NUMBER> --comments
   gh api repos/{owner}/{repo}/pulls/<PR_NUMBER>/comments
   gh api repos/{owner}/{repo}/pulls/<PR_NUMBER>/reviews
   ```
4. Read `AGENTS.md` to verify project conventions, TDD rules, and security invariants.

## Step 2: Plan Fixes
- Enumerate every requested change and inline comment from the review (file path, line, reviewer ask).
- Explain the planned fix for each item clearly to the user **before** editing application code.
- If any comment is ambiguous or conflicts with requirements, ask the user to clarify first.

## Step 3: TDD Implementation
Follow `AGENTS.md` and `.agents/skills/tdd/SKILL.md` strictly for every requested fix:
1. **Red**: Write or update unit/integration tests covering each review finding first; run the targeted test file (`uv run python -m pytest tests/<file>.py -v`) and confirm the new tests fail as expected.
2. **Green**: Implement the fixes cleanly until all new and existing tests pass. Never weaken or delete assertions to make tests pass.
3. **Refactor & Verify**: Refactor for clarity and run the full test suite and linter:
   ```powershell
   uv run python -m pytest -v
   uv run python -m ruff check .
   ```
   *(If `frontend/` was modified, also run `Set-Location frontend; npm run typecheck; npm run lint; npm run test -- --run; npm run build`.)*

## Step 4: Commit, Push & Reply on the PR
1. Verify workspace hygiene and zero leaked secrets:
   ```powershell
   git status --short
   git grep --cached -n -E "nvapi-|sk-ant"
   ```
2. Make atomic Conventional Commits describing the review fixes (e.g., `fix(review): address edge case in parser`, `test(review): assert ask_failed audit payload`).
3. Push directly to the PR branch (never to `main`):
   ```powershell
   git push
   ```
4. Post a concise summary comment on the PR listing each addressed comment, the commit SHA(s), and exact test/lint results:
   ```powershell
   gh pr comment <PR_NUMBER> --body "<summary of fixes>"
   ```
5. **Do not merge the PR yourself** — notify the user that the fixes are pushed and ready for re-review.
