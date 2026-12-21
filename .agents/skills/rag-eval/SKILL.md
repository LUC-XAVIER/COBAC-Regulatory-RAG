---
name: rag-eval
description: >-
  Run and interpret chunking, E5 token-budget, hybrid retrieval recall, and intent-routing
  evaluations for COBAC Regulatory RAG. Use after modifying chunking.py, loader.py,
  retriever.py, intent_router.py, query_rewriter.py, or prompt_builder.py.
---

# RAG & Retrieval Evaluation (`rag-eval`)

Measure retrieval quality, chunk token budgets, and intent/refusal precision objectively—never guess whether an ML/NLP change helped.

## Prerequisites
- PostgreSQL + pgvector container running (`docker compose up -d`).
- Embedding model cached locally (`HF_HUB_OFFLINE=1` default in `app/main.py`).
- At least one reference COBAC regulation PDF ingested into PostgreSQL (`uv run python db_check.py` shows `documents > 0` and `chunks > 0`).

## Evaluation Steps
1. **Inspect Chunk Boundaries & Token Ceiling** (after any `loader.py` or `chunking.py` edit):
   - Re-ingest the reference PDF cleanly if chunking logic changed.
   - Verify no chunk exceeds the `intfloat/multilingual-e5-small` 512-token limit:
     ```powershell
     uv run python inspect_chunks.py
     uv run python count_tokens.py
     ```
2. **Run Retrieval Recall Benchmark**:
   - Current script (pre-Slice 7.1):
     ```powershell
     uv run python eval_retriever.py
     ```
   - Versioned harness (once Slice 7.1 exists):
     ```powershell
     uv run python tests/evals/run_eval.py --mode retrieval
     ```
3. **Run Intent & End-to-End Benchmarks** (opt-in when testing live LLM/intent changes; consumes NVIDIA quota):
   ```powershell
   uv run python tests/evals/run_eval.py --mode intent
   uv run python tests/evals/run_eval.py --mode e2e
   ```

## Acceptance Thresholds & Reporting
Report before/after deltas concisely:
- **Retrieval Top-5 Recall**: must match or beat the established `23/24` baseline on the liquidation regulation (tracking improvement on the preamble query).
- **Token Ceiling**: `0` chunks over `512` E5 tokens.
- **Refusal / Non-RAG Zero-Citation Rate**: `100%` (zero citations attached to refusals, chitchat, translations, or prompt-injection attempts).
- **Abrogated Exclusion**: `0` chunks returned from documents with `status = 'abrogated'`.

If a metric regresses, revert or tune the change before committing.
