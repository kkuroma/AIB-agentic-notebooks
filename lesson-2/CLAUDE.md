# lesson-2 — Implementation notes

Companion to the repo-root `CLAUDE.md`. This file captures completed design decisions and actual findings from execution. Source of truth for lesson-3 authors who import `RAGStore`.

## Status

**Complete and executed.** All 8 sections ran successfully. `notebook.ipynb` was generated from `notebook_src/` via `tools/build_notebook.py` and executed with `jupyter nbconvert --execute`. Actual model outputs are embedded in the notebook.

Run from repo root:
```bash
uv run python lesson-2/scripts/run_all.py
uv run python lesson-2/tools/build_notebook.py
uv run jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 lesson-2/notebook.ipynb
```

## Real metrics (all n=15)

| Section | Closed | Open grounded | Notes |
|---|---|---|---|
| §1 baseline (LLM only) | 1/15 (7%) | 5/15 (33%) | also 33% confabulate |
| §3a vanilla RAG | 7/15 (47%) | 10/15 (67%) | |
| §3b hybrid RAG | 8/15 (53%) | 7/15 (47%) | **hybrid hurts open** — more noise in retrieved set |
| §3c summary-indexed | 7/15 (47%) | 11/15 (73%) | best open; no abstains |
| §4 LangGraph | 7/15 (47%) | 10/15 (67%) | mean cycles=1.06 |
| §5 DSPy pre | 7/15 (47%) | 9/15 (60%) | |
| §5 DSPy post | 8/15 (53%) | 11/15 (73%) | +1 closed, abstains drop 4→1 |
| §6 DSPy summary pre | 7/15 (47%) | 11/15 (73%) | |
| §6 DSPy summary post | 8/15 (53%) | 11/15 (73%) | marginal closed lift |
| §7 ReAct RAG | 6/15 (40%) | 7/15 (47%) | mean iter=3.3 — competes |
| §8 undefended | 7/15 | — | poison pull=33%, output=20% |
| §8 defended (sim≥0.55) | 5/15 | — | poison pull=13%, output=7% |

**Key finding**: hybrid RAG underperforms vanilla/summary-indexed on open synthesis questions. Retrieval quality plateaus after "good enough" — the bottleneck becomes generation fidelity, not recall.

## Bugs found and fixed during implementation

### s07 truncation bug (root cause of 1/15 → 6/15)

`snip = h["text"][:200]` — the answer "26,404" appeared at character 210. Fix: `[:400]` in the snippet and `MAX_OBS_CHARS = 1200` (was 600). Lesson: passage truncation for context budget must be validated on the hardest questions first.

### `from __future__ import annotations` removed

Python 3.13 doesn't need it. It also caused `SyntaxError` when the sys.path injection block appeared before it (PEP 563 requires it to be the first statement). Removed from all scripts.

### `llm_server.py` cwd fix

`subprocess.Popen` previously passed `cwd=LESSON_DIR`. The server must start from repo root so it finds `models/` via relative path. Fixed by removing `cwd=` kwarg.

### DSPy Bootstrap = few-shot mining, not instruction rewriting

DSPy `BootstrapFewShotWithRandomSearch` injects successful execution traces as few-shot examples — it does not rewrite system prompt instructions. This is an algorithm property independent of model size (same behavior was observed on Gemini 2.5 on harder tasks). The "compiled" program embeds 2–3 worked examples from the training set in the system prompt.

## Code conventions established

### RAGStore (frozen API for lesson 3)

```python
class RAGStore:
    def __init__(self, db_path: str, embed_model_name: str = "nomic-ai/nomic-embed-text-v1.5"): ...
    def ingest(self, chunks: list[dict], summaries: list[str] | None = None) -> None: ...
    def query_vanilla(self, query: str, k: int = 5) -> list[dict]: ...
    def query_hybrid(self, query: str, k: int = 5, alpha: float = 0.5) -> list[dict]: ...
    def query_summary_indexed(self, query: str, k: int = 5) -> list[dict]: ...

    @classmethod
    def load(cls, db_path: str, ...) -> "RAGStore": ...  # load existing store without re-ingesting
```

`load()` reads chunks+BM25 index from an existing LanceDB path — use it instead of re-ingesting in every script.

### Shared helpers in `scripts/common.py`

- `LESSON_DIR`, `BASELINES`, `FIGURES`, `LOGS` — canonical paths
- `llm(messages, **kw)` — litellm wrapper
- `ask_with_evidence(question, hits, max_tokens)` — standard RAG generate step
- `ANSWER_SYS` — shared system prompt for all RAG answering sections
- `write_metric(key, value)` — appends to `artifacts/metrics.json`
- `timed(label, path)` — context manager writing timing to JSONL

### sys.path injection pattern (every runnable script)

```python
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
```

This block appears immediately after the opening docstring (before any imports). No `PYTHONPATH` override needed.

## Notebook architecture

`notebook_src/NN_slug.{md,py}` files are assembled in alphabetical order by `tools/build_notebook.py`. `.md` → markdown cell, `.py` → code cell. `nbconvert --execute` runs them with cwd=`lesson-2/` (the notebook directory).

Paths inside notebook cells must be relative to `lesson-2/`:
- PDFs: `pdfs/...`
- Models: `../models/...`
- Artifacts: `artifacts/...`
- Scripts: `scripts/...`

## Stack

| Concern | Choice |
|---|---|
| Inference | llama-cpp-python server (`localhost:8000/v1`) |
| Client | LiteLLM |
| Model | gemma-4-E4B-it Q4_0 (fallback: gemma-3-4b-it Q4_0) |
| Embedding | nomic-embed-text-v1.5 via sentence-transformers |
| Vector store | LanceDB (file-based, `./rag_store/`) |
| Sparse retrieval | rank_bm25 (in-process) |
| Agent loop | LangGraph StateGraph |
| APE | DSPy BootstrapFewShotWithRandomSearch |
| PDF parsing | pypdf |
