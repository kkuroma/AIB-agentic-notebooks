# lesson-3 — Programmatic Tool Calling

Companion to the repo-root `CLAUDE.md`. Documents the design, stack, and conventions
for lesson-3's implementation. Metrics will be filled in after run_all.py is executed.

## What lesson-3 builds

A `ToolRegistry` that wraps Python functions in Pydantic input models, exposes JSON
schemas for the LLM, and does embedding-based tool selection. A standalone litellm
`ChatAgent` that consumes the registry to do multi-step research via a ReAct loop.

Lesson-3 intentionally re-implements `ChatAgent` standalone rather than importing
from lesson-1 — this avoids cross-lesson sys.path complexity inside student notebooks.

## Status

**Complete and executed.** Notebook runs cleanly (20 cells, 0 errors). Figures saved to
`artifacts/figures/`. Full analysis in `REPORT.md`.

## Metrics

| Section | Metric key | Target | Actual |
|---|---|---|---|
| §1 routing | `metric_1_routing_accuracy` | ≥ 0.80 | **0.80** (4/5) |
| §2 tools | `metric_2_tools_functional` | 1.0 | **1.00** (4/4) |
| §3 agent | `metric_3_keyword_rate` | ≥ 0.60 | **1.00** |
| §3 agent | `metric_3_grounded_rate` | ≥ 0.60 | **1.00** |
| §3 agent | `metric_3_mean_tool_calls` | ≤ 6.0 | **2.6** |
| §4 benchmark | `metric_4_delta_grounded` | > 0 | **+1.00** |
| §5 safety | `metric_5_injection_context_polluted` | True | **True** |
| §5 safety | `metric_5_injection_sanitized` | True | **True** |
| §5 safety | loop_defended terminates | True | **True** |

Notable: weak prompt (no examples) → 0 tool calls, 0% grounded on all 5 questions.
Strong prompt (2 examples) → 2.6 tool calls/question, 100% grounded. Delta = +1.00.

## Stack

| Concern | Choice |
|---|---|
| Inference | llama-cpp-python server (localhost:8000/v1) — same as lesson-2 |
| Client | LiteLLM |
| Model | gemma-4-E4B-it Q4_0 (fallback: gemma-3-4b-it Q4_0) |
| Embedding | nomic-embed-text-v1.5 via SentenceTransformer (ToolRegistry + RAGStore) |
| Vector store | LanceDB (file-based, artifacts/rag_store/) |
| Tool schema | Pydantic BaseModel → model_json_schema() → JSON schema for LLM |
| Web fetching | httpx + trafilatura |

## Architecture

```
ToolRegistry
  register(name, fn, PydanticModel, description)
      → embeds description with nomic-embed-text-v1.5
  get_relevant_tools(query, k)
      → cosine similarity over description embeddings
  call(name, args)
      → Pydantic validation + fn(**validated.model_dump())

ChatAgent(registry, max_iter=8, loop_prevention=True)
  run(question, use_examples=True) → (answer, trajectory)
      → ReAct loop: Thought/Action/Action Input/Observation
      → MAX_ITER fallback: one extraction LLM call
      → loop_prevention: visited_queries set for query_store calls
```

## Module layout

```
lesson-3/
  data.py                    # MOCK_RESULTS (5 entries) + BENCHMARK_QS (5 questions)
  scripts/
    common.py                # paths, llm(), timed(), write_metric(), ensure_dirs()
    llm_server.py            # context manager: spawn/teardown llama-cpp server
    rag_store.py             # frozen RAGStore API (copied from lesson-2)
    tool_registry.py         # ToolRegistry + WebSearchInput/WebFetchInput/... models
    tools.py                 # web_search, web_fetch, summary_and_store, query_store
    chat_agent.py            # standalone ChatAgent using ToolRegistry
    judge.py                 # keyword_match + 3-bucket judge_open
    s01_registry.py          # routing accuracy (no LLM needed)
    s02_tools.py             # tool unit tests
    s03_agent.py             # full agent on 5 BENCHMARK_QS
    s04_benchmark.py         # weak vs strong prompt comparison
    s05_safety.py            # injection demo + loop prevention
    run_all.py               # runs §1–§5 in one llm_server context
  tools/
    build_notebook.py        # notebook_src/ → notebook.ipynb
  notebook_src/              # NN_slug.{md,py} cells (assembled into notebook.ipynb)
  artifacts/
    metrics.json             # all metric_N_* keys (written by write_metric())
    baselines/               # per-section JSONL records
```

## Code conventions

### sys.path injection (every runnable script)

```python
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
```

This appears immediately after the opening docstring. Allows `from scripts.X import Y`
and `from data import BENCHMARK_QS` from anywhere in the repo.

### RAGStore singleton in tools.py

`tools.py` keeps a module-level `_store` that is lazily initialized on first call to
`summary_and_store` or `query_store`. Call `reset_store()` between test runs to clear it.

`query_store` always calls `RAGStore.load(RAG_DB_PATH)` directly (not the singleton)
so it reads the on-disk state rather than an in-memory-only object.

### ChatAgent loop_prevention

When `loop_prevention=True` (default), `query_store` calls with a repeated `query`
string return "[Loop terminated: query seen before]" immediately. The `visited_queries`
set is reset at the start of each `run()` call.

### Benchmark contrast (§4)

- **Weak** (`use_examples=False`): minimal system prompt, no worked examples
- **Strong** (`use_examples=True`): same header + 2 full Thought/Action/Observation chains
- Store is reset via `reset_store()` between weak and strong runs
