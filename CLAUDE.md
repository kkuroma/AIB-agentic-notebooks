# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository purpose

Working directory for authoring the **AI Builders Agentic Curriculum** — a 3-week extension to the upstream `curriculum/` teaching students to build an agent from scratch (ReAct loop → RAG memory → programmatic tool use). The lessons are designed so each week **imports the prior week's module** (`lesson-1.chat_agent` → `lesson-2.rag_store` → lesson-3 tools), so continuity across lessons is a hard constraint when editing specs.

The repo is a mix of:
- **Curriculum design docs** (Markdown specs, not code): `AI-builders/AIB-Agentic-Curriculum.md` is the master plan; `lesson-{1,2,3}/notebook.md` are the cell-by-cell notebook specifications; `lesson-{1,2,3}/slides/slides.md` are the lecture slides.
- **Upstream curriculum** under `curriculum/` — the existing 8-week AI Builders program (notebooks + data). Generally treat as reference material; don't edit unless asked.
- **Local model weights & inference harness**: `models/gemma-3-1b-it` (the LLM used throughout all three lessons) and `models/nomic-embed-text-v1.5` (embeddings for lesson 2+). `inference.py` is a standalone benchmark script for the gemma model on a local 3090.

This is a git repo (main branch). No test suite, no lint config.

## Environment

**Primary**: NixOS + flakes. `nix develop` at repo root activates the dev shell (`DEV_SHELL=aibuilders`), sets `LD_LIBRARY_PATH` for prebuilt CUDA wheels, and activates the uv venv. `.envrc` calls `use flake` and sets `PYTHONPATH=lesson-2:lesson-3` so scripts run from root without extra flags.

**Fallback**: plain uv. `uv sync` at repo root installs everything from `pyproject.toml` (one unified env for all three lessons). `uv sync --extra notebook` adds jupyter/nbclient.

```bash
# Always run from repo root — never cd into a lesson subdirectory
uv run python lesson-2/scripts/s03_rag_variants.py   # correct
uv run python lesson-2/scripts/run_all.py            # correct
```

Scripts add their own `lesson-X/` directory to `sys.path` via a 3-line block right after the opening docstring — no `PYTHONPATH` needed once `.envrc` is active (direnv sources it automatically on `cd`).

**Models** (all under `./models/`, never lesson-specific):
- `gemma-4-E4B-it-Q4_0.gguf` — headline GGUF for lessons 2–3
- `gemma-3-4b-it-Q4_0.gguf` — fallback GGUF
- `gemma-3-1b-it/` — HF weights for lesson 1 (transformers)
- `nomic-embed-text-v1.5/` — embeddings for lessons 2–3

**Inference server** (lessons 2–3): `uv run python -m llama_cpp.server --model models/gemma-4-E4B-it-Q4_0.gguf --n_gpu_layers -1 --n_ctx 16384 --host 127.0.0.1 --port 8000`. Start from repo root; `scripts/llm_server.py` is a context-manager wrapper that auto-starts and polls `/v1/models`. Server is idempotent — if already running it no-ops.

`curriculum/requirements.txt` is a separate file for the upstream 8-week program — don't conflate.

## Architecture of the agent curriculum (what the lessons build toward)

Read `AI-builders/AIB-Agentic-Curriculum.md` first for the full design rationale. The three lessons compose a single agent:

- **Lesson 1 — The Agentic Loop**: `ChatAgent` class implementing ReAct (Thought/Action/Observation) from scratch over raw `transformers` calls, no framework. Includes memory compression (truncate vs. rolling summary), trajectory visualization with `networkx`, and intentional failure-mode demos (infinite loops, prompt injection, sycophancy, lost-in-the-middle).
- **Lesson 2 — Memory & RAG**: `RAGStore` built on `lancedb` + `sentence-transformers` (nomic-embed-text-v1.5) + `rank-bm25` for hybrid retrieval. Extends `ChatAgent` with a `retrieve` tool. PDF ingestion via `pypdf`, chunking, evaluation with retrieval metrics.
- **Lesson 3 — Programmatic Tool Calling**: `ToolRegistry` using Pydantic input models, `pydantic-ai`-style tool schemas. Tools: web search, `httpx`+`trafilatura` fetch, summarize-and-store into the RAG from lesson 2, query-store. Full agent that can research a topic end-to-end.

Because lesson N imports lesson N-1's module, changes to a lesson's public class shape (`ChatAgent.__init__` signature, `RAGStore` API, tool registry protocol) must be propagated through later lessons' notebook specs.

## Conventions specific to this repo

- **Model choice is intentional and fixed**: `google/gemma-3-1b-it` in bf16. It's small enough for Colab free-tier and small enough to *visibly fail* on multi-hop tasks without tools — that failure is pedagogical. Don't silently upgrade to a larger model in specs.
- **Few-shot examples in system prompts are non-negotiable** for the 1B model — the ReAct format won't be followed reliably without them. If editing a prompt spec, preserve the few-shots.
- Notebook specs (`notebook.md`) describe **cells, not prose** — each section lists cells with concrete code sketches. Keep that structure when editing.
- Slides (`slides/slides.md`) are Markdown-based (likely Marp/Slidev-style); don't reformat to a different slide tool without asking.
