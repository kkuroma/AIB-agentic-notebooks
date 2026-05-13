# AI Builders — Agentic Curriculum

A 3-week extension to the AI Builders program. Students build an agent from scratch
across three lessons: ReAct loop (lesson-1) → RAG memory (lesson-2) → programmatic
tool calling (lesson-3). Each lesson runs locally against a quantized Gemma model;
no API keys, no cloud inference.

## Prerequisites

You need three things: **Nix**, a **Hugging Face account with access to Gemma**, and
roughly **10 GB of free disk** for model weights.

### 1. Install Nix

This repo uses a Nix flake to pin Python, CUDA libraries, and the dev shell. If you
are not on NixOS, install Nix via the Determinate Systems installer (works on Linux
and macOS, enables flakes by default):

```bash
curl --proto '=https' --tlsv1.2 -sSf -L https://install.determinate.systems/nix | sh -s -- install
```

Restart your shell once the installer finishes. Verify with `nix --version`.

### 2. Get Hugging Face access

The `google/gemma-3-1b-it` weights (used by lesson-1) are gated. You need to:

1. Create an account at <https://huggingface.co>.
2. Visit <https://huggingface.co/google/gemma-3-1b-it> and click **Acknowledge license**
   to request access (granted instantly).
3. Generate a read-token at <https://huggingface.co/settings/tokens>.

The other two models (`unsloth/gemma-4-E4B-it-GGUF`, `nomic-ai/nomic-embed-text-v1.5`)
are open and do not require approval, but you'll authenticate once with the CLI so all
downloads use the same flow.

## Setup

### Clone and enter the dev shell

```bash
git clone <this-repo> lesson-agentic
cd lesson-agentic
nix develop          # first run takes ~5 min: builds Python env + CUDA libs
```

The dev shell activates a uv venv automatically and sets `PYTHONPATH` for the lesson
modules. If you use direnv, `direnv allow` will do this on every `cd`.

### Authenticate with Hugging Face

```bash
huggingface-cli login   # paste the token from step 2 above
```

### Download the models

All weights live under `./models/` (gitignored). Run from the repo root:

```bash
# Lesson 1 — HF transformers format, ~1.9 GB (gated; needs HF auth)
huggingface-cli download google/gemma-3-1b-it \
  --local-dir models/gemma-3-1b-it

# Lessons 2 & 3 — GGUF for llama-cpp, ~4.6 GB (open)
huggingface-cli download unsloth/gemma-4-E4B-it-GGUF \
  gemma-4-E4B-it-Q4_0.gguf \
  --local-dir models

# Embeddings for lessons 2 & 3 — ~2.1 GB (open)
huggingface-cli download nomic-ai/nomic-embed-text-v1.5 \
  --local-dir models/nomic-embed-text-v1.5
```

Total: ~8.6 GB on disk after extraction.

## Running the lessons

Always run from the repo root — scripts add their own lesson directory to `sys.path`.

**Lesson 1 (ReAct loop, transformers backend):**
```bash
uv run python lesson-1/scripts/run_all.py
```

**Lessons 2 & 3 (RAG / tools, llama-cpp server):**

Start the inference server in one terminal:
```bash
uv run python -m llama_cpp.server \
  --model models/gemma-4-E4B-it-Q4_0.gguf \
  --n_gpu_layers -1 --n_ctx 16384 \
  --host 127.0.0.1 --port 8000
```

Then in another terminal:
```bash
uv run python lesson-2/scripts/run_all.py
uv run python lesson-3/scripts/run_all.py
```

Or skip the manual server and use the built-in context manager, which spawns the
server for the duration of `run_all.py`:
```bash
uv run python lesson-3/scripts/run_all.py   # auto-starts the server
```

Each lesson writes metrics to `lesson-N/artifacts/metrics.json` and per-section
records to `lesson-N/artifacts/baselines/*.jsonl`.

## Hardware

- **GPU**: any CUDA-capable card with ≥ 6 GB VRAM. Tested on a 3090.
- **CPU-only**: works for lesson 1, slow for 2 & 3 (~30 s/token for gemma-4-E4B).
- **Apple Silicon**: replace the CUDA-specific bits in `flake.nix`; llama-cpp builds
  with Metal automatically.

## Layout

```
lesson-1/   ReAct loop (transformers, gemma-3-1b-it)
lesson-2/   RAG + memory (llama-cpp, LanceDB, nomic embeddings)
lesson-3/   Tool calling (ToolRegistry, ChatAgent, safety demos)
models/     Downloaded weights — gitignored
flake.nix   Nix dev shell
```

## Troubleshooting

- **"403 forbidden" on the gemma-3-1b-it download**: you haven't accepted the
  license on the model page. Visit it in a browser, click acknowledge, then retry.
- **`llama_cpp` build fails**: run inside `nix develop` so CUDA toolkit and
  `LD_LIBRARY_PATH` are set. Outside Nix you need `CMAKE_ARGS="-DGGML_CUDA=on"`
  before `pip install llama-cpp-python`.
- **Server doesn't start**: check port 8000 isn't taken (`lsof -i :8000`).
