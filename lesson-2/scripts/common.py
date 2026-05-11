"""Shared infrastructure for lesson-2 scripts.

NixOS LD_LIBRARY_PATH plumbing happens here at import time so every downstream
script (and any subprocess they spawn with default `env=None`) inherits the
right loader paths for prebuilt CUDA wheels (llama-cpp-python, tokenizers,
torch). See memory `feedback_nixos_ld_library_path`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path as _Path

# Allow running scripts from repo root: `PYTHONPATH=lesson-2 uv run python lesson-2/scripts/...`
# Also handles direct execution: `python lesson-2/scripts/s07...` with no PYTHONPATH set.
_lesson_dir = _Path(__file__).resolve().parents[1]
if str(_lesson_dir) not in sys.path:
    sys.path.insert(0, str(_lesson_dir))

# --- NixOS dlopen fix: must run before any heavy import. ---
_NIX_LD_PATHS = [
    "/run/current-system/sw/share/nix-ld/lib",  # libstdc++, libgomp, CUDA runtime
    "/run/opengl-driver/lib",                   # libcuda.so.1 from NVIDIA driver
]
_existing = os.environ.get("LD_LIBRARY_PATH", "")
_parts = _NIX_LD_PATHS + ([_existing] if _existing else [])
os.environ["LD_LIBRARY_PATH"] = ":".join(_parts)

import random  # noqa: E402
import time  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
LESSON_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
PDFS_DIR = LESSON_DIR / "pdfs"
ARTIFACTS = LESSON_DIR / "artifacts"
FIGURES = ARTIFACTS / "figures"
LOGS = ARTIFACTS / "logs"
TRACES = ARTIFACTS / "traces"
COMPILED = ARTIFACTS / "compiled"
BASELINES = ARTIFACTS / "baselines"
METRICS_JSON = ARTIFACTS / "metrics.json"
PICKED_MODEL_FILE = ARTIFACTS / "picked_model.txt"

# Two GGUFs available; gemma-4-E4B is the headline (newer, early-2025 cutoff,
# still ignorant of MCP), gemma-3-4b is the lighter fallback.
GGUF_HEADLINE = MODELS_DIR / "gemma-4-E4B-it-Q4_0.gguf"
GGUF_FALLBACK = MODELS_DIR / "gemma-3-4b-it-Q4_0.gguf"

# llama-cpp-python's OpenAI-compatible HTTP server.
LLM_HOST = "127.0.0.1"
LLM_PORT = 8000
LLM_API_BASE = f"http://{LLM_HOST}:{LLM_PORT}/v1"
LLM_API_KEY = "sk-noop"  # llama_cpp.server doesn't authenticate; clients require *some* key.


def ensure_dirs() -> None:
    for p in (ARTIFACTS, FIGURES, LOGS, TRACES, COMPILED, BASELINES):
        p.mkdir(parents=True, exist_ok=True)


def fix_seeds(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)


def picked_model_id() -> str:
    """Return the OpenAI-style model id served on /v1/models.

    Read from `artifacts/picked_model.txt` if `s00_smoke` has run; otherwise
    fall back to whatever GGUF is on disk.
    """
    if PICKED_MODEL_FILE.exists():
        return PICKED_MODEL_FILE.read_text().strip()
    # Best-effort default: llama_cpp.server reports the *path* it was launched
    # with as the model id (e.g. "models/gemma-4-E4B-it-Q4_0.gguf").
    if GGUF_HEADLINE.exists():
        return f"models/{GGUF_HEADLINE.name}"
    return f"models/{GGUF_FALLBACK.name}"


def llm(messages: list[dict], **kw) -> str:
    """Thin litellm.completion wrapper. Returns assistant content."""
    import litellm  # local import — keeps cold start cheap
    model = kw.pop("model", None) or f"openai/{picked_model_id()}"
    resp = litellm.completion(
        model=model,
        api_base=LLM_API_BASE,
        api_key=LLM_API_KEY,
        messages=messages,
        **kw,
    )
    return resp.choices[0].message.content or ""


@contextmanager
def timed(label: str, log_path: Path | None = None):
    rec: dict[str, Any] = {"step": label}
    t0 = time.perf_counter()
    try:
        yield rec
    finally:
        elapsed = time.perf_counter() - t0
        rec["seconds"] = round(elapsed, 3)
        print(f"[time] {label}: {elapsed:.2f}s")
        if log_path is not None:
            ensure_dirs()
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")


def write_metric(key: str, value: Any) -> None:
    ensure_dirs()
    data: dict[str, Any] = {}
    if METRICS_JSON.exists():
        data = json.loads(METRICS_JSON.read_text())
    data[key] = value
    METRICS_JSON.write_text(json.dumps(data, indent=2, default=str))
    print(f"[metric] {key} = {value}")


def load_metrics() -> dict[str, Any]:
    if not METRICS_JSON.exists():
        return {}
    return json.loads(METRICS_JSON.read_text())


# ---------------------------------------------------------------------------
# Shared RAG answer helpers — used by s03, s06, s08.
# ---------------------------------------------------------------------------

ANSWER_SYS = (
    "You answer questions using ONLY the supplied evidence. "
    "If the evidence does not contain the answer, reply exactly: I don't know.\n"
    "Be concise — one sentence for closed factual questions, a short paragraph "
    "for explanatory ones."
)


def format_evidence(hits: list[dict]) -> str:
    lines = []
    for i, h in enumerate(hits):
        snip = h["text"].replace("\n", " ")
        lines.append(f"[{i+1}] ({h['doc']} p{h['page']}) {snip}")
    return "\n".join(lines)


def ask_with_evidence(question: str, hits: list[dict], max_tokens: int = 320) -> str:
    user = f"Evidence:\n{format_evidence(hits)}\n\nQuestion: {question}"
    return llm(
        [{"role": "system", "content": ANSWER_SYS},
         {"role": "user", "content": user}],
        max_tokens=max_tokens, temperature=0.0,
    )
