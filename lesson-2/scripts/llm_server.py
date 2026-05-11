"""Spawn / teardown llama-cpp-python's OpenAI-compatible HTTP server.

The server is the *industry-standard* interface — same OpenAI shape that vLLM,
TGI, and Ollama also expose. Every downstream client (litellm, dspy.LM,
langchain_openai.ChatOpenAI) hits it identically. Use as a context manager:

    with llm_server() as model_id:
        ...  # all scripts can issue completions to LLM_API_BASE

If a server is already running on the port (e.g., one a developer started by
hand), this is a no-op and yields the running model id.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from scripts.common import (
    GGUF_FALLBACK,
    GGUF_HEADLINE,
    LESSON_DIR,
    LLM_API_BASE,
    LLM_HOST,
    LLM_PORT,
    LOGS,
    PICKED_MODEL_FILE,
    ensure_dirs,
)


def _server_alive() -> tuple[bool, str | None]:
    """Hit /v1/models. Returns (alive, served_model_id_or_none)."""
    try:
        with urllib.request.urlopen(f"{LLM_API_BASE}/models", timeout=2) as r:
            import json as _json
            data = _json.loads(r.read())
            mid = data.get("data", [{}])[0].get("id")
            return True, mid
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        return False, None


def _wait_for_server(timeout: float = 120.0) -> str:
    t0 = time.time()
    while time.time() - t0 < timeout:
        ok, mid = _server_alive()
        if ok and mid:
            return mid
        time.sleep(1.0)
    raise RuntimeError(f"llama_cpp.server never came up within {timeout}s")


def _pick_gguf() -> Path:
    if GGUF_HEADLINE.exists():
        return GGUF_HEADLINE
    if GGUF_FALLBACK.exists():
        return GGUF_FALLBACK
    raise FileNotFoundError(
        f"No GGUF found at {GGUF_HEADLINE} or {GGUF_FALLBACK}. "
        "mv the gemma-*.gguf files into lesson-2/models/."
    )


@contextmanager
def llm_server(gguf: Path | None = None, n_gpu_layers: int = -1, n_ctx: int = 16384):
    """Yield the served model id; tear down on exit.

    No-op if a server is already alive on the port (we don't own it, so we
    don't kill it on exit).
    """
    ensure_dirs()
    alive, mid = _server_alive()
    if alive:
        print(f"[llm_server] reusing existing server at {LLM_API_BASE} (model={mid})")
        if mid:
            PICKED_MODEL_FILE.write_text(mid)
        yield mid
        return

    gguf = gguf or _pick_gguf()
    log_path = LOGS / "llm_server.log"
    log_fp = open(log_path, "ab", buffering=0)
    cmd = [
        sys.executable, "-m", "llama_cpp.server",
        "--model", str(gguf),
        "--n_gpu_layers", str(n_gpu_layers),
        "--n_ctx", str(n_ctx),
        "--host", LLM_HOST,
        "--port", str(LLM_PORT),
    ]
    print(f"[llm_server] spawning: {' '.join(cmd)}")
    print(f"[llm_server] logs -> {log_path}")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        # default env=None inherits parent (which has LD_LIBRARY_PATH from common).
    )
    try:
        mid = _wait_for_server(timeout=180.0)
        print(f"[llm_server] up; model id = {mid}")
        PICKED_MODEL_FILE.write_text(mid)
        yield mid
    finally:
        if proc.poll() is None:
            print("[llm_server] terminating...")
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_fp.close()


if __name__ == "__main__":
    with llm_server() as mid:
        print(f"served: {mid}")
        time.sleep(2)
