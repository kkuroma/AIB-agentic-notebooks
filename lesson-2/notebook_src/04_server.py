import sys
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))

import urllib.request, json, time, subprocess

LLM_API_BASE = "http://127.0.0.1:8000/v1"
LLM_API_KEY  = "sk-noop"

def server_model_id():
    try:
        with urllib.request.urlopen(f"{LLM_API_BASE}/models", timeout=2) as r:
            return json.loads(r.read())["data"][0]["id"]
    except Exception:
        return None

MODEL_ID = server_model_id()
if MODEL_ID:
    print(f"Server already running: {MODEL_ID}")
else:
    # Auto-spawn for headless notebook execution
    gguf = next((p for p in [
        Path("../models/gemma-4-E4B-it-Q4_0.gguf"),
        Path("../models/gemma-3-4b-it-Q4_0.gguf"),
    ] if p.exists()), None)
    if gguf is None:
        raise FileNotFoundError("No GGUF found under models/ — download one first")
    print(f"Spawning server with {gguf} ...")
    subprocess.Popen(
        [sys.executable, "-m", "llama_cpp.server",
         "--model", str(gguf), "--n_gpu_layers", "-1",
         "--n_ctx", "16384", "--host", "127.0.0.1", "--port", "8000"],
        stdout=open("/tmp/llm_server_nb.log", "ab"),
        stderr=subprocess.STDOUT,
    )
    for _ in range(180):
        MODEL_ID = server_model_id()
        if MODEL_ID:
            break
        time.sleep(1)
    if not MODEL_ID:
        raise RuntimeError("Server failed to start — check /tmp/llm_server_nb.log")
    print(f"Server ready: {MODEL_ID}")
