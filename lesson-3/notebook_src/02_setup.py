import os, subprocess, sys
from pathlib import Path

# Add lesson-3/ to sys.path so "from scripts.X" and "from data import" work
sys.path.insert(0, str(Path(".").resolve()))

IN_COLAB = "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ
IN_NIX   = os.environ.get("DEV_SHELL") == "aibuilders"

if IN_COLAB:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
        "llama-cpp-python[server]", "litellm",
        "lancedb", "sentence-transformers>=3.0", "einops",
        "rank-bm25", "httpx", "trafilatura", "pydantic>=2",
        "matplotlib", "networkx",
        "--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cu124/",
    ])
elif not IN_NIX:
    print("Not in Nix shell — run 'uv sync' at repo root if deps aren't installed.")

print(f"env: colab={IN_COLAB}  nix={IN_NIX}")
