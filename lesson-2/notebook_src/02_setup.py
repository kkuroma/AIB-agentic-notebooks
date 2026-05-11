# Environment setup — detects Colab vs local Nix shell vs plain venv
import os, subprocess, sys

IN_COLAB = "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ
IN_NIX   = os.environ.get("DEV_SHELL") == "aibuilders"

if IN_COLAB:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
        "llama-cpp-python[server]", "litellm", "dspy-ai",
        "langgraph", "langchain-openai",
        "lancedb", "sentence-transformers>=3.0", "einops",
        "rank-bm25", "pypdf", "matplotlib", "seaborn",
        "--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cu124/",
    ])
elif not IN_NIX:
    print("Not in Nix shell and not Colab — run 'uv sync' at the repo root if deps aren't installed.")

print(f"env: colab={IN_COLAB}  nix={IN_NIX}")
