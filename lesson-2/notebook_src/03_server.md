## §0 — Inference Server

We run `python -m llama_cpp.server` as a background subprocess — the same OpenAI-compatible `/v1` interface that Ollama, vLLM, and the real OpenAI API all expose. Every client (`litellm`, `dspy.LM`, `langchain-openai`) hits it identically; swap `api_base` to point at any provider.

`llm_server()` is a context manager: idempotent if a server is already running, and cleans up on exit.
