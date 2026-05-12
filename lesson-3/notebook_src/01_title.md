# Programmatic Tool Calling — Building a Research Agent

**Week 3 of the AI Builders Agentic Curriculum.**

Week 1 built a ReAct loop from scratch. Week 2 added a real RAG memory (LanceDB + nomic-embed-text-v1.5). This week we give the agent **tools** — a web search, a content fetcher, and a read/write interface to the RAG store — and wire them together with a `ToolRegistry` that routes requests via embedding similarity.

Every section ends with a number.

**Stack:**
- Inference: `llama-cpp-python` OpenAI server → `litellm`
- Tool schema: `pydantic` `BaseModel` → `model_json_schema()` → JSON schema for the LLM
- Tool routing: `nomic-embed-text-v1.5` cosine similarity over description embeddings
- Memory: `RAGStore` (LanceDB + rank-bm25, from Week 2)
- Real web search: SearXNG JSON API (self-hosted)

**Five benchmark questions** require multi-step research the model cannot do from weights alone.
All answers are grounded in content retrieved during the agent run.
