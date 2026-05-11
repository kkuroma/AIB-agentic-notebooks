# Memory & RAG — Building a Corrective-RAG Agent

**Week 2 of the AI Builders Agentic Curriculum.**

Week 1 hand-rolled a ReAct agent on top of `transformers.generate` with a tiny synthetic knowledge base. This week we swap in a real corpus (three PDFs about the Model Context Protocol — a topic neither gemma-3 nor gemma-4 has seen during pre-training), add a real retriever, wrap it in a LangGraph corrective-RAG loop, and **automate the prompts themselves with DSPy**.

Every section ends with a number.

**Stack:**
- Inference: `llama-cpp-python` OpenAI server → `litellm` / `dspy.LM` / `langchain-openai`
- Corpus: 3 MCP PDFs → `pypdf` + `lancedb` + `nomic-embed-text-v1.5` + `rank-bm25`
- Frameworks: `LangGraph` (corrective-RAG graph), `DSPy` (automatic prompt engineering)
