## §2 — Corpus: Parse → Chunk → Embed → Ingest

Three local PDFs about MCP, chunked at 500 chars / 50 overlap. Each chunk gets:
1. A **dense embedding** (nomic-embed-text-v1.5, 768-dim) — for cosine retrieval
2. A **BM25 index** (in-memory) — for keyword retrieval  
3. An **LLM-generated summary** (one sentence) + its own embedding — for summary-indexed retrieval

`RAGStore` is the frozen API that lesson 3 will import unchanged.
