## §7 — ReAct + RAG: Plugging the Store into an Agent Loop

Week 1's `ChatAgent` used a small dict knowledge base. Here we swap it for `RAGStore.query_hybrid` — same ReAct loop, real retriever.

**Result: regression.** The 4B model can _run_ the loop but doesn't reliably _exit_ it. Most questions hit `MAX_ITER=5` without emitting `Final Answer:`. This is the retrieval analogue of Week 1's "self-check rule = no-op" finding: a sensible-sounding instruction without a graded execution framework has no teeth. LangGraph + DSPy succeed because the cycle is explicitly bounded and the grader has a binary output schema.

The **real bug we found** during development: the answer "26,404" lived at character 210 of a chunk, but `_lookup_tool` was truncating snippets to 200 characters. The model was looking at the right chunk but reading a truncated window that cut the number off. Fix: `[:200]` → `[:400]`.
