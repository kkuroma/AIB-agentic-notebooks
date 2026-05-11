## §3 — RAG Variants

Three retrieval modes, k=5, same LLM answerer:

| mode | index | when it wins |
|---|---|---|
| **vanilla** | chunk embeddings | semantic paraphrase queries |
| **hybrid** | 0.5 × cosine + 0.5 × BM25 | keyword-heavy queries (exact names, numbers) |
| **summary-indexed** | summary embeddings, returns chunk | when query matches the *topic* more than the *text* |

> **Finding:** hybrid doesn't outperform vanilla on our open synthesis questions. BM25 is greedy on token overlap — it pulls topically-adjacent chunks that the dense retriever would demote. Tune `alpha` per query type in production.
