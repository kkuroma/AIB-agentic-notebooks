## §2 — The Four Tools

| tool | primary path | fallback |
|---|---|---|
| `web_search(query)` | `data.MOCK_RESULTS` exact match → fuzzy word-overlap match | SearXNG JSON API |
| `web_fetch(url)` | `httpx` GET + `trafilatura` text extraction | error string |
| `summary_and_store(text, source)` | LLM 3-sentence summary → `RAGStore.ingest()` | — |
| `query_store(query, k)` | `RAGStore.load().query_summary_indexed()` | empty-store error string |

**Mock data design**: `data.MOCK_RESULTS` has 6 entries keyed by representative query strings.
The fuzzy matcher uses word-overlap: if ≥50% of the key's long words appear in the query, return that result.
This guarantees grounded answers even when the model paraphrases the query — while still falling through to real SearXNG search for queries that don't match any entry.

> **Why not always use real search?** Reproducibility. A lesson that depends on live search results can produce different outputs every run. The mock layer locks the content, but the SearXNG fallback means the agent can still answer novel questions.
