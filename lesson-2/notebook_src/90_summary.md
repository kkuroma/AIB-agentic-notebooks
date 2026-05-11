## Summary

| section | closed match | open grounded | key finding |
|---|---|---|---|
| §1 baseline | 1/15 | 5/15 | model has no MCP knowledge |
| §3 vanilla | 7/15 | 10/15 | RAG closes most of the gap |
| §3 hybrid | 8/15 | 7/15 | BM25 hurts synthesis questions |
| §3 summary | 7/15 | 11/15 | topic-indexed = fewer abstains |
| §4 LangGraph | 7/15 | 10/15 | fewest confabulations |
| §5 DSPy search | 8/15 | 11/15 | bootstrap mines demos, not instructions |
| §6 DSPy summary | 8/15 | 11/15 | APE lifts precision, hits ceiling |
| §7 ReAct+RAG | 6/15 | 7/15 | agent loops without graded exit = spiral |
| §8 poisoning | — | — | sim-threshold cuts exposure 3×, costs 1 match |

**Lesson:** RAG + a graded retrieval loop (LangGraph) + automated prompt search (DSPy) together lift closed match from 7% → 53% and open grounded from 33% → 73%. The agent loop (§7) alone doesn't help — explicit cycle bounds and binary output schemas do.

**Next week:** programmatic tool calling — the agent gains `web_search`, `web_fetch`, `summarize_and_store`, and `query_store`. The `RAGStore` you built here is the memory backend.
