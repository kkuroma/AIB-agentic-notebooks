## Summary

### What We Built

A research agent that can answer questions requiring real-time information retrieval.
Three components compose into a working system:

```
ToolRegistry          → maps tool names to validated Python functions
  + embedding routing → get_relevant_tools(query, k) for efficient tool selection

ChatAgent(registry)   → ReAct loop over ToolRegistry
  + loop prevention   → visited_queries set blocks repeated calls
  + format recovery   → handles "Action: Final Answer" and extraction fallback

Tools (4 functions)
  web_search          → mock data (reproducible) + SearXNG fallback (real)
  web_fetch           → httpx + trafilatura
  summary_and_store   → LLM summary → RAGStore (Week 2 memory)
  query_store         → RAGStore.query_summary_indexed
```

### Numbers

| Section | Metric | Result |
|---|---|---|
| §1 routing | accuracy (5 queries) | **4/5 = 0.80** |
| §2 tools | functional (4 tests) | **4/4 = 1.00** |
| §3 strong agent | grounded rate (5 Qs) | **5/5 = 1.00** |
| §3 strong agent | mean tool calls | **2.6 / question** |
| §4 weak prompt | grounded rate | **0/5 = 0.00** (0 tool calls) |
| §4 strong prompt | grounded rate | **5/5 = 1.00** |
| §4 Δ | grounded delta | **+1.00** |
| §5 injection | context polluted → sanitized | **True → cleaned** |
| §5 loop | undefended call 2 passes | **True** |
| §5 loop | defended call 2 terminated | **True** |

### Three-Week Arc

| Week | Layer | Key technique |
|---|---|---|
| 1 | Agentic loop | ReAct format, trajectory, failure modes |
| 2 | Memory + RAG | LanceDB, hybrid retrieval, LangGraph, DSPy |
| 3 | Tools + dispatch | Pydantic schemas, embedding routing, injection defense |

**The big finding from §4**: a 4B model with zero few-shot examples skips the ReAct format entirely and answers from memory — 0 tool calls, 0% grounded. Two worked examples flip it to 100% grounded with 2.6 tool calls per question. This is the practical value of few-shot prompting on small models: it's not optional, it's the difference between the agent working and not working.
