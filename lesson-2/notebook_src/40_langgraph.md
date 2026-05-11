## §4 — LangGraph Corrective-RAG

Instead of one retrieval pass, we loop:

```
retrieve → grade → (rewrite → retrieve)* → generate
```

`grade` checks if the evidence is sufficient; `rewrite` paraphrases the query when it isn't. `MAX_CYCLES=3` bounds the loop. This is the same ReAct shape from Week 1, but structured as a typed state graph — each node is a pure function, transitions are explicit, and the graph is inspectable/visualizable.
