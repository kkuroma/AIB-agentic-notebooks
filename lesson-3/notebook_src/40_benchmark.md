## §4 — Benchmark: Weak vs Strong Prompt

The same 5 questions, two agent configurations, same tools, same store (reset between runs).

**Hypothesis**: without few-shot examples, a 4B model will not reliably enter the ReAct
format — it will answer from memory without calling any tools. Adding 2 worked examples
causes the model to search, store, and answer with evidence.

This is the core lesson from lesson-2's DSPy section, demonstrated manually:
*few-shot examples are not optional for small models on structured formats*.

The store is reset between runs so weak and strong start from identical state.
