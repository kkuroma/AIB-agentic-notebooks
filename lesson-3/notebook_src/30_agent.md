## §3 — ChatAgent: Putting It Together

The `ChatAgent` wraps the ToolRegistry in a ReAct loop. The loop runs until:
- The model writes `Final Answer: <answer>`, or
- `Action: Final Answer` is detected (some models use this variant), or
- No action is found (model gives up), or
- `max_iter` is reached — then one explicit extraction prompt fires.

**Loop prevention** (`loop_prevention=True`, default): `query_store` calls are tracked by query string in a `visited_queries` set. A repeated identical query returns `[Loop terminated: query seen before]` immediately, preventing the agent from spinning on an empty store.

**Two prompt modes** (the key variable for §4):

| mode | system prompt | tool use |
|---|---|---|
| weak (`use_examples=False`) | format instructions only | model skips tools entirely |
| strong (`use_examples=True`) | format + 2 full ReAct examples | model follows the search→store→answer pattern |

> This is the same mechanism lesson-2's DSPy `BootstrapFewShot` automates: it mines successful execution traces and injects them as few-shot examples. Here we hand-write two traces from the benchmark to make the mechanism explicit.
