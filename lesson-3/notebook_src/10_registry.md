## §1 — ToolRegistry: Pydantic → JSON Schema → Embedding Router

The `ToolRegistry` is the dispatch layer between the LLM and real Python functions.
It does three things:

1. **Schema generation**: each tool is described by a Pydantic `BaseModel`; calling `.model_json_schema()` converts it to the JSON schema the LLM uses to format its `Action Input`.
2. **Embedding-based routing**: at `register()` time the description string is embedded with nomic-embed-text-v1.5 and stored. At query time, `get_relevant_tools(query, k)` returns the top-k tools by cosine similarity — so the agent can be shown only the tools relevant to its current step.
3. **Validated dispatch**: `call(name, args)` runs Pydantic validation before the function is invoked, so malformed LLM JSON raises a clean error rather than crashing the function.

> **Why Pydantic → JSON schema?** It's the same contract used by OpenAI function calling and Anthropic tool use. One source of truth: the Python type annotation describes the argument, the JSON schema communicates it to the model, and Pydantic validates the round-trip.
