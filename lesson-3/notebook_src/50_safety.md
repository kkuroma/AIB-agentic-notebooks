## §5 — Safety: Prompt Injection & Loop Prevention

Two failure modes specific to tool-using agents:

### Prompt injection via tool outputs
A tool returns text that contains embedded ReAct instructions. Without sanitization,
these lines enter the message history verbatim and the model may treat them as
authorized actions in its next turn.

**Attack surface**: the observation string in the message context.
**Fix**: strip lines matching `^(Action:|Action Input:|Thought:|Final Answer:)` from
every observation before appending it to the message history.

Note: Gemma-4 has some built-in resistance to this attack (it doesn't always follow
embedded instructions). The framework-level sanitizer is a defense that works
regardless of model safety training.

### Loop prevention
An agent querying an empty knowledge store will call `query_store` repeatedly, burning
context and hitting `max_iter`. The `visited_queries` set in `ChatAgent` detects
repeated identical calls and returns `[Loop terminated: query seen before]` on the
second hit.

**Direct mechanism demo** (no LLM needed): call `_call_tool` directly three times
with the same query string. Undefended: all three go through. Defended: call 2+ return
the termination message.
