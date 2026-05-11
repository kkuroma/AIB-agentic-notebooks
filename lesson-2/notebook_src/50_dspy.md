## §5 — DSPy: Automatic Prompt Engineering

Same architecture as §4, but every LLM call is a **DSPy Signature** — a typed schema that DSPy's optimizer can compile. We use `BootstrapFewShotWithRandomSearch`:

1. Run the program on training examples (closed questions, deterministic reward)
2. Collect traces where the metric fired (correct answer + cycles ≤ 2)  
3. Package those traces as **few-shot demonstrations** prepended to each module's prompt
4. Search over random seeds, keep the best

> **Key insight:** Bootstrap doesn't rewrite instructions — it mines successful execution traces and injects them as examples. This happens at any model scale; it's an algorithm property, not a 4B limitation.
