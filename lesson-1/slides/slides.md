# Lesson 1 Slides — The Agentic Loop

## Format
Beamer with `metropolis` theme. ~35 slides. Use tikz for diagrams. Consistent blue/orange color scheme.

---

## Slide Outline

### Title Slide
- "Week 1: The Agentic Loop"
- Subtitle: "From LLM to Agent — ReAct, Memory, and Failure Modes"

### Block 1 — From LLM to Agent (slides 2-8, ~20 min)
1. **Single-shot inference**: $f(x) \to y$. Diagram: single arrow from input to output.
2. **Sequential decision making**: $\pi(a_t \mid s_t)$. Diagram: loop with state transitions.
3. **The agent loop** (tikz circular diagram): Perception -> Reasoning -> Action -> Memory -> repeat
4. **Trajectory**: $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T)$. Annotated timeline diagram.
5. **LLM as frozen policy**: no gradient updates at inference. Instead of training-time compute, we pay in tokens.
6. **The currency of tokens**: training-time optimization vs inference-time token budget. Table comparing RL agent vs LLM agent.
7. Summary slide for Block 1.

### Block 2 — ReAct (slides 9-19, ~30 min)
8. **Chain-of-Thought recap**: "Let's think step by step." Show a CoT example.
9. **CoT limitation**: no grounding, no action execution. The model can reason but can't verify.
10. **ReAct introduced**: interleaves Thought -> Action -> Observation -> repeat. Paper citation.
11. **ReAct format example**: annotated box showing Thought/Action/Observation structure.
12. **Walkthrough — step 1**: Multi-hop Wikipedia QA. Initial question + first Thought + first Action.
13. **Walkthrough — step 2**: First Observation + second Thought + second Action.
14. **Walkthrough — step 3**: Second Observation + final Thought + Final Answer.
15. **Stopping condition**: $\delta(s_t) \in \{0, 1\}$. WHY it is non-negotiable — infinite loop without it.
16. **What happens without stopping**: diagram of infinite Thought->Action->Observation spiral.
17. **Generalization — Tree-of-Thought**: wider search at each step. More exploration, more tokens. Diagram: tree branching at each thought step.
18. Summary slide for Block 2.

### Block 3 — Memory as State (slides 20-28, ~25 min)
19. **Context window = state**: $s_t$ is the entire message history. Simple visual.
20. **The problem**: $|s_t| > L_{\max}$. What gets dropped? Visual: messages falling off left edge.
21. **Strategy 1 — Naive truncation**: drop oldest messages. Diagram with strikethrough on old messages.
22. **Strategy 2 — Rolling summary**: LLM summarizes oldest k turns. Diagram showing compression.
23. **Comparison**: side-by-side diagram of both strategies with same conversation.
24. **Four memory types** (table):
    | Type | Where | When | Week |
    |------|-------|------|------|
    | In-context (working) | Prompt | Now | 1 |
    | External / retrieval | Vector DB | Week 2 | 2 |
    | Parametric | Weights | Training | - |
    | Episodic | Stored trajectories | Week 3 | 3 |
25. **"Lost in the middle"**: attention heatmap sketch showing degraded attention for middle-position content. Cite Liu et al. 2023.
26. Summary slide for Block 3.

### Block 4 — Safety & Pitfalls (slides 29-34, ~15 min)
27. **Infinite loops**: agent never emits $\delta = 1$. Always enforce `max_iterations`. Code snippet.
28. **Prompt injection**: user input contains "Ignore previous instructions..." Live demo screenshot concept.
29. **Sycophancy / context collapse**: LLM agrees with its own prior false outputs. Example dialogue.
30. **Lost in the middle experiment**: plant a fact at position 1 vs position $T/2$, compare retrieval accuracy. Preview of notebook exercise.
31. Summary slide for Block 4.

### Wrap-up (slides 35-36)
32. **Key takeaways**: 4 bullet points.
33. **Next week preview**: "Memory & RAG — giving your agent a long-term brain."

---

## Equations to typeset
- $f(x) \to y$ vs $\pi(a_t \mid s_t)$
- $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T)$
- $\delta(s_t) \in \{0, 1\}$
- $|s_t| > L_{\max}$

## Tikz diagrams needed
1. Agent loop (circular flow): perception -> reasoning -> action -> memory
2. ReAct walkthrough (3-step sequence with boxes)
3. Truncation vs rolling summary (side-by-side)
4. Tree-of-Thought branching
