# Lesson 3 Slides — Programmatic Tool Calling

## Format
Beamer with `metropolis` theme. ~37 slides. Consistent with Lessons 1-2 style.

---

## Slide Outline

### Title Slide
- "Week 3: Programmatic Tool Calling"
- Subtitle: "Search, Fetch, Store, Query — The Complete Agent"

### Block 1 — Tools as First-Class Citizens (slides 2-8, ~20 min)
1. **Toolformer insight**: tool calls can be learned as tokens in the sequence. The model learns WHEN to call a tool.
2. **Expanded action space**: $\mathcal{A} = \mathcal{A}_{\text{text}} \cup \{T_1, \ldots, T_n\}$ where $T_i : \mathcal{I}_i \to \mathcal{O}_i$. Diagram: original text action space + tool bubbles.
3. **Connection to thinking tokens**: a tool call is a structured "thought" that produces an external observation.
4. **Reliability degradation**: if each tool succeeds with probability $p$, chain of $n$ tools: $p^n$. Table: $p=0.9, n=1..5$ showing 90%, 81%, 73%, 66%, 59%.
5. **Implications**: need robust error handling, retries, fallbacks. Don't build long chains without guards.
6. Summary slide for Block 1.

### Block 2 — Programmatic / Dynamic Tool Calling (slides 9-20, ~30 min)
7. **Motivation**: hard-coded tools work for 3-5 tools. What about 50+? The prompt gets too long.
8. **Tool registry pattern**: `dict[str, Callable]` + auto-generated JSON Schema. Diagram: registry as a lookup table.
9. **JSON Schema from Pydantic**: show a Pydantic model -> generated schema side-by-side. Code example.
10. **Tool retrieval by embedding**: $$\text{relevant tools} = \underset{j}{\text{top-}k}\; \cos\!\left(\mathbf{e}_{\text{query}},\; \mathbf{e}_{T_j}\right)$$
11. **Link to RAG**: "This IS RAG — but instead of retrieving documents, we retrieve tools." Same cosine similarity, same top-k pattern.
12. **PydanticAI's @agent.tool**: show the decorator pattern, how it auto-generates the schema. This is what production systems use.
13. **Static vs dynamic tool selection**: static = all tools in prompt always. Dynamic = embed + select. Tradeoff: reliability vs context efficiency.
14. **Parallel vs sequential tool calls**: when LLM emits multiple tool_use blocks. Order matters for side-effecting tools. Diagram: parallel (independent) vs sequential (dependent).
15. Summary slide for Block 2.

### Block 3 — Implementing Real Tools (slides 21-31, ~25 min)
16. **Tool 1 — Web Search**: API call to search engine. Input: query string. Output: list of URLs + snippets. Diagram: query -> API -> results.
17. **Tool 2 — Web Fetch**: httpx + trafilatura pipeline. Diagram: URL -> HTTP GET -> raw HTML -> trafilatura -> clean text.
18. **Clean text vs raw HTML**: side-by-side comparison. Show how much noise raw HTML has. Trafilatura removes nav, ads, boilerplate.
19. **Tool 3 — Summary and Store**: this is Week 2's ingestion pipeline as a tool. Input: raw text. Process: summarize -> embed -> store in LanceDB. Output: confirmation.
20. **Tool 4 — Query from Store**: Week 2's RAG retrieval as a tool. Input: query. Output: relevant chunks.
21. **Full workflow diagram** (tikz): User query -> Search -> Fetch -> Summarize+Store -> Query Store -> Final Answer. Show it as a ReAct trajectory.
22. **The efficiency insight**: better summarization prompt = fewer loops. Number of tool calls and tokens as optimization metrics.
23. **Connecting all 3 weeks** (tikz architecture diagram):
    ```
    ChatAgent (Week 1)
      └── ReAct loop + memory compression
    RAGStore (Week 2)
      └── LanceDB + hybrid retrieval + APE'd prompt
    ToolRegistry (Week 3)
      └── web_search, web_fetch, summary_and_store, query_store
    ```
24. Summary slide for Block 3.

### Block 4 — Safety & Pitfalls (slides 32-37, ~15 min)
25. **Prompt injection via web content**: scraped text may contain "Ignore previous instructions..." Diagram: web page with injected text -> agent follows malicious instruction.
26. **Mitigation**: content sanitization, instruction hierarchy (system prompt > retrieved content > user input).
27. **Tool call loops**: search -> find link -> fetch -> find another link -> ... Mitigation: `visited_urls` set + `max_depth` parameter.
28. **Irreversible actions**: sending emails, posting content, modifying files. The case for human-in-the-loop confirmation. Diagram: decision gate before side-effecting tools.
29. **Rate limiting & cost**: unconstrained tool calling burns API credits. Per-session tool call budgets. Counter in the agent loop.
30. Summary slide for Block 4.

### Wrap-up (slides 38-40)
31. **The complete agent**: full architecture diagram with all 3 weeks combined.
32. **Final project template**: what students have built. List the capabilities.
33. **Key takeaways**: 4 bullet points covering the full course.
34. **Where to go next**: DSPy, LangGraph, CrewAI, production deployment considerations.

---

## Equations to typeset
- $\mathcal{A} = \mathcal{A}_{\text{text}} \cup \{T_1, \ldots, T_n\}$, $T_i : \mathcal{I}_i \to \mathcal{O}_i$
- Reliability: $p^n$ with example values
- Tool retrieval: $\text{top-}k\; \cos(\mathbf{e}_{\text{query}}, \mathbf{e}_{T_j})$

## Tikz diagrams needed
1. Expanded action space (text + tools)
2. Tool registry lookup table
3. Full workflow: search -> fetch -> summarize -> query -> answer
4. Complete 3-week architecture diagram
5. Human-in-the-loop decision gate
