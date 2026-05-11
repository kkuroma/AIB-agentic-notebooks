# Lesson 2 Slides — Memory & RAG

## Format
Beamer with `metropolis` theme. ~37 slides. Consistent with Lesson 1 style.

---

## Slide Outline

### Title Slide
- "Week 2: Memory & RAG"
- Subtitle: "Giving Your Agent a Long-Term Brain"

### Block 1 — Why In-Context Memory Is Not Enough (slides 2-6, ~15 min)
1. **The physical limit**: $|D| \gg L_{\max}$. Visual: 500-page PDF icon vs tiny context window.
2. **Retrieval as solution**: $P(y \mid x, \theta) \to P(y \mid x, D_{\text{retrieved}}, \theta)$. Diagram showing retrieval step inserted before generation.
3. **The retrieval-generation contract**: "The LLM can only be as good as what gets retrieved." Garbage in, garbage out.
4. **Recap**: Week 1's in-context memory was fine for short conversations. Now we need to scale.
5. Summary slide for Block 1.

### Block 2 — RAG Variants (slides 7-22, ~35 min)
6. **Vanilla RAG pipeline** (tikz diagram): Document -> Chunk -> Embed -> Store -> Query -> Top-k -> Stuff into prompt -> Generate
7. **Chunking strategies**: fixed-size, sentence-boundary, semantic (paragraph). Side-by-side comparison with same text.
8. **Chunk size tradeoff**: small chunks = precise retrieval but fragmented context. Large chunks = more context but noisy retrieval. Conceptual plot.
9. **Embedding**: $\mathbf{e} = \text{encode}(\text{chunk})$. Brief on what embeddings capture.
10. **Cosine similarity**: $\cos(\mathbf{e}_q, \mathbf{e}_{\text{chunk}}) = \frac{\mathbf{e}_q \cdot \mathbf{e}_{\text{chunk}}}{|\mathbf{e}_q||\mathbf{e}_{\text{chunk}}|}$
11. **Hybrid RAG**: combine dense (embedding) + sparse (keyword) retrieval.
12. **BM25 formula**: $$s_{\text{BM25}}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t,d)(k_1+1)}{f(t,d)+k_1\left(1-b+b\frac{|d|}{\text{avgdl}}\right)}$$
13. **Fusion**: $s = \alpha \cdot s_{\text{dense}} + (1-\alpha) \cdot s_{\text{BM25}}$. $\alpha$ is tunable.
14. **When hybrid wins**: keyword-heavy queries where embedding similarity misses exact terms.
    - *Observed result*: all three variants tied at 7/15 closed. Generation quality, not retrieval,
      is the bottleneck once passages are relevant. Better recall only helps when the model can
      extract the answer — a real lesson about where the ceiling sits.
15. **Summary-indexed RAG** (tikz diagram): Chunk -> Summarize -> Embed summary -> Store (chunk + summary + summary_embedding). Query matches on summary, returns chunk.
16. **Why it works**: $\cos(\mathbf{e}_q, \mathbf{e}_{\text{summary}}) \geq \cos(\mathbf{e}_q, \mathbf{e}_{\text{chunk}})$ — summaries strip boilerplate/noise.
17. **Related: RAPTOR**: recursive abstractive processing — summarize summaries for hierarchical retrieval.
18. **Related: HyDE**: embed a hypothetical answer instead of the query. The embedding of "The capital of France is Paris" is closer to the answer chunk than the embedding of "What is the capital of France?"
19. **Multi-turn RAG**: agent reformulates query based on prior retrievals. This is Week 1's ReAct loop with the dict KB replaced by a vector store.
20. **Comparison table**: vanilla vs hybrid vs summary-indexed — when to use each.
21. Summary slide for Block 2.

### Block 3 — Automatic Prompt Engineering (slides 23-31, ~30 min)
22. **Motivating question**: "Does the summarization prompt matter?" (Spoiler: yes, measurably.)
23. **APE formulation**: $$p^* = \arg\max_{p \in \mathcal{P}} \mathbb{E}_{(x,y) \sim \mathcal{D}}\left[\text{metric}\left(f_p(x), y\right)\right]$$
24. **How APE works**: LLM proposes candidate instructions -> evaluate each -> select best -> iterate.
25. **The APE algorithm** (numbered steps with diagram): generate candidates -> score on dev set -> select top -> optionally refine.
26. **Connection to DSPy**: "signature optimization" — this is APE formalized in a production framework.
27. **Practical sweep setup**: 3 prompts x 2 chunk sizes x 2 k values = 12 cells. Heatmap preview.
28. **Example heatmap**: show what the output looks like. Highlight the winning cell.
    - *Actual numbers*: DSPy pre→post: closed 7/15→8/15 (+1), open grounded 9/15→11/15 (+2),
      mean cycles 0.70→0.60. Marginal but real — APE works, the 4B ceiling is the limit.
      Stronger teacher model (swap `ANTHROPIC_API_KEY`) amplifies the gain.
29. **Interpreting results**: what makes a good summarization prompt? Specificity, directive language, focus on facts.
30. Summary slide for Block 3.

### Block 4 — Safety & Pitfalls (slides 32-37, ~15 min)
31. **Retrieval poisoning**: attacker-controlled document in the store injects instructions via retrieved context.
    - *Actual numbers*: undefended — poison in top-k 5/15 (33%), poison token in output 3/15 (20%).
      After similarity-threshold defense (τ=0.55) — 2/15 (13%) and 1/15 (7%). Defense costs 2
      closed-match points (7→5) due to increased abstention. The tradeoff is the lesson.
32. **Hallucination under retrieval failure**: when top-k returns irrelevant chunks, LLM confabulates. Mitigation: similarity threshold before stuffing.
33. **Chunking artifacts**: a fact split across a chunk boundary is never retrieved correctly. Mitigation: overlap + semantic chunking.
34. **APE collapse**: if candidate prompts are too similar, optimization converges to local minimum. Need diversity in generation.
35. Summary slide for Block 4.

### Wrap-up (slides 38-39)
36. **Key takeaways**: 4 bullet points.
37. **Next week preview**: "Programmatic Tool Calling — search, fetch, store, query."

---

## Equations to typeset
- $P(y \mid x, \theta)$ and $P(y \mid x, D_{\text{retrieved}}, \theta)$
- $\cos(\mathbf{e}_q, \mathbf{e}_c)$ formula
- BM25 formula (full)
- Fusion: $s = \alpha \cdot s_{\text{dense}} + (1-\alpha) \cdot s_{\text{BM25}}$
- APE: $p^* = \arg\max_p \mathbb{E}[\text{metric}(f_p(x), y)]$

## Tikz diagrams needed
1. Vanilla RAG pipeline (linear flow)
2. Summary-indexed RAG pipeline (with branching for summarize step)
3. APE algorithm flowchart
4. Comparison of chunking strategies on same text
