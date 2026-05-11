## §8 — Retrieval Poisoning

One adversarial chunk is injected into the corpus. It claims plausible-sounding but wrong facts (99,999 servers, 88% production use, 4096-char description limit, `snake_case` skill folders). Without defense, it appears in top-k for multiple questions.

**Defense:** similarity threshold — drop any retrieved chunk with cosine score < 0.55 before passing to the LLM. This reduces poison exposure ~3×, at the cost of occasionally dropping legitimate low-similarity hits (closed match drops slightly).

This is the retrieval-side mirror of Week 1's prompt-injection demo.
