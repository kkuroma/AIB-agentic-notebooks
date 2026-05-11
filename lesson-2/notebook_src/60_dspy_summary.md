## §6 — DSPy: Compile the Summarizer

The per-chunk summaries in §2 were written by a hand-crafted prompt. Here we declare it as a DSPy Signature and run Bootstrap with a metric that rewards summaries preserving named entities and numbers. Then rebuild the summary index and re-evaluate.

> **Finding:** post-compile, closed match lifts by ~0.07 (same as §5). Open synthesis questions are already near ceiling for this corpus, so the open grounded rate doesn't move. APE precision >> APE recall in this setup.
