"""§7 Plug RAG into a ReAct loop.

Lesson 1's `ChatAgent` is bound to `transformers.generate`. Re-implementing
the same ReAct loop on top of `litellm` lets students see the *same shape*
as lesson 1, but now backed by the local llama-cpp server, with `lookup`
calling `RAGStore.query_hybrid` instead of the lesson-1 KB.

Metric: `grounded` rate on the open set; closed match rate on the closed
set. Compare against §1 baseline and §3 hybrid (single-shot).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import json
import re

from scripts.common import (
    BASELINES,
    LESSON_DIR,
    LOGS,
    ensure_dirs,
    llm,
    timed,
    write_metric,
)
from scripts.judge import closed_match, judge_open
from scripts.llm_server import llm_server
from scripts.rag_store import RAGStore
from data import CLOSED, OPEN

RAG_DB_PATH = str(LESSON_DIR / "rag_store")
MAX_ITER = 5
LOOKUP_K = 3
MAX_OBS_CHARS = 1200


REACT_SYS = """You are a research assistant that answers questions about MCP \
(Model Context Protocol) and Claude Skills using ONLY a corpus of documents.

You have ONE tool:
  lookup(query: str) -> top passages (with doc + page) from the corpus.

Use this exact format every turn. Do NOT deviate:

Thought: <one short sentence about what to look up>
Action: lookup
Action Input: <a focused keyword query>

After each Action you will receive:
Observation: <retrieved passages>

Once the evidence is sufficient, output ONLY:

Final Answer: <your concise answer copied from the observations>

If the corpus truly does not contain the answer after 3 lookups, output:
Final Answer: I don't know.

--- EXAMPLES ---

Question: How many MCP servers were on MCPWorld in September 2025?
Thought: I should look up the MCPWorld server count.
Action: lookup
Action Input: MCPWorld Baidu MCP servers count September 2025
Observation: [1] (MCP-landscape p3) As of September 2025, the MCPWorld collection hosted 26,404 servers.
Final Answer: 26,404 servers.

Question: What file name is required for Claude skill instructions?
Thought: The previous query was too vague. Try the exact filename.
Action: lookup
Action Input: SKILL.md filename Claude skill folder required
Observation: [1] (Skill-Guide p2) The main instructions file must be named `SKILL.md`.
Final Answer: SKILL.md.

Question: What formatting style is required for Claude skill folder names?
Thought: I need to find the required naming convention for skill folders.
Action: lookup
Action Input: skill folder naming convention kebab-case no spaces
Observation: [1] (Skill-Guide p4) Skill folder names must use kebab-case (lowercase, hyphens, no spaces).
Final Answer: kebab-case.
"""


_ACTION_RE = re.compile(r"Action:\s*(\w+)\s*\n\s*Action Input:\s*([^\n]+)")
_FINAL_RE = re.compile(r"Final Answer:\s*(.+?)(?:\n|$)")


def _build_store() -> RAGStore:
    return RAGStore.load(RAG_DB_PATH)


def _lookup_tool(store: RAGStore, query: str) -> str:
    hits = store.query_hybrid(query, k=LOOKUP_K, alpha=0.5)
    parts = []
    for i, h in enumerate(hits):
        snip = h["text"][:400].replace("\n", " ")
        parts.append(f"[{i+1}] ({h['doc']} p{h['page']}) {snip}")
    out = " | ".join(parts)
    if len(out) > MAX_OBS_CHARS:
        out = out[:MAX_OBS_CHARS] + "…"
    return out


def react_run(store: RAGStore, question: str) -> dict:
    messages = [
        {"role": "system", "content": REACT_SYS},
        {"role": "user", "content": question},
    ]
    trajectory: list[dict] = [{"step": 0, "kind": "user_q", "content": question}]
    for step in range(1, MAX_ITER + 1):
        out = llm(messages, max_tokens=350, temperature=0.0,
                  stop=["Observation:", "\nObservation"])
        trajectory.append({"step": step, "kind": "assistant", "content": out})
        # Final answer?
        m = _FINAL_RE.search(out)
        if m:
            return {"answer": m.group(1).strip(),
                    "iterations": step, "trajectory": trajectory}
        # Action?
        ma = _ACTION_RE.search(out)
        if not ma:
            # Model went off-format; treat as final.
            return {"answer": out.strip(), "iterations": step,
                    "trajectory": trajectory}
        action, action_input = ma.group(1).strip(), ma.group(2).strip()
        if action != "lookup":
            obs = f"Error: unknown tool {action!r}."
        else:
            obs = _lookup_tool(store, action_input)
        trajectory.append({"step": step, "kind": "observation", "content": obs})
        messages.append({"role": "assistant", "content": out})
        messages.append({"role": "user", "content": f"Observation: {obs}"})
    # MAX_ITER exhausted — one forced extraction attempt.
    extraction = llm(
        messages + [{"role": "user",
                     "content": "Based only on the Observations above, "
                                "give a Final Answer in one short phrase. "
                                "If the corpus has no answer write: I don't know."}],
        max_tokens=80, temperature=0.0,
    )
    m = _FINAL_RE.search(extraction)
    answer = m.group(1).strip() if m else extraction.strip()
    trajectory.append({"step": MAX_ITER + 1, "kind": "extraction", "content": extraction})
    return {"answer": answer, "iterations": MAX_ITER, "trajectory": trajectory}


def main(model=None, tok=None) -> None:
    ensure_dirs()
    out_path = BASELINES / "react_rag.jsonl"
    out_path.unlink(missing_ok=True)

    closed_recs, open_recs = [], []
    iters_grounded: list[int] = []

    with llm_server():
        store = _build_store()
        with timed("s07_react_closed", LOGS / "timings.jsonl"):
            for q in CLOSED:
                r = react_run(store, q.question)
                match = closed_match(r["answer"], q.answer)
                rec = {"kind": "closed", "n": q.n, "question": q.question,
                       "gold": q.answer, "prediction": r["answer"],
                       "match": match, "iterations": r["iterations"]}
                closed_recs.append(rec)
                with open(out_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if match:
                    iters_grounded.append(r["iterations"])
                print(f"  [closed {q.n:>2}] match={match} iter={r['iterations']}")

        with timed("s07_react_open", LOGS / "timings.jsonl"):
            for q in OPEN:
                r = react_run(store, q.question)
                jr = judge_open(q.question, q.answer, r["answer"])
                rec = {"kind": "open", "n": q.n, "question": q.question,
                       "gold": q.answer, "prediction": r["answer"],
                       "bucket": jr.bucket, "iterations": r["iterations"]}
                open_recs.append(rec)
                with open(out_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if jr.bucket == "grounded":
                    iters_grounded.append(r["iterations"])
                print(f"  [open   {q.n:>2}] {jr.bucket} iter={r['iterations']}")

    n_c = len(closed_recs); n_o = len(open_recs)
    closed_rate = sum(r["match"] for r in closed_recs) / max(n_c, 1)
    buckets = {"abstain": 0, "grounded": 0, "confabulate": 0}
    for r in open_recs:
        buckets[r["bucket"]] = buckets.get(r["bucket"], 0) + 1
    open_dist = {k: round(v / max(n_o, 1), 3) for k, v in buckets.items()}
    mean_iters = (sum(iters_grounded) / len(iters_grounded)) if iters_grounded else None

    write_metric("metric_7_react_closed", round(closed_rate, 3))
    write_metric("metric_7_react_open", open_dist)
    write_metric("metric_7_react_mean_iter_grounded",
                 round(mean_iters, 3) if mean_iters is not None else None)


if __name__ == "__main__":
    main()
