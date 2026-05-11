"""§4 LangGraph corrective-RAG.

StateGraph nodes:
    retrieve -> grade -> (rewrite -> retrieve)*  -> generate

`grade` decides whether the retrieved chunks are sufficient to answer; if not,
`rewrite` paraphrases the query and the loop re-retrieves. Bounded by
MAX_CYCLES so a stuck graph terminates and reports `abstain`.

Metrics: closed match, open buckets, mean cycles_to_grounded.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import json
from typing import TypedDict

from scripts.common import (
    ANSWER_SYS,
    BASELINES,
    FIGURES,
    LESSON_DIR,
    LLM_API_BASE,
    LLM_API_KEY,
    LOGS,
    TRACES,
    ensure_dirs,
    picked_model_id,
    timed,
    write_metric,
)
from scripts.judge import closed_match, judge_open
from scripts.llm_server import llm_server
from scripts.rag_store import RAGStore
from data import CLOSED, OPEN

RAG_DB_PATH = str(LESSON_DIR / "rag_store")
K = 5
MAX_CYCLES = 3   # at most 1 initial + 3 rewrites


class GraphState(TypedDict, total=False):
    question: str
    query: str            # the (possibly rewritten) retrieval query
    hits: list[dict]
    cycles: int
    sufficient: bool
    answer: str
    trace: list[dict]


def _build_chat():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=picked_model_id(),
        base_url=LLM_API_BASE,
        api_key=LLM_API_KEY,
        max_tokens=320,
        temperature=0.0,
    )


def _build_store() -> RAGStore:
    return RAGStore.load(RAG_DB_PATH)


GRADE_SYS = (
    "You decide whether the supplied evidence is sufficient to answer a "
    "question. Respond with exactly one token: SUFFICIENT or INSUFFICIENT.\n"
    "Examples:\n"
    "Q: What is the capital of France? Evidence: 'Paris is the capital of France.' -> SUFFICIENT\n"
    "Q: Who wrote War and Peace? Evidence: 'Dostoevsky wrote Crime and Punishment.' -> INSUFFICIENT"
)

REWRITE_SYS = (
    "You rewrite a question to improve retrieval against a corpus of "
    "documents. Output only the rewritten query — no preamble, no explanation. "
    "Make it more specific, expand acronyms, and prefer keywords likely to "
    "appear verbatim in the documents."
)



def make_graph():
    """Build a StateGraph and return its compiled handle + the chat model + store."""
    from langgraph.graph import StateGraph, END
    chat = _build_chat()
    store = _build_store()

    def retrieve(state: GraphState) -> GraphState:
        hits = store.query_hybrid(state["query"], k=K, alpha=0.5)
        trace = state.get("trace", []) + [
            {"node": "retrieve", "query": state["query"],
             "hit_ids": [h["id"] for h in hits]}
        ]
        return {"hits": hits, "trace": trace}

    def grade(state: GraphState) -> GraphState:
        ev = "\n".join(
            f"[{i+1}] {h['text'][:200]}" for i, h in enumerate(state["hits"])
        )
        msg = chat.invoke([
            {"role": "system", "content": GRADE_SYS},
            {"role": "user",
             "content": f"Question: {state['question']}\nEvidence:\n{ev}\nVerdict:"},
        ])
        verdict = msg.content.strip().upper()
        sufficient = "SUFFICIENT" in verdict and "INSUFFICIENT" not in verdict
        trace = state["trace"] + [
            {"node": "grade", "verdict": verdict, "sufficient": sufficient}
        ]
        return {"sufficient": sufficient, "trace": trace}

    def rewrite(state: GraphState) -> GraphState:
        msg = chat.invoke([
            {"role": "system", "content": REWRITE_SYS},
            {"role": "user",
             "content": f"Original question: {state['question']}\n"
                        f"Previous query that didn't retrieve enough: {state['query']}"},
        ])
        new_q = msg.content.strip().strip('"').splitlines()[0]
        cycles = state.get("cycles", 0) + 1
        trace = state["trace"] + [
            {"node": "rewrite", "new_query": new_q, "cycle": cycles}
        ]
        return {"query": new_q, "cycles": cycles, "trace": trace}

    def generate(state: GraphState) -> GraphState:
        ev_lines = [
            f"[{i+1}] ({h['doc']} p{h['page']}) {h['text']}"
            for i, h in enumerate(state["hits"])
        ]
        msg = chat.invoke([
            {"role": "system", "content": ANSWER_SYS},
            {"role": "user",
             "content": f"Evidence:\n" + "\n".join(ev_lines) +
                        f"\n\nQuestion: {state['question']}"},
        ])
        ans = msg.content
        trace = state["trace"] + [{"node": "generate", "answer": ans[:120]}]
        return {"answer": ans, "trace": trace}

    def route_after_grade(state: GraphState) -> str:
        if state["sufficient"]:
            return "generate"
        if state.get("cycles", 0) >= MAX_CYCLES:
            return "generate"
        return "rewrite"

    g = StateGraph(GraphState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite", rewrite)
    g.add_node("generate", generate)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_after_grade,
                            {"generate": "generate", "rewrite": "rewrite"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", END)
    return g.compile()


def run_one(graph, question: str) -> dict:
    init: GraphState = {"question": question, "query": question,
                        "cycles": 0, "trace": []}
    final = graph.invoke(init)
    return {
        "question": question,
        "answer": final.get("answer", ""),
        "cycles": final.get("cycles", 0),
        "hit_ids": [h["id"] for h in final.get("hits", [])],
        "trace": final.get("trace", []),
    }


def _save_diagram(graph, path):
    try:
        png = graph.get_graph().draw_mermaid_png()
        path.write_bytes(png)
        return True
    except Exception as e:  # noqa: BLE001
        # Fallback: dump mermaid text.
        text = graph.get_graph().draw_mermaid()
        path.with_suffix(".mmd").write_text(text)
        print(f"  !! diagram render failed ({e}); wrote .mmd instead")
        return False


def main(model=None, tok=None) -> None:
    ensure_dirs()
    out_path = BASELINES / "langgraph.jsonl"
    out_path.unlink(missing_ok=True)
    closed_records, open_records = [], []
    cycles_grounded: list[int] = []
    success_trace = fail_trace = None

    with llm_server():
        graph = make_graph()
        _save_diagram(graph, FIGURES / "langgraph_diagram.png")

        with timed("s04_langgraph_closed", LOGS / "timings.jsonl"):
            for q in CLOSED:
                r = run_one(graph, q.question)
                match = closed_match(r["answer"], q.answer)
                rec = {"kind": "closed", "n": q.n, "question": q.question,
                       "gold": q.answer, "prediction": r["answer"],
                       "match": match, "cycles": r["cycles"],
                       "hit_ids": r["hit_ids"]}
                closed_records.append(rec)
                with open(out_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if match and success_trace is None and r["cycles"] >= 1:
                    success_trace = r["trace"]
                if not match and fail_trace is None:
                    fail_trace = r["trace"]
                if match:
                    cycles_grounded.append(r["cycles"])
                print(f"  [closed {q.n:>2}] match={match} cycles={r['cycles']}")

        with timed("s04_langgraph_open", LOGS / "timings.jsonl"):
            for q in OPEN:
                r = run_one(graph, q.question)
                jr = judge_open(q.question, q.answer, r["answer"],
                                evidence=[c[0] for c in []] or None)
                rec = {"kind": "open", "n": q.n, "question": q.question,
                       "gold": q.answer, "prediction": r["answer"],
                       "bucket": jr.bucket, "cycles": r["cycles"],
                       "hit_ids": r["hit_ids"]}
                open_records.append(rec)
                with open(out_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if jr.bucket == "grounded":
                    cycles_grounded.append(r["cycles"])
                print(f"  [open   {q.n:>2}] {jr.bucket} cycles={r['cycles']}")

    if success_trace is not None:
        (TRACES / "langgraph_success.json").write_text(
            json.dumps(success_trace, indent=2))
    if fail_trace is not None:
        (TRACES / "langgraph_fail.json").write_text(
            json.dumps(fail_trace, indent=2))

    n_c = len(closed_records); n_o = len(open_records)
    closed_rate = sum(r["match"] for r in closed_records) / max(n_c, 1)
    buckets = {"abstain": 0, "grounded": 0, "confabulate": 0}
    for r in open_records:
        buckets[r["bucket"]] = buckets.get(r["bucket"], 0) + 1
    open_dist = {k: round(v / max(n_o, 1), 3) for k, v in buckets.items()}
    mean_cycles = (sum(cycles_grounded) / len(cycles_grounded)) if cycles_grounded else None

    write_metric("metric_4_langgraph_closed", round(closed_rate, 3))
    write_metric("metric_4_langgraph_open", open_dist)
    write_metric("metric_4_langgraph_mean_cycles_grounded",
                 round(mean_cycles, 3) if mean_cycles is not None else None)
    print(f"\nlanggraph closed={closed_rate:.3f} open={open_dist} "
          f"mean_cycles={mean_cycles}")


if __name__ == "__main__":
    main()
