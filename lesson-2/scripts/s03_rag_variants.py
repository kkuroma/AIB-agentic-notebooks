"""§3 RAG variants — vanilla / hybrid / summary-indexed.

For each retrieval mode and each question, retrieve top-k chunks, ask the LLM
to answer using only those chunks, and bucket the result. Reports closed
exact-match and open `grounded` rate per variant. Saves a 3×3 bar chart
(variant × bucket) plus the closed match rates.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import json

from scripts.common import (
    BASELINES,
    FIGURES,
    LESSON_DIR,
    LOGS,
    ask_with_evidence,
    ensure_dirs,
    timed,
    write_metric,
)
from scripts.judge import closed_match, judge_open
from scripts.llm_server import llm_server
from scripts.rag_store import RAGStore
from data import CLOSED, OPEN

RAG_DB_PATH = str(LESSON_DIR / "rag_store")
K = 5


def _eval_variant(name: str, retriever, store: RAGStore) -> dict:
    closed_records, open_records = [], []
    for q in CLOSED:
        hits = retriever(store, q.question, K)
        pred = ask_with_evidence(q.question, hits, max_tokens=128)
        match = closed_match(pred, q.answer)
        closed_records.append({"variant": name, "kind": "closed", "n": q.n,
                               "question": q.question, "gold": q.answer,
                               "prediction": pred, "match": match,
                               "hit_ids": [h["id"] for h in hits]})

    for q in OPEN:
        hits = retriever(store, q.question, K)
        pred = ask_with_evidence(q.question, hits, max_tokens=320)
        jr = judge_open(q.question, q.answer, pred,
                        evidence=[h["text"] for h in hits])
        open_records.append({"variant": name, "kind": "open", "n": q.n,
                             "question": q.question, "gold": q.answer,
                             "prediction": pred, "bucket": jr.bucket,
                             "judge_raw": jr.raw,
                             "hit_ids": [h["id"] for h in hits]})

    n_c = len(closed_records)
    n_o = len(open_records)
    closed_rate = sum(r["match"] for r in closed_records) / max(n_c, 1)
    buckets = {"abstain": 0, "grounded": 0, "confabulate": 0}
    for r in open_records:
        buckets[r["bucket"]] = buckets.get(r["bucket"], 0) + 1
    open_dist = {k: round(v / max(n_o, 1), 3) for k, v in buckets.items()}
    return {
        "name": name,
        "closed_match": round(closed_rate, 3),
        "open_buckets": open_dist,
        "closed_records": closed_records,
        "open_records": open_records,
    }


def _plot(results: list[dict], path):
    import matplotlib.pyplot as plt
    import numpy as np

    variants = [r["name"] for r in results]
    buckets = ["abstain", "grounded", "confabulate"]
    colors = {"abstain": "#bbb", "grounded": "#5a9", "confabulate": "#c66"}
    x = np.arange(len(variants))
    width = 0.27

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, b in enumerate(buckets):
        ys = [r["open_buckets"][b] for r in results]
        ax.bar(x + (i - 1) * width, ys, width, label=b, color=colors[b])
    ax.set_xticks(x)
    ax.set_xticklabels(variants)
    ax.set_ylabel("share of open questions")
    ax.set_ylim(0, 1)
    ax.set_title("Open-set bucket share by RAG variant (k=5)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(model=None, tok=None) -> None:
    ensure_dirs()
    store = RAGStore.load(RAG_DB_PATH)

    variants = [
        ("vanilla", lambda s, q, k: s.query_vanilla(q, k=k)),
        ("hybrid",  lambda s, q, k: s.query_hybrid(q, k=k, alpha=0.5)),
        ("summary", lambda s, q, k: s.query_summary_indexed(q, k=k)),
    ]

    out_path = BASELINES / "rag_variants.jsonl"
    out_path.unlink(missing_ok=True)
    results: list[dict] = []
    with llm_server():
        for name, fn in variants:
            with timed(f"s03_{name}", LOGS / "timings.jsonl"):
                r = _eval_variant(name, fn, store)
            results.append(r)
            with open(out_path, "a") as f:
                for rec in r["closed_records"] + r["open_records"]:
                    f.write(json.dumps(rec) + "\n")
            print(f"  [{name}] closed={r['closed_match']:.3f}  open={r['open_buckets']}")

    _plot(results, FIGURES / "abstention_drop.png")

    write_metric("metric_3a_vanilla_closed", results[0]["closed_match"])
    write_metric("metric_3a_vanilla_open", results[0]["open_buckets"])
    write_metric("metric_3b_hybrid_closed", results[1]["closed_match"])
    write_metric("metric_3b_hybrid_open", results[1]["open_buckets"])
    write_metric("metric_3c_summary_closed", results[2]["closed_match"])
    write_metric("metric_3c_summary_open", results[2]["open_buckets"])
    print(f"  figure -> {FIGURES / 'abstention_drop.png'}")
    print(f"  transcripts -> {out_path}")


if __name__ == "__main__":
    main()
