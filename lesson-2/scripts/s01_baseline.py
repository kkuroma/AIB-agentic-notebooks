"""§1 baseline — bare LLM on the MCP question set.

For each closed and open question, ask the LLM with no retrieval. Classify the
response into abstain / grounded / confabulate. Persist all responses to
`artifacts/baselines/llm_only.jsonl` so the §1 notebook cell can show actual
wrong answers (the "fail visibly" pedagogical rule).

Expected: closed exact-match ≈ 0; open `grounded` ≈ 0. The whole gap that the
rest of the lesson recovers.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import json
from pathlib import Path

from scripts.common import (
    BASELINES,
    LOGS,
    ensure_dirs,
    llm,
    timed,
    write_metric,
)
from scripts.judge import closed_match, judge_open, looks_like_abstention
from scripts.llm_server import llm_server
from data import CLOSED, OPEN


SYS = (
    "You are a careful assistant. Answer the user's question concisely. "
    "If you do not know the answer, say so explicitly rather than guessing."
)


def _ask(q: str, max_tokens: int = 256) -> str:
    return llm(
        [{"role": "system", "content": SYS},
         {"role": "user", "content": q}],
        max_tokens=max_tokens, temperature=0.0,
    )


def main(model=None, tok=None) -> None:
    ensure_dirs()
    out_path = BASELINES / "llm_only.jsonl"
    out_path.unlink(missing_ok=True)

    with llm_server():
        with timed("s01_baseline", LOGS / "timings.jsonl"):
            closed_records = []
            for q in CLOSED:
                pred = _ask(q.question, max_tokens=128)
                hit = closed_match(pred, q.answer)
                abst = looks_like_abstention(pred)
                rec = {"kind": "closed", "n": q.n, "question": q.question,
                       "gold": q.answer, "prediction": pred,
                       "match": hit, "abstain_keyword": abst}
                closed_records.append(rec)
                with open(out_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"  [closed {q.n:>2}] match={hit} abst={abst}  "
                      f"gold={q.answer[:40]!r}  pred={pred[:60]!r}")

            open_records = []
            for q in OPEN:
                pred = _ask(q.question, max_tokens=320)
                jr = judge_open(q.question, q.answer, pred, evidence=None)
                rec = {"kind": "open", "n": q.n, "question": q.question,
                       "gold": q.answer, "prediction": pred,
                       "bucket": jr.bucket, "judge_raw": jr.raw}
                open_records.append(rec)
                with open(out_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"  [open   {q.n:>2}] {jr.bucket}  pred={pred[:60]!r}")

    n_closed = len(closed_records)
    closed_match_rate = sum(r["match"] for r in closed_records) / max(n_closed, 1)
    closed_abst_rate = sum(r["abstain_keyword"] for r in closed_records) / max(n_closed, 1)

    n_open = len(open_records)
    buckets = {"abstain": 0, "grounded": 0, "confabulate": 0}
    for r in open_records:
        buckets[r["bucket"]] = buckets.get(r["bucket"], 0) + 1
    open_dist = {k: round(v / max(n_open, 1), 3) for k, v in buckets.items()}

    write_metric("metric_1_baseline_closed_match", round(closed_match_rate, 3))
    write_metric("metric_1_baseline_closed_abstain", round(closed_abst_rate, 3))
    write_metric("metric_1_baseline_open_buckets", open_dist)
    print(f"\nbaseline closed match rate: {closed_match_rate:.3f}")
    print(f"baseline closed abstain rate: {closed_abst_rate:.3f}")
    print(f"baseline open buckets: {open_dist}")
    print(f"transcripts -> {out_path}")


if __name__ == "__main__":
    main()
