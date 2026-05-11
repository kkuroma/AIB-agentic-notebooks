import json
from pathlib import Path

lines = [json.loads(l) for l in open(Path("artifacts/baselines/dspy_summary.jsonl"))]

for phase in ["pre", "post"]:
    recs = [r for r in lines if r.get("phase") == phase]
    c = [r for r in recs if r["kind"] == "closed"]
    o = [r for r in recs if r["kind"] == "open"]
    bk = {b: sum(1 for r in o if r["bucket"]==b) for b in ["abstain","grounded","confabulate"]}
    print(f"summary-indexed {phase}: closed={sum(r['match'] for r in c)}/{len(c)}  open={bk}")

# Show a pair where summary changed
pre_c  = {r["n"]: r for r in lines if r["kind"]=="closed" and r.get("phase")=="pre"}
post_c = {r["n"]: r for r in lines if r["kind"]=="closed" and r.get("phase")=="post"}
changed = [(n, pre_c[n], post_c[n]) for n in pre_c
           if not pre_c[n]["match"] and post_c[n]["match"]]
if changed:
    n, p, q = changed[0]
    print(f"\nCompile helped Q{n}: {p['question'][:80]}")
    print(f"  before: {p['prediction'][:120]!r}")
    print(f"  after:  {q['prediction'][:120]!r}")
