# Pre vs post: which questions did compile fix?
import json
from pathlib import Path

lines = [json.loads(l) for l in open(Path("artifacts/baselines/dspy_search.jsonl"))]
pre  = {r["n"]: r for r in lines if r["kind"]=="closed" and r.get("phase")=="pre"}
post = {r["n"]: r for r in lines if r["kind"]=="closed" and r.get("phase")=="post"}

pre_score  = sum(r["match"] for r in pre.values())
post_score = sum(r["match"] for r in post.values())
print(f"Closed — pre: {pre_score}/{len(pre)}  post: {post_score}/{len(post)}\n")

improved = [(n, pre[n], post[n]) for n in pre if not pre[n]["match"] and post[n]["match"]]
regressed = [(n, pre[n], post[n]) for n in pre if pre[n]["match"] and not post[n]["match"]]

if improved:
    print("=== Questions that compile FIXED ===")
    for n, p, q in improved:
        print(f"\n  Q{n}: {p['question'][:80]}")
        print(f"    gold:   {p['gold']!r}")
        print(f"    before: {p['prediction'][:120]!r}  (cycles={p['cycles']})")
        print(f"    after:  {q['prediction'][:120]!r}  (cycles={q['cycles']})")
else:
    print("(no closed questions flipped from wrong to right on this run)")

if regressed:
    print("\n=== Questions that compile BROKE ===")
    for n, p, q in regressed:
        print(f"\n  Q{n}: {p['question'][:80]}")
        print(f"    before: {p['prediction'][:80]!r}")
        print(f"    after:  {q['prediction'][:80]!r}")

# Open-set shift
pre_o  = [r for r in lines if r["kind"]=="open" and r.get("phase")=="pre"]
post_o = [r for r in lines if r["kind"]=="open" and r.get("phase")=="post"]
for phase, recs in [("pre", pre_o), ("post", post_o)]:
    bk = {b: sum(1 for r in recs if r["bucket"]==b) for b in ["abstain","grounded","confabulate"]}
    print(f"\nopen-{phase}: {bk}")
