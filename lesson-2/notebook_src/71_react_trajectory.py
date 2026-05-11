import json
from pathlib import Path

lines = [json.loads(l) for l in open(Path("artifacts/baselines/react_rag.jsonl"))]
closed = [r for r in lines if r["kind"] == "closed"]
open_  = [r for r in lines if r["kind"] == "open"]

correct = [r for r in closed if r["match"]]
maxed   = [r for r in closed if r["iterations"] == 5 and not r["match"]]

print(f"ReAct — closed: {len(correct)}/{len(closed)}  "
      f"mean iters: {sum(r['iterations'] for r in closed)/len(closed):.1f}")
print()

print("=== Successful answers ===")
for r in correct[:3]:
    print(f"  Q{r['n']:2}: {r['question'][:75]}")
    print(f"        → {r['prediction'][:100]!r}  (iters={r['iterations']})")

print()
print("=== Hit MAX_ITER=5, returned 'I don't know' ===")
for r in maxed[:3]:
    print(f"  Q{r['n']:2}: {r['question'][:75]}")
    print(f"        gold: {r['gold']!r}")
    print(f"        gave: {r['prediction'][:80]!r}")

print()
bk = {b: sum(1 for r in open_ if r["bucket"]==b) for b in ["abstain","grounded","confabulate"]}
print(f"Open-set: {bk}")
