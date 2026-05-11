# What the model actually said on all 30 questions
import json
from pathlib import Path

BASELINES = Path("artifacts/baselines")
lines = [json.loads(l) for l in open(BASELINES / "llm_only.jsonl")]
closed = [r for r in lines if r["kind"] == "closed"]
open_  = [r for r in lines if r["kind"] == "open"]

closed_match_rate = sum(r["match"] for r in closed) / len(closed)
print(f"Closed exact-match: {sum(r['match'] for r in closed)}/{len(closed)} = {closed_match_rate:.1%}")
print()

print("=== Wrong answers (closed set) ===")
for r in [r for r in closed if not r["match"]][:4]:
    print(f"  Q{r['n']:2}: {r['question'][:70]}")
    print(f"       gold: {r['gold']!r}")
    print(f"       said: {r['prediction'][:100]!r}")
    print()

print("=== Confabulations (open set) ===")
for r in [r for r in open_ if r["bucket"] == "confabulate"][:2]:
    print(f"  Q{r['n']:2}: {r['question'][:70]}")
    print(f"       said: {r['prediction'][:180]!r}")
    print()

bucket_counts = {b: sum(1 for r in open_ if r["bucket"]==b) for b in ["abstain","grounded","confabulate"]}
print(f"Open-set buckets: {bucket_counts}")
