import json
from pathlib import Path

BASELINES = Path("artifacts/baselines")
lines = [json.loads(l) for l in open(BASELINES / "rag_variants.jsonl")]

for variant in ["vanilla", "hybrid", "summary"]:
    recs = [r for r in lines if r["variant"] == variant]
    c = [r for r in recs if r["kind"] == "closed"]
    o = [r for r in recs if r["kind"] == "open"]
    bk = {b: sum(1 for r in o if r["bucket"]==b) for b in ["abstain","grounded","confabulate"]}
    print(f"{variant:8s}  closed={sum(r['match'] for r in c)}/{len(c)}  open={bk}")

print()
# Show an example where summary-indexed gets it right but vanilla doesn't
for variant_pair in [("vanilla", "summary")]:
    v1, v2 = variant_pair
    c1 = {r["n"]: r for r in lines if r["variant"]==v1 and r["kind"]=="closed"}
    c2 = {r["n"]: r for r in lines if r["variant"]==v2 and r["kind"]=="closed"}
    for n in c1:
        if not c1[n]["match"] and n in c2 and c2[n]["match"]:
            print(f"Q{n} — vanilla wrong, summary right:")
            print(f"  Q: {c1[n]['question'][:80]}")
            print(f"  gold:    {c1[n]['gold']!r}")
            print(f"  vanilla: {c1[n]['prediction'][:100]!r}")
            print(f"  summary: {c2[n]['prediction'][:100]!r}")
            break

from IPython.display import Image, display
display(Image("artifacts/figures/abstention_drop.png"))
