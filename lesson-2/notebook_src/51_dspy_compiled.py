# What did DSPy actually change?
import json
from pathlib import Path

compiled = json.loads(Path("artifacts/compiled/search.json").read_text())

for mod in ["grade", "rewrite", "answer"]:
    data = compiled[mod]
    demos = data.get("demos", [])
    instr = data["signature"]["instructions"]
    print(f"\n{'='*60}")
    print(f"Module: {mod}")
    print(f"Instructions (unchanged): {instr[:200]}")
    print(f"Bootstrapped demos added: {len(demos)}")
    for i, d in enumerate(demos):
        print(f"\n  Demo {i+1}:")
        for k, v in d.items():
            if k != "augmented":
                print(f"    {k}: {str(v)[:160]}")
