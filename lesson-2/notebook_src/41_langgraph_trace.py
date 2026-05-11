# Show an actual LangGraph success trace — query rewrites in action
import json
from pathlib import Path

trace_path = Path("artifacts/traces/langgraph_success.json")
if trace_path.exists():
    trace = json.loads(trace_path.read_text())
    print(f"Trace has {len(trace)} steps:\n")
    for step in trace:
        node = step["node"]
        if node == "retrieve":
            print(f"  RETRIEVE  query={step['query']!r}")
        elif node == "grade":
            print(f"  GRADE     verdict={step['verdict']!r}  sufficient={step['sufficient']}")
        elif node == "rewrite":
            print(f"  REWRITE   cycle={step['cycle']}  new_query={step['new_query']!r}")
        elif node == "generate":
            print(f"  GENERATE  answer={step['answer']!r}")
else:
    print("No success trace found — run s04_langgraph.py first")

# Summary stats from the JSONL
lines = [json.loads(l) for l in open(Path("artifacts/baselines/langgraph.jsonl"))]
c = [r for r in lines if r["kind"]=="closed"]
o = [r for r in lines if r["kind"]=="open"]
bk = {b: sum(1 for r in o if r["bucket"]==b) for b in ["abstain","grounded","confabulate"]}
print(f"\nLangGraph — closed={sum(r['match'] for r in c)}/{len(c)}  open={bk}")
print(f"cycles distribution: {sorted(set(r['cycles'] for r in c+o))}")
