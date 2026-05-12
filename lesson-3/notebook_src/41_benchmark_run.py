import time
from scripts.tools import reset_store

bench = {}
for label, use_ex in [("weak", False), ("strong", True)]:
    reset_store()
    agent_b = ChatAgent(registry, max_iter=8, loop_prevention=True)
    records = []
    for q in BENCHMARK_QS:
        answer, traj = agent_b.run(q, use_examples=use_ex)
        obs = [s for s in traj if s["kind"] == "observation"]
        evidence = "\n".join(s["content"] for s in obs)
        km = keyword_match(q, answer)
        verdict = judge_open(q, answer, evidence=evidence)
        records.append({"answer": answer, "tool_calls": len(obs),
                        "keyword": km, "verdict": verdict})
    n = len(records)
    bench[label] = {
        "keyword_rate":    round(sum(r["keyword"] for r in records) / n, 2),
        "grounded_rate":   round(sum(r["verdict"] == "GROUNDED" for r in records) / n, 2),
        "mean_tool_calls": round(sum(r["tool_calls"] for r in records) / n, 2),
        "records": records,
    }
    print(f"  {label:6s}  keyword={bench[label]['keyword_rate']:.2f}  "
          f"grounded={bench[label]['grounded_rate']:.2f}  "
          f"mean_calls={bench[label]['mean_tool_calls']:.2f}")
