import json, time
from scripts.chat_agent import ChatAgent
from scripts.judge import keyword_match, judge_open
from scripts.tools import reset_store
from data import BENCHMARK_QS

reset_store()
agent = ChatAgent(registry, max_iter=8, loop_prevention=True)

print(f"Running {len(BENCHMARK_QS)} benchmark questions (strong prompt)…\n")
results = []
for i, q in enumerate(BENCHMARK_QS, 1):
    t0 = time.perf_counter()
    answer, traj = agent.run(q, use_examples=True)
    elapsed = time.perf_counter() - t0

    obs_steps = [s for s in traj if s["kind"] == "observation"]
    evidence  = "\n".join(s["content"] for s in obs_steps)
    km      = keyword_match(q, answer)
    verdict = judge_open(q, answer, evidence=evidence)

    results.append({"q": i, "question": q, "answer": answer,
                    "tool_calls": len(obs_steps), "keyword": km,
                    "verdict": verdict, "elapsed": round(elapsed, 1)})

    mark = "✓" if km else "✗"
    print(f"Q{i} [{elapsed:.1f}s] calls={len(obs_steps)}  keyword={mark}  judge={verdict}")
    print(f"   {answer[:120]!r}")
    print()
