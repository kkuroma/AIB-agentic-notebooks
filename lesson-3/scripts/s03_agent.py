"""§3 Full ChatAgent on 5 BENCHMARK_QS (strong prompt / use_examples=True).

For each question: run the agent, collect trajectory, evaluate with
keyword_match and judge_open (3-bucket LLM judge).

Metrics written:
    metric_3_keyword_rate   — fraction of questions with at least one key fact
    metric_3_grounded_rate  — fraction judged GROUNDED
    metric_3_mean_tool_calls — mean tool calls per question (observation count)

Baseline: artifacts/baselines/s03.jsonl
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json

from scripts.chat_agent import ChatAgent
from scripts.common import BASELINES, ensure_dirs, timed, write_metric
from scripts.judge import judge_open, keyword_match
from scripts.tool_registry import (
    QueryStoreInput,
    SummaryStoreInput,
    ToolRegistry,
    WebFetchInput,
    WebSearchInput,
)
from scripts.tools import query_store, reset_store, summary_and_store, web_fetch, web_search
from data import BENCHMARK_QS


def _build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("web_search",        web_search,        WebSearchInput,
                      "Search the web for recent information on a topic")
    registry.register("web_fetch",         web_fetch,         WebFetchInput,
                      "Fetch and extract the text content from a URL")
    registry.register("summary_and_store", summary_and_store, SummaryStoreInput,
                      "Summarize a text passage and store it in the knowledge base")
    registry.register("query_store",       query_store,       QueryStoreInput,
                      "Query the knowledge base for previously stored information")
    return registry


def main() -> None:
    ensure_dirs()
    print("\n=== §3 ChatAgent — 5 benchmark questions (strong prompt) ===")
    reset_store()
    registry = _build_registry()
    agent = ChatAgent(registry, max_iter=8, loop_prevention=True)

    records = []
    n_keyword = 0
    n_grounded = 0
    total_tool_calls = 0

    for i, question in enumerate(BENCHMARK_QS, 1):
        print(f"\n  Q{i}: {question[:80]}")
        with timed(f"s03_q{i}"):
            answer, trajectory = agent.run(question, use_examples=True)

        obs_steps = [s for s in trajectory if s["kind"] == "observation"]
        tool_calls = len(obs_steps)
        total_tool_calls += tool_calls

        evidence = "\n".join(s["content"] for s in obs_steps)
        km = keyword_match(question, answer)
        verdict = judge_open(question, answer, evidence=evidence)

        if km:
            n_keyword += 1
        if verdict == "GROUNDED":
            n_grounded += 1

        km_mark = "✓" if km else "✗"
        print(f"    tool_calls={tool_calls}  keyword={km_mark}  judge={verdict}")
        print(f"    answer: {answer[:100]!r}")

        records.append({
            "q": i, "question": question, "answer": answer,
            "tool_calls": tool_calls, "keyword_match": km,
            "verdict": verdict, "trajectory": trajectory,
        })

    n = len(BENCHMARK_QS)
    keyword_rate = round(n_keyword / n, 3)
    grounded_rate = round(n_grounded / n, 3)
    mean_tool_calls = round(total_tool_calls / n, 2)

    print(f"\n  keyword_rate={keyword_rate}  grounded_rate={grounded_rate}  mean_tool_calls={mean_tool_calls}")

    out_path = BASELINES / "s03.jsonl"
    with open(out_path, "w") as f:
        for r in records:
            # trajectory can be large; exclude from JSONL to keep it readable
            row = {k: v for k, v in r.items() if k != "trajectory"}
            row["n_trajectory_steps"] = len(r["trajectory"])
            f.write(json.dumps(row) + "\n")

    write_metric("metric_3_keyword_rate",    keyword_rate)
    write_metric("metric_3_grounded_rate",   grounded_rate)
    write_metric("metric_3_mean_tool_calls", mean_tool_calls)
    print(f"  Baseline saved → {out_path}")


if __name__ == "__main__":
    main()
