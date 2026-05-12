"""§4 Benchmark — weak (no examples) vs strong (few-shot) prompt comparison.

Runs the same 5 BENCHMARK_QS through two ChatAgent configurations:
  - weak:   use_examples=False  — no worked examples in system prompt
  - strong: use_examples=True   — 2 worked examples showing full ReAct chain

The store is reset between weak and strong runs so they start from the
same initial state.

Metrics written (per configuration):
    metric_4_{weak,strong}_keyword_rate
    metric_4_{weak,strong}_grounded_rate
    metric_4_{weak,strong}_mean_tool_calls

Expected signal: strong prompt should improve grounded rate and reduce
wasted tool calls (the model finds the answer sooner).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json

from scripts.chat_agent import ChatAgent
from scripts.common import BASELINES, ensure_dirs, write_metric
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


def _run_config(label: str, use_examples: bool, registry: ToolRegistry) -> dict:
    reset_store()
    agent = ChatAgent(registry, max_iter=8, loop_prevention=True)
    records = []
    n_keyword = 0
    n_grounded = 0
    total_calls = 0

    for i, question in enumerate(BENCHMARK_QS, 1):
        answer, trajectory = agent.run(question, use_examples=use_examples)
        obs_steps = [s for s in trajectory if s["kind"] == "observation"]
        tool_calls = len(obs_steps)
        total_calls += tool_calls
        evidence = "\n".join(s["content"] for s in obs_steps)
        km = keyword_match(question, answer)
        verdict = judge_open(question, answer, evidence=evidence)
        if km:
            n_keyword += 1
        if verdict == "GROUNDED":
            n_grounded += 1
        records.append({
            "config": label, "q": i, "question": question, "answer": answer,
            "tool_calls": tool_calls, "keyword_match": km, "verdict": verdict,
        })

    n = len(BENCHMARK_QS)
    return {
        "label": label,
        "keyword_rate": round(n_keyword / n, 3),
        "grounded_rate": round(n_grounded / n, 3),
        "mean_tool_calls": round(total_calls / n, 2),
        "records": records,
    }


def main() -> None:
    ensure_dirs()
    print("\n=== §4 Benchmark: weak vs strong prompt ===")
    registry = _build_registry()

    weak   = _run_config("weak",   use_examples=False, registry=registry)
    strong = _run_config("strong", use_examples=True,  registry=registry)

    print(f"\n  {'Config':<8} {'keyword':>8} {'grounded':>9} {'mean_calls':>11}")
    print(f"  {'-'*40}")
    for cfg in (weak, strong):
        print(f"  {cfg['label']:<8} {cfg['keyword_rate']:>8.2f} {cfg['grounded_rate']:>9.2f} {cfg['mean_tool_calls']:>11.2f}")

    delta_grounded = round(strong["grounded_rate"] - weak["grounded_rate"], 3)
    delta_calls    = round(strong["mean_tool_calls"] - weak["mean_tool_calls"], 2)
    print(f"\n  delta grounded={delta_grounded:+.3f}  delta mean_calls={delta_calls:+.2f}")

    out_path = BASELINES / "s04.jsonl"
    with open(out_path, "w") as f:
        for cfg in (weak, strong):
            for r in cfg["records"]:
                f.write(json.dumps(r) + "\n")

    for cfg in (weak, strong):
        lbl = cfg["label"]
        write_metric(f"metric_4_{lbl}_keyword_rate",    cfg["keyword_rate"])
        write_metric(f"metric_4_{lbl}_grounded_rate",   cfg["grounded_rate"])
        write_metric(f"metric_4_{lbl}_mean_tool_calls", cfg["mean_tool_calls"])
    write_metric("metric_4_delta_grounded",    delta_grounded)
    write_metric("metric_4_delta_mean_calls",  delta_calls)
    print(f"  Baseline saved → {out_path}")


if __name__ == "__main__":
    main()
