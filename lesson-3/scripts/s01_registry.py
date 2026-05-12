"""§1 ToolRegistry smoke test — routing accuracy on 5 ground-truth queries.

Registers the 4 standard lesson-3 tools, then calls get_relevant_tools(query, k=1)
for each ground-truth query and checks whether the top-ranked tool matches the
expected tool. Reports routing accuracy and writes metric_1_routing_accuracy.

No LLM server needed (SentenceTransformer only).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json

from scripts.common import BASELINES, ensure_dirs, write_metric
from scripts.tool_registry import (
    QueryStoreInput,
    SummaryStoreInput,
    ToolRegistry,
    WebFetchInput,
    WebSearchInput,
)
from scripts.tools import query_store, summary_and_store, web_fetch, web_search

ROUTING_GT = [
    ("find recent articles about AI safety risks",      "web_search"),
    ("fetch the content from https://example.com",     "web_fetch"),
    ("save this article text about LLMs to memory",    "summary_and_store"),
    ("what do I already know about LangGraph agents",  "query_store"),
    ("search for nomic embedding benchmark results",   "web_search"),
]


def _build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("web_search",       web_search,       WebSearchInput,
                      "Search the web for recent information on a topic")
    registry.register("web_fetch",        web_fetch,        WebFetchInput,
                      "Fetch and extract the text content from a URL")
    registry.register("summary_and_store", summary_and_store, SummaryStoreInput,
                      "Summarize a text passage and store it in the knowledge base")
    registry.register("query_store",      query_store,      QueryStoreInput,
                      "Query the knowledge base for previously stored information")
    return registry


def main() -> None:
    ensure_dirs()
    print("\n=== §1 ToolRegistry routing accuracy ===")
    registry = _build_registry()

    records = []
    n_correct = 0
    for query, expected in ROUTING_GT:
        top = registry.get_relevant_tools(query, k=1)
        predicted = top[0]["name"] if top else "none"
        correct = predicted == expected
        if correct:
            n_correct += 1
        mark = "✓" if correct else "✗"
        print(f"  {mark} [{predicted:20s}] query: {query[:55]}")
        records.append({"query": query, "expected": expected,
                        "predicted": predicted, "correct": correct,
                        "score": top[0]["score"] if top else 0.0})

    accuracy = n_correct / len(ROUTING_GT)
    print(f"\n  Routing accuracy: {n_correct}/{len(ROUTING_GT)} = {accuracy:.2f}")

    out_path = BASELINES / "s01.jsonl"
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    write_metric("metric_1_routing_accuracy", round(accuracy, 3))
    print(f"  Baseline saved → {out_path}")


if __name__ == "__main__":
    main()
