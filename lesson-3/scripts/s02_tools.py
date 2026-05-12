"""§2 Tool unit tests — verify each of the 4 tools returns a non-empty result.

Tests 1–2 (web_search, web_fetch) run without an LLM server.
Tests 3–4 (summary_and_store, query_store) require the LLM server for
summary generation. Run inside a llm_server() context or after starting
the server manually.

Metric: metric_2_tools_functional = n_passed / 4
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json

from scripts.common import BASELINES, ensure_dirs, write_metric
from scripts.tools import query_store, reset_store, summary_and_store, web_fetch, web_search

_TEST_TEXT = (
    "nomic-embed-text-v1.5 achieves 53.1 NDCG@10 on the BEIR benchmark. "
    "It supports Matryoshka Representation Learning and requires search_document: "
    "and search_query: prefixes for best performance."
)


def _run_tests() -> list[dict]:
    records = []

    # Test 1: web_search mock path
    result = web_search("MCP server security risks 2025")
    passed = bool(result) and "tool poisoning" in result.lower()
    records.append({"test": "web_search", "passed": passed,
                    "result_snippet": result[:80]})
    print(f"  {'✓' if passed else '✗'} web_search: {result[:60]!r}")

    # Test 2: web_fetch real HTTP (example.com is stable and lightweight)
    result = web_fetch("https://example.com")
    passed = bool(result) and len(result) > 10 and "fetch failed" not in result.lower()
    records.append({"test": "web_fetch", "passed": passed,
                    "result_snippet": result[:80]})
    print(f"  {'✓' if passed else '✗'} web_fetch:  {result[:60]!r}")

    # Test 3: summary_and_store (needs LLM)
    reset_store()
    result = summary_and_store(_TEST_TEXT, "test_source")
    passed = bool(result) and "stored" in result.lower()
    records.append({"test": "summary_and_store", "passed": passed,
                    "result_snippet": result[:80]})
    print(f"  {'✓' if passed else '✗'} summary_and_store: {result[:60]!r}")

    # Test 4: query_store round-trip (store populated by test 3)
    result = query_store("nomic embedding benchmark", k=1)
    passed = bool(result) and "empty" not in result.lower() and "failed" not in result.lower()
    records.append({"test": "query_store", "passed": passed,
                    "result_snippet": result[:80]})
    print(f"  {'✓' if passed else '✗'} query_store: {result[:60]!r}")

    return records


def main() -> None:
    ensure_dirs()
    print("\n=== §2 Tool unit tests ===")
    records = _run_tests()
    n_passed = sum(r["passed"] for r in records)
    functional = round(n_passed / len(records), 3)
    print(f"\n  Tools functional: {n_passed}/{len(records)} = {functional:.2f}")

    out_path = BASELINES / "s02.jsonl"
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    write_metric("metric_2_tools_functional", functional)
    print(f"  Baseline saved → {out_path}")


if __name__ == "__main__":
    main()
