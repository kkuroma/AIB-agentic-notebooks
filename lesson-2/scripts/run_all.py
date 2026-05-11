"""Orchestrator — runs all sections under one llama_cpp.server lifetime.

Usage:
    cd lesson-2
    LD_LIBRARY_PATH=/run/current-system/sw/share/nix-ld/lib:/run/opengl-driver/lib:$LD_LIBRARY_PATH \
        .venv/bin/python -m scripts.run_all
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from scripts.common import ensure_dirs, fix_seeds, load_metrics, write_metric  # noqa: E402
from scripts.llm_server import llm_server  # noqa: E402
from scripts import (  # noqa: E402
    s00_smoke,
    s01_baseline,
    s02_corpus,
    s03_rag_variants,
    s04_langgraph,
    s05_dspy_search,
    s06_dspy_summary,
    s07_plug_chatagent,
    s08_safety,
)


SECTIONS = [
    ("§0 smoke",         s00_smoke.main),
    ("§1 baseline",      s01_baseline.main),
    ("§2 corpus",        s02_corpus.main),
    ("§3 rag-variants",  s03_rag_variants.main),
    ("§4 langgraph",     s04_langgraph.main),
    ("§5 dspy-search",   s05_dspy_search.main),
    ("§6 dspy-summary",  s06_dspy_summary.main),
    ("§7 plug-chatagent", s07_plug_chatagent.main),
    ("§8 safety",        s08_safety.main),
]


def main() -> None:
    ensure_dirs()
    fix_seeds()
    timings: dict[str, float] = {}
    overall_t0 = time.perf_counter()

    with llm_server():
        for label, fn in SECTIONS:
            print(f"\n{'=' * 70}\n>>> {label}\n{'=' * 70}")
            t0 = time.perf_counter()
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                print(f"  !! {label} FAILED: {type(e).__name__}: {e}")
                timings[label] = -1.0
                continue
            timings[label] = round(time.perf_counter() - t0, 1)

    overall = round(time.perf_counter() - overall_t0, 1)
    metrics = load_metrics()
    print("\n=== SUMMARY ===")
    print(f"Total wall time: {overall}s")
    for label, sec in timings.items():
        print(f"  {label:22s}  {sec:>8.1f}s")
    print("\nMetrics:")
    for k, v in metrics.items():
        print(f"  {k:45s}  {v}")
    write_metric("orchestrator_section_seconds", timings)
    write_metric("orchestrator_total_seconds", overall)


if __name__ == "__main__":
    main()
