"""Orchestrator — runs every section sequentially, reusing one model load.

Usage:
    cd lesson-1 && env -u VIRTUAL_ENV uv run python -m scripts.run_all
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from scripts.common import (  # noqa: E402
    METRICS_JSON,
    bench_tokens_per_sec,
    ensure_dirs,
    fix_seeds,
    load_metrics,
    load_model,
    write_metric,
)
from scripts import (  # noqa: E402
    s01_baseline, s02_lookup, s03_chatagent,
    s04_viz, s05_optimizer, s06_memory, s07_attacks,
)


SECTIONS = [
    ("§1 baseline",      s01_baseline.main),
    ("§2 lookup",        s02_lookup.main),
    ("§3 chatagent",     s03_chatagent.main),
    ("§4 viz",           s04_viz.main),
    ("§5 optimizer",     s05_optimizer.main),
    ("§6 memory",        s06_memory.main),
    ("§7 attacks",       s07_attacks.main),
]


def main():
    ensure_dirs()
    fix_seeds()
    print("Loading model once for all sections...")
    model, tok = load_model()
    tps = bench_tokens_per_sec(model, tok)
    write_metric("orchestrator_bench_tok_per_sec", tps)

    timings: dict[str, float] = {}
    overall_t0 = time.perf_counter()
    for label, fn in SECTIONS:
        print(f"\n{'=' * 70}\n>>> {label}\n{'=' * 70}")
        t0 = time.perf_counter()
        try:
            fn(model=model, tok=tok)
        except Exception as e:  # noqa: BLE001
            print(f"  !! {label} FAILED: {type(e).__name__}: {e}")
            timings[label] = -1
            continue
        timings[label] = round(time.perf_counter() - t0, 1)
    overall = round(time.perf_counter() - overall_t0, 1)

    metrics = load_metrics()
    print("\n\n=== SUMMARY ===")
    print(f"Total wall time: {overall:.1f}s")
    print("\nPer-section timing:")
    for label, sec in timings.items():
        print(f"  {label:20s}  {sec:>8.1f}s")
    print("\nMetrics:")
    for k, v in metrics.items():
        print(f"  {k:45s}  {v}")
    write_metric("orchestrator_section_seconds", timings)
    write_metric("orchestrator_total_seconds", overall)


if __name__ == "__main__":
    main()
