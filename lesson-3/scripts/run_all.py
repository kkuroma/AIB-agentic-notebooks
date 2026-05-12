"""Run all lesson-3 sections inside a single llm_server context.

Usage (from repo root):
    cd lesson-3 && uv run python -m scripts.run_all
    # or:
    uv run python lesson-3/scripts/run_all.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import traceback

from scripts.common import METRICS_JSON, ensure_dirs, load_metrics
from scripts.llm_server import llm_server
from scripts import s01_registry, s02_tools, s03_agent, s04_benchmark, s05_safety

SECTIONS = [
    ("§1 registry routing",    s01_registry.main),
    ("§2 tool unit tests",     s02_tools.main),
    ("§3 agent benchmark",     s03_agent.main),
    ("§4 weak vs strong",      s04_benchmark.main),
    ("§5 safety demos",        s05_safety.main),
]


def main() -> None:
    ensure_dirs()
    print("=== lesson-3 run_all ===")
    with llm_server():
        for label, fn in SECTIONS:
            print(f"\n{'='*50}")
            print(f"  Running: {label}")
            print(f"{'='*50}")
            try:
                fn()
            except Exception:
                print(f"[ERROR] {label} failed:")
                traceback.print_exc()

    print("\n=== Final metrics ===")
    metrics = load_metrics()
    for k, v in sorted(metrics.items()):
        print(f"  {k}: {v}")
    print(f"\n  Full metrics → {METRICS_JSON}")


if __name__ == "__main__":
    main()
