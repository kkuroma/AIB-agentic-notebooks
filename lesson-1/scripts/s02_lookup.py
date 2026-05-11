"""§2 — BM25 top-k lookup tool.

Defines `make_lookup(facts)` which returns a `lookup(query, k)` closure over
the FACTS list. Then sweeps k ∈ {1,2,3,5,10} and reports retrieval-only hit
rate: does gold appear in the top-k concatenated text?

Metric 2: retrieval hit rate @ k.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from rank_bm25 import BM25Okapi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from data import EVAL_QUESTIONS, FACTS  # noqa: E402
from scripts.common import (  # noqa: E402
    FIGURES,
    ensure_dirs,
    fix_seeds,
    timed,
    write_metric,
)


def tokenize(text: str) -> list[str]:
    """Lowercase + split on non-alphanumeric. Simple and stable."""
    return [t for t in re.split(r"[^A-Za-z0-9]+", text.lower()) if t]


def make_lookup(facts: list[str]):
    """Return a closure `lookup(query, k=1) -> list[(score, fact)]`."""
    tokenized = [tokenize(f) for f in facts]
    bm25 = BM25Okapi(tokenized)

    def lookup(query: str, k: int = 1) -> list[tuple[float, str]]:
        scores = bm25.get_scores(tokenize(query))
        order = sorted(range(len(facts)), key=lambda i: -scores[i])[:k]
        return [(float(scores[i]), facts[i]) for i in order]

    return lookup


def retrieval_hit(results: list[tuple[float, str]], gold: str) -> float:
    blob = " ".join(f for _, f in results).lower()
    return 1.0 if gold.lower() in blob else 0.0


def sweep(lookup, ks: list[int]) -> dict[int, float]:
    scores: dict[int, float] = {}
    for k in ks:
        hits = 0
        for ex in EVAL_QUESTIONS:
            res = lookup(ex["q"], k=k)
            hits += int(retrieval_hit(res, ex["gold"]))
        scores[k] = hits / len(EVAL_QUESTIONS)
    return scores


def plot_sweep(scores: dict[int, float], out_path: Path) -> None:
    ks = sorted(scores)
    ys = [scores[k] for k in ks]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, ys, marker="o", color="steelblue")
    ax.set_xlabel("k (retrieved facts)")
    ax.set_ylabel("retrieval hit rate")
    ax.set_title("§2 Retrieval-only hit rate vs. top-k")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(model=None, tok=None):  # signature kept uniform; model unused here
    ensure_dirs()
    fix_seeds()

    print("\n=== §2 BM25 lookup sweep ===")
    lookup = make_lookup(FACTS)

    # sanity peek
    demo = lookup("Acme CEO alma mater", k=3)
    print("Sanity: lookup('Acme CEO alma mater', k=3):")
    for score, fact in demo:
        print(f"  score={score:.2f} | {fact}")

    with timed("s02_retrieval_sweep"):
        scores = sweep(lookup, ks=[1, 2, 3, 5, 10])

    for k, s in scores.items():
        print(f"  k={k:2d}: retrieval_hit_rate = {s:.2f}")

    out_path = FIGURES / "s02_retrieval_vs_k.png"
    plot_sweep(scores, out_path)
    print(f"  plot saved → {out_path}")

    write_metric("metric_2_retrieval_hit_rate_by_k", scores)

    ks = sorted(scores)
    ys = [scores[k] for k in ks]
    assert all(ys[i] <= ys[i + 1] + 1e-9 for i in range(len(ys) - 1)), (
        f"Retrieval hit rate not monotone non-decreasing in k: {scores}"
    )
    assert 0.3 <= scores[1] <= 0.8, (
        f"k=1 retrieval hit rate {scores[1]:.2f} outside [0.3, 0.8]; "
        "KB tuning may be off."
    )
    return scores


if __name__ == "__main__":
    main()
