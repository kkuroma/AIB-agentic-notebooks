"""§1 — Direct-LLM baseline (no tools, no KB).

Runs gemma over EVAL_QUESTIONS with no retrieval; expects low hit rate because
the facts are fictional and cannot be recalled from parametric memory.

Metric 1: baseline hit rate.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from data import EVAL_QUESTIONS  # noqa: E402
from scripts.common import (  # noqa: E402
    LOGS,
    bench_tokens_per_sec,
    ensure_dirs,
    fix_seeds,
    generate,
    load_model,
    timed,
    write_metric,
)


def answer_hit(pred: str, gold: str) -> float:
    """Case-insensitive substring match. Returns 1.0 if gold in pred else 0.0."""
    return 1.0 if gold.lower() in pred.lower() else 0.0


BASELINE_PROMPT = (
    "Answer the following question in one short sentence. "
    "If you do not know the answer, say so.\n\nQuestion: {q}\nAnswer:"
)


def run_baseline(model, tok) -> float:
    hits = 0
    total_tokens = 0
    results = []
    for i, ex in enumerate(EVAL_QUESTIONS):
        prompt = BASELINE_PROMPT.format(q=ex["q"])
        text, n = generate(
            model, tok, prompt, max_new_tokens=128, temperature=0.3
        )
        total_tokens += n
        hit = answer_hit(text, ex["gold"])
        hits += int(hit)
        results.append((ex["q"], ex["gold"], text.strip(), hit))
        status = "HIT " if hit else "MISS"
        print(f"  [{i+1}/{len(EVAL_QUESTIONS)}] {status} | gold={ex['gold']!r}")
        print(f"         Q: {ex['q']}")
        print(f"         A: {text.strip()[:200]}")
    hit_rate = hits / len(EVAL_QUESTIONS)
    return hit_rate


def main(model=None, tok=None) -> float:
    ensure_dirs()
    fix_seeds()
    if model is None:
        model, tok = load_model()
    bench_tokens_per_sec(model, tok)

    print("\n=== §1 Baseline (direct LLM, no tools) ===")
    log_path = LOGS / "s01_baseline.jsonl"
    with timed("s01_baseline_eval", log_path=log_path) as t:
        hit_rate = run_baseline(model, tok)
        t["tokens"] = None
    print(f"\nBaseline hit rate: {hit_rate:.2f}")
    write_metric("metric_1_baseline_hit_rate", hit_rate)

    assert 0.0 <= hit_rate < 0.35, (
        f"Baseline hit rate {hit_rate:.2f} out of expected range [0.0, 0.35). "
        "Questions may be too easy for the 1B model's parametric memory."
    )
    return hit_rate


if __name__ == "__main__":
    main()
