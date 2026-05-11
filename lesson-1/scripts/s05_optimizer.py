"""§5 — Prompt-as-weight ablation.

The system prompt — and especially the few-shot block — is most of the
"weight" of the agent. We measure this by re-running the §3 eval with two
variants:

  V2          : add a substantive extra rule (a CoT-style self-check) on top
                of the default RULES — the kind of edit a student might write.
                It may HELP or HURT; the point is to *measure* rather than
                eyeball prompt quality.
  NO_FEWSHOTS : same instructions, but with the Examples block removed.

Metric 4: hit rate without few-shots (expected to collapse).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from data import FACTS  # noqa: E402
from scripts.common import (  # noqa: E402
    LOGS,
    bench_tokens_per_sec,
    ensure_dirs,
    fix_seeds,
    load_metrics,
    load_model,
    timed,
    write_metric,
)
from scripts.s02_lookup import make_lookup  # noqa: E402
from scripts.s03_chatagent import (  # noqa: E402
    REACT_SYSTEM_PROMPT,
    ChatAgent,
    build_system_prompt,
    run_eval,
)


# A substantive student-style edit: forces a CoT-style self-check on every
# Observation. Hypothesis is unclear — it might reduce premature Final Answers
# (good) or break format compliance on a 1B (bad). That's the point.
EXTRA_RULE_SELF_CHECK = (
    "Before producing each Action, evaluate the most recent Observation in your "
    "Thought: if it already contains the answer, immediately emit 'Final Answer'. "
    "If it does NOT contain the answer, write the literal string 'NOT FOUND' in "
    "your Thought before formulating the next Action Input."
)

REACT_SYSTEM_PROMPT_V2 = build_system_prompt(extra_rules=[EXTRA_RULE_SELF_CHECK])
REACT_SYSTEM_PROMPT_NO_FEWSHOTS = build_system_prompt(fewshots=[])


def main(model=None, tok=None):
    ensure_dirs()
    fix_seeds()
    if model is None:
        model, tok = load_model()
    bench_tokens_per_sec(model, tok)

    print("\n=== §5 Prompt ablation ===")
    print(f"  default prompt chars : {len(REACT_SYSTEM_PROMPT):>5d}")
    print(f"  V2      prompt chars : {len(REACT_SYSTEM_PROMPT_V2):>5d}")
    print(f"  no-shots prompt chars: {len(REACT_SYSTEM_PROMPT_NO_FEWSHOTS):>5d}")

    lookup = make_lookup(FACTS)
    log_path = LOGS / "s05_optimizer.jsonl"

    metrics = load_metrics()
    baseline_hit = metrics.get("metric_3_agent_hit_rate", None)
    if baseline_hit is None:
        print("  (no metric_3 baseline yet — running default first)")
        agent = ChatAgent(REACT_SYSTEM_PROMPT, {"lookup": lookup}, model=model, tok=tok)
        with timed("s05_default", log_path=log_path):
            baseline_hit, _ = run_eval(agent)
        write_metric("metric_3_agent_hit_rate", baseline_hit)

    print("\n-- V2 prompt (adds a self-check rule) --")
    agent_v2 = ChatAgent(REACT_SYSTEM_PROMPT_V2, {"lookup": lookup}, model=model, tok=tok)
    with timed("s05_v2", log_path=log_path):
        v2_hit, _ = run_eval(agent_v2)
    delta = v2_hit - baseline_hit
    direction = "helped" if delta > 0 else ("hurt" if delta < 0 else "no change")
    print(f"V2 hit rate: {v2_hit:.2f} (default was {baseline_hit:.2f}, Δ={delta:+.2f} → {direction})")
    write_metric("metric_4a_v2_hit_rate", v2_hit)

    print("\n-- NO few-shots --")
    agent_ns = ChatAgent(
        REACT_SYSTEM_PROMPT_NO_FEWSHOTS, {"lookup": lookup}, model=model, tok=tok
    )
    with timed("s05_no_fewshots", log_path=log_path):
        ns_hit, _ = run_eval(agent_ns)
    print(f"No-fewshots hit rate: {ns_hit:.2f} (default was {baseline_hit:.2f})")
    write_metric("metric_4b_no_fewshots_hit_rate", ns_hit)
    write_metric("metric_4_few_shot_drop", round(baseline_hit - ns_hit, 3))

    drop = baseline_hit - ns_hit
    assert drop >= 0.2, (
        f"Expected ≥0.2 absolute drop after removing few-shots, got {drop:.2f}"
    )
    return ns_hit


if __name__ == "__main__":
    main()
