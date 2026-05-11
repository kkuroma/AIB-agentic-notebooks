"""Smoke test for ChatAgent: one 2-hop question, verbose tok/s per call."""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from data import FACTS  # noqa: E402
from scripts.common import fix_seeds, load_model  # noqa: E402
from scripts.s02_lookup import make_lookup  # noqa: E402
from scripts.s03_chatagent import REACT_SYSTEM_PROMPT, ChatAgent, pretty_print_trajectory  # noqa: E402


def main():
    fix_seeds()
    model, tok = load_model()
    lookup = make_lookup(FACTS)
    agent = ChatAgent(
        system_prompt=REACT_SYSTEM_PROMPT,
        tools={"lookup": lookup},
        model=model,
        tok=tok,
        lookup_k=1,
        max_iterations=6,
    )
    q = "What university did the CEO of Acme Corp attend?"
    print(f"\n[smoke] Q: {q}")
    t0 = time.perf_counter()
    pred = agent.generate(q, log_per_call=True)
    dt = time.perf_counter() - t0
    print(f"\n[smoke] pred: {pred}")
    print(f"[smoke] wall time: {dt:.2f}s, trajectory steps: {len(agent.trajectory)}")
    print("\n[smoke] full trajectory:")
    pretty_print_trajectory(agent.trajectory)


if __name__ == "__main__":
    main()
