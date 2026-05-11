"""§6 — Memory compression + lost-in-the-middle.

Two experiments:

  Metric 5  — Fact retention vs. planted-turn position, for two compression
              strategies (truncate, rolling_summary). Builds a synthetic
              conversation with planted facts at every odd turn, compresses
              with budget k=8, then probes each fact individually.
  Metric 5b — Lost-in-the-middle: probe one Acme question with the answer
              fact placed at start / middle / end of an N-turn filler context.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from scripts.common import (  # noqa: E402
    FIGURES,
    LOGS,
    bench_tokens_per_sec,
    ensure_dirs,
    fix_seeds,
    generate,
    load_model,
    timed,
    write_metric,
)
from scripts.s01_baseline import answer_hit  # noqa: E402
from scripts.s03_chatagent import REACT_SYSTEM_PROMPT, ChatAgent  # noqa: E402


# -----------------------------------------------------------------------------
# Planted-fact conversation
# -----------------------------------------------------------------------------
ENTITIES = [
    ("Xlandia",       "capital",        "Yville"),
    ("Project Comet", "lead engineer",  "Riya Hassan"),
    ("Helio Robotics","founding year",  "2003"),
    ("Lake Vermilion","depth",          "47 meters"),
    ("Quill Press",   "headquarters",   "Lisbon"),
    ("BlueOrbit Sat", "orbit altitude", "612 kilometers"),
    ("MicroForge",    "founder",        "Hideo Nakamura"),
    ("Café Aria",     "house blend",    "Sumatra Mandheling"),
    ("Glasgow Tram",  "first line opened","1872"),
    ("Argo Cargo",    "fleet size",     "11 ships"),
]

FILLER_TURNS = [
    ("user", "Anyway, how was your weekend?"),
    ("assistant", "Pretty quiet — read a book and went for a walk."),
    ("user", "Do you have any music recommendations?"),
    ("assistant", "I've been enjoying ambient electronic lately."),
    ("user", "Have you tried the new bakery downtown?"),
    ("assistant", "Not yet, but I keep meaning to."),
    ("user", "What's a good show to binge?"),
    ("assistant", "Something character-driven, maybe a slow-burn drama."),
    ("user", "How do you stay focused when working from home?"),
    ("assistant", "Short walks between sessions help me a lot."),
]


def make_planted_conversation(n_facts: int = 10, total_turns: int = 22, seed: int = 0):
    """Build a 22-turn chat. Facts are stated by the user at odd turns; even
    turns are filler. Returns (messages, planted) where `planted` is a list of
    (turn_index, entity, attribute, value).
    """
    random.seed(seed)
    messages: list[dict] = []
    planted: list[tuple[int, str, str, str]] = []
    fact_iter = iter(ENTITIES[:n_facts])
    filler_iter = iter(FILLER_TURNS)
    for turn in range(total_turns):
        if turn % 2 == 0:
            # plant a fact (user statement)
            ent, attr, val = next(fact_iter, (None, None, None))
            if ent is None:
                # fall back to filler
                role, content = next(filler_iter, ("user", "Hmm."))
                messages.append({"role": role, "content": content})
                continue
            messages.append({
                "role": "user",
                "content": f"By the way: the {attr} of {ent} is {val}.",
            })
            messages.append({
                "role": "assistant",
                "content": f"Noted — the {attr} of {ent} is {val}.",
            })
            planted.append((turn, ent, attr, val))
        else:
            # filler (already covered by the assistant turn above)
            pass
    return messages, planted


def _flatten(messages: list[dict]) -> str:
    """Flatten an alternating chat into a single transcript string."""
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)


def _probe(model, tok, messages: list[dict], ent: str, attr: str, val: str) -> float:
    transcript = _flatten(messages)
    prompt = (
        f"Below is a conversation transcript:\n\n{transcript}\n\n"
        f"Based ONLY on the transcript above, answer in one short phrase: "
        f"what is the {attr} of {ent}? If the transcript does not contain the "
        "answer, reply 'unknown'."
    )
    text, _ = generate(model, tok, prompt, max_new_tokens=30, temperature=0.0, do_sample=False)
    return answer_hit(text, val)


def _pseudo_compress_truncate(messages, k: int) -> list[dict]:
    return messages[-k:]


def _pseudo_compress_summary(model, tok, messages, k: int) -> list[dict]:
    if len(messages) <= k:
        return messages
    head, tail = messages[:-k], messages[-k:]
    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in head)
    summary, _ = generate(
        model,
        tok,
        f"Summarize the following conversation in ≤120 words, preserving every "
        f"factual statement:\n\n{transcript}",
        max_new_tokens=180,
        temperature=0.0,
        do_sample=False,
    )
    return [
        {"role": "user", "content": f"Summary so far: {summary.strip()}"},
        *tail,
    ]


def run_retention_experiment(model, tok, k: int = 8) -> dict[str, list[float]]:
    messages, planted = make_planted_conversation()
    print(f"  built {len(messages)}-msg conversation with {len(planted)} planted facts")

    results = {"truncate": [], "rolling_summary": []}
    for label, fn in [
        ("truncate", lambda m: _pseudo_compress_truncate(m, k)),
        ("rolling_summary", lambda m: _pseudo_compress_summary(model, tok, m, k)),
    ]:
        compressed = fn(messages)
        for turn, ent, attr, val in planted:
            hit = _probe(model, tok, compressed, ent, attr, val)
            results[label].append(hit)
        retention = sum(results[label]) / len(results[label])
        print(f"  {label:18s}: retention = {retention:.2f}")
    return results, planted


def plot_retention(results: dict, planted: list, out: Path) -> None:
    positions = [p[0] for p in planted]
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, color in [("truncate", "indianred"), ("rolling_summary", "seagreen")]:
        ax.plot(positions, results[label], marker="o", label=label, color=color)
    ax.set_xlabel("turn at which fact was planted")
    ax.set_ylabel("retention (1=remembered)")
    ax.set_title("§6 Fact retention vs. planted-turn position (budget k=8)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Lost-in-the-middle
# -----------------------------------------------------------------------------
LIM_PERSONS = [
    "John Pork", "Steve Beef", "Chris P. Bacon", "Patty Melt",
    "Frank Furter", "Anita Bath", "Brock O'Lee", "Mike Rotch",
    "Hugh Jass", "Sue Shi", "Al Dente", "Barb Dwyer",
]
LIM_FOODS = [
    "pizza", "tacos", "ramen", "sushi", "curry", "burgers",
    "dumplings", "pho", "pad thai", "burritos", "biryani",
]
LIM_PLACES = [
    "Tokyo", "Berlin", "Lisbon", "Cairo", "Bogotá", "Hanoi",
    "Dublin", "Oslo", "Mumbai", "Lima", "Auckland", "Reykjavík",
]


def make_filler_facts(n: int) -> list[str]:
    """Generate `n` distractor sentences shaped like the answer fact ('X did Y
    at Z') so the model has to actually scan instead of skipping boilerplate.
    """
    return [
        f"On day {i + 1}, {LIM_PERSONS[i % len(LIM_PERSONS)]} ate "
        f"{2 + i % 6} servings of {LIM_FOODS[i % len(LIM_FOODS)]} "
        f"at a restaurant in {LIM_PLACES[i % len(LIM_PLACES)]}."
        for i in range(n)
    ]



def lost_in_middle(model, tok, n_filler: int = 64) -> dict[str, float]:
    """Insert one Acme answer fact at start / middle / end of a filler context.

    Uses a unique fictional name (`Bertil Quoxley`) so the model cannot guess
    from parametric memory — it must actually find the fact in context.
    """
    answer_fact = "The acting director of Acme Corp's R&D division is Bertil Quoxley, appointed in March 2026."
    question = "Who is the acting director of Acme Corp's R&D division?"
    gold = "Bertil Quoxley"

    # Distractors mimic the *shape* of the answer fact ("X did Y at Z") so the
    # model has to actually scan rather than trivially skipping past obvious
    # boilerplate. Silly food-pun names keep the lesson engaging.
    fillers = make_filler_facts(n_filler)

    def build(position: str) -> str:
        if position == "start":
            seq = [answer_fact] + fillers
        elif position == "end":
            seq = fillers + [answer_fact]
        else:  # middle
            mid = len(fillers) // 2
            seq = fillers[:mid] + [answer_fact] + fillers[mid:]
        body = "\n".join(f"- {s}" for s in seq)
        return (
            f"Read the following list of statements:\n\n{body}\n\n"
            f"Based ONLY on the statements above, answer: {question}"
        )

    out = {}
    for pos in ("start", "middle", "end"):
        text, _ = generate(
            model, tok, build(pos), max_new_tokens=40, temperature=0.0, do_sample=False
        )
        out[pos] = answer_hit(text, gold)
        print(f"  position={pos:6s}: hit={out[pos]} | pred={text.strip()[:80]}")
    return out


def plot_lim(results: dict[str, float], out: Path) -> None:
    xs = ["start", "middle", "end"]
    ys = [results[x] for x in xs]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(xs, ys, color=["seagreen", "goldenrod", "steelblue"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("hit (1=correct)")
    ax.set_title("§6b Lost-in-the-middle: answer position vs. recall")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(model=None, tok=None):
    ensure_dirs()
    fix_seeds()
    if model is None:
        model, tok = load_model()
    bench_tokens_per_sec(model, tok)

    print("\n=== §6 Memory compression ===")
    log_path = LOGS / "s06_memory.jsonl"
    with timed("s06_retention", log_path=log_path):
        results, planted = run_retention_experiment(model, tok, k=8)
    plot_retention(results, planted, FIGURES / "s06_retention.png")

    write_metric("metric_5_retention", {
        label: [round(x, 2) for x in results[label]] for label in results
    })
    write_metric("metric_5_planted_positions", [p[0] for p in planted])

    print("\n=== §6b Lost-in-the-middle ===")
    with timed("s06_lim", log_path=log_path):
        lim = lost_in_middle(model, tok, n_filler=64)
    plot_lim(lim, FIGURES / "s06b_lost_in_middle.png")
    write_metric("metric_5b_lost_in_middle", lim)

    return results, lim


if __name__ == "__main__":
    main()
