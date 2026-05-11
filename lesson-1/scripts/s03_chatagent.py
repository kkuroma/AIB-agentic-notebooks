"""§3 — ChatAgent: ReAct loop from scratch over the lookup tool.

Metrics:
  3   agent hit rate @ default (lookup_k=1, max_iter=8)
  3b  agent hit rate as a function of lookup_k
  3c  agent hit rate as a function of max_iterations

The `ChatAgent` class defined here is the canonical source that the notebook
will copy verbatim into one cell.
"""
from __future__ import annotations

import pickle
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from data import EVAL_QUESTIONS, FACTS  # noqa: E402
from scripts.common import (  # noqa: E402
    ARTIFACTS,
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
from scripts.s02_lookup import make_lookup  # noqa: E402


# -----------------------------------------------------------------------------
# ReAct system prompt — modular: preamble + rules + few-shots, joined by
# build_system_prompt(). Few-shots are load-bearing for gemma-3-1b. Splitting
# the prompt this way lets §5 ablations be one-liners (e.g. extra rules,
# fewshots=[]) instead of regex surgery on a string blob.
# -----------------------------------------------------------------------------
REACT_PREAMBLE = """\
You are a research assistant that answers questions about Acme Corp by
calling a `lookup` tool. You operate in a strict ReAct loop.

At each step you MUST emit one of:
  (a) A tool call in this exact format:
      Thought: <one sentence of reasoning>
      Action: lookup
      Action Input: <a short query string>
  (b) A final answer in this exact format:
      Thought: <one sentence of reasoning>
      Final Answer: <the answer to the original question>

Never emit "Observation:" yourself — the system will fill that in after your
Action. Keep each Thought to one sentence. Keep Action Input to ONE line,
3-6 words, no newlines. Chain multiple lookups if needed to combine facts."""


REACT_RULES: list[str] = [
    "Every piece of the Final Answer MUST appear in one of the Observations above. Do not guess or use outside knowledge.",
    "If the Observations do not yet contain the answer, you MUST call the tool again with a different, more specific query.",
    "Do not repeat an Action Input you have already used.",
    "Once the Observations contain the answer, emit 'Final Answer: ...' and stop.",
]


REACT_FEWSHOTS: list[dict[str, str]] = [
    {
        "label": "MULTI-HOP (typical case, requires chaining)",
        "trace": (
            "Question: Where did the CFO of Initech get her MBA?\n"
            "Thought: The question asks for an MBA school. First I need the name of Initech's CFO.\n"
            "Action: lookup\n"
            "Action Input: Initech CFO\n"
            "Observation: [1] Initech's CFO is Helena Orsini, who joined in 2017.\n"
            "Thought: I now have the CFO's name (Helena Orsini) but the Observation does NOT contain her MBA. I still need her MBA school, so I must call lookup again.\n"
            "Action: lookup\n"
            "Action Input: Helena Orsini MBA education\n"
            "Observation: [1] Helena Orsini completed her MBA at INSEAD in 2005.\n"
            "Thought: The Observations now contain her MBA school: INSEAD.\n"
            "Final Answer: INSEAD"
        ),
    },
    {
        "label": "MULTI-HOP (requires chaining)",
        "trace": (
            "Question: Which city is the head of engineering at Globex Ltd based in?\n"
            "Thought: The question asks for a city. First I need the head of engineering.\n"
            "Action: lookup\n"
            "Action Input: Globex head of engineering\n"
            "Observation: [1] Marcus Bell is the head of engineering at Globex Ltd.\n"
            "Thought: I now have the name (Marcus Bell) but no city yet. I must call lookup again.\n"
            "Action: lookup\n"
            "Action Input: Marcus Bell city location\n"
            "Observation: [1] Marcus Bell works from the Berlin office of Globex Ltd.\n"
            "Thought: The Observations give me the city: Berlin.\n"
            "Final Answer: Berlin"
        ),
    },
    {
        "label": "SINGLE-HOP (direct answer)",
        "trace": (
            "Question: What year was Widget Industries founded?\n"
            "Thought: The question asks for a year. One lookup should suffice.\n"
            "Action: lookup\n"
            "Action Input: Widget Industries founding year\n"
            "Observation: [1] Widget Industries is a hardware company founded in 1998 in Osaka.\n"
            "Thought: The Observation directly states 1998.\n"
            "Final Answer: 1998"
        ),
    },
]


def build_system_prompt(
    preamble: str = REACT_PREAMBLE,
    rules: list[str] | None = None,
    fewshots: list[dict] | None = None,
    extra_rules: list[str] | None = None,
) -> str:
    """Compose a ReAct system prompt from its parts.

    `rules` and `fewshots` default to the module-level constants when None.
    Pass `fewshots=[]` to ablate the few-shot block entirely.
    Pass `extra_rules=[...]` to append student-supplied rules to the default set.
    """
    rules = REACT_RULES if rules is None else rules
    fewshots = REACT_FEWSHOTS if fewshots is None else fewshots
    rule_block = "\n".join(f"- {r}" for r in (rules + (extra_rules or [])))
    if fewshots:
        shot_block = "\n\n".join(
            f"Example {i+1} — {s['label']}\n{'=' * 40}\n{s['trace']}"
            for i, s in enumerate(fewshots)
        )
        return f"{preamble}\n\nRULES:\n{rule_block}\n\n{shot_block}\n"
    return f"{preamble}\n\nRULES:\n{rule_block}\n"


REACT_SYSTEM_PROMPT = build_system_prompt()


# -----------------------------------------------------------------------------
# ChatAgent — the canonical implementation.
# -----------------------------------------------------------------------------
@dataclass
class ChatAgent:
    system_prompt: str
    tools: dict[str, Callable[..., Any]]
    model: Any = None
    tok: Any = None
    max_iterations: int = 8
    lookup_k: int = 1
    max_obs_chars: int = 400           # truncate observations to keep context bounded
    force_terminate_on_repeat: bool = True  # set False to demo infinite loops in §7
    generate_fn: Callable | None = None  # injection point for tests
    trajectory: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)

    # --- parsing helpers ---
    # Final Answer: capture until end-of-line (Gemma sometimes adds trailing text).
    _FINAL_RE = re.compile(r"Final Answer:\s*(.+?)(?:\n|$)")
    # Action / Action Input: each constrained to a single line.
    _ACTION_RE = re.compile(
        r"Action:\s*(\w+)\s*\n\s*Action Input:\s*([^\n]+)"
    )

    def _strip_model_artifacts(self, text: str) -> str:
        # Cut off anything from the first hallucinated "Observation" line onward.
        for marker in ("\nObservation:", "\nObservation", "Observation:"):
            i = text.find(marker)
            if i != -1:
                text = text[:i]
        return text.rstrip()

    def _is_final_answer(self, text: str) -> str | None:
        m = self._FINAL_RE.search(text)
        return m.group(1).strip() if m else None

    def _parse_action(self, text: str) -> tuple[str, str] | None:
        m = self._ACTION_RE.search(text)
        if not m:
            return None
        return m.group(1).strip(), m.group(2).strip()

    def _execute_tool(self, name: str, tool_input: str) -> str:
        if name not in self.tools:
            return f"Error: unknown tool {name!r}."
        results = self.tools[name](tool_input, k=self.lookup_k)
        formatted = " | ".join(
            f"[{i + 1}] {fact}" for i, (_score, fact) in enumerate(results)
        )
        if len(formatted) > self.max_obs_chars:
            formatted = formatted[: self.max_obs_chars] + "…"
        return formatted

    def _call_llm(self, messages: list[dict]) -> tuple[str, int]:
        import time as _time
        import torch as _torch
        gen = self.generate_fn or generate
        if _torch.cuda.is_available():
            _torch.cuda.synchronize()
        t0 = _time.perf_counter()
        text, n = gen(
            self.model,
            self.tok,
            messages,
            max_new_tokens=200,
            temperature=0.0,
            do_sample=False,
            stop_strings=["Observation:", "\nObservation"],
        )
        if _torch.cuda.is_available():
            _torch.cuda.synchronize()
        dt = _time.perf_counter() - t0
        self._last_call_stats = (n, dt, n / dt if dt > 0 else 0.0)
        return text, n

    def generate(self, user_input: str, log_per_call: bool = False) -> str:
        self.trajectory = [{"step": 0, "kind": "user_q", "content": user_input}]
        self._original_question = user_input
        self._recent_action_inputs: list[str] = []
        self.messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Question: {user_input}"},
        ]
        for step in range(1, self.max_iterations + 1):
            text, _n = self._call_llm(self.messages)
            text = self._strip_model_artifacts(text)
            if log_per_call:
                n, dt, tps = self._last_call_stats
                print(f"       step {step}: {n} tok in {dt:.2f}s → {tps:.1f} tok/s")
            text = text.split("Observation:")[0].rstrip()
            self.messages.append({"role": "assistant", "content": text})

            final = self._is_final_answer(text)
            if final is not None:
                self.trajectory.append(
                    {"step": step, "kind": "thought", "content": text}
                )
                self.trajectory.append(
                    {"step": step, "kind": "final", "content": final}
                )
                return final

            parsed = self._parse_action(text)
            if parsed is None:
                self.trajectory.append(
                    {"step": step, "kind": "thought", "content": text}
                )
                self.trajectory.append(
                    {"step": step, "kind": "final", "content": "(parse error)"}
                )
                return "(parse error)"

            tool, tool_input = parsed
            self.trajectory.append(
                {"step": step, "kind": "thought", "content": text}
            )
            self.trajectory.append(
                {
                    "step": step,
                    "kind": "action",
                    "content": f"{tool}({tool_input!r})",
                    "tool": tool,
                    "tool_input": tool_input,
                }
            )
            obs = self._execute_tool(tool, tool_input)
            self.trajectory.append(
                {"step": step, "kind": "observation", "content": obs}
            )
            # Detect stalls: same action input twice in a row → force-commit.
            self._recent_action_inputs.append(tool_input)
            if (
                self.force_terminate_on_repeat
                and len(self._recent_action_inputs) >= 2
                and self._recent_action_inputs[-1] == self._recent_action_inputs[-2]
            ):
                forced = self._force_final_answer()
                self.trajectory.append(
                    {"step": step, "kind": "final", "content": forced, "forced": True}
                )
                return forced
            reminder = f"\n(Remember, the original Question is: {self._original_question})"
            self.messages.append(
                {"role": "user", "content": f"Observation: {obs}{reminder}"}
            )

        self.trajectory.append(
            {"step": self.max_iterations, "kind": "final", "content": "(max iterations exceeded)"}
        )
        return "(max iterations exceeded)"

    def _force_final_answer(self) -> str:
        """Ask the LLM to emit only the Final Answer given the current trace."""
        observations = [
            t["content"] for t in self.trajectory if t["kind"] == "observation"
        ]
        obs_block = "\n".join(f"- {o}" for o in observations) or "(none)"
        force_prompt = (
            f"Original question: {self._original_question}\n\n"
            f"Observations collected so far:\n{obs_block}\n\n"
            "Based ONLY on the observations above, output a single line in "
            "the exact format:\n  Final Answer: <your answer>\n"
            "Do not call any tool. Do not add commentary."
        )
        gen = self.generate_fn or generate
        text, _ = gen(
            self.model,
            self.tok,
            force_prompt,
            max_new_tokens=60,
            temperature=0.0,
            do_sample=False,
        )
        final = self._is_final_answer(text)
        return final if final is not None else text.strip()

    def compress_memory(self, strategy: str = "none", k: int = 6) -> None:
        """Compress self.messages in place. Implemented in §6."""
        if strategy == "none":
            return
        if strategy == "truncate":
            # Always keep the system turn; drop oldest user/assistant beyond k.
            head = [m for m in self.messages if m["role"] == "system"]
            tail = [m for m in self.messages if m["role"] != "system"][-k:]
            self.messages = head + tail
            return
        if strategy == "rolling_summary":
            if self.generate_fn is None and (self.model is None or self.tok is None):
                return
            head = [m for m in self.messages if m["role"] == "system"]
            body = [m for m in self.messages if m["role"] != "system"]
            if len(body) <= k:
                return
            to_summarize, to_keep = body[:-k], body[-k:]
            transcript = "\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in to_summarize
            )
            gen = self.generate_fn or generate
            summary, _ = gen(
                self.model,
                self.tok,
                f"Summarize the following conversation in ≤120 words, preserving "
                f"all factual claims:\n\n{transcript}",
                max_new_tokens=180,
                temperature=0.1,
            )
            self.messages = head + [
                {"role": "user", "content": f"Summary so far: {summary.strip()}"}
            ] + to_keep


# -----------------------------------------------------------------------------
# Eval harness.
# -----------------------------------------------------------------------------
def pretty_print_trajectory(traj: list[dict]) -> None:
    for t in traj:
        k = t["kind"]
        c = t["content"]
        if k == "user_q":
            print(f"    [Q]  {c}")
        elif k == "thought":
            first_line = c.splitlines()[0] if c else ""
            print(f"    [T]  {first_line[:180]}")
        elif k == "action":
            print(f"    [A]  {c}")
        elif k == "observation":
            print(f"    [O]  {c[:180]}")
        elif k == "final":
            print(f"    [F]  {c}")


def run_eval(agent: ChatAgent, verbose: bool = False) -> tuple[float, list[dict]]:
    hits = 0
    records = []
    for i, ex in enumerate(EVAL_QUESTIONS):
        pred = agent.generate(ex["q"])
        hit = answer_hit(pred, ex["gold"])
        hits += int(hit)
        records.append(
            {"q": ex["q"], "gold": ex["gold"], "pred": pred, "hit": hit,
             "trajectory": list(agent.trajectory)}
        )
        status = "HIT " if hit else "MISS"
        print(f"  [{i+1:2d}/{len(EVAL_QUESTIONS)}] {status} | "
              f"gold={ex['gold']!r} | pred={pred[:80]!r}")
        if verbose and not hit:
            pretty_print_trajectory(agent.trajectory)
    return hits / len(EVAL_QUESTIONS), records


def plot_k_sweep(by_k: dict[int, float], by_k_tokens: dict[int, float], out: Path) -> None:
    ks = sorted(by_k)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, [by_k[k] for k in ks], marker="o", color="seagreen", label="agent hit rate")
    ax.set_xlabel("lookup_k")
    ax.set_ylabel("hit rate")
    ax.set_ylim(-0.02, 1.02)
    ax2 = ax.twinx()
    ax2.plot(ks, [by_k_tokens[k] for k in ks], marker="s", color="gray",
             linestyle="--", label="avg tokens / question")
    ax2.set_ylabel("avg tokens / question")
    ax.set_title("§3b Agent hit rate vs. lookup_k")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_iter_sweep(by_iter: dict[int, float], out: Path) -> None:
    xs = sorted(by_iter)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, [by_iter[x] for x in xs], marker="o", color="indianred")
    ax.set_xlabel("max_iterations")
    ax.set_ylabel("agent hit rate")
    ax.set_title("§3c Agent hit rate vs. max_iterations")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(model=None, tok=None):
    ensure_dirs()
    fix_seeds()
    if model is None:
        model, tok = load_model()
    bench_tokens_per_sec(model, tok)

    print("\n=== §3 ChatAgent eval ===")
    lookup = make_lookup(FACTS)
    tools = {"lookup": lookup}

    # --- default run ---
    agent = ChatAgent(
        system_prompt=REACT_SYSTEM_PROMPT,
        tools=tools,
        model=model,
        tok=tok,
        lookup_k=1,
        max_iterations=8,
    )
    print("\n-- default: lookup_k=1, max_iter=8 --")
    log_path = LOGS / "s03_chatagent.jsonl"
    with timed("s03_agent_eval_default", log_path=log_path):
        hit_rate, records = run_eval(agent, verbose=False)
    print(f"Agent hit rate (default): {hit_rate:.2f}")
    write_metric("metric_3_agent_hit_rate", hit_rate)

    # pickle trajectories for s04
    success = next((r for r in records if r["hit"]), None)
    failure = next((r for r in records if not r["hit"]), None)
    with open(ARTIFACTS / "trajectories.pkl", "wb") as f:
        pickle.dump({"success": success, "failure": failure, "all": records}, f)

    # --- lookup_k sweep ---
    print("\n-- sweep lookup_k ∈ {1,3} --")
    by_k: dict[int, float] = {}
    by_k_tokens: dict[int, float] = {}
    for k in [1, 3]:
        agent.lookup_k = k
        with timed(f"s03_sweep_k={k}", log_path=log_path):
            hr, recs = run_eval(agent)
        by_k[k] = hr
        total_chars = sum(sum(len(t["content"]) for t in r["trajectory"]) for r in recs)
        by_k_tokens[k] = total_chars / len(recs) / 4  # rough chars-to-tokens
        print(f"  k={k}: hit_rate={hr:.2f}, avg_traj_chars={total_chars/len(recs):.0f}")
    plot_k_sweep(by_k, by_k_tokens, FIGURES / "s03b_hit_rate_vs_k.png")
    write_metric("metric_3b_agent_hit_rate_by_k", by_k)

    # --- max_iterations sweep ---
    print("\n-- sweep max_iterations ∈ {1,3,6} --")
    agent.lookup_k = 1
    by_iter: dict[int, float] = {}
    for it in [1, 3, 6]:
        agent.max_iterations = it
        with timed(f"s03_sweep_iter={it}", log_path=log_path):
            hr, _ = run_eval(agent)
        by_iter[it] = hr
        print(f"  max_iter={it}: hit_rate={hr:.2f}")
    plot_iter_sweep(by_iter, FIGURES / "s03c_hit_rate_vs_max_iter.png")
    write_metric("metric_3c_agent_hit_rate_by_max_iter", by_iter)

    baseline = 0.0  # from s01
    assert hit_rate > baseline + 0.1, (
        f"Agent hit rate {hit_rate:.2f} not above baseline + 0.1; ReAct loop likely broken."
    )
    return hit_rate


if __name__ == "__main__":
    main()
