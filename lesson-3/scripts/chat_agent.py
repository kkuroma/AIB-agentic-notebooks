"""Lesson-3 ChatAgent — standalone litellm ReAct loop over a ToolRegistry.

Usage:
    registry = ToolRegistry()
    # ... register tools ...
    agent = ChatAgent(registry)
    answer, trajectory = agent.run("What are MCP security risks in 2025?")

loop_prevention=True (default): query_store calls with a previously-seen query
    return "[Loop terminated: query seen before]" without hitting the real tool.

use_examples parameter on run():
    False → weak prompt (no worked examples, shorter context)
    True  → strong prompt (2 worked examples showing full Thought/Action chain)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json
import re

from scripts.common import llm
from scripts.tool_registry import ToolRegistry

_ACTION_RE = re.compile(
    r"Action:\s*(\w+)\s*\nAction Input:\s*(\{.*?\})", re.DOTALL
)
_FINAL_RE = re.compile(r"Final Answer:\s*(.+?)(?:\n|$)", re.DOTALL)
# Some models write "Action: Final Answer\nAction Input: ..." instead of "Final Answer: ..."
_ACTION_FINAL_RE = re.compile(
    r"Action:\s*Final\s*Answer\s*\nAction Input:\s*(.*?)(?:\n|$)", re.DOTALL
)

_WEAK_HEADER = """\
You are a research agent. Use the available tools to answer questions.

Available tools:
{tool_block}

Format each step as:
Thought: <one sentence reasoning>
Action: <tool_name>
Action Input: <JSON dict>

After seeing the Observation, continue with the next Thought/Action pair.
When you have enough information, write:
Final Answer: <concise answer>
"""

_STRONG_HEADER = """\
You are a research agent. Use the available tools to answer questions.

Available tools:
{tool_block}

Format each step as:
Thought: <one sentence reasoning>
Action: <tool_name>
Action Input: <JSON dict>

After seeing the Observation, continue with the next Thought/Action pair.
When you have enough information, write:
Final Answer: <concise answer>

--- Example 1 ---
Question: What score does nomic-embed-text-v1.5 achieve on BEIR, and what prefix must be used?
Thought: I should search for benchmark results for this embedding model.
Action: web_search
Action Input: {{"query": "nomic embed text v1.5 benchmark results"}}
Observation: nomic-embed-text-v1.5 achieves 53.1 NDCG@10 on BEIR. The search_document: and search_query: prefix convention is required.
Thought: I found the answer. Let me store it for future reference.
Action: summary_and_store
Action Input: {{"text": "nomic-embed-text-v1.5 achieves 53.1 NDCG@10 on BEIR. Prefix search_document: / search_query: required.", "source": "web_search"}}
Observation: Stored. Summary: nomic-embed-text-v1.5 scores 53.1 NDCG@10 on BEIR and requires prefix convention.
Final Answer: 53.1 NDCG@10 on BEIR. The search_document: and search_query: prefixes must be used.

--- Example 2 ---
Question: How does DSPy BootstrapFewShot improve a program's prompts?
Thought: I should search for DSPy BootstrapFewShot to understand the mechanism.
Action: web_search
Action Input: {{"query": "DSPy BootstrapFewShot few-shot mining"}}
Observation: DSPy BootstrapFewShot collects successful execution traces and injects them as few-shot demonstrations. It does not rewrite instruction text.
Final Answer: BootstrapFewShot mines successful execution traces and injects them as few-shot examples in the prompt — it does not rewrite the instruction text itself.
---
"""


class ChatAgent:
    def __init__(
        self,
        registry: ToolRegistry,
        max_iter: int = 8,
        max_obs_chars: int = 600,
        loop_prevention: bool = True,
    ) -> None:
        self.registry = registry
        self.max_iter = max_iter
        self.max_obs_chars = max_obs_chars
        self.loop_prevention = loop_prevention
        self.trajectory: list[dict] = []
        self._visited_queries: set[str] = set()

    def _build_tool_block(self) -> str:
        lines = []
        for t in self.registry.get_schemas():
            props = list(t["parameters"].get("properties", {}).keys())
            lines.append(f"  {t['name']}({', '.join(props)}) — {t['description']}")
        return "\n".join(lines)

    def _sys_prompt(self, use_examples: bool) -> str:
        tool_block = self._build_tool_block()
        template = _STRONG_HEADER if use_examples else _WEAK_HEADER
        return template.format(tool_block=tool_block)

    def _call_tool(self, name: str, args: dict) -> str:
        if self.loop_prevention and name == "query_store":
            query_key = args.get("query", "")
            if query_key in self._visited_queries:
                return "[Loop terminated: query seen before]"
            self._visited_queries.add(query_key)
        return self.registry.call(name, args)

    def run(self, question: str, use_examples: bool = True) -> tuple[str, list[dict]]:
        self.trajectory = [{"step": 0, "kind": "user_q", "content": question}]
        self._visited_queries = set()

        messages = [
            {"role": "system", "content": self._sys_prompt(use_examples)},
            {"role": "user",   "content": question},
        ]

        for step in range(1, self.max_iter + 1):
            out = llm(
                messages,
                max_tokens=400,
                temperature=0.0,
                stop=["Observation:", "\nObservation"],
            )
            self.trajectory.append({"step": step, "kind": "assistant", "content": out})

            m = _FINAL_RE.search(out)
            if m:
                return m.group(1).strip(), self.trajectory

            # Handle "Action: Final Answer\nAction Input: <answer>" variant
            maf = _ACTION_FINAL_RE.search(out)
            if maf:
                candidate = maf.group(1).strip().strip('"').strip("'")
                if candidate and candidate.lower() not in ("null", "none", "{}"):
                    return candidate, self.trajectory
                # null action input — prompt once more for a direct answer
                extraction = llm(
                    messages + [
                        {"role": "assistant", "content": out},
                        {"role": "user", "content": "Please state your Final Answer directly:"},
                    ],
                    max_tokens=150, temperature=0.0,
                )
                em2 = _FINAL_RE.search(extraction)
                return (em2.group(1).strip() if em2 else extraction.strip()), self.trajectory

            ma = _ACTION_RE.search(out)
            # "Action: Final Answer" is a terminal, not a real tool call
            if ma and ma.group(1).strip().lower() in ("final", "finalanswer", "final_answer"):
                ma = None
            if not ma:
                # No action found — treat the output as the final answer
                return out.strip(), self.trajectory

            tool_name = ma.group(1).strip()
            try:
                args = json.loads(ma.group(2))
            except Exception:
                args = {}

            obs = self._call_tool(tool_name, args)
            if len(obs) > self.max_obs_chars:
                obs = obs[:self.max_obs_chars] + "…"

            self.trajectory.append({"step": step, "kind": "observation", "content": obs})
            messages += [
                {"role": "assistant", "content": out},
                {"role": "user",      "content": f"Observation: {obs}"},
            ]

        # MAX_ITER reached — one extraction attempt
        extraction = llm(
            messages + [{"role": "user", "content": "Based on the observations above, give a concise Final Answer:"}],
            max_tokens=100,
            temperature=0.0,
        )
        m = _FINAL_RE.search(extraction)
        answer = m.group(1).strip() if m else extraction.strip() or "I don't know."
        return answer, self.trajectory
