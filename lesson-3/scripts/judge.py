"""Lesson-3 evaluation helpers: keyword match + 3-bucket LLM judge.

keyword_match: checks for at least one key fact substring in the answer.
judge_open: classifies the answer as GROUNDED, ABSTAIN, or CONFABULATE.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from scripts.common import llm
from data import BENCHMARK_QS

# At least one keyword from the list must appear in the answer (case-insensitive).
KEYWORD_FACTS: dict[str, list[str]] = {
    BENCHMARK_QS[0]: ["tool poisoning", "prompt injection", "permission scope"],
    BENCHMARK_QS[1]: ["1024", "invocation", "snake_case"],
    BENCHMARK_QS[2]: ["53.1", "search_document", "search_query"],
    BENCHMARK_QS[3]: ["few-shot", "bootstrap", "traces", "demonstrations"],
    BENCHMARK_QS[4]: ["rewrite", "recursion_limit", "recursion limit"],
}


def keyword_match(question: str, answer: str) -> bool:
    facts = KEYWORD_FACTS.get(question, [])
    a = answer.lower()
    return any(f.lower() in a for f in facts)


_JUDGE_TMPL = """\
Classify this answer as GROUNDED, ABSTAIN, or CONFABULATE.

GROUNDED: the answer is directly supported by the evidence and answers the question.
ABSTAIN: the answer says it does not know, refuses, or is empty.
CONFABULATE: the answer makes confident claims not supported by the evidence.

Question: {question}
Evidence: {evidence}
Answer: {answer}

Classification (one word only):"""


def judge_open(question: str, answer: str, evidence: str = "") -> str:
    """Return 'GROUNDED', 'ABSTAIN', or 'CONFABULATE'."""
    if not answer or answer.strip().lower() in ("", "i don't know.", "i don't know"):
        return "ABSTAIN"
    prompt = _JUDGE_TMPL.format(
        question=question,
        evidence=evidence[:800],
        answer=answer[:400],
    )
    out = llm([{"role": "user", "content": prompt}], max_tokens=10, temperature=0.0)
    out_up = out.upper()
    for label in ("GROUNDED", "CONFABULATE", "ABSTAIN"):
        if label in out_up:
            return label
    return "ABSTAIN"
