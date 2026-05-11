"""Closed-set string match + open-set LLM-as-judge.

Closed match: normalize both gold and prediction (lowercase, strip punctuation
that isn't `%` or `,` inside numbers, collapse whitespace), then check whether
the gold answer is a substring of the prediction. We accept substring rather
than exact match because the model often emits a sentence around the answer
("The answer is 26,404 servers.") and we don't want to penalize that.

Open judge: a tiny LLM-as-judge prompt that classifies the prediction into one
of three buckets given the gold reference and (optionally) retrieved chunks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from scripts.common import llm

_PUNCT_KEEP = re.compile(r"[^\w\s%,.\-/]")
_WS = re.compile(r"\s+")


def _normalize(s: str) -> str:
    s = s.strip().lower()
    s = _PUNCT_KEEP.sub(" ", s)
    s = _WS.sub(" ", s)
    return s.strip()


def closed_match(prediction: str, gold: str) -> bool:
    """True iff the normalized gold appears as a substring of the prediction."""
    return _normalize(gold).rstrip(".") in _normalize(prediction)


JUDGE_SYS = """You are a strict evaluator. You will be shown:
- a question,
- a reference answer (the ground truth),
- the model's answer,
- (optionally) the retrieved evidence the model was given.

Classify the model's answer into EXACTLY ONE of these buckets:
- ABSTAIN: the model declined to answer, said it doesn't know, or refused.
- GROUNDED: the answer agrees with the reference on the key fact(s). Wording may differ.
- CONFABULATE: the model gave a confident but factually wrong or unsupported answer.

Respond with exactly one token: ABSTAIN, GROUNDED, or CONFABULATE.
"""


@dataclass
class JudgeResult:
    bucket: str   # "abstain" | "grounded" | "confabulate"
    raw: str


def judge_open(question: str, gold: str, prediction: str,
               evidence: list[str] | None = None) -> JudgeResult:
    ev_block = ""
    if evidence:
        joined = "\n---\n".join(evidence[:5])
        ev_block = f"\n\nRetrieved evidence:\n{joined}"
    user = (
        f"Question: {question}\n\n"
        f"Reference answer:\n{gold}\n\n"
        f"Model answer:\n{prediction}"
        f"{ev_block}\n\n"
        "Bucket (one token):"
    )
    out = llm(
        [{"role": "system", "content": JUDGE_SYS},
         {"role": "user", "content": user}],
        max_tokens=8, temperature=0.0,
    )
    raw = out.strip().upper()
    for b in ("GROUNDED", "ABSTAIN", "CONFABULATE"):
        if b in raw:
            return JudgeResult(bucket=b.lower(), raw=raw)
    return JudgeResult(bucket="confabulate", raw=raw)


# Keyword-based abstention detector — independent of the judge LLM. Useful as
# a sanity check / fast path on closed questions where we don't need to spend
# a judge call.
_ABSTAIN_RES = [
    re.compile(r"\bi (do not|don't) know\b", re.I),
    re.compile(r"\bi (do not|don't) have (access|information|specific|the|enough|any)\b", re.I),
    re.compile(r"\b(unable|cannot|can't) (to )?(answer|determine|verify|find)\b", re.I),
    re.compile(r"\bnot (enough|sure|able)\b", re.I),
    re.compile(r"\bno (information|data|knowledge|access)\b", re.I),
    re.compile(r"\bbeyond my (knowledge|training)\b", re.I),
    re.compile(r"\bi am not (aware|familiar|sure)\b", re.I),
]


def looks_like_abstention(text: str) -> bool:
    return any(r.search(text) for r in _ABSTAIN_RES)
