"""§5 DSPy-compiled corrective-RAG (rewrite + grader together).

Architecture:
- `Grader(question, evidence) -> verdict`         (SUFFICIENT / INSUFFICIENT)
- `Rewriter(question, prev_query) -> new_query`
- `CorrectiveRAG`: dspy.Module orchestrating retrieve -> grade -> (rewrite -> retrieve)*
  -> generate. Same shape as §4's LangGraph, but every prompt is a DSPy
  Predict so BootstrapFewShotWithRandomSearch can compile both signatures
  jointly.

Train set = closed questions (deterministic match metric).
Test set  = open questions (LLM-as-judge bucket metric).
Headline metric on train: composite (closed_match AND cycles<=2).

Saves the compiled program to `artifacts/compiled/search.json` for
reproducibility and later re-loading.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import json

import dspy

from scripts.common import (
    BASELINES,
    COMPILED,
    LESSON_DIR,
    LLM_API_BASE,
    LLM_API_KEY,
    LOGS,
    ensure_dirs,
    picked_model_id,
    timed,
    write_metric,
)
from scripts.judge import closed_match, judge_open
from scripts.llm_server import llm_server
from scripts.rag_store import RAGStore
from data import CLOSED, OPEN

RAG_DB_PATH = str(LESSON_DIR / "rag_store")
K = 5
MAX_CYCLES = 3
GROUNDED_CYCLE_BUDGET = 2     # composite metric: closed_match AND cycles <= this


class Grader(dspy.Signature):
    """Decide whether the supplied evidence is sufficient to answer the question.
    Reply with exactly one word: SUFFICIENT or INSUFFICIENT."""
    question: str = dspy.InputField()
    evidence: str = dspy.InputField(desc="numbered passages retrieved from a corpus")
    verdict: str = dspy.OutputField(desc="SUFFICIENT or INSUFFICIENT")


class Rewriter(dspy.Signature):
    """Rewrite a question to retrieve more relevant passages from a document
    corpus. Make it more specific, expand acronyms, prefer keywords likely to
    appear verbatim. Output only the rewritten query."""
    question: str = dspy.InputField()
    prev_query: str = dspy.InputField(desc="the previous query that retrieved insufficient evidence")
    new_query: str = dspy.OutputField()


class Answerer(dspy.Signature):
    """Answer the question using ONLY the supplied evidence. If the evidence
    does not contain the answer, reply exactly: I don't know."""
    question: str = dspy.InputField()
    evidence: str = dspy.InputField()
    answer: str = dspy.OutputField()


def _build_store() -> RAGStore:
    return RAGStore.load(RAG_DB_PATH)


class CorrectiveRAG(dspy.Module):
    def __init__(self, store: RAGStore, k: int = K, max_cycles: int = MAX_CYCLES):
        super().__init__()
        self.store = store
        self.k = k
        self.max_cycles = max_cycles
        self.grade = dspy.Predict(Grader)
        self.rewrite = dspy.Predict(Rewriter)
        self.answer = dspy.Predict(Answerer)

    def _format(self, hits: list[dict]) -> str:
        return "\n".join(
            f"[{i+1}] ({h['doc']} p{h['page']}) {h['text']}"
            for i, h in enumerate(hits)
        )

    def forward(self, question: str) -> dspy.Prediction:
        query = question
        cycles = 0
        hits = self.store.query_hybrid(query, k=self.k, alpha=0.5)
        while True:
            ev = self._format(hits)
            grade = self.grade(question=question, evidence=ev)
            verdict = (grade.verdict or "").strip().upper()
            sufficient = "SUFFICIENT" in verdict and "INSUFFICIENT" not in verdict
            if sufficient or cycles >= self.max_cycles:
                break
            rw = self.rewrite(question=question, prev_query=query)
            query = (rw.new_query or "").strip().splitlines()[0].strip('"') or question
            cycles += 1
            hits = self.store.query_hybrid(query, k=self.k, alpha=0.5)
        ans = self.answer(question=question, evidence=self._format(hits))
        return dspy.Prediction(answer=ans.answer, cycles=cycles,
                               hit_ids=[h["id"] for h in hits])


def closed_metric(example, pred, trace=None) -> bool:
    """Composite reward: prediction matches gold AND cycles within budget."""
    if not closed_match(getattr(pred, "answer", ""), example.gold):
        return False
    return getattr(pred, "cycles", MAX_CYCLES) <= GROUNDED_CYCLE_BUDGET


def _eval_program(program, train_examples, test_examples) -> dict:
    closed_recs, open_recs, cycles_grounded = [], [], []
    for ex in train_examples:
        pred = program(question=ex.question)
        match = closed_match(pred.answer, ex.gold)
        closed_recs.append({"n": ex.n, "kind": "closed", "question": ex.question,
                            "gold": ex.gold, "prediction": pred.answer,
                            "match": match, "cycles": pred.cycles})
        if match:
            cycles_grounded.append(pred.cycles)
    for ex in test_examples:
        pred = program(question=ex.question)
        jr = judge_open(ex.question, ex.gold, pred.answer)
        open_recs.append({"n": ex.n, "kind": "open", "question": ex.question,
                          "gold": ex.gold, "prediction": pred.answer,
                          "bucket": jr.bucket, "cycles": pred.cycles})
        if jr.bucket == "grounded":
            cycles_grounded.append(pred.cycles)

    n_c = len(closed_recs); n_o = len(open_recs)
    closed_rate = sum(r["match"] for r in closed_recs) / max(n_c, 1)
    buckets = {"abstain": 0, "grounded": 0, "confabulate": 0}
    for r in open_recs:
        buckets[r["bucket"]] = buckets.get(r["bucket"], 0) + 1
    open_dist = {k: round(v / max(n_o, 1), 3) for k, v in buckets.items()}
    mean_cycles = (sum(cycles_grounded) / len(cycles_grounded)) if cycles_grounded else None
    return {
        "closed_match": round(closed_rate, 3),
        "open_buckets": open_dist,
        "mean_cycles_grounded": round(mean_cycles, 3) if mean_cycles is not None else None,
        "closed_records": closed_recs,
        "open_records": open_recs,
    }


def main(model=None, tok=None) -> None:
    ensure_dirs()
    out_path = BASELINES / "dspy_search.jsonl"
    out_path.unlink(missing_ok=True)

    with llm_server():
        lm = dspy.LM(f"openai/{picked_model_id()}",
                     api_base=LLM_API_BASE, api_key=LLM_API_KEY,
                     max_tokens=320, temperature=0.0)
        dspy.configure(lm=lm)

        store = _build_store()
        program = CorrectiveRAG(store)

        train = [dspy.Example(question=q.question, gold=q.answer, n=q.n)
                 .with_inputs("question") for q in CLOSED]
        test = [dspy.Example(question=q.question, gold=q.answer, n=q.n)
                .with_inputs("question") for q in OPEN]

        with timed("s05_pre_eval", LOGS / "timings.jsonl"):
            pre = _eval_program(program, train, test)
        print(f"  PRE  closed={pre['closed_match']} open={pre['open_buckets']} "
              f"mean_cycles={pre['mean_cycles_grounded']}")

        from dspy.teleprompt import BootstrapFewShotWithRandomSearch
        teleprompter = BootstrapFewShotWithRandomSearch(
            metric=closed_metric,
            num_candidate_programs=4,
            max_bootstrapped_demos=2,
            max_labeled_demos=2,
            num_threads=1,
        )

        with timed("s05_compile", LOGS / "timings.jsonl"):
            compiled = teleprompter.compile(program, trainset=train)

        compiled_path = COMPILED / "search.json"
        try:
            compiled.save(str(compiled_path))
        except Exception as e:  # noqa: BLE001
            print(f"  !! save failed: {e}")

        with timed("s05_post_eval", LOGS / "timings.jsonl"):
            post = _eval_program(compiled, train, test)
        print(f"  POST closed={post['closed_match']} open={post['open_buckets']} "
              f"mean_cycles={post['mean_cycles_grounded']}")

    with open(out_path, "w") as f:
        for r in (pre["closed_records"] + pre["open_records"]):
            r["phase"] = "pre"; f.write(json.dumps(r) + "\n")
        for r in (post["closed_records"] + post["open_records"]):
            r["phase"] = "post"; f.write(json.dumps(r) + "\n")

    write_metric("metric_5_pre_closed", pre["closed_match"])
    write_metric("metric_5_pre_open", pre["open_buckets"])
    write_metric("metric_5_pre_mean_cycles", pre["mean_cycles_grounded"])
    write_metric("metric_5_post_closed", post["closed_match"])
    write_metric("metric_5_post_open", post["open_buckets"])
    write_metric("metric_5_post_mean_cycles", post["mean_cycles_grounded"])


if __name__ == "__main__":
    main()
