"""§0 smoke — three OpenAI-compatible clients against llama_cpp.server.

Confirms litellm + dspy + langchain-openai all round-trip against the same
local server. Persists the served model id to `artifacts/picked_model.txt` so
downstream scripts can construct `openai/<id>` without re-introspecting /v1/models.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import time

from scripts.common import (
    LLM_API_BASE,
    LLM_API_KEY,
    PICKED_MODEL_FILE,
    ensure_dirs,
    write_metric,
)
from scripts.llm_server import llm_server


def _stage(name: str) -> None:
    print(f"\n=== {name} ===", flush=True)


def main(model=None, tok=None) -> None:  # signature compatibility with run_all
    ensure_dirs()
    with llm_server() as model_id:
        results: dict[str, float] = {}

        _stage("litellm")
        import litellm
        t0 = time.time()
        r = litellm.completion(
            model=f"openai/{model_id}",
            api_base=LLM_API_BASE,
            api_key=LLM_API_KEY,
            messages=[{"role": "user", "content": "Reply with exactly: pong"}],
            max_tokens=8,
        )
        dt = time.time() - t0
        out = r.choices[0].message.content
        print(f"litellm OK ({dt:.2f}s): {out!r}")
        results["litellm_seconds"] = round(dt, 2)

        _stage("dspy")
        import dspy
        t0 = time.time()
        lm = dspy.LM(f"openai/{model_id}", api_base=LLM_API_BASE, api_key=LLM_API_KEY, max_tokens=32)
        dspy.configure(lm=lm)
        pred = dspy.Predict("question -> answer")(
            question="What is 2+2? Answer with just a number."
        )
        dt = time.time() - t0
        print(f"dspy OK ({dt:.2f}s): {pred.answer!r}")
        results["dspy_seconds"] = round(dt, 2)

        _stage("langchain-openai")
        from langchain_openai import ChatOpenAI
        t0 = time.time()
        chat = ChatOpenAI(
            model=model_id, base_url=LLM_API_BASE, api_key=LLM_API_KEY, max_tokens=8
        )
        resp = chat.invoke("Reply with exactly: OK")
        dt = time.time() - t0
        print(f"langchain-openai OK ({dt:.2f}s): {resp.content!r}")
        results["langchain_seconds"] = round(dt, 2)

        write_metric("metric_0_smoke_seconds", results)
        write_metric("metric_0_picked_model", model_id)
        print(f"\npicked_model -> {PICKED_MODEL_FILE}")
        print("ALL THREE CLIENTS OK")


if __name__ == "__main__":
    main()
