"""Shared helpers for lesson-1 scripts: model load, generate, timing, metrics.

Everything in this module is script-side infra. The notebook will inline a
smaller version (load_model + generate) in its Section 0.
"""
from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
LESSON_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS = LESSON_DIR / "artifacts"
FIGURES = ARTIFACTS / "figures"
LOGS = ARTIFACTS / "logs"
METRICS_JSON = ARTIFACTS / "metrics.json"
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "gemma-3-1b-it"


def ensure_dirs() -> None:
    for p in (ARTIFACTS, FIGURES, LOGS):
        p.mkdir(parents=True, exist_ok=True)


def fix_seeds(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(model_path: str | os.PathLike = DEFAULT_MODEL_PATH):
    """Load gemma-3-1b-it in bf16 on CUDA. Prints device and VRAM."""
    model_path = str(model_path)
    print(f"[common] loading model from {model_path}")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    vram = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[common] device={device} dtype={dtype} vram={vram:.2f}GB")
    return model, tok


@torch.inference_mode()
def generate(
    model,
    tok,
    prompt_or_messages: str | list[dict],
    max_new_tokens: int = 512,
    temperature: float = 0.3,
    do_sample: bool = True,
    stop_strings: list[str] | None = None,
) -> tuple[str, int]:
    """Run one generation. Returns (decoded_new_text, n_new_tokens).

    Accepts either a raw prompt string or a chat `messages` list.
    """
    if isinstance(prompt_or_messages, str):
        messages = [{"role": "user", "content": prompt_or_messages}]
    else:
        messages = prompt_or_messages

    input_text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tok(input_text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
    )
    if do_sample:
        gen_kwargs["temperature"] = temperature
    if stop_strings is not None:
        gen_kwargs["stop_strings"] = stop_strings
        gen_kwargs["tokenizer"] = tok

    out = model.generate(**inputs, **gen_kwargs)
    new_tokens = out[0, input_len:]
    text = tok.decode(new_tokens, skip_special_tokens=True)
    return text, int(new_tokens.shape[0])


@contextmanager
def timed(label: str, log_path: Path | None = None):
    """Context manager that prints and optionally logs wall time.

    Usage:
        with timed("baseline-eval") as t:
            ...
            t["tokens"] = 1234  # optional; triggers tok/s calc
    """
    rec: dict[str, Any] = {"step": label, "tokens": None}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        yield rec
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        rec["seconds"] = round(elapsed, 3)
        if rec.get("tokens") is not None:
            rec["tok_per_sec"] = round(rec["tokens"] / elapsed, 1)
        print(f"[time] {label}: {elapsed:.2f}s" + (
            f" | {rec['tokens']} tok | {rec['tok_per_sec']:.1f} tok/s"
            if rec.get("tok_per_sec") is not None else ""
        ))
        if log_path is not None:
            ensure_dirs()
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")


def bench_tokens_per_sec(model, tok, n_new: int = 128) -> float:
    """Warmup + timed single generation. Returns tok/s."""
    prompt = (
        "Write a detailed explanation of how a bicycle works, covering the frame, "
        "wheels, drivetrain, and steering. Be thorough."
    )
    # warmup
    generate(model, tok, prompt, max_new_tokens=8, do_sample=False)
    with timed("bench") as t:
        _, n = generate(model, tok, prompt, max_new_tokens=n_new, do_sample=False)
        t["tokens"] = n
    return t.get("tok_per_sec", 0.0)


def write_metric(key: str, value: Any) -> None:
    ensure_dirs()
    data: dict[str, Any] = {}
    if METRICS_JSON.exists():
        data = json.loads(METRICS_JSON.read_text())
    data[key] = value
    METRICS_JSON.write_text(json.dumps(data, indent=2, default=str))
    print(f"[metric] {key} = {value}")


def load_metrics() -> dict[str, Any]:
    if not METRICS_JSON.exists():
        return {}
    return json.loads(METRICS_JSON.read_text())


if __name__ == "__main__":
    # Smoke test: load model, bench tok/s.
    ensure_dirs()
    fix_seeds()
    m, t = load_model()
    tps = bench_tokens_per_sec(m, t)
    print(f"tok/s = {tps:.1f}")
    write_metric("smoke_tok_per_sec", tps)
