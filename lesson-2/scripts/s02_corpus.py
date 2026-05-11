"""§2 corpus — parse PDFs, chunk, embed, build RAG indices.

Produces a persisted LanceDB at `lesson-2/rag_store/` with two tables:
- `chunks`: text-embedded chunks for vanilla / hybrid retrieval.
- `summaries`: per-chunk LLM-written summaries, embedded for the
  summary-indexed retrieval path. The §6 DSPy run will swap in a compiled
  prompt and rebuild this table.

Persists chunk metadata to `artifacts/corpus.jsonl` so downstream scripts can
re-load without re-parsing PDFs.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import json

from scripts.common import (
    ARTIFACTS,
    LESSON_DIR,
    LOGS,
    ensure_dirs,
    llm,
    timed,
    write_metric,
)
from scripts.llm_server import llm_server
from scripts.rag_store import RAGStore
from data import MCP_PDFS

CHUNK_CHARS = 500
CHUNK_OVERLAP = 50
RAG_DB_PATH = str(LESSON_DIR / "rag_store")
CORPUS_JSONL = ARTIFACTS / "corpus.jsonl"


def _read_pdf(path) -> list[tuple[int, str]]:
    """Returns list of (page_number, text). Empty pages preserved as ('', n)."""
    from pypdf import PdfReader
    pages = []
    reader = PdfReader(str(path))
    for i, page in enumerate(reader.pages):
        try:
            txt = page.extract_text() or ""
        except Exception as e:  # noqa: BLE001
            print(f"  !! pypdf failed on {path.name} p{i}: {e}")
            txt = ""
        pages.append((i, txt))
    return pages


def _chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = " ".join(text.split())  # collapse whitespace
    if len(text) <= size:
        return [text] if text else []
    step = size - overlap
    out = []
    for start in range(0, len(text), step):
        out.append(text[start:start + size])
        if start + size >= len(text):
            break
    return out


def build_chunks() -> list[dict]:
    chunks: list[dict] = []
    for pdf in MCP_PDFS:
        if not pdf.exists():
            print(f"  !! missing: {pdf}")
            continue
        pages = _read_pdf(pdf)
        n_pages = len(pages)
        n_empty = sum(1 for _, t in pages if not t.strip())
        print(f"  [{pdf.name}] {n_pages} pages ({n_empty} empty)")
        for page_n, page_text in pages:
            for j, c in enumerate(_chunk_text(page_text)):
                if not c.strip():
                    continue
                chunks.append({
                    "id": f"{pdf.stem}::p{page_n}::c{j}",
                    "doc": pdf.stem,
                    "page": page_n,
                    "text": c,
                })
    return chunks


SUMMARY_SYS = (
    "You write a single-sentence summary of a passage so it can be retrieved "
    "later by semantic search. Mention the specific topic, named entities, "
    "and any concrete numbers. Do not editorialize. One sentence only."
)


def summarize_chunk(text: str) -> str:
    out = llm(
        [{"role": "system", "content": SUMMARY_SYS},
         {"role": "user", "content": text}],
        max_tokens=80, temperature=0.0,
    )
    return out.strip().split("\n")[0]


def main(model=None, tok=None) -> None:
    ensure_dirs()
    with timed("s02_chunk", LOGS / "timings.jsonl") as rec:
        chunks = build_chunks()
        rec["n_chunks"] = len(chunks)

    if not chunks:
        raise RuntimeError("no chunks produced — check PDF paths")

    with open(CORPUS_JSONL, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")

    n_chunks = len(chunks)
    n_docs = len(set(c["doc"] for c in chunks))
    mean_len = round(sum(len(c["text"]) for c in chunks) / n_chunks, 1)
    write_metric("metric_2_n_chunks", n_chunks)
    write_metric("metric_2_n_docs", n_docs)
    write_metric("metric_2_mean_chunk_chars", mean_len)
    print(f"  parsed {n_chunks} chunks across {n_docs} docs (mean {mean_len} chars)")

    with llm_server():
        with timed("s02_summarize", LOGS / "timings.jsonl"):
            summaries = []
            for i, c in enumerate(chunks):
                s = summarize_chunk(c["text"])
                summaries.append(s)
                if i % 50 == 0:
                    print(f"  [summary {i}/{n_chunks}] {s[:80]}")

        with timed("s02_ingest", LOGS / "timings.jsonl"):
            store = RAGStore(db_path=RAG_DB_PATH)
            store.ingest(chunks, summaries=summaries)
    write_metric("metric_2_summary_built", True)
    print(f"  RAG store -> {RAG_DB_PATH}")


if __name__ == "__main__":
    main()
