"""Lesson-3 tool implementations: web_search, web_fetch, summary_and_store, query_store.

web_search: checks data.MOCK_RESULTS first; falls back to DuckDuckGo via httpx+trafilatura.
web_fetch: httpx GET + trafilatura text extraction; caps at 2000 chars.
summary_and_store: LLM summary → RAGStore ingest at artifacts/rag_store/.
query_store: RAGStore.query_summary_indexed on the same store.

The RAGStore singleton is shared across summary_and_store and query_store.
Call reset_store() between independent test runs.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import hashlib

from scripts.common import LESSON_DIR, ensure_dirs, llm
from scripts.rag_store import RAGStore

RAG_DB_PATH = str(LESSON_DIR / "artifacts" / "rag_store")

_store: RAGStore | None = None


def _get_store() -> RAGStore:
    global _store
    if _store is None:
        ensure_dirs()
        _store = RAGStore(db_path=RAG_DB_PATH)
    return _store


def reset_store() -> None:
    """Discard the current RAGStore singleton (clears in-memory index)."""
    global _store
    _store = None


def _mock_match(query: str) -> str | None:
    """Return the best MOCK_RESULTS entry if ≥50% of its long words appear in the query."""
    from data import MOCK_RESULTS
    q_lower = query.lower()
    best_score, best_result = 0.0, None
    for key, val in MOCK_RESULTS.items():
        # Consider words longer than 3 chars to avoid stop-word noise
        key_words = [w for w in key.lower().split() if len(w) > 3]
        if not key_words:
            continue
        hits = sum(1 for w in key_words if w in q_lower)
        score = hits / len(key_words)
        if score > best_score:
            best_score = score
            best_result = val
    return best_result if best_score >= 0.5 else None


def web_search(query: str) -> str:
    from data import MOCK_RESULTS
    if query in MOCK_RESULTS:
        return MOCK_RESULTS[query]
    mock = _mock_match(query)
    if mock:
        return mock
    try:
        import httpx
        resp = httpx.get(
            "https://searx.kuroma.dev/search",
            params={"q": query, "format": "json"},
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        results = resp.json().get("results", [])[:4]
        snippets = [
            f"{r['title']}: {r['content']}"
            for r in results if r.get("content")
        ]
        return "\n\n".join(snippets)[:1500] or "No results found."
    except Exception as e:
        return f"Search failed: {e}"


def web_fetch(url: str) -> str:
    try:
        import httpx
        import trafilatura
        resp = httpx.get(
            url,
            timeout=15,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        text = trafilatura.extract(resp.text) or resp.text
        return text[:2000]
    except Exception as e:
        return f"Fetch failed: {e}"


def summary_and_store(text: str, source: str) -> str:
    summary = llm(
        [{"role": "user", "content": f"Summarize the key facts in 3 sentences:\n{text[:1500]}"}],
        max_tokens=150,
        temperature=0.0,
    )
    store = _get_store()
    chunk_id = hashlib.md5(text.encode()).hexdigest()[:8]
    chunk = {"id": chunk_id, "doc": source, "page": 0, "text": text[:500]}
    store.ingest([chunk], summaries=[summary])
    return f"Stored. Summary: {summary[:200]}"


def query_store(query: str, k: int = 3) -> str:
    try:
        store = RAGStore.load(RAG_DB_PATH)
        hits = store.query_summary_indexed(query, k=k)
        if not hits:
            return "No results in store."
        return "\n---\n".join(h["text"][:400] for h in hits)
    except RuntimeError:
        return "Store is empty. Use summary_and_store to add content first."
    except Exception as e:
        return f"Store query failed: {e}"
