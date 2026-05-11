"""RAGStore — the import surface lesson 3 will consume unchanged.

Surface (frozen — see lesson-2/CLAUDE.md):

    class RAGStore:
        def __init__(self, db_path="./rag_store",
                     embed_model_name="nomic-ai/nomic-embed-text-v1.5"): ...
        def ingest(self, chunks, summaries=None) -> None: ...
        def query_vanilla(self, query, k=5) -> list[dict]: ...
        def query_hybrid(self, query, k=5, alpha=0.5) -> list[dict]: ...
        def query_summary_indexed(self, query, k=5) -> list[dict]: ...

Each chunk is a dict: {"id": str, "doc": str, "text": str, "page": int}.
Query results carry the same fields plus "score" (higher = better).

Three retrieval modes:
- vanilla: cosine over chunk embeddings only.
- hybrid: alpha * cosine + (1 - alpha) * BM25, both min-max normalized over the
  union of dense top-k and BM25 top-k candidates. Heavier weight on cosine by
  default; raise alpha to favor lexical matches (good for numeric stats / exact
  proper nouns from the MCP corpus).
- summary_indexed: cosine over per-chunk *summary* embeddings; the returned
  payload still carries the original chunk text. Used to test whether semantic
  paraphrase queries route better through summaries than through raw text.
"""
from __future__ import annotations

from typing import Any

import numpy as np


class RAGStore:
    def __init__(
        self,
        db_path: str = "./rag_store",
        embed_model_name: str = "nomic-ai/nomic-embed-text-v1.5",
    ) -> None:
        import lancedb
        from sentence_transformers import SentenceTransformer

        self.db_path = db_path
        self.embed_model_name = embed_model_name
        self._embedder = SentenceTransformer(embed_model_name, trust_remote_code=True)
        self._db = lancedb.connect(db_path)
        self._chunks_tbl = None      # text-embedded
        self._summary_tbl = None     # summary-embedded
        self._bm25 = None
        self._chunks: list[dict] = []   # in-memory mirror; small (~3k)

    @classmethod
    def load(cls, db_path: str,
             embed_model_name: str = "nomic-ai/nomic-embed-text-v1.5") -> "RAGStore":
        """Reconnect to an existing on-disk LanceDB store built by ingest().

        Replaces the boilerplate _build_store() blocks that appeared in every
        script. Loads chunks + summaries tables and rebuilds BM25 in-memory.
        """
        import lancedb
        from rank_bm25 import BM25Okapi

        store = cls(db_path=db_path, embed_model_name=embed_model_name)
        db = lancedb.connect(db_path)
        store._chunks_tbl = db.open_table("chunks")
        try:
            store._summary_tbl = db.open_table("summaries")
        except Exception:
            pass  # summaries table optional
        rows = store._chunks_tbl.to_pandas().sort_values("id").to_dict("records")
        store._chunks = [
            {"id": r["id"], "doc": r["doc"], "text": r["text"], "page": int(r["page"])}
            for r in rows
        ]
        store._bm25 = BM25Okapi([r["text"].lower().split() for r in store._chunks])
        return store

    # --- embedding -----------------------------------------------------------

    def _embed(self, texts: list[str]) -> np.ndarray:
        # nomic recommends a "search_document" / "search_query" prefix; we
        # apply it at query-time below. For ingest we use the document prefix.
        return np.asarray(
            self._embedder.encode(
                [f"search_document: {t}" for t in texts],
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ),
            dtype=np.float32,
        )

    def _embed_query(self, text: str) -> np.ndarray:
        v = self._embedder.encode(
            f"search_query: {text}",
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(v, dtype=np.float32)

    # --- ingest --------------------------------------------------------------

    def ingest(self, chunks: list[dict], summaries: list[str] | None = None) -> None:
        if not chunks:
            raise ValueError("ingest() requires at least one chunk")
        self._chunks = list(chunks)

        texts = [c["text"] for c in chunks]
        chunk_vecs = self._embed(texts)
        rows = [
            {
                "id": c["id"],
                "doc": c["doc"],
                "text": c["text"],
                "page": int(c.get("page", -1)),
                "vector": chunk_vecs[i].tolist(),
            }
            for i, c in enumerate(chunks)
        ]
        self._chunks_tbl = self._db.create_table("chunks", data=rows, mode="overwrite")

        if summaries is not None:
            if len(summaries) != len(chunks):
                raise ValueError("len(summaries) must equal len(chunks)")
            sum_vecs = self._embed(summaries)
            sum_rows = [
                {
                    "id": chunks[i]["id"],
                    "doc": chunks[i]["doc"],
                    "text": chunks[i]["text"],
                    "page": int(chunks[i].get("page", -1)),
                    "summary": summaries[i],
                    "vector": sum_vecs[i].tolist(),
                }
                for i in range(len(chunks))
            ]
            self._summary_tbl = self._db.create_table(
                "summaries", data=sum_rows, mode="overwrite"
            )

        # BM25 over whitespace-tokenized chunk text. Cheap; ~3k docs.
        from rank_bm25 import BM25Okapi
        self._bm25 = BM25Okapi([t.lower().split() for t in texts])

    # --- query helpers -------------------------------------------------------

    def _row_to_hit(self, row: dict[str, Any], score: float) -> dict[str, Any]:
        return {
            "id": row["id"],
            "doc": row["doc"],
            "text": row["text"],
            "page": int(row.get("page", -1)),
            "score": float(score),
        }

    def query_vanilla(self, query: str, k: int = 5) -> list[dict]:
        if self._chunks_tbl is None:
            raise RuntimeError("call ingest() first")
        qv = self._embed_query(query).tolist()
        df = (
            self._chunks_tbl.search(qv)
            .limit(k)
            .to_list()
        )
        # LanceDB returns _distance (lower better for L2; for cosine it's
        # 1 - cos_sim). Convert to a similarity-style score.
        return [self._row_to_hit(r, 1.0 - float(r.get("_distance", 0.0))) for r in df]

    def query_hybrid(self, query: str, k: int = 5, alpha: float = 0.5) -> list[dict]:
        if self._chunks_tbl is None or self._bm25 is None:
            raise RuntimeError("call ingest() first")

        # Dense candidates.
        qv = self._embed_query(query).tolist()
        dense = self._chunks_tbl.search(qv).limit(max(k * 4, 20)).to_list()
        dense_scores = {r["id"]: 1.0 - float(r.get("_distance", 0.0)) for r in dense}

        # BM25 candidates over the full corpus (cheap).
        bm_scores_all = self._bm25.get_scores(query.lower().split())
        bm_pairs = [(self._chunks[i]["id"], float(bm_scores_all[i]))
                    for i in range(len(self._chunks))]
        bm_pairs.sort(key=lambda p: p[1], reverse=True)
        bm_top = dict(bm_pairs[:max(k * 4, 20)])

        # Union of candidate ids; min-max normalize each side independently.
        ids = set(dense_scores) | set(bm_top)

        def _norm(d: dict[str, float]) -> dict[str, float]:
            if not d:
                return {}
            vals = list(d.values())
            lo, hi = min(vals), max(vals)
            if hi - lo < 1e-9:
                return {k_: 1.0 for k_ in d}
            return {k_: (v - lo) / (hi - lo) for k_, v in d.items()}

        dn = _norm(dense_scores)
        bn = _norm(bm_top)
        fused = {
            i: alpha * dn.get(i, 0.0) + (1 - alpha) * bn.get(i, 0.0) for i in ids
        }
        top_ids = sorted(fused, key=fused.get, reverse=True)[:k]
        by_id = {c["id"]: c for c in self._chunks}
        return [self._row_to_hit(by_id[i], fused[i]) for i in top_ids]

    def query_summary_indexed(self, query: str, k: int = 5) -> list[dict]:
        if self._summary_tbl is None:
            raise RuntimeError(
                "summary index not built; call ingest(..., summaries=...)"
            )
        qv = self._embed_query(query).tolist()
        df = self._summary_tbl.search(qv).limit(k).to_list()
        return [self._row_to_hit(r, 1.0 - float(r.get("_distance", 0.0))) for r in df]
