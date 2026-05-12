"""RAGStore — frozen API imported from lesson-2 into lesson-3.

Surface (do not change without updating lesson-2/CLAUDE.md):

    class RAGStore:
        def __init__(self, db_path="./rag_store",
                     embed_model_name="nomic-ai/nomic-embed-text-v1.5"): ...
        def ingest(self, chunks, summaries=None) -> None: ...
        def query_vanilla(self, query, k=5) -> list[dict]: ...
        def query_hybrid(self, query, k=5, alpha=0.5) -> list[dict]: ...
        def query_summary_indexed(self, query, k=5) -> list[dict]: ...
        @classmethod
        def load(cls, db_path, ...) -> RAGStore: ...

Each chunk is a dict: {"id": str, "doc": str, "text": str, "page": int}.
Query results carry the same fields plus "score" (higher = better).
"""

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
        self._chunks_tbl = None
        self._summary_tbl = None
        self._bm25 = None
        self._chunks: list[dict] = []

    @classmethod
    def load(cls, db_path: str,
             embed_model_name: str = "nomic-ai/nomic-embed-text-v1.5") -> "RAGStore":
        import lancedb
        from rank_bm25 import BM25Okapi

        store = cls(db_path=db_path, embed_model_name=embed_model_name)
        db = lancedb.connect(db_path)
        store._chunks_tbl = db.open_table("chunks")
        try:
            store._summary_tbl = db.open_table("summaries")
        except Exception:
            pass
        rows = store._chunks_tbl.to_pandas().sort_values("id").to_dict("records")
        store._chunks = [
            {"id": r["id"], "doc": r["doc"], "text": r["text"], "page": int(r["page"])}
            for r in rows
        ]
        store._bm25 = BM25Okapi([r["text"].lower().split() for r in store._chunks])
        return store

    def _embed(self, texts: list[str]) -> np.ndarray:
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

        from rank_bm25 import BM25Okapi
        self._bm25 = BM25Okapi([t.lower().split() for t in texts])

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
        df = self._chunks_tbl.search(qv).limit(k).to_list()
        return [self._row_to_hit(r, 1.0 - float(r.get("_distance", 0.0))) for r in df]

    def query_hybrid(self, query: str, k: int = 5, alpha: float = 0.5) -> list[dict]:
        if self._chunks_tbl is None or self._bm25 is None:
            raise RuntimeError("call ingest() first")

        qv = self._embed_query(query).tolist()
        dense = self._chunks_tbl.search(qv).limit(max(k * 4, 20)).to_list()
        dense_scores = {r["id"]: 1.0 - float(r.get("_distance", 0.0)) for r in dense}

        bm_scores_all = self._bm25.get_scores(query.lower().split())
        bm_pairs = [(self._chunks[i]["id"], float(bm_scores_all[i]))
                    for i in range(len(self._chunks))]
        bm_pairs.sort(key=lambda p: p[1], reverse=True)
        bm_top = dict(bm_pairs[:max(k * 4, 20)])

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
        fused = {i: alpha * dn.get(i, 0.0) + (1 - alpha) * bn.get(i, 0.0) for i in ids}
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
