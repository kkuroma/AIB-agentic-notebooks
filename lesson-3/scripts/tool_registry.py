"""ToolRegistry — Pydantic-schema tool dispatch with embedding-based routing.

Four input models ship as the standard lesson-3 tool set:
    WebSearchInput, WebFetchInput, SummaryStoreInput, QueryStoreInput

Usage:
    registry = ToolRegistry()
    registry.register("web_search", web_search_fn, WebSearchInput, "Search the web...")
    schemas = registry.get_schemas()         # → list of JSON schema dicts
    top = registry.get_relevant_tools(q, k=2)  # embedding-ranked subset
    result = registry.call("web_search", {"query": "MCP risks"})
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import numpy as np
from pydantic import BaseModel, Field


class WebSearchInput(BaseModel):
    query: str = Field(description="Search query string")


class WebFetchInput(BaseModel):
    url: str = Field(description="URL to fetch and extract text from")


class SummaryStoreInput(BaseModel):
    text: str = Field(description="Raw text to summarize and store")
    source: str = Field(description="Source identifier (URL or query string)")


class QueryStoreInput(BaseModel):
    query: str = Field(description="Question to search the knowledge store")
    k: int = Field(default=3, description="Number of results to return")


class ToolRegistry:
    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer
        self._emb = SentenceTransformer(
            "nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True
        )
        self._tools: dict = {}
        self._desc_vecs: dict[str, np.ndarray] = {}

    def register(
        self,
        name: str,
        fn,
        input_model: type[BaseModel],
        description: str,
    ) -> None:
        schema = input_model.model_json_schema()
        vec = self._emb.encode(
            f"search_query: {description}",
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self._tools[name] = {
            "fn": fn,
            "schema": schema,
            "description": description,
            "model": input_model,
        }
        self._desc_vecs[name] = np.asarray(vec, dtype=np.float32)

    def get_schemas(self) -> list[dict]:
        return [
            {
                "name": n,
                "description": t["description"],
                "parameters": t["schema"],
            }
            for n, t in self._tools.items()
        ]

    def get_relevant_tools(self, query: str, k: int = 3) -> list[dict]:
        qv = np.asarray(
            self._emb.encode(
                f"search_query: {query}",
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        scores = {n: float(np.dot(qv, v)) for n, v in self._desc_vecs.items()}
        top = sorted(scores, key=lambda n: scores[n], reverse=True)[:k]
        return [
            {
                "name": n,
                "description": self._tools[n]["description"],
                "parameters": self._tools[n]["schema"],
                "score": round(scores[n], 3),
            }
            for n in top
        ]

    def call(self, name: str, args: dict) -> str:
        if name not in self._tools:
            return f"Error: unknown tool {name!r}"
        t = self._tools[name]
        try:
            validated = t["model"](**args)
        except Exception as e:
            return f"Error: invalid args for {name!r}: {e}"
        return str(t["fn"](**validated.model_dump()))
