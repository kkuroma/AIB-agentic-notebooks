from scripts.tools import web_fetch, summary_and_store, query_store, reset_store

# ── web_fetch: real HTTP ──────────────────────────────────────────────────────
url = "https://example.com"
text = web_fetch(url)
print(f"web_fetch({url!r})")
print(f"  {text[:150]!r}\n")

# ── summary_and_store + query_store round-trip ────────────────────────────────
reset_store()

passage = (
    "nomic-embed-text-v1.5 achieves 53.1 NDCG@10 on the BEIR benchmark, "
    "placing it among the top open-weight models under 500M parameters. "
    "The model requires search_document: and search_query: prefixes. "
    "It supports Matryoshka Representation Learning for truncatable embeddings."
)

result = summary_and_store(passage, source="nomic_benchmark_doc")
print("summary_and_store →")
print(f"  {result}\n")

retrieved = query_store("nomic embedding benchmark performance", k=1)
print("query_store('nomic embedding benchmark performance') →")
print(f"  {retrieved[:200]}")
