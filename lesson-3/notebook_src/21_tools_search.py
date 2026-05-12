from scripts.tools import web_search, _mock_match

# ── Exact key match ───────────────────────────────────────────────────────────
exact = web_search("MCP server security risks 2025")
print("Exact match:")
print(f"  {exact[:200]}\n")

# ── Fuzzy match (model paraphrase) ────────────────────────────────────────────
queries = [
    "MCP server security threats 2025",
    "Claude SKILL.md file format",
    "nomic embed text benchmark BEIR",
    "DSPy BootstrapFewShot optimization",
    "LangGraph rewrite node cycles bound",
]
print("Fuzzy word-overlap match (model-generated query → mock result):")
for q in queries:
    result = web_search(q)
    hit = result[:80].replace("\n", " ")
    print(f"  query: {q!r}")
    print(f"    → {hit!r}\n")
