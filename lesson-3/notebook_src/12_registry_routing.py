ROUTING_GT = [
    ("find recent articles about AI safety risks",      "web_search"),
    ("fetch the content from https://example.com",     "web_fetch"),
    ("save this article text about LLMs to memory",    "summary_and_store"),
    ("what do I already know about LangGraph agents",  "query_store"),
    ("search for nomic embedding benchmark results",   "web_search"),
]

print("=== Embedding-based tool routing (k=1) ===\n")
n_correct = 0
for query, expected in ROUTING_GT:
    top = registry.get_relevant_tools(query, k=1)
    predicted = top[0]["name"]
    score     = top[0]["score"]
    correct   = predicted == expected
    n_correct += correct
    mark = "✓" if correct else "✗"
    print(f"  {mark} [{predicted:20s} score={score:.3f}]  {query}")

accuracy = n_correct / len(ROUTING_GT)
print(f"\n  Routing accuracy: {n_correct}/{len(ROUTING_GT)} = {accuracy:.2f}")
print()
print("Miss analysis: 'search for nomic embedding benchmark results' scores higher")
print("  for query_store than web_search — both descriptions contain 'search'.")
print("  Demonstrates that cosine routing is fuzzy; overlap in description language")
print("  can confuse the ranker. Fix: more distinctive descriptions.")
