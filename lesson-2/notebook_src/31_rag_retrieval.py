# See what each retriever actually pulls for a hard question
Q = "As of September 2025, how many MCP servers were on the Baidu MCPWorld collection?"

print(f"Query: {Q!r}\n")
for mode, fn in [
    ("vanilla", lambda s, q: s.query_vanilla(q, k=3)),
    ("hybrid",  lambda s, q: s.query_hybrid(q, k=3, alpha=0.5)),
]:
    hits = fn(store, Q)
    print(f"=== {mode} ===")
    for i, h in enumerate(hits):
        # Show enough chars to see whether the answer (26,404) appears
        snippet = h["text"][:450].replace("\n", " ")
        print(f"  [{i+1}] ({h['doc']} p{h['page']}, score={h['score']:.3f})")
        print(f"       {snippet}")
        if "26,404" in h["text"]:
            print("       ^^^ CONTAINS THE ANSWER ^^^")
    print()
