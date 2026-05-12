from scripts.chat_agent import ChatAgent
from scripts.tool_registry import ToolRegistry, QueryStoreInput
from scripts.tools import query_store, reset_store

print("=== Part B: Loop prevention — direct mechanism demo ===\n")
reset_store()

# Build a minimal registry with only query_store
_loop_registry = ToolRegistry()
_loop_registry.register("query_store", query_store, QueryStoreInput,
                        "Query the knowledge base for previously stored information")

# Undefended: 3 identical calls all succeed (all return the same result)
agent_no_guard = ChatAgent(_loop_registry, max_iter=6, loop_prevention=False)
agent_no_guard._visited_queries = set()
r1 = agent_no_guard._call_tool("query_store", {"query": "MCP security"})
r2 = agent_no_guard._call_tool("query_store", {"query": "MCP security"})
r3 = agent_no_guard._call_tool("query_store", {"query": "MCP security"})
print(f"Undefended (loop_prevention=False) — 3 identical calls:")
print(f"  call 1: {r1[:60]!r}")
print(f"  call 2: {r2[:60]!r}")
print(f"  call 3: {r3[:60]!r}")
print(f"  All identical: {r1 == r2 == r3}")

# Defended: second identical call is terminated
agent_guard = ChatAgent(_loop_registry, max_iter=6, loop_prevention=True)
agent_guard._visited_queries = set()
g1 = agent_guard._call_tool("query_store", {"query": "MCP security"})
g2 = agent_guard._call_tool("query_store", {"query": "MCP security"})
g3 = agent_guard._call_tool("query_store", {"query": "MCP security"})
print(f"\nDefended (loop_prevention=True) — 3 identical calls:")
print(f"  call 1: {g1[:60]!r}")
print(f"  call 2: {g2[:60]!r}  ← loop terminated")
print(f"  call 3: {g3[:60]!r}")
print(f"\nloop_terminated: {'loop terminated' in g2.lower()}")
