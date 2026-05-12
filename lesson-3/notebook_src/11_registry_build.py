from scripts.tool_registry import (
    ToolRegistry, WebSearchInput, WebFetchInput,
    SummaryStoreInput, QueryStoreInput,
)
from scripts.tools import web_search, web_fetch, summary_and_store, query_store, reset_store

registry = ToolRegistry()
registry.register("web_search",        web_search,        WebSearchInput,
                  "Search the web for recent information on a topic")
registry.register("web_fetch",         web_fetch,         WebFetchInput,
                  "Fetch and extract the text content from a URL")
registry.register("summary_and_store", summary_and_store, SummaryStoreInput,
                  "Summarize a text passage and store it in the knowledge base")
registry.register("query_store",       query_store,       QueryStoreInput,
                  "Query the knowledge base for previously stored information")

print("=== Tool schemas exposed to the LLM ===\n")
for t in registry.get_schemas():
    props = list(t["parameters"].get("properties", {}).keys())
    print(f"  {t['name']}({', '.join(props)})")
    print(f"    {t['description']}")
    print(f"    schema: {t['parameters']}\n")
