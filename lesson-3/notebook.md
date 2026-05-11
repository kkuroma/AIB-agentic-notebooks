# Lesson 3 Notebook — Programmatic Tool Calling

## Title
"Programmatic Tool Calling: Search, Fetch, Store, Query"

## Prerequisites
- `from lesson-1.chat_agent import ChatAgent`
- `from lesson-2.rag_store import RAGStore`
- Same model: `google/gemma-3-1b-it` in bf16
- Embedding model: `nomic-ai/nomic-embed-text-v1.5`

---

## Cell Structure

### Section 0: Setup (~3 cells)
- Colab badge + pip installs (pydantic-ai, httpx, trafilatura + all prior deps)
- Imports, model loading, generate() helper
- Import ChatAgent from lesson-1, RAGStore from lesson-2

### Section 1: Tool Registry (~5 cells)
- **Cell 1**: Define Pydantic input models for each tool:
  ```python
  class WebSearchInput(BaseModel):
      query: str = Field(description="Search query string")

  class WebFetchInput(BaseModel):
      url: str = Field(description="URL to fetch and extract content from")

  class SummaryStoreInput(BaseModel):
      text: str = Field(description="Raw text to summarize and store")
      source: str = Field(description="Source URL or identifier")

  class QueryStoreInput(BaseModel):
      query: str = Field(description="Query to search the knowledge store")
      k: int = Field(default=3, description="Number of results")
  ```
- **Cell 2**: Define `ToolRegistry` class:
  ```python
  class ToolRegistry:
      def __init__(self, embed_model):
          self._tools = {}  # name -> {fn, schema, description, embedding}
          self.embed_model = embed_model

      def register(self, name, fn, input_model, description): ...
      def get_schemas(self) -> list[dict]: ...
      def get_relevant_tools(self, query, k=3) -> list[dict]: ...
      def call(self, name, args) -> str: ...
  ```
  - `register`: stores fn, generates JSON schema from Pydantic model, embeds description
  - `get_schemas`: returns all tool schemas (for static use)
  - `get_relevant_tools`: cosine similarity between query embedding and tool description embeddings, returns top-k schemas
  - `call`: validates args against Pydantic model, calls fn, returns result as string
- **Cell 3**: Auto-generate JSON schemas from Pydantic models. Print them to show students.
- **Cell 4**: Embed tool descriptions, test `get_relevant_tools` with sample queries. Show that "find information online" selects web_search, while "what do we know about X" selects query_store.
- **Cell 5**: Register placeholder tools, verify full pipeline: schema generation -> tool selection -> tool call.

### Section 2: Implement the Tools (~6 cells)
- **Cell 1**: `web_search` — Two implementations:
  - **Mock** (default): returns pre-cached search results for demo queries. Dict of query -> results.
  - **Real**: DuckDuckGo via httpx GET to the HTML endpoint, parse with trafilatura. Wrap in try/except with timeout.
  ```python
  def web_search(query: str) -> str:
      # Mock implementation for reliable demos
      if query in MOCK_RESULTS:
          return MOCK_RESULTS[query]
      # Real implementation
      resp = httpx.get(f"https://html.duckduckgo.com/html/?q={query}", timeout=10)
      return trafilatura.extract(resp.text) or "No results found"
  ```
- **Cell 2**: `web_fetch` — httpx + trafilatura. Hard limit output to 2000 chars (small model context).
  ```python
  def web_fetch(url: str) -> str:
      resp = httpx.get(url, timeout=10, follow_redirects=True)
      text = trafilatura.extract(resp.text) or resp.text[:2000]
      return text[:2000]
  ```
- **Cell 3**: `summary_and_store` — Takes raw text, summarizes with gemma3 1b, embeds summary, stores in RAGStore (LanceDB).
  ```python
  def summary_and_store(text: str, source: str) -> str:
      summary = generate(f"Summarize the key facts:\n{text[:1500]}")
      rag_store.ingest_single(text, summary, source)
      return f"Stored summary: {summary[:200]}..."
  ```
- **Cell 4**: `query_store` — Wraps RAGStore.query_summary_indexed.
  ```python
  def query_store(query: str, k: int = 3) -> str:
      results = rag_store.query_summary_indexed(query, k=k)
      return "\n---\n".join([r["text"][:500] for r in results])
  ```
- **Cell 5**: Register all 4 tools in the ToolRegistry. Print schemas.
- **Cell 6**: Integration test — call each tool manually to verify. Print outputs.

### Section 3: Full Agent Integration (~5 cells)
- **Cell 1**: Extend ChatAgent to use ToolRegistry. The ReAct system prompt now dynamically includes tool descriptions from `registry.get_schemas()` (or `get_relevant_tools` for dynamic selection). The action parser maps parsed action names to `registry.call(name, args)`.
- **Cell 2**: Test query: "Find the latest papers about retrieval augmented generation on arXiv and summarize the key findings." Run the full loop. Expected flow: search -> fetch arXiv page -> summarize+store -> query_store -> final answer.
- **Cell 3**: Visualize trajectory with networkx. Color-code nodes:
  - Blue: Thought
  - Orange: Tool call
  - Green: Observation
  - Red: Final Answer
- **Cell 4**: Metrics table. Print: number of tool calls, total tokens generated (approximate from output lengths), wall-clock time, tools used.
- **Cell 5**: Blank cell with markdown header "Try your own query:" for students to experiment.

### Section 4: Benchmark — Weak vs Strong Prompt (~4 cells)
- **Cell 1**: Define 5 test questions requiring web search (about recent topics, arXiv papers, etc.).
- **Cell 2**: Run all 5 with a weak summarization prompt (e.g., "Summarize this text."). Record per-question: tool calls, approximate tokens, whether answer was correct.
- **Cell 3**: Run all 5 with the best prompt from lesson-2's APE sweep. Record same metrics.
- **Cell 4**: Plot comparison. Grouped bar chart: x=question, bars=weak vs strong, y=tool calls. Second plot for tokens. Expected: better summarization reduces re-query loops.

### Section 5: Safety Demos (~3 cells)
- **Cell 1**: Prompt injection via web content. Create a mock web page (or fetch a real page with known benign content, then show what WOULD happen with injected content). Demonstrate content sanitization in `web_fetch`.
- **Cell 2**: Tool call loop prevention. Mock scenario: fetched content has URLs that tempt the agent to keep fetching. Implement `visited_urls: set` and `max_depth: int` in the agent loop. Show it terminating.
- **Cell 3**: Markdown discussion: irreversible actions (sending emails, posting content), human-in-the-loop confirmation gates, per-session tool call budgets.

---

## Key Design Notes
- gemma3 1b does NOT support native tool calling — we use text-based ReAct format (Thought/Action/Action Input parsed via regex). This is more educational.
- Tool output truncation is critical — web_fetch can return huge amounts of text. Hard cap at 2000 chars.
- Mock search results ensure reproducible demos. Real search is optional/bonus.
- The `summary_and_store` tool is the bridge — it's lesson-2's ingestion pipeline repackaged as a callable tool.
- For dynamic tool selection: embed tool descriptions once at registration time, compute cosine sim at query time. With only 4 tools this is overkill but demonstrates the pattern for scaling to 50+.
