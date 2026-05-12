"""Mock web-search results and benchmark questions for lesson-3.

MOCK_RESULTS simulates a search engine that returns pre-fetched excerpts.
Keys are exact query strings; values are ~150-word excerpts.
The benchmark questions are designed so the model cannot answer from its weights
alone — it must use tools (search + store + query) to reach a grounded answer.
"""

MOCK_RESULTS: dict[str, str] = {
    "MCP server security risks 2025": (
        "Model Context Protocol (MCP) servers expose significant attack surfaces "
        "when deployed in production. The three most cited risks in 2025 security "
        "audits are: (1) Tool poisoning — adversarially crafted tool descriptions "
        "that hijack model behavior by embedding instructions inside the description "
        "field itself; (2) Prompt injection via tool outputs — a compromised or "
        "malicious external service returns data containing instruction-like text "
        "that the model treats as system-level guidance; (3) Excessive permission "
        "scope — MCP servers that expose file-system or shell access without "
        "per-call authorization allow a single jailbreak to affect the host OS. "
        "The OWASP LLM Top-10 (2025 edition) lists 'insecure tool invocation' as "
        "the #1 risk for agentic systems. Mitigations include allowlisting permitted "
        "tools per session, enforcing human-in-the-loop gates for irreversible "
        "actions, and stripping control characters from tool outputs before they "
        "re-enter the context window."
    ),
    "Claude SKILL.md format 2025": (
        "A Claude skill is a directory containing a SKILL.md file that describes "
        "what the skill does and how to invoke it. The required fields are: "
        "name (snake_case, max 64 chars), description (max 1024 chars), "
        "and invocation (a list of trigger phrases). Optional fields include "
        "parameters (Pydantic-style JSON schema) and examples (list of "
        "input/output pairs for few-shot guidance). The folder name must match "
        "the skill name exactly. Anthropic's skills runtime reads SKILL.md at "
        "load time and validates the schema; an invalid SKILL.md causes the "
        "skill to be silently skipped. Skills should be idempotent — the same "
        "invocation with the same parameters should always produce the same "
        "observable side effect. The recommended folder structure is: "
        "skills/skill_name/SKILL.md plus optional skills/skill_name/impl.py."
    ),
    "nomic embed text v1.5 benchmark results": (
        "nomic-embed-text-v1.5 (137M parameters) achieves 62.39 average on the "
        "MTEB benchmark (56 tasks), placing it among the top open-weight models "
        "under 500M parameters. On retrieval tasks specifically, it scores 53.1 "
        "NDCG@10 on the BEIR benchmark, competitive with models 3–4× its size. "
        "The model supports context lengths up to 8192 tokens and was trained "
        "with Matryoshka Representation Learning (MRL), allowing users to "
        "truncate the 768-dim output vector to 64, 128, or 256 dims with "
        "minimal quality loss. The 'search_document:' and 'search_query:' "
        "prefix convention is required — omitting the prefix degrades NDCG@10 "
        "by ~4 points on average. The model is available under Apache 2.0 and "
        "runs efficiently on CPU for corpora under ~100k documents."
    ),
    "LangGraph agent tutorial state machine": (
        "LangGraph models an agent as a directed graph where nodes are Python "
        "functions and edges carry typed state. A typical corrective-RAG graph "
        "has four nodes: retrieve (calls RAGStore.query_hybrid), grade (LLM "
        "classifies each retrieved chunk as relevant/irrelevant), rewrite (rewrites "
        "the query if fewer than 2 relevant chunks were found), and generate (calls "
        "the LLM with the graded evidence). The StateGraph class from "
        "langgraph.graph accepts a TypedDict as its state schema; each node "
        "receives and returns the full state dict. Conditional edges use a "
        "router function that returns the next node name as a string. The "
        "graph.compile() call returns a Runnable that can be invoked with "
        ".invoke({'question': ...}). Cycles are bounded by passing "
        "recursion_limit to the config dict: graph.invoke(state, {'recursion_limit': 5})."
    ),
    "LangGraph rewrite node cycles bound": (
        "In a LangGraph corrective-RAG graph, the rewrite node rewrites the user "
        "query when fewer than 2 retrieved chunks are graded as relevant. It is one "
        "of the four standard nodes: retrieve, grade, rewrite, and generate. "
        "To bound the number of cycles (prevent infinite loops), pass recursion_limit "
        "to the config dict when invoking the graph: "
        "graph.invoke(state, {'recursion_limit': 5}). "
        "Without a recursion_limit the graph will raise a GraphRecursionError after "
        "the default limit (25) is exceeded. The recursion_limit counts node "
        "invocations, not full graph cycles."
    ),
    "DSPy BootstrapFewShot few-shot mining": (
        "DSPy's BootstrapFewShotWithRandomSearch optimizer works by running the "
        "student program on training examples and collecting execution traces where "
        "the program produced a correct output. These successful traces — which "
        "include the intermediate reasoning steps, not just inputs and outputs — "
        "are injected as few-shot demonstrations into the student's system prompt. "
        "The 'random search' part tries multiple random subsets of the collected "
        "demonstrations and picks the subset that maximizes validation-set metric. "
        "This is fundamentally different from MIPROv2 or OPRO, which rewrite the "
        "instruction text itself using a meta-LLM. Bootstrap can operate with the "
        "same model as both teacher and student (self-distillation), which is why "
        "it works even with 4B-class models. The improvement is purely from better "
        "in-context examples, not from changed instructions."
    ),
}

# Five benchmark questions. Each requires at least one tool call to answer.
# Designed around content in MOCK_RESULTS above (so the mock path succeeds).
BENCHMARK_QS = [
    "What are the top three security risks for MCP servers in 2025, according to recent security audits?",
    "What fields are required in a Claude SKILL.md file, and what is the maximum length of the description field?",
    "What score does nomic-embed-text-v1.5 achieve on the BEIR benchmark, and what prefix convention must be used?",
    "How does DSPy BootstrapFewShot differ from MIPROv2 in how it improves a program's prompts?",
    "What is the LangGraph node that rewrites the query, and how do you bound the number of cycles in a LangGraph agent?",
]
