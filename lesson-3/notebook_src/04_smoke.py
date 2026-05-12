import litellm
from sentence_transformers import SentenceTransformer

# Confirm LLM round-trip
r = litellm.completion(
    model=f"openai/{MODEL_ID}",
    api_base=LLM_API_BASE, api_key=LLM_API_KEY,
    messages=[{"role": "user", "content": "Reply with exactly one word: pong"}],
    max_tokens=8,
)
print("LLM smoke:", r.choices[0].message.content)

# Load the embedding model (shared by ToolRegistry and RAGStore)
print("\nLoading nomic-embed-text-v1.5 …")
embedder = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)
v = embedder.encode("hello world", normalize_embeddings=True)
print(f"Embedder OK — output dim: {len(v)}")
