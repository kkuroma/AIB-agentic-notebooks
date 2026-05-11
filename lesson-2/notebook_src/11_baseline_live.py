# One live cold query — watch it fail
def ask_cold(q, max_tokens=128):
    r = litellm.completion(
        model=f"openai/{MODEL_ID}", api_base=LLM_API_BASE, api_key=LLM_API_KEY,
        messages=[{"role": "system", "content": "Answer concisely. If you don't know, say so."},
                  {"role": "user",   "content": q}],
        max_tokens=max_tokens, temperature=0.0,
    )
    return r.choices[0].message.content

Q1 = "As of September 2025, how many MCP servers were on the Baidu MCPWorld collection?"
print(f"Q: {Q1}")
print(f"A: {ask_cold(Q1)}")
