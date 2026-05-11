import litellm

r = litellm.completion(
    model=f"openai/{MODEL_ID}",
    api_base=LLM_API_BASE, api_key=LLM_API_KEY,
    messages=[{"role": "user", "content": "Reply with exactly one word: pong"}],
    max_tokens=8,
)
print("litellm smoke:", r.choices[0].message.content)
