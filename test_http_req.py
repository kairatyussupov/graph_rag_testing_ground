from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="dummy")

response = client.chat.completions.create(
    model="llama",
    messages=[{"role": "user", "content": "Write a Python function to sum numbers"}],
    max_tokens=150
)

print(response.choices[0].message.content)
