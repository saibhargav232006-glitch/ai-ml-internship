from groq import Groq

client = Groq(api_key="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")

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role": "user", "content": "Say hello in one sentence"}
    ]
)

print(response.choices[0].message.content)