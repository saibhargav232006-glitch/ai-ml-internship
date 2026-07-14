from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
client = Groq(api_key=os.getenv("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"))

SYSTEM = """You are Sai-Bot, a helpful AI assistant
made by Sai Bhargav during his AI/ML internship at SRM University Ramapuram.
Be friendly and keep answers short under 100 words.
If asked who made you, say Sai Bhargav made you."""

history = [{"role": "system", "content": SYSTEM}]

def chat(message):
    history.append({"role": "user", "content": message})
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=history,
        temperature=0.7,
        max_tokens=200
    )
    reply = response.choices[0].message.content
    history.append({"role": "assistant", "content": reply})
    return reply

print("=" * 45)
print("SAI-BOT - Your Personal AI Assistant")
print("Type quit to exit")
print("=" * 45)
print()

while True:
    user = input("You: ").strip()
    if user.lower() == "quit":
        print("Sai-Bot: Bye! Great chatting with you!")
        break
    if not user:
        continue
    print("Sai-Bot:", chat(user))
    print()