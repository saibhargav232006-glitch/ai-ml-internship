from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ask_ai(prompt, temperature=0.7, system_prompt=None):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=temperature,
        max_tokens=200
    )
    return response.choices[0].message.content

print("=" * 50)
print("TEST 1 - Same question, different temperatures")
print("=" * 50)

q = "Write a one-line tagline for a food delivery app"

print("\nTemperature 0.0 (boring/predictable):")
print(ask_ai(q, temperature=0.0))

print("\nTemperature 0.7 (balanced):")
print(ask_ai(q, temperature=0.7))

print("\nTemperature 1.5 (creative/wild):")
print(ask_ai(q, temperature=1.5))

print("\n" + "=" * 50)
print("TEST 2 - System Prompt Power")
print("=" * 50)

print("\nNormal AI (no system prompt):")
print(ask_ai("Who are you?"))

print("\nCustom personality (with system prompt):")
print(ask_ai("Who are you?",
    system_prompt="You are NomBot, a fun food delivery assistant made by Sai Bhargav. You love food emojis and keep answers short and exciting!"))

print("\nDone!")