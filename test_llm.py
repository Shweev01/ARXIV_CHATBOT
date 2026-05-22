from openai import OpenAI
import os

client = OpenAI()

try:
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": "Hello, can you help me with arXiv papers?"}]
    )
    print("Response:", response.choices[0].message.content)
except Exception as e:
    print("Error:", e)
