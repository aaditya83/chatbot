from groq import Groq
import streamlit as st

client = Groq(api_key=st.secrets["GROQ_API_KEY"])

SYSTEM_PROMPT = (
    "You are a professional text summarizer. "
    "Summarize input into 30% of the original words. "
    "Keep only key meaning. Be precise and concise."
)

def sum(text):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text}
    ]

    response = client.chat.completions.create(
        messages=messages,
        max_tokens=60,
        stream=False
    )

    return response.choices[0].message.content

if __name__ == "__main__":
    print("AI Summarizer (type 'exit' to quit)\n")
    while True:
        text = input("Enter text: ")
        if text.lower() in ["exit", "quit"]:
            break
        summary = sum(text)
        print("Summary:", summary, "\n")