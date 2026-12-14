from groq import Groq
import streamlit as st

MODEL = "openai/gpt-oss-20b"

messages = [
    {"role": "system", "content": "You are a helpful AI assistant. Answer clearly and concisely."}
]

api_key = st.secrets["GROQ_API_KEY"].strip()
client = Groq(api_key=api_key)

def ch(user_input):
    messages.append({"role": "user", "content": user_input})

    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=True,
        max_tokens=200,
    )

    bot_response = ""

    for chunk in stream:
        content = chunk.choices[0].delta.content
        if content:
            bot_response += content

    messages.append({"role": "assistant", "content": bot_response})

    return bot_response


if __name__ == "__main__":
    print("Type 'quit' or 'exit' to end the conversation.\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() in ["quit", "exit"]:
            print("Goodbye!")
            break

        print("Bot:", ch(user_input), "\n")