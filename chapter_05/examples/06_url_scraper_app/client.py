import requests
import streamlit as st

st.title("FastAPI ChatBot")
st.caption("Paste a Wikipedia URL into your prompt and the bot will read the page first.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Write your prompt in this input field"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.text(prompt)
    response = requests.post("http://localhost:8000/generate/text", json={"prompt": prompt})
    response.raise_for_status()
    content = response.json()["content"]
    st.session_state.messages.append({"role": "assistant", "content": content})
    with st.chat_message("assistant"):
        st.markdown(content)
