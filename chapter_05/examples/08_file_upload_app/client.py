import requests
import streamlit as st

with st.sidebar:
    st.write("Upload a file to FastAPI")
    file = st.file_uploader("Choose a file", type=["pdf"])

    if st.button("Submit"):
        if file is not None:
            files = {"file": (file.name, file, file.type)}
            response = requests.post("http://localhost:8000/upload", files=files)
            st.write(response.text)
        else:
            st.write("No file uploaded.")

st.title("FastAPI ChatBot")
st.caption("Upload a PDF in the sidebar, then ask about it. URLs in prompts are read too.")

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
