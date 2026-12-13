# Example 8-14: uv run streamlit run client.py
# The book calls the login route with requests.get, which follows GitHub's redirect inside the
# Python process: no browser, no session cookie, no consent screen. The browser has to go itself.
import streamlit as st

st.link_button("Login with GitHub", "http://localhost:8000/auth/oauth/github/login")
