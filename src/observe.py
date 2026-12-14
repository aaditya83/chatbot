from langfuse import get_client
import os
import streamlit as st

os.environ["LANGFUSE_PUBLIC_KEY"] = st.secrets["LANGFUSE_PUBLIC_KEY"]
os.environ["LANGFUSE_SECRET_KEY"] = st.secrets["LANGFUSE_SECRET_KEY"]
os.environ["LANGFUSE_BASE_URL"] = st.secrets["LANGFUSE_BASE_URL"]

langfuse = get_client()

langfuse.auth_check()