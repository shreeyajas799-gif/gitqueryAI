from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Streamlit runs this file as a script, so make the backend package root importable.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.rag.service import RepositoryRagService


st.set_page_config(page_title="GitQuery AI", page_icon="🔎", layout="wide")
st.title("🔎 GitQuery AI")
st.caption("Ask questions about a local code repository using retrieval-augmented generation.")

if "rag_service" not in st.session_state:
    st.session_state.rag_service = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Repository")
    repository_url = st.text_input(
        "Public GitHub repository URL",
        placeholder="https://github.com/owner/repository",
    )
    if st.button("Index repository", type="primary", use_container_width=True):
        try:
            previous_service = st.session_state.rag_service
            with st.spinner("Cloning and indexing repository..."):
                st.session_state.rag_service = RepositoryRagService(repository_url)
            if previous_service:
                previous_service.close()
            st.session_state.messages = []
            st.success(f"Indexed {st.session_state.rag_service.file_count} files.")
        except (RuntimeError, ValueError) as error:
            st.error(str(error))

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for source in message.get("sources", []):
            with st.expander(f"{source.path} · relevance {source.score:.0%}"):
                st.code(source.content)

question = st.chat_input(
    "Ask about the repository...",
    disabled=st.session_state.rag_service is None,
)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        with st.spinner("Generating answer with Groq..."):
            response = st.session_state.rag_service.ask(question)
    except RuntimeError as error:
        st.error(str(error))
        st.stop()
    except Exception:
        st.error("Groq could not generate an answer. Check your API key, selected model, and connection.")
        st.stop()
    assistant_message = {
        "role": "assistant",
        "content": response.answer,
        "sources": response.sources,
    }
    st.session_state.messages.append(assistant_message)
    with st.chat_message("assistant"):
        st.markdown(response.answer)
        for source in response.sources:
            with st.expander(f"{source.path} · relevance {source.score:.0%}"):
                st.code(source.content)
