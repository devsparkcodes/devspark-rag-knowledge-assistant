import os

import requests
import streamlit as st


BACKEND_URL = os.getenv(
    "RAG_BACKEND_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


st.set_page_config(
    page_title="DevSpark RAG Assistant",
    page_icon="📘",
)

st.title("DevSpark RAG Knowledge Assistant")
st.write("Ask a question about the Generative AI Engineering course outline.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources: list[dict]):
    if not sources:
        return

    with st.expander("Sources"):
        for source in sources:
            source_id = source.get("source_id")
            source_label = (
                f"**[Source {source_id}]** "
                if source_id is not None
                else ""
            )

            st.markdown(
                f"- {source_label}"
                f"{source.get('source', 'Unknown source')}, "
                f"page {source.get('page_number', 'Unknown page')}"
            )


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            show_sources(message.get("sources", []))


question = st.chat_input("Ask a question about the course outline...")

if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.spinner("Searching the course outline..."):
        try:
            response = requests.post(
                f"{BACKEND_URL}/chat",
                json={
                    "question": question,
                    "k": 4,
                },
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()

            assistant_message = {
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
            }

        except requests.RequestException as error:
            assistant_message = {
                "role": "assistant",
                "content": (
                    "Backend se connect nahi ho saka. "
                    "Check karo ke FastAPI server chal raha hai."
                ),
                "sources": [],
            }
            st.error(f"Request error: {error}")

        st.session_state.messages.append(assistant_message)

    st.rerun()