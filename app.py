"""AI-powered chatbot with Retrieval Augmented Generation (RAG)."""

import os
import tempfile

import streamlit as st

from rag_system import RAGSystem

st.set_page_config(page_title="RAG Chatbot", page_icon="📚")


def init_state():
    if "rag" not in st.session_state:
        try:
            rag = RAGSystem()
        except ValueError as e:
            st.error(f"{e}. Add it to your .env file.")
            st.stop()
        st.session_state.rag = rag
        st.session_state.ready = rag.load_vector_store()  # reuse saved documents
        st.session_state.messages = []


def process_files(files):
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for f in files:
            # keep the real file name so sources are readable
            name = os.path.splitext(os.path.basename(f.name))[0] + ".pdf"
            path = os.path.join(folder, name)
            with open(path, "wb") as out:
                out.write(f.getvalue())
            paths.append(path)
        result = st.session_state.rag.process_pdfs(paths)

    if result["success"]:
        st.session_state.ready = True
        st.session_state.messages = []
        st.success(f"Indexed {result['num_chunks']} chunks from {result['num_pdfs']} PDF(s).")
    else:
        st.error(result.get("error", "Could not process the PDFs."))


def show_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for s in message["sources"]:
                    st.markdown(f"**{s['filename']}** (similarity {s['similarity_score']:.2f})")
                    st.caption(s["chunk_preview"])


def build_query(question):
    """Add the previous question so follow-ups like 'explain it more' work."""
    previous = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    if not previous:
        return question
    return f"{question}\n(Previous question, for context only: {previous[-1]})"


init_state()

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    if st.button("Process PDFs", type="primary", disabled=not files):
        with st.spinner("Reading and indexing..."):
            process_files(files)
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("📚 AI Chatbot with RAG")

if not st.session_state.ready:
    st.info("Upload and process a PDF from the sidebar to start chatting.")

for message in st.session_state.messages:
    show_message(message)

question = st.chat_input("Ask about your documents", disabled=not st.session_state.ready)

if question:
    query = build_query(question)
    user_message = {"role": "user", "content": question}
    show_message(user_message)

    with st.spinner("Searching and answering..."):
        response = st.session_state.rag.ask_question(query)

    bot_message = {
        "role": "assistant",
        "content": response["answer"],
        "sources": response["sources"],
    }
    show_message(bot_message)
    st.session_state.messages += [user_message, bot_message]