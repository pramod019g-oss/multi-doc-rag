import streamlit as st
from dotenv import load_dotenv
from rag_engine import build_vectorstore, get_answer

load_dotenv()

st.set_page_config(page_title="Multi-Doc RAG Chatbot", page_icon="📚", layout="wide")
st.title("📚 Multi-Doc RAG Chatbot")
st.caption("Upload multiple PDFs and chat across all of them")

# Session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "doc_names" not in st.session_state:
    st.session_state.doc_names = []

# Sidebar — upload
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )
    if uploaded_files:
        if st.button("🔄 Process Documents", use_container_width=True):
            with st.spinner("Reading and indexing documents..."):
                vs, names = build_vectorstore(uploaded_files)
                st.session_state.vectorstore = vs
                st.session_state.doc_names = names
                st.session_state.chat_history = []
            st.success(f"✅ Indexed {len(names)} document(s)")

    if st.session_state.doc_names:
        st.markdown("**Loaded documents:**")
        for name in st.session_state.doc_names:
            st.markdown(f"- {name}")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []

# Chat area
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📎 Sources"):
                for src in msg["sources"]:
                    st.markdown(f"- **{src['doc']}** — page {src['page']}")

# Input
if prompt := st.chat_input("Ask something about your documents..."):
    if not st.session_state.vectorstore:
        st.warning("Please upload and process documents first.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = get_answer(
                    prompt,
                    st.session_state.vectorstore,
                    st.session_state.chat_history[:-1]
                )
            st.markdown(answer)
            if sources:
                with st.expander("📎 Sources"):
                    for src in sources:
                        st.markdown(f"- **{src['doc']}** — page {src['page']}")

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })
