# -*- coding: utf-8 -*-
"""
Created on Fri Oct 18 09:20:11 2024

@author: Feranmi Oyedare
"""
import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq

load_dotenv()  # local .env file; on Streamlit Cloud the keys come from Secrets

st.header("Chat with Document 🤖")

if not os.getenv("GROQ_API_KEY") or not os.getenv("GOOGLE_API_KEY"):
    st.error("Missing API keys. Add GROQ_API_KEY and GOOGLE_API_KEY in the app's Secrets.")
    st.stop()


def load_file(path, suffix):
    if suffix == ".pdf":
        return PyPDFLoader(path).load()
    if suffix == ".txt":
        return TextLoader(path, autodetect_encoding=True).load()
    return Docx2txtLoader(path).load()


@st.cache_resource(show_spinner="Reading and indexing your document...", max_entries=10)
def build_retriever(file_bytes: bytes, suffix: str):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(file_bytes)
        path = f.name
    docs = load_file(path, suffix)
    chunks = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " "], chunk_size=1500, chunk_overlap=150
    ).split_documents(docs)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    store = InMemoryVectorStore.from_documents(chunks, embeddings)
    return store.as_retriever(search_kwargs={"k": 4})


@st.cache_resource
def get_llm():
    return ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_tokens=1024, max_retries=2)


def answer(question, retriever):
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    prompt = (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    return get_llm().invoke(prompt).content


uploaded_file = st.sidebar.file_uploader("Upload document", ["pdf", "docx", "txt"])

if uploaded_file is None:
    st.sidebar.warning("Upload a document", icon="⚠️")
    st.info("Upload a PDF, DOCX or TXT file in the sidebar to start chatting.")
    st.stop()

st.sidebar.success("Document uploaded", icon="✔️")

# Reset the chat when a new document is uploaded
if st.session_state.get("doc_name") != uploaded_file.name:
    st.session_state.doc_name = uploaded_file.name
    st.session_state.messages = []

suffix = os.path.splitext(uploaded_file.name)[1].lower()
retriever = build_retriever(uploaded_file.getvalue(), suffix)

for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])

if question := st.chat_input("Ask a question"):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply = answer(question, retriever)
        st.write(reply)
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply},
    ]
