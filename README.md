# 📚 Multi-Doc RAG Chatbot

AI-powered chatbot that lets you upload multiple PDFs and chat across all of them simultaneously using RAG (Retrieval-Augmented Generation).

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red)

## 🚀 Features

- 📂 Upload multiple PDFs at once
- 🧠 Conversational memory — ask follow-up questions naturally
- 🔍 FAISS vector search with metadata filtering per document
- 📎 Source citations — shows which document and page each answer came from
- ⚡ Fast chunking with RecursiveCharacterTextSplitter

## 🧠 What You Learn

| Topic | Concept |
|-------|---------|
| RAG | Multi-source retrieval-augmented generation |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Store | FAISS with metadata |
| Memory | ConversationBufferMemory for follow-up questions |
| LangChain | ConversationalRetrievalChain |

## 🛠️ Tech Stack

- **LLM**: GPT-4o-mini (OpenAI)
- **Embeddings**: text-embedding-3-small
- **Vector Store**: FAISS
- **Framework**: LangChain
- **UI**: Streamlit
- **PDF Parsing**: PyPDF2

## ⚙️ Setup

```bash
# 1. Clone the repo
git clone https://github.com/pramod019g-oss/multi-doc-rag.git
cd multi-doc-rag

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your API key
cp .env.example .env
# Edit .env and add your OpenAI API key

# 4. Run the app
streamlit run app.py
```

## 💡 How It Works

```
PDFs → PyPDF2 (text extraction)
     → RecursiveCharacterTextSplitter (chunking)
     → OpenAI Embeddings (vectorization)
     → FAISS (storage + similarity search)
     → ConversationalRetrievalChain (QA with memory)
     → Streamlit UI (chat interface)
```

## 📁 Project Structure

```
multi-doc-rag/
├── app.py           # Streamlit UI
├── rag_engine.py    # Vectorstore + QA chain logic
├── requirements.txt
├── .env.example
└── README.md
```

## 🗺️ Part of 30 AI Projects Series

This is **Project 4/30** in the [AI Engineer Projects](https://github.com/pramod019g-oss) series covering all major AI engineering topics.

| # | Project | Topic |
|---|---------|-------|
| 01 | [Resume Analyzer](https://github.com/pramod019g-oss/resume-analyzer) | Prompt engineering |
| 02 | [YouTube Summarizer](https://github.com/pramod019g-oss/youtube-summarizer) | Summarization |
| 03 | [PDF Chat RAG](https://github.com/pramod019g-oss/pdf-chat-rag) | Basic RAG |
| 04 | Multi-Doc RAG Chatbot ← you are here | Multi-source RAG + memory |
