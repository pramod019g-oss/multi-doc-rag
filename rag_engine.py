import os
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.schema import HumanMessage, AIMessage


def build_vectorstore(uploaded_files):
    """Read PDFs, chunk text, embed and store in FAISS."""
    all_chunks = []
    all_metadatas = []
    doc_names = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    for file in uploaded_files:
        reader = PdfReader(file)
        doc_names.append(file.name)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if not text.strip():
                continue
            chunks = splitter.split_text(text)
            for chunk in chunks:
                all_chunks.append(chunk)
                all_metadatas.append({
                    "doc": file.name,
                    "page": page_num + 1
                })

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_texts(
        texts=all_chunks,
        embedding=embeddings,
        metadatas=all_metadatas
    )
    return vectorstore, doc_names


def get_answer(question: str, vectorstore, chat_history: list):
    """Run conversational RAG and return answer + source metadata."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # Convert chat history to LangChain message format
    lc_history = []
    for msg in chat_history:
        if msg["role"] == "user":
            lc_history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_history.append(AIMessage(content=msg["content"]))

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )
    for i in range(0, len(lc_history) - 1, 2):
        memory.save_context(
            {"input": lc_history[i].content},
            {"answer": lc_history[i + 1].content if i + 1 < len(lc_history) else ""}
        )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        output_key="answer"
    )

    result = chain.invoke({"question": question})

    answer = result["answer"]
    sources = []
    seen = set()
    for doc in result.get("source_documents", []):
        key = (doc.metadata.get("doc", ""), doc.metadata.get("page", ""))
        if key not in seen:
            seen.add(key)
            sources.append({
                "doc": doc.metadata.get("doc", "Unknown"),
                "page": doc.metadata.get("page", "?")
            })

    return answer, sources
