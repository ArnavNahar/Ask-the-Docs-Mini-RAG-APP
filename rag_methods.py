import streamlit as st
import os
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.embeddings import HuggingFaceEmbeddings


def stream_llm_response(llm_stream, messages):
    """
    Stream the response from the LLM.
    """
    full_response = ""
    for chunk in llm_stream.stream(messages):
        full_response += chunk.content
        yield full_response
    st.session_state.messages.append({"role": "assistant", "content": full_response})


# --- RAG Backend with FAISS ---

def load_documents(file_paths, links):
    """
    Load documents from PDF, TXT files and web links,
    then split them into smaller chunks.
    """
    docs = []

    # Load local files
    for path in file_paths:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(path)
        elif ext == ".txt":
            loader = TextLoader(path)
        else:
            continue
        docs.extend(loader.load())

    # Load web links
    for link in links:
        loader = WebBaseLoader(link)
        docs.extend(loader.load())

    # ✅ Always split after loading
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = text_splitter.split_documents(docs)

    return split_docs


def create_faiss_index(documents):
    """
    Create a FAISS index from a list of documents
    using HuggingFace embeddings (free, no quota issues).
    """
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Docs are already split in load_documents
    faiss_index = FAISS.from_documents(documents, embeddings)
    return faiss_index


def get_retriever(faiss_index):
    """Get retriever from FAISS index."""
    return faiss_index.as_retriever()


def answer_with_rag(query, retriever, llm=None):
    """
    Answer a query using RAG (retrieval-augmented generation).
    """
    if llm is None:
        llm = OpenAI(temperature=0)

    relevant_docs = retriever.get_relevant_documents(query)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    if isinstance(llm, ChatGoogleGenerativeAI):
        # Provide context for Gemini to answer
        return f"Context:\n{context}\n\nQuestion: {query}"
    else:
        qa_chain = RetrievalQA.from_chain_type(llm, retriever=retriever)
        return qa_chain.run(query)


def save_faiss_index(faiss_index, index_dir="faiss_index"):
    """Save FAISS index to disk."""
    os.makedirs(index_dir, exist_ok=True)
    faiss_index.save_local(index_dir)
    return index_dir


def load_faiss_index(directory="faiss_index"):
    """Load FAISS index from disk using HuggingFace embeddings."""
    if not os.path.exists(directory):
        return None
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    faiss_index = FAISS.load_local(directory, embeddings)
    return faiss_index
