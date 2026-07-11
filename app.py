import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

st.title("📄 Basic RAG PDF Chatbot")

loader = PyPDFLoader("sample.pdf")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.from_documents(docs, embeddings)

llm = ChatOllama(model="llama3.2")

question = st.text_input("Ask a question")

if question:

    retrieved_docs = db.similarity_search(question, k=3)

    context = ""

    for doc in retrieved_docs:
        context += doc.page_content + "\n"

    prompt = f"""
Answer using the context only.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    st.write("### Answer")
    st.write(response.content)