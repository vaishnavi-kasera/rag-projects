import streamlit as st
import os
import time
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain

# --------------------------------------------------
# ENV SETUP
# --------------------------------------------------
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise RuntimeError("❌ GROQ_API_KEY not set in environment")


# --------------------------------------------------
# VECTOR STORE (CACHED)
# --------------------------------------------------
@st.cache_resource
def create_vector_store():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    loader = PyPDFLoader("data/resume.pdf")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    final_docs = splitter.split_documents(docs)

    vectors = FAISS.from_documents(final_docs, embeddings)
    return vectors


# --------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------
st.set_page_config(page_title="RAG with Groq", layout="wide")
st.title("🔍 RAG Demo – Groq + Ollama + FAISS")

# Load vectors once
if "vectors" not in st.session_state:
    with st.spinner("📦 Building vector store (first time only)..."):
        st.session_state.vectors = create_vector_store()

# --------------------------------------------------
# LLM + PROMPT
# --------------------------------------------------
llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.3-70b-versatile")

prompt_template = ChatPromptTemplate.from_template(
    """You are a knowledgeable assistant answering questions based exclusively on provided documents.

TASK:
- Answer the user's question using ONLY the provided context/documents.

CONTEXT CONSTRAINTS:
- Answer ONLY using the provided context/documents
- Do NOT use external knowledge or assumptions
- If information is not in the context, clearly state: "This information is not available in the provided documents."

RESPONSE FORMAT:
- Be concise and direct (2-3 sentences minimum, but be comprehensive)
- Use bullet points for lists or multiple items
- Cite the relevant section from the context when possible
- Maintain technical terminology from the source material

Context:
{context}

User Question:
{input}

Answer:"""
)

document_chain = create_stuff_documents_chain(llm, prompt_template)

retriever = st.session_state.vectors.as_retriever(search_kwargs={"k": 3})

retrieval_chain = create_retrieval_chain(retriever, document_chain)

# --------------------------------------------------
# USER INPUT
# --------------------------------------------------
user_prompt = st.text_input("💬 Ask a question from the knowledge base")

if user_prompt:
    start_time = time.process_time()

    with st.spinner("🤖 Thinking..."):
        response = retrieval_chain.invoke({"input": user_prompt})

    end_time = time.process_time()

    # --------------------------------------------------
    # ANSWER
    # --------------------------------------------------
    st.subheader("✅ Answer")
    st.write(response["answer"])

    st.success(f"⏱ Response time: {round(end_time - start_time, 2)} seconds")

    # --------------------------------------------------
    # SOURCE DOCUMENTS
    # --------------------------------------------------
    with st.expander("📚 Retrieved Context (Source Chunks)"):
        for i, doc in enumerate(response["context"], 1):
            st.markdown(f"**Chunk {i}**")
            st.write(doc.page_content[:600] + "...")
            st.markdown("---")
