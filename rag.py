import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAI
from langchain_classic.chains.retrieval_qa.base import RetrievalQA

# Load & split the document in chunks
loader = TextLoader("notes.txt")
documents = loader.load()

text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20)

docs = text_splitter.split_documents(documents)

# Create embeddings & vector DB
# API key is loaded from OPENAI_API_KEY environment variable
embeddings = OpenAIEmbeddings()

vectorstore = FAISS.from_documents(docs, embeddings)

# Create the RAG chain
llm = OpenAI(temperature=0)

qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())

# Ask a question
query = "What is RAG?"
result = qa_chain.run(query)

print(result)
