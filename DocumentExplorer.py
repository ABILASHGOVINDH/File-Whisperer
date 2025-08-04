import os
import streamlit as st
import pickle
import time

from langchain_groq import ChatGroq
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader, TextLoader, CSVLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 🔐 Paste your Groq API key directly here
GROQ_API_KEY=your_api_key_here


# ✅ Set page title and assistant name
st.set_page_config(page_title="🧠 DocuBrain: Smart Research Assistant", layout="wide")
st.title("📑 DocuBrain: Ask Questions from Files or URLs")
st.caption("Upload documents or paste URLs. Ask anything from them!")

file_path = "faiss_store_groq.pkl"

# ✅ Use Groq LLM
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama3-70b-8192",  # or "llama3-70b-8192"
    temperature=0.7,
    max_tokens=512
)

# Sidebar for input type
st.sidebar.header("📂 Input Data")
input_mode = st.sidebar.radio("Choose input type:", ["URLs", "Upload Files"])
uploaded_files = []
urls = []

if input_mode == "URLs":
    for i in range(3):
        url = st.sidebar.text_input(f"URL {i + 1}")
        urls.append(url)
    process_clicked = st.sidebar.button("🚀 Process URLs")
else:
    uploaded_files = st.sidebar.file_uploader("Upload docs or CSV", type=['pdf', 'csv', 'txt'], accept_multiple_files=True)
    process_clicked = st.sidebar.button("🚀 Process Uploaded Files")

main_placeholder = st.empty()

if process_clicked:
    main_placeholder.info("🚧 Loading data...")

    all_docs = []

    # Load from URLs
    if input_mode == "URLs":
        loader = UnstructuredURLLoader(urls=urls)
        all_docs = loader.load()

    # Load from uploaded files
    else:
        for uploaded_file in uploaded_files:
            file_ext = uploaded_file.name.split('.')[-1].lower()
            with open(f"temp.{file_ext}", "wb") as f:
                f.write(uploaded_file.getbuffer())

            if file_ext == "csv":
                loader = CSVLoader(file_path=f"temp.{file_ext}")
            else:
                loader = TextLoader(file_path=f"temp.{file_ext}")
            all_docs.extend(loader.load())

    # Split text
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    split_docs = splitter.split_documents(all_docs)

    # ✅ Use HuggingFaceEmbeddings (free)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(split_docs, embeddings)

    # Save to file
    with open(file_path, "wb") as f:
        pickle.dump(vectorstore, f)

    main_placeholder.success("✅ Documents indexed successfully!")

# Input box for questions
query = st.text_input("🔍 Ask a question based on uploaded/linked content:")
if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)
            chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=vectorstore.as_retriever())

        with st.spinner("🧠 Thinking..."):
            result = chain({"question": query}, return_only_outputs=True)

        st.header("📝 Answer")
        st.write(result["answer"])

        sources = result.get("sources", "")
        if sources:
            st.subheader("🔗 Sources")
            for source in sources.split("\n"):
                st.markdown(f"- {source}")
