import hashlib
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

load_dotenv()

st.set_page_config(page_title="RAG ChatGroq with History", page_icon="📄")
st.title("RAG ChatGroq with History")
st.write("Upload a PDF or TXT document and ask questions grounded in its content.")

def get_groq_api_key():
    """Read the key from Streamlit Secrets or environment variables."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = ""
    return secret_key or os.getenv("GROQ_API_KEY", "")

api_key = get_groq_api_key()
if not api_key:
    api_key = st.text_input("Enter your Groq API Key", type="password")

if not api_key:
    st.info("Add GROQ_API_KEY in your deployment secrets, or enter it above.")
    st.stop()

@st.cache_resource
def load_embedding_model():
    # CPU-compatible hosted embedding model; no local Ollama server is required.
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_llm(key):
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=key
    )

llm = load_llm(api_key)
embeddings = load_embedding_model()

uploaded_file = st.file_uploader(
    "Upload your document",
    type=["pdf", "txt"]
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    if st.session_state.get("file_hash") != file_hash:
        suffix = os.path.splitext(uploaded_file.name)[1].lower()
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(file_bytes)
                temp_path = temp_file.name

            if suffix == ".pdf":
                loader = PyPDFLoader(temp_path)
            elif suffix == ".txt":
                loader = TextLoader(temp_path, encoding="utf-8")
            else:
                st.error("Unsupported file type. Please upload a PDF or TXT file.")
                st.stop()

            documents = loader.load()
            if not documents:
                st.error("No readable text was found in this document.")
                st.stop()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1500,
                chunk_overlap=300
            )
            chunks = splitter.split_documents(documents)

            if not chunks:
                st.error("No text chunks could be created from this document.")
                st.stop()

            with st.spinner("Creating document embeddings..."):
                vector_store = FAISS.from_documents(
                    chunks,
                    embedding=embeddings
                )

            st.session_state.vector_store = vector_store
            st.session_state.file_hash = file_hash
            st.session_state.file_name = uploaded_file.name
            st.session_state.chat_messages = []
            st.session_state.chat_histories = {}

            st.success(
                f"Loaded {len(documents)} page(s)/document section(s) "
                f"and indexed {len(chunks)} text chunk(s)."
            )

        except Exception as error:
            st.error(f"Could not process the document: {error}")
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    if st.session_state.get("file_hash") == file_hash:
        st.caption(f"Current document: {st.session_state.get('file_name', uploaded_file.name)}")

        retriever = st.session_state.vector_store.as_retriever(
            search_kwargs={"k": 3}
        )
