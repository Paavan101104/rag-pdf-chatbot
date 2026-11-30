---
title: RAG ChatGroq with History
emoji: 📄
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# RAG ChatGroq with History

Upload a PDF or TXT document and ask questions using a retrieval-augmented generation (RAG) pipeline.

The application uses:
- Streamlit for the interface
- LangChain for document loading, splitting, retrieval, and chat history
- HuggingFace `sentence-transformers/all-MiniLM-L6-v2` for embeddings
- FAISS for in-memory vector similarity search
- Groq for language-model responses

## Configuration

Set the following secret in your Space settings:

- `GROQ_API_KEY`

Do not commit `.env` or API keys to this repository.

## Run

The Space uses the Docker SDK. The Dockerfile installs `requirements.txt` and starts Streamlit on port `7860`.
