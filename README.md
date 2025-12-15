# Agentic QA & RAG Pipeline

![Python](https://img.shields.io/badge/Python-3.11-3776AB.svg?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)

An enterprise-grade, highly reliable **Agentic Retrieval-Augmented Generation (RAG)** pipeline designed for multi-modal question answering. Built with **FastAPI**, **LangGraph**, and **PyTorch** embeddings.

## Key Features
*   **Stateful Agentic RAG**: Uses **LangGraph** to orchestrate `Retrieve -> Grade -> (Rewrite if irrelevant) -> Generate` loops.
*   **Deep Learning Embeddings**: Leverages **PyTorch** (`sentence-transformers/all-MiniLM-L6-v2`) to embed enterprise text across a local **ChromaDB** vector store.
*   **Production API**: Exposes versioned **FastAPI** (`/v1/*`) endpoints, schema generation via **Pydantic**, and standard JSON-safe error mapping.
*   **LLM Tool Calling Reliability**: Implements LLM "repair-and-validate" loops so that Llama-class JSON hallucinations don't crash the pipeline mid-turn.
*   **GCP Cloud Run Ready**: Dockerized with lazy-loaded PyTorch weights pre-cached in the container build.

## Architecture

1.  **Ingestion Phase**: A document is submitted to the `/v1/ingest` POST route. The application chunks the text, invokes the local PyTorch `all-MiniLM-L6-v2` embedding model, and persists the vectors into a `chroma_db` collection.
2.  **Retrieval Phase**: `rag.retriever.VectorStoreManager` implements semantic search over the corpus.
3.  **Agentic Evaluation Phase**: The LangGraph state machine takes over. A Grader node (`ChatGroq`) evaluates if the matched doc actually answers the question using `in-context learning`.
4.  **Generation Phase**: If graded "yes", the agent runs the generation node summarizing the extracted context.

## Deployment to GCP Cloud Run

The provided `Dockerfile` prevents the 90MB PyTorch embedding model from re-downloading on every Cloud Run cold boot.

```bash
# Provide Google Cloud authentication
gcloud auth login
gcloud config set project [YOUR-PROJECT-ID]

# Build the container locally or via Cloud Build
gcloud builds submit --tag gcr.io/[YOUR-PROJECT-ID]/agentic-qa-rag

# Deploy to Cloud Run (Serverless)
gcloud run deploy agentic-qa-rag \\
  --image gcr.io/[YOUR-PROJECT-ID]/agentic-qa-rag \\
  --platform managed \\
  --region us-central1 \\
  --allow-unauthenticated \\
  --set-env-vars="GROQ_API_KEY=YOUR_KEY"
```

## Running Locally

1. Create a `.env` file and add your `GROQ_API_KEY`.
2. Install dependencies: `pip install -r requirements.txt`.
3. Start the Uvicorn server: `uvicorn main:app --reload`.

> Note: To test the semantic retrieval without paying for OpenAI, the vector store intentionally runs purely locally using the HuggingFace `sentence-transformers` library.
