from fastapi import FastAPI, Depends, Request
import structlog
from langchain_core.documents import Document

from models.schemas import ChatRequest, ChatResponse, IngestRequest, DocumentMetadata
from core.errors import app_error_handler, AppError
from rag.retriever import vector_store_manager

logger = structlog.get_logger(__name__)

# FastAPI Application
app = FastAPI(
    title="Agentic QA & RAG Pipeline",
    description="Enterprise-grade RAG and Agentic AI workflow via FastAPI and LangGraph.",
    version="1.0.0"
)

# Exception Middleware for standardized JSON-safe errors
app.add_exception_handler(AppError, app_error_handler)

@app.on_event("startup")
async def startup_event():
    """
    On startup, optionally warm lazy-loaded modules (like pulling the PyTorch embedding 
    model into memory) to avoid latency penalties on the first request in Cloud Run.
    Configured to fail-open so the web server boots even if vector DB is empty.
    """
    logger.info("server_startup_sequence_initiated")
    try:
        # Pre-heat PyTorch embedding model
        vector_store_manager._initialize()
        logger.info("pytorch_embeddings_warmed_up")
    except Exception as e:
        logger.warning("pre_heat_failed_will_lazy_load", error=str(e))

@app.get("/health")
def health_check():
    """GCP Cloud Run health check endpoint."""
    return {"status": "healthy"}

@app.post("/v1/ingest", status_code=201)
def ingest_document(request: IngestRequest):
    """
    Store raw text into ChromaDB using PyTorch embeddings for semantic search.
    """
    logger.info("document_ingest_request", title=request.metadata.title)
    doc = Document(
        page_content=request.content,
        metadata={"source": request.metadata.source, "title": request.metadata.title}
    )
    vector_store_manager.add_documents([doc])
    return {"message": "Document successfully embedded and stored."}

@app.post("/v1/chat", response_model=ChatResponse)
def run_agentic_workflow(request: ChatRequest):
    """
    Executes the multi-turn LangGraph Agent:
    1. Retreives document chunks via PyTorch embeddings
    2. LLM tool-calling grades relevance (repair-and-validate schema)
    3. In-context learning RAG answer generation
    """
    from agent.graph import get_agent
    
    agent = get_agent()
    logger.info("running_langgraph_agent", query=request.query)
    
    initial_state = {"question": request.query, "documents": [], "steps": [], "generation": ""}
    
    # Run the graph compiled by LangGraph
    final_state = agent.app.invoke(initial_state)
    
    # Map back to Pydantic Response Schema
    sources = []
    # Simplified mapping for demonstration: 
    # Real apps would extract actual matched metadata from the retriever output
    for i, doc in enumerate(final_state.get("documents", [])):
        sources.append(DocumentMetadata(source=f"doc_chunk_{i}", title="Retrieved Knowledge"))
        
    generation = final_state.get("generation", "I'm sorry, no relevant information was found.")
    
    return ChatResponse(
        answer=generation,
        sources=sources,
        steps_taken=final_state.get("steps", [])
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8080, workers=1)
