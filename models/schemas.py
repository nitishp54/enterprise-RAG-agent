from pydantic import BaseModel, Field
from typing import List, Optional

class ChatRequest(BaseModel):
    query: str = Field(..., description="The user's query or question.")
    session_id: Optional[str] = Field(default=None, description="Optional session string for context memory")

class DocumentMetadata(BaseModel):
    source: str = Field(default="unknown")
    title: str = Field(default="untitled")

class IngestRequest(BaseModel):
    content: str = Field(..., description="The raw text content to ingest into the vector database.")
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)

class ChatResponse(BaseModel):
    answer: str = Field(..., description="The generated answer from the Agentic RAG pipeline.")
    sources: List[DocumentMetadata] = Field(default_factory=list, description="Documents retrieved and used to generate the answer.")
    steps_taken: List[str] = Field(default_factory=list, description="Steps the LangGraph agent took (e.g., retrieve -> grade -> rewrite -> generate).")
