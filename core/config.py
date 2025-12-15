import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    """
    Application settings, loaded from environment variables or .env file.
    Cloud Run environments pass config via env vars flawlessly.
    """
    app_name: str = "Agentic QA and RAG Pipeline"
    environment: str = Field(default="development", description="dev, staging, or prod")
    
    # LLM Settings
    groq_api_key: str = Field(
        default="", 
        description="Groq API Key for Llama generation models. Leave empty to fail safely."
    )
    model_name: str = Field(default="llama3-8b-8192")
    temperature: float = Field(default=0.0)
    
    # Vector DB / Retrieval Settings
    vector_db_path: str = Field(default="./chroma_db", description="Path to local ChromaDB persistence")
    embedding_model_id: str = Field(default="all-MiniLM-L6-v2", description="PyTorch / SentenceTransformers model id")
    
    # Logging
    log_level: str = Field(default="INFO")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

def get_settings() -> Settings:
    return Settings()

settings = get_settings()
