import os
import structlog
from typing import List

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings

from core.config import settings
from core.errors import ExternalServiceError

logger = structlog.get_logger(__name__)

class VectorStoreManager:
    """
    Manages the Vector Database and PyTorch Embedding models.
    Lazy loads the deep learning models (all-MiniLM-L6-v2) so the FastAPI app starts instantly,
    which is critical for Cloud Run cold-starts.
    """
    _instance = None
    _vectorstore = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(VectorStoreManager, cls).__new__(cls)
        return cls._instance

    def _initialize(self):
        """Initializes PyTorch sentence embeddings and the ChromaDB collection."""
        if self._vectorstore is not None:
            return

        try:
            logger.info("initializing_pytorch_embeddings", model_id=settings.embedding_model_id)
            # sentence-transformers uses PyTorch under the hood
            embedding_function = SentenceTransformerEmbeddings(model_name=settings.embedding_model_id)
            
            # Ensure path exists
            os.makedirs(settings.vector_db_path, exist_ok=True)
            
            logger.info("connecting_to_chromadb", path=settings.vector_db_path)
            self._vectorstore = Chroma(
                persist_directory=settings.vector_db_path,
                embedding_function=embedding_function,
                collection_name="enterprise_knowledge"
            )
        except Exception as e:
            logger.error("failed_to_initialize_vector_db", error=str(e))
            raise ExternalServiceError("Could not initialize local PyTorch/VectorDB stack.", str(e))

    def get_retriever(self, search_kwargs={"k": 3}):
        """Returns a LangChain retriever interface for the LangGraph agent."""
        self._initialize()
        return self._vectorstore.as_retriever(search_kwargs=search_kwargs)

    def add_documents(self, documents: List[Document]):
        """Ingests new documents into the local enterprise vector space."""
        self._initialize()
        self._vectorstore.add_documents(documents)
        logger.info("documents_ingested", count=len(documents))
        
vector_store_manager = VectorStoreManager()
