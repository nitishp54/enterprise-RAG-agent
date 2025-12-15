import structlog
from typing import Dict, TypedDict, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

from core.config import settings
from rag.retriever import vector_store_manager

logger = structlog.get_logger(__name__)

# --- State Definition ---
class AgentState(TypedDict):
    """The graph state holding the query, retrieved documents, and generated answer."""
    question: str
    generation: str
    documents: List[str]
    steps: List[str]

# --- Pydantic Schema for Grader ---
class RelevanceScore(BaseModel):
    """Binary score for relevance check."""
    binary_score: str = Field(description="Relevance score 'yes' or 'no'")

# --- Node Implementation ---
class AgenticRAG:
    """Encapsulates the LangGraph agent for Advanced RAG."""
    
    def __init__(self):
        # We fail gracefully if no API key is provided, allowing the API to run but not predict
        self.llm = ChatGroq(
            api_key=settings.groq_api_key or "DUMMY",
            model_name=settings.model_name,
            temperature=settings.temperature
        )
        self.retriever = vector_store_manager.get_retriever()
        
        # Build the graph mapping
        self.workflow = StateGraph(AgentState)
        self._build_graph()

    def _build_graph(self):
        """Constructs the nodes and edges of the StateMachine."""
        # Define nodes
        self.workflow.add_node("retrieve", self.retrieve_node)
        self.workflow.add_node("grade_documents", self.grade_documents_node)
        self.workflow.add_node("generate", self.generate_node)
        
        # Build edges
        self.workflow.set_entry_point("retrieve")
        self.workflow.add_edge("retrieve", "grade_documents")
        
        # Conditional edge from grade to either rewrite or generate
        self.workflow.add_conditional_edges(
            "grade_documents",
            self.decide_to_generate,
            {
                "generate": "generate",
                "not_relevant": END, # In a full system, this would loop back to a query rewrite node
            }
        )
        self.workflow.add_edge("generate", END)
        
        # Compile
        self.app = self.workflow.compile()

    # --- Node Functions ---
    def retrieve_node(self, state: AgentState):
        """Retrieves documents from the vector store based on semantic search."""
        question = state["question"]
        logger.info("agent_step_retrieve", question=question)
        
        docs = self.retriever.invoke(question)
        doc_contents = [d.page_content for d in docs]
        
        steps = state.get("steps", [])
        steps.append("retrieve")
        return {"documents": doc_contents, "question": question, "steps": steps}

    def grade_documents_node(self, state: AgentState):
        """Uses LLM to evaluate if the retrieved documents actually answer the question."""
        question = state["question"]
        documents = state["documents"]
        steps = state.get("steps", [])
        steps.append("grade_documents")
        
        logger.info("agent_step_grade", doc_count=len(documents))
        
        if not documents:
            return {"documents": [], "question": question, "steps": steps}

        # System prompt for LLM grader
        system = """You are a grader assessing relevance of a retrieved document to a user question.
        If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant.
        Output 'yes' if relevant, 'no' if not."""
        
        grade_prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("human", "Retrieved document: \\n\\n {document} \\n\\n User question: {question}"),
        ])
        
        # Use Langchain's with_structured_output to force Pydantic schema return
        # This handles the "repair_and_validate" gracefully by enforcing output format natively via Groq Tool Calling
        structured_llm_grader = self.llm.with_structured_output(RelevanceScore)
        grader_chain = grade_prompt | structured_llm_grader

        filtered_docs = []
        for doc in documents:
            try:
                score = grader_chain.invoke({"question": question, "document": doc})
                if score.binary_score.lower() == "yes":
                    filtered_docs.append(doc)
            except Exception as e:
                logger.warning("grader_failed", error=str(e), doc_preview=doc[:50])
                # Fail open to avoid breaking execution if LLM fails schema constraint
                filtered_docs.append(doc)

        return {"documents": filtered_docs, "question": question, "steps": steps}

    def generate_node(self, state: AgentState):
        """Generates the final answer using the filtered context."""
        question = state["question"]
        documents = state["documents"]
        steps = state.get("steps", [])
        steps.append("generate")
        
        logger.info("agent_step_generate", relevant_doc_count=len(documents))
        
        context = "\\n\\n".join(documents)
        system = "You are an assistant for enterprise question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know."
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("human", "Question: {question}\\nContext: {context}")
        ])
        
        rag_chain = prompt | self.llm
        try:
            response = rag_chain.invoke({"context": context, "question": question})
            return {"documents": documents, "question": question, "generation": response.content, "steps": steps}
        except Exception as e:
            logger.error("generation_failed", error=str(e))
            return {"documents": documents, "question": question, "generation": "Error: Unable to generate response.", "steps": steps}

    def decide_to_generate(self, state: AgentState):
        """Conditional routing logic."""
        filtered_documents = state["documents"]
        if not filtered_documents:
            logger.info("decision_route", route="not_relevant (No docs passed grader)")
            return "not_relevant"
        else:
            logger.info("decision_route", route="generate")
            return "generate"

# Global lazy-initialized instance
_agent_instance = None

def get_agent() -> AgenticRAG:
    """Lazy loads the agent topology."""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = AgenticRAG()
    return _agent_instance
