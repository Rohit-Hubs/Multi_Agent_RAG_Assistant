from typing import TypedDict, Any
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from agents.retrieval_agent import retrieve
from agents.response_agent import generate_response
from agents.evaluator_agent import evaluate_response

class GraphState(TypedDict):
    """
    Represents the state of our graph.
    """
    question: str
    chat_history: str
    faiss_store: Any
    bm25_retriever: Any
    context: list[Document]
    answer: str
    evaluation: str

def create_workflow() -> StateGraph:
    """
    Creates and compiles the LangGraph workflow.
    """
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate_response)
    workflow.add_node("evaluate", evaluate_response)
    
    # Build graph
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "evaluate")
    workflow.add_edge("evaluate", END)
    
    # Compile
    app = workflow.compile()
    
    return app
