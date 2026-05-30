import os
from langchain_groq import ChatGroq
from utils.prompts import RAG_PROMPT

def generate_response(state: dict) -> dict:
    """
    Response Agent logic:
    Takes the retrieved context and question to generate a grounded answer using Groq LLM.
    """
    question = state["question"]
    context_docs = state["context"]
    chat_history = state.get("chat_history", "")
    
    # Initialize Groq LLM
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant", 
        temperature=0, 
        groq_api_key=os.getenv("GROQ_API_KEY")
    )
    
    # Format the context
    context_text = ""
    for idx, doc in enumerate(context_docs):
        source = doc.metadata.get('source', 'Unknown source')
        # PyMuPDF adds 'page' metadata to documents. TXTs might not have it.
        page = doc.metadata.get('page', '')
        page_str = f", Page: {page + 1}" if page != '' else ""
        context_text += f"[Citation: {source}{page_str}]\n{doc.page_content}\n\n"
        
    if not context_text:
        context_text = "No relevant context found in the uploaded documents."
        
    # Chain: Prompt | LLM
    chain = RAG_PROMPT | llm
    
    response = chain.invoke({
        "context": context_text, 
        "question": question,
        "chat_history": chat_history
    })
    
    return {"answer": response.content}
