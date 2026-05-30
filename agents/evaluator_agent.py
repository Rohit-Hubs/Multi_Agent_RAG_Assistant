import os
from langchain_groq import ChatGroq
from utils.prompts import EVALUATOR_PROMPT

def evaluate_response(state: dict) -> dict:
    """
    Evaluator Agent logic:
    Evaluates the generated answer against the context and question.
    """
    question = state["question"]
    context_docs = state["context"]
    answer = state["answer"]
    
    if not os.getenv("GROQ_API_KEY"):
        return {"evaluation": "Evaluation skipped (No Groq API Key)."}
    
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant", 
        temperature=0, 
        groq_api_key=os.getenv("GROQ_API_KEY")
    )
    
    # Format the context
    context_text = "\n\n".join([doc.page_content for doc in context_docs])
    
    chain = EVALUATOR_PROMPT | llm
    
    response = chain.invoke({
        "context": context_text, 
        "question": question,
        "answer": answer
    })
    
    return {"evaluation": response.content}
