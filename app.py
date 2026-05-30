import os
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from graph.workflow import create_workflow
from agents.ingestion_agent import run_ingestion
from utils.vectorstore import get_vectorstore

# Setup Streamlit page
st.set_page_config(page_title="IntelliAgent - RAG Assistant", page_icon="", layout="wide")

# Ensure required directories exist
os.makedirs("uploaded_docs", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Custom Styling (Minimal so as not to break dark mode)
st.markdown("""
<style>
    .main-title {
        font-weight: bold;
    }
    .sidebar-title {
        font-weight: bold;
        font-size: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-title'> IntelliAgent - Multi-Agent RAG Assistant</h1>", unsafe_allow_html=True)
st.markdown("Upload documents in the sidebar and ask questions to get cited answers.")

# Initialize Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "app_workflow" not in st.session_state:
    st.session_state.app_workflow = create_workflow()
if "faiss_store" not in st.session_state or "bm25_retriever" not in st.session_state:
    faiss_store, bm25_retriever = get_vectorstore("data")
    st.session_state.faiss_store = faiss_store
    st.session_state.bm25_retriever = bm25_retriever

# Sidebar for Ingestion
with st.sidebar:
    st.markdown("<div class='sidebar-title'>📂 Document Management</div>", unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader("Upload PDFs or TXTs", type=["pdf", "txt"], accept_multiple_files=True)
    
    if st.button("Ingest Documents", type="primary"):
        if not uploaded_files:
            st.warning("Please upload at least one file first.")
        else:
            with st.spinner("Processing documents..."):
                # Save uploaded files locally
                for file in uploaded_files:
                    file_path = os.path.join("uploaded_docs", file.name)
                    with open(file_path, "wb") as f:
                        f.write(file.getbuffer())
                
                # Run Ingestion
                try:
                    num_docs, new_faiss, new_bm25 = run_ingestion("uploaded_docs", "data")
                    st.session_state.faiss_store = new_faiss
                    st.session_state.bm25_retriever = new_bm25
                    st.success(f"Successfully processed and indexed {num_docs} document(s)!")
                except Exception as e:
                    st.error(f"Error during ingestion: {e}")

# Check for API Key
if not os.getenv("GROQ_API_KEY"):
    st.warning("⚠️ GROQ_API_KEY is not set in the .env file. Responses will fail.")

# Chat Interface
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "context" in msg and msg["context"]:
            with st.expander(" View Source Citations"):
                st.write(msg["context"])
        if "evaluation" in msg and msg["evaluation"]:
            with st.expander(" View Response Evaluation"):
                st.write(msg["evaluation"])

# User Input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Display user query
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Store user query in history
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Format chat history for the graph
                chat_history_str = ""
                for msg in st.session_state.chat_history[:-1]: # Exclude the current prompt
                    role = "User" if msg["role"] == "user" else "Assistant"
                    chat_history_str += f"{role}: {msg['content']}\n"
                
                # Run graph
                app = st.session_state.app_workflow
                inputs = {
                    "question": prompt,
                    "chat_history": chat_history_str,
                    "faiss_store": st.session_state.faiss_store,
                    "bm25_retriever": st.session_state.bm25_retriever
                }
                result = app.invoke(inputs)
                
                answer = result.get("answer", "No answer generated.")
                context = result.get("context", [])
                evaluation = result.get("evaluation", "")
                
                # Format context for expander
                context_display = ""
                for doc in context:
                    src = doc.metadata.get('source', 'Unknown source')
                    page = doc.metadata.get('page', '')
                    page_str = f", Page: {page + 1}" if page != '' else ""
                    context_display += f"**Source**: {src}{page_str}\n\n**Content**: {doc.page_content}\n\n---\n"
                
                st.markdown(answer)
                
                if context_display:
                    with st.expander(" View Source Citations"):
                        st.markdown(context_display)
                
                if evaluation:
                    with st.expander(" View Response Evaluation"):
                        st.markdown(evaluation)
                
                # Store assistant response in history
                st.session_state.chat_history.append({
                    "role": "assistant", 
                    "content": answer,
                    "context": context_display,
                    "evaluation": evaluation
                })
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
