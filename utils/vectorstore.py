import os
import pickle
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from utils.embeddings import get_embeddings

def get_vectorstore(persist_dir: str = "data") -> tuple[FAISS | None, BM25Retriever | None]:
    """
    Loads the FAISS vectorstore and BM25 retriever from disk if they exist.
    """
    embeddings = get_embeddings()
    index_path = os.path.join(persist_dir, "index.faiss")
    bm25_path = os.path.join(persist_dir, "bm25.pkl")
    
    vectorstore = None
    bm25 = None
    
    if os.path.exists(index_path):
        try:
            vectorstore = FAISS.load_local(persist_dir, embeddings, allow_dangerous_deserialization=True)
        except Exception as e:
            print(f"Error loading FAISS index: {e}")
            
    if os.path.exists(bm25_path):
        try:
            with open(bm25_path, "rb") as f:
                bm25 = pickle.load(f)
        except Exception as e:
            print(f"Error loading BM25 index: {e}")
            
    return vectorstore, bm25

def create_and_save_stores(documents, persist_dir: str = "data") -> tuple[FAISS, BM25Retriever]:
    """
    Creates a new FAISS vectorstore and BM25 retriever from documents and saves them to disk.
    """
    if not os.path.exists(persist_dir):
        os.makedirs(persist_dir)
        
    # Create FAISS
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(persist_dir)
    
    # Create BM25
    bm25 = BM25Retriever.from_documents(documents)
    with open(os.path.join(persist_dir, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25, f)
        
    return vectorstore, bm25
