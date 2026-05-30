from utils.loader import load_documents
from utils.splitter import split_documents
from utils.vectorstore import create_and_save_stores
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

def run_ingestion(docs_dir: str = "uploaded_docs", persist_dir: str = "data") -> tuple[int, FAISS | None, BM25Retriever | None]:
    """
    Ingestion Agent logic:
    Loads documents, chunks them, and stores them in FAISS & BM25.
    Returns (num_docs, vectorstore, bm25_retriever).
    """
    # 1. Load documents
    docs = load_documents(docs_dir)
    if not docs:
        return 0, None, None
    
    # 2. Chunk documents
    chunks = split_documents(docs)
    
    # 3. Create and store embeddings in FAISS and BM25
    vectorstore, bm25 = create_and_save_stores(chunks, persist_dir)
    
    return len(docs), vectorstore, bm25
