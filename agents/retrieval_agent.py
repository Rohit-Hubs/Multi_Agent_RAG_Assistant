def retrieve(state: dict) -> dict:
    """
    Retrieval Agent logic:
    Given a query in the state, fetches relevant document chunks using Hybrid Search.
    """
    query = state["question"]
    faiss_store = state.get("faiss_store")
    bm25_retriever = state.get("bm25_retriever")
    
    docs = []
    
    # 1. FAISS Semantic Search
    if faiss_store:
        faiss_retriever = faiss_store.as_retriever(search_kwargs={"k": 3})
        faiss_docs = faiss_retriever.invoke(query)
        docs.extend(faiss_docs)
        
    # 2. BM25 Keyword Search
    if bm25_retriever:
        bm25_retriever.k = 3
        bm25_docs = bm25_retriever.invoke(query)
        docs.extend(bm25_docs)
        
    # 3. Deduplicate
    unique_docs = {}
    for doc in docs:
        # Use page_content as a simple uniqueness key
        if doc.page_content not in unique_docs:
            unique_docs[doc.page_content] = doc
            
    # Sort or limit to top-k if necessary. We'll return all unique for better context
    final_docs = list(unique_docs.values())
    
    return {"context": final_docs}
