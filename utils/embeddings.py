from langchain_huggingface import HuggingFaceEmbeddings

def get_embeddings():
    """
    Initializes and returns the HuggingFace embeddings model.
    Using all-MiniLM-L6-v2 as it is fast and efficient for standard RAG tasks.
    """
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
