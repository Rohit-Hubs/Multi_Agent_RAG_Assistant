import os
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_core.documents import Document

def load_documents(directory_path: str) -> list[Document]:
    """
    Loads PDF and TXT documents from the specified directory.
    """
    documents = []
    if not os.path.exists(directory_path):
        return documents

    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if filename.endswith(".pdf"):
            loader = PyMuPDFLoader(file_path)
            documents.extend(loader.load())
        elif filename.endswith(".txt"):
            loader = TextLoader(file_path, encoding='utf-8')
            documents.extend(loader.load())
            
    # Ensure source metadata contains filename for citations
    for doc in documents:
        if 'source' in doc.metadata:
            doc.metadata['source'] = os.path.basename(doc.metadata['source'])
            
    return documents
