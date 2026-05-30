# IntelliAgent - Multi-Agent RAG Knowledge Assistant

IntelliAgent is a production-quality Retrieval-Augmented Generation (RAG) system built with LangGraph, Streamlit, FAISS, BM25, and Groq LLMs. It allows users to upload documents (PDF/TXT) and query them with natural language, receiving cited answers.

## Features
- **Multi-Agent Workflow**: Ingestion, Retrieval, Response, and Evaluation agents using LangGraph.
- **Hybrid Search**: Combines FAISS (Semantic) and BM25 (Keyword) for superior retrieval.
- **Conversational Memory**: Remembers past context in your chat.
- **Docker Support**: Easily run the entire app using Docker Compose.
- **Page-Level Citations**: Precisely quotes the source filename and page number.

## Setup Instructions

### Option 1: Docker (Recommended)
1. Ensure Docker Desktop is running.
2. Add your Groq API key to a `.env` file based on `.env.example`.
3. Run the following command:
   ```bash
   docker-compose up --build
   ```
4. Access the app at `http://localhost:8501`.

### Option 2: Local Setup
1. **Clone or Download the Repository**

2. **Create a Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**
   - Copy `.env.example` to a new file named `.env`
   - Add your Groq API key:
     ```
     GROQ_API_KEY=your_actual_api_key_here
     ```

5. **Run the Application**
   ```bash
   streamlit run app.py
   ```

## Architecture Map
- `app.py`: Streamlit entry point.
- `agents/`: Contains the LangGraph agent logic.
- `graph/`: Contains the LangGraph workflow definition.
- `utils/`: Helpers for splitting, loading, embeddings, and vector stores.
- `uploaded_docs/`: Automatically created to store uploaded files.
- `data/`: Automatically created to persist the FAISS & BM25 indexes.
