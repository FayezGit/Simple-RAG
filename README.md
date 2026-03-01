# Simple RAG Application

A lightweight Retrieval-Augmented Generation (RAG) application designed for efficient document querying. This system allows users to upload PDF documents and ask questions based on their content, leveraging hybrid search and semantic processing for accurate responses.

## Core Features

- **Hybrid Search**: Combines vector-based similarity search (ChromaDB) with keyword-based retrieval (BM25) using an ensemble retriever.
- **Semantic Chunking**: Utilizes `SemanticChunker` from LangChain to break down documents based on semantic meaning rather than fixed character limits, preserving context.
- **Source Attribution**: Provides the specific filenames used to generate each response.
- **Section Filtering**: Automatically detects and excludes bibliography/reference sections during ingestion to improve signal-to-noise ratio.
- **Fast Inference**: Uses the Groq API (Llama 3.1 8B) for high-speed response generation.

---

## Backend Architecture

The backend is built with **Python 3.10+** and **FastAPI**, serving as the core engine for document processing and retrieval.

### Key Components

1.  **API Layer (`main.py`)**:
    - Built with FastAPI.
    - Endpoints for PDF upload (`/upload`) and querying (`/ask`).
    - Implements file hashing to prevent redundant ingestion of identical documents.

2.  **RAG Engine (`rag_engine.py`)**:
    - **Embeddings**: Uses HuggingFace's `all-MiniLM-L6-v2` for generating dense vector representations.
    - **Vector Store**: ChromaDB manages the persistent storage of document embeddings.
    - **Retriever**: An `EnsembleRetriever` merges results from ChromaDB (vector) and BM25 (keyword) with equal weights (0.5 each).
    - **LLM**: Integrates Groq's `llama-3.1-8b-instant` through LangChain's `ChatGroq` interface.

3.  **Document Loader (`loader.py`)**:
    - Uses `PyMuPDFLoader` for high-performance PDF parsing.
    - Implements regex-based filtering to skip "References", "Bibliography", and "Related Works" sections.
    - Employs `SemanticChunker` for context-aware text splitting.

---

## Project Structure

```text
simple-rag/
├── client/                 # React + Vite Frontend
│   └── src/                # UI components and logic
├── server/                 # Python FastAPI Backend
│   ├── main.py             # API Entry point
│   ├── rag_engine.py       # Core RAG and Retrieval logic
│   ├── loader.py           # PDF processing and chunking
│   ├── chroma_db/          # Persistent vector database storage
│   ├── requirements.txt    # Python dependencies
│   └── .env                # Environment variables (API Keys)
└── README.md
```

---

## Getting Started

### Prerequisites
- Python 3.10 or higher
- Node.js & npm
- A [Groq API Key](https://console.groq.com/)

### 1. Backend Setup
Navigate to the `server` directory:
```bash
cd server
pip install -r requirements.txt
```
Create a `.env` file in the `server` directory and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```
Run the backend server:
```bash
python main.py
```
The API will be available at `http://localhost:8000`.

### 2. Frontend Setup
Navigate to the `client` directory:
```bash
cd client
npm install
```
Start the development server:
```bash
npm run dev
```
The application will be accessible at `http://localhost:5173`.

---

## Technical Details

- **Search Weights**: The ensemble retriever is currently configured with a 50/50 split between vector similarity and BM25 keyword matching.
- **Chunking Strategy**: Semantic chunking is used with a `percentile` breakpoint threshold to ensure that text segments are coherent.
- **Persistence**: ChromaDB stores all data locally in the `chroma_db` directory, allowing the system to retain knowledge across restarts.
