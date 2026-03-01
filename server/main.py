import os
import hashlib
import shutil

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

from loader import process_pdf
from logger_config import setup_logging, get_logger
from rag_engine import (
    add_documents_to_db,
    delete_document_by_source,
    get_existing_file_hash,
    query_rag,
    reset_rag_engine,
)

setup_logging()
logger = get_logger("API")

app = FastAPI(title="RAG Application API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


class QuestionRequest(BaseModel):
    text: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]


def calculate_file_hash(file_path: str) -> str:
    """Returns the MD5 hex-digest for the file at *file_path*."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


@app.post("/upload", response_model=dict)
async def upload_document(file: UploadFile = File(...)):
    """Accepts a PDF, ingests it into the RAG system, and returns a status message."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        new_hash = calculate_file_hash(file_path)
        existing_hash = get_existing_file_hash(file_path)

        if existing_hash == new_hash:
            logger.info(f"'{file.filename}' already ingested with identical content. Skipping.")
            return {"message": f"File '{file.filename}' already ingested. No changes needed."}

        delete_document_by_source(file_path)

        logger.info(f"Processing upload: {file.filename}")
        chunks = process_pdf(file_path, file_hash=new_hash)

        if not add_documents_to_db(chunks):
            raise HTTPException(status_code=500, detail="Failed to ingest document into vector database.")

        reset_rag_engine()
        logger.info(f"Successfully ingested {len(chunks)} chunks from '{file.filename}'.")
        return {"message": f"Successfully ingested {len(chunks)} chunks from '{file.filename}'."}

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Unexpected error during upload of '{file.filename}': {exc}")
        raise HTTPException(status_code=500, detail=f"An error occurred: {exc}")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QuestionRequest):
    """Answers a question based on the ingested documents."""
    try:
        logger.info(f"Question received: {request.text!r}")
        result = query_rag(request.text)
        logger.info("Answer generated successfully.")
        return QueryResponse(answer=result["answer"], sources=result["sources"])
    except Exception as exc:
        logger.error(f"Error during query: {exc}")
        raise HTTPException(status_code=500, detail=f"An error occurred during query: {exc}")


@app.get("/")
async def root():
    return {"message": "RAG Application API is running."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
