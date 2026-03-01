import os
import re

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.documents import Document
from logger_config import get_logger

logger = get_logger("Loader")

_STOP_PATTERNS = [
    r"^\s*REFERENCES\s*$",
    r"^\s*BIBLIOGRAPHY\s*$",
    r"^\s*\d*\.?\s*REFERENCES\s*$",
]

_SKIP_PATTERNS = [
    r"^\s*RELATED\s*WORKS?\s*$",
    r"^\s*\d*\.?\s*RELATED\s*WORKS?\s*$",
    r"^\s*LITERATURE\s*REVIEW\s*$",
]


def _matches_any(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text, re.MULTILINE) for p in patterns)


def process_pdf(file_path: str, file_hash: str | None = None) -> list[Document]:
    """
    Loads a PDF, filters out reference/related-work sections,
    and splits the remaining pages into semantic chunks.
    """
    logger.info(f"Loading PDF: {file_path}")
    documents: list[Document] = PyMuPDFLoader(file_path).load()

    filtered_docs: list[Document] = []
    for doc in documents:
        content_upper = doc.page_content.upper().strip()

        if _matches_any(_STOP_PATTERNS, content_upper):
            logger.info(f"Reached References section at page {doc.metadata.get('page')}. Stopping.")
            break

        if _matches_any(_SKIP_PATTERNS, content_upper):
            logger.info(f"Skipping Related Works page {doc.metadata.get('page')}.")
            continue

        filtered_docs.append(doc)

    if not filtered_docs:
        logger.warning("All pages were filtered out — reverting to the full document.")
        filtered_docs = documents

    from rag_engine import get_embedding_model

    logger.info(f"Splitting {len(filtered_docs)} page(s) into semantic chunks...")
    text_splitter = SemanticChunker(
        get_embedding_model(),
        breakpoint_threshold_type="percentile",
    )
    chunks: list[Document] = text_splitter.split_documents(filtered_docs)

    if file_hash:
        for chunk in chunks:
            chunk.metadata["file_hash"] = file_hash

    logger.info(f"Chunking complete — {len(chunks)} semantic chunk(s) created.")
    return chunks
