import os
import re
from dotenv import load_dotenv
from logger_config import get_logger

load_dotenv()
logger = get_logger("RAG")

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

try:
    from langchain.chains import RetrievalQA
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    from langchain_classic.chains import RetrievalQA
    from langchain_classic.retrievers import EnsembleRetriever

_embedding_model: HuggingFaceEmbeddings | None = None
_vector_db: Chroma | None = None
_rag_chain: RetrievalQA | None = None

PERSIST_DIRECTORY = "./chroma_db"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "rag_collection"


def get_embedding_model() -> HuggingFaceEmbeddings:
    global _embedding_model
    if _embedding_model is None:
        logger.info("Initialising HuggingFace embedding model...")
        _embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return _embedding_model


def get_vector_db() -> Chroma:
    global _vector_db
    if _vector_db is None:
        logger.info("Connecting to ChromaDB...")
        _vector_db = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embedding_model(),
            persist_directory=PERSIST_DIRECTORY,
        )
    return _vector_db


def reset_rag_engine() -> None:
    global _rag_chain
    logger.info("Resetting RAG engine.")
    _rag_chain = None


def get_rag_chain() -> RetrievalQA:
    global _rag_chain
    if _rag_chain is not None:
        return _rag_chain

    logger.info("Initializing RAG chain...")
    vector_db = get_vector_db()
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0.1,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )

    vector_retriever = vector_db.as_retriever(search_kwargs={"k": 10})

    db_data = vector_db.get()
    all_texts = db_data.get("documents", [])
    all_metadatas = db_data.get("metadatas", [])

    if all_texts:
        docs = [Document(page_content=t, metadata=m) for t, m in zip(all_texts, all_metadatas)]
        bm25_retriever = BM25Retriever.from_documents(docs)
        bm25_retriever.k = 5
        retriever = EnsembleRetriever(retrievers=[vector_retriever, bm25_retriever], weights=[0.5, 0.5])
    else:
        retriever = vector_retriever

    prompt_template = """Use the following context to answer the question. 
If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {question}

Answer:"""

    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    _rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    return _rag_chain


def delete_document_by_source(source: str) -> bool:
    try:
        get_vector_db().delete(where={"source": source})
        return True
    except Exception as e:
        logger.warning(f"Error deleting {source}: {e}")
        return False


def get_existing_file_hash(source: str) -> str | None:
    try:
        results = get_vector_db().get(where={"source": source}, limit=1)
        if results and results.get("metadatas"):
            return results["metadatas"][0].get("file_hash")
    except Exception:
        pass
    return None


def add_documents_to_db(documents: list[Document]) -> bool:
    if not documents: return False
    try:
        get_vector_db().add_documents(documents)
        return True
    except Exception as e:
        logger.error(f"Error adding docs: {e}")
        return False


def query_rag(question: str) -> dict:
    chain = get_rag_chain()
    result = chain.invoke({"query": question})
    
    # Get unique filenames from source documents
    sources = []
    for doc in result.get("source_documents", []):
        source_path = doc.metadata.get("source", "Unknown")
        name = os.path.basename(source_path)
        if name not in sources:
            sources.append(name)
            
    return {
        "answer": result["result"].strip(),
        "sources": sources
    }
