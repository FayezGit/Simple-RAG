from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import os

# Configuration (Matching your rag_engine.py)
PERSIST_DIRECTORY = "./chroma_db"
COLLECTION_NAME = "rag_collection"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

def check_chunks():
    print(f"--- Checking ChromaDB Collections in {PERSIST_DIRECTORY} ---")
    
    if not os.path.exists(PERSIST_DIRECTORY):
        print(f"Error: Directory '{PERSIST_DIRECTORY}' does not exist. Have you uploaded any documents yet?")
        return

    # Initialize Embeddings
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    # Initialize Vector Store
    try:
        vector_db = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=embeddings
        )

        # Get all stored data
        # Note: .get() retrieves ids, documents, and metadatas
        data = vector_db.get()
        
        ids = data.get('ids', [])
        documents = data.get('documents', [])
        metadatas = data.get('metadatas', [])

        total_chunks = len(ids)
        print(f"Total chunks found: {total_chunks}")
        print("-" * 40)

        if total_chunks == 0:
            print("The collection is empty. Please upload a PDF file first.")
            return

        # Display first 5 chunks as a sample
        sample_size = min(5, total_chunks)
        print(f"Displaying a sample of {sample_size} chunks:\n")

        for i in range(sample_size):
            source = metadatas[i].get('source', 'Unknown Source')
            page = metadatas[i].get('page', 'N/A')
            content = documents[i].strip()
            
            # Print chunk details
            print(f"Chunk #{i+1}")
            print(f"Source: {os.path.basename(source)} (Page: {page})")
            print(f"ID: {ids[i]}")
            print(f"Content (first 200 chars): {content[:200]}...")
            print("-" * 20)

    except Exception as e:
        print(f"An error occurred while accessing ChromaDB: {e}")

if __name__ == "__main__":
    check_chunks()
