"""One-time/manual incremental index build for the Finexa policy PDFs."""
from dotenv import load_dotenv
load_dotenv()
from src.document_loader import load_documents
from src.embedding_model import get_embedding_model
from src.rag_pipeline import split_policy_documents, initialize_gemini_vector_store

if __name__ == "__main__":
    pages = load_documents()
    chunks = split_policy_documents(pages)
    print(f"Prepared {len(chunks)} chunks for indexing.")
    embeddings = get_embedding_model()
    initialize_gemini_vector_store(chunks, embeddings)
    print("Finexa PGVector indexing completed.")
