"""Backward-compatible entry point; the project now indexes Supabase PGVector, not FAISS."""
from build_index import *

if __name__ == "__main__":
    pages = load_documents()
    chunks = split_policy_documents(pages)
    print(f"Prepared {len(chunks)} chunks for PGVector.")
    embeddings = get_embedding_model()
    store = initialize_gemini_vector_store(chunks, embeddings)
    print("PGVector index build completed.")
