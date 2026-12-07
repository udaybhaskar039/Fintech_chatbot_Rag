"""Gemini embedding configuration for the Finexa PGVector index."""
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def get_embedding_model():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in environment variables.")
    model = GoogleGenerativeAIEmbeddings(
        model=os.getenv("GOOGLE_EMBEDDING_MODEL", "gemini-embedding-001"),
        google_api_key=api_key,
        output_dimensionality=int(os.getenv("EMBEDDING_DIMENSION", "3072")),
    )
    actual_dimension = len(model.embed_query("Finexa financial policy embedding check"))
    expected = int(os.getenv("EMBEDDING_DIMENSION", "3072"))
    if actual_dimension != expected:
        raise ValueError(f"Embedding dimension mismatch: expected {expected}, got {actual_dimension}")
    print(f"Gemini embeddings ready ({actual_dimension} dimensions).")
    return model
