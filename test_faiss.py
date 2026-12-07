"""Legacy filename retained for existing commands; verifies PGVector pipeline setup."""
from src.rag_pipeline import create_rag_pipeline

if __name__ == "__main__":
    rag = create_rag_pipeline()
    print("Finexa PGVector is ready. Retrieved index test:")
    for item in rag.retrieve("Explain the failed payment policy"):
        doc = item["document"]
        print(doc.metadata.get("policy_id"), doc.metadata.get("policy_title"))
