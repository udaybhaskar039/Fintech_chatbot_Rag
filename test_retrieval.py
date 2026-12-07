"""Smoke-test retrieval from the configured Supabase PGVector index."""
from dotenv import load_dotenv
load_dotenv()
from src.rag_pipeline import create_rag_pipeline

if __name__ == "__main__":
    rag = create_rag_pipeline()
    for question in [
        "What happens if a customer is debited twice for one transaction?",
        "When will failed UPI money be refunded?",
        "What happens if the beneficiary bank is offline?",
        "What is the KYC verification process?",
        "How long does a merchant refund take?",
    ]:
        print("\nQUESTION:", question)
        for item in rag.retrieve(question):
            doc = item["document"]
            print(doc.metadata.get("policy_id"), doc.metadata.get("policy_title"),
                  "distance=", round(item["distance"], 5))
