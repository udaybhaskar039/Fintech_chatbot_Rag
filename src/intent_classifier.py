"""Lightweight intent routing; policy retrieval remains the source of truth."""
import re

GREETINGS = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening",
             "hello finexa", "hi finexa", "hey finexa"}
POLICY_TERMS = ["policy", "pol", "kyc", "chargeback", "dispute", "duplicate transaction",
                "duplicate debit", "pos transaction", "failed payment", "auto reversal",
                "auto-refund", "refund", "transaction limit", "credit limit", "beneficiary",
                "compliance", "suspicious transaction", "high value transaction", "account closure",
                "loan emi", "emi failure", "settlement cycle", "reversal", "overdue kyc"]
FINANCIAL_TERMS = ["account", "payment", "transaction", "failed", "pending", "settlement", "bank",
                   "debit", "credit", "transfer", "balance", "withdrawal", "deposit", "customer", "money",
                   "upi", "neft", "rtgs", "imps", "merchant", "card", "fund"]


def _contains(text, terms):
    return any(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text) for term in terms)


def classify_intent(question):
    normalized = re.sub(r"\s+", " ", (question or "").lower().strip())
    if normalized in GREETINGS:
        return "greeting"
    if _contains(normalized, POLICY_TERMS):
        return "policy"
    if _contains(normalized, FINANCIAL_TERMS):
        return "financial_operations"
    return "out_of_domain"
