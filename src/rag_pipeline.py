
"""Advanced, source-grounded RAG pipeline for Finexa financial policies.

Architecture:
PDF -> policy-aware chunks -> Gemini embeddings -> Supabase PGVector
-> multi-query retrieval -> lightweight lexical reranking -> grounded Groq answer.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import create_engine, text

from src.document_loader import load_documents
from src.embedding_model import get_embedding_model
from src.intent_classifier import classify_intent
from src.vector_store import get_database_url

load_dotenv()

SCHEMA_NAME = os.getenv("PGVECTOR_SCHEMA", "finexa_gemini")
TABLE_NAME = os.getenv("PGVECTOR_TABLE", "finexa_policy_embeddings")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "3072"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "12"))
FINAL_K = int(os.getenv("FINAL_K", "5"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))

POLICY_ID_RE = re.compile(r"\bPOL\d{3}\b", re.I)
POLICY_START_RE = re.compile(
    r"(?=\n\s*\d+\.\s*.+?\nPolicy ID\s*\n?\s*POL\d{3}\b)",
    re.I | re.S,
)


def _normalize_db_url(url: str, driver: str) -> str:
    """Convert common postgres URLs to the SQLAlchemy driver URL."""
    url = url.strip()
    url = re.sub(r"^postgres://", "postgresql://", url)
    url = re.sub(r"^postgresql\+[^:]+://", "postgresql://", url)
    return url.replace(
        "postgresql://",
        f"postgresql+{driver}://",
        1,
    )


def get_sync_database_url() -> str:
    return _normalize_db_url(get_database_url(), "psycopg")


def get_async_database_url() -> str:
    return _normalize_db_url(get_database_url(), "asyncpg")


def _clean_text(value: str) -> str:
    value = value.replace("\x00", " ")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _parse_policy_section(
    section: str,
    source: str,
    page: int,
) -> Document | None:
    """Turn one handbook policy block into a metadata-rich Document."""

    section = _clean_text(section)

    id_match = POLICY_ID_RE.search(section)

    if not id_match:
        return None

    policy_id = id_match.group(0).upper()

    title_match = re.search(
        r"^\s*\d+\.\s*(.+?)\s*\nPolicy ID",
        section,
        re.S,
    )

    if not title_match:
        title_match = re.search(
            r"\n\s*(.+?)\s*\nPolicy ID",
            section,
            re.S,
        )

    title = (
        _clean_text(title_match.group(1))
        if title_match
        else policy_id
    )

    def field(label: str, next_labels: list[str]) -> str:
        if next_labels:
            next_group = "|".join(
                re.escape(x) for x in next_labels
            )
            pattern = (
                rf"{re.escape(label)}\s*\n"
                rf"(.*?)(?=\n(?:{next_group})\b|$)"
            )
        else:
            pattern = rf"{re.escape(label)}\s*\n(.*)$"

        match = re.search(pattern, section, re.I | re.S)

        return (
            _clean_text(match.group(1))
            if match
            else ""
        )

    category = field(
        "Category",
        [
            "Compliance",
            "Audit frequency",
            "Enforcement",
            "CSV instances",
            "Policy Question",
            "Policy Content",
        ],
    )

    question = field(
        "Policy Question",
        ["Policy Content", "Policy Action"],
    )

    content = field(
        "Policy Content",
        ["Policy Action"],
    )

    action = field(
        "Policy Action (Supplementary)",
        [],
    )

    invalid = {
        "",
        "redacted",
        "[redacted]",
        "n/a",
        "na",
        "none",
        "null",
        "not available",
    }

    if content.strip().lower() in invalid:
        return None

    body = (
        f"Policy ID: {policy_id}\n"
        f"Policy Name: {title}\n"
        f"Category: {category or 'Not specified'}\n"
        f"Policy Question: {question or 'Not specified'}\n"
        f"Policy Content: {content}\n"
        f"Policy Action (Supplementary): "
        f"{action or 'Not specified'}"
    )

    return Document(
        page_content=body,
        metadata={
            "policy_id": policy_id,
            "policy_title": title,
            "category": category,
            "source": source,
            "page": page,
            "document_type": "financial_policy",
        },
    )


def split_policy_documents(
    pages: list[Document],
) -> list[Document]:
    """Extract individual policy records and split long documents."""

    policies: list[Document] = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\nPolicy Content:",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    for page_doc in pages:
        raw = _clean_text(page_doc.page_content or "")

        if not raw:
            continue

        source = str(
            (page_doc.metadata or {}).get("source", "unknown")
        )

        page = int(
            (page_doc.metadata or {}).get("page", 0)
        ) + 1

        if POLICY_ID_RE.search(raw) and "Policy Content" in raw:
            sections = POLICY_START_RE.split(raw)

            for section in sections:
                if not POLICY_ID_RE.search(section):
                    continue

                doc = _parse_policy_section(
                    section,
                    source,
                    page,
                )

                if doc:
                    chunks = (
                        splitter.split_documents([doc])
                        if len(doc.page_content) > CHUNK_SIZE
                        else [doc]
                    )

                    for chunk_index, chunk in enumerate(chunks):
                        chunk.metadata.update(doc.metadata)
                        chunk.metadata["chunk_index"] = chunk_index
                        policies.append(chunk)

        else:
            generic = Document(
                raw,
                metadata={
                    **(page_doc.metadata or {}),
                    "source": source,
                    "page": page,
                    "document_type": "reference_document",
                },
            )

            policies.extend(
                splitter.split_documents([generic])
            )

    unique: dict[str, Document] = {}

    for doc in policies:
        fingerprint = hashlib.sha256(
            (
                doc.page_content
                + json.dumps(
                    doc.metadata,
                    sort_keys=True,
                    default=str,
                )
            ).encode()
        ).hexdigest()

        unique[fingerprint] = doc

    return list(unique.values())


def _document_fingerprint(document: Document) -> str:
    raw = (
        document.page_content
        + json.dumps(
            document.metadata or {},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


def _document_id(document: Document) -> str:
    raw = (
        document.page_content
        + json.dumps(
            document.metadata or {},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
    )

    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, raw)
    )


def initialize_gemini_vector_store(
    documents: list[Document],
    embedding_model: Any,
):
    """Connect to Supabase PGVector and add missing chunks."""

    if not documents:
        raise ValueError(
            "No usable documents found. Check the PDFs in data/raw."
        )

    # Sync connection: used for schema and existing-row checks.
    sync_engine = create_engine(
        get_sync_database_url(),
        pool_pre_ping=True,
    )

    try:
        with sync_engine.begin() as conn:

            conn.execute(
                text(
                    f'CREATE SCHEMA IF NOT EXISTS "{SCHEMA_NAME}"'
                )
            )

            table_exists = (
                conn.execute(
                    text("SELECT to_regclass(:name)"),
                    {"name": f"{SCHEMA_NAME}.{TABLE_NAME}"},
                ).scalar()
                is not None
            )

            if table_exists:

                dimension = conn.execute(
                    text(
                        """
                        SELECT format_type(atttypid, atttypmod)
                        FROM pg_attribute
                        WHERE attrelid = to_regclass(:name)
                        AND attname = 'embedding'
                        AND NOT attisdropped
                        """
                    ),
                    {"name": f"{SCHEMA_NAME}.{TABLE_NAME}"},
                ).scalar()

                if (
                    dimension
                    and dimension != f"vector({EMBEDDING_DIMENSION})"
                ):
                    raise ValueError(
                        "PGVector dimension mismatch: "
                        f"expected vector({EMBEDDING_DIMENSION}), "
                        f"got {dimension}."
                    )

                rows = conn.execute(
                    text(
                        f'SELECT content, langchain_metadata '
                        f'FROM "{SCHEMA_NAME}"."{TABLE_NAME}"'
                    )
                ).fetchall()

                existing = set()

                for content, metadata in rows:

                    if isinstance(metadata, str):
                        try:
                            metadata = json.loads(metadata)
                        except json.JSONDecodeError:
                            metadata = {}

                    existing.add(
                        hashlib.sha256(
                            (
                                content
                                + json.dumps(
                                    metadata or {},
                                    sort_keys=True,
                                    ensure_ascii=False,
                                    default=str,
                                )
                            ).encode()
                        ).hexdigest()
                    )

            else:
                existing = set()

    finally:
        sync_engine.dispose()

    # Async PGEngine: disable prepared-statement caching
    # because Supabase transaction pooler uses PgBouncer.
    from langchain_postgres import PGEngine, PGVectorStore

    pg_engine = PGEngine.from_connection_string(
        url=get_async_database_url(),
        connect_args={
            "statement_cache_size": 0,
        },
    )

    if not table_exists:
        pg_engine.init_vectorstore_table(
            table_name=TABLE_NAME,
            vector_size=EMBEDDING_DIMENSION,
            schema_name=SCHEMA_NAME,
            content_column="content",
            embedding_column="embedding",
            metadata_json_column="langchain_metadata",
            id_column="langchain_id",
            overwrite_existing=False,
        )

    store = PGVectorStore.create_sync(
        engine=pg_engine,
        embedding_service=embedding_model,
        table_name=TABLE_NAME,
        schema_name=SCHEMA_NAME,
        content_column="content",
        embedding_column="embedding",
        metadata_json_column="langchain_metadata",
        id_column="langchain_id",
    )

    new_docs = [
        doc
        for doc in documents
        if _document_fingerprint(doc) not in existing
    ]

    if new_docs:
        store.add_documents(
            documents=new_docs,
            ids=[
                _document_id(doc)
                for doc in new_docs
            ],
        )

        print(
            f"Indexed {len(new_docs)} new chunks; "
            f"skipped {len(documents) - len(new_docs)} existing chunks."
        )

    else:
        print(
            f"All {len(documents)} chunks are already indexed."
        )

    return store


def _expand_queries(question: str) -> list[str]:
    """Deterministic query expansion."""

    variants = [question]
    q = question.lower()

    replacements = {
        "money not received":
            "funds debited but beneficiary not credited",

        "double debit":
            "duplicate transaction secondary debit refund",

        "money deducted":
            "customer account debited auto reversal refund",

        "upi failed":
            "failed UPI transaction remitter debit auto reversal",

        "kyc":
            "KYC verification periodic refresh account freeze officially valid documents",

        "chargeback":
            "card dispute chargeback evidence transaction reversal",
    }

    for phrase, expansion in replacements.items():
        if phrase in q:
            variants.append(
                f"{question}. Related terms: {expansion}"
            )

    policy_id = POLICY_ID_RE.search(question)

    if policy_id:
        variants.append(
            f"financial policy details for {policy_id.group(0).upper()}"
        )

    return list(dict.fromkeys(variants))[:3]


def _lexical_score(
    question: str,
    doc: Document,
) -> float:
    q_terms = set(
        re.findall(r"[a-z0-9]{3,}", question.lower())
    )

    d_terms = set(
        re.findall(r"[a-z0-9]{3,}", doc.page_content.lower())
    )

    overlap = len(q_terms & d_terms) / max(1, len(q_terms))

    policy_id = POLICY_ID_RE.search(question)

    id_boost = (
        1.0
        if policy_id
        and doc.metadata.get("policy_id", "").upper()
        == policy_id.group(0).upper()
        else 0.0
    )

    return overlap + id_boost * 2.0


class FinexaRAG:

    def __init__(
        self,
        vector_store: Any,
        llm: Any,
    ):
        self.vector_store = vector_store
        self.llm = llm

    def retrieve(
        self,
        question: str,
    ) -> list[dict[str, Any]]:

        candidates: dict[
            str,
            tuple[Document, float]
        ] = {}

        for query in _expand_queries(question):

            try:
                results = (
                    self.vector_store.similarity_search_with_score(
                        query,
                        k=RETRIEVAL_K,
                    )
                )

            except TypeError:
                results = [
                    (doc, 0.0)
                    for doc in self.vector_store.similarity_search(
                        query,
                        k=RETRIEVAL_K,
                    )
                ]

            for doc, distance in results:

                key = _document_fingerprint(doc)

                if (
                    key not in candidates
                    or float(distance) < candidates[key][1]
                ):
                    candidates[key] = (
                        doc,
                        float(distance),
                    )

        ranked = []

        for doc, distance in candidates.values():

            ranked.append(
                {
                    "document": doc,
                    "distance": distance,
                    "lexical_score": _lexical_score(
                        question,
                        doc,
                    ),
                }
            )

        ranked.sort(
            key=lambda x: (
                -x["lexical_score"],
                x["distance"],
            )
        )

        return ranked[:FINAL_K]

    def answer_with_sources(
        self,
        question: str,
    ) -> dict[str, Any]:

        intent = classify_intent(question)

        if intent == "greeting":
            return {
                "answer": (
                    "Hello! I’m Finexa, your financial policy assistant. "
                    "Ask me about payments, refunds, KYC, disputes, "
                    "transfers, or other policies."
                ),
                "sources": [],
                "intent": intent,
            }

        if intent == "out_of_domain":
            return {
                "answer": (
                    "I can help with questions related to the financial "
                    "policies available in the Finexa knowledge base. "
                    "Please ask a fintech or financial-policy question."
                ),
                "sources": [],
                "intent": intent,
            }

        retrieved = self.retrieve(question)

        if not retrieved:
            return {
                "answer": (
                    "I do not have enough information in the available "
                    "financial policy documents to answer this question reliably."
                ),
                "sources": [],
                "intent": intent,
            }

        context_parts = []
        sources = []

        for item in retrieved:

            doc = item["document"]
            meta = doc.metadata or {}

            citation = (
                f"{meta.get('policy_id', 'Reference')} — "
                f"{meta.get('policy_title', 'Reference document')}"
            )

            context_parts.append(
                f"SOURCE: {citation}\n"
                f"PAGE: {meta.get('page', 'unknown')}\n"
                f"CONTENT:\n{doc.page_content}"
            )

            sources.append(
                {
                    "policy_id": meta.get("policy_id"),
                    "policy_title": meta.get("policy_title"),
                    "source": meta.get("source"),
                    "page": meta.get("page"),
                    "distance": round(item["distance"], 5),
                }
            )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
You are Finexa, a careful financial policy assistant.

Answer ONLY from the supplied retrieved source context.
Do not use outside knowledge or invent policy IDs, timelines,
fees, rules, exceptions, or regulatory claims.

Use Policy Content as the primary authority.
Policy Action (Supplementary) is an operational hint,
not a replacement for Policy Content.

If sources conflict or do not fully answer the question,
state the limitation clearly.

If the evidence is insufficient, say exactly:
'I do not have enough information in the available financial policy
documents to answer this question reliably.'

Explain the relevant rule in clear customer-friendly language.
Include the applicable policy ID and policy name.
Cite sources inline as [POLxxx — Policy Name].
Distinguish policy requirements from suggested next steps.
""",
                ),
                (
                    "human",
                    """
QUESTION:
{question}

RETRIEVED SOURCE CONTEXT:
{context}

Write a concise, accurate answer with citations.
""",
                ),
            ]
        )

        response = (
            prompt | self.llm
        ).invoke(
            {
                "question": question,
                "context": "\n\n---\n\n".join(context_parts),
            }
        )

        answer = (
            response.content
            if hasattr(response, "content")
            else str(response)
        )

        return {
            "answer": answer,
            "sources": sources,
            "intent": intent,
        }

    def __call__(self, question: str) -> str:
        return self.answer_with_sources(question)["answer"]


def create_rag_pipeline() -> FinexaRAG:

    print("Loading financial policy documents...")

    pages = load_documents()

    documents = split_policy_documents(pages)

    print(
        f"Prepared {len(documents)} policy/reference chunks."
    )

    embedding_model = get_embedding_model()

    vector_store = initialize_gemini_vector_store(
        documents,
        embedding_model,
    )

    groq_key = os.getenv("GROQ_API_KEY")

    if not groq_key:
        raise ValueError(
            "GROQ_API_KEY not found in environment variables."
        )

    llm = ChatGroq(
        model=os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-20b",
        ),
        temperature=0,
        api_key=groq_key,
        max_retries=2,
    )

    print("Finexa RAG pipeline initialized successfully.")

    return FinexaRAG(
        vector_store,
        llm,
    )

