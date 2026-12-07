# Finexa Advanced RAG (Gemini + Supabase PGVector + Groq)

## What changed

- Policy-aware PDF parsing: handbook policy records are separated and tagged with policy ID, name, category, source file and page.
- Redacted/empty policy content is excluded from indexing.
- Recursive chunking is applied to long reference content; concise policy records remain intact.
- Gemini `gemini-embedding-001` embeddings are checked against the configured vector dimension.
- Supabase PGVector uses a dedicated schema/table. Existing matching chunks are skipped; the table is not dropped or overwritten.
- Query expansion runs a small set of deterministic fintech variants, then merges retrieval candidates.
- Lightweight lexical reranking helps exact policy IDs and terminology rank higher.
- Groq answers only from retrieved source context and cites policy IDs/names. Policy Content is primary; Policy Action is supplementary.
- `/chat/advanced` returns source metadata in addition to the answer. `/chat` remains compatible with simple clients.

## Setup

1. Use Python 3.11–3.13 in a clean virtual environment.
2. Install dependencies: `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set `GROQ_API_KEY`, `GOOGLE_API_KEY`, and `DATABASE_URL`.
4. Keep source PDFs under `data/raw/`.
5. Start the API: `uvicorn api:app --host 0.0.0.0 --port 8000`.
6. Or start Streamlit: `streamlit run app/chatbot.py`.

The first startup embeds and indexes any missing chunks. Subsequent startups compare fingerprints and skip already indexed chunks.

## API examples

`POST /chat`

```json
{"question":"What happens if a customer is debited twice for one transaction?"}
```

`POST /chat/advanced` returns `answer`, `sources`, and `intent`.

## Important operational notes

- This handbook is the source of truth for this chatbot, not an independent validation of regulatory requirements. Do not present its contents as legal advice or as independently verified regulatory guidance.
- Existing PGVector tables are preserved. If you change embedding model or vector dimensions, create a new table/schema and re-index rather than altering a live table in place.
- Never commit `.env`, API keys, or database passwords.
- Restrict `CORS_ORIGINS` to the actual frontend origin before production.
- Add authentication and per-user authorization before exposing customer-specific financial data. This project currently answers from the shared policy knowledge base only.
