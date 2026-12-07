"""FastAPI service for the Finexa advanced RAG assistant."""
from contextlib import asynccontextmanager
from pathlib import Path
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

from src.rag_pipeline import create_rag_pipeline  # noqa: E402

rag_pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_pipeline
    required = ["GROQ_API_KEY", "GOOGLE_API_KEY", "DATABASE_URL"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError("Missing environment variables: " + ", ".join(missing))
    print("Starting Finexa Advanced RAG API...")
    rag_pipeline = create_rag_pipeline()
    print("Finexa Advanced RAG initialized.")
    yield
    rag_pipeline = None
    print("Finexa RAG API stopped.")


app = FastAPI(
    title="Finexa Advanced RAG API",
    description="Source-grounded financial policy assistant using Gemini, Supabase PGVector and Groq.",
    version="2.0.0",
    lifespan=lifespan,
)

origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)


@app.get("/")
def root():
    return {"message": "Finexa Advanced RAG API", "status": "running", "version": "2.0.0"}


@app.get("/health")
def health():
    return {"status": "running", "rag_initialized": rag_pipeline is not None}


@app.post("/chat")
def chat(request: ChatRequest):
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized")
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    try:
        result = rag_pipeline.answer_with_sources(question)
        return {"success": True, "question": question, "answer": result["answer"]}
    except Exception:
        # Detailed exception information belongs in server logs, not API responses.
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Unable to generate an answer")


@app.post("/chat/advanced")
def chat_advanced(request: ChatRequest):
    """Return answer plus source metadata for clients that display citations."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized")
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    try:
        result = rag_pipeline.answer_with_sources(question)
        return {"success": True, "question": question, **result}
    except Exception:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Unable to generate an answer")
