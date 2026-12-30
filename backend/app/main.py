from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.rag.service import RAGService


app = FastAPI(
    title="DevSpark RAG Knowledge Assistant",
    description="An AI-powered document question-answering application using RAG.",
    version="1.0.0",
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=10)


class SourceItem(BaseModel):
    source_id: int
    source: str
    page_number: int | str
    distance: float | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


@lru_cache
def get_rag_service() -> RAGService:
    return RAGService()


@app.get("/")
def home():
    return {
        "message": "Welcome to DevSpark RAG Knowledge Assistant",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "DevSpark RAG Backend",
    }


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    try:
        return get_rag_service().answer_question(
            question=question,
            k=payload.k,
        )
    except Exception as error:
        print(f"RAG request failed: {error}")
        raise HTTPException(
            status_code=502,
            detail="RAG service could not generate an answer. Check the backend terminal.",
        ) from error