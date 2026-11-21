import openai
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Chunk
from app.db.session import get_session
from app.dependencies import get_rag_service
from app.schemas.ask import AskRequest, AskResponse
from app.services.rag_service import RAGService

router = APIRouter()


@router.post("/ask", response_model=AskResponse)
def ask(
    body: AskRequest,
    rag: RAGService = Depends(get_rag_service),
    session: Session = Depends(get_session),
):
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    if session.scalar(select(Chunk.id).limit(1)) is None:
        raise HTTPException(
            status_code=422,
            detail="No documents indexed yet. Please ingest PDFs first via /api/v1/ingest.",
        )

    try:
        return rag.answer(question, k=settings.TOP_K, min_score=settings.MIN_SCORE)
    except openai.OpenAIError:
        # the real reason is logged by Generator
        raise HTTPException(
            status_code=502,
            detail="The language model service is unavailable. Please try again shortly.",
        )