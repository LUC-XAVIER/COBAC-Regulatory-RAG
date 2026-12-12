from typing import Annotated

import openai
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.auth_deps import get_current_user
from app.core.config import settings
from app.db.models import Chunk, User
from app.db.session import get_session
from app.dependencies import get_rag_service
from app.schemas.ask import AskRequest, AskResponse
from app.services.auth_service import audit
from app.services.rag_service import RAGService

router = APIRouter()


@router.post("/ask", response_model=AskResponse)
def ask(
    body: AskRequest,
    request: Request,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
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
        result = rag.answer(question, k=settings.TOP_K, min_score=settings.MIN_SCORE)
    except openai.OpenAIError:
        audit(session, "ask_failed", request=request, user=user, detail={"reason": "llm_unavailable"})
        session.commit()
        # the real reason is logged by Generator
        raise HTTPException(
            status_code=502,
            detail="The language model service is unavailable. Please try again shortly.",
        ) from None

    audit(session, "ask_query", request=request, user=user, detail={"citation_count": len(result.citations)})
    session.commit()
    return result