import logging
from typing import Annotated

import openai
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.auth_deps import get_current_user
from app.core.config import settings
from app.core.security import audit_hmac
from app.db.models import Chunk, User
from app.db.session import get_session
from app.dependencies import get_rag_service
from app.schemas.ask import AskRequest, AskResponse
from app.services.auth_service import audit
from app.services.rag_service import RAGService
from app.services.rate_limit import build_rate_limiter, rate_limit_key

logger = logging.getLogger("uvicorn.error")

router = APIRouter()

ask_limiter = build_rate_limiter(limit=settings.ASK_RATE_LIMIT_PER_MINUTE, window_seconds=60)


def _record_audit(
    session: Session,
    action: str,
    *,
    request: Request,
    user: User,
    detail: dict,
    swallow_errors: bool = False,
) -> None:
    try:
        audit(
            session,
            action,
            request=request,
            user=user,
            detail=detail,
        )
        session.commit()
    except Exception:
        if not swallow_errors:
            raise
        session.rollback()
        logger.exception("Failed to commit %s audit record", action)


@router.post("/ask", response_model=AskResponse)
def ask(
    body: AskRequest,
    request: Request,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
):
    limit_key = rate_limit_key(request, user=user)
    if not ask_limiter.allow(limit_key):
        _record_audit(
            session,
            "ask_rate_limited",
            request=request,
            user=user,
            detail={"reason": "rate_limit_exceeded"},
            swallow_errors=True,
        )
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please try again shortly.",
            headers={"Retry-After": str(ask_limiter.retry_after(limit_key))},
        )

    question = body.question.strip()
    if not question:
        _record_audit(
            session,
            "ask_rejected",
            request=request,
            user=user,
            detail={"reason": "empty_question"},
            swallow_errors=True,
        )
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    if session.scalar(select(Chunk.id).limit(1)) is None:
        _record_audit(
            session,
            "ask_rejected",
            request=request,
            user=user,
            detail={"reason": "no_documents"},
            swallow_errors=True,
        )
        raise HTTPException(
            status_code=422,
            detail=(
                "No documents indexed yet. "
                "Please ingest PDFs first via /api/v1/ingest."
            ),
        )

    try:
        result = rag.answer(question, k=settings.TOP_K, min_score=settings.MIN_SCORE)
    except openai.OpenAIError:
        _record_audit(
            session,
            "ask_failed",
            request=request,
            user=user,
            detail={
                "reason": "llm_unavailable",
                "question_length": len(question),
                "question_hmac": audit_hmac(question, settings.AUDIT_HMAC_KEY),
            },
            swallow_errors=True,
        )
        # the real reason is logged by Generator
        raise HTTPException(
            status_code=502,
            detail=(
                "The language model service is unavailable. "
                "Please try again shortly."
            ),
        ) from None
    except Exception:
        # Clear any aborted SQL transaction before recording the audit row.
        session.rollback()
        _record_audit(
            session,
            "ask_failed",
            request=request,
            user=user,
            detail={"reason": "internal_error"},
            swallow_errors=True,
        )
        raise

    # Fail closed: do not return an unaudited regulatory answer.
    _record_audit(
        session,
        "ask_query",
        request=request,
        user=user,
        detail={
            "citation_count": len(result.citations),
            "question_length": len(question),
            "question_hmac": audit_hmac(question, settings.AUDIT_HMAC_KEY),
        },
    )
    return result
