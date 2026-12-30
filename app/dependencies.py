from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_session
from app.services.embedding import EmbeddingModel
from app.services.generator import Generator
from app.services.intent_router import IntentRouter
from app.services.query_rewriter import QueryRewriter
from app.services.rag_service import RAGService
from app.services.retriever import Retriever
from app.services.storage import Storage, build_storage


@lru_cache
def get_embedding_model() -> EmbeddingModel:
    return EmbeddingModel(model_name=settings.EMBEDDING_MODEL)


@lru_cache
def get_storage() -> Storage:
    return build_storage(settings)


@lru_cache
def get_generator() -> Generator:
    return Generator(model=settings.NVIDIA_MODEL)


@lru_cache
def get_intent_router() -> IntentRouter:
    return IntentRouter(
        model=settings.INTENT_MODEL,
        timeout=settings.INTENT_TIMEOUT_SECONDS,
    )


@lru_cache
def get_query_rewriter() -> QueryRewriter:
    return QueryRewriter(
        model=settings.INTENT_MODEL,
        timeout=settings.INTENT_TIMEOUT_SECONDS,
    )


def get_retriever(session: Annotated[Session, Depends(get_session)]) -> Retriever:
    return Retriever(session=session, embedding_model=get_embedding_model())


def get_rag_service(retriever: Annotated[Retriever, Depends(get_retriever)]) -> RAGService:
    return RAGService(
        retriever=retriever,
        generator=get_generator(),
        intent_router=get_intent_router(),
        query_rewriter=get_query_rewriter(),
    )
