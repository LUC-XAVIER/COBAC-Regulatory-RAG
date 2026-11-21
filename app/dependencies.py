from functools import lru_cache

from fastapi import Depends
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_session
from app.services.embedding import EmbeddingModel
from app.services.generator import Generator
from app.services.rag_service import RAGService
from app.services.retriever import Retriever
from app.services.storage import LocalStorage


@lru_cache
def get_embedding_model() -> EmbeddingModel:
    return EmbeddingModel(model_name=settings.EMBEDDING_MODEL)


@lru_cache
def get_storage() -> LocalStorage:
    return LocalStorage(settings.STORAGE_DIR)


@lru_cache
def get_generator() -> Generator:
    return Generator(model=settings.NVIDIA_MODEL)


def get_retriever(session: Session = Depends(get_session)) -> Retriever:
    return Retriever(session=session, embedding_model=get_embedding_model())


def get_rag_service(retriever: Retriever = Depends(get_retriever)) -> RAGService:
    return RAGService(retriever=retriever, generator=get_generator())