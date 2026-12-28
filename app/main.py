import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import admin, ask, auth, documents, ingest
from app.core.config import settings
from app.dependencies import get_embedding_model

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at server start, before any request is accepted
    logger.info("Loading embedding model (downloads it on first run)...")
    get_embedding_model()
    logger.info("Embedding model ready.")
    yield


app = FastAPI(
    title="COBAC Regulatory RAG",
    description="RAG system for COBAC, CEMAC and BEAC financial regulations",
    version="0.2.0",
    lifespan=lifespan,
)

# Cookies need an explicit list of allowed origins: browsers refuse "*" together with credentials.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-CSRF-Token"],
    expose_headers=["X-2FA-Required", "Retry-After", "Content-Disposition"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Cache-Control", "no-store")
    return response


app.include_router(auth.router, prefix="/api/v1", tags=["Auth"])
app.include_router(admin.router, prefix="/api/v1", tags=["Admin"])
app.include_router(documents.router, prefix="/api/v1", tags=["Documents"])
app.include_router(ingest.router, prefix="/api/v1", tags=["Ingest"])
app.include_router(ask.router, prefix="/api/v1", tags=["Ask"])


@app.get("/")
def root():
    return {"message": "COBAC Regulatory RAG API", "docs": "/docs"}