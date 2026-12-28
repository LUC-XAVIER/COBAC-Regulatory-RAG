import hashlib
import inspect
import logging
import re
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import get_args

import numpy as np
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Chunk as ChunkRow
from app.db.models import Document
from app.schemas.documents import DocumentStatusLiteral
from app.services.chunking import chunk_pages
from app.services.loader import extract_pages
from app.services.ocr_service import run_ocr_if_needed
from app.services.storage import Storage

logger = logging.getLogger("uvicorn.error")

VALID_DOCUMENT_STATUSES = set(get_args(DocumentStatusLiteral))


class DocumentNotFoundError(Exception):
    pass


class DocumentFileNotFoundError(Exception):
    pass


class InvalidDocumentUpdateError(Exception):
    pass


@dataclass(frozen=True)
class DeletedDocument:
    id: int
    filename: str
    title: str
    storage_key: str


class IngestOutcome(str, Enum):
    INGESTED = "ingested"
    DUPLICATE = "duplicate"
    FAILED = "failed"


@dataclass
class IngestResult:
    outcome: IngestOutcome
    chunks: int = 0
    reason: str = ""


def sanitize_filename(filename: str, max_length: int = 255) -> str:
    """Strip path separators and clamp filename length while preserving the file extension."""
    cleaned = re.split(r"[\\/]", filename or "")[-1].strip() or "document.pdf"
    if len(cleaned) <= max_length:
        return cleaned
    path = Path(cleaned)
    suffix = path.suffix if 0 < len(path.suffix) <= 16 else ""
    stem_budget = max(1, max_length - len(suffix))
    return f"{path.stem[:stem_budget]}{suffix}"


def _embed_passages_batched(embedding_model, texts: list[str], batch_size: int) -> np.ndarray:
    """Embed chunk texts in bounded batches to avoid memory spikes on large PDFs."""
    effective_batch = max(1, batch_size)
    params = inspect.signature(embedding_model.embed_passages).parameters
    accepts_batch = "batch_size" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )

    def _call(batch_texts: list[str]) -> np.ndarray:
        if accepts_batch:
            return embedding_model.embed_passages(batch_texts, batch_size=effective_batch)
        return embedding_model.embed_passages(batch_texts)

    if len(texts) <= effective_batch:
        return _call(texts)
    batches = [_call(texts[i : i + effective_batch]) for i in range(0, len(texts), effective_batch)]
    return np.vstack(batches)


def ingest_pdf(
    session: Session,
    storage: Storage,
    embedding_model,
    filename: str,
    data: bytes,
    *,
    batch_size: int | None = None,
    source_url: str | None = None,
    fetched_at: datetime | None = None,
    issuer: str | None = None,
) -> IngestResult:
    """Store one PDF: original file in storage, document and chunks (text + vectors) in the
    database, written in a single transaction."""
    safe_name = sanitize_filename(filename)

    if not data.startswith(b"%PDF-"):
        return IngestResult(IngestOutcome.FAILED, reason="not a PDF file")

    digest = hashlib.sha256(data).hexdigest()
    if session.scalar(select(Document.id).where(Document.sha256 == digest)) is not None:
        return IngestResult(IngestOutcome.DUPLICATE)

    effective_batch = batch_size if batch_size is not None else settings.EMBEDDING_BATCH_SIZE
    try:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / safe_name  # keeps the real file name as the citation source
            pdf_path.write_bytes(data)
            ocr_path = run_ocr_if_needed(pdf_path)
            pages = extract_pages(ocr_path)
        chunks = chunk_pages(pages)
        if not chunks:
            return IngestResult(IngestOutcome.FAILED, reason="no extractable text (scanned PDF?)")
        vectors = _embed_passages_batched(embedding_model, [c.text for c in chunks], effective_batch)
    except Exception:
        logger.exception("Failed to read %s", safe_name)
        return IngestResult(IngestOutcome.FAILED, reason="could not read the PDF")

    key = f"documents/{digest}.pdf"
    created_file = not storage.exists(key)
    try:
        if created_file:
            storage.save(key, data)
        document = Document(
            filename=safe_name,
            title=chunks[0].doc_title or Path(safe_name).stem,
            sha256=digest,
            storage_key=key,
            size_bytes=len(data),
            page_count=max(p.page_number for p in pages),
            issuer=issuer.strip() if issuer and issuer.strip() else None,
            source_url=source_url,
            fetched_at=fetched_at,
        )
        session.add(document)
        session.flush()  # gives the document its id
        session.add_all(
            ChunkRow(
                document_id=document.id,
                position=i,
                text=c.text,
                heading=c.heading,
                page=c.page,
                page_end=c.page_end,
                embedding=vectors[i].tolist(),
            )
            for i, c in enumerate(chunks)
        )
        session.commit()
    except IntegrityError:
        # the same file was ingested at the same moment by another request
        session.rollback()
        return IngestResult(IngestOutcome.DUPLICATE)
    except Exception:
        logger.exception("Failed to store %s", safe_name)
        session.rollback()
        if created_file:
            storage.delete(key)
        return IngestResult(IngestOutcome.FAILED, reason="could not save the document")

    return IngestResult(IngestOutcome.INGESTED, chunks=len(chunks))


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def list_documents(
    session: Session,
    *,
    q: str | None = None,
    issuer: str | None = None,
    doc_type: str | None = None,
    status: str | None = None,
    language: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Document], int]:
    """List regulatory documents with keyword search, multi-facet filters, and pagination."""
    stmt = select(Document)
    count_stmt = select(func.count()).select_from(Document)

    conditions = []

    if q is not None and q.strip():
        pattern = f"%{_escape_like(q.strip())}%"
        conditions.append(
            or_(
                Document.title.ilike(pattern, escape="\\"),
                Document.filename.ilike(pattern, escape="\\"),
                Document.reference.ilike(pattern, escape="\\"),
                Document.issuer.ilike(pattern, escape="\\"),
            )
        )

    if issuer is not None and issuer.strip():
        conditions.append(func.lower(Document.issuer) == issuer.strip().lower())

    if doc_type is not None and doc_type.strip():
        conditions.append(func.lower(Document.doc_type) == doc_type.strip().lower())

    if status is not None and status.strip():
        conditions.append(Document.status == status.strip())

    if language is not None and language.strip():
        conditions.append(func.lower(Document.language) == language.strip().lower())

    if year_from is not None:
        conditions.append(Document.published_on >= date(year_from, 1, 1))

    if year_to is not None:
        conditions.append(Document.published_on <= date(year_to, 12, 31))

    if conditions:
        stmt = stmt.where(*conditions)
        count_stmt = count_stmt.where(*conditions)

    total = int(session.scalar(count_stmt) or 0)
    docs = list(
        session.scalars(
            stmt.order_by(Document.created_at.desc(), Document.id.desc()).limit(limit).offset(offset)
        ).all()
    )
    return docs, total


def get_document_detail(session: Session, document_id: int) -> tuple[Document, int, list[dict]]:
    """Return a document, its total chunk count, and a deduplicated ordered heading outline."""
    doc = session.get(Document, document_id)
    if doc is None:
        raise DocumentNotFoundError("Document not found.")

    rows = session.execute(
        select(ChunkRow.heading, ChunkRow.page, ChunkRow.page_end)
        .where(ChunkRow.document_id == document_id)
        .order_by(ChunkRow.position.asc())
    ).all()

    outline: list[dict] = []
    for heading, page, page_end in rows:
        cleaned = (heading or "").strip()
        if not cleaned:
            continue
        effective_end = page_end if page_end is not None else page
        if outline and outline[-1]["heading"] == cleaned:
            prev_end = outline[-1]["page_end"]
            outline[-1]["page_end"] = max(prev_end, effective_end) if prev_end is not None else effective_end
        else:
            outline.append({"heading": cleaned, "page": page, "page_end": effective_end})

    return doc, len(rows), outline


def open_document_stream(
    session: Session, storage: Storage, document_id: int
) -> tuple[Document, int, Iterator[bytes]]:
    """Open a chunked byte stream for a document's PDF without buffering it in memory."""
    doc = session.get(Document, document_id)
    if doc is None:
        raise DocumentNotFoundError("Document not found.")

    if not storage.exists(doc.storage_key):
        raise DocumentFileNotFoundError("Document file not found.")

    try:
        size_bytes = storage.size(doc.storage_key)
    except FileNotFoundError as exc:
        raise DocumentFileNotFoundError("Document file not found.") from exc

    return doc, size_bytes, storage.iter_chunks(doc.storage_key)


def _serialize_change_value(value):
    if isinstance(value, date):
        return value.isoformat()
    return value


def update_document_metadata(session: Session, document_id: int, updates: dict) -> tuple[Document, dict]:
    """Update mutable regulatory metadata on a document and return (doc, diff)."""
    doc = session.get(Document, document_id, with_for_update=True, populate_existing=True)
    if doc is None:
        raise DocumentNotFoundError("Document not found.")

    changes: dict = {}

    if "title" in updates:
        raw_title = updates["title"]
        if raw_title is None or not raw_title.strip():
            raise InvalidDocumentUpdateError("Title cannot be blank.")
        cleaned_title = raw_title.strip()
        if cleaned_title != doc.title:
            changes["title"] = {"from": doc.title, "to": cleaned_title}
            doc.title = cleaned_title

    if "status" in updates:
        raw_status = updates["status"]
        if raw_status not in VALID_DOCUMENT_STATUSES:
            raise InvalidDocumentUpdateError("Invalid document status.")
        if raw_status != doc.status:
            changes["status"] = {"from": doc.status, "to": raw_status}
            doc.status = raw_status

    if "language" in updates:
        raw_lang = updates["language"]
        if raw_lang is None or not raw_lang.strip():
            raise InvalidDocumentUpdateError("Language cannot be blank.")
        cleaned_lang = raw_lang.strip().lower()
        if len(cleaned_lang) < 2:
            raise InvalidDocumentUpdateError("Language must be at least 2 characters.")
        if cleaned_lang != doc.language:
            changes["language"] = {"from": doc.language, "to": cleaned_lang}
            doc.language = cleaned_lang

    for field in ("doc_type", "issuer", "reference"):
        if field in updates:
            raw_val = updates[field]
            cleaned_val = raw_val.strip() if isinstance(raw_val, str) else None
            if cleaned_val == "":
                cleaned_val = None
            old_val = getattr(doc, field)
            if cleaned_val != old_val:
                changes[field] = {"from": old_val, "to": cleaned_val}
                setattr(doc, field, cleaned_val)

    if "published_on" in updates:
        new_date = updates["published_on"]
        if new_date != doc.published_on:
            changes["published_on"] = {
                "from": _serialize_change_value(doc.published_on),
                "to": _serialize_change_value(new_date),
            }
            doc.published_on = new_date

    return doc, changes


def delete_document(session: Session, document_id: int) -> DeletedDocument:
    """Lock and stage deletion of a document row (cascading chunks). The caller commits the
    transaction before performing best-effort blob cleanup in storage."""
    doc = session.get(Document, document_id, with_for_update=True, populate_existing=True)
    if doc is None:
        raise DocumentNotFoundError("Document not found.")

    deleted = DeletedDocument(
        id=doc.id,
        filename=doc.filename,
        title=doc.title,
        storage_key=doc.storage_key,
    )
    session.delete(doc)
    return deleted
