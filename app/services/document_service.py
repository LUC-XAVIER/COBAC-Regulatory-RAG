import hashlib
import logging
import re
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Chunk as ChunkRow
from app.db.models import Document
from app.services.chunking import chunk_pages
from app.services.loader import extract_pages
from app.services.storage import Storage

logger = logging.getLogger("uvicorn.error")


class IngestOutcome(str, Enum):
    INGESTED = "ingested"
    DUPLICATE = "duplicate"
    FAILED = "failed"


@dataclass
class IngestResult:
    outcome: IngestOutcome
    chunks: int = 0
    reason: str = ""


def ingest_pdf(session: Session, storage: Storage, embedding_model, filename: str, data: bytes) -> IngestResult:
    """Store one PDF: original file in storage, document and chunks (text + vectors) in the
    database, written in a single transaction."""
    safe_name = re.split(r"[\\/]", filename)[-1] or "document.pdf"

    if not data.startswith(b"%PDF-"):
        return IngestResult(IngestOutcome.FAILED, reason="not a PDF file")

    digest = hashlib.sha256(data).hexdigest()
    if session.scalar(select(Document.id).where(Document.sha256 == digest)) is not None:
        return IngestResult(IngestOutcome.DUPLICATE)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / safe_name  # keeps the real file name as the citation source
            pdf_path.write_bytes(data)
            pages = extract_pages(pdf_path)
        chunks = chunk_pages(pages)
        if not chunks:
            return IngestResult(IngestOutcome.FAILED, reason="no extractable text (scanned PDF?)")
        vectors = embedding_model.embed_passages([c.text for c in chunks])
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