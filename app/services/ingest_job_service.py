import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import IngestJob
from app.db.session import get_engine
from app.services.auth_service import audit
from app.services.document_service import (
    IngestOutcome,
    IngestResult,
    ingest_pdf,
    sanitize_filename,
)
from app.services.storage import Storage

logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class QueuedFile:
    filename: str
    data: bytes
    pre_failed_reason: str | None = None


def create_ingest_job(
    session: Session,
    *,
    created_by: int | None,
    total_files: int,
    job_type: str = "pdf_batch",
) -> IngestJob:
    """Create a queued IngestJob row and flush to assign its ID. Caller commits."""
    job = IngestJob(
        job_type=job_type,
        status="queued",
        created_by=created_by,
        total_files=total_files,
        processed_files=0,
        ingested_count=0,
        skipped_count=0,
        failed_count=0,
        total_chunks=0,
        file_results=[],
    )
    session.add(job)
    session.flush()
    return job


def get_ingest_job(session: Session, job_id: int) -> IngestJob | None:
    return session.get(IngestJob, job_id)


def _safe_filename(filename: str) -> str:
    return sanitize_filename(filename or "unknown")


def process_ingest_job(
    session: Session,
    job_id: int,
    files: list[QueuedFile],
    storage: Storage,
    embedding_model,
    *,
    batch_size: int | None = None,
    max_bytes: int | None = None,
) -> IngestJob | None:
    """Process a queued batch ingestion job, committing atomic progress after each file."""
    job = session.get(IngestJob, job_id)
    if job is None:
        logger.warning("Ingest job %s not found; skipping execution.", job_id)
        return None

    effective_batch = batch_size if batch_size is not None else settings.EMBEDDING_BATCH_SIZE
    effective_max_bytes = max_bytes if max_bytes is not None else settings.MAX_UPLOAD_MB * 1024 * 1024

    try:
        job.status = "running"
        job.started_at = datetime.now(UTC)
        session.commit()

        pending = list(files)
        files.clear()
        while pending:
            item = pending.pop(0)
            safe_name = _safe_filename(item.filename)
            if item.pre_failed_reason:
                result = IngestResult(IngestOutcome.FAILED, reason=item.pre_failed_reason)
            elif not safe_name.lower().endswith(".pdf"):
                result = IngestResult(IngestOutcome.FAILED, reason="not a PDF file")
            elif len(item.data) > effective_max_bytes:
                result = IngestResult(IngestOutcome.FAILED, reason="file exceeds maximum upload size")
            else:
                result = ingest_pdf(
                    session,
                    storage,
                    embedding_model,
                    safe_name,
                    item.data,
                    batch_size=effective_batch,
                )

            # Re-fetch in case ingest_pdf rolled back on an individual file error
            job = session.get(IngestJob, job_id)
            if job is None:
                return None

            job.processed_files += 1
            if result.outcome is IngestOutcome.INGESTED:
                job.ingested_count += 1
                job.total_chunks += result.chunks
                audit_action = "document_ingested"
            elif result.outcome is IngestOutcome.DUPLICATE:
                job.skipped_count += 1
                audit_action = "document_skipped"
            else:
                job.failed_count += 1
                audit_action = "document_failed"

            # Assign a new list so SQLAlchemy JSONB change tracking always persists the update
            updated_results = list(job.file_results or [])
            updated_results.append(
                {
                    "filename": safe_name,
                    "outcome": result.outcome.value,
                    "chunks": result.chunks,
                    "reason": result.reason,
                }
            )
            job.file_results = updated_results

            audit(
                session,
                audit_action,
                user_id=job.created_by,
                target_type="document",
                target_id=safe_name,
                detail={"job_id": job.id, "outcome": result.outcome.value},
            )
            session.commit()

        job = session.get(IngestJob, job_id)
        if job is None:
            return None

        if job.failed_count > 0 and (job.ingested_count > 0 or job.skipped_count > 0):
            job.status = "partial"
        elif job.failed_count > 0:
            job.status = "failed"
        else:
            job.status = "completed"
        job.finished_at = datetime.now(UTC)

        audit(
            session,
            "ingest_job_finished",
            user_id=job.created_by,
            target_type="ingest_job",
            target_id=str(job.id),
            detail={
                "status": job.status,
                "total_files": job.total_files,
                "ingested_count": job.ingested_count,
                "skipped_count": job.skipped_count,
                "failed_count": job.failed_count,
                "total_chunks": job.total_chunks,
            },
        )
        session.commit()
        return job
    except Exception:
        logger.exception("Unexpected error processing ingest job %s", job_id)
        session.rollback()
        job = session.get(IngestJob, job_id)
        if job is not None:
            job.status = "failed"
            job.error_message = "Internal ingestion error"
            job.finished_at = datetime.now(UTC)
            audit(
                session,
                "ingest_job_finished",
                user_id=job.created_by,
                target_type="ingest_job",
                target_id=str(job.id),
                detail={"status": "failed", "reason": "internal_error"},
            )
            session.commit()
        return job


def run_ingest_job_in_new_session(
    job_id: int,
    queued_files: list[QueuedFile],
    storage: Storage,
    embedding_model,
    *,
    session_factory: Callable[[], Session] | None = None,
    batch_size: int | None = None,
) -> None:
    """Entry point for FastAPI BackgroundTasks: opens an independent DB session for the worker."""
    factory = session_factory or (lambda: Session(get_engine()))
    with factory() as session:
        process_ingest_job(
            session,
            job_id,
            queued_files,
            storage,
            embedding_model,
            batch_size=batch_size,
        )
