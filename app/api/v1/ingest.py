from collections.abc import Callable
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.api.auth_deps import require_admin
from app.core.config import settings
from app.db.models import User
from app.db.session import get_session, get_session_factory
from app.dependencies import get_embedding_model, get_storage
from app.schemas.ingest import (
    IngestJobAcceptedResponse,
    IngestJobStatus,
    IngestJobStatusResponse,
    IngestResponse,
    Status,
    WebIngestRequest,
    WebIngestResponse,
)
from app.services.auth_service import audit
from app.services.document_service import IngestOutcome, ingest_pdf, sanitize_filename
from app.services.embedding import EmbeddingModel
from app.services.ingest_job_service import (
    QueuedFile,
    create_ingest_job,
    get_ingest_job,
    run_ingest_job_in_new_session,
)
from app.services.rate_limit import build_rate_limiter, rate_limit_key
from app.services.storage import Storage
from app.services.web_loader import (
    InvalidURLError,
    RobotsDisallowedError,
    SSRFBlockedError,
    WebFetchError,
    WebLoader,
)

router = APIRouter()

ingest_limiter = build_rate_limiter(limit=settings.INGEST_RATE_LIMIT_PER_HOUR, window_seconds=3600)


def _run_background_ingest_job(
    job_id: int,
    queued_files: list[QueuedFile],
    storage: Storage,
    embedding_model: EmbeddingModel,
    session_factory: Callable[[], Session] | None = None,
) -> None:
    run_ingest_job_in_new_session(
        job_id,
        queued_files,
        storage,
        embedding_model,
        session_factory=session_factory,
    )


# Only administrators add documents to the library.
# Plain "def": reading, embedding and saving block, so FastAPI runs this in a thread pool.
@router.post(
    "/ingest",
    response_model=IngestResponse,
    responses={202: {"model": IngestJobAcceptedResponse}},
)
def ingest(
    request: Request,
    background_tasks: BackgroundTasks,
    files: Annotated[list[UploadFile], File(...)],
    session: Annotated[Session, Depends(get_session)],
    session_factory: Annotated[Callable[[], Session], Depends(get_session_factory)],
    storage: Annotated[Storage, Depends(get_storage)],
    embedding_model: Annotated[EmbeddingModel, Depends(get_embedding_model)],
    user: Annotated[User, Depends(require_admin)],
    async_mode: Annotated[bool | None, Query(alias="async")] = None,
):
    limit_key = rate_limit_key(request, user=user)
    if not ingest_limiter.allow(limit_key):
        audit(
            session,
            "ingest_rate_limited",
            request=request,
            user=user,
            detail={"reason": "rate_limit_exceeded"},
        )
        session.commit()
        raise HTTPException(
            status_code=429,
            detail="Too many ingest requests. Please try again later.",
            headers={"Retry-After": str(ingest_limiter.retry_after(limit_key))},
        )

    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > settings.MAX_INGEST_BATCH_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files in a single batch (maximum {settings.MAX_INGEST_BATCH_FILES}).",
        )

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    use_async = async_mode if async_mode is not None else len(files) > 1

    if use_async:
        max_batch_bytes = settings.MAX_INGEST_BATCH_MB * 1024 * 1024
        cumulative_bytes = 0
        queued_files: list[QueuedFile] = []
        for upload in files:
            name = sanitize_filename(upload.filename or "unknown")
            if not name.lower().endswith(".pdf"):
                queued_files.append(QueuedFile(filename=name, data=b"", pre_failed_reason="not a PDF file"))
                continue
            data = upload.file.read(max_bytes + 1)
            if len(data) > max_bytes:
                queued_files.append(
                    QueuedFile(filename=name, data=b"", pre_failed_reason="file exceeds maximum upload size")
                )
                continue
            cumulative_bytes += len(data)
            if cumulative_bytes > max_batch_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Batch upload exceeds maximum total size of {settings.MAX_INGEST_BATCH_MB} MB.",
                )
            queued_files.append(QueuedFile(filename=name, data=data))

        job = create_ingest_job(session, created_by=user.id, total_files=len(queued_files))
        audit(
            session,
            "ingest_job_queued",
            request=request,
            user=user,
            target_type="ingest_job",
            target_id=str(job.id),
            detail={"total_files": job.total_files, "job_type": job.job_type},
        )
        session.commit()

        background_tasks.add_task(
            _run_background_ingest_job,
            job.id,
            queued_files,
            storage,
            embedding_model,
            session_factory,
        )
        payload = IngestJobAcceptedResponse(
            job_id=job.id,
            status=IngestJobStatus(job.status),
            total_files=job.total_files,
            created_at=job.created_at,
        )
        return JSONResponse(status_code=202, content=payload.model_dump(mode="json"))

    ingested: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []
    total_chunks = 0

    for upload in files:
        name = sanitize_filename(upload.filename or "unknown")
        if not name.lower().endswith(".pdf"):
            failed.append(name)
            continue

        data = upload.file.read(max_bytes + 1)  # one byte more than allowed tells us it is too big
        if len(data) > max_bytes:
            failed.append(name)
            continue

        result = ingest_pdf(session, storage, embedding_model, name, data)
        if result.outcome is IngestOutcome.INGESTED:
            ingested.append(name)
            total_chunks += result.chunks
        elif result.outcome is IngestOutcome.DUPLICATE:
            skipped.append(name)
        else:
            failed.append(name)

    for names, action in ((ingested, "document_ingested"), (skipped, "document_skipped"), (failed, "document_failed")):
        for name in names:
            audit(session, action, request=request, user=user, target_type="document", target_id=name)
    session.commit()

    if failed and (ingested or skipped):
        status = Status.PARTIAL
    elif failed:
        status = Status.FAILURE
    else:
        status = Status.SUCCESS

    return IngestResponse(
        ingested=ingested, skipped=skipped, failed=failed, total_chunks=total_chunks, status=status
    )


@router.get("/ingest/jobs/{job_id}", response_model=IngestJobStatusResponse)
def get_ingest_job_status(
    job_id: int,
    session: Annotated[Session, Depends(get_session)],
    _user: Annotated[User, Depends(require_admin)],
):
    job = get_ingest_job(session, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Ingest job not found.")
    return IngestJobStatusResponse.model_validate(job)


def _build_web_loader() -> WebLoader:
    return WebLoader()


@router.post("/ingest/web", response_model=WebIngestResponse)
def ingest_web(
    request: Request,
    payload: WebIngestRequest,
    session: Annotated[Session, Depends(get_session)],
    storage: Annotated[Storage, Depends(get_storage)],
    embedding_model: Annotated[EmbeddingModel, Depends(get_embedding_model)],
    user: Annotated[User, Depends(require_admin)],
):
    limit_key = rate_limit_key(request, user=user)
    if not ingest_limiter.allow(limit_key):
        audit(
            session,
            "ingest_rate_limited",
            request=request,
            user=user,
            detail={"reason": "rate_limit_exceeded"},
        )
        session.commit()
        raise HTTPException(
            status_code=429,
            detail="Too many ingest requests. Please try again later.",
            headers={"Retry-After": str(ingest_limiter.retry_after(limit_key))},
        )

    with _build_web_loader() as loader:
        try:
            summary = loader.ingest_url(
                session,
                storage,
                embedding_model,
                payload.url,
                issuer=payload.issuer,
                discover_pdfs=payload.discover_pdfs,
                max_pdfs=payload.max_pdfs,
            )
        except (InvalidURLError, SSRFBlockedError) as exc:
            audit(
                session,
                "web_ingest_blocked",
                request=request,
                user=user,
                target_type="web_source",
                target_id=payload.url,
                detail={"reason": "ssrf_or_invalid_url"},
            )
            session.commit()
            raise HTTPException(
                status_code=400,
                detail="URL is not allowed (invalid scheme or non-public network address).",
            ) from exc
        except RobotsDisallowedError as exc:
            audit(
                session,
                "web_ingest_blocked",
                request=request,
                user=user,
                target_type="web_source",
                target_id=payload.url,
                detail={"reason": "robots_disallowed"},
            )
            session.commit()
            raise HTTPException(
                status_code=403,
                detail="Crawling this URL is disallowed by robots.txt.",
            ) from exc
        except WebFetchError as exc:
            audit(
                session,
                "web_ingest_failed",
                request=request,
                user=user,
                target_type="web_source",
                target_id=payload.url,
                detail={"reason": "fetch_error"},
            )
            session.commit()
            raise HTTPException(
                status_code=502,
                detail="Could not fetch the target URL.",
            ) from exc

    if summary.failed and (summary.ingested or summary.skipped):
        status = Status.PARTIAL
    elif summary.failed:
        status = Status.FAILURE
    else:
        status = Status.SUCCESS

    audit(
        session,
        "web_ingested",
        request=request,
        user=user,
        target_type="web_source",
        target_id=summary.source_url,
        detail={
            "source_url": summary.source_url,
            "issuer": payload.issuer,
            "ingested_count": len(summary.ingested),
            "skipped_count": len(summary.skipped),
            "failed_count": len(summary.failed),
            "total_chunks": summary.total_chunks,
            "status": status.value,
        },
    )
    session.commit()

    return WebIngestResponse(
        source_url=summary.source_url,
        ingested=summary.ingested,
        skipped=summary.skipped,
        failed=summary.failed,
        discovered_pdfs=summary.discovered_pdfs,
        total_chunks=summary.total_chunks,
        status=status,
    )
