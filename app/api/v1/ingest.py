from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from app.api.auth_deps import require_admin
from app.core.config import settings
from app.db.models import User
from app.db.session import get_session
from app.dependencies import get_embedding_model, get_storage
from app.schemas.ingest import IngestResponse, Status
from app.services.auth_service import audit
from app.services.document_service import IngestOutcome, ingest_pdf
from app.services.rate_limit import build_rate_limiter, rate_limit_key

router = APIRouter()

ingest_limiter = build_rate_limiter(limit=settings.INGEST_RATE_LIMIT_PER_HOUR, window_seconds=3600)


# Only administrators add documents to the library.
# Plain "def": reading, embedding and saving block, so FastAPI runs this in a thread pool.
@router.post("/ingest", response_model=IngestResponse)
def ingest(
    request: Request,
    files: Annotated[list[UploadFile], File(...)],
    session: Annotated[Session, Depends(get_session)],
    storage: Annotated[object, Depends(get_storage)],
    embedding_model: Annotated[object, Depends(get_embedding_model)],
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

    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    ingested: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []
    total_chunks = 0
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024

    for upload in files:
        name = upload.filename or "unknown"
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