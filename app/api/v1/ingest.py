from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_session
from app.dependencies import get_embedding_model, get_storage
from app.schemas.ingest import IngestResponse, Status
from app.services.document_service import IngestOutcome, ingest_pdf

router = APIRouter()


# Plain "def": reading, embedding and saving block, so FastAPI runs this in a thread pool.
@router.post("/ingest", response_model=IngestResponse)
def ingest(
    files: list[UploadFile] = File(...),
    session: Session = Depends(get_session),
    storage=Depends(get_storage),
    embedding_model=Depends(get_embedding_model),
):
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

    if failed and (ingested or skipped):
        status = Status.PARTIAL
    elif failed:
        status = Status.FAILURE
    else:
        status = Status.SUCCESS

    return IngestResponse(
        ingested=ingested, skipped=skipped, failed=failed, total_chunks=total_chunks, status=status
    )