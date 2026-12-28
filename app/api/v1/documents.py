import logging
import re
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.auth_deps import get_current_user, require_admin
from app.db.models import User
from app.db.session import get_session
from app.dependencies import get_storage
from app.schemas.documents import (
    DocumentDetail,
    DocumentListResponse,
    DocumentOutlineItem,
    DocumentStatusLiteral,
    DocumentSummary,
    DocumentUpdateRequest,
)
from app.services.auth_service import audit
from app.services.document_service import (
    DocumentFileNotFoundError,
    DocumentNotFoundError,
    InvalidDocumentUpdateError,
    delete_document,
    get_document_detail,
    list_documents,
    open_document_stream,
    update_document_metadata,
)
from app.services.storage import Storage

logger = logging.getLogger("uvicorn.error")
router = APIRouter()


def _content_disposition_inline(filename: str) -> str:
    """Build a header-injection-safe inline Content-Disposition header."""
    base = re.split(r"[\\/]", filename)[-1] or "document.pdf"
    cleaned = re.sub(r"[\r\n\x00-\x1f\x7f\"\\]", "_", base).strip() or "document.pdf"
    ascii_fallback = cleaned.encode("ascii", "ignore").decode("ascii").strip()
    if not ascii_fallback or ascii_fallback.startswith("."):
        ascii_fallback = "document.pdf"
    encoded = quote(cleaned, safe="")
    return f"inline; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded}"


@router.get("/documents", response_model=DocumentListResponse)
def list_documents_endpoint(
    _user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
    q: Annotated[str | None, Query(max_length=200)] = None,
    issuer: Annotated[str | None, Query(max_length=50)] = None,
    doc_type: Annotated[str | None, Query(max_length=50)] = None,
    status: Annotated[DocumentStatusLiteral | None, Query()] = None,
    language: Annotated[str | None, Query(max_length=5)] = None,
    year_from: Annotated[int | None, Query(ge=1900, le=2100)] = None,
    year_to: Annotated[int | None, Query(ge=1900, le=2100)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    if year_from is not None and year_to is not None and year_from > year_to:
        raise HTTPException(status_code=422, detail="year_from must be less than or equal to year_to.")

    docs, total = list_documents(
        session,
        q=q,
        issuer=issuer,
        doc_type=doc_type,
        status=status,
        language=language,
        year_from=year_from,
        year_to=year_to,
        limit=limit,
        offset=offset,
    )
    return DocumentListResponse(
        items=[DocumentSummary.model_validate(d) for d in docs],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/documents/{document_id}", response_model=DocumentDetail)
def get_document_detail_endpoint(
    document_id: int,
    _user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
):
    try:
        doc, chunk_count, outline = get_document_detail(session, document_id)
    except DocumentNotFoundError:
        raise HTTPException(status_code=404, detail="Document not found.") from None

    summary = DocumentSummary.model_validate(doc)
    return DocumentDetail(
        **summary.model_dump(),
        chunk_count=chunk_count,
        outline=[DocumentOutlineItem(**item) for item in outline],
    )


@router.get("/documents/{document_id}/file")
def stream_document_file_endpoint(
    document_id: int,
    request: Request,
    user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_session)],
    storage: Annotated[Storage, Depends(get_storage)],
):
    # TODO(Module 6): Add HTTP Range support for incremental PDF.js loading on large documents.
    try:
        doc, size_bytes, chunk_iter = open_document_stream(session, storage, document_id)
    except (DocumentNotFoundError, DocumentFileNotFoundError):
        raise HTTPException(status_code=404, detail="Document file not found.") from None

    audit(
        session,
        "document_downloaded",
        request=request,
        user=user,
        target_type="document",
        target_id=str(doc.id),
        detail={"filename": doc.filename},
    )
    session.commit()

    media_type = (
        "text/plain; charset=utf-8" if doc.storage_key.endswith(".txt") else "application/pdf"
    )
    return StreamingResponse(
        chunk_iter,
        media_type=media_type,
        headers={
            "Content-Disposition": _content_disposition_inline(doc.filename),
            "Content-Length": str(size_bytes),
            "Cache-Control": "private, no-store",
        },
    )


@router.patch("/documents/{document_id}", response_model=DocumentSummary)
def update_document_endpoint(
    document_id: int,
    body: DocumentUpdateRequest,
    request: Request,
    admin: Annotated[User, Depends(require_admin)],
    session: Annotated[Session, Depends(get_session)],
):
    updates = body.model_dump(exclude_unset=True)
    try:
        doc, changes = update_document_metadata(session, document_id, updates)
    except DocumentNotFoundError:
        raise HTTPException(status_code=404, detail="Document not found.") from None
    except InvalidDocumentUpdateError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if changes:
        audit(
            session,
            "document_updated",
            request=request,
            user=admin,
            target_type="document",
            target_id=str(doc.id),
            detail=changes,
        )
        session.commit()

    return DocumentSummary.model_validate(doc)


@router.delete("/documents/{document_id}", status_code=204, response_class=Response)
def delete_document_endpoint(
    document_id: int,
    request: Request,
    admin: Annotated[User, Depends(require_admin)],
    session: Annotated[Session, Depends(get_session)],
    storage: Annotated[Storage, Depends(get_storage)],
):
    try:
        deleted = delete_document(session, document_id)
    except DocumentNotFoundError:
        raise HTTPException(status_code=404, detail="Document not found.") from None

    audit(
        session,
        "document_deleted",
        request=request,
        user=admin,
        target_type="document",
        target_id=str(deleted.id),
        detail={"filename": deleted.filename, "title": deleted.title},
    )
    try:
        session.commit()
    except SQLAlchemyError:
        session.rollback()
        logger.exception("Database commit failed while deleting document %s", deleted.id)
        raise HTTPException(status_code=500, detail="Could not delete document.") from None

    # Best-effort blob removal after DB commit so a failed commit never orphans live citations.
    try:
        storage.delete(deleted.storage_key)
    except Exception:
        logger.warning(
            "Document %s deleted from database, but orphaned PDF blob cleanup failed",
            deleted.id,
            exc_info=True,
        )

    return Response(status_code=204)
