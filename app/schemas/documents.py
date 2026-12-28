from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DocumentStatusLiteral = Literal["in_force", "amended", "abrogated", "unknown"]


class DocumentOutlineItem(BaseModel):
    heading: str
    page: int
    page_end: int | None = None


class DocumentSummary(BaseModel):
    """Public metadata for a regulatory document. Strictly omits storage_key."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    title: str
    size_bytes: int
    doc_type: str | None
    issuer: str | None
    reference: str | None
    published_on: date | None
    status: DocumentStatusLiteral
    language: str
    page_count: int
    source_url: str | None = None
    fetched_at: datetime | None = None
    created_at: datetime


class DocumentDetail(DocumentSummary):
    chunk_count: int
    outline: list[DocumentOutlineItem]


class DocumentListResponse(BaseModel):
    items: list[DocumentSummary]
    total: int
    limit: int
    offset: int


class DocumentUpdateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=500)
    doc_type: str | None = Field(default=None, max_length=50)
    issuer: str | None = Field(default=None, max_length=50)
    reference: str | None = Field(default=None, max_length=100)
    published_on: date | None = None
    status: DocumentStatusLiteral | None = None
    language: str | None = Field(default=None, min_length=2, max_length=5)
