from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Status(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"


class IngestJobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class IngestResponse(BaseModel):
    ingested: list[str]
    skipped: list[str] = []   # files that were already ingested (same content)
    failed: list[str] = []
    total_chunks: int
    status: Status


class WebIngestRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)
    issuer: str | None = Field(default=None, max_length=50)
    discover_pdfs: bool = True
    max_pdfs: int = Field(default=10, ge=0, le=20)


class WebIngestResponse(BaseModel):
    source_url: str
    ingested: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []
    discovered_pdfs: list[str] = []
    total_chunks: int
    status: Status


class IngestJobAcceptedResponse(BaseModel):
    job_id: int
    status: IngestJobStatus
    total_files: int
    created_at: datetime


class IngestJobFileResult(BaseModel):
    filename: str
    outcome: str
    chunks: int = 0
    reason: str = ""


class IngestJobStatusResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    job_type: str
    status: IngestJobStatus
    total_files: int
    processed_files: int
    ingested_count: int
    skipped_count: int
    failed_count: int
    total_chunks: int
    file_results: list[IngestJobFileResult] = []
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
