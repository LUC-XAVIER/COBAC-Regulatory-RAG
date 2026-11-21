from enum import Enum

from pydantic import BaseModel


class Status(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"


class IngestResponse(BaseModel):
    ingested: list[str]
    skipped: list[str] = []   # files that were already ingested (same content)
    failed: list[str] = []
    total_chunks: int
    status: Status