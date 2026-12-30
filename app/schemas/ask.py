from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str

class Citation(BaseModel):
    source: str
    page: int
    page_end: int | None = None
    snippet: str


class AskResponse(BaseModel):
    response: str
    citations: list[Citation]
    intent: str = "regulatory_query"
    answerable: bool = True
