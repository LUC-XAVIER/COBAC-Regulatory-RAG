from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str

class Citation(BaseModel):
    source: str
    page: int
    snippet: str

class AskResponse(BaseModel):
    response: str
    citations: list[Citation]
