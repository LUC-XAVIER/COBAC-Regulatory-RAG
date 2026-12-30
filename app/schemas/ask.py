from pydantic import BaseModel, model_validator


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
    rewritten_query: str | None = None

    @model_validator(mode="after")
    def _enforce_zero_citations_guardrail(self) -> "AskResponse":
        if self.citations and (not self.answerable or self.intent != "regulatory_query"):
            raise ValueError(
                "citations must be empty when answerable is False or intent is not regulatory_query"
            )
        return self
