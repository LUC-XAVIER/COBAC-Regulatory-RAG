import json
import logging
import re

from app.schemas.ask import AskResponse, Citation
from app.services.generator import Generator
from app.services.intent_router import Intent, IntentRouter
from app.services.prompt_builder import (
    GREETING_RESPONSE,
    OFF_TOPIC_REFUSAL_RESPONSE,
    build_messages,
    build_translation_messages,
)
from app.services.retriever import Retriever

logger = logging.getLogger("uvicorn.error")

_DEFAULT_REFUSAL_MESSAGE = "No relevant information found in the indexed documents."
_STRUCTURED_ENVELOPE_RE = re.compile(
    r'"answerable"\s*:\s*(?:true|false)\b',
    re.IGNORECASE,
)
_REFUSAL_MARKERS = (
    "the indexed documents do not contain",
    "indexed documents do not contain",
    "no relevant information found in the indexed documents",
    "les documents indexés ne contiennent pas",
    "les documents indexes ne contiennent pas",
    "ne figure pas dans les documents indexés",
    "ne figure pas dans les documents indexes",
    "aucune information pertinente",
)


def _extract_structured_rag_dict(text: str) -> dict | None:
    """Scan for the first valid JSON object containing boolean 'answerable' and string 'answer'."""
    decoder = json.JSONDecoder(strict=False)
    idx = 0
    while True:
        start = text.find("{", idx)
        if start == -1:
            return None
        try:
            parsed, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if (
            isinstance(parsed, dict)
            and isinstance(parsed.get("answerable"), bool)
            and isinstance(parsed.get("answer"), str)
        ):
            return parsed
        idx = start + 1


def _parse_structured_rag_response(raw_text: str) -> tuple[bool, str]:
    """Parse structured {"answerable": bool, "answer": str} output with fail-closed guardrails."""
    cleaned = raw_text.strip()
    if not cleaned:
        return False, _DEFAULT_REFUSAL_MESSAGE

    parsed = _extract_structured_rag_dict(cleaned)
    if parsed is not None:
        answer_text = parsed["answer"].strip()
        if not answer_text:
            return False, _DEFAULT_REFUSAL_MESSAGE
        return parsed["answerable"], answer_text

    # If the model attempted a structured JSON envelope that failed decoding
    # (e.g. truncated output or unescaped quotes), fail closed instead of leaking raw JSON
    # or attaching citations to an explicit refusal.
    if _STRUCTURED_ENVELOPE_RE.search(cleaned):
        logger.warning("Malformed structured RAG response; failing closed with zero citations")
        return False, _DEFAULT_REFUSAL_MESSAGE

    lowered = cleaned.lower()
    if any(marker in lowered for marker in _REFUSAL_MARKERS):
        return False, cleaned

    return True, cleaned


class RAGService:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        intent_router: IntentRouter | None = None,
    ):
        self.retriever = retriever
        self.generator = generator
        self.intent_router = intent_router

    def answer(
        self,
        question: str,
        k: int = 5,
        min_score: float = 0.0,
        recent_turns: list[dict[str, str]] | None = None,
    ) -> AskResponse:
        intent = (
            self.intent_router.classify(question, recent_turns=recent_turns)
            if self.intent_router is not None
            else Intent.REGULATORY_QUERY
        )
        logger.info("classified intent: %s", intent.value)

        if intent is Intent.OFF_TOPIC_OR_INJECTION:
            return AskResponse(
                response=OFF_TOPIC_REFUSAL_RESPONSE,
                citations=[],
                intent=intent.value,
                answerable=False,
            )

        if intent is Intent.CHITCHAT_OR_GREETING:
            return AskResponse(
                response=GREETING_RESPONSE,
                citations=[],
                intent=intent.value,
                answerable=True,
            )

        if intent is Intent.TRANSLATION_OR_LANGUAGE:
            messages = build_translation_messages(question)
            answer_text = self.generator.generate(messages).strip()
            if not answer_text:
                return AskResponse(
                    response="Unable to produce a translation response for this request.",
                    citations=[],
                    intent=intent.value,
                    answerable=False,
                )
            return AskResponse(
                response=answer_text,
                citations=[],
                intent=intent.value,
                answerable=True,
            )

        found = self.retriever.retrieve(question, k=k)
        logger.info("retrieval scores: %s", [round(r.score, 3) for r in found])
        retrieved = [r for r in found if r.score >= min_score]

        if not retrieved:
            return AskResponse(
                response=_DEFAULT_REFUSAL_MESSAGE,
                citations=[],
                intent=intent.value,
                answerable=False,
            )

        messages = build_messages(question, retrieved)
        raw_answer = self.generator.generate(messages)
        answerable, answer_text = _parse_structured_rag_response(raw_answer)

        if not answerable:
            return AskResponse(
                response=answer_text,
                citations=[],
                intent=intent.value,
                answerable=False,
            )

        citations = [
            Citation(
                source=r.chunk.source,
                page=r.chunk.page,
                page_end=r.chunk.page_end,
                snippet=r.chunk.text[:200],
            )
            for r in retrieved
        ]
        return AskResponse(
            response=answer_text,
            citations=citations,
            intent=intent.value,
            answerable=True,
        )
