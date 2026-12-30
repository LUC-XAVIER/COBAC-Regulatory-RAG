import json
import logging
import re
from collections.abc import Iterator
from typing import Literal

import openai
from pydantic import BaseModel

from app.schemas.ask import AskResponse, Citation
from app.services.generator import Generator
from app.services.intent_router import Intent, IntentRouter
from app.services.prompt_builder import (
    GREETING_RESPONSE,
    OFF_TOPIC_REFUSAL_RESPONSE,
    build_messages,
    build_translation_messages,
)
from app.services.query_rewriter import QueryRewriter
from app.services.retriever import RetrievedChunk, Retriever

logger = logging.getLogger("uvicorn.error")

_DEFAULT_REFUSAL_MESSAGE = "No relevant information found in the indexed documents."
_LLM_UNAVAILABLE_MESSAGE = "The language model service is unavailable. Please try again shortly."
_TRANSLATION_FALLBACK_MESSAGE = "Unable to produce a translation response for this request."
_STRUCTURED_ENVELOPE_RE = re.compile(
    r'"answerable"\s*:\s*(?:true|false)\b',
    re.IGNORECASE,
)
_STREAM_HEADER_RE = re.compile(
    r"^ANSWERABLE\s*:\s*(true|false)\s*(?:\r?\n|$)",
    re.IGNORECASE,
)
_STREAM_HEADER_KEYWORD = "answerable"
_STREAM_HEADER_PARTIAL_RE = re.compile(
    r"^answerable(?:\s*(?::[^\n]*)?)?$",
    re.IGNORECASE,
)
_MAX_STREAM_HEADER_BUFFER = 32
_REFUSAL_MARKERS = (
    "the indexed documents do not contain",
    "indexed documents do not contain",
    "no relevant information found in the indexed documents",
    "the context does not contain",
    "the provided context does not",
    "provided documents do not contain",
    "indexed documents do not mention",
    "indexed documents do not specify",
    "this topic is not covered",
    "not covered in the indexed",
    "le contexte ne contient pas",
    "les textes indexés ne mentionnent pas",
    "les textes indexes ne mentionnent pas",
    "les documents indexés ne contiennent pas",
    "les documents indexes ne contiennent pas",
    "les documents fournis ne contiennent pas",
    "les documents indexés ne mentionnent pas",
    "les documents indexes ne mentionnent pas",
    "les documents indexés ne précisent pas",
    "les documents indexes ne precisent pas",
    "ne figure pas dans les documents indexés",
    "ne figure pas dans les documents indexes",
    "aucune information pertinente",
)


class IntentEvent(BaseModel):
    type: Literal["intent"] = "intent"
    intent: str


class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    content: str


class CitationsEvent(BaseModel):
    type: Literal["citations"] = "citations"
    citations: list[Citation]


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    intent: str
    answerable: bool
    response: str
    rewritten_query: str | None = None


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    detail: str


RAGStreamEvent = IntentEvent | TokenEvent | CitationsEvent | DoneEvent | ErrorEvent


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


def _build_citations(retrieved: list[RetrievedChunk]) -> list[Citation]:
    return [
        Citation(
            source=r.chunk.source,
            page=r.chunk.page,
            page_end=r.chunk.page_end,
            snippet=r.chunk.text[:200],
        )
        for r in retrieved
    ]


class RAGService:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        intent_router: IntentRouter | None = None,
        query_rewriter: QueryRewriter | None = None,
    ):
        self.retriever = retriever
        self.generator = generator
        self.intent_router = intent_router
        self.query_rewriter = query_rewriter

    def _classify_intent(
        self,
        question: str,
        recent_turns: list[dict[str, str]] | None = None,
    ) -> Intent:
        intent = (
            self.intent_router.classify(question, recent_turns=recent_turns)
            if self.intent_router is not None
            else Intent.REGULATORY_QUERY
        )
        logger.info("classified intent: %s", intent.value)
        return intent

    def _resolve_search_query(
        self,
        question: str,
        recent_turns: list[dict[str, str]] | None = None,
    ) -> tuple[str, str | None]:
        if self.query_rewriter is not None and recent_turns:
            rewritten = self.query_rewriter.rewrite(question, history=recent_turns)
            changed = rewritten if rewritten != question.strip() else None
            return rewritten, changed
        return question, None

    def answer(
        self,
        question: str,
        k: int = 5,
        min_score: float = 0.0,
        recent_turns: list[dict[str, str]] | None = None,
    ) -> AskResponse:
        intent = self._classify_intent(question, recent_turns=recent_turns)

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
            messages = build_translation_messages(question, history=recent_turns)
            answer_text = self.generator.generate(messages).strip()
            if not answer_text:
                return AskResponse(
                    response=_TRANSLATION_FALLBACK_MESSAGE,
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

        search_query, rewritten_query = self._resolve_search_query(question, recent_turns=recent_turns)
        found = self.retriever.retrieve(search_query, k=k)
        logger.info("retrieval scores: %s", [round(r.score, 3) for r in found])
        retrieved = [r for r in found if r.score >= min_score]

        if not retrieved:
            return AskResponse(
                response=_DEFAULT_REFUSAL_MESSAGE,
                citations=[],
                intent=intent.value,
                answerable=False,
                rewritten_query=rewritten_query,
            )

        messages = build_messages(question, retrieved, history=recent_turns)
        raw_answer = self.generator.generate(messages)
        answerable, answer_text = _parse_structured_rag_response(raw_answer)

        if not answerable:
            return AskResponse(
                response=answer_text,
                citations=[],
                intent=intent.value,
                answerable=False,
                rewritten_query=rewritten_query,
            )

        return AskResponse(
            response=answer_text,
            citations=_build_citations(retrieved),
            intent=intent.value,
            answerable=True,
            rewritten_query=rewritten_query,
        )

    def answer_stream(
        self,
        question: str,
        k: int = 5,
        min_score: float = 0.0,
        recent_turns: list[dict[str, str]] | None = None,
    ) -> Iterator[RAGStreamEvent]:
        intent = self._classify_intent(question, recent_turns=recent_turns)
        yield IntentEvent(intent=intent.value)

        if intent is Intent.OFF_TOPIC_OR_INJECTION:
            yield TokenEvent(content=OFF_TOPIC_REFUSAL_RESPONSE)
            yield CitationsEvent(citations=[])
            yield DoneEvent(
                intent=intent.value,
                answerable=False,
                response=OFF_TOPIC_REFUSAL_RESPONSE,
            )
            return

        if intent is Intent.CHITCHAT_OR_GREETING:
            yield TokenEvent(content=GREETING_RESPONSE)
            yield CitationsEvent(citations=[])
            yield DoneEvent(
                intent=intent.value,
                answerable=True,
                response=GREETING_RESPONSE,
            )
            return

        if intent is Intent.TRANSLATION_OR_LANGUAGE:
            messages = build_translation_messages(question, history=recent_turns)
            tokens: list[str] = []
            started = False
            try:
                for token in self.generator.generate_stream(messages):
                    if not token:
                        continue
                    if not started:
                        token = token.lstrip()
                        if not token:
                            continue
                        started = True
                    tokens.append(token)
                    yield TokenEvent(content=token)
            except openai.OpenAIError:
                logger.warning("Streaming translation failed due to upstream LLM error")
                yield ErrorEvent(detail=_LLM_UNAVAILABLE_MESSAGE)
                return

            full_text = "".join(tokens).strip()
            if not full_text:
                yield TokenEvent(content=_TRANSLATION_FALLBACK_MESSAGE)
                yield CitationsEvent(citations=[])
                yield DoneEvent(
                    intent=intent.value,
                    answerable=False,
                    response=_TRANSLATION_FALLBACK_MESSAGE,
                )
                return

            yield CitationsEvent(citations=[])
            yield DoneEvent(
                intent=intent.value,
                answerable=True,
                response=full_text,
            )
            return

        search_query, rewritten_query = self._resolve_search_query(
            question,
            recent_turns=recent_turns,
        )
        found = self.retriever.retrieve(search_query, k=k)
        logger.info("retrieval scores: %s", [round(r.score, 3) for r in found])
        retrieved = [r for r in found if r.score >= min_score]

        if not retrieved:
            yield TokenEvent(content=_DEFAULT_REFUSAL_MESSAGE)
            yield CitationsEvent(citations=[])
            yield DoneEvent(
                intent=intent.value,
                answerable=False,
                response=_DEFAULT_REFUSAL_MESSAGE,
                rewritten_query=rewritten_query,
            )
            return

        messages = build_messages(question, retrieved, history=recent_turns, streaming=True)
        mode: Literal["detect", "stream", "json"] = "detect"
        header_answerable: bool | None = None
        prefix_buf = ""
        emitted_tokens: list[str] = []
        json_chunks: list[str] = []
        try:
            for token in self.generator.generate_stream(messages):
                if not token:
                    continue
                if mode == "stream":
                    emitted_tokens.append(token)
                    yield TokenEvent(content=token)
                    continue
                if mode == "json":
                    json_chunks.append(token)
                    continue

                prefix_buf += token
                stripped_left = prefix_buf.lstrip()
                if not stripped_left:
                    prefix_buf = ""
                    continue

                if stripped_left in {"`", "``"}:
                    prefix_buf = stripped_left
                    continue

                if stripped_left.startswith(("{", "```")):
                    mode = "json"
                    json_chunks.append(stripped_left)
                    prefix_buf = ""
                    continue

                lowered_prefix = stripped_left.lower()
                if (
                    "\n" not in stripped_left
                    and len(stripped_left) <= _MAX_STREAM_HEADER_BUFFER
                    and (
                        _STREAM_HEADER_KEYWORD.startswith(lowered_prefix)
                        or _STREAM_HEADER_PARTIAL_RE.match(stripped_left) is not None
                    )
                ):
                    prefix_buf = stripped_left
                    continue

                header_match = _STREAM_HEADER_RE.match(stripped_left)
                if header_match is not None:
                    header_answerable = header_match.group(1).lower() == "true"
                    remainder = stripped_left[header_match.end() :].lstrip()
                    mode = "stream"
                    prefix_buf = ""
                    if remainder:
                        emitted_tokens.append(remainder)
                        yield TokenEvent(content=remainder)
                    continue

                mode = "stream"
                emitted_tokens.append(stripped_left)
                yield TokenEvent(content=stripped_left)
                prefix_buf = ""
        except openai.OpenAIError:
            logger.warning("Streaming regulatory answer failed due to upstream LLM error")
            yield ErrorEvent(detail=_LLM_UNAVAILABLE_MESSAGE)
            return

        if mode == "detect" and prefix_buf:
            header_match = _STREAM_HEADER_RE.match(prefix_buf)
            if header_match is not None:
                header_answerable = header_match.group(1).lower() == "true"
                remainder = prefix_buf[header_match.end() :].lstrip()
                if remainder:
                    emitted_tokens.append(remainder)
                    yield TokenEvent(content=remainder)
            else:
                emitted_tokens.append(prefix_buf)
                yield TokenEvent(content=prefix_buf)

        if mode == "json":
            raw_json = "".join(json_chunks)
            answerable, answer_text = _parse_structured_rag_response(raw_json)
            yield TokenEvent(content=answer_text)
        else:
            body = "".join(emitted_tokens).strip()
            if not body:
                answerable = False
                answer_text = _DEFAULT_REFUSAL_MESSAGE
                yield TokenEvent(content=answer_text)
            elif header_answerable is not None:
                answerable = header_answerable
                answer_text = body
            else:
                answerable, answer_text = _parse_structured_rag_response(body)

        citations = _build_citations(retrieved) if answerable else []

        yield CitationsEvent(citations=citations)
        yield DoneEvent(
            intent=intent.value,
            answerable=answerable,
            response=answer_text,
            rewritten_query=rewritten_query,
        )
