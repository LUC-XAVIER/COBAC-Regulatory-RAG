import contextlib
import logging
from collections.abc import Iterator

import openai
from openai import OpenAI

from app.core.config import settings

logger = logging.getLogger("uvicorn.error")


class Generator:
    def __init__(self, model: str | None = None):
        self.client = OpenAI(
            base_url=settings.NVIDIA_BASE_URL,
            api_key=settings.NVIDIA_API_KEY,
            timeout=120,
        )
        self.model = model or settings.NVIDIA_MODEL

    def generate(self, messages: list[dict[str, str]]) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1024,
                temperature=0.2,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except openai.APIStatusError as e:
            logger.error("NVIDIA API error %s: %s", e.status_code, e.response.text)
            raise
        return response.choices[0].message.content or ""

    def generate_stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1024,
                temperature=0.2,
                stream=True,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            try:
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    content = getattr(delta, "content", None)
                    if content:
                        yield content
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    with contextlib.suppress(Exception):
                        close()
        except openai.APIStatusError as e:
            logger.error("NVIDIA API streaming error %s: %s", e.status_code, e.response.text)
            raise
