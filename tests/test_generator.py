import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest
from pydantic import ValidationError

from app.core.config import BASE_DIR, Settings
from app.services.chunking import Chunk
from app.services.generator import Generator
from app.services.prompt_builder import SYSTEM_INSTRUCTIONS, build_messages
from app.services.rag_service import RAGService
from app.services.retriever import RetrievedChunk


def _mock_completion(content: str | None = "Selon l'Article 1..."):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _base_settings_kwargs(**overrides):
    data = {
        "EMBEDDING_DIM": 384,
        "EMBEDDING_MODEL": "intfloat/multilingual-e5-small",
        "NVIDIA_API_KEY": "test-nvidia-key",
        "NVIDIA_BASE_URL": "https://integrate.api.nvidia.com/v1",
        "NVIDIA_MODEL": "moonshotai/kimi-k2.5",
        "SECRET_KEY": "a" * 32,
        "AUDIT_HMAC_KEY": "b" * 32,
    }
    data.update(overrides)
    return data


class TestGeneratorContract:
    def test_generate_forwards_system_and_user_messages_directly(self):
        retrieved = [
            RetrievedChunk(
                chunk=Chunk(text="Article 1 : Capital minimum.", source="cobac.pdf", page=3),
                score=0.91,
            )
        ]
        messages = build_messages("Quel est le capital minimum ?", retrieved)

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_completion(
            "Le capital minimum est défini à l'Article 1 (cobac.pdf, p. 3)."
        )

        with patch("app.services.generator.OpenAI", return_value=mock_client):
            generator = Generator(model="test-model")
            result = generator.generate(messages)

        assert "Article 1" in result
        mock_client.chat.completions.create.assert_called_once()
        kwargs = mock_client.chat.completions.create.call_args.kwargs

        assert kwargs["model"] == "test-model"
        assert kwargs["messages"] == messages
        assert len(kwargs["messages"]) == 2
        assert kwargs["messages"][0] == {"role": "system", "content": SYSTEM_INSTRUCTIONS}
        assert kwargs["messages"][1]["role"] == "user"
        assert isinstance(kwargs["messages"][1]["content"], str)
        assert "<context>" in kwargs["messages"][1]["content"]
        assert "Quel est le capital minimum ?" in kwargs["messages"][1]["content"]
        assert kwargs["max_tokens"] == 1024
        assert kwargs["temperature"] == 0.2
        assert kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}

    def test_generate_returns_empty_string_when_message_content_is_none(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_completion(None)

        with patch("app.services.generator.OpenAI", return_value=mock_client):
            generator = Generator(model="test-model")
            result = generator.generate([{"role": "user", "content": "Bonjour"}])

        assert result == ""

    def test_generate_logs_and_reraises_openai_api_status_error(self, caplog):
        request = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions")
        response = httpx.Response(status_code=503, text="service unavailable", request=request)
        api_error = openai.APIStatusError(
            "Service Unavailable",
            response=response,
            body={"detail": "service unavailable"},
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = api_error

        with (
            patch("app.services.generator.OpenAI", return_value=mock_client),
            caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        ):
            generator = Generator(model="test-model")
            with pytest.raises(openai.APIStatusError):
                generator.generate([{"role": "user", "content": "Question ?"}])

        assert "503" in caplog.text
        assert "service unavailable" in caplog.text

    def test_rag_service_passes_build_messages_list_through_generator(self):
        retriever = MagicMock()
        retriever.retrieve.return_value = [
            RetrievedChunk(
                chunk=Chunk(text="Article 5 : Ratio de solvabilité.", source="r2010.pdf", page=2),
                score=0.88,
            )
        ]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_completion("Ratio de solvabilité.")

        with patch("app.services.generator.OpenAI", return_value=mock_client):
            rag = RAGService(retriever=retriever, generator=Generator(model="test-model"))
            answer = rag.answer("Quel est le ratio de solvabilité ?", k=5, min_score=0.5)

        assert answer.response == "Ratio de solvabilité."
        assert len(answer.citations) == 1
        sent_messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
        assert [m["role"] for m in sent_messages] == ["system", "user"]


class TestSettingsHardening:
    def test_env_file_is_anchored_to_base_dir_with_utf8_sig_encoding(self):
        assert Path(Settings.model_config["env_file"]) == BASE_DIR / ".env"
        assert Path(Settings.model_config["env_file"]).is_absolute()
        assert Settings.model_config["env_file_encoding"] == "utf-8-sig"

    @pytest.mark.parametrize(
        "field",
        ["NVIDIA_API_KEY", "NVIDIA_BASE_URL", "NVIDIA_MODEL", "EMBEDDING_MODEL"],
    )
    @pytest.mark.parametrize("bad_value", ["", "   ", "\t\n"])
    def test_rejects_empty_or_whitespace_required_provider_strings(self, field, bad_value):
        with pytest.raises(ValidationError, match=field):
            Settings(_env_file=None, **_base_settings_kwargs(**{field: bad_value}))

    @pytest.mark.parametrize(
        "field",
        ["NVIDIA_API_KEY", "NVIDIA_BASE_URL", "NVIDIA_MODEL", "EMBEDDING_MODEL"],
    )
    def test_strips_surrounding_whitespace_from_required_provider_strings(self, field):
        cfg = Settings(_env_file=None, **_base_settings_kwargs(**{field: "  valid-value  "}))
        assert getattr(cfg, field) == "valid-value"

    def test_reads_utf8_bom_env_file(self, tmp_path, monkeypatch):
        env_path = tmp_path / ".env"
        env_content = "\n".join(
            f"{k}={v}" for k, v in _base_settings_kwargs().items()
        )
        env_path.write_bytes(b"\xef\xbb\xbf" + env_content.encode("utf-8"))

        for key in _base_settings_kwargs():
            monkeypatch.delenv(key, raising=False)

        cfg = Settings(_env_file=env_path)
        assert cfg.NVIDIA_API_KEY == "test-nvidia-key"
        assert cfg.EMBEDDING_DIM == 384

    def test_ignores_decoy_cwd_env_file_at_runtime(self, tmp_path, monkeypatch):
        elsewhere = tmp_path / "other_cwd"
        elsewhere.mkdir()
        decoy_env = elsewhere / ".env"
        decoy_env.write_text(
            "\n".join(
                f"{k}={v}"
                for k, v in _base_settings_kwargs(
                    NVIDIA_API_KEY="",
                    EMBEDDING_DIM=999,
                ).items()
            ),
            encoding="utf-8",
        )

        monkeypatch.chdir(elsewhere)
        for key in _base_settings_kwargs():
            monkeypatch.delenv(key, raising=False)

        if (BASE_DIR / ".env").exists():
            cfg = Settings()
            assert cfg.NVIDIA_API_KEY.strip() != ""
            assert cfg.EMBEDDING_DIM != 999
        else:
            with pytest.raises(ValidationError) as exc_info:
                Settings()
            # If the decoy CWD .env had been read, EMBEDDING_DIM=999 would be present
            # and only NVIDIA_API_KEY would fail; missing anchored .env fails on all required fields.
            missing_fields = {err["loc"][0] for err in exc_info.value.errors()}
            assert "EMBEDDING_DIM" in missing_fields
