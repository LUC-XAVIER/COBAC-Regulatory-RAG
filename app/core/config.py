from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8-sig",
        extra="ignore",
    )

    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DIR: Path = BASE_DIR / "data" / "raw"
    STORAGE_DIR: Path = BASE_DIR / "data" / "storage"
    STORAGE_BACKEND: Literal["local", "s3"] = "local"
    S3_BUCKET: str | None = None
    S3_ENDPOINT_URL: str | None = None
    S3_REGION: str = "us-east-1"
    S3_ACCESS_KEY_ID: str | None = None
    S3_SECRET_ACCESS_KEY: str | None = None
    S3_PREFIX: str = ""
    S3_FORCE_PATH_STYLE: bool = True

    EMBEDDING_DIM: int
    EMBEDDING_MODEL: str
    EMBEDDING_BATCH_SIZE: int = Field(default=32, ge=1, le=256)
    # Deprecated: superseded by MAX_TOKENS / OVERLAP_TOKENS in Chunking v2 (kept for .env backwards compatibility).
    MAX_CHARS: int = 1800
    OVERLAP_CHARS: int = 200
    MAX_TOKENS: int = Field(default=440, ge=32, le=500)
    OVERLAP_TOKENS: int = Field(default=50, ge=0)

    NVIDIA_API_KEY: str
    NVIDIA_BASE_URL: str
    NVIDIA_MODEL: str
    INTENT_MODEL: str = ""
    INTENT_TIMEOUT_SECONDS: int = Field(default=15, ge=1, le=120)

    TOP_K: int = 5
    MIN_SCORE: float = 0.78
    MAX_UPLOAD_MB: int = 25
    MAX_INGEST_BATCH_FILES: int = Field(default=50, ge=1, le=500)
    MAX_INGEST_BATCH_MB: int = Field(default=100, ge=1)

    OCR_ENABLED: bool = False
    OCR_MIN_CHARS_PER_PAGE: int = Field(default=40, ge=0)
    OCR_LANGUAGE: str = Field(default="fra", pattern=r"^[a-z_]+(\+[a-z_]+)*$")
    OCR_TIMEOUT_SECONDS: int = Field(default=120, ge=1)

    WEB_USER_AGENT: str = "COBAC-Regulatory-RAG-Bot/1.0 (+https://cobac-rag.local/bot)"
    WEB_CRAWL_DELAY_SECONDS: float = Field(default=1.0, ge=0.0, le=30.0)
    WEB_FETCH_TIMEOUT_SECONDS: float = Field(default=20.0, ge=1.0, le=120.0)
    WEB_MAX_HTML_MB: int = Field(default=5, ge=1, le=25)

    DATABASE_URL: str | None = None

    SECRET_KEY: str = Field(min_length=32)
    AUDIT_HMAC_KEY: str = Field(min_length=32)
    COOKIE_SECURE: bool = True
    SESSION_IDLE_MINUTES: int = 30
    SESSION_MAX_HOURS: int = 12
    MAX_LOGIN_ATTEMPTS: int = 5
    LOCKOUT_MINUTES: int = 15
    LOGIN_RATE_LIMIT_PER_MINUTE: int = Field(default=10, ge=1)
    INVITE_RATE_LIMIT_PER_MINUTE: int = Field(default=10, ge=1)
    ASK_RATE_LIMIT_PER_MINUTE: int = Field(default=20, ge=1)
    INGEST_RATE_LIMIT_PER_HOUR: int = Field(default=10, ge=1)
    INVITE_EXPIRE_HOURS: int = Field(default=48, ge=1)
    CORS_ORIGINS: list[str] = ["http://localhost:5173"]

    @field_validator("NVIDIA_API_KEY", "NVIDIA_BASE_URL", "NVIDIA_MODEL", "EMBEDDING_MODEL")
    @classmethod
    def _validate_non_empty_provider_setting(cls, value: str, info: ValidationInfo) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} must not be empty")
        return cleaned

    @model_validator(mode="after")
    def _resolve_intent_model(self) -> "Settings":
        cleaned = self.INTENT_MODEL.strip()
        self.INTENT_MODEL = cleaned if cleaned else self.NVIDIA_MODEL
        return self

    @model_validator(mode="after")
    def _distinct_audit_hmac_key(self) -> "Settings":
        if self.AUDIT_HMAC_KEY == self.SECRET_KEY:
            raise ValueError("AUDIT_HMAC_KEY must be distinct from SECRET_KEY")
        return self

    @model_validator(mode="after")
    def _validate_token_chunk_settings(self) -> "Settings":
        if self.OVERLAP_TOKENS >= self.MAX_TOKENS:
            raise ValueError("OVERLAP_TOKENS must be strictly less than MAX_TOKENS")
        return self

    @model_validator(mode="after")
    def _validate_storage_backend(self) -> "Settings":
        if self.STORAGE_BACKEND == "s3" and not (self.S3_BUCKET and self.S3_BUCKET.strip()):
            raise ValueError("S3_BUCKET must be set when STORAGE_BACKEND='s3'")
        return self


settings = Settings()
