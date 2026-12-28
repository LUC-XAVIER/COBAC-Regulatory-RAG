from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DIR: Path = BASE_DIR / "data" / "raw"
    STORAGE_DIR: Path = BASE_DIR / "data" / "storage"

    EMBEDDING_DIM: int
    EMBEDDING_MODEL: str
    # Deprecated: superseded by MAX_TOKENS / OVERLAP_TOKENS in Chunking v2 (kept for .env backwards compatibility).
    MAX_CHARS: int = 1800
    OVERLAP_CHARS: int = 200
    MAX_TOKENS: int = Field(default=440, ge=32, le=500)
    OVERLAP_TOKENS: int = Field(default=50, ge=0)

    NVIDIA_API_KEY: str
    NVIDIA_BASE_URL: str
    NVIDIA_MODEL: str

    TOP_K: int = 5
    MIN_SCORE: float = 0.78
    MAX_UPLOAD_MB: int = 25

    OCR_ENABLED: bool = False
    OCR_MIN_CHARS_PER_PAGE: int = Field(default=40, ge=0)
    OCR_LANGUAGE: str = Field(default="fra", pattern=r"^[a-z_]+(\+[a-z_]+)*$")
    OCR_TIMEOUT_SECONDS: int = Field(default=120, ge=1)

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


settings = Settings()
