from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DIR: Path = BASE_DIR / "data" / "raw"
    STORAGE_DIR: Path = BASE_DIR / "data" / "storage"

    EMBEDDING_DIM: int
    EMBEDDING_MODEL: str
    MAX_CHARS: int
    OVERLAP_CHARS: int

    NVIDIA_API_KEY: str
    NVIDIA_BASE_URL: str
    NVIDIA_MODEL: str

    TOP_K: int = 5
    MIN_SCORE: float = 0.78
    MAX_UPLOAD_MB: int = 25

    DATABASE_URL: str | None = None

    SECRET_KEY: str = Field(min_length=32)
    COOKIE_SECURE: bool = True
    SESSION_IDLE_MINUTES: int = 30
    SESSION_MAX_HOURS: int = 12
    MAX_LOGIN_ATTEMPTS: int = 5
    LOCKOUT_MINUTES: int = 15
    LOGIN_RATE_LIMIT_PER_MINUTE: int = 10
    CORS_ORIGINS: list[str] = ["http://localhost:5173"]
    

settings = Settings()
