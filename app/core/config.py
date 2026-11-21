from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    DATA_DIR: Path = BASE_DIR / "data"
    INDEX_PATH: Path = BASE_DIR / "data" / "index" / "faiss.index"
    CHUNKS_PATH: Path = BASE_DIR / "data" / "index" / "chunks.json"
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


settings = Settings()
