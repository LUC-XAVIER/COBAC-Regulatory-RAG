from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO, Protocol, runtime_checkable


@runtime_checkable
class Storage(Protocol):
    """Where original PDFs live. Swap LocalStorage for S3Storage (S3/MinIO) without
    touching the rest of the app."""

    def save(self, key: str, data: bytes) -> None: ...
    def open(self, key: str) -> BinaryIO: ...
    def read(self, key: str) -> bytes: ...
    def size(self, key: str) -> int: ...
    def iter_chunks(self, key: str, chunk_size: int = 65536) -> Iterator[bytes]: ...
    def delete(self, key: str) -> None: ...
    def exists(self, key: str) -> bool: ...


def _validate_storage_key(key: str) -> str:
    """Reject empty keys, absolute paths, backslashes, null bytes, and traversal segments."""
    if not isinstance(key, str) or not key or not key.strip():
        raise ValueError("Invalid storage key")
    if "\x00" in key or "\\" in key or key.startswith("/"):
        raise ValueError("Invalid storage key")
    parts = key.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("Invalid storage key")
    return "/".join(parts)


class LocalStorage:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def _path(self, key: str) -> Path:
        clean = _validate_storage_key(key)
        path = (self.root / clean).resolve()
        if not path.is_relative_to(self.root):  # blocks keys such as "../../secret"
            raise ValueError("Invalid storage key")
        return path

    def save(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def open(self, key: str) -> BinaryIO:
        return self._path(key).open("rb")

    def read(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def size(self, key: str) -> int:
        return self._path(key).stat().st_size

    def iter_chunks(self, key: str, chunk_size: int = 65536) -> Iterator[bytes]:
        path = self._path(key)
        with path.open("rb") as fh:
            while chunk := fh.read(chunk_size):
                yield chunk

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def exists(self, key: str) -> bool:
        return self._path(key).exists()


def _is_not_found_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return False
    code = str(response.get("Error", {}).get("Code", ""))
    if code:
        return code in {"404", "NoSuchKey", "NotFound"}
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return status == 404


class S3Storage:
    """S3 / MinIO-compatible object storage adapter implementing the Storage protocol."""

    def __init__(
        self,
        bucket: str,
        *,
        endpoint_url: str | None = None,
        region_name: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        prefix: str = "",
        force_path_style: bool = True,
        client: Any = None,
    ):
        if not bucket or not bucket.strip():
            raise ValueError("S3 bucket name must not be empty")
        self.bucket = bucket.strip()
        self.prefix = prefix.strip("/")
        if self.prefix:
            self.prefix = _validate_storage_key(self.prefix)
        if client is not None:
            self._client = client
        else:
            try:
                import boto3
                from botocore.config import Config as BotocoreConfig
            except ImportError as exc:
                raise RuntimeError(
                    "boto3 is required when STORAGE_BACKEND='s3'. Install it with `uv sync --extra s3`."
                ) from exc
            client_kwargs: dict[str, Any] = {
                "endpoint_url": endpoint_url or None,
                "region_name": region_name or None,
                "aws_access_key_id": access_key_id or None,
                "aws_secret_access_key": secret_access_key or None,
            }
            if force_path_style:
                client_kwargs["config"] = BotocoreConfig(s3={"addressing_style": "path"})
            self._client = boto3.client("s3", **client_kwargs)

    def _object_key(self, key: str) -> str:
        clean = _validate_storage_key(key)
        if self.prefix:
            return f"{self.prefix}/{clean}"
        return clean

    def save(self, key: str, data: bytes) -> None:
        self._client.put_object(Bucket=self.bucket, Key=self._object_key(key), Body=data)

    def open(self, key: str) -> BinaryIO:
        obj_key = self._object_key(key)
        try:
            response = self._client.get_object(Bucket=self.bucket, Key=obj_key)
        except Exception as exc:
            if _is_not_found_error(exc):
                raise FileNotFoundError(key) from exc
            raise
        return response["Body"]

    def read(self, key: str) -> bytes:
        stream = self.open(key)
        try:
            return stream.read()
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()

    def size(self, key: str) -> int:
        obj_key = self._object_key(key)
        try:
            response = self._client.head_object(Bucket=self.bucket, Key=obj_key)
        except Exception as exc:
            if _is_not_found_error(exc):
                raise FileNotFoundError(key) from exc
            raise
        return int(response["ContentLength"])

    def iter_chunks(self, key: str, chunk_size: int = 65536) -> Iterator[bytes]:
        stream = self.open(key)
        try:
            while chunk := stream.read(chunk_size):
                yield chunk
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=self._object_key(key))

    def exists(self, key: str) -> bool:
        obj_key = self._object_key(key)
        try:
            self._client.head_object(Bucket=self.bucket, Key=obj_key)
            return True
        except Exception as exc:
            if _is_not_found_error(exc):
                return False
            raise


def build_storage(cfg: Any, *, s3_client: Any = None) -> Storage:
    """Instantiate LocalStorage or S3Storage from application settings."""
    backend = getattr(cfg, "STORAGE_BACKEND", "local")
    if backend == "s3":
        return S3Storage(
            bucket=cfg.S3_BUCKET,
            endpoint_url=getattr(cfg, "S3_ENDPOINT_URL", None),
            region_name=getattr(cfg, "S3_REGION", None),
            access_key_id=getattr(cfg, "S3_ACCESS_KEY_ID", None),
            secret_access_key=getattr(cfg, "S3_SECRET_ACCESS_KEY", None),
            prefix=getattr(cfg, "S3_PREFIX", "") or "",
            force_path_style=getattr(cfg, "S3_FORCE_PATH_STYLE", True),
            client=s3_client,
        )
    return LocalStorage(cfg.STORAGE_DIR)
