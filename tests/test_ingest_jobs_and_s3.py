import io
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from sqlalchemy import func, select

from app.api.auth_deps import require_admin
from app.core.config import Settings, settings
from app.core.security import hash_password
from app.db.models import AuditLog, Document, IngestJob, User, WebSource
from app.db.models import Chunk as ChunkRow
from app.db.session import get_session
from app.dependencies import get_embedding_model, get_storage
from app.main import app
from app.services.chunking import Chunk
from app.services.ingest_job_service import (
    QueuedFile,
    create_ingest_job,
    process_ingest_job,
    run_ingest_job_in_new_session,
)
from app.services.loader import PageText
from app.services.storage import (
    LocalStorage,
    S3Storage,
    Storage,
    _is_not_found_error,
    build_storage,
)

PDF_A = b"%PDF-1.4 fake pdf content A"
PDF_B = b"%PDF-1.4 fake pdf content B"


class FakeClientError(Exception):
    def __init__(self, code: str, status_code: int = 404):
        super().__init__(f"S3 error: {code}")
        self.response = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status_code}}


class FakeS3Client:
    """In-memory boto3-compatible S3 client double for deterministic unit tests."""

    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes):
        self.objects[(Bucket, Key)] = bytes(Body)
        return {"ETag": "fake-etag"}

    def get_object(self, *, Bucket: str, Key: str):
        data = self.objects.get((Bucket, Key))
        if data is None:
            raise FakeClientError("NoSuchKey", 404)
        return {"Body": io.BytesIO(data), "ContentLength": len(data)}

    def head_object(self, *, Bucket: str, Key: str):
        data = self.objects.get((Bucket, Key))
        if data is None:
            raise FakeClientError("404", 404)
        return {"ContentLength": len(data)}

    def delete_object(self, *, Bucket: str, Key: str):
        self.objects.pop((Bucket, Key), None)
        return {}


class RecordingEmbedding:
    def __init__(self):
        self.batch_sizes: list[int] = []

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        self.batch_sizes.append(len(texts))
        v = np.ones((len(texts), settings.EMBEDDING_DIM), dtype="float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def _create_user(session, *, email: str, role: str, password: str = "StrongPass!234") -> User:
    user = User(
        email=email,
        full_name="Test User",
        password_hash=hash_password(password),
        role=role,
        is_active=True,
    )
    session.add(user)
    session.flush()
    return user


def _login(client, email: str, password: str = "StrongPass!234") -> dict[str, str]:
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    csrf = resp.json()["csrf_token"]
    return {"X-CSRF-Token": csrf}


# ------------------------------------------------------------------ S3Storage


class TestS3Storage:
    def test_save_open_read_size_iter_chunks_exists_delete(self):
        client = FakeS3Client()
        storage = S3Storage(bucket="cobac-bucket", client=client)
        assert isinstance(storage, Storage)

        key = "documents/abc123.pdf"
        payload = b"0123456789" * 10

        assert not storage.exists(key)
        storage.save(key, payload)
        assert storage.exists(key)
        assert storage.size(key) == len(payload)
        assert storage.read(key) == payload

        with storage.open(key) as stream:
            assert stream.read() == payload

        chunks = list(storage.iter_chunks(key, chunk_size=16))
        assert len(chunks) > 1
        assert all(len(c) <= 16 for c in chunks)
        assert b"".join(chunks) == payload

        storage.delete(key)
        assert not storage.exists(key)

    def test_delete_missing_key_is_idempotent(self):
        storage = S3Storage(bucket="cobac-bucket", client=FakeS3Client())
        storage.delete("documents/missing.pdf")

    def test_open_read_size_missing_key_raises_file_not_found(self):
        storage = S3Storage(bucket="cobac-bucket", client=FakeS3Client())
        with pytest.raises(FileNotFoundError):
            storage.open("documents/missing.pdf")
        with pytest.raises(FileNotFoundError):
            storage.read("documents/missing.pdf")
        with pytest.raises(FileNotFoundError):
            storage.size("documents/missing.pdf")

    def test_prefix_namespaces_object_keys(self):
        client = FakeS3Client()
        storage = S3Storage(bucket="cobac-bucket", prefix="/prod/cobac/", client=client)
        storage.save("documents/file.pdf", b"hello")
        assert ("cobac-bucket", "prod/cobac/documents/file.pdf") in client.objects
        assert storage.exists("documents/file.pdf")
        assert storage.read("documents/file.pdf") == b"hello"

    def test_invalid_prefix_rejected(self):
        with pytest.raises(ValueError, match="Invalid storage key"):
            S3Storage(bucket="cobac-bucket", prefix="../escape", client=FakeS3Client())

    def test_no_such_bucket_is_not_masked_as_file_not_found(self):
        class MissingBucketClient(FakeS3Client):
            def get_object(self, *, Bucket: str, Key: str):
                raise FakeClientError("NoSuchBucket", 404)

            def head_object(self, *, Bucket: str, Key: str):
                raise FakeClientError("NoSuchBucket", 404)

        storage = S3Storage(bucket="missing-bucket", client=MissingBucketClient())
        assert _is_not_found_error(FakeClientError("NoSuchBucket", 404)) is False
        assert _is_not_found_error(FakeClientError("NoSuchKey", 404)) is True
        with pytest.raises(FakeClientError, match="NoSuchBucket"):
            storage.open("documents/a.pdf")
        with pytest.raises(FakeClientError, match="NoSuchBucket"):
            storage.exists("documents/a.pdf")

    def test_s3_storage_forwards_path_style_config_to_boto3(self):
        captured: dict = {}

        class FakeBoto3:
            @staticmethod
            def client(service_name, **kwargs):
                captured["service_name"] = service_name
                captured.update(kwargs)
                return FakeS3Client()

        class FakeConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        with (
            patch.dict("sys.modules", {"boto3": FakeBoto3, "botocore.config": SimpleNamespace(Config=FakeConfig)}),
        ):
            S3Storage(
                bucket="cobac-bucket",
                endpoint_url="http://minio.local:9000",
                force_path_style=True,
            )

        assert captured["service_name"] == "s3"
        assert captured["endpoint_url"] == "http://minio.local:9000"
        assert isinstance(captured["config"], FakeConfig)
        assert captured["config"].kwargs == {"s3": {"addressing_style": "path"}}

    @pytest.mark.parametrize(
        "bad_key",
        [
            "",
            "   ",
            "../outside.pdf",
            "documents/../../secret.pdf",
            "documents/./nested.pdf",
            "/etc/passwd",
            "documents\\evil.pdf",
            "documents/null\x00.pdf",
            "..",
            ".",
        ],
    )
    def test_path_traversal_and_invalid_keys_rejected(self, bad_key):
        storage = S3Storage(bucket="cobac-bucket", client=FakeS3Client())
        with pytest.raises(ValueError, match="Invalid storage key"):
            storage.save(bad_key, b"x")
        with pytest.raises(ValueError, match="Invalid storage key"):
            storage.exists(bad_key)
        with pytest.raises(ValueError, match="Invalid storage key"):
            storage.open(bad_key)
        with pytest.raises(ValueError, match="Invalid storage key"):
            storage.delete(bad_key)

    def test_local_storage_open_parity(self, tmp_path):
        storage = LocalStorage(tmp_path)
        assert isinstance(storage, Storage)
        storage.save("documents/local.pdf", b"local-bytes")
        with storage.open("documents/local.pdf") as fh:
            assert fh.read() == b"local-bytes"

    def test_build_storage_selects_backend(self, tmp_path):
        local_cfg = SimpleNamespace(STORAGE_BACKEND="local", STORAGE_DIR=tmp_path)
        assert isinstance(build_storage(local_cfg), LocalStorage)

        s3_cfg = SimpleNamespace(
            STORAGE_BACKEND="s3",
            STORAGE_DIR=tmp_path,
            S3_BUCKET="cobac-bucket",
            S3_ENDPOINT_URL="http://localhost:9000",
            S3_REGION="us-east-1",
            S3_ACCESS_KEY_ID="minioadmin",
            S3_SECRET_ACCESS_KEY="minioadmin",
            S3_PREFIX="docs",
        )
        fake_client = FakeS3Client()
        storage = build_storage(s3_cfg, s3_client=fake_client)
        assert isinstance(storage, S3Storage)
        assert storage.bucket == "cobac-bucket"

    def test_settings_rejects_s3_without_bucket(self):
        base_kwargs = {
            "EMBEDDING_DIM": 384,
            "EMBEDDING_MODEL": "intfloat/multilingual-e5-small",
            "NVIDIA_API_KEY": "test-key",
            "NVIDIA_BASE_URL": "https://example.com/v1",
            "NVIDIA_MODEL": "test-model",
            "SECRET_KEY": "a" * 32,
            "AUDIT_HMAC_KEY": "b" * 32,
            "STORAGE_BACKEND": "s3",
            "S3_BUCKET": None,
        }
        with pytest.raises(ValueError, match="S3_BUCKET"):
            Settings(_env_file=None, **base_kwargs)


# ------------------------------------------------------------ DB Schema Models


class TestIngestModels:
    def test_document_web_fields_and_web_source_model(self, db_session):
        now = datetime.now(UTC)
        doc = Document(
            filename="reglement.pdf",
            title="Reglement COBAC",
            sha256="a" * 64,
            storage_key="documents/" + "a" * 64 + ".pdf",
            source_url="https://www.sgcobac.org/docs/reglement.pdf",
            fetched_at=now,
        )
        source = WebSource(
            name="SG-COBAC Official",
            base_url="https://www.sgcobac.org/",
            issuer="COBAC",
            is_active=True,
            last_crawled_at=now,
        )
        db_session.add_all([doc, source])
        db_session.flush()

        loaded_doc = db_session.get(Document, doc.id)
        assert loaded_doc.source_url == "https://www.sgcobac.org/docs/reglement.pdf"
        assert loaded_doc.fetched_at is not None

        loaded_src = db_session.get(WebSource, source.id)
        assert loaded_src.issuer == "COBAC"
        assert loaded_src.is_active is True


# --------------------------------------------------------- Async Ingest Worker


class TestIngestJobService:
    def test_job_transitions_queued_running_completed_and_batches_embeddings(self, db_session, tmp_path):
        admin = _create_user(db_session, email="worker-admin@bank.cm", role="admin")
        storage = LocalStorage(tmp_path)
        embedder = RecordingEmbedding()

        job = create_ingest_job(db_session, created_by=admin.id, total_files=2)
        assert job.status == "queued"
        assert job.total_files == 2
        assert job.processed_files == 0

        # Generate 70 chunks for first file to verify batch_size=32 chunking (32, 32, 6)
        many_chunks = [
            Chunk(text=f"Article {i} contenu", source="a.pdf", page=1, heading=f"Article {i}", doc_title="Doc A")
            for i in range(70)
        ]
        one_chunk = [Chunk(text="Article 1 B", source="b.pdf", page=1, heading="Article 1", doc_title="Doc B")]

        pages_a = [PageText(source="a.pdf", page_number=1, text="Article 1")]
        pages_b = [PageText(source="b.pdf", page_number=1, text="Article 1")]

        observed_statuses: list[str] = []

        def fake_extract(path):
            current = db_session.get(IngestJob, job.id)
            observed_statuses.append(current.status)
            return pages_a if path.name == "a.pdf" else pages_b

        def fake_chunk(pages):
            return many_chunks if pages[0].source == "a.pdf" else one_chunk

        files = [QueuedFile(filename="a.pdf", data=PDF_A), QueuedFile(filename="b.pdf", data=PDF_B)]
        with (
            patch("app.services.document_service.extract_pages", side_effect=fake_extract),
            patch("app.services.document_service.chunk_pages", side_effect=fake_chunk),
        ):
            process_ingest_job(db_session, job.id, files, storage, embedder, batch_size=32)

        assert observed_statuses == ["running", "running"]
        db_session.refresh(job)
        assert job.status == "completed"
        assert job.processed_files == 2
        assert job.ingested_count == 2
        assert job.skipped_count == 0
        assert job.failed_count == 0
        assert job.total_chunks == 71
        assert job.started_at is not None
        assert job.finished_at is not None
        assert len(job.file_results) == 2
        # Verify batching: 70 -> [32, 32, 6], then 1 -> [1]
        assert embedder.batch_sizes == [32, 32, 6, 1]
        assert db_session.scalar(select(func.count()).select_from(ChunkRow)) == 71

    def test_job_transitions_to_partial_when_some_files_fail(self, db_session, tmp_path):
        admin = _create_user(db_session, email="partial-admin@bank.cm", role="admin")
        storage = LocalStorage(tmp_path)
        embedder = RecordingEmbedding()

        job = create_ingest_job(db_session, created_by=admin.id, total_files=2)
        pages = [PageText(source="good.pdf", page_number=1, text="Article 1")]
        chunks = [Chunk(text="Article 1", source="good.pdf", page=1, heading="Article 1", doc_title="Good")]

        files = [
            QueuedFile(filename="good.pdf", data=PDF_A),
            QueuedFile(filename="bad.txt", data=b"not a pdf"),
        ]
        with (
            patch("app.services.document_service.extract_pages", return_value=pages),
            patch("app.services.document_service.chunk_pages", return_value=chunks),
        ):
            process_ingest_job(db_session, job.id, files, storage, embedder)

        db_session.refresh(job)
        assert job.status == "partial"
        assert job.processed_files == 2
        assert job.ingested_count == 1
        assert job.failed_count == 1

    def test_job_transitions_to_failed_when_all_files_fail(self, db_session, tmp_path):
        admin = _create_user(db_session, email="failed-admin@bank.cm", role="admin")
        storage = LocalStorage(tmp_path)
        embedder = RecordingEmbedding()

        job = create_ingest_job(db_session, created_by=admin.id, total_files=1)
        files = [QueuedFile(filename="corrupt.pdf", data=b"not actually a pdf")]
        process_ingest_job(db_session, job.id, files, storage, embedder)

        db_session.refresh(job)
        assert job.status == "failed"
        assert job.processed_files == 1
        assert job.failed_count == 1
        assert job.ingested_count == 0

    def test_unexpected_exception_marks_job_failed_with_safe_error_message(self, db_session, tmp_path):
        admin = _create_user(db_session, email="boom-admin@bank.cm", role="admin")
        storage = LocalStorage(tmp_path)
        embedder = RecordingEmbedding()

        job = create_ingest_job(db_session, created_by=admin.id, total_files=1)
        files = [QueuedFile(filename="boom.pdf", data=PDF_A)]
        with patch("app.services.ingest_job_service.ingest_pdf", side_effect=RuntimeError("sensitive /path/secret")):
            process_ingest_job(db_session, job.id, files, storage, embedder)

        db_session.refresh(job)
        assert job.status == "failed"
        assert job.error_message == "Internal ingestion error"
        assert job.finished_at is not None
        actions = set(db_session.scalars(select(AuditLog.action)).all())
        assert "ingest_job_finished" in actions

    def test_run_ingest_job_in_new_session_opens_and_closes_session(self, db_session, tmp_path):
        admin = _create_user(db_session, email="factory-admin@bank.cm", role="admin")
        storage = LocalStorage(tmp_path)
        embedder = RecordingEmbedding()
        job = create_ingest_job(db_session, created_by=admin.id, total_files=1)
        db_session.commit()

        closed = False

        class SessionWrapper:
            def __enter__(self):
                return db_session

            def __exit__(self, exc_type, exc, tb):
                nonlocal closed
                closed = True
                return False

        run_ingest_job_in_new_session(
            job.id,
            [QueuedFile(filename="bad.txt", data=b"x")],
            storage,
            embedder,
            session_factory=SessionWrapper,
        )
        assert closed is True
        db_session.refresh(job)
        assert job.status == "failed"

    def test_job_records_duplicate_outcome_and_audit_log(self, db_session, tmp_path):
        admin = _create_user(db_session, email="dup-admin@bank.cm", role="admin")
        storage = LocalStorage(tmp_path)
        embedder = RecordingEmbedding()

        pages = [PageText(source="dup.pdf", page_number=1, text="Article 1")]
        chunks = [Chunk(text="Article 1", source="dup.pdf", page=1, heading="Article 1", doc_title="Dup")]

        job = create_ingest_job(db_session, created_by=admin.id, total_files=2)
        files = [
            QueuedFile(filename="dup1.pdf", data=PDF_A),
            QueuedFile(filename="dup2.pdf", data=PDF_A),
        ]
        with (
            patch("app.services.document_service.extract_pages", return_value=pages),
            patch("app.services.document_service.chunk_pages", return_value=chunks),
        ):
            process_ingest_job(db_session, job.id, files, storage, embedder)

        db_session.refresh(job)
        assert job.status == "completed"
        assert job.ingested_count == 1
        assert job.skipped_count == 1
        assert job.failed_count == 0
        actions = set(db_session.scalars(select(AuditLog.action)).all())
        assert "document_skipped" in actions

    def test_overlong_filename_is_clamped_and_does_not_abort_batch(self, db_session, tmp_path):
        admin = _create_user(db_session, email="longname-admin@bank.cm", role="admin")
        storage = LocalStorage(tmp_path)
        embedder = RecordingEmbedding()

        long_name = ("a" * 300) + ".pdf"
        pages = [PageText(source="ok.pdf", page_number=1, text="Article 1")]
        chunks = [Chunk(text="Article 1", source="ok.pdf", page=1, heading="Article 1", doc_title="Doc")]

        job = create_ingest_job(db_session, created_by=admin.id, total_files=2)
        files = [
            QueuedFile(filename=long_name, data=PDF_A),
            QueuedFile(filename="second.pdf", data=PDF_B),
        ]
        with (
            patch("app.services.document_service.extract_pages", return_value=pages),
            patch("app.services.document_service.chunk_pages", return_value=chunks),
        ):
            process_ingest_job(db_session, job.id, files, storage, embedder)

        db_session.refresh(job)
        assert job.status == "completed"
        assert job.processed_files == 2
        assert job.ingested_count == 2
        assert len(job.file_results[0]["filename"]) <= 255
        assert job.file_results[0]["filename"].endswith(".pdf")

    def test_embed_passages_forwards_configured_batch_size_over_32(self, db_session, tmp_path):
        admin = _create_user(db_session, email="batch64-admin@bank.cm", role="admin")
        storage = LocalStorage(tmp_path)
        received_batch_sizes: list[int] = []

        class BatchAwareEmbedding:
            def embed_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
                received_batch_sizes.append(batch_size)
                v = np.ones((len(texts), settings.EMBEDDING_DIM), dtype="float32")
                return v / np.linalg.norm(v, axis=1, keepdims=True)

        chunks = [
            Chunk(text=f"Art {i}", source="big.pdf", page=1, heading=f"Art {i}", doc_title="Big")
            for i in range(50)
        ]
        pages = [PageText(source="big.pdf", page_number=1, text="Art 1")]
        job = create_ingest_job(db_session, created_by=admin.id, total_files=1)
        with (
            patch("app.services.document_service.extract_pages", return_value=pages),
            patch("app.services.document_service.chunk_pages", return_value=chunks),
        ):
            process_ingest_job(
                db_session, job.id, [QueuedFile(filename="big.pdf", data=PDF_A)], storage, BatchAwareEmbedding(), batch_size=64
            )

        assert received_batch_sizes == [64]

    def test_background_worker_default_session_factory_guarded_in_tests(self, tmp_path):
        with pytest.raises(RuntimeError, match="live DB"):
            run_ingest_job_in_new_session(1, [], LocalStorage(tmp_path), RecordingEmbedding())


# ----------------------------------------------------------- Async HTTP Routes


class TestAsyncIngestEndpoints:
    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_batch_pdf_upload_returns_202_and_polling_shows_completion(self, client, db_session, tmp_path):
        admin = _create_user(db_session, email="batch-admin@bank.cm", role="admin")
        storage = LocalStorage(tmp_path)
        embedder = RecordingEmbedding()

        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: storage
        app.dependency_overrides[get_embedding_model] = lambda: embedder
        app.dependency_overrides[require_admin] = lambda: admin

        pages = [PageText(source="a.pdf", page_number=1, text="Article 1")]
        chunks = [Chunk(text="Article 1", source="a.pdf", page=1, heading="Article 1", doc_title="Doc")]

        with (
            patch("app.services.document_service.extract_pages", return_value=pages),
            patch("app.services.document_service.chunk_pages", return_value=chunks),
            patch("app.api.v1.ingest._run_background_ingest_job") as mock_runner,
        ):
            response = client.post(
                "/api/v1/ingest",
                files=[
                    ("files", ("a.pdf", io.BytesIO(PDF_A), "application/pdf")),
                    ("files", ("b.pdf", io.BytesIO(PDF_B), "application/pdf")),
                ],
            )

        assert response.status_code == 202
        body = response.json()
        assert body["status"] == "queued"
        assert body["total_files"] == 2
        job_id = body["job_id"]
        assert isinstance(job_id, int)
        assert mock_runner.called

        # Poll before worker runs: status is queued
        poll_queued = client.get(f"/api/v1/ingest/jobs/{job_id}")
        assert poll_queued.status_code == 200
        assert poll_queued.json()["status"] == "queued"
        assert poll_queued.json()["processed_files"] == 0

        # Execute the queued job using the captured queued files
        call_args = mock_runner.call_args
        queued_files = call_args.kwargs.get("queued_files") or call_args.args[1]
        with (
            patch("app.services.document_service.extract_pages", return_value=pages),
            patch("app.services.document_service.chunk_pages", return_value=chunks),
        ):
            process_ingest_job(db_session, job_id, queued_files, storage, embedder)

        # Poll after worker finishes: status is completed and no storage_key leaked
        poll_done = client.get(f"/api/v1/ingest/jobs/{job_id}")
        assert poll_done.status_code == 200
        done_data = poll_done.json()
        assert done_data["status"] == "completed"
        assert done_data["processed_files"] == 2
        assert done_data["ingested_count"] == 2
        assert done_data["total_chunks"] == 2
        assert "storage_key" not in str(done_data)

        # Audit log recorded queued + ingested + finished
        actions = set(db_session.scalars(select(AuditLog.action)).all())
        assert "ingest_job_queued" in actions
        assert "ingest_job_finished" in actions

    def test_single_file_with_async_query_param_returns_202(self, client, db_session, tmp_path):
        admin = _create_user(db_session, email="async-single@bank.cm", role="admin")
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: RecordingEmbedding()
        app.dependency_overrides[require_admin] = lambda: admin

        with patch("app.api.v1.ingest._run_background_ingest_job"):
            resp = client.post(
                "/api/v1/ingest?async=true",
                files=[("files", ("single.pdf", io.BytesIO(PDF_A), "application/pdf"))],
            )
        assert resp.status_code == 202
        assert resp.json()["status"] == "queued"
        assert resp.json()["total_files"] == 1

    def test_unknown_job_returns_404(self, client, db_session):
        admin = _create_user(db_session, email="notfound-admin@bank.cm", role="admin")
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[require_admin] = lambda: admin

        resp = client.get("/api/v1/ingest/jobs/999999")
        assert resp.status_code == 404

    def test_rbac_and_csrf_enforced_on_async_ingest_and_job_status(self, client, db_session, tmp_path):
        regular = _create_user(db_session, email="regular-user@bank.cm", role="user")
        admin = _create_user(db_session, email="real-admin@bank.cm", role="admin")
        job = create_ingest_job(db_session, created_by=admin.id, total_files=1)
        db_session.commit()

        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: RecordingEmbedding()

        # Unauthenticated -> 401
        assert client.get(f"/api/v1/ingest/jobs/{job.id}").status_code == 401
        assert (
            client.post(
                "/api/v1/ingest?async=true",
                files=[("files", ("a.pdf", io.BytesIO(PDF_A), "application/pdf"))],
            ).status_code
            == 401
        )

        # Authenticated regular user -> 403 on job status and ingest
        user_headers = _login(client, regular.email)
        assert client.get(f"/api/v1/ingest/jobs/{job.id}").status_code == 403
        assert (
            client.post(
                "/api/v1/ingest?async=true",
                headers=user_headers,
                files=[("files", ("a.pdf", io.BytesIO(PDF_A), "application/pdf"))],
            ).status_code
            == 403
        )

        # Authenticated admin without CSRF -> 403 on POST, 200 on GET
        admin_headers = _login(client, admin.email)
        assert client.get(f"/api/v1/ingest/jobs/{job.id}").status_code == 200
        assert (
            client.post(
                "/api/v1/ingest?async=true",
                files=[("files", ("a.pdf", io.BytesIO(PDF_A), "application/pdf"))],
            ).status_code
            == 403
        )
        # With CSRF -> 202
        with patch("app.api.v1.ingest._run_background_ingest_job"):
            ok = client.post(
                "/api/v1/ingest?async=true",
                headers=admin_headers,
                files=[("files", ("a.pdf", io.BytesIO(PDF_A), "application/pdf"))],
            )
        assert ok.status_code == 202

    def test_rejects_batch_exceeding_max_ingest_batch_files(self, client, db_session, tmp_path, monkeypatch):
        admin = _create_user(db_session, email="cap-admin@bank.cm", role="admin")
        monkeypatch.setattr(settings, "MAX_INGEST_BATCH_FILES", 1)
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: RecordingEmbedding()
        app.dependency_overrides[require_admin] = lambda: admin

        resp = client.post(
            "/api/v1/ingest",
            files=[
                ("files", ("a.pdf", io.BytesIO(PDF_A), "application/pdf")),
                ("files", ("b.pdf", io.BytesIO(PDF_B), "application/pdf")),
            ],
        )
        assert resp.status_code == 400
        assert "maximum 1" in resp.json()["detail"]

    def test_rejects_batch_exceeding_max_ingest_batch_mb(self, client, db_session, tmp_path, monkeypatch):
        admin = _create_user(db_session, email="mbcap-admin@bank.cm", role="admin")
        monkeypatch.setattr(settings, "MAX_INGEST_BATCH_MB", 1)
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: RecordingEmbedding()
        app.dependency_overrides[require_admin] = lambda: admin

        chunk_600kb = b"%PDF-1.4 " + (b"x" * (600 * 1024))
        resp = client.post(
            "/api/v1/ingest",
            files=[
                ("files", ("a.pdf", io.BytesIO(chunk_600kb), "application/pdf")),
                ("files", ("b.pdf", io.BytesIO(chunk_600kb), "application/pdf")),
            ],
        )
        assert resp.status_code == 413
        assert "1 MB" in resp.json()["detail"]

    def test_multi_file_with_async_false_runs_synchronously(self, client, db_session, tmp_path):
        admin = _create_user(db_session, email="sync-multi@bank.cm", role="admin")
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: RecordingEmbedding()
        app.dependency_overrides[require_admin] = lambda: admin

        pages = [PageText(source="a.pdf", page_number=1, text="Article 1")]
        chunks = [Chunk(text="Article 1", source="a.pdf", page=1, heading="Article 1", doc_title="Doc")]
        with (
            patch("app.services.document_service.extract_pages", return_value=pages),
            patch("app.services.document_service.chunk_pages", return_value=chunks),
        ):
            resp = client.post(
                "/api/v1/ingest?async=false",
                files=[
                    ("files", ("a.pdf", io.BytesIO(PDF_A), "application/pdf")),
                    ("files", ("b.pdf", io.BytesIO(PDF_B), "application/pdf")),
                ],
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["ingested"] == ["a.pdf", "b.pdf"]
        assert body["total_chunks"] == 2

    def test_async_ingest_uses_injected_session_factory_end_to_end(self, client, db_session, tmp_path):
        from app.db.session import get_session_factory

        admin = _create_user(db_session, email="e2e-factory@bank.cm", role="admin")

        class NonClosingSession:
            def __enter__(self):
                return db_session

            def __exit__(self, exc_type, exc, tb):
                return False

        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_session_factory] = lambda: NonClosingSession
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: RecordingEmbedding()
        app.dependency_overrides[require_admin] = lambda: admin

        pages = [PageText(source="e2e.pdf", page_number=1, text="Article 1")]
        chunks = [Chunk(text="Article 1", source="e2e.pdf", page=1, heading="Article 1", doc_title="Doc")]
        with (
            patch("app.services.document_service.extract_pages", return_value=pages),
            patch("app.services.document_service.chunk_pages", return_value=chunks),
        ):
            resp = client.post(
                "/api/v1/ingest?async=true",
                files=[("files", ("e2e.pdf", io.BytesIO(PDF_A), "application/pdf"))],
            )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        poll = client.get(f"/api/v1/ingest/jobs/{job_id}")
        assert poll.status_code == 200
        assert poll.json()["status"] == "completed"
        assert poll.json()["ingested_count"] == 1
