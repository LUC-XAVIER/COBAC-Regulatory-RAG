import io
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from sqlalchemy import func, select

from app.api.auth_deps import require_admin
from app.core.config import settings
from app.db.models import Chunk as ChunkRow
from app.db.models import Document
from app.db.session import get_session
from app.dependencies import get_embedding_model, get_storage
from app.main import app
from app.services.chunking import Chunk
from app.services.loader import PageText
from app.services.storage import LocalStorage

PDF = b"%PDF-1.4 fake pdf content"


class FakeEmbedding:
    def embed_passages(self, texts):
        v = np.random.rand(len(texts), settings.EMBEDDING_DIM).astype("float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def use(session, storage):
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_embedding_model] = lambda: FakeEmbedding()
    app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id=1, role="admin")


def post_pdf(client, name="test.pdf", data=PDF):
    return client.post("/api/v1/ingest", files=[("files", (name, io.BytesIO(data), "application/pdf"))])


def fake_pipeline():
    pages = [PageText(source="test.pdf", page_number=1, text="Article 1 Content")]
    chunks = [Chunk(text="Article 1 Content", source="test.pdf", page=1, heading="Article 1", doc_title="test")]
    return (
        patch("app.services.document_service.extract_pages", return_value=pages),
        patch("app.services.document_service.chunk_pages", return_value=chunks),
    )


class TestIngestEndpoint:
    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_rejects_non_pdf_extension(self, client, tmp_path):
        use(MagicMock(), LocalStorage(tmp_path))
        response = client.post("/api/v1/ingest", files=[("files", ("test.txt", io.BytesIO(b"x"), "text/plain"))])
        data = response.json()
        assert response.status_code == 200
        assert data["status"] == "failure"
        assert "test.txt" in data["failed"]

    def test_rejects_file_named_pdf_that_is_not_a_pdf(self, client, tmp_path):
        use(MagicMock(), LocalStorage(tmp_path))
        data = post_pdf(client, data=b"just text").json()
        assert data["status"] == "failure"
        assert "test.pdf" in data["failed"]

    def test_rejects_file_over_size_limit(self, client, tmp_path, monkeypatch):
        use(MagicMock(), LocalStorage(tmp_path))
        monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 0)
        assert post_pdf(client).json()["failed"] == ["test.pdf"]

    def test_no_files_returns_422(self, client, tmp_path):
        use(MagicMock(), LocalStorage(tmp_path))
        assert client.post("/api/v1/ingest").status_code == 422

    def test_accepts_pdf_and_stores_everything(self, client, tmp_path, db_session):
        storage = LocalStorage(tmp_path)
        use(db_session, storage)
        p1, p2 = fake_pipeline()
        with p1, p2:
            response = post_pdf(client)

        data = response.json()
        assert response.status_code == 200
        assert data["status"] == "success"
        assert data["ingested"] == ["test.pdf"]
        assert data["total_chunks"] == 1

        document = db_session.scalar(select(Document))
        assert document.filename == "test.pdf"
        assert storage.exists(document.storage_key)
        assert db_session.scalar(select(func.count()).select_from(ChunkRow)) == 1

    def test_same_file_twice_is_skipped(self, client, tmp_path, db_session):
        use(db_session, LocalStorage(tmp_path))
        p1, p2 = fake_pipeline()
        with p1, p2:
            post_pdf(client)
            data = post_pdf(client).json()

        assert data["skipped"] == ["test.pdf"]
        assert data["ingested"] == []
        assert data["status"] == "success"
        assert db_session.scalar(select(func.count()).select_from(Document)) == 1

    def test_pdf_without_text_fails_and_leaves_nothing_behind(self, client, tmp_path, db_session):
        storage = LocalStorage(tmp_path)
        use(db_session, storage)
        with patch("app.services.document_service.extract_pages", return_value=[]):
            data = post_pdf(client).json()

        assert data["status"] == "failure"
        assert db_session.scalar(select(func.count()).select_from(Document)) == 0
        assert not list(tmp_path.rglob("*.pdf"))