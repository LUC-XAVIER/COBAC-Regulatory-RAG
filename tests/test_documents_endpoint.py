import hashlib
from datetime import date

import numpy as np
import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import settings
from app.core.security import hash_password
from app.db.models import AuditLog, Document, User
from app.db.models import Chunk as ChunkRow
from app.db.session import get_session
from app.dependencies import get_storage
from app.main import app
from app.services.retriever import Retriever
from app.services.storage import LocalStorage

PASSWORD = "correct horse battery staple"
PDF_BYTES = b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n%%EOF\n"
DIM = settings.EMBEDDING_DIM


def basis(i: int) -> list[float]:
    v = np.zeros(DIM, dtype="float32")
    v[i] = 1.0
    return v.tolist()


class FakeQueryEmbedding:
    def __init__(self, vector: list[float]):
        self.vector = np.array([vector], dtype="float32")

    def embed_query(self, query: str):
        return self.vector


@pytest.fixture(autouse=True)
def _setup(monkeypatch, db_session, tmp_path):
    monkeypatch.setattr(settings, "COOKIE_SECURE", False)
    storage = LocalStorage(tmp_path)
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[get_storage] = lambda: storage
    yield storage
    app.dependency_overrides.clear()


def make_user(session, email: str, role: str = "user") -> User:
    user = User(
        email=email,
        full_name=f"Test {role.title()}",
        password_hash=hash_password(PASSWORD),
        role=role,
    )
    session.add(user)
    session.commit()
    return user


def login_as(client, session, email: str, role: str = "user") -> dict[str, str]:
    make_user(session, email=email, role=role)
    resp = client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD})
    assert resp.status_code == 200
    return {"X-CSRF-Token": resp.json()["csrf_token"]}


def seed_document(
    session,
    storage: LocalStorage | None = None,
    *,
    filename: str = "cobac_r_2018_01.pdf",
    title: str = "Règlement COBAC EMF 2018/01 relatif au capital minimum",
    doc_type: str | None = "reglement",
    issuer: str | None = "COBAC",
    reference: str | None = "EMF 2018/01",
    published_on: date | None = date(2018, 4, 15),
    status: str = "in_force",
    language: str = "fr",
    page_count: int = 12,
    pdf_bytes: bytes = PDF_BYTES,
    save_file: bool = True,
    chunks: list[tuple[str, str, int, int | None, int]] | None = None,
) -> Document:
    unique_payload = pdf_bytes + f"\n%{filename}:{title}:{reference}".encode()
    digest = hashlib.sha256(unique_payload).hexdigest()
    key = f"documents/{digest}.pdf"
    if storage is not None and save_file:
        storage.save(key, unique_payload)

    doc = Document(
        filename=filename,
        title=title,
        sha256=digest,
        storage_key=key,
        size_bytes=len(unique_payload),
        doc_type=doc_type,
        issuer=issuer,
        reference=reference,
        published_on=published_on,
        status=status,
        language=language,
        page_count=page_count,
    )
    session.add(doc)
    session.flush()

    if chunks is not None:
        for pos, (heading, text, page, page_end, vec_idx) in enumerate(chunks):
            session.add(
                ChunkRow(
                    document_id=doc.id,
                    position=pos,
                    heading=heading,
                    text=text,
                    page=page,
                    page_end=page_end,
                    embedding=basis(vec_idx),
                )
            )
    session.commit()
    return doc


class TestAuthenticationRequired:
    def test_unauthenticated_requests_return_401_on_all_document_endpoints(self, client, db_session, _setup):
        doc = seed_document(db_session, _setup)

        assert client.get("/api/v1/documents").status_code == 401
        assert client.get(f"/api/v1/documents/{doc.id}").status_code == 401
        assert client.get(f"/api/v1/documents/{doc.id}/file").status_code == 401
        assert client.patch(f"/api/v1/documents/{doc.id}", json={"status": "abrogated"}).status_code == 401
        assert client.delete(f"/api/v1/documents/{doc.id}").status_code == 401


class TestListDocuments:
    def test_authenticated_user_lists_documents_without_leaking_storage_key(
        self, client, db_session, _setup, tmp_path
    ):
        doc = seed_document(db_session, _setup)
        login_as(client, db_session, "analyst@bank.cm", role="user")

        resp = client.get("/api/v1/documents")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 1
        assert body["limit"] == 50
        assert body["offset"] == 0
        assert len(body["items"]) == 1

        item = body["items"][0]
        assert item["id"] == doc.id
        assert item["filename"] == doc.filename
        assert item["title"] == doc.title
        assert item["issuer"] == "COBAC"
        assert item["status"] == "in_force"
        assert "storage_key" not in item
        assert doc.storage_key not in resp.text
        assert str(tmp_path) not in resp.text

    def test_search_and_multi_facet_filters_and_pagination(self, client, db_session, _setup):
        seed_document(
            db_session,
            _setup,
            filename="cobac_2018.pdf",
            title="Règlement COBAC sur le capital minimum des EMF",
            doc_type="reglement",
            issuer="COBAC",
            reference="EMF 2018/01",
            published_on=date(2018, 4, 15),
            status="in_force",
            language="fr",
        )
        seed_document(
            db_session,
            _setup,
            filename="beac_2020.pdf",
            title="Instruction BEAC relative aux taux de réserves obligatoires",
            doc_type="instruction",
            issuer="BEAC",
            reference="BEAC 2020/04",
            published_on=date(2020, 9, 1),
            status="amended",
            language="fr",
        )
        seed_document(
            db_session,
            _setup,
            filename="cemac_2015_en.pdf",
            title="CEMAC Directive on anti-money laundering",
            doc_type="directive",
            issuer="CEMAC",
            reference="CEMAC 2015/02",
            published_on=date(2015, 6, 10),
            status="abrogated",
            language="en",
        )
        login_as(client, db_session, "analyst@bank.cm", role="user")

        # Keyword search across title / reference
        r = client.get("/api/v1/documents", params={"q": "réserves"})
        assert r.status_code == 200
        assert [d["filename"] for d in r.json()["items"]] == ["beac_2020.pdf"]

        r = client.get("/api/v1/documents", params={"q": "EMF 2018/01"})
        assert r.status_code == 200
        assert [d["filename"] for d in r.json()["items"]] == ["cobac_2018.pdf"]

        # Issuer & doc_type filters (case-insensitive)
        r = client.get("/api/v1/documents", params={"issuer": "cobac", "doc_type": "REGLEMENT"})
        assert r.status_code == 200
        assert [d["filename"] for d in r.json()["items"]] == ["cobac_2018.pdf"]

        # Status & language filters
        r = client.get("/api/v1/documents", params={"status": "abrogated", "language": "en"})
        assert r.status_code == 200
        assert [d["filename"] for d in r.json()["items"]] == ["cemac_2015_en.pdf"]

        # Year range filter
        r = client.get("/api/v1/documents", params={"year_from": 2017, "year_to": 2020})
        assert r.status_code == 200
        assert r.json()["total"] == 2
        assert {d["filename"] for d in r.json()["items"]} == {"cobac_2018.pdf", "beac_2020.pdf"}

        # Invalid year range
        r = client.get("/api/v1/documents", params={"year_from": 2022, "year_to": 2018})
        assert r.status_code == 422

        # LIKE wildcard characters are escaped literally
        r = client.get("/api/v1/documents", params={"q": "%"})
        assert r.status_code == 200
        assert r.json()["total"] == 0

        # Pagination
        r = client.get("/api/v1/documents", params={"limit": 2, "offset": 1})
        assert r.status_code == 200
        assert r.json()["total"] == 3
        assert len(r.json()["items"]) == 2
        assert r.json()["limit"] == 2
        assert r.json()["offset"] == 1


class TestDocumentDetail:
    def test_authenticated_user_inspects_document_detail_and_outline(
        self, client, db_session, _setup, tmp_path
    ):
        doc = seed_document(
            db_session,
            _setup,
            chunks=[
                ("Article 1", "Définitions générales.", 1, 1, 0),
                ("Article 2", "Première partie du capital minimum.", 2, 2, 1),
                ("Article 2", "Suite du capital minimum.", 2, 3, 2),
                ("", "Texte sans titre.", 3, 3, 3),
                ("Article 3", "Sanctions applicables.", 4, 5, 4),
            ],
        )
        login_as(client, db_session, "analyst@bank.cm", role="user")

        resp = client.get(f"/api/v1/documents/{doc.id}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["id"] == doc.id
        assert body["chunk_count"] == 5
        assert "storage_key" not in body
        assert doc.storage_key not in resp.text
        assert str(tmp_path) not in resp.text

        # Consecutive chunks with same heading are merged; empty headings omitted
        assert body["outline"] == [
            {"heading": "Article 1", "page": 1, "page_end": 1},
            {"heading": "Article 2", "page": 2, "page_end": 3},
            {"heading": "Article 3", "page": 4, "page_end": 5},
        ]

    def test_detail_returns_404_for_missing_document(self, client, db_session):
        login_as(client, db_session, "analyst@bank.cm", role="user")
        assert client.get("/api/v1/documents/999999").status_code == 404


class TestDocumentStreaming:
    def test_authenticated_user_streams_pdf_and_writes_audit_log(
        self, client, db_session, _setup, tmp_path
    ):
        doc = seed_document(db_session, _setup, filename='reglement_"COBAC".pdf')
        expected_bytes = _setup.read(doc.storage_key)
        login_as(client, db_session, "analyst@bank.cm", role="user")

        resp = client.get(f"/api/v1/documents/{doc.id}/file")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/pdf"
        assert resp.headers["content-disposition"].startswith("inline;")
        assert "\r" not in resp.headers["content-disposition"]
        assert "\n" not in resp.headers["content-disposition"]
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.content == expected_bytes
        assert doc.storage_key not in str(resp.headers)
        assert str(tmp_path) not in str(resp.headers)

        log = db_session.scalar(
            select(AuditLog).where(
                AuditLog.action == "document_downloaded",
                AuditLog.target_type == "document",
                AuditLog.target_id == str(doc.id),
            )
        )
        assert log is not None
        assert log.detail["filename"] == doc.filename

    def test_stream_returns_404_when_document_or_file_missing(self, client, db_session, _setup, tmp_path):
        doc = seed_document(db_session, _setup, save_file=False)
        login_as(client, db_session, "analyst@bank.cm", role="user")

        r_missing_doc = client.get("/api/v1/documents/999999/file")
        assert r_missing_doc.status_code == 404

        r_missing_file = client.get(f"/api/v1/documents/{doc.id}/file")
        assert r_missing_file.status_code == 404
        assert doc.storage_key not in r_missing_file.text
        assert str(tmp_path) not in r_missing_file.text

    def test_stream_sanitizes_crlf_non_ascii_and_path_traversal_filenames(
        self, client, db_session, _setup
    ):
        doc_crlf = seed_document(db_session, _setup, filename="bad\r\nX-Injected: yes.pdf")
        doc_non_ascii = seed_document(db_session, _setup, filename="éàü.pdf")
        doc_traversal = seed_document(db_session, _setup, filename="..\\..\\evil.pdf")
        login_as(client, db_session, "analyst@bank.cm", role="user")

        r1 = client.get(f"/api/v1/documents/{doc_crlf.id}/file")
        assert r1.status_code == 200
        assert r1.headers["cache-control"] == "private, no-store"
        assert "x-injected" not in r1.headers
        assert "\r" not in r1.headers["content-disposition"]
        assert "\n" not in r1.headers["content-disposition"]

        r2 = client.get(f"/api/v1/documents/{doc_non_ascii.id}/file")
        assert r2.status_code == 200
        cd2 = r2.headers["content-disposition"]
        assert 'filename="document.pdf"' in cd2
        assert "filename*=UTF-8''%C3%A9%C3%A0%C3%BC.pdf" in cd2

        r3 = client.get(f"/api/v1/documents/{doc_traversal.id}/file")
        assert r3.status_code == 200
        cd3 = r3.headers["content-disposition"]
        assert ".." not in cd3
        assert 'filename="evil.pdf"' in cd3

    def test_non_admin_can_stream_abrogated_document(self, client, db_session, _setup):
        doc = seed_document(db_session, _setup, status="abrogated")
        expected_bytes = _setup.read(doc.storage_key)
        login_as(client, db_session, "analyst@bank.cm", role="user")

        resp = client.get(f"/api/v1/documents/{doc.id}/file")
        assert resp.status_code == 200
        assert resp.content == expected_bytes


class TestDocumentMetadataUpdate:
    def test_regular_user_cannot_patch_document(self, client, db_session, _setup):
        doc = seed_document(db_session, _setup)
        headers = login_as(client, db_session, "analyst@bank.cm", role="user")

        resp = client.patch(
            f"/api/v1/documents/{doc.id}",
            json={"status": "abrogated"},
            headers=headers,
        )
        assert resp.status_code == 403

    def test_patch_requires_csrf_token(self, client, db_session, _setup):
        doc = seed_document(db_session, _setup)
        login_as(client, db_session, "admin@bank.cm", role="admin")

        resp = client.patch(f"/api/v1/documents/{doc.id}", json={"status": "amended"})
        assert resp.status_code == 403

    def test_admin_updates_metadata_and_abrogated_immediately_excludes_from_retriever(
        self, client, db_session, _setup
    ):
        doc = seed_document(
            db_session,
            _setup,
            status="in_force",
            chunks=[
                ("Article 1", "Le capital minimum des établissements de microfinance est fixé.", 1, 1, 0),
            ],
        )
        headers = login_as(client, db_session, "admin@bank.cm", role="admin")

        # Sanity check: document is retrievable while in_force
        retriever = Retriever(db_session, FakeQueryEmbedding(basis(0)))
        assert len(retriever.retrieve("capital minimum", k=5)) == 1

        resp = client.patch(
            f"/api/v1/documents/{doc.id}",
            json={
                "title": "Règlement COBAC EMF 2018/01 (Abrogé)",
                "status": "abrogated",
                "issuer": "COBAC",
                "reference": None,
                "published_on": "2018-04-20",
            },
            headers=headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["title"] == "Règlement COBAC EMF 2018/01 (Abrogé)"
        assert body["status"] == "abrogated"
        assert body["reference"] is None
        assert body["published_on"] == "2018-04-20"
        assert "storage_key" not in body

        # Immediately excluded from Retriever.retrieve()
        assert retriever.retrieve("capital minimum", k=5) == []

        log = db_session.scalar(
            select(AuditLog).where(
                AuditLog.action == "document_updated",
                AuditLog.target_id == str(doc.id),
            )
        )
        assert log is not None
        assert log.detail["status"] == {"from": "in_force", "to": "abrogated"}

    def test_patch_rejects_invalid_status_or_blank_title(self, client, db_session, _setup):
        doc = seed_document(db_session, _setup)
        headers = login_as(client, db_session, "admin@bank.cm", role="admin")

        assert client.patch(
            f"/api/v1/documents/{doc.id}", json={"status": "expired"}, headers=headers
        ).status_code == 422
        assert client.patch(
            f"/api/v1/documents/{doc.id}", json={"title": "   "}, headers=headers
        ).status_code == 422
        assert client.patch(
            f"/api/v1/documents/{doc.id}", json={"language": " a "}, headers=headers
        ).status_code == 422
        assert client.patch(
            f"/api/v1/documents/{doc.id}", json={"status": None}, headers=headers
        ).status_code == 422
        assert client.patch(
            f"/api/v1/documents/{doc.id}", json={"language": None}, headers=headers
        ).status_code == 422
        assert client.patch(
            "/api/v1/documents/999999", json={"status": "amended"}, headers=headers
        ).status_code == 404

    def test_noop_patch_writes_no_audit_log_and_published_on_can_be_cleared(
        self, client, db_session, _setup
    ):
        doc = seed_document(db_session, _setup, status="in_force", published_on=date(2018, 4, 15))
        headers = login_as(client, db_session, "admin@bank.cm", role="admin")

        r_noop = client.patch(
            f"/api/v1/documents/{doc.id}",
            json={"status": "in_force"},
            headers=headers,
        )
        assert r_noop.status_code == 200
        assert (
            db_session.scalar(
                select(AuditLog).where(
                    AuditLog.action == "document_updated",
                    AuditLog.target_id == str(doc.id),
                )
            )
            is None
        )

        r_clear = client.patch(
            f"/api/v1/documents/{doc.id}",
            json={"published_on": None},
            headers=headers,
        )
        assert r_clear.status_code == 200
        assert r_clear.json()["published_on"] is None
        log = db_session.scalar(
            select(AuditLog).where(
                AuditLog.action == "document_updated",
                AuditLog.target_id == str(doc.id),
            )
        )
        assert log is not None
        assert log.detail["published_on"] == {"from": "2018-04-15", "to": None}


class TestDocumentDelete:
    def test_regular_user_cannot_delete_document(self, client, db_session, _setup):
        doc = seed_document(db_session, _setup)
        headers = login_as(client, db_session, "analyst@bank.cm", role="user")

        resp = client.delete(f"/api/v1/documents/{doc.id}", headers=headers)
        assert resp.status_code == 403
        assert db_session.get(Document, doc.id) is not None
        assert _setup.exists(doc.storage_key)

    def test_delete_requires_csrf_token(self, client, db_session, _setup):
        doc = seed_document(db_session, _setup)
        login_as(client, db_session, "admin@bank.cm", role="admin")

        resp = client.delete(f"/api/v1/documents/{doc.id}")
        assert resp.status_code == 403

    def test_admin_deletes_document_chunks_and_file_atomically_with_audit_log(
        self, client, db_session, _setup
    ):
        doc = seed_document(
            db_session,
            _setup,
            chunks=[
                ("Article 1", "Contenu 1", 1, 1, 0),
                ("Article 2", "Contenu 2", 2, 2, 1),
            ],
        )
        doc_id = doc.id
        storage_key = doc.storage_key
        assert _setup.exists(storage_key)
        assert db_session.scalar(select(func.count()).select_from(ChunkRow).where(ChunkRow.document_id == doc_id)) == 2

        headers = login_as(client, db_session, "admin@bank.cm", role="admin")
        resp = client.delete(f"/api/v1/documents/{doc_id}", headers=headers)
        assert resp.status_code == 204

        assert db_session.get(Document, doc_id) is None
        assert db_session.scalar(select(func.count()).select_from(ChunkRow).where(ChunkRow.document_id == doc_id)) == 0
        assert not _setup.exists(storage_key)

        log = db_session.scalar(
            select(AuditLog).where(
                AuditLog.action == "document_deleted",
                AuditLog.target_type == "document",
                AuditLog.target_id == str(doc_id),
            )
        )
        assert log is not None
        assert log.detail["filename"] == doc.filename

    def test_delete_does_not_remove_file_if_db_commit_fails(
        self, client, db_session, _setup, monkeypatch
    ):
        doc = seed_document(
            db_session,
            _setup,
            chunks=[("Article 1", "Contenu protégé", 1, 1, 0)],
        )
        doc_id = doc.id
        storage_key = doc.storage_key
        headers = login_as(client, db_session, "admin@bank.cm", role="admin")

        delete_called = False
        orig_delete = _setup.delete

        def spy_delete(key: str) -> None:
            nonlocal delete_called
            delete_called = True
            orig_delete(key)

        def fail_commit() -> None:
            raise SQLAlchemyError("simulated commit failure")

        monkeypatch.setattr(_setup, "delete", spy_delete)
        monkeypatch.setattr(db_session, "commit", fail_commit)

        resp = client.delete(f"/api/v1/documents/{doc_id}", headers=headers)
        assert resp.status_code == 500
        assert not delete_called
        assert _setup.exists(storage_key)

        db_session.expire_all()
        assert db_session.get(Document, doc_id) is not None
        assert db_session.scalar(select(func.count()).select_from(ChunkRow).where(ChunkRow.document_id == doc_id)) == 1

    def test_delete_commits_db_and_logs_if_storage_delete_fails_after_commit(
        self, client, db_session, _setup, monkeypatch, caplog
    ):
        doc = seed_document(
            db_session,
            _setup,
            chunks=[("Article 1", "Contenu orphelin", 1, 1, 0)],
        )
        doc_id = doc.id
        headers = login_as(client, db_session, "admin@bank.cm", role="admin")

        def boom(_key: str) -> None:
            raise OSError("disk permission denied")

        monkeypatch.setattr(_setup, "delete", boom)

        with caplog.at_level("WARNING"):
            resp = client.delete(f"/api/v1/documents/{doc_id}", headers=headers)

        assert resp.status_code == 204
        assert db_session.get(Document, doc_id) is None
        assert db_session.scalar(select(func.count()).select_from(ChunkRow).where(ChunkRow.document_id == doc_id)) == 0
        assert (
            db_session.scalar(
                select(AuditLog).where(
                    AuditLog.action == "document_deleted",
                    AuditLog.target_id == str(doc_id),
                )
            )
            is not None
        )
        assert any("orphaned" in rec.message.lower() or "delete" in rec.message.lower() for rec in caplog.records)

    def test_superadmin_can_patch_and_delete_document(self, client, db_session, _setup):
        doc = seed_document(db_session, _setup)
        headers = login_as(client, db_session, "superadmin@bank.cm", role="superadmin")

        r_patch = client.patch(
            f"/api/v1/documents/{doc.id}", json={"status": "amended"}, headers=headers
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["status"] == "amended"

        r_del = client.delete(f"/api/v1/documents/{doc.id}", headers=headers)
        assert r_del.status_code == 204
        assert db_session.get(Document, doc.id) is None

    def test_delete_returns_404_for_missing_document(self, client, db_session):
        headers = login_as(client, db_session, "admin@bank.cm", role="admin")
        assert client.delete("/api/v1/documents/999999", headers=headers).status_code == 404
