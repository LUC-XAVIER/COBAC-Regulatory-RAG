from __future__ import annotations

import socket
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest
from sqlalchemy import func, select

from app.api.auth_deps import SESSION_COOKIE, get_current_user, require_admin
from app.api.v1 import ingest as ingest_api
from app.core.config import settings
from app.core.security import csrf_token_for, hash_password
from app.db.models import AuditLog, Document, User
from app.db.models import Chunk as ChunkRow
from app.db.session import get_session
from app.dependencies import get_embedding_model, get_storage
from app.main import app
from app.services.auth_service import create_session
from app.services.chunking import Chunk
from app.services.loader import PageText
from app.services.storage import LocalStorage
from app.services.web_loader import (
    MAX_CRAWL_DELAY_SECONDS,
    InvalidURLError,
    RobotsDisallowedError,
    SSRFBlockedError,
    WebFetchError,
    WebLoader,
    discover_pdf_links,
    validate_public_url,
)

SAMPLE_HTML = """<!DOCTYPE html>
<html lang="fr">
<head><title>Règlement COBAC R-2016/01 - Fonds propres</title></head>
<body>
  <header><nav>Accueil | Contact</nav></header>
  <main>
    <article>
      <h1>Règlement COBAC R-2016/01 relatif aux fonds propres nets</h1>
      <p>Article 1 : Les établissements de crédit assujettis à la surveillance de la COBAC
      doivent disposer en permanence de fonds propres nets suffisants pour couvrir les risques
      encourus dans l'exercice de leurs activités bancaires dans la zone CEMAC.</p>
      <p>Article 2 : Le ratio de couverture des risques est fixé à un minimum de 8 pour cent
      conformément aux normes prudentielles en vigueur.</p>
      <p>Télécharger le texte officiel :
        <a href="/docs/cobac-r-2016-01.pdf">Version PDF officielle</a>
        <a href="https://www.sgcobac.org/docs/cobac-r-2016-01.pdf">Doublon</a>
        <a href="https://evil-third-party.example/malware.pdf">Lien externe</a>
      </p>
    </article>
  </main>
</body>
</html>
"""

SAMPLE_PDF_BYTES = b"%PDF-1.4\n%fake-cobac-pdf-content\n"


class FakeEmbedding:
    def embed_passages(self, texts, batch_size: int = 32):
        rng = np.random.default_rng(42)
        v = rng.random((len(texts), settings.EMBEDDING_DIM)).astype("float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def _public_dns_resolver(host: str, port, *args, **kwargs):
    """Deterministic DNS resolver returning a public IP for test domains."""
    if host in {"www.sgcobac.org", "www.beac.int", "www.cemac.int"}:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
    if host == "internal.corp.local":
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 80))]
    if host == "metadata.evil.test":
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))]
    if host == "localhost":
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))]
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]


def _make_transport(routes: dict[str, tuple[int, dict[str, str], bytes]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url in routes:
            status_code, headers, content = routes[url]
            return httpx.Response(status_code=status_code, headers=headers, content=content)
        return httpx.Response(status_code=404, content=b"Not Found")

    return httpx.MockTransport(handler)


def _make_pdf_pipeline_patches():
    pages = [PageText(source="cobac-r-2016-01.pdf", page_number=1, text="Article 1 Texte officiel PDF COBAC.")]
    chunks = [
        Chunk(
            text="Article 1 Texte officiel PDF COBAC.",
            source="cobac-r-2016-01.pdf",
            page=1,
            heading="Article 1",
            doc_title="Règlement COBAC R-2016/01 PDF",
        )
    ]
    return (
        patch("app.services.document_service.extract_pages", return_value=pages),
        patch("app.services.document_service.chunk_pages", return_value=chunks),
    )


class TestSSRFAndURLValidation:
    @pytest.mark.parametrize(
        "bad_url",
        [
            "file:///etc/passwd",
            "ftp://www.sgcobac.org/doc.pdf",
            "javascript:alert(1)",
            "gopher://127.0.0.1:6379/_INFO",
            "not-a-url",
            "https://user:pass@www.sgcobac.org/reglements",
            "https://www.sgcobac.org:99999/reglements",
            "https://www.sgcobac.org:abc/reglements",
            "http://[::1",
            "https://www.sgcobac.org?" + ("a" * 2024),
        ],
    )
    def test_rejects_invalid_scheme_or_credentials(self, bad_url: str):
        with pytest.raises((InvalidURLError, SSRFBlockedError)):
            validate_public_url(bad_url, resolver=_public_dns_resolver)

    def test_canonicalizes_mixed_case_hostname(self):
        normalized = validate_public_url(
            "HTTPS://WWW.SGCOBAC.ORG:443/reglements/R-2016-01#section-1",
            resolver=_public_dns_resolver,
        )
        assert normalized == "https://www.sgcobac.org/reglements/R-2016-01"

    @pytest.mark.parametrize(
        "private_url",
        [
            "http://127.0.0.1/admin",
            "http://localhost/admin",
            "http://[::1]/admin",
            "http://10.0.0.1/internal",
            "http://172.16.0.1/internal",
            "http://192.168.1.10/router",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::ffff:127.0.0.1]/secret",
            "http://[2002:7f00:1::1]/secret",
            "http://[2002:a9fe:a9fe::1]/latest/meta-data/",
            "http://[2001:0000:4136:e378:8000:63bf:3fff:fdd2]/teredo",
            "http://[2001:0000:5ef5:79fd:0000:0000:80ff:fffe]/teredo-loopback",
            "http://internal.corp.local/secret",
            "http://metadata.evil.test/latest/meta-data/",
        ],
    )
    def test_blocks_private_loopback_and_metadata_ips(self, private_url: str):
        with pytest.raises(SSRFBlockedError):
            validate_public_url(private_url, resolver=_public_dns_resolver)

    def test_allows_public_https_url(self):
        normalized = validate_public_url(
            "https://www.sgcobac.org/reglements/r-2016-01",
            resolver=_public_dns_resolver,
        )
        assert normalized == "https://www.sgcobac.org/reglements/r-2016-01"

    def test_blocks_ssrf_via_redirect(self, tmp_path, db_session):
        routes = {
            "https://www.sgcobac.org/robots.txt": (200, {"content-type": "text/plain"}, b"User-agent: *\nAllow: /\n"),
            "https://www.sgcobac.org/redirect": (
                302,
                {"location": "http://169.254.169.254/latest/meta-data/"},
                b"",
            ),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(
            http_client=client,
            resolver=_public_dns_resolver,
            delay_seconds=0.0,
        )
        with pytest.raises(SSRFBlockedError):
            loader.ingest_url(
                db_session,
                LocalStorage(tmp_path),
                FakeEmbedding(),
                "https://www.sgcobac.org/redirect",
            )
        assert db_session.scalar(select(func.count()).select_from(Document)) == 0


class TestRobotsAndPDFDiscovery:
    def test_disallowed_robots_path_is_rejected(self, tmp_path, db_session):
        routes = {
            "https://www.sgcobac.org/robots.txt": (
                200,
                {"content-type": "text/plain"},
                b"User-agent: *\nDisallow: /restricted/\n",
            ),
            "https://www.sgcobac.org/restricted/secret.html": (
                200,
                {"content-type": "text/html"},
                SAMPLE_HTML.encode("utf-8"),
            ),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(http_client=client, resolver=_public_dns_resolver, delay_seconds=0.0)
        with pytest.raises(RobotsDisallowedError):
            loader.ingest_url(
                db_session,
                LocalStorage(tmp_path),
                FakeEmbedding(),
                "https://www.sgcobac.org/restricted/secret.html",
            )
        assert db_session.scalar(select(func.count()).select_from(Document)) == 0

    def test_robots_403_fails_closed(self, tmp_path, db_session):
        routes = {
            "https://www.sgcobac.org/robots.txt": (403, {}, b"Forbidden"),
            "https://www.sgcobac.org/page": (200, {"content-type": "text/html"}, SAMPLE_HTML.encode("utf-8")),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(http_client=client, resolver=_public_dns_resolver, delay_seconds=0.0)
        with pytest.raises(RobotsDisallowedError):
            loader.ingest_url(
                db_session,
                LocalStorage(tmp_path),
                FakeEmbedding(),
                "https://www.sgcobac.org/page",
            )

    def test_discover_pdf_links_stays_same_host_and_deduplicates(self):
        links = discover_pdf_links(SAMPLE_HTML, "https://www.sgcobac.org/reglements/r-2016-01")
        assert links == ["https://www.sgcobac.org/docs/cobac-r-2016-01.pdf"]

    def test_discover_pdf_links_skips_malformed_bracketed_href(self):
        html = (
            '<html><body>'
            '<a href="http://[invalid/bad.pdf">Bad</a>'
            '<a href="/docs/valid.pdf">Good</a>'
            '</body></html>'
        )
        links = discover_pdf_links(html, "https://www.sgcobac.org/reglements/r-2016-01")
        assert links == ["https://www.sgcobac.org/docs/valid.pdf"]

    def test_default_http_client_disables_trust_env(self):
        with WebLoader(delay_seconds=0.0) as loader:
            assert loader._client._trust_env is False

    def test_robots_huge_crawl_delay_does_not_overflow(self, tmp_path, db_session):
        sleep_calls: list[float] = []
        huge_delay = "9" * 400
        routes = {
            "https://www.sgcobac.org/robots.txt": (
                200,
                {"content-type": "text/plain"},
                f"User-agent: *\nCrawl-delay: {huge_delay}\nAllow: /\n".encode(),
            ),
            "https://www.sgcobac.org/reglements/r-2016-01": (
                200,
                {"content-type": "text/html; charset=utf-8"},
                SAMPLE_HTML.encode("utf-8"),
            ),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(
            http_client=client,
            resolver=_public_dns_resolver,
            delay_seconds=0.1,
            sleep_fn=sleep_calls.append,
        )
        loader.ingest_url(
            db_session,
            LocalStorage(tmp_path),
            FakeEmbedding(),
            "https://www.sgcobac.org/reglements/r-2016-01",
            discover_pdfs=False,
        )
        assert sleep_calls == [MAX_CRAWL_DELAY_SECONDS]

    def test_discovered_pdf_cross_host_redirect_is_blocked(self, tmp_path, db_session):
        storage = LocalStorage(tmp_path)
        routes = {
            "https://www.sgcobac.org/robots.txt": (404, {}, b""),
            "https://www.beac.int/robots.txt": (404, {}, b""),
            "https://www.sgcobac.org/reglements/r-2016-01": (
                200,
                {"content-type": "text/html; charset=utf-8"},
                SAMPLE_HTML.encode("utf-8"),
            ),
            "https://www.sgcobac.org/docs/cobac-r-2016-01.pdf": (
                302,
                {"location": "https://www.beac.int/other.pdf"},
                b"",
            ),
            "https://www.beac.int/other.pdf": (
                200,
                {"content-type": "application/pdf"},
                SAMPLE_PDF_BYTES,
            ),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(http_client=client, resolver=_public_dns_resolver, delay_seconds=0.0)
        p1, p2 = _make_pdf_pipeline_patches()
        with p1, p2:
            result = loader.ingest_url(
                db_session,
                storage,
                FakeEmbedding(),
                "https://www.sgcobac.org/reglements/r-2016-01",
                issuer="COBAC",
                discover_pdfs=True,
            )

        assert result.ingested == ["https://www.sgcobac.org/reglements/r-2016-01"]
        assert result.failed == ["https://www.sgcobac.org/docs/cobac-r-2016-01.pdf"]
        assert db_session.scalar(select(func.count()).select_from(Document)) == 1

    def test_polite_delay_invoked_between_requests(self, tmp_path, db_session):
        sleep_calls: list[float] = []
        routes = {
            "https://www.sgcobac.org/robots.txt": (404, {}, b"Not Found"),
            "https://www.sgcobac.org/reglements/r-2016-01": (
                200,
                {"content-type": "text/html; charset=utf-8"},
                SAMPLE_HTML.encode("utf-8"),
            ),
            "https://www.sgcobac.org/docs/cobac-r-2016-01.pdf": (
                200,
                {"content-type": "application/pdf"},
                SAMPLE_PDF_BYTES,
            ),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(
            http_client=client,
            resolver=_public_dns_resolver,
            delay_seconds=0.5,
            sleep_fn=sleep_calls.append,
        )
        p1, p2 = _make_pdf_pipeline_patches()
        with p1, p2:
            result = loader.ingest_url(
                db_session,
                LocalStorage(tmp_path),
                FakeEmbedding(),
                "https://www.sgcobac.org/reglements/r-2016-01",
                discover_pdfs=True,
            )

        assert result.total_chunks > 0
        assert len(sleep_calls) >= 1
        assert all(d >= 0.5 for d in sleep_calls)

    def test_robots_crawl_delay_is_honored_and_capped(self, tmp_path, db_session):
        sleep_calls: list[float] = []
        routes = {
            "https://www.sgcobac.org/robots.txt": (
                200,
                {"content-type": "text/plain"},
                b"User-agent: *\nCrawl-delay: 120\nAllow: /\n",
            ),
            "https://www.sgcobac.org/reglements/r-2016-01": (
                200,
                {"content-type": "text/html; charset=utf-8"},
                SAMPLE_HTML.encode("utf-8"),
            ),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(
            http_client=client,
            resolver=_public_dns_resolver,
            delay_seconds=0.1,
            sleep_fn=sleep_calls.append,
        )
        loader.ingest_url(
            db_session,
            LocalStorage(tmp_path),
            FakeEmbedding(),
            "https://www.sgcobac.org/reglements/r-2016-01",
            discover_pdfs=False,
        )
        assert sleep_calls == [MAX_CRAWL_DELAY_SECONDS]

    def test_robots_500_fails_closed(self, tmp_path, db_session):
        routes = {
            "https://www.sgcobac.org/robots.txt": (500, {}, b"Server Error"),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(http_client=client, resolver=_public_dns_resolver, delay_seconds=0.0)
        with pytest.raises(RobotsDisallowedError):
            loader.ingest_url(
                db_session,
                LocalStorage(tmp_path),
                FakeEmbedding(),
                "https://www.sgcobac.org/page",
            )

    def test_redirect_to_disallowed_robots_path_is_rejected(self, tmp_path, db_session):
        routes = {
            "https://www.sgcobac.org/robots.txt": (
                200,
                {"content-type": "text/plain"},
                b"User-agent: *\nDisallow: /private/\n",
            ),
            "https://www.sgcobac.org/public": (302, {"location": "/private/secret"}, b""),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(http_client=client, resolver=_public_dns_resolver, delay_seconds=0.0)
        with pytest.raises(RobotsDisallowedError):
            loader.ingest_url(
                db_session,
                LocalStorage(tmp_path),
                FakeEmbedding(),
                "https://www.sgcobac.org/public",
            )

    def test_redirect_loop_raises_web_fetch_error(self, tmp_path, db_session):
        routes = {
            "https://www.sgcobac.org/robots.txt": (404, {}, b""),
            "https://www.sgcobac.org/a": (302, {"location": "/b"}, b""),
            "https://www.sgcobac.org/b": (302, {"location": "/a"}, b""),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(
            http_client=client, resolver=_public_dns_resolver, delay_seconds=0.0, max_redirects=2
        )
        with pytest.raises(WebFetchError, match="Too many redirects"):
            loader.ingest_url(
                db_session,
                LocalStorage(tmp_path),
                FakeEmbedding(),
                "https://www.sgcobac.org/a",
            )

    def test_streaming_size_cap_aborts_chunked_response_without_content_length(self, tmp_path, db_session):
        class _ChunkedStream(httpx.SyncByteStream):
            def __init__(self) -> None:
                self.chunks_yielded = 0

            def __iter__(self):
                for _ in range(100):
                    self.chunks_yielded += 1
                    yield b"A" * 1024

        stream = _ChunkedStream()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/robots.txt":
                return httpx.Response(404, content=b"")
            return httpx.Response(200, headers={"content-type": "text/html"}, stream=stream)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        loader = WebLoader(
            http_client=client,
            resolver=_public_dns_resolver,
            delay_seconds=0.0,
            max_html_bytes=4096,
            max_pdf_bytes=1024 * 1024,
        )
        with pytest.raises(WebFetchError, match="maximum allowed size"):
            loader.ingest_url(
                db_session,
                LocalStorage(tmp_path),
                FakeEmbedding(),
                "https://www.sgcobac.org/huge-page",
            )
        # Aborted as soon as > 4096 bytes were read (5 chunks), never reading all 100 chunks
        assert stream.chunks_yielded < 10


class TestWebLoaderIngestionAndDeduplication:
    def test_ingests_html_and_discovered_pdf_with_provenance(self, tmp_path, db_session):
        storage = LocalStorage(tmp_path)
        routes = {
            "https://www.sgcobac.org/robots.txt": (
                200,
                {"content-type": "text/plain"},
                b"User-agent: *\nAllow: /\n",
            ),
            "https://www.sgcobac.org/reglements/r-2016-01": (
                200,
                {"content-type": "text/html; charset=utf-8"},
                SAMPLE_HTML.encode("utf-8"),
            ),
            "https://www.sgcobac.org/docs/cobac-r-2016-01.pdf": (
                200,
                {"content-type": "application/pdf"},
                SAMPLE_PDF_BYTES,
            ),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(http_client=client, resolver=_public_dns_resolver, delay_seconds=0.0)

        p1, p2 = _make_pdf_pipeline_patches()
        with p1, p2:
            result = loader.ingest_url(
                db_session,
                storage,
                FakeEmbedding(),
                "https://www.sgcobac.org/reglements/r-2016-01",
                issuer="COBAC",
                discover_pdfs=True,
            )

        assert result.source_url == "https://www.sgcobac.org/reglements/r-2016-01"
        assert len(result.ingested) == 2
        assert result.discovered_pdfs == ["https://www.sgcobac.org/docs/cobac-r-2016-01.pdf"]
        assert result.failed == []
        assert result.total_chunks >= 2

        docs = list(db_session.scalars(select(Document).order_by(Document.id.asc())).all())
        assert len(docs) == 2
        by_url = {d.source_url: d for d in docs}
        assert "https://www.sgcobac.org/reglements/r-2016-01" in by_url
        assert "https://www.sgcobac.org/docs/cobac-r-2016-01.pdf" in by_url
        for doc in docs:
            assert doc.fetched_at is not None
            assert doc.issuer == "COBAC"
            assert storage.exists(doc.storage_key)

        chunk_count = db_session.scalar(select(func.count()).select_from(ChunkRow))
        assert chunk_count == result.total_chunks

    def test_unchanged_page_is_skipped_by_sha256(self, tmp_path, db_session):
        storage = LocalStorage(tmp_path)
        routes = {
            "https://www.sgcobac.org/robots.txt": (404, {}, b""),
            "https://www.sgcobac.org/reglements/r-2016-01": (
                200,
                {"content-type": "text/html; charset=utf-8"},
                SAMPLE_HTML.encode("utf-8"),
            ),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(http_client=client, resolver=_public_dns_resolver, delay_seconds=0.0)

        first = loader.ingest_url(
            db_session,
            storage,
            FakeEmbedding(),
            "https://www.sgcobac.org/reglements/r-2016-01",
            discover_pdfs=False,
        )
        second = loader.ingest_url(
            db_session,
            storage,
            FakeEmbedding(),
            "https://www.sgcobac.org/reglements/r-2016-01",
            discover_pdfs=False,
        )

        assert len(first.ingested) == 1
        assert second.ingested == []
        assert len(second.skipped) == 1
        assert db_session.scalar(select(func.count()).select_from(Document)) == 1

    def test_direct_pdf_url_feeds_ingest_pdf(self, tmp_path, db_session):
        storage = LocalStorage(tmp_path)
        routes = {
            "https://www.sgcobac.org/robots.txt": (404, {}, b""),
            "https://www.sgcobac.org/docs/cobac-r-2016-01.pdf": (
                200,
                {"content-type": "application/pdf"},
                SAMPLE_PDF_BYTES,
            ),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(http_client=client, resolver=_public_dns_resolver, delay_seconds=0.0)

        p1, p2 = _make_pdf_pipeline_patches()
        with p1, p2:
            result = loader.ingest_url(
                db_session,
                storage,
                FakeEmbedding(),
                "https://www.sgcobac.org/docs/cobac-r-2016-01.pdf",
                issuer="COBAC",
            )

        assert result.ingested == ["https://www.sgcobac.org/docs/cobac-r-2016-01.pdf"]
        doc = db_session.scalar(select(Document))
        assert doc is not None
        assert doc.source_url == "https://www.sgcobac.org/docs/cobac-r-2016-01.pdf"
        assert doc.fetched_at is not None
        assert doc.issuer == "COBAC"

    def test_atomic_rollback_cleans_up_storage_on_db_commit_failure(self, tmp_path, db_session):
        storage = LocalStorage(tmp_path)
        routes = {
            "https://www.sgcobac.org/robots.txt": (404, {}, b""),
            "https://www.sgcobac.org/reglements/r-2016-01": (
                200,
                {"content-type": "text/html; charset=utf-8"},
                SAMPLE_HTML.encode("utf-8"),
            ),
        }
        client = httpx.Client(transport=_make_transport(routes))
        loader = WebLoader(http_client=client, resolver=_public_dns_resolver, delay_seconds=0.0)

        with patch.object(db_session, "commit", side_effect=RuntimeError("db failure")):
            result = loader.ingest_url(
                db_session,
                storage,
                FakeEmbedding(),
                "https://www.sgcobac.org/reglements/r-2016-01",
                discover_pdfs=False,
            )

        assert result.ingested == []
        assert result.failed == ["https://www.sgcobac.org/reglements/r-2016-01"]
        assert not list(tmp_path.rglob("*.txt"))


class TestWebIngestEndpoint:
    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_requires_authentication(self, client):
        app.dependency_overrides[get_session] = lambda: MagicMock()
        resp = client.post("/api/v1/ingest/web", json={"url": "https://www.sgcobac.org/page"})
        assert resp.status_code == 401

    def test_forbids_regular_user_and_requires_csrf(self, client, db_session):
        user = User(
            email="analyst@bank.cm",
            full_name="Analyst",
            password_hash=hash_password("StrongPass123!"),
            role="user",
            is_active=True,
        )
        db_session.add(user)
        db_session.flush()
        raw_token = create_session(db_session, user)
        csrf_token = csrf_token_for(raw_token, settings.SECRET_KEY)
        db_session.commit()

        app.dependency_overrides[get_session] = lambda: db_session
        client.cookies.set(SESSION_COOKIE, raw_token)

        # Missing CSRF header -> 403
        resp_no_csrf = client.post("/api/v1/ingest/web", json={"url": "https://www.sgcobac.org/page"})
        assert resp_no_csrf.status_code == 403

        # Valid CSRF but regular user role -> 403
        resp_user = client.post(
            "/api/v1/ingest/web",
            json={"url": "https://www.sgcobac.org/page"},
            headers={"X-CSRF-Token": csrf_token},
        )
        assert resp_user.status_code == 403

    def test_endpoint_rejects_ssrf_with_400(self, client, tmp_path, db_session):
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: FakeEmbedding()
        app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id=1, role="admin")

        resp = client.post("/api/v1/ingest/web", json={"url": "http://127.0.0.1/secret"})
        assert resp.status_code == 400

    def test_endpoint_rejects_disallowed_robots_with_403(self, client, tmp_path, db_session):
        routes = {
            "https://www.sgcobac.org/robots.txt": (
                200,
                {"content-type": "text/plain"},
                b"User-agent: *\nDisallow: /private/\n",
            ),
        }
        mock_loader = WebLoader(
            http_client=httpx.Client(transport=_make_transport(routes)),
            resolver=_public_dns_resolver,
            delay_seconds=0.0,
        )
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: FakeEmbedding()
        app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id=1, role="admin")

        with patch.object(ingest_api, "_build_web_loader", return_value=mock_loader):
            resp = client.post("/api/v1/ingest/web", json={"url": "https://www.sgcobac.org/private/doc"})

        assert resp.status_code == 403
        assert "robots.txt" in resp.json()["detail"].lower()

    def test_endpoint_ingests_and_writes_audit_log(self, client, tmp_path, db_session):
        routes = {
            "https://www.sgcobac.org/robots.txt": (404, {}, b""),
            "https://www.sgcobac.org/reglements/r-2016-01": (
                200,
                {"content-type": "text/html; charset=utf-8"},
                SAMPLE_HTML.encode("utf-8"),
            ),
        }
        mock_loader = WebLoader(
            http_client=httpx.Client(transport=_make_transport(routes)),
            resolver=_public_dns_resolver,
            delay_seconds=0.0,
        )
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: FakeEmbedding()
        app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id=7, role="admin")

        with patch.object(ingest_api, "_build_web_loader", return_value=mock_loader):
            resp = client.post(
                "/api/v1/ingest/web",
                json={
                    "url": "https://www.sgcobac.org/reglements/r-2016-01",
                    "issuer": "COBAC",
                    "discover_pdfs": False,
                },
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["source_url"] == "https://www.sgcobac.org/reglements/r-2016-01"
        assert len(body["ingested"]) == 1
        assert body["total_chunks"] >= 1

        audit_row = db_session.scalar(
            select(AuditLog).where(AuditLog.action == "web_ingested").order_by(AuditLog.id.desc())
        )
        assert audit_row is not None
        assert audit_row.user_id == 7
        assert audit_row.target_type == "web_source"
        assert audit_row.detail["source_url"] == "https://www.sgcobac.org/reglements/r-2016-01"

    def test_endpoint_enforces_rate_limit(self, client, tmp_path):
        app.dependency_overrides[get_session] = lambda: MagicMock()
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: FakeEmbedding()
        app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id=99, role="admin")

        with patch.object(ingest_api.ingest_limiter, "allow", return_value=False), patch.object(
            ingest_api.ingest_limiter, "retry_after", return_value=60
        ):
            resp = client.post("/api/v1/ingest/web", json={"url": "https://www.sgcobac.org/page"})

        assert resp.status_code == 429
        assert resp.headers.get("Retry-After") == "60"

    def test_endpoint_rejects_malformed_port_with_400_and_audits(self, client, tmp_path, db_session):
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: FakeEmbedding()
        app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id=3, role="admin")

        resp = client.post("/api/v1/ingest/web", json={"url": "https://www.sgcobac.org:99999/page"})
        assert resp.status_code == 400
        audit_row = db_session.scalar(
            select(AuditLog).where(AuditLog.action == "web_ingest_blocked").order_by(AuditLog.id.desc())
        )
        assert audit_row is not None
        assert audit_row.detail["reason"] == "ssrf_or_invalid_url"

    def test_endpoint_maps_upstream_fetch_error_to_502(self, client, tmp_path, db_session):
        routes = {
            "https://www.sgcobac.org/robots.txt": (404, {}, b""),
            "https://www.sgcobac.org/broken": (503, {}, b"Service Unavailable"),
        }
        mock_loader = WebLoader(
            http_client=httpx.Client(transport=_make_transport(routes)),
            resolver=_public_dns_resolver,
            delay_seconds=0.0,
        )
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: FakeEmbedding()
        app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id=1, role="admin")

        with patch.object(ingest_api, "_build_web_loader", return_value=mock_loader):
            resp = client.post("/api/v1/ingest/web", json={"url": "https://www.sgcobac.org/broken"})

        assert resp.status_code == 502
        audit_row = db_session.scalar(
            select(AuditLog).where(AuditLog.action == "web_ingest_failed").order_by(AuditLog.id.desc())
        )
        assert audit_row is not None
        assert audit_row.target_type == "web_source"
        assert audit_row.detail["reason"] == "fetch_error"

    def test_endpoint_rejects_malformed_ipv6_url_with_400(self, client, tmp_path, db_session):
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: FakeEmbedding()
        app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id=1, role="admin")

        resp = client.post("/api/v1/ingest/web", json={"url": "http://[::1"})
        assert resp.status_code == 400

    def test_endpoint_caps_max_pdfs_at_20(self, client, tmp_path):
        app.dependency_overrides[get_session] = lambda: MagicMock()
        app.dependency_overrides[get_storage] = lambda: LocalStorage(tmp_path)
        app.dependency_overrides[get_embedding_model] = lambda: FakeEmbedding()
        app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id=1, role="admin")

        resp = client.post(
            "/api/v1/ingest/web",
            json={"url": "https://www.sgcobac.org/page", "max_pdfs": 21},
        )
        assert resp.status_code == 422

    def test_web_ingested_document_exposes_provenance_and_streams_as_plain_text(
        self, client, tmp_path, db_session
    ):
        storage = LocalStorage(tmp_path)
        routes = {
            "https://www.sgcobac.org/robots.txt": (404, {}, b""),
            "https://www.sgcobac.org/reglements/r-2016-01": (
                200,
                {"content-type": "text/html; charset=utf-8"},
                SAMPLE_HTML.encode("utf-8"),
            ),
        }
        loader = WebLoader(
            http_client=httpx.Client(transport=_make_transport(routes)),
            resolver=_public_dns_resolver,
            delay_seconds=0.0,
        )
        loader.ingest_url(
            db_session,
            storage,
            FakeEmbedding(),
            "https://www.sgcobac.org/reglements/r-2016-01",
            discover_pdfs=False,
        )
        doc = db_session.scalar(select(Document))
        assert doc is not None

        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: storage
        app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1, role="user")

        detail_resp = client.get(f"/api/v1/documents/{doc.id}")
        assert detail_resp.status_code == 200
        detail_body = detail_resp.json()
        assert detail_body["source_url"] == "https://www.sgcobac.org/reglements/r-2016-01"
        assert detail_body["fetched_at"] is not None
        assert "storage_key" not in detail_body

        resp = client.get(f"/api/v1/documents/{doc.id}/file")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/plain")
        assert "fonds propres nets" in resp.text
