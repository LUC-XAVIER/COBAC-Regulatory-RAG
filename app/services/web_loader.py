from __future__ import annotations

import hashlib
import ipaddress
import logging
import re
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Self
from urllib.parse import urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import httpx
import trafilatura
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Chunk as ChunkRow
from app.db.models import Document
from app.services.chunking import chunk_pages
from app.services.document_service import (
    IngestOutcome,
    IngestResult,
    _embed_passages_batched,
    ingest_pdf,
    sanitize_filename,
)
from app.services.loader import PageText
from app.services.storage import Storage

logger = logging.getLogger("uvicorn.error")

ALLOWED_SCHEMES = {"http", "https"}
REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
MAX_URL_LENGTH = 2048
MAX_ROBOTS_BYTES = 512 * 1024  # 512 KB cap for robots.txt
MAX_CRAWL_DELAY_SECONDS = 30.0


class WebLoaderError(Exception):
    """Base error for official regulatory web loading."""


class InvalidURLError(WebLoaderError):
    """Raised when a URL is malformed or uses a disallowed scheme."""


class SSRFBlockedError(WebLoaderError):
    """Raised when a URL resolves to a private, loopback, link-local, or reserved IP."""


class RobotsDisallowedError(WebLoaderError):
    """Raised when robots.txt forbids fetching the target URL."""


class WebFetchError(WebLoaderError):
    """Raised when the remote server cannot be reached or returns an HTTP error."""


@dataclass
class WebIngestSummary:
    source_url: str
    ingested: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    discovered_pdfs: list[str] = field(default_factory=list)
    total_chunks: int = 0


@dataclass(frozen=True)
class _FetchedResponse:
    status_code: int
    headers: httpx.Headers
    content: bytes
    encoding: str | None = None

    @property
    def text(self) -> str:
        charset = self.encoding or "utf-8"
        try:
            return self.content.decode(charset, errors="replace")
        except LookupError:
            return self.content.decode("utf-8", errors="replace")


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if the IP address is private, loopback, link-local, multicast, reserved,
    unspecified, or an IPv6 transition address (IPv4-mapped, 6to4, Teredo) embedding one."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None and _is_forbidden_ip(ip_obj.ipv4_mapped):
            return True
        if ip_obj.sixtofour is not None and _is_forbidden_ip(ip_obj.sixtofour):
            return True
        if ip_obj.teredo is not None:
            server, client = ip_obj.teredo
            if _is_forbidden_ip(server) or _is_forbidden_ip(client):
                return True
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def validate_public_url(
    url: str,
    *,
    resolver: Callable[..., list] = socket.getaddrinfo,
) -> str:
    """Validate that a URL is well-formed HTTP(S), has no embedded credentials, and resolves
    strictly to public global IP addresses (SSRF protection).

    Note: DNS is validated pre-connect and on every redirect hop; production deployments should
    additionally pair this with an egress proxy / allowlisted VPC to prevent TTL=0 DNS rebinding.
    """
    raw = (url or "").strip()
    if not raw or len(raw) > MAX_URL_LENGTH:
        raise InvalidURLError("URL is empty or exceeds maximum allowed length.")
    if any(ch.isspace() or ord(ch) < 32 for ch in raw):
        raise InvalidURLError("URL contains invalid whitespace or control characters.")

    try:
        parsed = urlparse(raw)
    except ValueError as exc:
        raise InvalidURLError("URL is malformed.") from exc
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise InvalidURLError("Only http and https URLs are allowed.")
    if not parsed.hostname:
        raise InvalidURLError("URL must include a valid hostname.")
    if parsed.username is not None or parsed.password is not None:
        raise InvalidURLError("URLs with embedded credentials are not allowed.")

    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise InvalidURLError("URL contains an invalid port.") from exc

    host = parsed.hostname.lower().rstrip(".")
    default_port = 443 if scheme == "https" else 80
    port = explicit_port or default_port

    # Check if host is an IP literal first
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_forbidden_ip(literal_ip):
            raise SSRFBlockedError("Target IP address is not publicly routable.")
    else:
        try:
            addrinfos = resolver(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise WebFetchError(f"Could not resolve hostname: {host}") from exc

        if not addrinfos:
            raise WebFetchError(f"No DNS records found for hostname: {host}")

        for info in addrinfos:
            sockaddr = info[4]
            ip_str = sockaddr[0]
            try:
                resolved_ip = ipaddress.ip_address(ip_str)
            except ValueError as exc:
                raise SSRFBlockedError("Hostname resolved to an invalid IP address.") from exc
            if _is_forbidden_ip(resolved_ip):
                raise SSRFBlockedError("Target hostname resolves to a non-public IP address.")

    # Build canonical netloc (lowercased host, bracketed IPv6, non-default port if explicitly given)
    host_for_netloc = f"[{host}]" if ":" in host else host
    canonical_netloc = (
        f"{host_for_netloc}:{explicit_port}"
        if explicit_port is not None and explicit_port != default_port
        else host_for_netloc
    )
    canonical = urlunparse(
        (scheme, canonical_netloc, parsed.path or "/", parsed.params, parsed.query, "")
    )
    if len(canonical) > MAX_URL_LENGTH:
        raise InvalidURLError("Canonical URL exceeds maximum allowed length.")
    return canonical


class _PDFLinkExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for key, value in attrs:
            if key.lower() == "href" and value:
                self.hrefs.append(value.strip())


def discover_pdf_links(html: str, base_url: str, *, max_links: int = 50) -> list[str]:
    """Extract unique same-host official PDF links from an HTML document."""
    base_parsed = urlparse(base_url)
    base_host = (base_parsed.hostname or "").lower()
    if not base_host or max_links <= 0:
        return []

    parser = _PDFLinkExtractor()
    try:
        parser.feed(html)
    except Exception:  # noqa: BLE001 — malformed HTML should not crash link discovery
        logger.warning("Failed to parse HTML links for %s", base_url)
        return []

    discovered: list[str] = []
    seen: set[str] = set()
    for href in parser.hrefs:
        try:
            resolved = urljoin(base_url, href)
            parsed = urlparse(resolved)
        except ValueError:
            continue
        if parsed.scheme.lower() not in ALLOWED_SCHEMES:
            continue
        if (parsed.hostname or "").lower() != base_host:
            continue
        if not parsed.path.lower().endswith(".pdf"):
            continue
        canonical = urlunparse(
            (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, parsed.params, parsed.query, "")
        )
        if canonical not in seen:
            seen.add(canonical)
            discovered.append(canonical)
            if len(discovered) >= max_links:
                break
    return discovered


def _filename_from_url(url: str, *, default_ext: str) -> str:
    parsed = urlparse(url)
    segment = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    if not segment:
        segment = parsed.hostname or "webpage"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", segment).strip("._") or "webpage"
    if not cleaned.lower().endswith(default_ext):
        cleaned = f"{cleaned}{default_ext}"
    return sanitize_filename(cleaned)


def _ingest_extracted_text(
    session: Session,
    storage: Storage,
    embedding_model,
    *,
    filename: str,
    title: str,
    text: str,
    source_url: str,
    fetched_at: datetime,
    issuer: str | None = None,
    batch_size: int | None = None,
) -> IngestResult:
    """Ingest extracted web page text through the same chunking, embedding, and pgvector pipeline."""
    normalized = text.strip()
    if not normalized:
        return IngestResult(IngestOutcome.FAILED, reason="no extractable text")

    content_bytes = normalized.encode("utf-8")
    digest = hashlib.sha256(content_bytes).hexdigest()
    if session.scalar(select(Document.id).where(Document.sha256 == digest)) is not None:
        return IngestResult(IngestOutcome.DUPLICATE)

    effective_batch = batch_size if batch_size is not None else settings.EMBEDDING_BATCH_SIZE
    try:
        pages = [PageText(source=filename, page_number=1, text=normalized)]
        chunks = chunk_pages(pages)
        if not chunks:
            return IngestResult(IngestOutcome.FAILED, reason="no extractable chunks")
        vectors = _embed_passages_batched(embedding_model, [c.text for c in chunks], effective_batch)
    except Exception:
        logger.exception("Failed to chunk or embed web page %s", source_url)
        return IngestResult(IngestOutcome.FAILED, reason="could not process extracted web text")

    key = f"web/{digest}.txt"
    created_file = not storage.exists(key)
    try:
        if created_file:
            storage.save(key, content_bytes)
        effective_title = (title or chunks[0].doc_title or filename).strip()[:500]
        document = Document(
            filename=sanitize_filename(filename),
            title=effective_title,
            sha256=digest,
            storage_key=key,
            size_bytes=len(content_bytes),
            page_count=1,
            issuer=issuer.strip() if issuer and issuer.strip() else None,
            source_url=source_url,
            fetched_at=fetched_at,
        )
        session.add(document)
        session.flush()
        session.add_all(
            ChunkRow(
                document_id=document.id,
                position=i,
                text=c.text,
                heading=c.heading,
                page=c.page,
                page_end=c.page_end,
                embedding=vectors[i].tolist(),
            )
            for i, c in enumerate(chunks)
        )
        session.commit()
    except IntegrityError:
        session.rollback()
        return IngestResult(IngestOutcome.DUPLICATE)
    except Exception:
        logger.exception("Failed to store web document %s", source_url)
        session.rollback()
        if created_file:
            storage.delete(key)
        return IngestResult(IngestOutcome.FAILED, reason="could not save the web document")

    return IngestResult(IngestOutcome.INGESTED, chunks=len(chunks))


class WebLoader:
    """Polite, SSRF-safe, robots.txt-compliant loader for official COBAC/BEAC/CEMAC websites."""

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        resolver: Callable[..., list] = socket.getaddrinfo,
        user_agent: str | None = None,
        delay_seconds: float | None = None,
        timeout_seconds: float | None = None,
        max_html_bytes: int | None = None,
        max_pdf_bytes: int | None = None,
        max_redirects: int = 5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._owns_client = http_client is None
        timeout = timeout_seconds if timeout_seconds is not None else settings.WEB_FETCH_TIMEOUT_SECONDS
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(timeout, connect=min(10.0, timeout)),
            follow_redirects=False,
            trust_env=False,
        )
        self._resolver = resolver
        self._user_agent = user_agent or settings.WEB_USER_AGENT
        self._delay_seconds = (
            delay_seconds if delay_seconds is not None else settings.WEB_CRAWL_DELAY_SECONDS
        )
        self._max_html_bytes = (
            max_html_bytes if max_html_bytes is not None else settings.WEB_MAX_HTML_MB * 1024 * 1024
        )
        self._max_pdf_bytes = (
            max_pdf_bytes if max_pdf_bytes is not None else settings.MAX_UPLOAD_MB * 1024 * 1024
        )
        self._max_redirects = max_redirects
        self._sleep = sleep_fn
        self._robots_cache: dict[str, tuple[RobotFileParser | None, float | None]] = {}
        self._hosts_contacted: set[str] = set()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _apply_polite_delay(self, host: str, robots_delay: float | None = None) -> None:
        effective_delay = max(self._delay_seconds, robots_delay or 0.0)
        effective_delay = min(effective_delay, MAX_CRAWL_DELAY_SECONDS)
        if host in self._hosts_contacted and effective_delay > 0:
            self._sleep(effective_delay)
        self._hosts_contacted.add(host)

    def _get_robots(self, url: str) -> tuple[RobotFileParser | None, float | None]:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc.lower()}"
        if origin in self._robots_cache:
            return self._robots_cache[origin]

        robots_url = f"{origin}/robots.txt"
        try:
            response, _ = self._safe_get(
                robots_url,
                max_bytes=MAX_ROBOTS_BYTES,
                check_robots=False,
                allow_error_status=True,
            )
        except (SSRFBlockedError, InvalidURLError):
            raise
        except WebFetchError as exc:
            raise RobotsDisallowedError("Could not fetch robots.txt; failing closed.") from exc

        if response.status_code in {404, 410}:
            entry = (None, None)
            self._robots_cache[origin] = entry
            return entry

        if response.status_code in {401, 403}:
            raise RobotsDisallowedError("robots.txt returned unauthorized/forbidden; crawling disallowed.")

        if response.status_code >= 400:
            raise RobotsDisallowedError(
                f"robots.txt returned HTTP {response.status_code}; failing closed."
            )

        parser = RobotFileParser()
        parser.set_url(robots_url)
        parser.parse(response.text.splitlines())

        crawl_delay = parser.crawl_delay(self._user_agent)
        parsed_delay = (
            float(max(0, min(crawl_delay, MAX_CRAWL_DELAY_SECONDS)))
            if crawl_delay is not None
            else None
        )
        entry = (parser, parsed_delay)
        self._robots_cache[origin] = entry
        return entry

    def _enforce_robots(self, url: str) -> float | None:
        parser, crawl_delay = self._get_robots(url)
        if parser is not None and not parser.can_fetch(self._user_agent, url):
            raise RobotsDisallowedError(f"Crawling {url} is disallowed by robots.txt.")
        return crawl_delay

    def _safe_get(
        self,
        url: str,
        *,
        max_bytes: int,
        pdf_max_bytes: int | None = None,
        allowed_host: str | None = None,
        check_robots: bool = True,
        allow_error_status: bool = False,
    ) -> tuple[_FetchedResponse, str]:
        """Stream-fetch a URL with SSRF validation, robots.txt enforcement, bounded redirects,
        and incremental byte-cap enforcement to prevent unbounded memory buffering."""
        current_url = validate_public_url(url, resolver=self._resolver)
        headers = {"User-Agent": self._user_agent}

        for _ in range(self._max_redirects + 1):
            host = (urlparse(current_url).hostname or "").lower()
            if allowed_host is not None and host != allowed_host:
                raise SSRFBlockedError("Redirect crossed allowed host boundary.")
            robots_delay = self._enforce_robots(current_url) if check_robots else None
            self._apply_polite_delay(host, robots_delay=robots_delay)

            try:
                with self._client.stream(
                    "GET", current_url, headers=headers, follow_redirects=False
                ) as response:
                    if response.status_code in REDIRECT_STATUS_CODES:
                        location = response.headers.get("location")
                        if not location:
                            raise WebFetchError("Redirect response missing Location header.")
                        try:
                            next_url = urljoin(current_url, location)
                        except ValueError as exc:
                            raise InvalidURLError("Redirect Location URL is malformed.") from exc
                        current_url = validate_public_url(next_url, resolver=self._resolver)
                        continue

                    if not allow_error_status and response.status_code >= 400:
                        raise WebFetchError(f"Upstream returned HTTP {response.status_code}.")

                    content_type = (response.headers.get("content-type") or "").lower()
                    is_pdf_header = "application/pdf" in content_type
                    effective_limit = (
                        pdf_max_bytes
                        if (is_pdf_header and pdf_max_bytes is not None)
                        else max_bytes
                    )
                    upper_limit = (
                        max(max_bytes, pdf_max_bytes) if pdf_max_bytes is not None else max_bytes
                    )

                    content_length = response.headers.get("content-length")
                    if content_length is not None:
                        try:
                            declared_len = int(content_length)
                        except ValueError:
                            declared_len = None
                        if declared_len is not None:
                            precheck_limit = effective_limit if is_pdf_header else upper_limit
                            if declared_len > precheck_limit:
                                raise WebFetchError("Response exceeds maximum allowed size.")

                    buf = bytearray()
                    magic_checked = is_pdf_header
                    for chunk in response.iter_bytes():
                        buf.extend(chunk)
                        if not magic_checked and len(buf) >= 5:
                            if bytes(buf[:5]) == b"%PDF-" and pdf_max_bytes is not None:
                                effective_limit = pdf_max_bytes
                            magic_checked = True
                        if len(buf) > effective_limit:
                            raise WebFetchError("Response exceeds maximum allowed size.")

                    fetched = _FetchedResponse(
                        status_code=response.status_code,
                        headers=response.headers,
                        content=bytes(buf),
                        encoding=response.encoding,
                    )
                    return fetched, current_url
            except httpx.HTTPError as exc:
                raise WebFetchError(f"HTTP error fetching {current_url}") from exc

        raise WebFetchError("Too many redirects while fetching target URL.")

    def ingest_url(
        self,
        session: Session,
        storage: Storage,
        embedding_model,
        url: str,
        *,
        issuer: str | None = None,
        discover_pdfs: bool = True,
        max_pdfs: int = 10,
        batch_size: int | None = None,
    ) -> WebIngestSummary:
        """Fetch an official regulatory webpage (or direct PDF), verify SSRF + robots.txt,
        extract main text with trafilatura, and optionally discover & ingest same-host PDFs."""
        response, final_url = self._safe_get(
            url,
            max_bytes=self._max_html_bytes,
            pdf_max_bytes=self._max_pdf_bytes,
            check_robots=True,
        )
        fetched_at = datetime.now(UTC)

        summary = WebIngestSummary(source_url=final_url)
        content_type = (response.headers.get("content-type") or "").lower()
        body = response.content

        # Direct PDF URL
        if "application/pdf" in content_type or body.startswith(b"%PDF-"):
            pdf_name = _filename_from_url(final_url, default_ext=".pdf")
            result = ingest_pdf(
                session,
                storage,
                embedding_model,
                pdf_name,
                body,
                batch_size=batch_size,
                source_url=final_url,
                fetched_at=fetched_at,
                issuer=issuer,
            )
            self._record_result(summary, final_url, result)
            return summary

        html = response.text
        extracted = trafilatura.extract(
            html,
            url=final_url,
            include_tables=True,
            include_comments=False,
        )
        metadata = trafilatura.extract_metadata(html, default_url=final_url)
        page_title = (metadata.title if metadata and metadata.title else "") or final_url
        page_filename = _filename_from_url(final_url, default_ext=".txt")

        if extracted and extracted.strip():
            page_result = _ingest_extracted_text(
                session,
                storage,
                embedding_model,
                filename=page_filename,
                title=page_title,
                text=extracted,
                source_url=final_url,
                fetched_at=fetched_at,
                issuer=issuer,
                batch_size=batch_size,
            )
            self._record_result(summary, final_url, page_result)
        else:
            summary.failed.append(final_url)

        if discover_pdfs and max_pdfs > 0:
            base_host = (urlparse(final_url).hostname or "").lower()
            pdf_links = discover_pdf_links(html, final_url, max_links=max_pdfs)
            summary.discovered_pdfs = pdf_links
            for pdf_url in pdf_links:
                try:
                    pdf_resp, pdf_final_url = self._safe_get(
                        pdf_url,
                        max_bytes=self._max_pdf_bytes,
                        allowed_host=base_host,
                        check_robots=True,
                    )
                except WebLoaderError as exc:
                    logger.warning("Skipping discovered PDF %s: %s", pdf_url, exc)
                    summary.failed.append(pdf_url)
                    continue

                pdf_name = _filename_from_url(pdf_final_url, default_ext=".pdf")
                pdf_result = ingest_pdf(
                    session,
                    storage,
                    embedding_model,
                    pdf_name,
                    pdf_resp.content,
                    batch_size=batch_size,
                    source_url=pdf_final_url,
                    fetched_at=datetime.now(UTC),
                    issuer=issuer,
                )
                self._record_result(summary, pdf_final_url, pdf_result)

        return summary

    @staticmethod
    def _record_result(summary: WebIngestSummary, label: str, result: IngestResult) -> None:
        if result.outcome is IngestOutcome.INGESTED:
            summary.ingested.append(label)
            summary.total_chunks += result.chunks
        elif result.outcome is IngestOutcome.DUPLICATE:
            summary.skipped.append(label)
        else:
            summary.failed.append(label)
