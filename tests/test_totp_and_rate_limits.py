import io
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pyotp
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import select, text

from app.api.auth_deps import get_current_user, require_admin
from app.api.v1 import ask as ask_api
from app.api.v1 import auth as auth_api
from app.api.v1 import ingest as ingest_api
from app.core.config import Settings, settings
from app.core.security import hash_password
from app.db.models import AuditLog, User, UserSession
from app.db.session import get_session
from app.dependencies import get_embedding_model, get_rag_service, get_storage
from app.main import app
from app.schemas.ask import AskResponse, Citation
from app.services.chunking import Chunk
from app.services.loader import PageText
from app.services.rate_limit import (
    InMemoryRateLimiter,
    RateLimiterBackend,
    build_rate_limiter,
    rate_limit_key,
)
from app.services.storage import LocalStorage
from app.services.totp_service import (
    consume_recovery_code,
    decrypt_totp_secret,
    encrypt_totp_secret,
    generate_recovery_codes,
    generate_totp_secret,
    provisioning_uri,
    verify_totp_code,
)

PASSWORD = "correct horse battery staple"
PDF = b"%PDF-1.4 fake pdf content"


class FakeEmbedding:
    def embed_passages(self, texts):
        v = np.random.rand(len(texts), settings.EMBEDDING_DIM).astype("float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch, db_session):
    monkeypatch.setattr(settings, "COOKIE_SECURE", False)
    app.dependency_overrides[get_session] = lambda: db_session
    yield
    app.dependency_overrides.clear()


def make_user(session, email="admin@bank.cm", role="admin", password=PASSWORD, **extra):
    user = User(
        email=email,
        full_name="Test Admin",
        password_hash=hash_password(password),
        role=role,
        **extra,
    )
    session.add(user)
    session.commit()
    return user


def login(client, email="admin@bank.cm", password=PASSWORD, **extra):
    payload = {"email": email, "password": password, **extra}
    return client.post("/api/v1/auth/login", json=payload)


def csrf_headers(response):
    return {"X-CSRF-Token": response.json()["csrf_token"]}


class TestTotpServiceUnit:
    def test_encrypt_and_decrypt_totp_secret_roundtrip(self):
        secret = generate_totp_secret()
        encrypted = encrypt_totp_secret(secret, settings.SECRET_KEY)

        assert encrypted != secret
        assert secret not in encrypted
        assert len(encrypted) <= 255
        assert decrypt_totp_secret(encrypted, settings.SECRET_KEY) == secret

    def test_decrypt_fails_with_wrong_key_or_tampered_ciphertext(self):
        secret = generate_totp_secret()
        encrypted = encrypt_totp_secret(secret, settings.SECRET_KEY)

        with pytest.raises(ValueError):
            decrypt_totp_secret(encrypted, "different-secret-key-at-least-32-chars")

        tampered = encrypted[:-4] + ("AAAA" if not encrypted.endswith("AAAA") else "BBBB")
        with pytest.raises(ValueError):
            decrypt_totp_secret(tampered, settings.SECRET_KEY)

    def test_provisioning_uri_contains_email_and_issuer(self):
        secret = generate_totp_secret()
        uri = provisioning_uri(secret, "admin@bank.cm")

        assert uri.startswith("otpauth://totp/")
        assert "admin%40bank.cm" in uri or "admin@bank.cm" in uri
        assert secret in uri
        assert "COBAC" in uri

    def test_verify_totp_code_accepts_valid_and_rejects_invalid(self):
        secret = generate_totp_secret()
        valid_code = pyotp.TOTP(secret).now()

        assert verify_totp_code(secret, valid_code)
        assert not verify_totp_code(secret, "000000" if valid_code != "000000" else "999999")
        assert not verify_totp_code(secret, "abcdef")
        assert not verify_totp_code(secret, "")

    def test_recovery_codes_are_hashed_and_single_use(self):
        plaintext, hashes = generate_recovery_codes(settings.SECRET_KEY, count=8)
        assert len(plaintext) == 8
        assert len(hashes) == 8
        assert len(set(plaintext)) == 8
        for code, digest in zip(plaintext, hashes, strict=True):
            assert code != digest
            assert code.replace("-", "") not in digest
            assert len(digest) == 64

        ok, remaining = consume_recovery_code(hashes, plaintext[0].lower().replace("-", ""), settings.SECRET_KEY)
        assert ok is True
        assert len(remaining) == 7

        ok_again, remaining_again = consume_recovery_code(remaining, plaintext[0], settings.SECRET_KEY)
        assert ok_again is False
        assert len(remaining_again) == 7


class TestRateLimitInterface:
    def test_rate_limiter_backend_interface_and_factory(self):
        limiter = build_rate_limiter(limit=2, window_seconds=60)
        assert isinstance(limiter, InMemoryRateLimiter)
        assert isinstance(limiter, RateLimiterBackend)
        assert limiter.allow("k", now=0)
        assert limiter.allow("k", now=1)
        assert not limiter.allow("k", now=2)

        with pytest.raises(ValueError):
            build_rate_limiter(limit=2, window_seconds=60, backend="unsupported")

    def test_rate_limit_key_uses_user_when_authenticated_else_ip(self):
        req = SimpleNamespace(client=SimpleNamespace(host="10.0.0.5"))
        assert rate_limit_key(req, user=SimpleNamespace(id=7)) == "user:7"
        assert rate_limit_key(req, user=None) == "ip:10.0.0.5"

    def test_config_exposes_ask_and_ingest_rate_limit_settings(self):
        assert settings.ASK_RATE_LIMIT_PER_MINUTE > 0
        assert settings.INGEST_RATE_LIMIT_PER_HOUR > 0

    def test_dynamic_retry_after_reflects_remaining_window(self):
        limiter = build_rate_limiter(limit=1, window_seconds=60)
        assert limiter.allow("k", now=10.0)
        assert not limiter.allow("k", now=25.0)
        assert limiter.retry_after("k", now=25.0) == 45
        assert limiter.retry_after("k", now=69.2) == 1

    def test_retry_after_returns_1_when_under_limit_or_expired(self):
        limiter = build_rate_limiter(limit=2, window_seconds=60)
        assert limiter.retry_after("empty", now=0.0) == 1
        assert limiter.allow("k", now=10.0)
        # Only 1 of 2 slots used -> slot is free -> must not report full window
        assert limiter.retry_after("k", now=15.0) == 1
        assert limiter.allow("k", now=20.0)
        assert not limiter.allow("k", now=25.0)
        # Oldest hit at t=10 expires at t=70; at t=71 a slot is free -> returns 1, not 9
        assert limiter.retry_after("k", now=71.0) == 1

    @pytest.mark.parametrize(
        "field",
        ["LOGIN_RATE_LIMIT_PER_MINUTE", "INVITE_RATE_LIMIT_PER_MINUTE", "INVITE_EXPIRE_HOURS"],
    )
    def test_config_rejects_non_positive_rate_limits_and_invite_expiry(self, field):
        base = {
            "_env_file": None,
            "EMBEDDING_DIM": 384,
            "EMBEDDING_MODEL": "intfloat/multilingual-e5-small",
            "MAX_CHARS": 1800,
            "OVERLAP_CHARS": 200,
            "NVIDIA_API_KEY": "test-key",
            "NVIDIA_BASE_URL": "https://example.invalid/v1",
            "NVIDIA_MODEL": "test-model",
            "SECRET_KEY": "a" * 32,
            "AUDIT_HMAC_KEY": "b" * 32,
            field: 0,
        }
        with pytest.raises(ValidationError, match=field):
            Settings(**base)


class TestTotpEndpointsAndLoginChallenge:
    def test_2fa_setup_requires_auth_csrf_and_admin_role(self, client, db_session):
        assert client.post("/api/v1/auth/2fa/setup").status_code == 401

        make_user(db_session, email="user@bank.cm", role="user")
        user_headers = csrf_headers(login(client, "user@bank.cm"))
        assert client.post("/api/v1/auth/2fa/setup", headers=user_headers).status_code == 403

        admin_client = TestClient(app)
        make_user(db_session, email="admin@bank.cm", role="admin")
        admin_headers = csrf_headers(login(admin_client, "admin@bank.cm"))
        assert admin_client.post("/api/v1/auth/2fa/setup").status_code == 403
        setup_resp = admin_client.post("/api/v1/auth/2fa/setup", headers=admin_headers)
        assert setup_resp.status_code == 200
        assert "secret" in setup_resp.json()
        assert setup_resp.json()["provisioning_uri"].startswith("otpauth://totp/")

        super_client = TestClient(app)
        make_user(db_session, email="super@bank.cm", role="superadmin")
        super_headers = csrf_headers(login(super_client, "super@bank.cm"))
        assert super_client.post("/api/v1/auth/2fa/setup", headers=super_headers).status_code == 200

    def test_totp_secret_is_encrypted_at_rest_and_never_returned_after_setup(self, client, db_session):
        admin = make_user(db_session, email="admin@bank.cm", role="admin")
        headers = csrf_headers(login(client, "admin@bank.cm"))

        setup_resp = client.post("/api/v1/auth/2fa/setup", headers=headers)
        assert setup_resp.status_code == 200
        plaintext_secret = setup_resp.json()["secret"]

        db_session.refresh(admin)
        assert admin.totp_enabled is False
        assert admin.totp_secret_encrypted is not None
        assert admin.totp_secret_encrypted != plaintext_secret
        assert plaintext_secret not in admin.totp_secret_encrypted

        me_resp = client.get("/api/v1/auth/me")
        assert me_resp.status_code == 200
        assert plaintext_secret not in str(me_resp.json())
        assert admin.totp_secret_encrypted not in str(me_resp.json())

        audit_rows = db_session.scalars(select(AuditLog)).all()
        for row in audit_rows:
            assert plaintext_secret not in str(row.detail)

    def test_2fa_verify_flow_and_duplicate_rejection(self, client, db_session):
        admin = make_user(db_session, email="admin@bank.cm", role="admin")
        headers = csrf_headers(login(client, "admin@bank.cm"))

        # Verify before setup -> 400
        assert client.post("/api/v1/auth/2fa/verify", headers=headers, json={"code": "123456"}).status_code == 400

        setup_resp = client.post("/api/v1/auth/2fa/setup", headers=headers)
        secret = setup_resp.json()["secret"]

        # Wrong code -> 400 and still disabled
        valid_code = pyotp.TOTP(secret).now()
        wrong_code = "000000" if valid_code != "000000" else "999999"
        assert client.post("/api/v1/auth/2fa/verify", headers=headers, json={"code": wrong_code}).status_code == 400
        db_session.refresh(admin)
        assert admin.totp_enabled is False

        # Valid code -> 200, enabled, returns one-time recovery codes
        verify_resp = client.post("/api/v1/auth/2fa/verify", headers=headers, json={"code": valid_code})
        assert verify_resp.status_code == 200
        body = verify_resp.json()
        assert body["enabled"] is True
        assert len(body["recovery_codes"]) == 8
        assert secret not in str(body)

        db_session.refresh(admin)
        assert admin.totp_enabled is True
        assert admin.totp_recovery_codes_hash is not None
        assert len(admin.totp_recovery_codes_hash) == 8
        for code in body["recovery_codes"]:
            assert code not in admin.totp_recovery_codes_hash

        # Re-running setup or verify when already enabled -> 409
        assert client.post("/api/v1/auth/2fa/setup", headers=headers).status_code == 409
        assert client.post("/api/v1/auth/2fa/verify", headers=headers, json={"code": valid_code}).status_code == 409

    def test_login_with_totp_enabled_blocks_session_until_valid_code(self, client, db_session):
        admin = make_user(db_session, email="admin@bank.cm", role="admin")
        headers = csrf_headers(login(client, "admin@bank.cm"))
        secret = client.post("/api/v1/auth/2fa/setup", headers=headers).json()["secret"]
        valid_code = pyotp.TOTP(secret).now()
        assert client.post("/api/v1/auth/2fa/verify", headers=headers, json={"code": valid_code}).status_code == 200

        # New client attempting login without 2FA code
        fresh = TestClient(app)
        sessions_before = len(db_session.scalars(select(UserSession)).all())
        no_code = login(fresh, "admin@bank.cm")
        assert no_code.status_code == 401
        assert no_code.headers.get("X-2FA-Required") == "true"
        assert "session" not in fresh.cookies
        assert len(db_session.scalars(select(UserSession)).all()) == sessions_before

        # Wrong TOTP code -> 401, no session cookie, increments failed_login_count
        wrong_code = "000000" if valid_code != "000000" else "999999"
        bad = login(fresh, "admin@bank.cm", totp_code=wrong_code)
        assert bad.status_code == 401
        assert "session" not in fresh.cookies
        assert len(db_session.scalars(select(UserSession)).all()) == sessions_before
        db_session.refresh(admin)
        assert admin.failed_login_count == 1

        # Valid TOTP code -> 200, session cookie set
        good = login(fresh, "admin@bank.cm", totp_code=pyotp.TOTP(secret).now())
        assert good.status_code == 200
        assert "session" in fresh.cookies
        assert fresh.get("/api/v1/auth/me").status_code == 200
        db_session.refresh(admin)
        assert admin.failed_login_count == 0

    def test_login_with_recovery_code_is_single_use(self, client, db_session):
        admin = make_user(db_session, email="admin@bank.cm", role="admin")
        headers = csrf_headers(login(client, "admin@bank.cm"))
        secret = client.post("/api/v1/auth/2fa/setup", headers=headers).json()["secret"]
        verify_body = client.post(
            "/api/v1/auth/2fa/verify",
            headers=headers,
            json={"code": pyotp.TOTP(secret).now()},
        ).json()
        recovery_code = verify_body["recovery_codes"][0]

        # First use succeeds
        fresh_1 = TestClient(app)
        ok = login(fresh_1, "admin@bank.cm", recovery_code=recovery_code)
        assert ok.status_code == 200
        assert "session" in fresh_1.cookies
        db_session.refresh(admin)
        assert len(admin.totp_recovery_codes_hash) == 7

        # Second use of the exact same recovery code is rejected
        fresh_2 = TestClient(app)
        reused = login(fresh_2, "admin@bank.cm", recovery_code=recovery_code)
        assert reused.status_code == 401
        assert "session" not in fresh_2.cookies

        # Providing both totp_code and recovery_code simultaneously is rejected (422) without consuming recovery code
        next_recovery = verify_body["recovery_codes"][1]
        both = login(
            TestClient(app),
            "admin@bank.cm",
            totp_code=pyotp.TOTP(secret).now(),
            recovery_code=next_recovery,
        )
        assert both.status_code == 422
        db_session.refresh(admin)
        assert len(admin.totp_recovery_codes_hash) == 7

        actions = [r.action for r in db_session.scalars(select(AuditLog).order_by(AuditLog.id)).all()]
        assert "login_2fa_recovery_used" in actions
        assert "login_2fa_failed" in actions

    def test_2fa_failures_trigger_account_lockout_and_verify_is_rate_limited(self, client, db_session, monkeypatch):
        monkeypatch.setattr(settings, "MAX_LOGIN_ATTEMPTS", 2)
        monkeypatch.setattr(auth_api, "totp_verify_limiter", build_rate_limiter(limit=2, window_seconds=60))

        admin = make_user(db_session, email="admin@bank.cm", role="admin")
        headers = csrf_headers(login(client, "admin@bank.cm"))
        secret = client.post("/api/v1/auth/2fa/setup", headers=headers).json()["secret"]
        valid_code = pyotp.TOTP(secret).now()
        wrong_code = "000000" if valid_code != "000000" else "999999"

        # Rate-limit on /2fa/verify
        assert client.post("/api/v1/auth/2fa/verify", headers=headers, json={"code": wrong_code}).status_code == 400
        assert client.post("/api/v1/auth/2fa/verify", headers=headers, json={"code": wrong_code}).status_code == 400
        limited = client.post("/api/v1/auth/2fa/verify", headers=headers, json={"code": valid_code})
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers

        # Reset verify limiter and enable 2FA
        auth_api.totp_verify_limiter.reset()
        assert client.post("/api/v1/auth/2fa/verify", headers=headers, json={"code": valid_code}).status_code == 200

        # 2 wrong 2FA login attempts lock the account
        fresh = TestClient(app)
        assert login(fresh, "admin@bank.cm", totp_code=wrong_code).status_code == 401
        assert login(fresh, "admin@bank.cm", totp_code=wrong_code).status_code == 401
        db_session.refresh(admin)
        assert admin.locked_until is not None

        # Even a valid TOTP code is rejected while locked
        assert login(fresh, "admin@bank.cm", totp_code=pyotp.TOTP(secret).now()).status_code == 401
        assert "session" not in fresh.cookies

        failed_rows = db_session.scalars(
            select(AuditLog).where(AuditLog.action == "login_2fa_failed").order_by(AuditLog.id)
        ).all()
        assert failed_rows[-1].detail == {"reason": "locked_now"}

        rate_limited_rows = db_session.scalars(
            select(AuditLog).where(AuditLog.action == "totp_verify_rate_limited")
        ).all()
        assert len(rate_limited_rows) == 1
        assert rate_limited_rows[0].user_id == admin.id

    def test_enabling_2fa_revokes_other_active_sessions(self, client, db_session):
        make_user(db_session, email="admin@bank.cm", role="admin")
        headers = csrf_headers(login(client, "admin@bank.cm"))
        other_device = TestClient(app)
        assert login(other_device, "admin@bank.cm").status_code == 200
        assert other_device.get("/api/v1/auth/me").status_code == 200

        secret = client.post("/api/v1/auth/2fa/setup", headers=headers).json()["secret"]
        verify_resp = client.post(
            "/api/v1/auth/2fa/verify",
            headers=headers,
            json={"code": pyotp.TOTP(secret).now()},
        )
        assert verify_resp.status_code == 200
        assert client.get("/api/v1/auth/me").status_code == 200
        assert other_device.get("/api/v1/auth/me").status_code == 401

    def test_2fa_setup_and_verify_refresh_stale_identity_map_under_for_update(self, client, db_session):
        admin = make_user(db_session, email="admin@bank.cm", role="admin")
        headers = csrf_headers(login(client, "admin@bank.cm"))
        secret = client.post("/api/v1/auth/2fa/setup", headers=headers).json()["secret"]

        # Simulate another transaction enabling 2FA while db_session holds a stale identity-map User
        assert admin.totp_enabled is False
        db_session.execute(text("UPDATE users SET totp_enabled = true WHERE id = :id"), {"id": admin.id})
        assert admin.totp_enabled is False  # stale in-memory attribute before populate_existing=True

        assert client.post("/api/v1/auth/2fa/setup", headers=headers).status_code == 409
        assert (
            client.post("/api/v1/auth/2fa/verify", headers=headers, json={"code": pyotp.TOTP(secret).now()}).status_code
            == 409
        )

    def test_cors_exposes_2fa_required_and_retry_after_headers(self, client, db_session, monkeypatch):
        make_user(db_session, email="admin@bank.cm", role="admin")
        monkeypatch.setattr(auth_api, "login_limiter", build_rate_limiter(limit=1, window_seconds=60))

        origin = {"Origin": "http://localhost:5173"}
        resp_ok = client.post(
            "/api/v1/auth/login",
            json={"email": "admin@bank.cm", "password": PASSWORD},
            headers=origin,
        )
        assert resp_ok.status_code == 200
        exposed = resp_ok.headers.get("access-control-expose-headers", "")
        assert "X-2FA-Required" in exposed
        assert "Retry-After" in exposed

        resp_limited = client.post(
            "/api/v1/auth/login",
            json={"email": "admin@bank.cm", "password": PASSWORD},
            headers=origin,
        )
        assert resp_limited.status_code == 429
        assert "Retry-After" in resp_limited.headers


class TestAskAndIngestRateLimits:
    def test_ask_rate_limit_returns_429_and_is_per_user(self, client, monkeypatch):
        monkeypatch.setattr(ask_api, "ask_limiter", build_rate_limiter(limit=2, window_seconds=60))

        rag = MagicMock()
        rag.answer.return_value = AskResponse(
            response="COBAC answer.",
            citations=[Citation(source="reg.pdf", page=1, snippet="Article 1...")],
        )
        fake_db = MagicMock()
        fake_db.scalar.return_value = 1

        app.dependency_overrides[get_session] = lambda: fake_db
        app.dependency_overrides[get_rag_service] = lambda: rag
        app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=101, role="user")

        assert client.post("/api/v1/ask", json={"question": "Q1?"}).status_code == 200
        assert client.post("/api/v1/ask", json={"question": "Q2?"}).status_code == 200
        third = client.post("/api/v1/ask", json={"question": "Q3?"})
        assert third.status_code == 429
        assert "Retry-After" in third.headers

        # Independent per-user quota: user 102 is still allowed
        app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=102, role="user")
        assert client.post("/api/v1/ask", json={"question": "Q1?"}).status_code == 200

    def test_ingest_rate_limit_returns_429_and_is_per_user(self, client, tmp_path, db_session, monkeypatch):
        monkeypatch.setattr(ingest_api, "ingest_limiter", build_rate_limiter(limit=2, window_seconds=3600))

        storage = LocalStorage(tmp_path)
        app.dependency_overrides[get_session] = lambda: db_session
        app.dependency_overrides[get_storage] = lambda: storage
        app.dependency_overrides[get_embedding_model] = lambda: FakeEmbedding()
        app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id=201, role="admin")

        pages = [PageText(source="doc.pdf", page_number=1, text="Article 1 Content")]
        chunks = [Chunk(text="Article 1 Content", source="doc.pdf", page=1, heading="Article 1", doc_title="doc")]

        with (
            patch("app.services.document_service.extract_pages", return_value=pages),
            patch("app.services.document_service.chunk_pages", return_value=chunks),
        ):
            r1 = client.post("/api/v1/ingest", files=[("files", ("a.pdf", io.BytesIO(PDF + b"1"), "application/pdf"))])
            r2 = client.post("/api/v1/ingest", files=[("files", ("b.pdf", io.BytesIO(PDF + b"2"), "application/pdf"))])
            r3 = client.post("/api/v1/ingest", files=[("files", ("c.pdf", io.BytesIO(PDF + b"3"), "application/pdf"))])
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r3.status_code == 429
            assert "Retry-After" in r3.headers

            # Independent per-user quota: admin 202 is still allowed
            app.dependency_overrides[require_admin] = lambda: SimpleNamespace(id=202, role="admin")
            r4 = client.post("/api/v1/ingest", files=[("files", ("d.pdf", io.BytesIO(PDF + b"4"), "application/pdf"))])
            assert r4.status_code == 200
