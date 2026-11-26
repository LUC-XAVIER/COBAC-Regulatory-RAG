from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.v1 import auth as auth_api
from app.core.config import settings
from app.core.security import hash_password
from app.db.models import AuditLog, Organisation, User, UserSession
from app.db.session import get_session
from app.main import app
from app.services.auth_service import utcnow
from app.services.rate_limit import RateLimiter

PASSWORD = "correct horse battery staple"


@pytest.fixture(autouse=True)
def _setup(monkeypatch, db_session):
    monkeypatch.setattr(settings, "COOKIE_SECURE", False)  # the test client talks plain http
    auth_api.login_limiter.reset()
    app.dependency_overrides[get_session] = lambda: db_session
    yield
    app.dependency_overrides.clear()
    auth_api.login_limiter.reset()


def make_user(session, email="alice@bank.cm", role="user", org_name="Bank X", password=PASSWORD, **extra):
    org = None
    if role != "super_admin":
        org = session.scalar(select(Organisation).where(Organisation.name == org_name))
        if org is None:
            org = Organisation(name=org_name)
            session.add(org)
            session.flush()
    user = User(
        email=email, full_name="Test User", password_hash=hash_password(password),
        role=role, organisation_id=org.id if org else None, **extra,
    )
    session.add(user)
    session.commit()
    return user


def login(client, email="alice@bank.cm", password=PASSWORD):
    return client.post("/api/v1/auth/login", json={"email": email, "password": password})


def csrf(response):
    return {"X-CSRF-Token": response.json()["csrf_token"]}


class TestLogin:
    def test_success_sets_cookies_and_returns_user(self, client, db_session):
        make_user(db_session)
        response = login(client)

        assert response.status_code == 200
        body = response.json()
        assert body["email"] == "alice@bank.cm"
        assert body["organisation_name"] == "Bank X"
        assert "password" not in str(body)

        cookies = response.headers.get_list("set-cookie")
        session_cookie = next(c for c in cookies if c.startswith("session="))
        csrf_cookie = next(c for c in cookies if c.startswith("csrf_token="))
        assert "HttpOnly" in session_cookie and "samesite=lax" in session_cookie.lower()
        assert "HttpOnly" not in csrf_cookie  # the page must be able to read this one

    def test_email_is_case_insensitive(self, client, db_session):
        make_user(db_session)
        assert login(client, "ALICE@Bank.CM").status_code == 200

    def test_password_and_session_token_are_stored_hashed(self, client, db_session):
        user = make_user(db_session)
        login(client)
        assert user.password_hash.startswith("$argon2id$") and PASSWORD not in user.password_hash
        stored = db_session.scalar(select(UserSession))
        assert stored.token_hash != client.cookies["session"] and len(stored.token_hash) == 64

    def test_wrong_password_and_unknown_email_look_identical(self, client, db_session):
        make_user(db_session)
        wrong = login(client, password="not the password at all")
        unknown = login(client, email="nobody@bank.cm")
        assert wrong.status_code == unknown.status_code == 401
        assert wrong.json() == unknown.json()

    def test_inactive_user_cannot_log_in(self, client, db_session):
        make_user(db_session, is_active=False)
        assert login(client).status_code == 401

    def test_deactivated_organisation_blocks_login(self, client, db_session):
        user = make_user(db_session)
        user.organisation.is_active = False
        db_session.commit()
        assert login(client).status_code == 401

    def test_lockout_after_too_many_failures(self, client, db_session, monkeypatch):
        monkeypatch.setattr(settings, "MAX_LOGIN_ATTEMPTS", 3)
        user = make_user(db_session)
        for _ in range(3):
            assert login(client, password="wrong password here").status_code == 401

        assert user.locked_until is not None
        assert login(client).status_code == 401  # the right password is refused while locked

        user.locked_until = utcnow() - timedelta(seconds=1)  # the lock runs out
        db_session.commit()
        assert login(client).status_code == 200
        assert user.failed_login_count == 0 and user.locked_until is None

    def test_success_resets_the_failure_counter(self, client, db_session):
        user = make_user(db_session)
        login(client, password="wrong password here")
        assert user.failed_login_count == 1
        login(client)
        assert user.failed_login_count == 0

    def test_rate_limit_per_address(self, client, db_session, monkeypatch):
        make_user(db_session)
        monkeypatch.setattr(auth_api, "login_limiter", RateLimiter(limit=3, window_seconds=60))
        codes = [login(client, password="wrong password here").status_code for _ in range(4)]
        assert codes == [401, 401, 401, 429]

    def test_events_are_audited(self, client, db_session):
        make_user(db_session)
        login(client, password="wrong password here")
        login(client)
        rows = db_session.scalars(select(AuditLog).order_by(AuditLog.id)).all()
        assert [r.action for r in rows] == ["login_failed", "login_success"]
        assert rows[0].detail == {"reason": "bad_password"}
        assert "password" not in str(rows[1].detail)


class TestSessions:
    def test_me_requires_login(self, client):
        assert client.get("/api/v1/auth/me").status_code == 401

    def test_me_returns_the_current_user(self, client, db_session):
        make_user(db_session)
        login(client)
        response = client.get("/api/v1/auth/me")
        assert response.status_code == 200 and response.json()["email"] == "alice@bank.cm"

    def test_logout_needs_csrf_token_then_ends_the_session(self, client, db_session):
        make_user(db_session)
        headers = csrf(login(client))

        assert client.post("/api/v1/auth/logout").status_code == 403
        assert client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": "wrong"}).status_code == 403
        assert client.post("/api/v1/auth/logout", headers=headers).status_code == 200

        assert db_session.scalar(select(UserSession)) is None
        assert client.get("/api/v1/auth/me").status_code == 401

    def test_idle_session_expires(self, client, db_session):
        make_user(db_session)
        login(client)
        row = db_session.scalar(select(UserSession))
        row.last_seen_at = utcnow() - timedelta(minutes=settings.SESSION_IDLE_MINUTES + 1)
        db_session.commit()
        assert client.get("/api/v1/auth/me").status_code == 401

    def test_session_has_an_absolute_lifetime(self, client, db_session):
        make_user(db_session)
        login(client)
        row = db_session.scalar(select(UserSession))
        row.expires_at = utcnow() - timedelta(seconds=1)
        db_session.commit()
        assert client.get("/api/v1/auth/me").status_code == 401

    def test_deactivating_a_user_ends_their_session_at_once(self, client, db_session):
        user = make_user(db_session)
        login(client)
        user.is_active = False
        db_session.commit()
        assert client.get("/api/v1/auth/me").status_code == 401

    def test_changing_requests_need_the_csrf_token(self, client, db_session):
        make_user(db_session)
        headers = csrf(login(client))
        assert client.post("/api/v1/ask", json={"question": "Question ?"}).status_code == 403
        # with the token the request gets past authentication (then fails for other reasons)
        assert client.post("/api/v1/ask", json={"question": "Question ?"}, headers=headers).status_code != 403


class TestChangePassword:
    def test_full_flow(self, client, db_session):
        make_user(db_session)
        headers = csrf(login(client))
        other_device = TestClient(app)
        login(other_device)

        url = "/api/v1/auth/change-password"
        wrong = client.post(url, headers=headers, json={"current_password": "nope nope nope", "new_password": "a brand new passphrase"})
        assert wrong.status_code == 400
        weak = client.post(url, headers=headers, json={"current_password": PASSWORD, "new_password": "short"})
        assert weak.status_code == 422
        ok = client.post(url, headers=headers, json={"current_password": PASSWORD, "new_password": "a brand new passphrase"})
        assert ok.status_code == 200

        assert client.get("/api/v1/auth/me").status_code == 200        # this device stays logged in
        assert other_device.get("/api/v1/auth/me").status_code == 401  # the other one is logged out
        assert login(TestClient(app), password=PASSWORD).status_code == 401
        assert login(TestClient(app), password="a brand new passphrase").status_code == 200


class TestRoles:
    def test_ingest_is_closed_to_anonymous_and_to_ordinary_users(self, client, db_session):
        assert client.post("/api/v1/ingest").status_code == 401
        make_user(db_session)
        headers = csrf(login(client))
        assert client.post("/api/v1/ingest", headers=headers).status_code == 403

    def test_org_admin_cannot_ingest_either(self, client, db_session):
        make_user(db_session, email="boss@bank.cm", role="org_admin")
        headers = csrf(login(client, "boss@bank.cm"))
        assert client.post("/api/v1/ingest", headers=headers).status_code == 403

    def test_super_admin_passes_the_role_check(self, client, db_session):
        make_user(db_session, email="root@platform.cm", role="super_admin")
        headers = csrf(login(client, "root@platform.cm"))
        # no files sent, so the request is rejected for that reason (422), not for permissions
        assert client.post("/api/v1/ingest", headers=headers).status_code == 422

    def test_ask_requires_login(self, client):
        assert client.post("/api/v1/ask", json={"question": "Question ?"}).status_code == 401

    def test_super_admin_has_no_organisation(self, db_session):
        make_user(db_session, email="root@platform.cm", role="super_admin")
        assert db_session.scalar(select(User)).organisation_id is None