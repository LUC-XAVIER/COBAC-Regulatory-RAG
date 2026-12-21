from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from app.api.v1 import auth as auth_api
from app.core.config import settings
from app.core.security import hash_password, hash_token
from app.db.models import AuditLog, User, UserInvitation, UserSession
from app.db.session import get_session
from app.main import app
from app.services.auth_service import utcnow
from app.services.rate_limit import RateLimiter

PASSWORD = "correct horse battery staple"
NEW_PASSWORD = "a strong enterprise passphrase 2026"


@pytest.fixture(autouse=True)
def _setup(monkeypatch, db_session):
    monkeypatch.setattr(settings, "COOKIE_SECURE", False)
    auth_api.login_limiter.reset()
    auth_api.invite_limiter.reset()
    app.dependency_overrides[get_session] = lambda: db_session
    yield
    app.dependency_overrides.clear()
    auth_api.login_limiter.reset()
    auth_api.invite_limiter.reset()


def make_user(session, email="alice@bank.cm", role="user", password=PASSWORD, **extra):
    user = User(email=email, full_name="Test User", password_hash=hash_password(password), role=role, **extra)
    session.add(user)
    session.commit()
    return user


def login(client, email="alice@bank.cm", password=PASSWORD):
    return client.post("/api/v1/auth/login", json={"email": email, "password": password})


def csrf(response):
    return {"X-CSRF-Token": response.json()["csrf_token"]}


class TestSuperadminRBAC:
    @pytest.mark.parametrize("role", ["user", "admin"])
    def test_non_superadmin_gets_403_on_all_user_lifecycle_routes(self, client, db_session, role):
        target = make_user(db_session, email="target@bank.cm", role="user")
        make_user(db_session, email=f"{role}@bank.cm", role=role)
        headers = csrf(login(client, f"{role}@bank.cm"))

        assert client.get("/api/v1/admin/users").status_code == 403
        assert (
            client.post(
                "/api/v1/admin/users/invite",
                headers=headers,
                json={"email": "newbie@bank.cm", "role": "user"},
            ).status_code
            == 403
        )
        assert (
            client.patch(
                f"/api/v1/admin/users/{target.id}",
                headers=headers,
                json={"is_active": False},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/v1/admin/users/{target.id}/revoke-sessions",
                headers=headers,
            ).status_code
            == 403
        )

    def test_anonymous_gets_401_on_user_lifecycle_routes(self, client, db_session):
        target = make_user(db_session, email="target@bank.cm", role="user")

        assert client.get("/api/v1/admin/users").status_code == 401
        assert client.post("/api/v1/admin/users/invite", json={"email": "a@bank.cm", "role": "user"}).status_code == 401
        assert client.patch(f"/api/v1/admin/users/{target.id}", json={"is_active": False}).status_code == 401
        assert client.post(f"/api/v1/admin/users/{target.id}/revoke-sessions").status_code == 401

    def test_superadmin_mutations_require_csrf_token(self, client, db_session):
        target = make_user(db_session, email="target@bank.cm", role="user")
        make_user(db_session, email="super@bank.cm", role="superadmin")
        login(client, "super@bank.cm")

        assert client.post("/api/v1/admin/users/invite", json={"email": "x@bank.cm", "role": "user"}).status_code == 403
        assert client.patch(f"/api/v1/admin/users/{target.id}", json={"is_active": False}).status_code == 403
        assert client.post(f"/api/v1/admin/users/{target.id}/revoke-sessions").status_code == 403


class TestInviteOnboarding:
    def test_create_invite_hashes_token_and_audits_without_leaking_raw_token(self, client, db_session):
        superadmin = make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))

        resp = client.post(
            "/api/v1/admin/users/invite",
            headers=headers,
            json={"email": "New.Officer@Bank.CM", "role": "admin"},
        )
        assert resp.status_code == 201
        body = resp.json()
        raw_token = body["invite_token"]
        assert body["email"] == "new.officer@bank.cm"
        assert body["role"] == "admin"
        assert len(raw_token) >= 32

        stored = db_session.scalar(select(UserInvitation).where(UserInvitation.id == body["id"]))
        assert stored is not None
        assert stored.email == "new.officer@bank.cm"
        assert stored.role == "admin"
        assert stored.invited_by == superadmin.id
        assert stored.accepted_at is None
        assert stored.token_hash != raw_token
        assert stored.token_hash == hash_token(raw_token)
        assert len(stored.token_hash) == 64

        audit_row = db_session.scalar(select(AuditLog).where(AuditLog.action == "user_invited"))
        assert audit_row is not None
        assert audit_row.user_id == superadmin.id
        assert raw_token not in str(audit_row.detail)

    def test_cannot_invite_existing_user_email(self, client, db_session):
        make_user(db_session, email="existing@bank.cm", role="user")
        make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))

        resp = client.post(
            "/api/v1/admin/users/invite",
            headers=headers,
            json={"email": "EXISTING@bank.cm", "role": "user"},
        )
        assert resp.status_code == 409

    def test_accept_invite_activates_account_logs_in_and_prevents_reuse(self, client, db_session):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))

        invite_resp = client.post(
            "/api/v1/admin/users/invite",
            headers=headers,
            json={"email": "officer@bank.cm", "role": "admin"},
        )
        raw_token = invite_resp.json()["invite_token"]

        invitee_client = TestClient(app)
        accept_resp = invitee_client.post(
            "/api/v1/auth/accept-invite",
            json={
                "token": raw_token,
                "full_name": "Marie Compliance",
                "password": NEW_PASSWORD,
            },
        )
        assert accept_resp.status_code == 201
        user_body = accept_resp.json()
        assert user_body["email"] == "officer@bank.cm"
        assert user_body["full_name"] == "Marie Compliance"
        assert user_body["role"] == "admin"
        assert "csrf_token" in user_body

        # Invitee has a valid session immediately
        me_resp = invitee_client.get("/api/v1/auth/me")
        assert me_resp.status_code == 200
        assert me_resp.json()["email"] == "officer@bank.cm"

        # Invitation is marked accepted
        stored = db_session.scalar(select(UserInvitation).where(UserInvitation.token_hash == hash_token(raw_token)))
        assert stored.accepted_at is not None

        # Audit log recorded
        audit_row = db_session.scalar(select(AuditLog).where(AuditLog.action == "invite_accepted"))
        assert audit_row is not None
        assert audit_row.user_id == user_body["id"]

        # Reusing the same token is rejected with 410 Gone
        reuse_resp = TestClient(app).post(
            "/api/v1/auth/accept-invite",
            json={"token": raw_token, "full_name": "Attacker", "password": NEW_PASSWORD},
        )
        assert reuse_resp.status_code == 410

    def test_expired_invite_token_is_rejected_with_410(self, client, db_session):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))

        invite_resp = client.post(
            "/api/v1/admin/users/invite",
            headers=headers,
            json={"email": "expired@bank.cm", "role": "user"},
        )
        raw_token = invite_resp.json()["invite_token"]
        stored = db_session.scalar(select(UserInvitation).where(UserInvitation.token_hash == hash_token(raw_token)))
        stored.expires_at = utcnow() - timedelta(seconds=1)
        db_session.commit()

        resp = TestClient(app).post(
            "/api/v1/auth/accept-invite",
            json={"token": raw_token, "full_name": "Late User", "password": NEW_PASSWORD},
        )
        assert resp.status_code == 410

    def test_unknown_invite_token_is_rejected_with_400(self, client, db_session):
        resp = client.post(
            "/api/v1/auth/accept-invite",
            json={"token": "not-a-valid-invite-token", "full_name": "Nobody", "password": NEW_PASSWORD},
        )
        assert resp.status_code == 400

    def test_weak_password_rejected_without_consuming_invite(self, client, db_session):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))

        invite_resp = client.post(
            "/api/v1/admin/users/invite",
            headers=headers,
            json={"email": "retry@bank.cm", "role": "user"},
        )
        raw_token = invite_resp.json()["invite_token"]

        weak = TestClient(app).post(
            "/api/v1/auth/accept-invite",
            json={"token": raw_token, "full_name": "Retry User", "password": "short"},
        )
        assert weak.status_code == 422
        weak_audit = db_session.scalar(
            select(AuditLog).where(
                AuditLog.action == "invite_accept_failed",
                AuditLog.detail["reason"].astext == "weak_password",
            )
        )
        assert weak_audit is not None

        # Invite can still be accepted with a strong password
        ok = TestClient(app).post(
            "/api/v1/auth/accept-invite",
            json={"token": raw_token, "full_name": "Retry User", "password": NEW_PASSWORD},
        )
        assert ok.status_code == 201
        cookies = ok.headers.get_list("set-cookie")
        session_cookie = next(c for c in cookies if c.startswith("session="))
        assert "HttpOnly" in session_cookie and "samesite=lax" in session_cookie.lower()

        activated = db_session.scalar(select(User).where(User.email == "retry@bank.cm"))
        assert activated.last_login_at is not None

    @pytest.mark.parametrize("bad_email", ["not-an-email", "a@b@bank.cm", "alice@.com", "alice@bank.", "a b@bank.cm"])
    def test_malformed_invite_email_returns_422(self, client, db_session, bad_email):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))

        resp = client.post(
            "/api/v1/admin/users/invite",
            headers=headers,
            json={"email": bad_email, "role": "user"},
        )
        assert resp.status_code == 422

    def test_accept_invite_is_rate_limited(self, client, db_session, monkeypatch):
        monkeypatch.setattr(auth_api, "invite_limiter", RateLimiter(limit=2, window_seconds=60))
        codes = [
            client.post(
                "/api/v1/auth/accept-invite",
                json={"token": "bad-token", "full_name": "Test", "password": NEW_PASSWORD},
            ).status_code
            for _ in range(3)
        ]
        assert codes == [400, 400, 429]

    def test_blank_full_name_rejected_on_accept_invite(self, client, db_session):
        resp = client.post(
            "/api/v1/auth/accept-invite",
            json={"token": "any-token", "full_name": "   ", "password": NEW_PASSWORD},
        )
        assert resp.status_code == 422

    def test_duplicate_pending_invite_rejected_until_revoked_or_expired(self, client, db_session):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))

        first = client.post(
            "/api/v1/admin/users/invite",
            headers=headers,
            json={"email": "pending@bank.cm", "role": "user"},
        )
        assert first.status_code == 201
        first_id = first.json()["id"]
        first_token = first.json()["invite_token"]

        # Second pending invite for the same email is rejected
        dup = client.post(
            "/api/v1/admin/users/invite",
            headers=headers,
            json={"email": "pending@bank.cm", "role": "admin"},
        )
        assert dup.status_code == 409

        # Listing pending invitations exposes the id without leaking token_hash
        listed = client.get("/api/v1/admin/invitations?status=pending")
        assert listed.status_code == 200
        assert listed.json()["total"] == 1
        assert listed.json()["items"][0]["id"] == first_id
        assert "token_hash" not in listed.json()["items"][0]

        # Revoking the first invite returns 204, invalidates it, and allows issuing a replacement
        rev = client.delete(f"/api/v1/admin/invitations/{first_id}", headers=headers)
        assert rev.status_code == 204

        # Revoking the same invitation a second time returns 410
        assert client.delete(f"/api/v1/admin/invitations/{first_id}", headers=headers).status_code == 410

        # Accepting the revoked token fails with 410
        assert (
            TestClient(app)
            .post(
                "/api/v1/auth/accept-invite",
                json={"token": first_token, "full_name": "Blocked User", "password": NEW_PASSWORD},
            )
            .status_code
            == 410
        )

        # Audit log recorded the revocation
        audit_row = db_session.scalar(select(AuditLog).where(AuditLog.action == "user_invitation_revoked"))
        assert audit_row is not None
        assert audit_row.target_id == str(first_id)

        # Issuing a new invite now succeeds
        second = client.post(
            "/api/v1/admin/users/invite",
            headers=headers,
            json={"email": "pending@bank.cm", "role": "admin"},
        )
        assert second.status_code == 201

    def test_revoke_invitation_requires_superadmin_and_returns_404_for_unknown(self, client, db_session):
        make_user(db_session, email="admin@bank.cm", role="admin")
        admin_headers = csrf(login(client, "admin@bank.cm"))
        assert client.get("/api/v1/admin/invitations").status_code == 403
        assert client.delete("/api/v1/admin/invitations/1", headers=admin_headers).status_code == 403

        super_client = TestClient(app)
        make_user(db_session, email="super@bank.cm", role="superadmin")
        super_headers = csrf(login(super_client, "super@bank.cm"))
        assert super_client.delete("/api/v1/admin/invitations/999999", headers=super_headers).status_code == 404

    def test_revoke_already_accepted_invitation_returns_409(self, client, db_session):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))
        inv = client.post(
            "/api/v1/admin/users/invite",
            headers=headers,
            json={"email": "accepted@bank.cm", "role": "user"},
        ).json()
        assert (
            TestClient(app)
            .post(
                "/api/v1/auth/accept-invite",
                json={"token": inv["invite_token"], "full_name": "Accepted User", "password": NEW_PASSWORD},
            )
            .status_code
            == 201
        )
        assert client.delete(f"/api/v1/admin/invitations/{inv['id']}", headers=headers).status_code == 409

    def test_invite_rejected_if_inviter_deactivated_or_demoted(self, client, db_session):
        inviter1 = make_user(db_session, email="super1@bank.cm", role="superadmin")
        inviter2 = make_user(db_session, email="super2@bank.cm", role="superadmin")

        c1 = TestClient(app)
        h1 = csrf(login(c1, "super1@bank.cm"))
        tok1 = c1.post(
            "/api/v1/admin/users/invite",
            headers=h1,
            json={"email": "orphan1@bank.cm", "role": "superadmin"},
        ).json()["invite_token"]

        c2 = TestClient(app)
        h2 = csrf(login(c2, "super2@bank.cm"))
        tok2 = c2.post(
            "/api/v1/admin/users/invite",
            headers=h2,
            json={"email": "orphan2@bank.cm", "role": "admin"},
        ).json()["invite_token"]

        # Deactivate inviter1 and demote inviter2
        inviter1.is_active = False
        inviter2.role = "admin"
        db_session.commit()

        assert (
            TestClient(app)
            .post(
                "/api/v1/auth/accept-invite",
                json={"token": tok1, "full_name": "Orphan One", "password": NEW_PASSWORD},
            )
            .status_code
            == 410
        )
        assert (
            TestClient(app)
            .post(
                "/api/v1/auth/accept-invite",
                json={"token": tok2, "full_name": "Orphan Two", "password": NEW_PASSWORD},
            )
            .status_code
            == 410
        )

        # Distinct audit reason "inviter_invalid" recorded
        invalid_audits = db_session.scalars(
            select(AuditLog).where(
                AuditLog.action == "invite_accept_failed",
                AuditLog.detail["reason"].astext == "inviter_invalid",
            )
        ).all()
        assert len(invalid_audits) == 2

        # Another active superadmin can re-invite orphan1 without being blocked by inviter1's dead invite
        make_user(db_session, email="super3@bank.cm", role="superadmin")
        c3 = TestClient(app)
        h3 = csrf(login(c3, "super3@bank.cm"))
        reinvite = c3.post(
            "/api/v1/admin/users/invite",
            headers=h3,
            json={"email": "orphan1@bank.cm", "role": "user"},
        )
        assert reinvite.status_code == 201

    def test_accept_invite_returns_409_if_user_created_before_acceptance(self, client, db_session):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))
        tok = client.post(
            "/api/v1/admin/users/invite",
            headers=headers,
            json={"email": "race@bank.cm", "role": "user"},
        ).json()["invite_token"]

        # Account created out-of-band before invite is accepted
        make_user(db_session, email="race@bank.cm", role="user")

        resp = TestClient(app).post(
            "/api/v1/auth/accept-invite",
            json={"token": tok, "full_name": "Race User", "password": NEW_PASSWORD},
        )
        assert resp.status_code == 409
        audit_row = db_session.scalar(select(AuditLog).where(AuditLog.action == "invite_accept_failed"))
        assert audit_row is not None
        assert audit_row.detail == {"reason": "user_already_exists"}

    def test_invite_expire_hours_bounds(self, client, db_session):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))

        assert (
            client.post(
                "/api/v1/admin/users/invite",
                headers=headers,
                json={"email": "min@bank.cm", "role": "user", "expire_hours": 1},
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/v1/admin/users/invite",
                headers=headers,
                json={"email": "max@bank.cm", "role": "user", "expire_hours": 168},
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/v1/admin/users/invite",
                headers=headers,
                json={"email": "zero@bank.cm", "role": "user", "expire_hours": 0},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/admin/users/invite",
                headers=headers,
                json={"email": "over@bank.cm", "role": "user", "expire_hours": 169},
            ).status_code
            == 422
        )


class TestSuperadminUserLifecycle:
    def test_list_users_omits_secrets_and_supports_filters(self, client, db_session):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        make_user(db_session, email="admin@bank.cm", role="admin")
        make_user(db_session, email="inactive@bank.cm", role="user", is_active=False)
        login(client, "super@bank.cm")

        resp = client.get("/api/v1/admin/users")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 3
        assert len(data["items"]) == 3
        for item in data["items"]:
            assert "password_hash" not in item
            assert "totp_secret_encrypted" not in item
            assert "totp_recovery_codes_hash" not in item
            assert "totp_enabled" in item

        only_admins = client.get("/api/v1/admin/users?role=admin").json()
        assert only_admins["total"] == 1
        assert only_admins["items"][0]["email"] == "admin@bank.cm"

        only_inactive = client.get("/api/v1/admin/users?is_active=false").json()
        assert only_inactive["total"] == 1
        assert only_inactive["items"][0]["email"] == "inactive@bank.cm"

    def test_update_role_and_unlock_user(self, client, db_session):
        superadmin = make_user(db_session, email="super@bank.cm", role="superadmin")
        target = make_user(
            db_session,
            email="locked@bank.cm",
            role="user",
            failed_login_count=5,
            locked_until=utcnow() + timedelta(minutes=15),
        )
        headers = csrf(login(client, "super@bank.cm"))

        resp = client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers=headers,
            json={"role": "admin", "unlock": True},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["role"] == "admin"
        assert body["failed_login_count"] == 0
        assert body["locked_until"] is None

        audit_row = db_session.scalar(select(AuditLog).where(AuditLog.action == "user_updated"))
        assert audit_row is not None
        assert audit_row.user_id == superadmin.id
        assert audit_row.target_id == str(target.id)

    def test_superadmin_cannot_deactivate_or_demote_self(self, client, db_session):
        superadmin = make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))

        assert (
            client.patch(
                f"/api/v1/admin/users/{superadmin.id}",
                headers=headers,
                json={"is_active": False},
            ).status_code
            == 400
        )
        assert (
            client.patch(
                f"/api/v1/admin/users/{superadmin.id}",
                headers=headers,
                json={"role": "admin"},
            ).status_code
            == 400
        )

    def test_deactivating_user_revokes_all_active_sessions_immediately_and_audits(self, client, db_session):
        superadmin = make_user(db_session, email="super@bank.cm", role="superadmin")
        target = make_user(db_session, email="alice@bank.cm", role="user")

        # Target logs in on two separate devices
        device1 = TestClient(app)
        device2 = TestClient(app)
        assert login(device1, "alice@bank.cm").status_code == 200
        assert login(device2, "alice@bank.cm").status_code == 200
        assert (
            len(db_session.scalars(select(UserSession).where(UserSession.user_id == target.id)).all()) == 2
        )

        headers = csrf(login(client, "super@bank.cm"))
        resp = client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers=headers,
            json={"is_active": False},
        )
        assert resp.status_code == 200
        assert resp.json()["is_active"] is False

        # All active sessions for target are deleted immediately
        assert db_session.scalars(select(UserSession).where(UserSession.user_id == target.id)).all() == []
        assert device1.get("/api/v1/auth/me").status_code == 401
        assert device2.get("/api/v1/auth/me").status_code == 401
        # Target cannot log back in
        assert login(TestClient(app), "alice@bank.cm").status_code == 401

        # Superadmin's own session is unaffected
        assert client.get("/api/v1/auth/me").status_code == 200

        # Audit log recorded the deactivation
        audit_row = db_session.scalar(
            select(AuditLog).where(
                AuditLog.target_id == str(target.id),
                AuditLog.action == "user_deactivated",
            )
        )
        assert audit_row is not None
        assert audit_row.user_id == superadmin.id
        assert audit_row.detail["revoked_sessions"] == 2

    def test_revoke_sessions_endpoint_clears_target_sessions_and_audits(self, client, db_session):
        superadmin = make_user(db_session, email="super@bank.cm", role="superadmin")
        target = make_user(db_session, email="alice@bank.cm", role="user")

        device1 = TestClient(app)
        device2 = TestClient(app)
        login(device1, "alice@bank.cm")
        login(device2, "alice@bank.cm")

        headers = csrf(login(client, "super@bank.cm"))
        resp = client.post(f"/api/v1/admin/users/{target.id}/revoke-sessions", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["revoked_count"] == 2

        assert device1.get("/api/v1/auth/me").status_code == 401
        assert device2.get("/api/v1/auth/me").status_code == 401
        assert client.get("/api/v1/auth/me").status_code == 200

        audit_row = db_session.scalar(select(AuditLog).where(AuditLog.action == "user_sessions_revoked"))
        assert audit_row is not None
        assert audit_row.user_id == superadmin.id
        assert audit_row.target_id == str(target.id)
        assert audit_row.detail["revoked_count"] == 2

    def test_unknown_user_returns_404(self, client, db_session):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        headers = csrf(login(client, "super@bank.cm"))

        assert client.patch("/api/v1/admin/users/999999", headers=headers, json={"is_active": False}).status_code == 404
        assert client.post("/api/v1/admin/users/999999/revoke-sessions", headers=headers).status_code == 404

    def test_reactivate_and_update_full_name_and_reject_blank_name(self, client, db_session):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        target = make_user(db_session, email="dormant@bank.cm", role="user", is_active=False)
        headers = csrf(login(client, "super@bank.cm"))

        # Blank full_name is rejected
        blank = client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers=headers,
            json={"full_name": "   "},
        )
        assert blank.status_code == 422

        # Reactivating and updating full_name succeeds
        ok = client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers=headers,
            json={"is_active": True, "full_name": "Jean Reactivated"},
        )
        assert ok.status_code == 200
        assert ok.json()["is_active"] is True
        assert ok.json()["full_name"] == "Jean Reactivated"
        assert login(TestClient(app), "dormant@bank.cm").status_code == 200

    def test_list_pending_invitations_excludes_deactivated_or_demoted_inviter(self, client, db_session):
        super1 = make_user(db_session, email="super1@bank.cm", role="superadmin")
        make_user(db_session, email="super2@bank.cm", role="superadmin")

        c1 = TestClient(app)
        h1 = csrf(login(c1, "super1@bank.cm"))
        inv = c1.post(
            "/api/v1/admin/users/invite",
            headers=h1,
            json={"email": "pending.user@bank.cm", "role": "user"},
        )
        assert inv.status_code == 201

        # Deactivate super1 -> their invitation is dead (410) and must not appear in ?status=pending
        super1.is_active = False
        db_session.commit()

        login(client, "super2@bank.cm")
        resp = client.get("/api/v1/admin/invitations?status=pending")
        assert resp.status_code == 200
        assert resp.json()["total"] == 0
        assert resp.json()["items"] == []

    def test_update_user_refreshes_stale_identity_map_under_for_update(self, client, db_session):
        make_user(db_session, email="super@bank.cm", role="superadmin")
        target = make_user(db_session, email="locked@bank.cm", role="user")
        headers = csrf(login(client, "super@bank.cm"))

        # Simulate concurrent login failure locking the row outside the identity map
        assert target.locked_until is None
        db_session.execute(
            text(
                "UPDATE users SET failed_login_count = 5, locked_until = now() + interval '15 minutes' "
                "WHERE id = :id"
            ),
            {"id": target.id},
        )
        assert target.locked_until is None  # stale in-memory state

        resp = client.patch(
            f"/api/v1/admin/users/{target.id}",
            headers=headers,
            json={"unlock": True},
        )
        assert resp.status_code == 200
        assert resp.json()["locked_until"] is None
        db_session.refresh(target)
        assert target.locked_until is None
        assert target.failed_login_count == 0
        audit_row = db_session.scalar(select(AuditLog).where(AuditLog.action == "user_updated"))
        assert audit_row is not None
        assert audit_row.detail.get("unlocked") is True
