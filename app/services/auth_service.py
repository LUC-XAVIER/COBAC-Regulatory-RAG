from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from fastapi import Request
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import (
    MAX_PASSWORD_LENGTH,
    hash_password,
    hash_token,
    needs_rehash,
    new_token,
    password_problems,
    verify_dummy,
    verify_password,
)
from app.db.models import AuditLog, User, UserSession


def utcnow() -> datetime:
    return datetime.now(UTC)


def client_ip(request: Request | None) -> str | None:
    return request.client.host if request is not None and request.client else None


# ------------------------------------------------------------------- audit


def audit(
    session: Session,
    action: str,
    *,
    request: Request | None = None,
    user=None,
    user_id: int | None = None,
    target_type: str | None = None,
    target_id: str | None = None,
    detail: dict | None = None,
) -> None:
    """Queue one audit record. The caller commits."""
    if user is not None:
        user_id = user.id
    agent = request.headers.get("user-agent") if request is not None else None
    session.add(
        AuditLog(
            user_id=user_id,
            action=action,
            target_type=target_type,
            target_id=target_id[:255] if target_id else None,
            ip=client_ip(request),
            user_agent=agent[:255] if agent else None,
            detail=detail,
        )
    )


# ------------------------------------------------------------------- login


@dataclass
class AuthResult:
    user: User | None
    reason: str  # ok | unknown_user | bad_password | locked | locked_now | inactive | invalid_input
    user_id: int | None = None


def authenticate(session: Session, email: str, password: str) -> AuthResult:
    """Check credentials. Never tells the caller whether the account exists. Updates the
    failed-attempt counter and the lockout; the caller commits."""
    email = email.strip().lower()
    if not email or len(password) > MAX_PASSWORD_LENGTH:
        return AuthResult(None, "invalid_input")

    # the row is locked, so two simultaneous wrong guesses cannot both count as the same attempt
    user = session.scalar(select(User).where(User.email == email).with_for_update())
    if user is None:
        verify_dummy(password)
        return AuthResult(None, "unknown_user")

    known = {"user_id": user.id}
    now = utcnow()

    if user.locked_until is not None and user.locked_until > now:
        return AuthResult(None, "locked", **known)

    if not user.is_active:
        verify_dummy(password)
        return AuthResult(None, "inactive", **known)

    if not verify_password(user.password_hash, password):
        locked = record_failed_login_attempt(user, now)
        return AuthResult(None, "locked_now" if locked else "bad_password", **known)

    if needs_rehash(user.password_hash):  # upgrades old hashes when security settings get stronger
        user.password_hash = hash_password(password)

    if not user.totp_enabled:
        complete_login(user, now)
    return AuthResult(user, "ok", **known)


def record_failed_login_attempt(user: User, now: datetime | None = None) -> bool:
    """Increment failed login counter and apply lockout when threshold is reached."""
    now = utcnow() if now is None else now
    user.failed_login_count += 1
    if user.failed_login_count >= settings.MAX_LOGIN_ATTEMPTS:
        user.locked_until = now + timedelta(minutes=settings.LOCKOUT_MINUTES)
        user.failed_login_count = 0
        return True
    return False


def complete_login(user: User, now: datetime | None = None) -> None:
    """Finalize login state once all authentication factors succeed."""
    now = utcnow() if now is None else now
    user.failed_login_count = 0
    user.locked_until = None
    user.last_login_at = now


# ---------------------------------------------------------------- sessions


def purge_expired_sessions(session: Session) -> None:
    now = utcnow()
    idle_limit = now - timedelta(minutes=settings.SESSION_IDLE_MINUTES)
    session.execute(
        delete(UserSession).where((UserSession.expires_at <= now) | (UserSession.last_seen_at < idle_limit))
    )


def create_session(session: Session, user: User, request: Request | None = None) -> str:
    """Returns the raw token for the cookie. Only its hash is stored."""
    purge_expired_sessions(session)
    token = new_token()
    now = utcnow()
    agent = request.headers.get("user-agent") if request is not None else None
    session.add(
        UserSession(
            user_id=user.id,
            token_hash=hash_token(token),
            last_seen_at=now,
            expires_at=now + timedelta(hours=settings.SESSION_MAX_HOURS),
            ip=client_ip(request),
            user_agent=agent[:255] if agent else None,
        )
    )
    return token


def get_user_for_token(session: Session, token: str) -> User | None:
    row = session.scalar(select(UserSession).where(UserSession.token_hash == hash_token(token)))
    if row is None:
        return None
    now = utcnow()
    idle_limit = now - timedelta(minutes=settings.SESSION_IDLE_MINUTES)
    if row.expires_at <= now or row.last_seen_at < idle_limit:
        session.delete(row)
        session.commit()
        return None
    user = row.user
    if not user.is_active:
        return None
    if now - row.last_seen_at > timedelta(seconds=60):  # avoid a database write on every request
        row.last_seen_at = now
        session.commit()
    return user


def delete_session(session: Session, token: str) -> None:
    session.execute(delete(UserSession).where(UserSession.token_hash == hash_token(token)))


def revoke_user_sessions(session: Session, user_id: int) -> int:
    """Delete all active sessions for a user immediately. Returns number of revoked sessions."""
    result = session.execute(delete(UserSession).where(UserSession.user_id == user_id))
    return int(result.rowcount or 0)


def revoke_other_sessions(session: Session, user_id: int, keep_token: str) -> int:
    """Delete all active sessions for a user except the current one. Returns number of revoked sessions."""
    result = session.execute(
        delete(UserSession).where(UserSession.user_id == user_id, UserSession.token_hash != hash_token(keep_token))
    )
    return int(result.rowcount or 0)


# --------------------------------------------------------- password change


class WrongPassword(Exception):
    pass


class WeakPassword(Exception):
    def __init__(self, problems: list[str]):
        self.problems = problems


def change_password(session: Session, user: User, current: str, new: str, keep_token: str) -> None:
    """Changes the password and logs out every other device. The caller commits."""
    if not verify_password(user.password_hash, current):
        raise WrongPassword()
    problems = password_problems(new, user.email)
    if problems:
        raise WeakPassword(problems)
    user.password_hash = hash_password(new)
    user.password_changed_at = utcnow()
    revoke_other_sessions(session, user.id, keep_token)