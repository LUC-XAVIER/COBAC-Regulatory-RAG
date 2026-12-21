from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import hash_password, hash_token, new_token, password_problems
from app.db.models import ROLE_ADMIN, ROLE_SUPERADMIN, ROLE_USER, User, UserInvitation
from app.services.auth_service import WeakPassword, utcnow

VALID_ROLES = {ROLE_USER, ROLE_ADMIN, ROLE_SUPERADMIN}


class InvalidEmailError(Exception):
    pass


class InvalidRoleError(Exception):
    pass


class UserAlreadyExistsError(Exception):
    pass


class PendingInviteExistsError(Exception):
    pass


class InviteNotFoundError(Exception):
    pass


class InvalidInviteError(Exception):
    pass


class InviteExpiredError(Exception):
    pass


class InviteAlreadyUsedError(Exception):
    pass


class InviteRevokedError(Exception):
    pass


class InviterInvalidError(Exception):
    pass


def normalize_email(email: str) -> str:
    cleaned = email.strip().lower()
    if not cleaned or cleaned.count("@") != 1 or any(c.isspace() for c in cleaned):
        raise InvalidEmailError("A valid email address is required.")
    local, _, domain = cleaned.partition("@")
    domain_labels = domain.split(".")
    if not local or not domain or len(domain_labels) < 2 or any(not label for label in domain_labels):
        raise InvalidEmailError("A valid email address is required.")
    return cleaned


def create_invitation(
    session: Session,
    email: str,
    role: str,
    invited_by: User,
    expire_hours: int | None = None,
) -> tuple[UserInvitation, str]:
    """Create a single-use user invitation. Returns (invitation, raw_token).

    Only the SHA-256 hash of raw_token is persisted. The caller commits.
    """
    normalized = normalize_email(email)
    if role not in VALID_ROLES:
        raise InvalidRoleError(f"Unsupported role: {role}")

    existing = session.scalar(select(User).where(User.email == normalized))
    if existing is not None:
        raise UserAlreadyExistsError("A user with this email already exists.")

    now = utcnow()
    pending = session.scalar(
        select(UserInvitation)
        .join(User, UserInvitation.invited_by == User.id)
        .where(
            UserInvitation.email == normalized,
            UserInvitation.accepted_at.is_(None),
            UserInvitation.revoked_at.is_(None),
            UserInvitation.expires_at > now,
            User.is_active.is_(True),
            User.role == ROLE_SUPERADMIN,
        )
    )
    if pending is not None:
        raise PendingInviteExistsError("An active invitation already exists for this email.")

    raw_token = new_token()
    ttl_hours = expire_hours if expire_hours is not None else settings.INVITE_EXPIRE_HOURS
    invite = UserInvitation(
        email=normalized,
        role=role,
        token_hash=hash_token(raw_token),
        expires_at=now + timedelta(hours=ttl_hours),
        invited_by=invited_by.id,
    )
    session.add(invite)
    session.flush()
    return invite, raw_token


def revoke_invitation(session: Session, invitation_id: int) -> UserInvitation:
    """Revoke a pending invitation so its token can no longer be accepted. The caller commits."""
    invite = session.scalar(
        select(UserInvitation).where(UserInvitation.id == invitation_id).with_for_update()
    )
    if invite is None:
        raise InviteNotFoundError("Invitation not found.")
    if invite.accepted_at is not None:
        raise InviteAlreadyUsedError("This invitation has already been accepted.")
    if invite.revoked_at is not None:
        raise InviteRevokedError("This invitation has already been revoked.")
    invite.revoked_at = utcnow()
    session.flush()
    return invite


def accept_invitation(
    session: Session,
    raw_token: str,
    full_name: str,
    password: str,
) -> User:
    """Validate a single-use invite token and create the corresponding user account.

    Locks the invitation row so concurrent accept requests cannot consume it twice.
    The caller commits.
    """
    cleaned_token = raw_token.strip()
    if not cleaned_token:
        raise InvalidInviteError("Invalid invitation token.")

    invite = session.scalar(
        select(UserInvitation)
        .where(UserInvitation.token_hash == hash_token(cleaned_token))
        .with_for_update()
    )
    if invite is None:
        raise InvalidInviteError("Invalid invitation token.")

    if invite.accepted_at is not None:
        raise InviteAlreadyUsedError("This invitation has already been used.")

    if invite.revoked_at is not None:
        raise InviteRevokedError("This invitation has been revoked.")

    now = utcnow()
    if invite.expires_at <= now:
        raise InviteExpiredError("This invitation has expired.")

    inviter = session.get(User, invite.invited_by) if invite.invited_by is not None else None
    if inviter is None or not inviter.is_active or inviter.role != ROLE_SUPERADMIN:
        raise InviterInvalidError("This invitation is no longer valid.")

    existing = session.scalar(select(User).where(User.email == invite.email))
    if existing is not None:
        raise UserAlreadyExistsError("A user with this email already exists.")

    problems = password_problems(password, invite.email)
    if problems:
        raise WeakPassword(problems)

    user = User(
        email=invite.email,
        full_name=full_name.strip(),
        password_hash=hash_password(password),
        role=invite.role,
        is_active=True,
        last_login_at=now,
    )
    try:
        with session.begin_nested():
            session.add(user)
            invite.accepted_at = now
            session.flush()
    except IntegrityError as exc:
        raise UserAlreadyExistsError("A user with this email already exists.") from exc
    return user
