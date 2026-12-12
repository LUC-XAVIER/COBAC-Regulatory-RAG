import hashlib
import hmac
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 128  # also stops people from sending huge strings to the hasher

_COMMON_PASSWORDS = {
    "passwordpassword", "password1234", "123456789012", "1234567890123", "motdepasse123",
    "motdepasse1234", "azertyuiop123", "azertyuiopqs", "qwertyuiop12", "administrator",
    "changeme1234", "welcome12345", "iloveyou1234", "letmein12345",
}

_hasher = PasswordHasher()  # Argon2id with the library's recommended settings
_DUMMY_HASH = _hasher.hash("this-is-not-a-real-password")


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def verify_dummy(password: str) -> None:
    """Spend the same time as a real check, so a missing account cannot be told apart by timing."""
    verify_password(_DUMMY_HASH, password)


def needs_rehash(password_hash: str) -> bool:
    return _hasher.check_needs_rehash(password_hash)


def password_problems(password: str, email: str = "") -> list[str]:
    problems = []
    if len(password) < MIN_PASSWORD_LENGTH:
        problems.append(f"must be at least {MIN_PASSWORD_LENGTH} characters long")
    if len(password) > MAX_PASSWORD_LENGTH:
        problems.append(f"must be at most {MAX_PASSWORD_LENGTH} characters long")
    if len(set(password)) < 5:
        problems.append("must not be made of a few repeated characters")
    lowered = password.lower()
    if lowered in _COMMON_PASSWORDS:
        problems.append("is too common")
    local_part = email.split("@")[0].lower() if email else ""
    if local_part and len(local_part) >= 4 and local_part in lowered:
        problems.append("must not contain your email address")
    return problems


def new_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def csrf_token_for(session_token: str, secret: str) -> str:
    """A value tied to one login. An attacker's page cannot compute it without the secret."""
    return hmac.new(secret.encode(), session_token.encode(), hashlib.sha256).hexdigest()


def audit_hmac(value: str, key: str) -> str:
    """Keyed SHA-256 digest for audit traceability without storing raw sensitive text."""
    return hmac.new(key.encode(), value.encode("utf-8"), hashlib.sha256).hexdigest()
