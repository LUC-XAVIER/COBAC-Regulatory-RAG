import base64
import hashlib
import hmac
import secrets

import pyotp
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from app.db.models import User

TOTP_ISSUER = "COBAC Regulatory RAG"
RECOVERY_CODE_COUNT = 8
_HKDF_SALT = b"cobac-rag-totp-v1"
_HKDF_INFO = b"totp-secret-encryption"


class TotpNotSetupError(Exception):
    pass


class TotpAlreadyEnabledError(Exception):
    pass


class InvalidTotpCodeError(Exception):
    pass


def _fernet_for_secret(secret_key: str) -> Fernet:
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=_HKDF_SALT,
        info=_HKDF_INFO,
    )
    derived = hkdf.derive(secret_key.encode("utf-8"))
    return Fernet(base64.urlsafe_b64encode(derived))


def generate_totp_secret() -> str:
    return pyotp.random_base32()


def encrypt_totp_secret(secret: str, secret_key: str) -> str:
    token = _fernet_for_secret(secret_key).encrypt(secret.encode("utf-8"))
    return token.decode("ascii")


def decrypt_totp_secret(ciphertext: str, secret_key: str) -> str:
    try:
        raw = _fernet_for_secret(secret_key).decrypt(ciphertext.encode("ascii"))
    except (InvalidToken, ValueError, UnicodeEncodeError) as exc:
        raise ValueError("Invalid or corrupted TOTP secret.") from exc
    return raw.decode("utf-8")


def provisioning_uri(secret: str, email: str, issuer_name: str = TOTP_ISSUER) -> str:
    return pyotp.TOTP(secret).provisioning_uri(name=email, issuer_name=issuer_name)


def verify_totp_code(secret: str, code: str, valid_window: int = 1) -> bool:
    normalized = code.strip().replace(" ", "").replace("-", "")
    if not normalized.isdigit() or len(normalized) != 6:
        return False
    return bool(pyotp.TOTP(secret).verify(normalized, valid_window=valid_window))


def _normalize_recovery_code(code: str) -> str:
    return code.strip().replace("-", "").replace(" ", "").upper()


def _hash_recovery_code(code: str, secret_key: str) -> str:
    normalized = _normalize_recovery_code(code)
    payload = f"totp-recovery:{normalized}".encode()
    return hmac.new(secret_key.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def generate_recovery_codes(
    secret_key: str,
    count: int = RECOVERY_CODE_COUNT,
) -> tuple[list[str], list[str]]:
    plaintext: list[str] = []
    hashed: list[str] = []
    for _ in range(count):
        raw = secrets.token_hex(5).upper()
        formatted = f"{raw[:5]}-{raw[5:]}"
        plaintext.append(formatted)
        hashed.append(_hash_recovery_code(formatted, secret_key))
    return plaintext, hashed


def consume_recovery_code(
    stored_hashes: list[str] | None,
    code: str,
    secret_key: str,
) -> tuple[bool, list[str]]:
    if not stored_hashes or not code.strip():
        return False, list(stored_hashes or [])
    candidate = _hash_recovery_code(code, secret_key)
    matched_index: int | None = None
    for idx, stored in enumerate(stored_hashes):
        if hmac.compare_digest(stored, candidate) and matched_index is None:
            matched_index = idx
    if matched_index is None:
        return False, list(stored_hashes)
    remaining = [h for idx, h in enumerate(stored_hashes) if idx != matched_index]
    return True, remaining


def setup_totp(user: User, secret_key: str) -> tuple[str, str]:
    """Generate and store an encrypted pending TOTP secret. Caller commits."""
    if user.totp_enabled:
        raise TotpAlreadyEnabledError()
    secret = generate_totp_secret()
    user.totp_secret_encrypted = encrypt_totp_secret(secret, secret_key)
    user.totp_enabled = False
    user.totp_recovery_codes_hash = None
    return secret, provisioning_uri(secret, user.email)


def verify_and_enable_totp(user: User, code: str, secret_key: str) -> list[str]:
    """Verify the pending TOTP secret, enable 2FA, and issue single-use recovery codes. Caller commits."""
    if user.totp_enabled:
        raise TotpAlreadyEnabledError()
    if not user.totp_secret_encrypted:
        raise TotpNotSetupError()
    secret = decrypt_totp_secret(user.totp_secret_encrypted, secret_key)
    if not verify_totp_code(secret, code):
        raise InvalidTotpCodeError()
    plaintext_codes, hashed_codes = generate_recovery_codes(secret_key)
    user.totp_enabled = True
    user.totp_recovery_codes_hash = hashed_codes
    return plaintext_codes


def verify_login_2fa(
    user: User,
    secret_key: str,
    *,
    totp_code: str | None = None,
    recovery_code: str | None = None,
) -> tuple[bool, str]:
    """Verify either a TOTP code or a single-use recovery code for an enabled user. Caller commits."""
    if recovery_code is not None and recovery_code.strip():
        ok, remaining = consume_recovery_code(user.totp_recovery_codes_hash, recovery_code, secret_key)
        if ok:
            user.totp_recovery_codes_hash = remaining
            return True, "recovery"
        return False, "invalid"

    if totp_code is not None and totp_code.strip() and user.totp_secret_encrypted:
        secret = decrypt_totp_secret(user.totp_secret_encrypted, secret_key)
        if verify_totp_code(secret, totp_code):
            return True, "totp"
    return False, "invalid"
