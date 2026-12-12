import hashlib
import hmac

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.security import (
    audit_hmac,
    csrf_token_for,
    hash_password,
    hash_token,
    new_token,
    password_problems,
    verify_password,
)
from app.services.rate_limit import RateLimiter


class TestPasswords:
    def test_hash_and_verify(self):
        stored = hash_password("correct horse battery staple")
        assert stored.startswith("$argon2id$")
        assert verify_password(stored, "correct horse battery staple")
        assert not verify_password(stored, "wrong password entirely")

    def test_same_password_gives_different_hashes(self):
        assert hash_password("correct horse battery staple") != hash_password("correct horse battery staple")

    def test_garbage_hash_is_rejected_not_crashed(self):
        assert not verify_password("not-a-hash", "whatever")

    def test_problems(self):
        assert password_problems("correct horse battery staple") == []
        assert any("at least" in p for p in password_problems("short"))
        assert any("repeated" in p for p in password_problems("aaaaaaaaaaaaaaaa"))
        assert any("common" in p for p in password_problems("123456789012"))
        assert any("email" in p for p in password_problems("alice.martin-2025!", "alice.martin@bank.cm"))
        assert any("at most" in p for p in password_problems("x" * 200))


class TestTokens:
    def test_tokens_are_random_and_hash_is_stable(self):
        assert new_token() != new_token()
        assert hash_token("abc") == hash_token("abc")
        assert len(hash_token("abc")) == 64

    def test_csrf_token_depends_on_session_and_secret(self):
        a = csrf_token_for("session-1", "secret")
        assert a == csrf_token_for("session-1", "secret")
        assert a != csrf_token_for("session-2", "secret")
        assert a != csrf_token_for("session-1", "other-secret")

    def test_audit_hmac_is_deterministic_and_key_dependent(self):
        key = "a" * 32
        question = "Quelle est la durée maximale ?"
        expected = hmac.new(key.encode(), question.encode("utf-8"), hashlib.sha256).hexdigest()
        digest = audit_hmac(question, key)
        assert digest == expected
        assert len(digest) == 64
        assert digest != audit_hmac(question, "b" * 32)
        assert digest != audit_hmac("autre question", key)

    def test_settings_rejects_reusing_secret_key_for_audit_hmac_key(self):
        same_key = "x" * 32
        with pytest.raises(ValidationError, match="AUDIT_HMAC_KEY"):
            Settings(
                _env_file=None,
                EMBEDDING_DIM=384,
                EMBEDDING_MODEL="intfloat/multilingual-e5-small",
                MAX_CHARS=1800,
                OVERLAP_CHARS=200,
                NVIDIA_API_KEY="test-key",
                NVIDIA_BASE_URL="https://example.invalid/v1",
                NVIDIA_MODEL="test-model",
                SECRET_KEY=same_key,
                AUDIT_HMAC_KEY=same_key,
            )

    def test_settings_handles_non_ascii_keys_without_type_error(self):
        base = {
            "_env_file": None,
            "EMBEDDING_DIM": 384,
            "EMBEDDING_MODEL": "intfloat/multilingual-e5-small",
            "MAX_CHARS": 1800,
            "OVERLAP_CHARS": 200,
            "NVIDIA_API_KEY": "test-key",
            "NVIDIA_BASE_URL": "https://example.invalid/v1",
            "NVIDIA_MODEL": "test-model",
        }
        with pytest.raises(ValidationError, match="AUDIT_HMAC_KEY"):
            Settings(**base, SECRET_KEY="é" * 32, AUDIT_HMAC_KEY="é" * 32)
        cfg = Settings(**base, SECRET_KEY="é" * 32, AUDIT_HMAC_KEY="à" * 32)
        assert cfg.SECRET_KEY != cfg.AUDIT_HMAC_KEY


class TestRateLimiter:
    def test_blocks_after_limit_and_recovers(self):
        limiter = RateLimiter(limit=2, window_seconds=60)
        assert limiter.allow("ip", now=0)
        assert limiter.allow("ip", now=1)
        assert not limiter.allow("ip", now=2)
        assert limiter.allow("ip", now=61)  # the first hit has left the window

    def test_keys_are_independent(self):
        limiter = RateLimiter(limit=1, window_seconds=60)
        assert limiter.allow("a", now=0)
        assert limiter.allow("b", now=0)
        assert not limiter.allow("a", now=1)
