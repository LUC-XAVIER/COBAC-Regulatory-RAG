import sys
from unittest.mock import MagicMock

# Stubs must be set before anything from "app" is imported
sys.modules.setdefault("sentence_transformers", MagicMock())

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.api.v1 import ask as ask_api
from app.api.v1 import auth as auth_api
from app.api.v1 import ingest as ingest_api
from app.core.config import settings
from app.db.models import Base
from app.main import app


@pytest.fixture(autouse=True)
def _reset_rate_limiters():
    auth_api.login_limiter.reset()
    auth_api.invite_limiter.reset()
    auth_api.totp_verify_limiter.reset()
    ask_api.ask_limiter.reset()
    ingest_api.ingest_limiter.reset()
    yield
    auth_api.login_limiter.reset()
    auth_api.invite_limiter.reset()
    auth_api.totp_verify_limiter.reset()
    ask_api.ask_limiter.reset()
    ingest_api.ingest_limiter.reset()


@pytest.fixture(autouse=True)
def _guard_background_session_factory(monkeypatch):
    """Prevent background workers from ever opening a live DB session during tests."""
    import app.db.session as db_session_mod
    import app.services.ingest_job_service as ingest_job_mod

    def _blocked_engine():
        raise RuntimeError(
            "Background job attempted to open a live DB session in tests; "
            "override get_session_factory or pass session_factory explicitly."
        )

    monkeypatch.setattr(ingest_job_mod, "get_engine", _blocked_engine)
    monkeypatch.setattr(db_session_mod, "get_engine", _blocked_engine)


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture(scope="session")
def test_engine():
    """A separate '<database>_test' database, so tests never touch your real data."""
    if not settings.DATABASE_URL:
        pytest.skip("DATABASE_URL is not set")
    url = make_url(settings.DATABASE_URL)
    test_db = f"{url.database}_test"
    try:
        admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
        with admin.connect() as conn:
            exists = conn.scalar(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": test_db})
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{test_db}"'))
        admin.dispose()
    except OperationalError:
        pytest.skip("PostgreSQL is not reachable (run: docker compose up -d)")

    engine = create_engine(url.set(database=test_db))
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(test_engine):
    """A session whose changes are rolled back at the end of each test."""
    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()