from types import SimpleNamespace
from unittest.mock import MagicMock

import openai
import pytest

from app.api.auth_deps import get_current_user
from app.db.models import AuditLog
from app.db.session import get_session
from app.dependencies import get_rag_service
from app.main import app
from app.schemas.ask import AskResponse, Citation


def fake_session(has_chunks: bool):
    session = MagicMock()
    session.scalar.return_value = 1 if has_chunks else None
    return session


def use(session, rag=None, role: str = "user", user_id: int = 1):
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=user_id, role=role)
    if rag is not None:
        app.dependency_overrides[get_rag_service] = lambda: rag


class TestAskEndpoint:
    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_requires_authentication(self, client):
        app.dependency_overrides[get_session] = lambda: fake_session(True)
        response = client.post("/api/v1/ask", json={"question": "What is COBAC?"})
        assert response.status_code == 401

    def test_returns_422_when_nothing_is_indexed(self, client):
        use(fake_session(False), MagicMock())
        response = client.post("/api/v1/ask", json={"question": "What is COBAC?"})
        assert response.status_code == 422
        assert "No documents indexed" in response.json()["detail"]

    @pytest.mark.parametrize("role", ["user", "admin", "superadmin"])
    def test_returns_valid_response_for_all_authenticated_roles(self, client, role):
        rag = MagicMock()
        rag.answer.return_value = AskResponse(
            response="COBAC is the banking commission.",
            citations=[Citation(source="reg.pdf", page=1, snippet="COBAC est...")],
        )
        session = fake_session(True)
        use(session, rag, role=role, user_id=42)
        response = client.post("/api/v1/ask", json={"question": "What is COBAC?"})

        assert response.status_code == 200
        data = response.json()
        assert "COBAC" in data["response"]
        assert data["citations"][0]["source"] == "reg.pdf"

    def test_records_audit_log_entry_on_ask(self, client):
        rag = MagicMock()
        rag.answer.return_value = AskResponse(
            response="COBAC is the banking commission.",
            citations=[Citation(source="reg.pdf", page=1, snippet="COBAC est...")],
        )
        session = fake_session(True)
        use(session, rag, role="user", user_id=7)
        response = client.post("/api/v1/ask", json={"question": "What is COBAC?"})

        assert response.status_code == 200
        added_rows = [call.args[0] for call in session.add.call_args_list]
        audit_rows = [row for row in added_rows if isinstance(row, AuditLog)]
        assert len(audit_rows) == 1
        assert audit_rows[0].action == "ask_query"
        assert audit_rows[0].user_id == 7
        assert audit_rows[0].detail == {"citation_count": 1}
        assert session.commit.called

    def test_rejects_empty_body(self, client):
        use(fake_session(True), MagicMock())
        assert client.post("/api/v1/ask", json={}).status_code == 422

    def test_rejects_blank_question(self, client):
        use(fake_session(True), MagicMock())
        assert client.post("/api/v1/ask", json={"question": "   "}).status_code == 400

    def test_returns_502_when_the_language_model_fails(self, client):
        rag = MagicMock()
        rag.answer.side_effect = openai.OpenAIError("boom")
        session = fake_session(True)
        use(session, rag, role="user", user_id=9)
        assert client.post("/api/v1/ask", json={"question": "Question ?"}).status_code == 502

        added_rows = [call.args[0] for call in session.add.call_args_list]
        audit_rows = [row for row in added_rows if isinstance(row, AuditLog)]
        assert len(audit_rows) == 1
        assert audit_rows[0].action == "ask_failed"
        assert audit_rows[0].user_id == 9
        assert audit_rows[0].detail == {"reason": "llm_unavailable"}
        assert session.commit.called