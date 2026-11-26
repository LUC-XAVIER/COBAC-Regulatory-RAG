from types import SimpleNamespace
from unittest.mock import MagicMock

import openai

from app.api.auth_deps import get_current_user
from app.db.session import get_session
from app.dependencies import get_rag_service
from app.main import app
from app.schemas.ask import AskResponse, Citation


def fake_session(has_chunks: bool):
    session = MagicMock()
    session.scalar.return_value = 1 if has_chunks else None
    return session


def use(session, rag=None):
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1, role="user")
    if rag is not None:
        app.dependency_overrides[get_rag_service] = lambda: rag


class TestAskEndpoint:
    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_returns_422_when_nothing_is_indexed(self, client):
        use(fake_session(False), MagicMock())
        response = client.post("/api/v1/ask", json={"question": "What is COBAC?"})
        assert response.status_code == 422
        assert "No documents indexed" in response.json()["detail"]

    def test_returns_valid_response(self, client):
        rag = MagicMock()
        rag.answer.return_value = AskResponse(
            response="COBAC is the banking commission.",
            citations=[Citation(source="reg.pdf", page=1, snippet="COBAC est...")],
        )
        use(fake_session(True), rag)
        response = client.post("/api/v1/ask", json={"question": "What is COBAC?"})

        assert response.status_code == 200
        data = response.json()
        assert "COBAC" in data["response"]
        assert data["citations"][0]["source"] == "reg.pdf"

    def test_rejects_empty_body(self, client):
        use(fake_session(True), MagicMock())
        assert client.post("/api/v1/ask", json={}).status_code == 422

    def test_rejects_blank_question(self, client):
        use(fake_session(True), MagicMock())
        assert client.post("/api/v1/ask", json={"question": "   "}).status_code == 400

    def test_returns_502_when_the_language_model_fails(self, client):
        rag = MagicMock()
        rag.answer.side_effect = openai.OpenAIError("boom")
        use(fake_session(True), rag)
        assert client.post("/api/v1/ask", json={"question": "Question ?"}).status_code == 502