import numpy as np

from app.db.models import Chunk as ChunkRow
from app.db.models import Document
from app.services.chunking import Chunk
from app.services.retriever import RetrievedChunk, Retriever

DIM = 384


def basis(i: int) -> list[float]:
    v = np.zeros(DIM, dtype="float32")
    v[i] = 1.0
    return v.tolist()


class FakeEmbedding:
    """Returns a fixed query vector, shape (1, DIM) like the real model."""

    def __init__(self, vector: list[float]):
        self.vector = np.array([vector], dtype="float32")

    def embed_query(self, query: str):
        return self.vector


def add_document(session, texts, vectors, status="in_force", sha="a" * 64, filename="reg.pdf"):
    doc = Document(filename=filename, title="Reg", sha256=sha, storage_key=f"documents/{sha}.pdf", status=status)
    session.add(doc)
    session.flush()
    for i, (t, v) in enumerate(zip(texts, vectors)):
        session.add(ChunkRow(document_id=doc.id, position=i, text=t, page=i + 1, embedding=v))
    session.flush()
    return doc


class TestRetriever:
    def test_closest_vector_comes_first_with_cosine_score(self, db_session):
        add_document(db_session, ["alpha", "beta", "gamma"], [basis(0), basis(1), basis(2)])
        results = Retriever(db_session, FakeEmbedding(basis(1))).retrieve("anything", k=3)

        assert all(isinstance(r, RetrievedChunk) for r in results)
        assert isinstance(results[0].chunk, Chunk)
        assert results[0].chunk.text == "beta"
        assert abs(results[0].score - 1.0) < 1e-4

    def test_returns_correct_chunk_data(self, db_session):
        add_document(db_session, ["Article 5 Sanctions"], [basis(0)], filename="cobac.pdf")
        results = Retriever(db_session, FakeEmbedding(basis(0))).retrieve("sanctions", k=1)

        assert len(results) == 1
        assert results[0].chunk.source == "cobac.pdf"
        assert results[0].chunk.page == 1
        assert results[0].score > 0

    def test_keyword_match_surfaces_chunk_that_vectors_miss(self, db_session):
        texts = [
            "Article 12 Le règlement entre en vigueur en avril.",
            "Article 13 Notification aux autorités monétaires.",
            "Article 4 La durée du mandat du liquidateur est de six mois.",  # stored last on purpose
        ]
        add_document(db_session, texts, [basis(0), basis(1), basis(2)])
        # the question vector is unrelated to every chunk (all vector scores tie, so the vector
        # side would favour the first stored chunk); only the word "liquidateur" matches Article 4
        results = Retriever(db_session, FakeEmbedding(basis(10))).retrieve("liquidateur", k=3)

        assert results[0].chunk.text.startswith("Article 4")

    def test_respects_k(self, db_session):
        texts = [f"Article {i}" for i in range(10)]
        add_document(db_session, texts, [basis(i) for i in range(10)])
        results = Retriever(db_session, FakeEmbedding(basis(0))).retrieve("article", k=3)
        assert len(results) == 3

    def test_abrogated_documents_are_excluded(self, db_session):
        add_document(db_session, ["old text"], [basis(0)], status="abrogated")
        assert Retriever(db_session, FakeEmbedding(basis(0))).retrieve("old text", k=5) == []

    def test_empty_database_returns_nothing(self, db_session):
        assert Retriever(db_session, FakeEmbedding(basis(0))).retrieve("anything", k=5) == []

    def test_question_with_only_stop_words_does_not_crash(self, db_session):
        add_document(db_session, ["alpha"], [basis(0)])
        results = Retriever(db_session, FakeEmbedding(basis(0))).retrieve("le la de ?", k=5)
        assert len(results) == 1