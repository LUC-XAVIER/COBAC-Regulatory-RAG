from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.services.chunking import Chunk
from app.services.embedding import EmbeddingModel


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float  # cosine similarity between the question and the chunk (same meaning as before)


# Hybrid search: the best chunks by vector similarity and the best by French keyword match are
# merged with Reciprocal Rank Fusion (each list contributes 1 / (60 + rank)). The returned score
# stays the cosine similarity, so MIN_SCORE and the eval script keep their meaning.
HYBRID_SQL = text(
    """
    WITH q AS (
        SELECT CAST(:qvec AS vector) AS v,
               replace(plainto_tsquery('french', :q)::text, '&', '|')::tsquery AS tsq
    ), vec AS (
        SELECT c.id, row_number() OVER (ORDER BY c.embedding <=> q.v) AS rnk
        FROM chunks c JOIN documents d ON d.id = c.document_id, q
        WHERE d.status <> 'abrogated'
        ORDER BY c.embedding <=> q.v
        LIMIT :n
    ), kw AS (
        SELECT c.id, row_number() OVER (ORDER BY ts_rank(c.fts, q.tsq) DESC) AS rnk
        FROM chunks c JOIN documents d ON d.id = c.document_id, q
        WHERE d.status <> 'abrogated' AND c.fts @@ q.tsq
        ORDER BY ts_rank(c.fts, q.tsq) DESC
        LIMIT :n
    ), fused AS (
        SELECT COALESCE(vec.id, kw.id) AS id,
               COALESCE(1.0 / (60 + vec.rnk), 0) + COALESCE(1.0 / (60 + kw.rnk), 0) AS rrf
        FROM vec FULL OUTER JOIN kw ON vec.id = kw.id
    )
    SELECT c.text, c.heading, c.page, c.page_end, d.filename, d.title,
           1 - (c.embedding <=> q.v) AS score
    FROM fused f
    JOIN chunks c ON c.id = f.id
    JOIN documents d ON d.id = c.document_id, q
    ORDER BY f.rrf DESC, c.id
    LIMIT :k
    """
)


class Retriever:
    def __init__(self, session: Session, embedding_model: EmbeddingModel, candidates: int = 20):
        self.session = session
        self.embedding_model = embedding_model
        self.candidates = candidates

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        vector = self.embedding_model.embed_query(query)[0]
        qvec = "[" + ",".join(f"{float(x):.6f}" for x in vector) + "]"
        rows = self.session.execute(
            HYBRID_SQL, {"qvec": qvec, "q": query, "n": max(self.candidates, k * 4), "k": k}
        ).all()
        return [
            RetrievedChunk(
                chunk=Chunk(
                    text=r.text,
                    source=r.filename,
                    page=r.page,
                    page_end=r.page_end,
                    heading=r.heading,
                    doc_title=r.title,
                ),
                score=float(r.score),
            )
            for r in rows
        ]