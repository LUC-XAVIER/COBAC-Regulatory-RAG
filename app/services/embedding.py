import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import settings


class EmbeddingModel:
    def __init__(self, model_name: str = settings.EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)

    def embed_passages(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        effective_batch = batch_size if batch_size is not None else settings.EMBEDDING_BATCH_SIZE
        prefixed = [f"passage: {t}" for t in texts]
        return self.model.encode(prefixed, batch_size=effective_batch, normalize_embeddings=True)

    def embed_query(self, query: str) -> np.ndarray:
        prefixed = [f"query: {query}"]
        return self.model.encode(prefixed, normalize_embeddings=True)
