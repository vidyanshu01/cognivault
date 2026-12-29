"""Lightweight ONNX Hugging Face embedding service via FastEmbed."""

from functools import lru_cache

from fastembed import TextEmbedding
import numpy as np

from backend.core.config import get_settings


@lru_cache(maxsize=1)
def get_embedding_model() -> TextEmbedding:
    """Load and cache the configured Hugging Face model using ONNX Runtime."""
    cfg = get_settings()
    return TextEmbedding(model_name=cfg.embedding_model)


def _normalize(vector: np.ndarray) -> list[float]:
    """Ensure L2-normalized float list for cosine similarity search."""
    norm = float(np.linalg.norm(vector))
    if norm > 0.0:
        vector = vector / norm
    return vector.astype(float).tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate normalized dense vector embeddings for a batch of strings."""
    if not texts:
        return []
    model = get_embedding_model()
    return [_normalize(np.asarray(vec)) for vec in model.embed(texts)]


def embed_query(query: str) -> list[float]:
    """Generate a normalized embedding vector for a search query."""
    if not query.strip():
        return []
    model = get_embedding_model()
    vectors = list(model.query_embed(query))
    return _normalize(np.asarray(vectors[0])) if vectors else []
