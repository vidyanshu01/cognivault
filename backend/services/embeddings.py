"""Hugging Face sentence-transformer embedding service."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from backend.core.config import get_settings


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the configured Hugging Face SentenceTransformer model."""
    cfg = get_settings()
    return SentenceTransformer(cfg.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate normalized dense vector embeddings for a batch of strings."""
    if not texts:
        return []
    model = get_embedding_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [vec.tolist() for vec in vectors]


def embed_query(query: str) -> list[float]:
    """Generate a normalized embedding vector for a search query."""
    vectors = embed_texts([query])
    return vectors[0] if vectors else []
