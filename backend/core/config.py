"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized settings for backend, database, and LLM integration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="Cognivault – Enterprise Knowledge Assistant")
    brand_name: str = Field(default="Cognivault AI")
    brand_tagline: str = Field(default="Turn Documents into Intelligence.")
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    # Server
    backend_host: str = Field(default="0.0.0.0")
    backend_port: int = Field(default=8000)

    # LLM (Gemini OpenAI-compatible API by default)
    llm_api_key: str = Field(default="")
    llm_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    llm_model: str = Field(default="gemini-2.5-flash")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=2048, ge=1)
    llm_max_input_tokens: int = Field(default=12000, ge=256)

    # Document Intelligence & Embeddings (Phase 3)
    embedding_model: str = Field(default="BAAI/bge-base-en-v1.5")
    embedding_dimension: int = Field(default=768, ge=1)
    chunk_size: int = Field(default=800, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)

    # RAG Retrieval (Phase 4)
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_min_similarity: float = Field(default=0.2, ge=0.0, le=1.0)

    # Database
    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/knowledge_assistant"
    )

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_database_url(cls, value: str) -> str:
        """Ensure cloud postgres:// or postgresql:// URLs use psycopg v3 driver."""
        if not isinstance(value, str):
            return value
        url = value.strip()
        if url.startswith("postgres://"):
            return "postgresql+psycopg://" + url[len("postgres://") :]
        if url.startswith("postgresql://"):
            return "postgresql+psycopg://" + url[len("postgresql://") :]
        return url

    @property
    def is_llm_configured(self) -> bool:
        """Return True when a non-placeholder API key is present."""
        return bool(
            self.llm_api_key
            and self.llm_api_key.strip()
            and self.llm_api_key != "your_gemini_api_key_here"
        )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
