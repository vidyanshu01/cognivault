"""Database engine, session management, and pgvector health helpers."""

from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import get_settings

settings = get_settings()

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy database session and close it cleanly."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Ensure pgvector extension and ORM tables exist."""
    from backend.db.models import Base

    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw "
                    "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )
    except Exception:
        # Fallback cleanly if HNSW is unavailable; exact cosine scan still works.
        pass


def check_database_health() -> dict[str, object]:
    """Verify PostgreSQL connectivity and whether pgvector is installed."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            ext_row = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).first()
            return {
                "connected": True,
                "pgvector_enabled": ext_row is not None,
                "pgvector_version": ext_row[0] if ext_row else None,
            }
    except Exception as exc:
        return {
            "connected": False,
            "pgvector_enabled": False,
            "pgvector_version": None,
            "error": str(exc),
        }
