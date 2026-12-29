"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.chat import router as chat_router
from backend.api.documents import router as documents_router
from backend.api.health import router as health_router
from backend.api.llm import router as llm_router
from backend.api.rag import router as rag_router
from backend.core.config import get_settings
from backend.db.session import init_db

logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize database schema and pgvector extension on application startup."""
    try:
        init_db()
    except Exception as exc:
        logger.warning("Database initialization skipped/failed at startup: %s", exc)
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.4.0",
    description=f"{settings.brand_name} – {settings.brand_tagline} (Phase 4 - RAG Implementation)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(chat_router)
app.include_router(llm_router)
app.include_router(documents_router)
app.include_router(rag_router)


@app.get("/")
def root() -> dict[str, str]:
    """Return basic service metadata."""
    return {
        "service": settings.app_name,
        "brand": settings.brand_name,
        "tagline": settings.brand_tagline,
        "phase": "Phase 4 - RAG Implementation",
        "docs": "/docs",
    }
