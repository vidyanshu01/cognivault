"""FastAPI application entrypoint with hardened middleware and error handlers."""

from contextlib import asynccontextmanager
import logging
import time
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from backend.api.assistant import router as assistant_router
from backend.api.chat import router as chat_router
from backend.api.conversations import router as conversations_router
from backend.api.documents import router as documents_router
from backend.api.evaluation import router as evaluation_router
from backend.api.health import router as health_router
from backend.api.llm import router as llm_router
from backend.api.rag import router as rag_router
from backend.api.reports import router as reports_router
from backend.core.config import get_settings
from backend.core.logging_config import configure_logging
from backend.db.session import init_db

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize database schema and pgvector extension on application startup."""
    try:
        init_db()
        logger.info("Database and pgvector initialized successfully.")
    except Exception as exc:
        logger.warning("Database initialization skipped/failed at startup: %s", exc)
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description=f"{settings.brand_name} – {settings.brand_tagline} (Production Release)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_tracing_middleware(request: Request, call_next):
    """Attach a unique request ID and measure request processing latency."""
    request_id = request.headers.get("X-Request-ID") or str(uuid4())[:8]
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    logger.info(
        "%s %s -> %s (%.2f ms) [req=%s]",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        request_id,
    )
    return response


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_exception_handler(request: Request, exc: SQLAlchemyError):
    """Return a clean 503 response when PostgreSQL is unreachable or fails."""
    req_id = getattr(request.state, "request_id", "unknown")
    logger.exception("Database error [req=%s]: %s", req_id, exc)
    return JSONResponse(
        status_code=503,
        content={
            "detail": "Database service error. Verify PostgreSQL/pgvector is running.",
            "request_id": req_id,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Prevent raw stack traces from leaking in unhandled 500 responses."""
    req_id = getattr(request.state, "request_id", "unknown")
    logger.exception("Unhandled server error [req=%s]: %s", req_id, exc)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected internal error occurred.",
            "request_id": req_id,
        },
    )


app.include_router(health_router)
app.include_router(chat_router)
app.include_router(llm_router)
app.include_router(documents_router)
app.include_router(rag_router)
app.include_router(conversations_router)
app.include_router(assistant_router)
app.include_router(reports_router)
app.include_router(evaluation_router)


@app.get("/")
def root() -> dict[str, str]:
    """Return basic service metadata."""
    return {
        "service": settings.app_name,
        "brand": settings.brand_name,
        "tagline": settings.brand_tagline,
        "version": "1.0.0",
        "phase": "Phase 6 - Testing & Deployment",
        "docs": "/docs",
    }
