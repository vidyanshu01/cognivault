"""Health check endpoints for backend, database, and LLM configuration."""

from fastapi import APIRouter

from backend.core.config import get_settings
from backend.db.session import check_database_health

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check() -> dict[str, object]:
    """Report application, database/pgvector, and LLM configuration status."""
    settings = get_settings()
    db_status = check_database_health()

    overall_status = "ok" if db_status.get("connected") else "degraded"
    return {
        "status": overall_status,
        "app": settings.app_name,
        "brand": settings.brand_name,
        "tagline": settings.brand_tagline,
        "environment": settings.app_env,
        "llm": {
            "configured": settings.is_llm_configured,
            "model": settings.llm_model,
            "base_url": settings.llm_base_url,
        },
        "database": db_status,
    }
