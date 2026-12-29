"""Function-calling assistant endpoint."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.db.session import get_db
from backend.schemas.assistant import AssistantRequest, AssistantResponse
from backend.services.agent_tools import run_assistant_with_tools
from backend.services.llm_client import LLMConfigurationError

router = APIRouter(prefix="/api/v1/assistant", tags=["Assistant"])


@router.post("/ask", response_model=AssistantResponse)
def ask_assistant(
    payload: AssistantRequest,
    db: Session = Depends(get_db),
) -> AssistantResponse:
    """Ask Cognivault AI using dynamic LLM tool/function calling over indexed documents."""
    try:
        return run_assistant_with_tools(
            db=db,
            query=payload.query,
            session_id=payload.session_id,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            max_iterations=payload.max_iterations,
        )
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Assistant execution failed: {exc}",
        ) from exc
