"""Phase 6 RAG evaluation API endpoint."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.db.session import get_db
from backend.schemas.evaluation import RAGEvalRequest, RAGEvalResponse
from backend.services.evaluation_service import run_rag_evaluation
from backend.services.llm_client import LLMConfigurationError

router = APIRouter(prefix="/api/v1/evaluate", tags=["Evaluation"])


@router.post("/rag", response_model=RAGEvalResponse)
def evaluate_rag(
    payload: RAGEvalRequest,
    db: Session = Depends(get_db),
) -> RAGEvalResponse:
    """Evaluate a live RAG query or an existing answer for grounding and faithfulness."""
    try:
        return run_rag_evaluation(
            db=db,
            query=payload.query,
            answer=payload.answer,
            citations=payload.citations,
            expected_keywords=payload.expected_keywords,
            run_llm_judge=payload.run_llm_judge,
            top_k=payload.top_k,
            min_similarity=payload.min_similarity,
        )
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"RAG evaluation failed: {exc}",
        ) from exc
