"""Phase 4 RAG query endpoint returning grounded answers and source citations."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.db.session import get_db
from backend.schemas.rag import RAGQueryRequest, RAGQueryResponse
from backend.services.llm_client import LLMConfigurationError
from backend.services.rag_service import answer_with_rag

router = APIRouter(prefix="/api/v1/rag", tags=["RAG"])


@router.post("/query", response_model=RAGQueryResponse)
def rag_query(
    payload: RAGQueryRequest,
    db: Session = Depends(get_db),
) -> RAGQueryResponse:
    """Retrieve relevant document chunks from pgvector and generate a cited answer."""
    try:
        return answer_with_rag(
            db=db,
            query=payload.query,
            session_id=payload.session_id,
            top_k=payload.top_k,
            min_similarity=payload.min_similarity,
            document_ids=payload.document_ids,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            max_input_tokens=payload.max_input_tokens,
        )
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"RAG query failed: {exc}",
        ) from exc
