"""Phase 5 document summarization and report generation endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.db.session import get_db
from backend.schemas.reports import (
    DocumentSummarizeRequest,
    DocumentSummarizeResponse,
    ReportGenerateRequest,
    ReportGenerateResponse,
)
from backend.services.llm_client import LLMConfigurationError
from backend.services.report_service import generate_report, summarize_documents

router = APIRouter(prefix="/api/v1/reports", tags=["Reports & Summarization"])


@router.post("/summarize", response_model=DocumentSummarizeResponse)
def summarize_endpoint(
    payload: DocumentSummarizeRequest,
    db: Session = Depends(get_db),
) -> DocumentSummarizeResponse:
    """Summarize indexed documents in short or detailed mode."""
    try:
        return summarize_documents(
            db=db,
            detail_level=payload.detail_level,
            document_ids=payload.document_ids,
            focus=payload.focus,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            max_input_tokens=payload.max_input_tokens,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Summarization failed: {exc}",
        ) from exc


@router.post("/generate", response_model=ReportGenerateResponse)
def generate_report_endpoint(
    payload: ReportGenerateRequest,
    db: Session = Depends(get_db),
) -> ReportGenerateResponse:
    """Generate a structured enterprise report with Markdown export and citations."""
    try:
        return generate_report(
            db=db,
            objective=payload.objective,
            document_ids=payload.document_ids,
            top_k=payload.top_k,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            max_input_tokens=payload.max_input_tokens,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Report generation failed: {exc}",
        ) from exc
