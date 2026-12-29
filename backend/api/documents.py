"""Phase 3 document ingestion, management, and vector search endpoints."""

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.db.session import get_db
from backend.schemas.documents import (
    DocumentChunkItem,
    DocumentSummary,
    DocumentUploadResponse,
    VectorSearchRequest,
    VectorSearchResponse,
)
from backend.services.document_parser import DocumentParseError
from backend.services.vector_store import (
    delete_document,
    get_document_chunks,
    ingest_document,
    list_documents,
    similarity_search,
)

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int | None = Query(default=None, ge=100, le=8000),
    chunk_overlap: int | None = Query(default=None, ge=0, le=2000),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Upload a PDF, DOCX, or TXT file, extract chunks, embed, and store in pgvector."""
    filename = file.filename or "untitled"
    content_bytes = await file.read()

    try:
        result = ingest_document(
            db=db,
            filename=filename,
            content_bytes=content_bytes,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except (DocumentParseError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document ingestion failed: {exc}",
        ) from exc

    msg = (
        f"Document '{result.document.filename}' already indexed (matched by content hash)."
        if result.duplicate_detected
        else f"Indexed '{result.document.filename}' into {result.document.chunk_count} chunks."
    )
    return DocumentUploadResponse(
        document=result.document,
        duplicate_detected=result.duplicate_detected,
        message=msg,
    )


@router.get("", response_model=list[DocumentSummary])
def get_documents(db: Session = Depends(get_db)) -> list[DocumentSummary]:
    """List all uploaded and indexed documents."""
    return list_documents(db)


@router.get("/{document_id}/chunks", response_model=list[DocumentChunkItem])
def inspect_document_chunks(
    document_id: str,
    db: Session = Depends(get_db),
) -> list[DocumentChunkItem]:
    """Return all parsed and indexed chunks for a specific document."""
    chunks = get_document_chunks(db, document_id)
    if chunks is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return chunks


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
def remove_document(document_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    """Delete an indexed document and its vector chunks."""
    deleted = delete_document(db, document_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return {"status": "deleted", "document_id": document_id}


@router.post("/search", response_model=VectorSearchResponse)
def search_documents(
    payload: VectorSearchRequest,
    db: Session = Depends(get_db),
) -> VectorSearchResponse:
    """Run semantic similarity search across indexed document chunks."""
    hits = similarity_search(
        db=db,
        query=payload.query,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
    )
    return VectorSearchResponse(
        query=payload.query,
        top_k=payload.top_k,
        results=hits,
    )
