"""Document ingestion and pgvector similarity search service."""

import hashlib
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.db.models import Document, DocumentChunk
from backend.schemas.documents import (
    DocumentChunkItem,
    DocumentSummary,
    VectorSearchHit,
)
from backend.services.chunker import chunk_parsed_document
from backend.services.document_parser import parse_document_bytes
from backend.services.embeddings import embed_query, embed_texts


@dataclass
class IngestResult:
    """Outcome of ingesting a document into PostgreSQL + pgvector."""

    document: DocumentSummary
    duplicate_detected: bool


def _to_document_summary(doc: Document) -> DocumentSummary:
    """Convert an ORM Document row to a Pydantic DocumentSummary."""
    return DocumentSummary(
        id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        file_size_bytes=doc.file_size_bytes,
        content_hash=doc.content_hash,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        embedding_model=doc.embedding_model,
        created_at=doc.created_at,
    )


def ingest_document(
    db: Session,
    filename: str,
    content_bytes: bytes,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> IngestResult:
    """Parse, chunk, embed, and store a document and its vectors in PostgreSQL."""
    cfg = get_settings()
    max_bytes = cfg.max_upload_size_mb * 1024 * 1024
    if len(content_bytes) > max_bytes:
        raise ValueError(
            f"File '{filename}' exceeds maximum upload size of {cfg.max_upload_size_mb} MB."
        )

    content_hash = hashlib.sha256(content_bytes).hexdigest()
    existing_doc = db.scalar(
        select(Document).where(Document.content_hash == content_hash).limit(1)
    )
    if existing_doc is not None:
        return IngestResult(
            document=_to_document_summary(existing_doc),
            duplicate_detected=True,
        )

    parsed_doc = parse_document_bytes(filename=filename, content=content_bytes)
    chunks = chunk_parsed_document(
        parsed_doc,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError(f"No chunks were produced from '{filename}'.")

    vectors = embed_texts([chunk.content for chunk in chunks])

    doc_row = Document(
        filename=parsed_doc.filename,
        file_type=parsed_doc.file_type,
        file_size_bytes=len(content_bytes),
        content_hash=content_hash,
        page_count=parsed_doc.page_count,
        chunk_count=len(chunks),
        embedding_model=cfg.embedding_model,
    )
    db.add(doc_row)
    db.flush()

    chunk_rows = [
        DocumentChunk(
            document_id=doc_row.id,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            section_title=chunk.section_title,
            content=chunk.content,
            token_count=chunk.token_count,
            metadata_json=chunk.metadata,
            embedding=vector,
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    db.add_all(chunk_rows)
    db.commit()
    db.refresh(doc_row)

    return IngestResult(
        document=_to_document_summary(doc_row),
        duplicate_detected=False,
    )


def list_documents(db: Session) -> list[DocumentSummary]:
    """Return all indexed documents ordered newest first."""
    docs = db.scalars(select(Document).order_by(Document.created_at.desc())).all()
    return [_to_document_summary(doc) for doc in docs]


def get_document_chunks(db: Session, document_id: str) -> list[DocumentChunkItem] | None:
    """Return ordered chunks for a document, or None if the document does not exist."""
    doc = db.get(Document, document_id)
    if doc is None:
        return None

    rows = db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index.asc())
    ).all()
    return [
        DocumentChunkItem(
            id=row.id,
            document_id=row.document_id,
            chunk_index=row.chunk_index,
            page_number=row.page_number,
            section_title=row.section_title,
            content=row.content,
            token_count=row.token_count,
            metadata=row.metadata_json or {},
        )
        for row in rows
    ]


def delete_document(db: Session, document_id: str) -> bool:
    """Delete a document and cascade-delete its indexed chunks."""
    doc = db.get(Document, document_id)
    if doc is None:
        return False
    db.delete(doc)
    db.commit()
    return True


def similarity_search(
    db: Session,
    query: str,
    top_k: int = 5,
    document_ids: list[str] | None = None,
) -> list[VectorSearchHit]:
    """Run cosine similarity search against stored pgvector embeddings."""
    query_vec = embed_query(query)
    if not query_vec:
        return []

    distance_expr = DocumentChunk.embedding.cosine_distance(query_vec)
    stmt = (
        select(
            DocumentChunk,
            Document.filename,
            Document.file_type,
            distance_expr.label("distance"),
        )
        .join(Document, Document.id == DocumentChunk.document_id)
    )
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))

    stmt = stmt.order_by(distance_expr.asc()).limit(top_k)
    rows = db.execute(stmt).all()

    hits: list[VectorSearchHit] = []
    for chunk, filename, file_type, distance in rows:
        similarity = max(0.0, min(1.0, 1.0 - float(distance)))
        hits.append(
            VectorSearchHit(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                file_type=file_type,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                similarity_score=round(similarity, 4),
                content=chunk.content,
            )
        )
    return hits
