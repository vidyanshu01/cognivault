"""Pydantic schemas for document ingestion, listing, and vector search."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    """Metadata summary for an indexed document."""

    id: str
    filename: str
    file_type: str
    file_size_bytes: int
    content_hash: str
    page_count: int
    chunk_count: int
    embedding_model: str
    created_at: datetime


class DocumentUploadResponse(BaseModel):
    """Response returned after parsing, chunking, embedding, and storing a document."""

    document: DocumentSummary
    duplicate_detected: bool = False
    message: str


class DocumentChunkItem(BaseModel):
    """Serialized chunk record returned when inspecting a document."""

    id: int
    document_id: str
    chunk_index: int
    page_number: int | None = None
    section_title: str | None = None
    content: str
    token_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class VectorSearchRequest(BaseModel):
    """Query payload for semantic vector search across indexed chunks."""

    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[str] | None = Field(default=None)


class VectorSearchHit(BaseModel):
    """Single ranked similarity search result with source citation metadata."""

    chunk_id: int
    document_id: str
    filename: str
    file_type: str
    chunk_index: int
    page_number: int | None = None
    section_title: str | None = None
    similarity_score: float
    content: str


class VectorSearchResponse(BaseModel):
    """Response containing top-k semantically similar document chunks."""

    query: str
    top_k: int
    results: list[VectorSearchHit]
