"""Pydantic schemas for Phase 4 RAG retrieval and citation-backed answers."""

from pydantic import BaseModel, Field

from backend.schemas.llm import TokenStats


class Citation(BaseModel):
    """Source citation referencing an indexed document chunk."""

    citation_id: int
    document_id: str
    chunk_id: int
    filename: str
    file_type: str
    chunk_index: int
    page_number: int | None = None
    section_title: str | None = None
    similarity_score: float
    snippet: str


class RAGQueryRequest(BaseModel):
    """Request payload for retrieval-augmented document Q&A."""

    query: str = Field(..., min_length=1, max_length=8000)
    session_id: str | None = Field(default=None)
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    document_ids: list[str] | None = Field(default=None)
    temperature: float | None = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    max_input_tokens: int | None = Field(default=None, ge=256, le=128000)


class RAGQueryResponse(BaseModel):
    """Grounded RAG answer paired with retrieved source citations and token stats."""

    query: str
    session_id: str | None = None
    answer: str
    grounded: bool
    citations: list[Citation] = Field(default_factory=list)
    model: str
    temperature: float
    tokens: TokenStats
