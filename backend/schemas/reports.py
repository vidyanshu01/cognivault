"""Pydantic schemas for Phase 5 document summarization and report generation."""

from typing import Literal

from pydantic import BaseModel, Field

from backend.schemas.llm import ReportStructuredOutput, TokenStats
from backend.schemas.rag import Citation


class DocumentSummarizeRequest(BaseModel):
    """Request payload for short or detailed summarization of indexed documents."""

    document_ids: list[str] | None = Field(default=None)
    detail_level: Literal["short", "detailed"] = Field(default="short")
    focus: str = Field(
        default="Summarize the key themes, facts, and takeaways.",
        min_length=1,
        max_length=2000,
    )
    temperature: float | None = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    max_input_tokens: int | None = Field(default=None, ge=256, le=128000)


class DocumentSummarizeResponse(BaseModel):
    """Grounded document summary with aligned source citations."""

    detail_level: str
    summary: str
    citations: list[Citation] = Field(default_factory=list)
    model: str
    tokens: TokenStats


class ReportGenerateRequest(BaseModel):
    """Request payload for generating a structured enterprise report."""

    objective: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Report topic, audience, or analytical objective.",
    )
    document_ids: list[str] | None = Field(default=None)
    top_k: int = Field(default=10, ge=1, le=25)
    temperature: float | None = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    max_input_tokens: int | None = Field(default=None, ge=256, le=128000)


class ReportGenerateResponse(BaseModel):
    """Structured JSON report paired with rendered Markdown and source citations."""

    report: ReportStructuredOutput
    markdown: str
    citations: list[Citation] = Field(default_factory=list)
    model: str
    tokens: TokenStats
