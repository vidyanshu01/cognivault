"""Pydantic schemas for Phase 2 prompt generation and structured JSON outputs."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ActionItem(BaseModel):
    """Actionable next step extracted from enterprise content."""

    task: str = Field(..., description="Clear description of the action item.")
    owner_role: str = Field(
        default="Unassigned",
        description="Suggested role or team responsible.",
    )
    priority: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="Urgency or business impact level.",
    )


class InsightExtractionOutput(BaseModel):
    """Structured JSON schema for insight and risk extraction."""

    title: str = Field(..., description="Concise title describing the analyzed content.")
    executive_summary: str = Field(..., description="2-3 sentence summary of key takeaways.")
    key_points: list[str] = Field(default_factory=list, description="Main factual findings.")
    action_items: list[ActionItem] = Field(
        default_factory=list, description="Concrete follow-up actions."
    )
    risks_or_gaps: list[str] = Field(
        default_factory=list, description="Identified risks, blockers, or missing information."
    )
    confidence_level: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="Confidence based on completeness of the provided context.",
    )


class SummaryStructuredOutput(BaseModel):
    """Structured JSON schema for document or text summarization."""

    title: str = Field(..., description="Short title for the summarized content.")
    summary: str = Field(..., description="Cohesive narrative summary.")
    bullet_highlights: list[str] = Field(
        default_factory=list, description="Top key points as bullets."
    )
    topics: list[str] = Field(default_factory=list, description="Primary themes or tags.")


class ReportSection(BaseModel):
    """Individual section in a structured enterprise report."""

    heading: str = Field(..., description="Section heading.")
    content: str = Field(..., description="Detailed section narrative.")
    key_metrics: list[str] = Field(
        default_factory=list, description="Important figures or facts in this section."
    )


class ReportStructuredOutput(BaseModel):
    """Structured JSON schema for multi-section enterprise reports."""

    title: str = Field(..., description="Formal report title.")
    executive_summary: str = Field(..., description="High-level executive overview.")
    sections: list[ReportSection] = Field(
        default_factory=list, description="Ordered thematic body sections."
    )
    recommendations: list[str] = Field(
        default_factory=list, description="Prioritized recommendations."
    )
    conclusion: str = Field(..., description="Closing takeaway.")


STRUCTURED_SCHEMAS: dict[str, type[BaseModel]] = {
    "insights": InsightExtractionOutput,
    "summary": SummaryStructuredOutput,
    "report": ReportStructuredOutput,
}


class TokenStats(BaseModel):
    """Token budgeting and LLM usage statistics."""

    estimated_input_tokens: int
    context_original_tokens: int
    context_final_tokens: int
    context_truncated: bool
    llm_usage: dict[str, Any] = Field(default_factory=dict)


class TemplateGenerateRequest(BaseModel):
    """Request payload for running a registered prompt template."""

    template_name: str = Field(default="qa")
    user_input: str = Field(..., min_length=1, max_length=16000)
    context: str = Field(default="", max_length=200000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    max_input_tokens: int | None = Field(default=None, ge=256, le=128000)


class TemplateGenerateResponse(BaseModel):
    """Response payload for prompt template generation."""

    template_name: str
    model: str
    temperature: float
    reply: str
    tokens: TokenStats


class StructuredGenerateRequest(BaseModel):
    """Request payload for generating Pydantic-validated JSON output."""

    schema_name: Literal["insights", "summary", "report"] = Field(default="insights")
    user_input: str = Field(
        default="Analyze the provided material and populate every relevant field.",
        min_length=1,
        max_length=16000,
    )
    context: str = Field(..., min_length=1, max_length=200000)
    temperature: float | None = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    max_input_tokens: int | None = Field(default=None, ge=256, le=128000)


class StructuredGenerateResponse(BaseModel):
    """Response payload returning validated JSON data and token metadata."""

    schema_name: str
    model: str
    temperature: float
    data: dict[str, Any]
    tokens: TokenStats
