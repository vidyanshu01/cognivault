"""Pydantic schemas for function-calling assistant endpoint."""

from typing import Any

from pydantic import BaseModel, Field

from backend.schemas.rag import Citation


class ToolCallTrace(BaseModel):
    """Execution trace of a single LLM-invoked tool call."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_preview: str


class AssistantRequest(BaseModel):
    """Request payload for the tool-calling enterprise assistant."""

    query: str = Field(..., min_length=1, max_length=8000)
    session_id: str | None = Field(default=None)
    temperature: float | None = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    max_iterations: int = Field(default=4, ge=1, le=8)


class AssistantResponse(BaseModel):
    """Assistant reply with tool invocation trace, citations, and session ID."""

    query: str
    session_id: str | None = None
    answer: str
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    model: str
    usage: dict[str, Any] = Field(default_factory=dict)
