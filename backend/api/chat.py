"""Phase 1 chat endpoint for verifying Gemini API integration."""

from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from backend.services.llm_client import LLMConfigurationError, generate_chat_reply

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


class ChatPingRequest(BaseModel):
    """Input payload for a direct LLM connectivity test."""

    message: str = Field(..., min_length=1, max_length=4000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)


class ChatPingResponse(BaseModel):
    """Response payload containing model reply and token usage metadata."""

    reply: str
    model: str
    usage: dict[str, Any] = Field(default_factory=dict)


@router.post("/ping", response_model=ChatPingResponse)
def chat_ping(payload: ChatPingRequest) -> ChatPingResponse:
    """Send a test message to the configured Gemini OpenAI-compatible API."""
    try:
        result = generate_chat_reply(
            user_message=payload.message,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM request failed: {exc}",
        ) from exc

    return ChatPingResponse(
        reply=result.content,
        model=result.model,
        usage=result.usage,
    )
