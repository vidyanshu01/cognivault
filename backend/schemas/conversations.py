"""Pydantic schemas for persisted conversation sessions and messages."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ConversationCreateRequest(BaseModel):
    """Payload to create a new conversation session."""

    title: str = Field(default="New Conversation", min_length=1, max_length=255)


class ConversationMessageItem(BaseModel):
    """Serialized conversation turn."""

    id: int
    session_id: str
    role: str
    content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ConversationSummary(BaseModel):
    """Metadata summary for a conversation session."""

    id: str
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class ConversationDetail(BaseModel):
    """Full conversation session with ordered message history."""

    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[ConversationMessageItem] = Field(default_factory=list)
