"""Conversation session management endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.db.session import get_db
from backend.schemas.conversations import (
    ConversationCreateRequest,
    ConversationDetail,
    ConversationSummary,
)
from backend.services.memory_service import (
    create_session,
    delete_session,
    get_session_detail,
    list_sessions,
)

router = APIRouter(prefix="/api/v1/conversations", tags=["Conversations"])


@router.post("", response_model=ConversationSummary, status_code=status.HTTP_201_CREATED)
def create_conversation(
    payload: ConversationCreateRequest,
    db: Session = Depends(get_db),
) -> ConversationSummary:
    """Create a new persisted conversation session."""
    session = create_session(db, title=payload.title)
    return ConversationSummary(
        id=session.id,
        title=session.title,
        message_count=0,
        created_at=session.created_at,
        updated_at=session.updated_at,
    )


@router.get("", response_model=list[ConversationSummary])
def get_conversations(db: Session = Depends(get_db)) -> list[ConversationSummary]:
    """List all persisted conversation sessions."""
    return list_sessions(db)


@router.get("/{session_id}", response_model=ConversationDetail)
def get_conversation(
    session_id: str,
    db: Session = Depends(get_db),
) -> ConversationDetail:
    """Retrieve a conversation session and its message history."""
    detail = get_session_detail(db, session_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{session_id}' not found.",
        )
    return detail


@router.delete("/{session_id}", status_code=status.HTTP_200_OK)
def remove_conversation(
    session_id: str,
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """Delete a conversation session and all its messages."""
    deleted = delete_session(db, session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{session_id}' not found.",
        )
    return {"status": "deleted", "session_id": session_id}
