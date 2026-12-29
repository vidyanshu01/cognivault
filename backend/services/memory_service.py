"""PostgreSQL-backed conversation memory service."""

from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.db.models import ConversationMessage, ConversationSession
from backend.schemas.conversations import (
    ConversationDetail,
    ConversationMessageItem,
    ConversationSummary,
)


def create_session(db: Session, title: str = "New Conversation") -> ConversationSession:
    """Create and persist a new conversation session."""
    clean_title = title.strip()[:255] or "New Conversation"
    session = ConversationSession(title=clean_title)
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def get_or_create_session(
    db: Session,
    session_id: str | None = None,
    default_title: str = "New Conversation",
) -> ConversationSession:
    """Fetch an existing session by ID or create a new one."""
    if session_id:
        existing = db.get(ConversationSession, session_id)
        if existing is not None:
            return existing
    return create_session(db, title=default_title)


def list_sessions(db: Session) -> list[ConversationSummary]:
    """List all conversation sessions ordered by most recently updated."""
    rows = db.execute(
        select(
            ConversationSession,
            func.count(ConversationMessage.id).label("msg_count"),
        )
        .outerjoin(
            ConversationMessage,
            ConversationMessage.session_id == ConversationSession.id,
        )
        .group_by(ConversationSession.id)
        .order_by(ConversationSession.updated_at.desc())
    ).all()

    return [
        ConversationSummary(
            id=session.id,
            title=session.title,
            message_count=int(msg_count or 0),
            created_at=session.created_at,
            updated_at=session.updated_at,
        )
        for session, msg_count in rows
    ]


def get_session_detail(db: Session, session_id: str) -> ConversationDetail | None:
    """Return a conversation session and its ordered message history."""
    session = db.get(ConversationSession, session_id)
    if session is None:
        return None

    messages = db.scalars(
        select(ConversationMessage)
        .where(ConversationMessage.session_id == session_id)
        .order_by(ConversationMessage.id.asc())
    ).all()

    return ConversationDetail(
        id=session.id,
        title=session.title,
        created_at=session.created_at,
        updated_at=session.updated_at,
        messages=[
            ConversationMessageItem(
                id=msg.id,
                session_id=msg.session_id,
                role=msg.role,
                content=msg.content,
                citations=msg.citations_json or [],
                metadata=msg.metadata_json or {},
                created_at=msg.created_at,
            )
            for msg in messages
        ],
    )


def get_recent_history_messages(
    db: Session,
    session_id: str,
    max_messages: int = 10,
) -> list[BaseMessage]:
    """Load the most recent conversation turns as LangChain messages."""
    rows = db.scalars(
        select(ConversationMessage)
        .where(ConversationMessage.session_id == session_id)
        .order_by(ConversationMessage.id.desc())
        .limit(max_messages)
    ).all()

    ordered = list(reversed(rows))
    history: list[BaseMessage] = []
    for msg in ordered:
        if msg.role == "user":
            history.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            history.append(AIMessage(content=msg.content))
    return history


def append_message(
    db: Session,
    session_id: str,
    role: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> ConversationMessage:
    """Append a turn to a conversation session and update its timestamp."""
    session = db.get(ConversationSession, session_id)
    if session is None:
        raise ValueError(f"Conversation session '{session_id}' not found.")

    if session.title == "New Conversation" and role == "user":
        snippet = content.strip().splitlines()[0][:60]
        if snippet:
            session.title = snippet

    session.updated_at = datetime.now(timezone.utc)
    msg = ConversationMessage(
        session_id=session_id,
        role=role,
        content=content,
        citations_json=citations or [],
        metadata_json=metadata or {},
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg


def delete_session(db: Session, session_id: str) -> bool:
    """Delete a conversation session and its messages."""
    session = db.get(ConversationSession, session_id)
    if session is None:
        return False
    db.delete(session)
    db.commit()
    return True
