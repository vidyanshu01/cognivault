"""LLM function-calling tools and iterative execution loop for Cognivault AI."""

import json
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.schemas.assistant import AssistantResponse, ToolCallTrace
from backend.schemas.rag import Citation
from backend.services.llm_client import build_chat_model
from backend.services.memory_service import (
    append_message,
    get_or_create_session,
    get_recent_history_messages,
)
from backend.services.vector_store import (
    get_document_chunks,
    list_documents,
    similarity_search,
)

TOOL_ASSISTANT_SYSTEM_PROMPT = (
    "You are Cognivault AI, an Enterprise Knowledge Assistant with access to document tools.\n"
    "Use the available tools to inspect indexed documents, search relevant passages, or read "
    "document excerpts before answering user questions.\n"
    "Always ground factual claims in tool outputs and cite filenames and pages when available."
)


def _build_knowledge_tools(
    db: Session,
    collected_citations: list[Citation],
    seen_chunk_ids: set[int],
):
    """Create DB-bound LangChain tools that record citations when invoked."""

    @tool
    def list_knowledge_documents() -> str:
        """List all uploaded documents in the knowledge base with their IDs, types, and chunk counts."""
        docs = list_documents(db)
        if not docs:
            return "No documents are currently indexed in the knowledge base."
        payload = [
            {
                "document_id": d.id,
                "filename": d.filename,
                "file_type": d.file_type,
                "page_count": d.page_count,
                "chunk_count": d.chunk_count,
            }
            for d in docs
        ]
        return json.dumps(payload, indent=2)

    @tool
    def search_documents_semantic(query: str, top_k: int = 5) -> str:
        """Search indexed documents semantically using pgvector and return top matching passages."""
        hits = similarity_search(db=db, query=query, top_k=max(1, min(top_k, 10)))
        if not hits:
            return "No matching document passages were found."

        results: list[dict[str, Any]] = []
        for hit in hits:
            if hit.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(hit.chunk_id)
                collected_citations.append(
                    Citation(
                        citation_id=len(collected_citations) + 1,
                        document_id=hit.document_id,
                        chunk_id=hit.chunk_id,
                        filename=hit.filename,
                        file_type=hit.file_type,
                        chunk_index=hit.chunk_index,
                        page_number=hit.page_number,
                        section_title=hit.section_title,
                        similarity_score=hit.similarity_score,
                        snippet=hit.content,
                    )
                )
            cit_num = next(
                c.citation_id for c in collected_citations if c.chunk_id == hit.chunk_id
            )
            results.append(
                {
                    "source": f"[Source {cit_num}]",
                    "filename": hit.filename,
                    "page_number": hit.page_number,
                    "similarity_score": hit.similarity_score,
                    "content": hit.content,
                }
            )
        return json.dumps(results, indent=2)

    @tool
    def read_document_excerpt(document_id: str, max_chunks: int = 5) -> str:
        """Read the opening chunks of a specific document by its document_id."""
        chunks = get_document_chunks(db, document_id)
        if chunks is None:
            return f"Document '{document_id}' was not found."
        selected = chunks[: max(1, min(max_chunks, 10))]
        return json.dumps(
            [
                {
                    "chunk_index": c.chunk_index,
                    "page_number": c.page_number,
                    "content": c.content,
                }
                for c in selected
            ],
            indent=2,
        )

    return [list_knowledge_documents, search_documents_semantic, read_document_excerpt]


def run_assistant_with_tools(
    db: Session,
    query: str,
    session_id: str | None = None,
    temperature: float | None = 0.1,
    max_tokens: int | None = None,
    max_iterations: int = 4,
) -> AssistantResponse:
    """Execute Gemini function calling over enterprise knowledge base tools."""
    cfg = get_settings()
    resolved_temp = 0.1 if temperature is None else temperature

    active_session_id: str | None = None
    history: list[BaseMessage] = []
    if session_id is not None and db is not None:
        session_obj = get_or_create_session(db, session_id=session_id)
        active_session_id = session_obj.id
        history = get_recent_history_messages(db, active_session_id, max_messages=8)

    collected_citations: list[Citation] = []
    seen_chunk_ids: set[int] = set()
    tools = _build_knowledge_tools(db, collected_citations, seen_chunk_ids)
    tool_map = {t.name: t for t in tools}

    model = build_chat_model(
        settings=cfg,
        temperature=resolved_temp,
        max_tokens=max_tokens,
    ).bind_tools(tools)

    messages: list[BaseMessage] = [
        SystemMessage(content=TOOL_ASSISTANT_SYSTEM_PROMPT),
        *history,
        HumanMessage(content=query),
    ]

    traces: list[ToolCallTrace] = []
    final_usage: dict[str, Any] = {}
    final_answer = ""

    for _ in range(max_iterations):
        ai_msg = model.invoke(messages)
        messages.append(ai_msg)
        final_usage = dict(getattr(ai_msg, "usage_metadata", None) or {})
        tool_calls = getattr(ai_msg, "tool_calls", None) or []

        if not tool_calls:
            final_answer = str(ai_msg.content)
            break

        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("args", {}) or {}
            call_id = tc.get("id", name)
            target_tool = tool_map.get(name)
            if target_tool is None:
                output_str = f"Error: Unknown tool '{name}'."
            else:
                try:
                    output_str = str(target_tool.invoke(args))
                except Exception as exc:
                    output_str = f"Tool execution error: {exc}"

            traces.append(
                ToolCallTrace(
                    tool_name=name,
                    arguments=args,
                    result_preview=output_str[:400],
                )
            )
            messages.append(ToolMessage(content=output_str, tool_call_id=call_id))
    else:
        final_answer = (
            "Reached the maximum tool-calling steps before completing a final answer. "
            "Try narrowing your question."
        )

    if active_session_id is not None and db is not None:
        append_message(db, active_session_id, "user", query)
        append_message(
            db,
            active_session_id,
            "assistant",
            final_answer,
            citations=[c.model_dump() for c in collected_citations],
            metadata={
                "mode": "tool_assistant",
                "tool_calls": [t.model_dump() for t in traces],
            },
        )

    return AssistantResponse(
        query=query,
        session_id=active_session_id,
        answer=final_answer,
        tool_calls=traces,
        citations=collected_citations,
        model=cfg.llm_model,
        usage=final_usage,
    )
