"""Phase 4 RAG orchestration: retrieval, context assembly, grounded Q&A, and citations."""

from dataclasses import dataclass

from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.schemas.documents import VectorSearchHit
from backend.schemas.llm import TokenStats
from backend.schemas.rag import Citation, RAGQueryResponse
from backend.services.llm_client import build_chat_model
from backend.services.token_manager import count_tokens, fit_text_to_token_budget
from backend.services.vector_store import similarity_search

RAG_SYSTEM_PROMPT = (
    "You are Cognivault AI, an Enterprise Knowledge Assistant.\n"
    "Answer the user's question strictly using ONLY the numbered source excerpts below.\n"
    "Rules:\n"
    "1. Cite supporting sources inline using [Source 1], [Source 2], etc.\n"
    "2. Never fabricate facts, numbers, or claims not present in the provided sources.\n"
    "3. If the provided sources only partially answer the question or lack the answer, "
    "clearly state what is missing."
)


@dataclass
class BuiltRAGContext:
    """Formatted RAG context block paired with aligned citations and token counts."""

    context_text: str
    citations: list[Citation]
    original_tokens: int
    final_tokens: int
    truncated: bool


def _format_source_block(citation_id: int, hit: VectorSearchHit) -> str:
    """Format a single retrieved chunk with citation header for prompt injection."""
    page_label = hit.page_number if hit.page_number is not None else "N/A"
    section_label = hit.section_title or "N/A"
    return (
        f"[Source {citation_id}] Document: {hit.filename} | Page: {page_label} | "
        f"Section: {section_label} | Similarity: {hit.similarity_score:.2f}\n"
        f"{hit.content}"
    )


def build_rag_context(
    hits: list[VectorSearchHit],
    max_context_tokens: int,
) -> BuiltRAGContext:
    """Assemble numbered source blocks within `max_context_tokens` and align citations."""
    if not hits:
        return BuiltRAGContext(
            context_text="",
            citations=[],
            original_tokens=0,
            final_tokens=0,
            truncated=False,
        )

    blocks_all = [_format_source_block(idx, hit) for idx, hit in enumerate(hits, start=1)]
    original_tokens = count_tokens("\n\n".join(blocks_all))

    selected_blocks: list[str] = []
    citations: list[Citation] = []
    used_tokens = 0
    truncated = False

    for idx, (hit, block) in enumerate(zip(hits, blocks_all, strict=True), start=1):
        block_tokens = count_tokens(block)
        if not selected_blocks and block_tokens > max_context_tokens:
            fitted = fit_text_to_token_budget(block, max_context_tokens)
            selected_blocks.append(fitted.text)
            used_tokens = fitted.final_tokens
            truncated = True
            citations.append(
                Citation(
                    citation_id=idx,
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
            break

        if used_tokens + block_tokens > max_context_tokens:
            truncated = True
            break

        selected_blocks.append(block)
        used_tokens += block_tokens
        citations.append(
            Citation(
                citation_id=idx,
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

    context_text = "\n\n".join(selected_blocks)
    return BuiltRAGContext(
        context_text=context_text,
        citations=citations,
        original_tokens=original_tokens,
        final_tokens=count_tokens(context_text),
        truncated=truncated,
    )


def answer_with_rag(
    db: Session,
    query: str,
    top_k: int | None = None,
    min_similarity: float | None = None,
    document_ids: list[str] | None = None,
    temperature: float | None = 0.1,
    max_tokens: int | None = None,
    max_input_tokens: int | None = None,
) -> RAGQueryResponse:
    """Retrieve relevant document chunks, build grounded context, and generate cited answer."""
    cfg = get_settings()
    resolved_top_k = cfg.rag_top_k if top_k is None else top_k
    resolved_min_sim = cfg.rag_min_similarity if min_similarity is None else min_similarity
    resolved_temp = 0.1 if temperature is None else temperature
    total_budget = max_input_tokens or cfg.llm_max_input_tokens

    raw_hits = similarity_search(
        db=db,
        query=query,
        top_k=resolved_top_k,
        document_ids=document_ids,
    )
    filtered_hits = [hit for hit in raw_hits if hit.similarity_score >= resolved_min_sim]

    query_tokens = count_tokens(query)
    if not filtered_hits:
        no_evidence_msg = (
            "I could not find relevant supporting passages in the indexed documents "
            f"(minimum similarity threshold: {resolved_min_sim:.2f}). "
            "Try uploading relevant documents, lowering the similarity threshold, or rephrasing your question."
        )
        return RAGQueryResponse(
            query=query,
            answer=no_evidence_msg,
            grounded=False,
            citations=[],
            model=cfg.llm_model,
            temperature=resolved_temp,
            tokens=TokenStats(
                estimated_input_tokens=query_tokens,
                context_original_tokens=0,
                context_final_tokens=0,
                context_truncated=False,
                llm_usage={},
            ),
        )

    context_budget = max(256, total_budget - query_tokens - count_tokens(RAG_SYSTEM_PROMPT) - 100)
    built = build_rag_context(filtered_hits, max_context_tokens=context_budget)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            (
                "human",
                "Retrieved Sources:\n{context}\n\n"
                "Question:\n{question}\n\n"
                "Provide a clear, grounded answer with inline [Source N] citations:",
            ),
        ]
    )

    model = build_chat_model(
        settings=cfg,
        temperature=resolved_temp,
        max_tokens=max_tokens,
    )
    ai_msg = (prompt | model).invoke({"context": built.context_text, "question": query})
    usage = dict(getattr(ai_msg, "usage_metadata", None) or {})

    return RAGQueryResponse(
        query=query,
        answer=str(ai_msg.content),
        grounded=True,
        citations=built.citations,
        model=cfg.llm_model,
        temperature=resolved_temp,
        tokens=TokenStats(
            estimated_input_tokens=query_tokens + built.final_tokens,
            context_original_tokens=built.original_tokens,
            context_final_tokens=built.final_tokens,
            context_truncated=built.truncated,
            llm_usage=usage,
        ),
    )
