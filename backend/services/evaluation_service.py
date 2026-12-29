"""Phase 6 RAG evaluation service combining deterministic metrics and LLM-as-a-Judge."""

import json
import re

from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.schemas.evaluation import (
    DeterministicMetrics,
    JudgeScores,
    RAGEvalResponse,
)
from backend.schemas.rag import Citation
from backend.services.llm_client import _strip_json_fences, build_chat_model
from backend.services.rag_service import answer_with_rag

SOURCE_REF_PATTERN = re.compile(r"\[Source\s+(\d+)\]", flags=re.IGNORECASE)


def compute_deterministic_metrics(
    answer: str,
    citations: list[Citation],
    expected_keywords: list[str] | None = None,
) -> DeterministicMetrics:
    """Compute retrieval similarity, citation validity/coverage, and keyword recall."""
    retrieved_ids = {c.citation_id for c in citations}
    raw_matches = [int(m) for m in SOURCE_REF_PATTERN.findall(answer)]
    cited_ids = sorted(set(raw_matches))
    valid_cited = [cid for cid in cited_ids if cid in retrieved_ids]
    invalid_cited = [cid for cid in cited_ids if cid not in retrieved_ids]

    avg_sim = (
        round(sum(c.similarity_score for c in citations) / len(citations), 4)
        if citations
        else 0.0
    )
    coverage = (
        round(len(valid_cited) / len(retrieved_ids), 4)
        if retrieved_ids
        else 0.0
    )

    clean_keywords = [kw.strip().lower() for kw in (expected_keywords or []) if kw.strip()]
    kw_recall_ctx: float | None = None
    kw_recall_ans: float | None = None
    if clean_keywords:
        combined_ctx = " ".join(c.snippet.lower() for c in citations)
        ans_lower = answer.lower()
        ctx_hits = sum(1 for kw in clean_keywords if kw in combined_ctx)
        ans_hits = sum(1 for kw in clean_keywords if kw in ans_lower)
        kw_recall_ctx = round(ctx_hits / len(clean_keywords), 4)
        kw_recall_ans = round(ans_hits / len(clean_keywords), 4)

    return DeterministicMetrics(
        retrieved_count=len(citations),
        avg_similarity=avg_sim,
        cited_source_ids=cited_ids,
        invalid_citation_ids=invalid_cited,
        citation_coverage=coverage,
        keyword_recall_context=kw_recall_ctx,
        keyword_recall_answer=kw_recall_ans,
    )


def evaluate_with_llm_judge(
    query: str,
    answer: str,
    citations: list[Citation],
) -> JudgeScores:
    """Score faithfulness, relevance, and citation accuracy using Gemini as a judge."""
    cfg = get_settings()
    model = build_chat_model(settings=cfg, temperature=0.0, max_tokens=512)

    sources_block = (
        "\n\n".join(
            f"[Source {c.citation_id}] ({c.filename}, Page {c.page_number or '-'}):\n{c.snippet}"
            for c in citations
        )
        or "No source passages were retrieved."
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict RAG evaluator. Score the assistant answer from 1 (poor) to 5 (excellent) "
                "on faithfulness_score (no hallucinated claims outside sources), relevance_score "
                "(directly answers the query), and citation_accuracy_score ([Source N] markers match claims).",
            ),
            (
                "human",
                "Query:\n{query}\n\n"
                "Retrieved Sources:\n{sources}\n\n"
                "Assistant Answer:\n{answer}",
            ),
        ]
    )

    try:
        structured = model.with_structured_output(JudgeScores)
        return (prompt | structured).invoke(
            {"query": query, "sources": sources_block, "answer": answer}
        )
    except (ValueError, TypeError, NotImplementedError):
        schema_json = json.dumps(JudgeScores.model_json_schema(), indent=2)
        fallback_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Return ONLY valid JSON matching this schema:\n{schema_json}",
                ),
                (
                    "human",
                    "Query: {query}\n\nSources:\n{sources}\n\nAnswer:\n{answer}",
                ),
            ]
        )
        ai_msg = (fallback_prompt | model).invoke(
            {
                "schema_json": schema_json,
                "query": query,
                "sources": sources_block,
                "answer": answer,
            }
        )
        return JudgeScores.model_validate_json(_strip_json_fences(str(ai_msg.content)))


def run_rag_evaluation(
    db: Session,
    query: str,
    answer: str | None = None,
    citations: list[Citation] | None = None,
    expected_keywords: list[str] | None = None,
    run_llm_judge: bool = True,
    top_k: int | None = None,
    min_similarity: float | None = None,
) -> RAGEvalResponse:
    """Run deterministic and optional LLM-judge evaluation on a RAG query or response."""
    if answer is None:
        rag_res = answer_with_rag(
            db=db,
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
        )
        resolved_answer = rag_res.answer
        resolved_citations = rag_res.citations
        grounded = rag_res.grounded
    else:
        resolved_answer = answer
        resolved_citations = citations or []
        grounded = len(resolved_citations) > 0

    det_metrics = compute_deterministic_metrics(
        answer=resolved_answer,
        citations=resolved_citations,
        expected_keywords=expected_keywords,
    )

    judge_scores: JudgeScores | None = None
    if run_llm_judge:
        judge_scores = evaluate_with_llm_judge(
            query=query,
            answer=resolved_answer,
            citations=resolved_citations,
        )

    return RAGEvalResponse(
        query=query,
        answer=resolved_answer,
        grounded=grounded,
        citations=resolved_citations,
        deterministic=det_metrics,
        judge=judge_scores,
    )
