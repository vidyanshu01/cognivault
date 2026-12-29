"""Pydantic schemas for Phase 6 RAG evaluation."""

from pydantic import BaseModel, Field

from backend.schemas.rag import Citation


class RAGEvalRequest(BaseModel):
    """Evaluate either a live RAG query or an already-generated response."""

    query: str = Field(..., min_length=1, max_length=8000)
    answer: str | None = Field(
        default=None,
        description="Optional existing answer. If omitted, Cognivault runs RAG first.",
    )
    citations: list[Citation] | None = Field(default=None)
    expected_keywords: list[str] = Field(
        default_factory=list,
        description="Optional expected keywords/facts to measure context & answer recall.",
    )
    run_llm_judge: bool = Field(
        default=True,
        description="Whether to invoke Gemini as an LLM judge for faithfulness and relevance.",
    )
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)


class JudgeScores(BaseModel):
    """LLM-as-a-Judge evaluation rubric scores."""

    faithfulness_score: int = Field(..., ge=1, le=5)
    relevance_score: int = Field(..., ge=1, le=5)
    citation_accuracy_score: int = Field(..., ge=1, le=5)
    reasoning: str


class DeterministicMetrics(BaseModel):
    """Fast, deterministic retrieval and grounding metrics."""

    retrieved_count: int
    avg_similarity: float
    cited_source_ids: list[int] = Field(default_factory=list)
    invalid_citation_ids: list[int] = Field(default_factory=list)
    citation_coverage: float
    keyword_recall_context: float | None = None
    keyword_recall_answer: float | None = None


class RAGEvalResponse(BaseModel):
    """Combined deterministic and LLM-judge evaluation report."""

    query: str
    answer: str
    grounded: bool
    citations: list[Citation] = Field(default_factory=list)
    deterministic: DeterministicMetrics
    judge: JudgeScores | None = None
