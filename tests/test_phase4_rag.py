"""Unit tests for Phase 4 RAG context construction and citation alignment."""

import unittest
from unittest.mock import patch

from backend.schemas.documents import VectorSearchHit
from backend.services.rag_service import answer_with_rag, build_rag_context


def _make_hit(idx: int, content: str, score: float = 0.85) -> VectorSearchHit:
    return VectorSearchHit(
        chunk_id=idx,
        document_id=f"doc-{idx}",
        filename=f"doc_{idx}.pdf",
        file_type="pdf",
        chunk_index=idx - 1,
        page_number=idx,
        section_title=f"Page {idx}",
        similarity_score=score,
        content=content,
    )


class TestRAGContextBuilder(unittest.TestCase):
    """Tests for context assembly and source citation alignment."""

    def test_empty_hits_returns_empty_context(self) -> None:
        built = build_rag_context([], max_context_tokens=1000)
        self.assertEqual(built.context_text, "")
        self.assertEqual(built.citations, [])
        self.assertFalse(built.truncated)

    def test_build_rag_context_aligns_citations_and_respects_budget(self) -> None:
        hits = [
            _make_hit(1, "First passage about enterprise security policy."),
            _make_hit(2, " ".join(["Second long passage"] * 80)),
        ]
        built = build_rag_context(hits, max_context_tokens=60)
        self.assertTrue(built.truncated)
        self.assertEqual(len(built.citations), 1)
        self.assertEqual(built.citations[0].citation_id, 1)
        self.assertIn("[Source 1]", built.context_text)
        self.assertNotIn("[Source 2]", built.context_text)

    def test_answer_with_rag_returns_ungrounded_when_below_threshold(self) -> None:
        low_score_hits = [_make_hit(1, "Irrelevant snippet", score=0.05)]
        with patch("backend.services.rag_service.similarity_search", return_value=low_score_hits):
            res = answer_with_rag(
                db=None,  # type: ignore[arg-type]
                query="What is the Q4 travel budget?",
                min_similarity=0.3,
            )
        self.assertFalse(res.grounded)
        self.assertEqual(res.citations, [])
        self.assertIn("could not find relevant supporting passages", res.answer.lower())


if __name__ == "__main__":
    unittest.main()
