"""Unit tests for Phase 5 conversation contextualization, tools, and report rendering."""

import json
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from backend.schemas.documents import VectorSearchHit
from backend.schemas.llm import ReportSection, ReportStructuredOutput
from backend.schemas.rag import Citation
from backend.services.agent_tools import _build_knowledge_tools
from backend.services.rag_service import _build_retrieval_query
from backend.services.report_service import render_report_markdown


class TestMemoryContextualization(unittest.TestCase):
    """Tests for follow-up query enrichment using conversation history."""

    def test_short_followup_enriched_with_previous_question(self) -> None:
        history = [
            HumanMessage(content="What is the Q4 travel reimbursement cap?"),
            AIMessage(content="The cap is $250 per night."),
        ]
        enriched = _build_retrieval_query("What about meals?", history)
        self.assertIn("Q4 travel reimbursement cap", enriched)
        self.assertIn("What about meals?", enriched)

    def test_long_standalone_query_not_altered(self) -> None:
        history = [HumanMessage(content="Previous topic")]
        query = "Explain the full enterprise security incident response policy and escalation SLA matrix."
        self.assertEqual(_build_retrieval_query(query, history), query)


class TestReportMarkdown(unittest.TestCase):
    """Tests for structured report Markdown rendering."""

    def test_render_report_markdown_includes_sections_and_citations(self) -> None:
        report = ReportStructuredOutput(
            title="Q4 Operations Review",
            executive_summary="Operations exceeded SLA targets.",
            sections=[
                ReportSection(
                    heading="Reliability",
                    content="Uptime reached 99.95%.",
                    key_metrics=["99.95% uptime"],
                )
            ],
            recommendations=["Automate failover drills"],
            conclusion="System reliability is strong.",
        )
        citations = [
            Citation(
                citation_id=1,
                document_id="d1",
                chunk_id=10,
                filename="ops_q4.pdf",
                file_type="pdf",
                chunk_index=0,
                page_number=2,
                section_title="Page 2",
                similarity_score=0.91,
                snippet="Uptime reached 99.95%.",
            )
        ]
        md = render_report_markdown(report, citations)
        self.assertIn("# Q4 Operations Review", md)
        self.assertIn("## Reliability", md)
        self.assertIn("99.95% uptime", md)
        self.assertIn("[Source 1]", md)
        self.assertIn("Cognivault AI", md)


class TestAgentTools(unittest.TestCase):
    """Tests for knowledge base tool invocation and citation tracking."""

    def test_search_tool_collects_deduplicated_citations(self) -> None:
        collected: list[Citation] = []
        seen: set[int] = set()
        tools = _build_knowledge_tools(db=None, collected_citations=collected, seen_chunk_ids=seen)  # type: ignore[arg-type]
        search_tool = next(t for t in tools if t.name == "search_documents_semantic")

        fake_hit = VectorSearchHit(
            chunk_id=42,
            document_id="doc-1",
            filename="handbook.pdf",
            file_type="pdf",
            chunk_index=3,
            page_number=4,
            section_title="Page 4",
            similarity_score=0.88,
            content="Employees receive 20 days of PTO.",
        )
        with patch("backend.services.agent_tools.similarity_search", return_value=[fake_hit]):
            out1 = json.loads(search_tool.invoke({"query": "PTO policy", "top_k": 3}))
            out2 = json.loads(search_tool.invoke({"query": "paid time off", "top_k": 3}))

        self.assertEqual(len(collected), 1)
        self.assertEqual(out1[0]["source"], "[Source 1]")
        self.assertEqual(out2[0]["source"], "[Source 1]")


if __name__ == "__main__":
    unittest.main()
