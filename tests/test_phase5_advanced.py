"""Unit tests for Phase 5 conversation contextualization, tools, and report rendering."""

import json
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from backend.core.config import Settings
from backend.schemas.documents import VectorSearchHit
from backend.schemas.llm import ReportSection, ReportStructuredOutput
from backend.schemas.rag import Citation
from backend.services.agent_tools import _build_knowledge_tools, _run_gemini_native_tools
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

    def test_gemini_native_tool_loop_preserves_thought_signature(self) -> None:
        cfg = Settings(llm_api_key="test-key", llm_model="gemini-2.5-flash")
        dummy_tool = MagicMock()
        dummy_tool.invoke.return_value = json.dumps([{"filename": "policy.txt"}])

        turn1 = MagicMock(status_code=200)
        turn1.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "thoughtSignature": "sig-xyz-123",
                                "functionCall": {"name": "list_knowledge_documents", "args": {}},
                            }
                        ],
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
        }
        turn2 = MagicMock(status_code=200)
        turn2.json.return_value = {
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": "Indexed: policy.txt"}]}}
            ],
            "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 6, "totalTokenCount": 26},
        }

        sent_payloads: list[dict] = []

        def fake_post(_url, headers=None, json=None):
            sent_payloads.append(json)
            return turn1 if len(sent_payloads) == 1 else turn2

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.post.side_effect = fake_post

        with patch("backend.services.agent_tools.httpx.Client", return_value=mock_client):
            answer, traces, usage = _run_gemini_native_tools(
                cfg=cfg,
                query="List docs",
                history=[],
                tool_map={"list_knowledge_documents": dummy_tool},
                temperature=0.1,
                max_tokens=256,
                max_iterations=4,
            )

        self.assertEqual(answer, "Indexed: policy.txt")
        self.assertEqual(len(traces), 1)
        self.assertEqual(usage["total_tokens"], 26)
        # Verify thoughtSignature was preserved verbatim in turn 2 history
        model_turn_in_req2 = sent_payloads[1]["contents"][1]
        self.assertEqual(model_turn_in_req2["parts"][0]["thoughtSignature"], "sig-xyz-123")


if __name__ == "__main__":
    unittest.main()
