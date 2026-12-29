"""Phase 6 tests for deterministic RAG evaluation and FastAPI integration."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.db.session import get_db
from backend.main import app
from backend.schemas.rag import Citation
from backend.services.evaluation_service import compute_deterministic_metrics


class TestDeterministicEvaluation(unittest.TestCase):
    """Tests for citation coverage, validity, and keyword recall metrics."""

    def test_compute_metrics_tracks_valid_invalid_and_keywords(self) -> None:
        citations = [
            Citation(
                citation_id=1,
                document_id="d1",
                chunk_id=1,
                filename="policy.pdf",
                file_type="pdf",
                chunk_index=0,
                page_number=1,
                section_title="Page 1",
                similarity_score=0.9,
                snippet="All endpoints require MFA and TLS encryption.",
            ),
            Citation(
                citation_id=2,
                document_id="d1",
                chunk_id=2,
                filename="policy.pdf",
                file_type="pdf",
                chunk_index=1,
                page_number=2,
                section_title="Page 2",
                similarity_score=0.7,
                snippet="Backups run daily at midnight UTC.",
            ),
        ]
        answer = "Security policy mandates MFA and TLS encryption [Source 1]. See also [Source 9]."
        metrics = compute_deterministic_metrics(
            answer=answer,
            citations=citations,
            expected_keywords=["MFA", "encryption", "SSO"],
        )
        self.assertEqual(metrics.retrieved_count, 2)
        self.assertEqual(metrics.avg_similarity, 0.8)
        self.assertEqual(metrics.cited_source_ids, [1, 9])
        self.assertEqual(metrics.invalid_citation_ids, [9])
        self.assertEqual(metrics.citation_coverage, 0.5)
        self.assertAlmostEqual(metrics.keyword_recall_context or 0.0, 2 / 3, places=3)
        self.assertAlmostEqual(metrics.keyword_recall_answer or 0.0, 2 / 3, places=3)


class TestFastAPIIntegration(unittest.TestCase):
    """FastAPI endpoint & middleware verification without requiring external DB/LLM."""

    def setUp(self) -> None:
        def _dummy_db():
            yield None

        app.dependency_overrides[get_db] = _dummy_db
        with patch("backend.main.init_db"):
            self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_root_and_request_tracing_headers(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["brand"], "Cognivault AI")
        self.assertEqual(body["version"], "1.0.0")
        self.assertIn("X-Request-ID", resp.headers)
        self.assertIn("X-Process-Time-Ms", resp.headers)

    def test_templates_catalog_endpoint(self) -> None:
        resp = self.client.get("/api/v1/llm/templates")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        tpl_names = {t["name"] for t in data["templates"]}
        self.assertIn("qa", tpl_names)
        self.assertIn("report", tpl_names)
        schema_names = {s["name"] for s in data["structured_schemas"]}
        self.assertEqual(schema_names, {"insights", "summary", "report"})

    def test_upload_rejects_unsupported_file_type(self) -> None:
        resp = self.client.post(
            "/api/v1/documents/upload",
            files={"file": ("malware.exe", b"binary", "application/octet-stream")},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Unsupported file type", resp.json()["detail"])


if __name__ == "__main__":
    unittest.main()
