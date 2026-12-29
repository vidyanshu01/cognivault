"""Unit tests for Phase 2 token management, prompt templates, and structured schemas."""

import unittest

from backend.schemas.llm import (
    InsightExtractionOutput,
    ReportStructuredOutput,
    SummaryStructuredOutput,
)
from backend.services.prompt_templates import get_prompt_template, list_prompt_templates
from backend.services.token_manager import count_tokens, fit_text_to_token_budget


class TestTokenManager(unittest.TestCase):
    """Tests for token counting and truncation budgeting."""

    def test_count_tokens_empty_and_non_empty(self) -> None:
        self.assertEqual(count_tokens(""), 0)
        self.assertGreater(count_tokens("Hello enterprise knowledge assistant"), 0)

    def test_fit_text_within_budget_not_truncated(self) -> None:
        text = "Short enterprise summary text."
        res = fit_text_to_token_budget(text, max_tokens=100)
        self.assertFalse(res.truncated)
        self.assertEqual(res.text, text)
        self.assertEqual(res.original_tokens, res.final_tokens)

    def test_fit_text_exceeding_budget_truncates(self) -> None:
        text = " ".join(["enterprise"] * 300)
        res = fit_text_to_token_budget(text, max_tokens=40)
        self.assertTrue(res.truncated)
        self.assertLessEqual(res.final_tokens, 40)
        self.assertGreater(res.original_tokens, res.final_tokens)

    def test_fit_text_invalid_budget_raises(self) -> None:
        with self.assertRaises(ValueError):
            fit_text_to_token_budget("abc", max_tokens=0)


class TestPromptTemplates(unittest.TestCase):
    """Tests for prompt template registry."""

    def test_list_and_get_templates(self) -> None:
        items = list_prompt_templates()
        names = {item["name"] for item in items}
        self.assertIn("qa", names)
        self.assertIn("summarize_short", names)
        self.assertIn("report", names)

        qa_spec = get_prompt_template("qa")
        prompt = qa_spec.build()
        messages = prompt.format_messages(context="Doc A", input="What is X?")
        self.assertEqual(len(messages), 2)
        self.assertIn("Doc A", messages[1].content)

    def test_unknown_template_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            get_prompt_template("non_existent_template")


class TestStructuredSchemas(unittest.TestCase):
    """Tests for Pydantic structured output models."""

    def test_insight_schema_validation(self) -> None:
        model = InsightExtractionOutput.model_validate(
            {
                "title": "Q4 Review",
                "executive_summary": "Revenue grew 12% YoY.",
                "key_points": ["Growth driven by enterprise tier"],
                "action_items": [
                    {"task": "Expand APAC support", "owner_role": "Ops", "priority": "high"}
                ],
                "risks_or_gaps": ["Limited Q1 forecast data"],
                "confidence_level": "high",
            }
        )
        self.assertEqual(model.action_items[0].priority, "high")

    def test_summary_and_report_schemas(self) -> None:
        summary = SummaryStructuredOutput(
            title="Policy Brief",
            summary="Updated travel reimbursement guidelines.",
            bullet_highlights=["Max hotel cap updated"],
            topics=["HR", "Finance"],
        )
        report = ReportStructuredOutput(
            title="Annual Security Audit",
            executive_summary="Zero critical findings.",
            sections=[{"heading": "Scope", "content": "All cloud services.", "key_metrics": ["99.9%"]}],
            recommendations=["Enable hardware keys"],
            conclusion="Posture is strong.",
        )
        self.assertEqual(summary.topics, ["HR", "Finance"])
        self.assertEqual(report.sections[0].heading, "Scope")


if __name__ == "__main__":
    unittest.main()
