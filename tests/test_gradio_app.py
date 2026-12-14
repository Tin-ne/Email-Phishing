"""Kiểm tra nguồn lý giải Qwen và hợp đồng đầu vào của giao diện."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr

from app import gradio_app as ui
from src.evidence_verifier import VerificationReport, VerifiedQuote


def make_result(engine="ollama/qwen2.5:7b", invoked=True):
    verified = VerifiedQuote(
        "Subject", "Verify your password", "Yêu cầu xác minh mật khẩu.",
        True, "EXACT", 1.0,
    )
    unverified = VerifiedQuote(
        "Body", "Invented quote", "Không có trong thư.",
        False, "UNVERIFIED", 0.0,
    )
    return SimpleNamespace(
        final_label="PHISHING",
        tier2_invoked=invoked,
        tier2_output={"llm_used_model": engine, "summary_vi": "Phần lý giải thử nghiệm."},
        verification_report=VerificationReport(
            total_quotes=2, verified_quotes=1, unverified_quotes=1,
            faithfulness_score=0.5, items=[verified, unverified],
        ),
        prompt_injection_detected=False,
        is_tier1_fully_trained=True,
    )


class QwenAttributionTests(unittest.TestCase):
    def test_only_verified_qwen_quotes_appear_as_evidence(self):
        self.assertEqual(
            ui._qwen_evidence_rows(make_result()),
            [["Tiêu đề", "Verify your password", "Yêu cầu xác minh mật khẩu."]],
        )

    def test_qwen_cache_preserves_attribution(self):
        result = make_result("ollama/qwen2.5:3b")
        result.tier2_output["from_cache"] = True
        self.assertEqual(len(ui._qwen_evidence_rows(result)), 1)

    def test_rules_are_never_presented_as_qwen_explanations(self):
        result = make_result("offline_rule_fallback")
        self.assertEqual(ui._qwen_evidence_rows(result), [])
        conclusion = ui._format_conclusion(result)
        self.assertIn("Qwen chưa khả dụng", conclusion)
        self.assertNotIn(result.tier2_output["summary_vi"], conclusion)

    def test_unknown_or_other_engines_are_not_attributed_to_qwen(self):
        for engine in ["", "gemini", "ollama/llama3", "offline_rule_fallback"]:
            with self.subTest(engine=engine):
                self.assertEqual(ui._qwen_evidence_rows(make_result(engine)), [])

    def test_skipped_tier2_has_no_qwen_evidence(self):
        self.assertEqual(ui._qwen_evidence_rows(make_result(invoked=False)), [])

    def test_unverified_quotes_are_disclosed_in_conclusion(self):
        self.assertIn("chưa xác minh", ui._format_conclusion(make_result()))


class AnalysisInputTests(unittest.TestCase):
    @patch.object(ui, "get_pipeline")
    def test_empty_input_does_not_load_models(self, get_pipeline):
        for call in [lambda: ui.analyze_text_handler(" ", "\n"),
                     lambda: ui.analyze_eml_handler(None),
                     lambda: ui.analyze_eml_handler("missing.eml"),
                     lambda: ui.analyze_eml_handler(__file__)]:
            with self.assertRaises(gr.Error):
                call()
        get_pipeline.assert_not_called()

    @patch.object(ui, "_present_result")
    @patch.object(ui, "get_pipeline")
    def test_text_keeps_pipeline_defaults(self, get_pipeline, present):
        pipe = get_pipeline.return_value
        ui.analyze_text_handler("Tiêu đề", "Nội dung email")
        pipe.predict_text.assert_called_once_with(
            subject="Tiêu đề", body="Nội dung email",
        )
        present.assert_called_once_with(pipe, pipe.predict_text.return_value)


if __name__ == "__main__":
    unittest.main()
