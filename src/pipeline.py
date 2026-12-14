"""
Luồng tích hợp đầu-cuối 100% Offline (End-to-End On-Premise Cascaded Inference Pipeline):
Input (`.eml` hoặc Văn bản)
  ──► `eml_parser`
  ──► `feature_extractor` (15 đặc trưng) + `security_auditor` (SPF/DKIM/Spoofing/Attachment/Injection)
  ──► `tier1_xlmr` (`P_XLMR` chạy trên CPU ~0.1s để nhường trọn 6GB VRAM cho Qwen 7B)
  ──► `tier1_lgbm` (`P_Tier1` + Top-K SHAP)
  ──► `router` (Safe Fast-Path / Gray Zone Analyze / High Risk Explain)
  ──► `tier2_llm` (Qwen2.5-7B Cục bộ qua Ollama + XML Nonce Sandbox + Structured JSON Schema)
  ──► `evidence_verifier` (Đối chiếu trích dẫn nguyên văn + cưỡng chế khóa nhãn an toàn)
  ──► `PipelineResult` tổng hợp phục vụ đánh giá thực nghiệm & giao diện Web Gradio.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.eml_parser import ParsedEmail, parse_eml_bytes, parse_eml_file, parse_raw_text_input
from src.evidence_verifier import EvidenceVerifier, VerificationReport
from src.feature_extractor import extract_structural_features
from src.router import CascadedRouter, RoutingDecision
from src.security_auditor import SecurityAuditReport, audit_email
from src.tier1_lgbm import LGBMStackingClassifier, ShapContribution, build_shap_figure
from src.tier1_xlmr import XLMRPhishingClassifier
from src.tier2_llm import OllamaTier2Client
from src.utils import get_project_root, load_all_configs


@dataclass
class PipelineResult:
    final_label: str                       # "PHISHING" | "SAFE"
    risk_level: str                        # "LOW" | "MEDIUM", "HIGH", "CRITICAL"
    p_xlmr: float
    p_tier1: float
    structural_features: Dict[str, float]
    top_shap: List[ShapContribution]
    security_audit: SecurityAuditReport
    routing_decision: RoutingDecision
    tier2_invoked: bool
    tier2_output: Optional[Dict[str, Any]]
    verification_report: Optional[VerificationReport]
    prompt_injection_detected: bool
    is_tier1_fully_trained: bool
    latency_tier1_ms: float
    latency_tier2_ms: float
    latency_total_ms: float
    parsed_email: ParsedEmail

    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_label": self.final_label,
            "risk_level": self.risk_level,
            "p_xlmr": round(float(self.p_xlmr), 4),
            "p_tier1": round(float(self.p_tier1), 4),
            "structural_features": self.structural_features,
            "top_shap": [s.to_dict() for s in self.top_shap],
            "security_audit": self.security_audit.to_dict(),
            "routing_decision": self.routing_decision.to_dict(),
            "tier2_invoked": self.tier2_invoked,
            "tier2_output": self.tier2_output,
            "verification_report": self.verification_report.to_dict() if self.verification_report else None,
            "prompt_injection_detected": self.prompt_injection_detected,
            "is_tier1_fully_trained": self.is_tier1_fully_trained,
            "latency_tier1_ms": round(float(self.latency_tier1_ms), 2),
            "latency_tier2_ms": round(float(self.latency_tier2_ms), 2),
            "latency_total_ms": round(float(self.latency_total_ms), 2),
        }


class PhishingTieredPipeline:
    """Bộ điều phối trung tâm 100% Offline kết nối Tầng 1, Router, Kiểm định Header và Tầng 2 Qwen 7B (Ollama)."""

    def __init__(
        self,
        project_root: Optional[Path] = None,
        allow_untrained_fallback: bool = True,
    ) -> None:
        self.project_root = project_root or get_project_root()
        self.model_config, self.routing_config = load_all_configs(self.project_root)

        self.xlmr = XLMRPhishingClassifier(
            self.model_config,
            project_root=self.project_root,
            allow_untrained_fallback=allow_untrained_fallback,
        )
        self.lgbm = LGBMStackingClassifier(
            self.model_config,
            project_root=self.project_root,
            allow_untrained_fallback=allow_untrained_fallback,
        )
        self.router = CascadedRouter(self.routing_config)
        self.tier2_llm = OllamaTier2Client(
            self.routing_config,
            project_root=self.project_root,
        )

        ver_cfg = self.routing_config.get("verifier", {})
        self.verifier = EvidenceVerifier(
            fuzzy_threshold=float(ver_cfg.get("fuzzy_match_threshold", 0.85)),
            min_quote_chars=int(ver_cfg.get("min_quote_chars", 6)),
        )
        self.risky_exts = self.routing_config.get("security_audit", {}).get("risky_attachment_extensions")

    def run_on_parsed_email(
        self,
        parsed: ParsedEmail,
        model_override: Optional[str] = None,
        ollama_url_override: Optional[str] = None,
        force_llm: bool = False,
        disable_llm: bool = False,
    ) -> PipelineResult:
        """Thực thi toàn bộ luồng phân tích trên đối tượng `ParsedEmail`."""
        t_start = time.perf_counter()

        # Bước 1: Kiểm định kỹ thuật Header/MIME + Trích xuất 15 đặc trưng cấu trúc
        audit_report = audit_email(parsed, risky_extensions=self.risky_exts)
        structural_feats = extract_structural_features(parsed)

        # Bước 2: Suy luận XLM-RoBERTa (trên CPU) & LightGBM + SHAP (16 đặc trưng)
        p_xlmr = self.xlmr.predict_single(parsed.subject, parsed.body_text or parsed.raw_body_for_features)
        p_tier1, top_shap, _ = self.lgbm.predict_and_explain_single(p_xlmr, structural_feats)
        is_trained = bool(self.xlmr.is_trained_model and self.lgbm.is_trained_model)

        # Bước 3: Định tuyến phân tầng (Router)
        decision = self.router.route(p_tier1=p_tier1, audit_report=audit_report, force_llm=force_llm)
        t_after_tier1 = time.perf_counter()
        tier1_ms = (t_after_tier1 - t_start) * 1000.0

        # Bước 4: Tầng 2 (Qwen2.5-7B Local Ollama + Evidence Verifier) nếu Router kích hoạt
        tier2_invoked = bool(decision.invoke_tier2_llm and not disable_llm)
        tier2_output: Optional[Dict[str, Any]] = None
        verification_report: Optional[VerificationReport] = None
        tier2_ms = 0.0

        if tier2_invoked and decision.llm_mode is not None:
            t_llm_start = time.perf_counter()
            tier2_output = self.tier2_llm.analyze(
                mode=decision.llm_mode,
                parsed_email=parsed,
                p_xlmr=p_xlmr,
                p_tier1=p_tier1,
                shap_items=top_shap,
                audit_report=audit_report,
                model_override=model_override,
                base_url_override=ollama_url_override,
            )
            verification_report = self.verifier.verify(
                evidence_quotes=tier2_output.get("evidence_quotes", []),
                parsed_email=parsed,
            )
            tier2_ms = (time.perf_counter() - t_llm_start) * 1000.0

        # Bước 5: Chốt kết luận cuối cùng & cưỡng chế an toàn (Hard-Lock Enforcement)
        if decision.locked_final_label is not None:
            final_label = decision.locked_final_label
            if tier2_output is not None:
                tier2_output["final_label"] = final_label
        elif tier2_output is not None:
            final_label = str(tier2_output.get("final_label", "PHISHING" if p_tier1 >= 0.5 else "SAFE"))
        else:
            final_label = "PHISHING" if p_tier1 >= 0.5 else "SAFE"

        if final_label == "SAFE":
            risk_level = "LOW" if p_tier1 < self.router.t_low and audit_report.warning_count == 0 else "MEDIUM"
        else:
            if p_tier1 >= 0.90 or audit_report.critical_count >= 2:
                risk_level = "CRITICAL"
            elif tier2_output and tier2_output.get("risk_level") in {"HIGH", "CRITICAL"}:
                risk_level = str(tier2_output["risk_level"])
            else:
                risk_level = "HIGH"

        pi_detected = bool(
            audit_report.prompt_injection_suspected
            or (tier2_output is not None and tier2_output.get("prompt_injection_detected", False))
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return PipelineResult(
            final_label=final_label,
            risk_level=risk_level,
            p_xlmr=p_xlmr,
            p_tier1=p_tier1,
            structural_features=structural_feats,
            top_shap=top_shap,
            security_audit=audit_report,
            routing_decision=decision,
            tier2_invoked=tier2_invoked,
            tier2_output=tier2_output,
            verification_report=verification_report,
            prompt_injection_detected=pi_detected,
            is_tier1_fully_trained=is_trained,
            latency_tier1_ms=tier1_ms,
            latency_tier2_ms=tier2_ms,
            latency_total_ms=total_ms,
            parsed_email=parsed,
        )

    def predict_eml_file(
        self,
        eml_path: Path | str,
        model_override: Optional[str] = None,
        ollama_url_override: Optional[str] = None,
        force_llm: bool = False,
    ) -> PipelineResult:
        parsed = parse_eml_file(eml_path)
        return self.run_on_parsed_email(
            parsed,
            model_override=model_override,
            ollama_url_override=ollama_url_override,
            force_llm=force_llm,
        )

    def predict_eml_bytes(
        self,
        raw_bytes: bytes,
        model_override: Optional[str] = None,
        ollama_url_override: Optional[str] = None,
        force_llm: bool = False,
    ) -> PipelineResult:
        parsed = parse_eml_bytes(raw_bytes)
        return self.run_on_parsed_email(
            parsed,
            model_override=model_override,
            ollama_url_override=ollama_url_override,
            force_llm=force_llm,
        )

    def predict_text(
        self,
        subject: str,
        body: str,
        sender: str = "",
        receiver: str = "",
        model_override: Optional[str] = None,
        ollama_url_override: Optional[str] = None,
        force_llm: bool = False,
    ) -> PipelineResult:
        parsed = parse_raw_text_input(subject=subject, body=body, sender=sender, receiver=receiver)
        return self.run_on_parsed_email(
            parsed,
            model_override=model_override,
            ollama_url_override=ollama_url_override,
            force_llm=force_llm,
        )

    def render_shap_plot(self, result: PipelineResult):
        """Sinh biểu đồ matplotlib SHAP từ kết quả suy luận."""
        return build_shap_figure(result.top_shap, result.p_tier1)
