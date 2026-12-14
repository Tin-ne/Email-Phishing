"""
Bộ định tuyến phân tầng 3 luồng (Cascaded Router):
1. `SAFE_FAST_PATH` (`P_Tier1 < t_low` & không có cờ kỹ thuật nghiêm trọng):
   -> Kết luận ngay `SAFE`, bỏ qua LLM Tầng 2 để tối ưu chi phí API và độ trễ (~0.1–0.3s).
2. `GRAY_ZONE_ANALYZE` (`t_low <= P_Tier1 <= t_high` HOẶC bị nâng mức do cảnh báo kỹ thuật Header/Prompt Injection):
   -> Kích hoạt Gemini Tầng 2 ở chế độ Phân tích thẩm định (cho phép hiệu chỉnh nhãn cuối).
3. `HIGH_RISK_EXPLAIN` (`P_Tier1 > t_high`):
   -> KHÓA CỨNG nhãn cuối = `PHISHING`, kích hoạt Gemini Tầng 2 ở chế độ Giải thích bằng chứng.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score

from src.security_auditor import SecurityAuditReport


@dataclass
class RoutingDecision:
    route_name: str               # "SAFE_FAST_PATH" | "GRAY_ZONE_ANALYZE" | "HIGH_RISK_EXPLAIN"
    invoke_tier2_llm: bool
    llm_mode: Optional[str]       # None | "analyze_gray_zone" | "explain_high_risk"
    locked_final_label: Optional[str]  # "SAFE" | "PHISHING" | None (cho phép LLM quyết định trong vùng xám)
    escalated_by_audit: bool
    reason_vi: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "route_name": self.route_name,
            "invoke_tier2_llm": self.invoke_tier2_llm,
            "llm_mode": self.llm_mode,
            "locked_final_label": self.locked_final_label,
            "escalated_by_audit": self.escalated_by_audit,
            "reason_vi": self.reason_vi,
        }


class CascadedRouter:
    """Bộ định tuyến quyết định luồng xử lý dựa trên xác suất `P_Tier1` và `SecurityAuditReport`."""

    def __init__(self, routing_config: Dict[str, Any]) -> None:
        r_cfg = routing_config.get("router", {})
        self.t_low: float = float(r_cfg.get("t_low", 0.25))
        self.t_high: float = float(r_cfg.get("t_high", 0.75))
        self.escalate_on_critical_audit: bool = bool(r_cfg.get("escalate_on_critical_audit", True))

        if not (0.0 < self.t_low < self.t_high < 1.0):
            raise ValueError(f"Ngưỡng định tuyến không hợp lệ: t_low={self.t_low}, t_high={self.t_high}")

    def route(
        self,
        p_tier1: float,
        audit_report: Optional[SecurityAuditReport] = None,
        force_llm: bool = False,
    ) -> RoutingDecision:
        """Đưa ra quyết định định tuyến cho 1 email."""
        has_critical_audit = bool(
            self.escalate_on_critical_audit and audit_report is not None and audit_report.should_escalate_router
        )

        # Luồng 3: Rủi ro cao -> Khóa cứng nhãn PHISHING, gọi LLM để sinh báo cáo giải thích
        if p_tier1 > self.t_high:
            return RoutingDecision(
                route_name="HIGH_RISK_EXPLAIN",
                invoke_tier2_llm=True,
                llm_mode="explain_high_risk",
                locked_final_label="PHISHING",
                escalated_by_audit=False,
                reason_vi=(
                    f"Xác suất Tầng 1 rất cao (P_Tier1 = {p_tier1:.2%} > {self.t_high:.0%}). "
                    "Hệ thống khóa cứng nhãn PHISHING và gọi LLM Tầng 2 để trích xuất giải thích có dẫn chứng."
                ),
            )

        # Luồng 2: Vùng xám (Gray Zone)
        if self.t_low <= p_tier1 <= self.t_high:
            return RoutingDecision(
                route_name="GRAY_ZONE_ANALYZE",
                invoke_tier2_llm=True,
                llm_mode="analyze_gray_zone",
                locked_final_label=None,
                escalated_by_audit=has_critical_audit,
                reason_vi=(
                    f"Email nằm trong Vùng xám ({self.t_low:.0%} <= P_Tier1 = {p_tier1:.2%} <= {self.t_high:.0%}). "
                    "Kích hoạt Gemini Tầng 2 thẩm định sâu ngữ cảnh + SHAP + Header."
                ),
            )

        # Trường hợp P_Tier1 < t_low nhưng phát hiện cờ nguy hiểm ở tầng Header/MIME/Prompt Injection
        if has_critical_audit or force_llm:
            return RoutingDecision(
                route_name="GRAY_ZONE_ANALYZE",
                invoke_tier2_llm=True,
                llm_mode="analyze_gray_zone",
                locked_final_label=None,
                escalated_by_audit=has_critical_audit,
                reason_vi=(
                    f"Mặc dù P_Tier1 thấp ({p_tier1:.2%} < {self.t_low:.0%}), bộ kiểm định kỹ thuật phát hiện "
                    "cảnh báo CRITICAL (SPF/DKIM/Spoofing/Attachment/Prompt Injection) nên tự động đẩy lên Tầng 2."
                ),
            )

        # Luồng 1: An toàn rõ ràng -> Bỏ qua LLM
        return RoutingDecision(
            route_name="SAFE_FAST_PATH",
            invoke_tier2_llm=False,
            llm_mode=None,
            locked_final_label="SAFE",
            escalated_by_audit=False,
            reason_vi=(
                f"Xác suất Tầng 1 thấp (P_Tier1 = {p_tier1:.2%} < {self.t_low:.0%}) và không có cảnh báo kỹ thuật nghiêm trọng. "
                "Trả kết quả AN TOÀN ngay lập tức (bỏ qua LLM để tiết kiệm chi phí & độ trễ)."
            ),
        )


def search_optimal_thresholds(
    y_true: np.ndarray,
    p_tier1: np.ndarray,
    max_gray_zone_ratio: float = 0.20,
    target_fast_safe_precision: float = 0.99,
) -> Dict[str, float]:
    """
    Tìm cặp ngưỡng `(t_low, t_high)` tối ưu trên tập Validation (`val.parquet`) sao cho:
    - Độ chính xác của luồng `SAFE_FAST_PATH` (`P < t_low`) đạt tối thiểu `target_fast_safe_precision` (ít bỏ lọt Phishing nhất).
    - Độ chính xác của vùng khóa nhãn `PHISHING` (`P > t_high`) cao nhất.
    - Tỷ lệ mẫu rơi vào Vùng xám (`t_low <= P <= t_high`) không vượt quá `max_gray_zone_ratio` để tiết kiệm chi phí gọi API.
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(p_tier1, dtype=float)

    best_pair: Tuple[float, float] = (0.25, 0.75)
    best_score = -1.0

    for t_low in np.round(np.arange(0.05, 0.46, 0.05), 2):
        safe_mask = p_arr < t_low
        if safe_mask.sum() == 0:
            continue
        safe_npv = float((y_arr[safe_mask] == 0).mean())
        if safe_npv < target_fast_safe_precision:
            continue

        for t_high in np.round(np.arange(0.55, 0.96, 0.05), 2):
            if t_high <= t_low:
                continue
            gray_ratio = float(((p_arr >= t_low) & (p_arr <= t_high)).mean())
            if gray_ratio > max_gray_zone_ratio:
                continue

            high_mask = p_arr > t_high
            if high_mask.sum() == 0:
                continue
            high_ppv = float((y_arr[high_mask] == 1).mean())

            # Điểm mục tiêu ưu tiên độ tin cậy 2 biên + tiết kiệm tỷ lệ gọi vùng xám
            base_f1 = float(f1_score(y_arr, (p_arr >= 0.5).astype(int), zero_division=0))
            score = 0.45 * safe_npv + 0.45 * high_ppv + 0.10 * base_f1 - 0.05 * gray_ratio
            if score > best_score:
                best_score = score
                best_pair = (float(t_low), float(t_high))

    t_l, t_h = best_pair
    gray_frac = float(((p_arr >= t_l) & (p_arr <= t_h)).mean())
    high_frac = float((p_arr > t_h).mean())
    safe_frac = float((p_arr < t_l).mean())
    return {
        "t_low": t_l,
        "t_high": t_h,
        "safe_fast_ratio": round(safe_frac, 4),
        "gray_zone_ratio": round(gray_frac, 4),
        "high_risk_ratio": round(high_frac, 4),
        "llm_call_ratio": round(gray_frac + high_frac, 4),
    }
