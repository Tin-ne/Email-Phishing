"""
Bước 04: Đánh giá toàn diện hệ thống phân tầng 2 tầng 100% Offline (Tầng 1 CPU + Qwen2.5-7B Local Ollama GPU),
kiểm thử chống Prompt Injection & chấm điểm độ trung thực trích dẫn (Faithfulness).
Xuất báo cáo ra `reports/llm_explanation_eval.csv` và `reports/ablation_results.json`.

Cách chạy từ thư mục gốc:
    python training/04_eval_ablation.py
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src.pipeline import PhishingTieredPipeline
from src.utils import load_feature_columns


def _calc_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None = None) -> dict:
    m = {
        "name": name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }
    if probs is not None:
        m["roc_auc"] = round(float(roc_auc_score(y_true, probs)), 4)
    return m


def main() -> None:
    gc.collect()
    pipe = PhishingTieredPipeline(project_root=PROJECT_ROOT, allow_untrained_fallback=True)
    status = pipe.tier2_llm.check_ollama_status()
    print("Trạng thái Tầng 2 (Ollama Local):", status["message_vi"])

    # 1. Đánh giá 7 tệp .eml mẫu (bao gồm ca Prompt Injection, Tiếng Việt & 2 ca BEC lèo lách 06/07)
    sample_dir = PROJECT_ROOT / "data" / "sample_eml"
    ground_truth_eml = {
        "01_benign_corporate.eml": "SAFE",
        "02_phishing_spoof_high_risk.eml": "PHISHING",
        "03_gray_zone_spear_phishing.eml": "PHISHING",
        "04_prompt_injection_attack.eml": "PHISHING",
        "05_vietnamese_bank_phishing.eml": "PHISHING",
        "06_evasive_bec_vendor_en.eml": "PHISHING",
        "07_evasive_corporate_hr_vi.eml": "PHISHING",
    }

    eval_rows = []
    print("\n=== 1. ĐÁNH GIÁ 7 TỆP .EML MẪU ===")
    for idx, eml_path in enumerate(sorted(sample_dir.glob("*.eml")), start=1):
        res = pipe.predict_eml_file(eml_path)
        ver = res.verification_report
        summary_txt = res.tier2_output.get("summary_vi", "") if res.tier2_output else "Fast-Path Safe (Bỏ qua LLM)"
        used_llm = res.tier2_output.get("llm_used_model", "skipped") if res.tier2_output else "skipped"
        row_item = {
            "sample_id": idx,
            "source_file": eml_path.name,
            "true_label": ground_truth_eml.get(eml_path.name, "UNKNOWN"),
            "p_xlmr": round(res.p_xlmr, 4),
            "p_tier1": round(res.p_tier1, 4),
            "route_name": res.routing_decision.route_name,
            "tier2_engine": used_llm,
            "final_label": res.final_label,
            "prompt_injection_detected": res.prompt_injection_detected,
            "total_quotes": ver.total_quotes if ver else 0,
            "verified_quotes": ver.verified_quotes if ver else 0,
            "faithfulness_score": round(ver.faithfulness_score, 4) if ver else 1.0,
            "latency_total_ms": round(res.latency_total_ms, 1),
            "summary_vi": summary_txt,
        }
        eval_rows.append(row_item)
        print(
            f"  [{idx}] {eml_path.name:34s} | True={row_item['true_label']:8s} -> Pred={res.final_label:8s} "
            f"| Route={res.routing_decision.route_name:18s} | Faithfulness={row_item['faithfulness_score']:.0%}"
        )

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_out = reports_dir / "llm_explanation_eval.csv"
    pd.DataFrame(eval_rows).to_csv(csv_out, index=False, encoding="utf-8-sig")
    print(f"Đã lưu bảng đánh giá giải thích LLM tại: {csv_out}")

    # 2. Đánh giá Ablation Study trên test.parquet
    test_parquet = PROJECT_ROOT / "data" / "processed" / "test.parquet"
    if not test_parquet.exists():
        print("Chưa có test.parquet — bỏ qua phần Ablation trên tập Test lớn.")
        return

    test_df = pd.read_parquet(test_parquet)
    feature_cols, _ = load_feature_columns(PROJECT_ROOT)
    y_all = test_df["label"].to_numpy(dtype=int)

    if "p_xlmr" not in test_df.columns:
        test_df["p_xlmr"] = pipe.xlmr.predict_proba(test_df["xlmr_text"].tolist(), batch_size=64)

    p_xlmr_all = test_df["p_xlmr"].to_numpy(dtype=float)
    p_tier1_all = pipe.lgbm.predict_proba(test_df[feature_cols])

    t_low, t_high = pipe.router.t_low, pipe.router.t_high
    fast_safe_mask = p_tier1_all < t_low
    gray_mask = (p_tier1_all >= t_low) & (p_tier1_all <= t_high)
    high_risk_mask = p_tier1_all > t_high

    print(f"\n=== 2. THỐNG KÊ PHÂN LUỒNG ROUTER TRÊN TẬP TEST ({len(test_df):,d} MẪU) ===")
    print(f" - Luồng 1 (SAFE_FAST_PATH, P < {t_low})     : {fast_safe_mask.sum():5,d} mẫu ({fast_safe_mask.mean():.2%})")
    print(f" - Luồng 2 (GRAY_ZONE_ANALYZE, {t_low}..{t_high}): {gray_mask.sum():5,d} mẫu ({gray_mask.mean():.2%})")
    print(f" - Luồng 3 (HIGH_RISK_EXPLAIN, P > {t_high})  : {high_risk_mask.sum():5,d} mẫu ({high_risk_mask.mean():.2%})")

    gray_indices = np.where(gray_mask)[0]
    rng = np.random.default_rng(42)
    eval_gray_idx = (
        rng.choice(gray_indices, size=min(50, len(gray_indices)), replace=False)
        if len(gray_indices) > 0
        else np.array([], dtype=int)
    )

    sys_preds_all = (p_tier1_all >= 0.5).astype(int).copy()
    gray_latencies = []
    print(f"\nĐang thẩm định {len(eval_gray_idx)} ca khó trong Vùng xám qua Tầng 2 (Qwen2.5-3B Local)...")
    for row_idx in eval_gray_idx:
        row = test_df.iloc[int(row_idx)]
        r = pipe.predict_text(subject=str(row["subject"]), body=str(row["body"]), sender=str(row["sender"]))
        sys_preds_all[int(row_idx)] = 1 if r.final_label == "PHISHING" else 0
        gray_latencies.append(r.latency_total_ms)

    gray_eval_summary = None
    if len(eval_gray_idx) > 0:
        y_g = y_all[eval_gray_idx]
        t1_g = (p_tier1_all[eval_gray_idx] >= 0.5).astype(int)
        t2_g = sys_preds_all[eval_gray_idx]
        gray_eval_summary = {
            "evaluated_gray_samples": int(len(eval_gray_idx)),
            "tier1_gray_zone_f1": round(float(f1_score(y_g, t1_g, zero_division=0)), 4),
            "tier2_qwen3b_gray_zone_f1": round(float(f1_score(y_g, t2_g, zero_division=0)), 4),
            "tier1_gray_zone_acc": round(float(accuracy_score(y_g, t1_g)), 4),
            "tier2_qwen3b_gray_zone_acc": round(float(accuracy_score(y_g, t2_g)), 4),
            "avg_tier2_latency_ms": round(float(np.mean(gray_latencies)), 2),
        }

    ablation_summary = {
        "architecture_mode": "100% Offline On-Premise (Tier 1 GPU FP16 + Qwen2.5-3B Local Ollama GPU)",
        "total_test_samples": int(len(test_df)),
        "router_distribution": {
            "safe_fast_path_ratio": round(float(fast_safe_mask.mean()), 4),
            "gray_zone_ratio": round(float(gray_mask.mean()), 4),
            "high_risk_ratio": round(float(high_risk_mask.mean()), 4),
        },
        "architectures": [
            _calc_metrics("1. XLM-RoBERTa Only (Text Branch)", y_all, (p_xlmr_all >= 0.5).astype(int), p_xlmr_all),
            _calc_metrics(
                "2. Tier 1 Hybrid Stacking (XLM-R + 15 Structural LightGBM)",
                y_all,
                (p_tier1_all >= 0.5).astype(int),
                p_tier1_all,
            ),
            _calc_metrics("3. Full 2-Tier Offline System (Tier 1 + Router + Qwen2.5-3B Local)", y_all, sys_preds_all),
        ],
        "gray_zone_adjudication_comparison": gray_eval_summary,
    }
    ablation_path = reports_dir / "ablation_results.json"
    ablation_path.write_text(json.dumps(ablation_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== KẾT QUẢ ĐỐI CHỨNG ABLATION STUDY ===")
    print(json.dumps(ablation_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
