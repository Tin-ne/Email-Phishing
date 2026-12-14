"""
Module huấn luyện LightGBM Stacking (Blending trên 16 đặc trưng: `p_xlmr` + 15 đặc trưng cấu trúc)
kèm trích xuất giải thích định lượng cục bộ bằng TreeSHAP (Top-K đặc trưng đóng góp mạnh nhất).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src.feature_extractor import ALL_16_FEATURE_NAMES, FEATURE_LABELS_VI, assemble_16_feature_vector
from src.utils import get_logger, get_project_root, load_feature_columns

matplotlib.use("Agg")
logger = get_logger(__name__)


@dataclass
class ShapContribution:
    feature: str
    label_vi: str
    feature_value: float
    shap_value: float
    direction: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature": self.feature,
            "label_vi": self.label_vi,
            "feature_value": round(float(self.feature_value), 4),
            "shap_value": round(float(self.shap_value), 4),
            "direction": self.direction,
        }


class LGBMStackingClassifier:
    """Bộ phân loại tổng hợp Tầng 1 (LightGBM + TreeSHAP)."""

    def __init__(
        self,
        model_config: Dict[str, Any],
        project_root: Optional[Path] = None,
        allow_untrained_fallback: bool = True,
    ) -> None:
        self.project_root = project_root or get_project_root()
        self.lgbm_cfg = model_config.get("lightgbm", {})
        self.saved_model_path: Path = self.project_root / self.lgbm_cfg.get(
            "saved_model_path", "models/lgbm_stacking.joblib"
        )
        self.top_k: int = int(self.lgbm_cfg.get("shap_top_k", 5))
        self.allow_untrained_fallback = allow_untrained_fallback

        try:
            self.feature_columns, _ = load_feature_columns(self.project_root)
        except Exception:
            self.feature_columns = list(ALL_16_FEATURE_NAMES)

        self.model: Any = None
        self.explainer: Any = None
        self.is_trained_model: bool = False
        self._loaded: bool = False

    def load_for_inference(self) -> bool:
        """Nạp mô hình `lgbm_stacking.joblib` và khởi tạo `shap.TreeExplainer`."""
        if self._loaded:
            return self.is_trained_model

        if self.saved_model_path.exists():
            artifact = joblib.load(self.saved_model_path)
            if isinstance(artifact, dict) and "model" in artifact:
                self.model = artifact["model"]
                self.feature_columns = artifact.get("feature_columns", self.feature_columns)
            else:
                self.model = artifact

            try:
                import shap

                self.explainer = shap.TreeExplainer(self.model)
            except Exception as exc:
                logger.warning(f"Không thể khởi tạo shap.TreeExplainer ({exc}); sẽ dùng đóng góp xấp xỉ.")
                self.explainer = None

            self.is_trained_model = True
            self._loaded = True
            logger.info(f"Đã nạp mô hình LightGBM Stacking từ {self.saved_model_path}")
            return True

        if not self.allow_untrained_fallback:
            raise FileNotFoundError(
                f"Chưa tìm thấy mô hình LightGBM tại {self.saved_model_path}. "
                "Hãy chạy `python training/03_train_lgbm_shap.py` trước."
            )

        self.is_trained_model = False
        self._loaded = True
        logger.warning(
            f"Chưa có file {self.saved_model_path}. Đang dùng bộ chấm điểm tuyến tính dự phòng (Fallback) cho kiểm thử cục bộ."
        )
        return False

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame,
        y_val: pd.Series | np.ndarray,
    ) -> Dict[str, Any]:
        """Huấn luyện LightGBM trên 16 cột của tập `train_lgbm` với Early Stopping trên `val`."""
        import lightgbm as lgb

        X_tr = X_train[self.feature_columns].astype(np.float32)
        X_va = X_val[self.feature_columns].astype(np.float32)

        params = dict(self.lgbm_cfg.get("params", {}))
        early_rounds = int(self.lgbm_cfg.get("early_stopping_rounds", 40))

        clf = lgb.LGBMClassifier(**params)
        clf.fit(
            X_tr,
            y_train,
            eval_set=[(X_va, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=early_rounds, verbose=False)],
        )

        self.saved_model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": clf,
                "feature_columns": self.feature_columns,
                "best_iteration": getattr(clf, "best_iteration_", None),
            },
            self.saved_model_path,
        )

        self.model = clf
        self.is_trained_model = True
        self._loaded = True
        try:
            import shap

            self.explainer = shap.TreeExplainer(self.model)
        except Exception:
            self.explainer = None

        val_probs = clf.predict_proba(X_va)[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)
        metrics = {
            "accuracy": float(accuracy_score(y_val, val_preds)),
            "precision": float(precision_score(y_val, val_preds, zero_division=0)),
            "recall": float(recall_score(y_val, val_preds, zero_division=0)),
            "f1": float(f1_score(y_val, val_preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_val, val_probs)),
            "best_iteration": int(getattr(clf, "best_iteration_", params.get("n_estimators", 0)) or 0),
        }
        logger.info(f"Huấn luyện LightGBM hoàn tất — Val F1={metrics['f1']:.4f}, ROC-AUC={metrics['roc_auc']:.4f}")
        return metrics

    @staticmethod
    def _fallback_score_and_shap(X_row: pd.DataFrame) -> Tuple[float, np.ndarray]:
        """Tính xác suất và đóng góp đặc trưng dự phòng có giải thích khi chưa train file joblib."""
        r = X_row.iloc[0]
        contribs = np.zeros(len(X_row.columns), dtype=np.float32)
        weights = {
            "p_xlmr": (float(r["p_xlmr"]) - 0.35) * 2.6,
            "has_ip_url": float(r["has_ip_url"]) * 1.25,
            "shortened_url_count": min(float(r["shortened_url_count"]), 3.0) * 0.70,
            "suspicious_tld_count": min(float(r["suspicious_tld_count"]), 3.0) * 0.55,
            "deceptive_url_count": min(float(r["deceptive_url_count"]), 3.0) * 1.10,
            "sender_freemail_or_missing": (float(r["sender_freemail_or_missing"]) - 0.3) * 0.35,
            "sender_brand_spoof": float(r["sender_brand_spoof"]) * 1.45,
            "subject_caps_ratio": (float(r["subject_caps_ratio"]) - 0.18) * 0.85,
            "body_caps_ratio": (float(r["body_caps_ratio"]) - 0.12) * 0.60,
            "exclamation_question_count": min(float(r["exclamation_question_count"]), 6.0) * 0.14,
            "currency_mention_count": min(float(r["currency_mention_count"]), 5.0) * 0.20,
            "urgency_keyword_count": min(float(r["urgency_keyword_count"]), 6.0) * 0.25,
            "url_count": (0.10 if float(r["url_count"]) > 0 else -0.15),
            "html_tag_count": (0.15 if float(r["html_tag_count"]) > 5 else 0.0),
            "subject_length": 0.0,
            "body_length_chars": 0.0,
        }
        for idx, col in enumerate(X_row.columns):
            contribs[idx] = float(weights.get(col, 0.0))

        logit = -1.15 + float(np.sum(contribs))
        prob = 1.0 / (1.0 + math.exp(-max(min(logit, 12.0), -12.0)))
        return float(prob), contribs

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Dự đoán mảng xác suất `P_Tier1` cho bảng nhiều mẫu."""
        self.load_for_inference()
        X_aligned = X[self.feature_columns].astype(np.float32)
        if self.is_trained_model and self.model is not None:
            return self.model.predict_proba(X_aligned)[:, 1].astype(np.float32)

        probs = [self._fallback_score_and_shap(X_aligned.iloc[[i]])[0] for i in range(len(X_aligned))]
        return np.asarray(probs, dtype=np.float32)

    def predict_and_explain_single(
        self,
        p_xlmr: float,
        structural_features: Mapping[str, float],
        top_k: Optional[int] = None,
    ) -> Tuple[float, List[ShapContribution], List[ShapContribution]]:
        """
        Dự đoán `P_Tier1` và tính đóng góp SHAP cho 1 email.
        Trả về `(p_tier1, top_k_contributions, all_16_contributions)`.
        """
        self.load_for_inference()
        k = top_k or self.top_k
        X_row = assemble_16_feature_vector(p_xlmr, structural_features)[self.feature_columns]

        if self.is_trained_model and self.model is not None:
            p_tier1 = float(self.model.predict_proba(X_row)[0, 1])
            if self.explainer is not None:
                import warnings

                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning, module="shap")
                    raw_shap = self.explainer.shap_values(X_row)
                if isinstance(raw_shap, list):
                    shap_vec = np.asarray(raw_shap[1][0], dtype=np.float32)
                elif getattr(raw_shap, "ndim", 0) == 3:
                    shap_vec = np.asarray(raw_shap[0, :, 1], dtype=np.float32)
                else:
                    shap_vec = np.asarray(raw_shap[0], dtype=np.float32)
            else:
                # Sử dụng pred_contrib của LightGBM nếu thư viện shap chưa cài đặt
                contrib = self.model.predict(X_row, pred_contrib=True)
                shap_vec = np.asarray(contrib[0][:-1], dtype=np.float32)
        else:
            p_tier1, shap_vec = self._fallback_score_and_shap(X_row)

        all_items: List[ShapContribution] = []
        for idx, col in enumerate(self.feature_columns):
            sv = float(shap_vec[idx])
            fval = float(X_row.iloc[0, idx])
            direction = "Tăng rủi ro Phishing (+)" if sv >= 0 else "Giảm rủi ro / Hướng An toàn (-)"
            all_items.append(
                ShapContribution(
                    feature=col,
                    label_vi=FEATURE_LABELS_VI.get(col, col),
                    feature_value=fval,
                    shap_value=sv,
                    direction=direction,
                )
            )

        sorted_items = sorted(all_items, key=lambda item: abs(item.shap_value), reverse=True)
        return p_tier1, sorted_items[:k], sorted_items


def format_shap_for_prompt(shap_items: List[ShapContribution]) -> str:
    """Chuyển danh sách Top-K SHAP thành văn bản giải thích rõ ràng để đưa vào Prompt Tầng 2."""
    if not shap_items:
        return "- Không có dữ liệu SHAP."
    lines: List[str] = []
    for rank, item in enumerate(shap_items, start=1):
        sign = "+" if item.shap_value >= 0 else ""
        lines.append(
            f"  {rank}. {item.label_vi} (`{item.feature}` = {item.feature_value:g}) "
            f"-> SHAP = {sign}{item.shap_value:.4f} ({item.direction})"
        )
    return "\n".join(lines)


def build_shap_figure(shap_items: List[ShapContribution], p_tier1: float):
    """Vẽ biểu đồ thanh ngang đóng góp SHAP cục bộ (hiển thị trực tiếp trên Gradio Web Demo)."""
    items = list(reversed(shap_items[:8]))
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=120)

    labels = [f"{it.label_vi}\n({it.feature}={it.feature_value:g})" for it in items]
    values = [it.shap_value for it in items]
    colors = ["#dc2626" if v >= 0 else "#2563eb" for v in values]

    bars = ax.barh(labels, values, color=colors, alpha=0.88, height=0.62)
    ax.axvline(0.0, color="#374151", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Giá trị đóng góp SHAP (log-odds) — Đỏ: Phishing (+) | Xanh: An toàn (-)", fontsize=9.5)
    ax.set_title(f"Top đặc trưng định lượng Tầng 1 (P_Tier1 = {p_tier1:.2%})", fontsize=11, fontweight="bold")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    max_abs = max((abs(v) for v in values), default=0.5)
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)

    for bar, v in zip(bars, values):
        offset = max_abs * 0.03 if v >= 0 else -max_abs * 0.03
        ha = "left" if v >= 0 else "right"
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
        )

    fig.tight_layout()
    return fig
