"""
Bước 03: Sinh xác suất `p_xlmr` cho các tập độc lập (`train_lgbm`, `val`, `test`),
huấn luyện LightGBM Stacking trên 16 đặc trưng, tìm ngưỡng Router tối ưu và xuất biểu đồ ROC/CM/SHAP.

Cách chạy từ thư mục gốc (chỉ cần chạy lại khi muốn cập nhật mô hình LightGBM hoặc biểu đồ):
    python training/03_train_lgbm_shap.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay, f1_score, roc_auc_score, roc_curve

from src.router import search_optimal_thresholds
from src.tier1_lgbm import LGBMStackingClassifier
from src.tier1_xlmr import XLMRPhishingClassifier
from src.utils import get_logger, load_all_configs, load_feature_columns, set_seed

logger = get_logger("train_03_lgbm")


def main() -> None:
    model_cfg, _ = load_all_configs(PROJECT_ROOT)
    set_seed(int(model_cfg["project"]["seed"]))
    feature_cols, structural_cols = load_feature_columns(PROJECT_ROOT)

    # Tạm thời cho phép XLM-R dùng GPU nếu rảnh khi suy luận hàng loạt ~25.000 mẫu của bước huấn luyện Offline
    cfg_batch = dict(model_cfg)
    cfg_batch["xlmr"] = dict(model_cfg.get("xlmr", {}))
    cfg_batch["xlmr"]["inference_device"] = "auto"
    xlmr_clf = XLMRPhishingClassifier(cfg_batch, project_root=PROJECT_ROOT, allow_untrained_fallback=False)

    proc_dir = PROJECT_ROOT / model_cfg["data"]["processed_dir"]
    datasets = {}
    for split_name in ["train_lgbm", "val", "test"]:
        p_file = proc_dir / f"{split_name}.parquet"
        df_part = pd.read_parquet(p_file)
        if "p_xlmr" not in df_part.columns:
            logger.info(f"Đang suy luận p_xlmr cho tập {split_name} ({len(df_part):,d} mẫu)...")
            df_part["p_xlmr"] = xlmr_clf.predict_proba(df_part["xlmr_text"].tolist(), batch_size=64)
            df_part.to_parquet(p_file, index=False)
        datasets[split_name] = df_part

    train_lgbm_df = datasets["train_lgbm"]
    val_df = datasets["val"]
    test_df = datasets["test"]

    # Huấn luyện LightGBM Stacking 16 đặc trưng
    lgbm_clf = LGBMStackingClassifier(model_cfg, project_root=PROJECT_ROOT, allow_untrained_fallback=False)
    val_metrics = lgbm_clf.train(
        X_train=train_lgbm_df[feature_cols],
        y_train=train_lgbm_df["label"],
        X_val=val_df[feature_cols],
        y_val=val_df["label"],
    )
    logger.info(f"Val Metrics (LightGBM 16-col Stacking): {val_metrics}")

    val_p_tier1 = lgbm_clf.predict_proba(val_df[feature_cols])
    opt_router = search_optimal_thresholds(val_df["label"].to_numpy(), val_p_tier1)
    print("\n=== GỢI Ý NGƯỠNG ĐỊNH TUYẾN ROUTER TRÊN TẬP VAL ===")
    for k, v in opt_router.items():
        print(f"  {k:20s}: {v}")

    # Đối chứng 3 biến thể Tầng 1 trên tập Test
    struct_only = lgb.LGBMClassifier(**model_cfg["lightgbm"]["params"])
    struct_only.fit(train_lgbm_df[structural_cols], train_lgbm_df["label"])
    p_struct_test = struct_only.predict_proba(test_df[structural_cols])[:, 1]
    p_xlmr_test = test_df["p_xlmr"].to_numpy()
    p_stack_test = lgbm_clf.predict_proba(test_df[feature_cols])
    y_test = test_df["label"].to_numpy()

    print("\n=== ĐỐI CHỨNG CÁC BIẾN THỂ TẦNG 1 TRÊN TẬP TEST ===")
    for name, probs in [
        ("1. Chỉ 15 đặc trưng cấu trúc (LightGBM)", p_struct_test),
        ("2. Chỉ văn bản XLM-RoBERTa", p_xlmr_test),
        ("3. Tầng 1 Kết hợp Stacking (XLM-R + 15 đặc trưng)", p_stack_test),
    ]:
        preds = (probs >= 0.5).astype(int)
        print(f"  {name:50s} -> F1={f1_score(y_test, preds):.4f} | ROC-AUC={roc_auc_score(y_test, probs):.4f}")

    fig_dir = PROJECT_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), dpi=130)
    for label_name, probs in [
        ("Struct-15 LGBM", p_struct_test),
        ("XLM-R Only", p_xlmr_test),
        ("Tier-1 Stacking", p_stack_test),
    ]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{label_name} (AUC={roc_auc_score(y_test, probs):.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("Đường cong ROC đối chứng trên tập Test")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        (p_stack_test >= 0.5).astype(int),
        display_labels=["SAFE", "PHISHING"],
        cmap="Blues",
        ax=axes[1],
    )
    axes[1].set_title("Confusion Matrix — Tầng 1 Stacking")
    fig.tight_layout()
    roc_cm_path = fig_dir / "tier1_roc_and_cm.png"
    fig.savefig(roc_cm_path)
    plt.close(fig)

    sample_X = test_df[feature_cols].sample(n=min(1000, len(test_df)), random_state=42)
    explainer = shap.TreeExplainer(lgbm_clf.model)
    sv = explainer.shap_values(sample_X)
    sv_plot = sv[1] if isinstance(sv, list) else sv
    plt.figure(figsize=(10, 6), dpi=130)
    shap.summary_plot(sv_plot, sample_X, show=False)
    plt.tight_layout()
    shap_path = fig_dir / "tier1_shap_summary.png"
    plt.savefig(shap_path)
    plt.close()
    logger.info(f"Đã xuất biểu đồ ROC/CM và SHAP Summary vào: {fig_dir}")


if __name__ == "__main__":
    main()
