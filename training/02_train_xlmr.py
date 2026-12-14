"""
Bước 02: Huấn luyện Fine-tune XLM-RoBERTa (nhánh ngữ nghĩa văn bản Tầng 1) trên GPU cục bộ.
Lưu trọng số tốt nhất vào `models/xlmr_phishing/`.

Cách chạy từ thư mục gốc (chỉ cần chạy lại khi muốn train lại XLM-RoBERTa):
    python training/02_train_xlmr.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score

from src.tier1_xlmr import XLMRPhishingClassifier
from src.utils import get_logger, load_all_configs, set_seed

logger = get_logger("train_02_xlmr")


def main() -> None:
    model_cfg, _ = load_all_configs(PROJECT_ROOT)
    set_seed(int(model_cfg["project"]["seed"]))

    proc_dir = PROJECT_ROOT / model_cfg["data"]["processed_dir"]
    train_df = pd.read_parquet(proc_dir / "train_xlmr.parquet")
    val_df = pd.read_parquet(proc_dir / "val.parquet")
    test_df = pd.read_parquet(proc_dir / "test.parquet")

    logger.info(f"Kích thước tập dữ liệu — Train: {len(train_df):,d} | Val: {len(val_df):,d} | Test: {len(test_df):,d}")

    xlmr_clf = XLMRPhishingClassifier(model_cfg, project_root=PROJECT_ROOT, allow_untrained_fallback=False)
    train_summary = xlmr_clf.train(
        train_texts=train_df["xlmr_text"].tolist(),
        train_labels=train_df["label"].tolist(),
        val_texts=val_df["xlmr_text"].tolist(),
        val_labels=val_df["label"].tolist(),
        resume_if_checkpoint_exists=True,
    )
    logger.info(f"Kết quả trên tập Val: {train_summary['eval_metrics']}")

    # Đánh giá độc lập nhánh XLM-RoBERTa trên tập Test khóa cứng
    test_probs = xlmr_clf.predict_proba(test_df["xlmr_text"].tolist(), batch_size=64)
    test_preds = (test_probs >= 0.5).astype(int)
    print("\n=== KẾT QUẢ XLM-RoBERTa ĐỘC LẬP TRÊN TẬP TEST ===")
    print(classification_report(test_df["label"], test_preds, digits=4))
    print(f"ROC-AUC: {roc_auc_score(test_df['label'], test_probs):.4f}")


if __name__ == "__main__":
    main()
