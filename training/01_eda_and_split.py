"""
Bước 01: Làm sạch dữ liệu, khử trùng lặp, vẽ biểu đồ EDA, trích xuất 15 đặc trưng song ngữ
và chia cố định Stratified Split (50% train_xlmr | 20% train_lgbm | 10% val | 20% test).

Cách chạy từ thư mục gốc (chỉ cần chạy lại khi thêm bộ dữ liệu mới vào configs/model_config.yaml):
    python training/01_eda_and_split.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from src.feature_extractor import (
    STRUCTURAL_FEATURE_NAMES,
    build_xlmr_input_text,
    extract_features_dataframe,
)
from src.utils import get_logger, load_all_configs, load_and_unify_raw_datasets, set_seed

logger = get_logger("train_01_split")


def main() -> None:
    model_cfg, _ = load_all_configs(PROJECT_ROOT)
    seed = int(model_cfg["project"]["seed"])
    set_seed(seed)

    # 1. Đọc & chuẩn hóa các tập dữ liệu CSV gốc
    raw_df = load_and_unify_raw_datasets(model_cfg, project_root=PROJECT_ROOT)
    logger.info(f"Tổng số dòng sau bước đọc chuẩn hóa: {len(raw_df):,d}")

    # 2. Khử trùng lặp theo chữ thường chuẩn hóa của (subject + body)
    dedup_key = (
        raw_df["subject"].str.lower().str.strip()
        + " || "
        + raw_df["body"].str.slice(0, 4000).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    )
    before_dedup = len(raw_df)
    df = raw_df.loc[~dedup_key.duplicated()].reset_index(drop=True)
    logger.info(f"Đã khử {before_dedup - len(df):,d} mẫu trùng lặp -> Còn lại: {len(df):,d} mẫu duy nhất.")

    # 3. Trích xuất 15 đặc trưng cấu trúc & tạo văn bản đầu vào chuẩn cho XLM-RoBERTa
    struct_df = extract_features_dataframe(df, show_progress=True)
    for col in STRUCTURAL_FEATURE_NAMES:
        df[col] = struct_df[col]

    df["xlmr_text"] = [build_xlmr_input_text(s, b) for s, b in zip(df["subject"], df["body"])]

    # 4. Xuất biểu đồ EDA ra reports/figures/
    fig_dir = PROJECT_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=130)
    sns.countplot(data=df, x="source", hue="label", palette={0: "#2563eb", 1: "#dc2626"}, ax=axes[0])
    axes[0].set_title("Phân bố nhãn Safe (0) vs Phishing (1) theo nguồn dữ liệu")
    axes[0].tick_params(axis="x", rotation=15)

    sns.boxplot(
        data=df.assign(urgency_clipped=df["urgency_keyword_count"].clip(upper=15)),
        x="label",
        y="urgency_clipped",
        hue="label",
        palette={0: "#2563eb", 1: "#dc2626"},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Mật độ từ khóa khẩn cấp theo nhãn (giới hạn hiển thị <= 15)")
    fig.tight_layout()
    eda_path = fig_dir / "eda_source_and_urgency.png"
    fig.savefig(eda_path)
    plt.close(fig)
    logger.info(f"Đã lưu biểu đồ EDA tại: {eda_path}")

    # 5. Chia Stratified Split cố định: 50% train_xlmr | 20% train_lgbm | 10% val | 20% test
    strat_col = df["label"].astype(str) + "_" + df["source"].astype(str) + "_" + df["lang"].astype(str)
    vc = strat_col.value_counts()
    strat_safe = strat_col.where(strat_col.map(vc) >= 5, df["label"].astype(str))

    df_train_xlmr, df_rem, _, strat_rem = train_test_split(
        df, strat_safe, test_size=0.50, random_state=seed, stratify=strat_safe
    )
    df_train_lgbm, df_val_test, _, strat_vt = train_test_split(
        df_rem, strat_rem, test_size=0.60, random_state=seed, stratify=strat_rem
    )
    df_val, df_test = train_test_split(
        df_val_test, test_size=(2.0 / 3.0), random_state=seed, stratify=strat_vt
    )

    proc_dir = PROJECT_ROOT / model_cfg["data"]["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "train_xlmr.parquet": df_train_xlmr.reset_index(drop=True),
        "train_lgbm.parquet": df_train_lgbm.reset_index(drop=True),
        "val.parquet": df_val.reset_index(drop=True),
        "test.parquet": df_test.reset_index(drop=True),
    }
    for fname, part_df in splits.items():
        out_p = proc_dir / fname
        part_df.to_parquet(out_p, index=False)
        logger.info(
            f"Đã lưu {fname:20s}: {len(part_df):6,d} mẫu | Tỷ lệ Phishing = {part_df['label'].mean():.2%}"
        )


if __name__ == "__main__":
    main()
