"""
Tiện ích lõi dùng chung cho toàn bộ dự án Phishing Tiered AI (100% Local On-Premise Python).
Hỗ trợ:
- Quản lý đường dẫn gốc của dự án & chuyển hướng toàn bộ Cache/Temp sang ổ đĩa chứa dự án (`./local_cache` trên ổ D:)
- Cố định random seed để tái lập thực nghiệm khoa học
- Đọc cấu hình YAML và thiết lập biến môi trường cho máy chủ Ollama cục bộ (`models/ollama_models`)
- Đọc và chuẩn hóa 4 tập dữ liệu Kaggle + tập dữ liệu mở rộng (ví dụ: tiếng Việt sau này)
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore

# Tăng giới hạn kích thước trường CSV cho các email có body lớn (>131KB)
try:
    csv.field_size_limit(min(sys.maxsize, 10**8))
except OverflowError:
    csv.field_size_limit(10**8)


def get_logger(name: str = "phishing_tiered_ai", level: int = logging.INFO) -> logging.Logger:
    """Khởi tạo logger chuẩn xuất ra stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = get_logger()


def get_project_root() -> Path:
    """Trả về đường dẫn thư mục gốc của dự án (thư mục cha của `src/`)."""
    return Path(__file__).resolve().parent.parent


def get_local_cache_dir(project_root: Optional[Path] = None) -> Path:
    """
    Trả về thư mục bộ nhớ đệm `<project_root>/local_cache` và ép toàn bộ biến môi trường
    Cache/Temp (HuggingFace, Datasets, PyTorch, Windows TEMP) nằm gọn trong ổ chứa dự án (ổ D:)
    để tuyệt đối không làm đầy ổ C:.
    """
    root = project_root or get_project_root()
    cache_dir = root / "local_cache"

    ckpt_dir = cache_dir / "xlmr_checkpoints"
    hf_dir = cache_dir / "hf_cache"
    datasets_dir = hf_dir / "datasets"
    hub_dir = hf_dir / "hub"
    torch_dir = cache_dir / "torch_cache"
    tmp_dir = cache_dir / "tmp"

    for d in (ckpt_dir, hf_dir, datasets_dir, hub_dir, torch_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(hf_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_dir)
    os.environ["TORCH_HOME"] = str(torch_dir)
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    os.environ["TMP"] = str(tmp_dir)
    tempfile.tempdir = str(tmp_dir)

    return cache_dir


# Kích hoạt chuyển hướng Cache/Temp sang ổ dự án ngay khi nạp module
try:
    get_local_cache_dir()
except Exception:
    pass


def set_seed(seed: int = 42) -> None:
    """Cố định toàn bộ hạt giống ngẫu nhiên (Python, NumPy, PyTorch) để tái lập kết quả."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_yaml(path: Path | str) -> Dict[str, Any]:
    """Đọc file cấu hình YAML với mã hóa UTF-8."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_all_configs(project_root: Optional[Path] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Đọc đồng thời `model_config.yaml` và `routing_config.yaml`."""
    root = project_root or get_project_root()
    model_cfg = load_yaml(root / "configs" / "model_config.yaml")
    routing_cfg = load_yaml(root / "configs" / "routing_config.yaml")
    return model_cfg, routing_cfg


def configure_ollama_env(project_root: Optional[Path] = None) -> Tuple[str, Path]:
    """
    Thiết lập biến môi trường cho dịch vụ Ollama cục bộ (100% Offline):
    - Trỏ `OLLAMA_MODELS` thẳng vào `<project_root>/models/ollama_models` trên ổ D:.
    - Trả về `(ollama_base_url, ollama_models_dir)`.
    """
    root = project_root or get_project_root()
    env_file = root / ".env"
    if load_dotenv is not None and env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)

    models_dir = root / "models" / "ollama_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OLLAMA_MODELS", str(models_dir))

    raw_host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip()
    if not raw_host.startswith(("http://", "https://")):
        raw_host = f"http://{raw_host}"
    return raw_host.rstrip("/"), models_dir


def load_feature_columns(project_root: Optional[Path] = None) -> Tuple[list[str], list[str]]:
    """Đọc danh sách 16 cột đầu vào LightGBM và 15 cột đặc trưng cấu trúc từ `feature_columns.json`."""
    root = project_root or get_project_root()
    json_path = root / "models" / "feature_columns.json"
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["feature_columns"], data["structural_columns"]


STANDARD_RAW_COLUMNS = ["sender", "receiver", "date", "subject", "body", "urls", "label", "source", "lang"]


def _resolve_dataset_file(search_dirs: list[Path], filenames: list[str]) -> Optional[Path]:
    """Tìm đường dẫn file CSV đầu tiên khớp trong danh sách thư mục ứng viên."""
    for directory in search_dirs:
        for fname in filenames:
            candidate = directory / fname
            if candidate.exists():
                return candidate
    return None


def load_and_unify_raw_datasets(
    model_config: Dict[str, Any],
    project_root: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Đọc và hợp nhất 4 tập dữ liệu Kaggle + các tập mở rộng (ví dụ `vi_phishing.csv` tiếng Việt sau này).
    Chuẩn hóa về cùng 9 cột: `['sender', 'receiver', 'date', 'subject', 'body', 'urls', 'label', 'source', 'lang']`.
    """
    root = project_root or get_project_root()
    data_cfg = model_config.get("data", {})
    raw_dir = root / data_cfg.get("raw_dir", "data/raw")
    fallback_dataset_dir = root / "dataset"
    search_dirs = [raw_dir, fallback_dataset_dir]

    dataset_entries = list(data_cfg.get("kaggle_files", [])) + list(data_cfg.get("extra_datasets", []))
    frames: list[pd.DataFrame] = []

    for entry in dataset_entries:
        ds_name = entry["name"]
        filenames = entry.get("filenames", [f"{ds_name}.csv"])
        lang = entry.get("lang", "en")
        col_map: Dict[str, str] = entry.get("column_mapping", {})

        csv_path = _resolve_dataset_file(search_dirs, filenames)
        if csv_path is None:
            logger.warning(f"Không tìm thấy tập dữ liệu '{ds_name}' ({filenames}) trong {search_dirs}. Bỏ qua.")
            continue

        df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="replace", low_memory=False)
        if col_map:
            reverse_map = {v: k for k, v in col_map.items()}
            df = df.rename(columns=reverse_map)

        if "body" not in df.columns:
            for alt_col in ("text", "text_combined", "content", "email_text"):
                if alt_col in df.columns:
                    df["body"] = df[alt_col]
                    break

        for text_col in ("sender", "receiver", "date", "subject", "body"):
            if text_col not in df.columns:
                df[text_col] = ""
            else:
                df[text_col] = df[text_col].fillna("").astype(str)

        if "urls" not in df.columns:
            df["urls"] = df["body"].str.contains(r"https?://|www\.", case=False, regex=True).astype(int)
        else:
            df["urls"] = pd.to_numeric(df["urls"], errors="coerce").fillna(0).astype(int)

        if "label" not in df.columns:
            raise ValueError(f"Tập dữ liệu {csv_path} thiếu cột nhãn 'label'!")

        if df["label"].dtype == object:
            label_map = {
                "0": 0,
                "1": 1,
                "safe": 0,
                "ham": 0,
                "benign": 0,
                "legitimate": 0,
                "Safe Email": 0,
                "phishing": 1,
                "spam": 1,
                "malicious": 1,
                "Phishing Email": 1,
            }
            df["label"] = (
                df["label"].astype(str).str.strip().map(lambda x: label_map.get(x, label_map.get(x.lower(), np.nan)))
            )

        df["label"] = pd.to_numeric(df["label"], errors="coerce")
        df = df.dropna(subset=["label"]).copy()
        df["label"] = df["label"].astype(int)
        df = df[df["label"].isin([0, 1])].copy()

        df["source"] = ds_name
        df["lang"] = lang
        frames.append(df[STANDARD_RAW_COLUMNS])
        logger.info(f"Đã nạp {ds_name:16s} ({lang}) từ {csv_path.name:20s}: {len(df):6,d} dòng")

    if not frames:
        raise FileNotFoundError(f"Không nạp được bất kỳ file CSV nào từ {search_dirs}!")

    combined = pd.concat(frames, ignore_index=True)

    clean_cfg = data_cfg.get("cleaning", {})
    if clean_cfg.get("drop_mbox_internal", True):
        mbox_mask = combined["subject"].str.contains(
            "DON'T DELETE THIS MESSAGE -- FOLDER INTERNAL DATA", case=False, na=False
        ) | combined["body"].str.startswith(
            "This text is part of the internal format of your mail folder", na=False
        )
        removed_mbox = int(mbox_mask.sum())
        if removed_mbox > 0:
            combined = combined[~mbox_mask].copy()
            logger.info(f"Đã loại bỏ {removed_mbox} bản tin giả mbox internal metadata.")

    min_len = int(clean_cfg.get("min_text_length", 5))
    combined_len = combined["subject"].str.strip().str.len() + combined["body"].str.strip().str.len()
    combined = combined[combined_len >= min_len].reset_index(drop=True)

    return combined
