"""
Bước 00: Kiểm tra nhanh môi trường phần cứng Local, dữ liệu gốc, trọng số đã huấn luyện và dịch vụ Ollama Qwen2.5-7B.
Cách chạy từ thư mục gốc:
    python training/00_check_env.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tier2_llm import OllamaTier2Client
from src.utils import configure_ollama_env, get_local_cache_dir, load_all_configs


def main() -> None:
    print("=" * 72)
    print("  KIỂM TRA HỆ THỐNG PHISHING TIERED AI (100% LOCAL ON-PREMISE PYTHON)")
    print("=" * 72)

    model_cfg, routing_cfg = load_all_configs(PROJECT_ROOT)
    cache_dir = get_local_cache_dir(PROJECT_ROOT)
    ollama_url, ollama_models_dir = configure_ollama_env(PROJECT_ROOT)
    free_gb = shutil.disk_usage(PROJECT_ROOT).free / (1024**3)

    print(f"- Thư mục dự án      : {PROJECT_ROOT}")
    print(f"- Bộ nhớ đệm (ổ D:)  : {cache_dir}")
    print(f"- Kho Ollama (ổ D:)  : {ollama_models_dir}")
    print(f"- Dung lượng trống   : {free_gb:.2f} GB")

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        gpu_info = torch.cuda.get_device_name(0) if cuda_ok else "Không có (Chạy CPU)"
        print(f"- PyTorch            : {torch.__version__} | CUDA GPU: {cuda_ok} ({gpu_info})")
    except ImportError:
        print("- PyTorch            : Chưa cài đặt")

    raw_dir = PROJECT_ROOT / model_cfg["data"]["raw_dir"]
    csv_files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
    print(f"- Dữ liệu thô (raw)  : {len(csv_files)} tệp CSV ({', '.join(p.name for p in csv_files)})")

    proc_dir = PROJECT_ROOT / model_cfg["data"]["processed_dir"]
    pq_files = sorted(proc_dir.glob("*.parquet")) if proc_dir.exists() else []
    print(f"- Tập chia .parquet  : {len(pq_files)} tệp ({', '.join(p.name for p in pq_files)})")

    xlmr_ok = (PROJECT_ROOT / "models" / "xlmr_phishing" / "model.safetensors").exists()
    lgbm_ok = (PROJECT_ROOT / "models" / "lgbm_stacking.joblib").exists()
    print(f"- Trọng số XLM-R     : {'ĐÃ CÓ SẴN (models/xlmr_phishing/)' if xlmr_ok else 'Chưa train'}")
    print(f"- Trọng số LightGBM  : {'ĐÃ CÓ SẴN (models/lgbm_stacking.joblib)' if lgbm_ok else 'Chưa train'}")

    ollama_client = OllamaTier2Client(routing_cfg, project_root=PROJECT_ROOT)
    st = ollama_client.check_ollama_status(base_url_override=ollama_url)
    print(f"- Dịch vụ Ollama T2  : {st['message_vi']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
