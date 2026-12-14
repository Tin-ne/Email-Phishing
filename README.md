# Phishing Tiered AI — Hệ thống Phát hiện & Giải thích Email Lừa đảo Phân tầng (100% Local On-Premise Python)

Hệ thống phát hiện và giải thích email lừa đảo 2 tầng viết **100% bằng Python thuần (`.py`)** và vận hành **100% Cục bộ (Offline On-Premise)** — không dùng Google Colab, không dùng Jupyter Notebook, không phụ thuộc Cloud API và bảo mật tuyệt đối dữ liệu email nội bộ:

- **Tầng 1 (Sàng lọc định lượng tốc độ cao trên GPU FP16 ~20ms/email):** `XLM-RoBERTa` + `LightGBM Stacking (16 đặc trưng)` + `TreeSHAP` + `Header/MIME Security Auditor`.
- **Bộ định tuyến 3 luồng (`Cascaded Router`):** Tự động trả kết quả nhanh cho email an toàn (`P < 0.25`), khóa cứng nhãn `PHISHING` với ca rủi ro cao (`P > 0.75`) và chuyển ca khó vào Vùng xám (`0.25 <= P <= 0.75`).
- **Tầng 2 (Thẩm định ngữ cảnh & Giải thích bằng chứng trên GPU cục bộ ~3s/email):** **`Qwen2.5-3B-Instruct` (`qwen2.5:3b`)** chạy qua **Ollama** (nằm gọn 100% trong 6 GB VRAM card `NVIDIA RTX 4050` cùng với Tầng 1), tích hợp lớp cách ly **Anti-Prompt Injection** và bộ đối chiếu trích dẫn nguyên văn **`Evidence Verifier`**.

> Xem hồ sơ thiết kế & lịch sử tối ưu kiến trúc phục vụ viết báo cáo Niên luận tại: [ARCHITECTURE_CHANGES.md](file:///d:/Niên%20luận%20ngành%20ATTT/LLM%20with%20Antigravity/ARCHITECTURE_CHANGES.md).

---

## 1. Cấu trúc cây thư mục dự án (Thống nhất — Không trùng lặp)

```text
D:\Niên luận ngành ATTT\LLM with Antigravity\
├── configs/
│   ├── model_config.yaml               # Siêu tham số XLM-R (train & inference GPU FP16) & LightGBM
│   ├── routing_config.yaml             # Ngưỡng Router (0.25 / 0.75) & cấu hình Ollama Local (qwen2.5:3b)
│   └── prompts/
│       ├── analyze_gray_zone.txt       # Prompt Tầng 2 cho Vùng xám (thẩm định & chốt nhãn)
│       └── explain_high_risk.txt       # Prompt Tầng 2 cho Rủi ro cao (khóa nhãn PHISHING & giải thích)
│
├── src/                                # Thư viện mã nguồn lõi dùng chung (Huấn luyện & Suy luận)
│   ├── utils.py                        # Quản lý cache ổ D:, cố định seed, cấu hình OLLAMA_MODELS
│   ├── eml_parser.py                   # Phân tích RFC 5322 .eml (Header, HTML ẩn, Anchor mismatch, Attachment)
│   ├── feature_extractor.py            # Trích xuất đúng 15 đặc trưng cấu trúc song ngữ Anh - Việt
│   ├── security_auditor.py             # Kiểm định SPF/DKIM/DMARC/Reply-To/Attachment & quét Prompt Injection
│   ├── tier1_xlmr.py                   # Huấn luyện (CUDA GPU) & suy luận (CPU/ONNX) XLM-RoBERTa
│   ├── tier1_lgbm.py                   # Huấn luyện LightGBM Stacking (16 cột) & đóng góp cục bộ TreeSHAP
│   ├── router.py                       # Bộ định tuyến 3 luồng (Safe Fast-Path / Gray Zone / High Risk)
│   ├── tier2_llm.py                    # Client Ollama Local (qwen2.5:7b) + XML Nonce Sandbox + JSON Schema
│   ├── evidence_verifier.py            # Đối chiếu trích dẫn của LLM với nguyên văn email gốc
│   └── pipeline.py                     # Luồng điều phối đầu-cuối Tầng 1 -> Router -> Tầng 2
│
├── training/                           # Các kịch bản Huấn luyện & Đánh giá Offline bằng Python thuần (.py)
│   ├── 00_check_env.py                 # Kiểm tra nhanh phần cứng, trọng số có sẵn & kết nối Ollama
│   ├── 01_eda_and_split.py             # Làm sạch, vẽ EDA, trích xuất 15 đặc trưng & chia 4 tập .parquet
│   ├── 02_train_xlmr.py                # Fine-tune XLM-RoBERTa trên GPU RTX 4050
│   ├── 03_train_lgbm_shap.py           # Huấn luyện LightGBM 16 cột, tối ưu ngưỡng & vẽ ROC/CM/SHAP
│   └── 04_eval_ablation.py             # Đánh giá 5 tệp .eml + Ablation Study toàn hệ thống 2 tầng
│
├── app/
│   └── gradio_app.py                   # Giao diện Web Sản phẩm 2 Tab chạy 100% Offline (cổng 7860)
│
├── scripts/
│   ├── start_ollama_portable.sh        # Bật dịch vụ Ollama trỏ vào models/ollama_models trên ổ D: (Git Bash)
│   └── start_ollama_portable.bat       # Bật dịch vụ Ollama (Windows CMD / nhấp đúp)
│
├── data/
│   ├── raw/                            # 4 tệp CSV gốc đủ 7 cột từ Kaggle
│   ├── processed/                      # 4 tệp .parquet đã chia Stratified Split (50/20/10/20)
│   └── sample_eml/                     # 5 tệp .eml mẫu (An toàn, Spoofing, Vùng xám, Prompt Injection, Ngân hàng Việt)
│
├── models/                             # Toàn bộ trọng số AI đã huấn luyện sẵn sàng sử dụng
│   ├── xlmr_phishing/                  # (~1.1 GB) Trọng số XLM-RoBERTa đã fine-tune
│   ├── lgbm_stacking.joblib            # Mô hình LightGBM Stacking 16 đặc trưng
│   ├── feature_columns.json            # Thứ tự cố định 16 cột đầu vào
│   └── ollama_models/                  # (~1.9 GB) Trọng số qwen2.5:3b chạy cục bộ 100% trên GPU RTX 4050
│
├── reports/                            # Kết quả thực nghiệm & biểu đồ phục vụ viết Niên luận
│   ├── figures/                        # eda_source_and_urgency.png, tier1_roc_and_cm.png, tier1_shap_summary.png
│   ├── ablation_results.json           # Bảng số liệu đối chứng (F1 = 99.53%, Vùng xám +11.83%)
│   └── llm_explanation_eval.csv        # Bảng đánh giá độ trung thực trích dẫn trên 5 tệp .eml mẫu
│
└── requirements.txt                    # Danh sách thư viện Python của dự án
```

---

## 2. Hướng dẫn Chạy Giao diện Web Sản phẩm hằng ngày & lúc Bảo vệ Đồ án

*(Vì toàn bộ trọng số AI đã được huấn luyện và lưu sẵn trong `models/`, bạn **không cần chạy lại** các file trong `training/` mà mở thẳng Web lên dùng ngay!).*

Mở Terminal **Git Bash (`MINGW64`)** trong VS Code tại thư mục gốc dự án và chạy:

```bash
# 1. Kích hoạt môi trường ảo Python
source .venv/Scripts/activate

# 2. Khởi động dịch vụ nền Ollama trỏ vào models/ollama_models trên ổ D:
bash scripts/start_ollama_portable.sh

# 3. Kiểm tra nhanh trạng thái sẵn sàng của toàn hệ thống (tùy chọn - mất 2 giây)
python training/00_check_env.py

# 4. Mở giao diện Web Demo 100% Offline
python app/gradio_app.py
```

Truy cập trình duyệt tại: **`http://127.0.0.1:7860`**.

---

## 3. Khi nào mới cần chạy các file trong `training/`?

Bạn chỉ cần chạy tuần tự các lệnh dưới đây khi sau này muốn **bổ sung thêm tập dữ liệu mới** (ví dụ thêm CSV tiếng Việt vào `configs/model_config.yaml`) hoặc muốn chạy xuất lại bảng đánh giá:

```bash
source .venv/Scripts/activate
python training/01_eda_and_split.py
python training/02_train_xlmr.py
python training/03_train_lgbm_shap.py
python training/04_eval_ablation.py
```
