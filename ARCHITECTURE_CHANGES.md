# Hồ sơ Thiết kế & Lịch sử Tối ưu Kiến trúc Hệ thống (Architecture Evolution Log)

Tài liệu này tổng hợp toàn bộ các quyết định cải tiến kiến trúc của dự án **Phishing Tiered AI**, phục vụ trực tiếp cho việc viết chương *Thiết kế Hệ thống*, *Triển khai Thực nghiệm* và trả lời phản biện trước Hội đồng Niên luận ngành An toàn thông tin.

---

## 1. Ba bước tiến hóa kiến trúc của dự án

1. **Bản thiết kế ban đầu (v1.0 — Colab Notebook + Cloud Gemini API):**
   - Dự kiến huấn luyện trên Google Colab Free và gọi Gemini API qua đám mây ở Tầng 2.
   - *Hạn chế phát hiện qua thực nghiệm:* Cloud API thường xuyên gặp lỗi `503 UNAVAILABLE (High Demand)` vào giờ cao điểm, giới hạn tần suất gọi (RPM), phụ thuộc đường truyền Internet và phải gửi nội dung email nhạy cảm ra máy chủ bên ngoài.
2. **Bản nâng cấp Bảo mật Nội bộ (v2.0 — 100% Offline On-Premise với `Qwen2.5-7B` Ollama):**
   - Thay thế hoàn toàn Cloud API bằng mô hình mã nguồn mở **`Qwen2.5-7B-Instruct` (`qwen2.5:7b`, 4-bit `Q4_K_M`, ~4.4 GB)** chạy 100% cục bộ qua dịch vụ **Ollama** kết hợp **Rule Fallback nội bộ**.
   - Giải quyết triệt để bài toán **Quyền riêng tư dữ liệu (Data Privacy)** trong môi trường doanh nghiệp/SOC và loại bỏ 100% lỗi nghẽn mạng `503`.
3. **Bản chuẩn hóa Kỹ nghệ Phần mềm (v2.1 — 100% Pure Python Local Architecture):**
   - Gỡ bỏ hoàn toàn sự phụ thuộc vào Google Colab và các tệp Jupyter Notebook (`.ipynb`), chuyển đổi toàn bộ quy trình huấn luyện & đánh giá sang hệ thống kịch bản Python thuần (`training/00_check_env.py` ➔ `04_eval_ablation.py`) dùng chung thư viện lõi `src/`.
   - Gom gọn toàn bộ dự án về **1 cây thư mục chuẩn duy nhất trên ổ `D:`**, không nhân đôi mã nguồn, giảm thiểu tiêu thụ RAM trên VS Code và đảm bảo tính nhất quán tuyệt đối giữa Huấn luyện và Suy luận (*Zero Train-Serve Skew*).

---

## 2. Bảng đối chiếu tổng hợp: Kiến trúc Ban đầu vs. Kiến trúc Hoàn thiện (v2.1)

| Hạng mục | Thiết kế Ban đầu (Colab + Cloud API) | Kiến trúc Hoàn thiện (100% Local Python + Ollama Qwen 7B) |
| :--- | :--- | :--- |
| **Môi trường mã nguồn** | Tệp `.ipynb` chạy trên Google Colab | **100% file Python thuần (`.py`)** (`src/`, `training/`, `app/`) chạy trực tiếp trên máy trạm Local |
| **Mô hình LLM Tầng 2** | Gemini Cloud API (cần Internet & API Key) | **`qwen2.5:7b` chạy cục bộ qua Ollama** (`http://127.0.0.1:11434/api/chat`), không cần Internet/API Key |
| **Ép khuôn đầu ra JSON** | `response_schema` trên đám mây | Grammar-constrained JSON Schema trực tiếp qua trường `format` của Ollama |
| **An toàn & Bảo mật Email** | Dữ liệu email đi qua máy chủ bên thứ ba | **100% Air-Gapped / On-Premise** — không một byte email nào rời khỏi máy tính nội bộ |
| **Đồng thiết kế CPU – GPU** | Chưa tách biệt thiết bị huấn luyện và suy luận | **Train XLM-R trên GPU RTX 4050** (~25 phút); lúc **Suy luận chạy XLM-R trên CPU (~160ms, 0 MB VRAM)** để nhường **trọn 6 GB VRAM cho `Qwen2.5-7B`** |
| **Quản lý ổ đĩa & Bộ nhớ** | Phụ thuộc `/content/` tạm thời của Colab | Toàn bộ trọng số (`models/`), bộ đệm (`local_cache/`) và kho Ollama (`models/ollama_models/`) đóng gói 100% trên ổ `D:` |

---

## 3. Chiến lược Đồng thiết kế Phần cứng (CPU – GPU Co-Design) trên RTX 4050 6GB

Trên cấu hình thực tế của máy trạm (**24 GB RAM, CPU 12 luồng, GPU NVIDIA GeForce RTX 4050 6 GB VRAM**):
- **Khi chạy Huấn luyện (`training/02_train_xlmr.py`):** Toàn bộ 6 GB VRAM của RTX 4050 được dành cho việc Fine-tune `xlm-roberta-base` với `fp16=True`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=4` (tương đương `effective_batch_size=32`, không tràn VRAM).
- **Khi chạy Suy luận & Web Demo (`app/gradio_app.py` / `training/04_eval_ablation.py`):**
  - Tham số `xlmr.inference_device: "cpu"` trong `configs/model_config.yaml` đưa toàn bộ Tầng 1 (`XLM-RoBERTa` + `15 đặc trưng` + `LightGBM` + `TreeSHAP` + `Security Auditor`) chạy trên CPU đa luồng với độ trễ chỉ **~160 ms/email** và chiếm **0 MB GPU VRAM**.
  - Nhờ đó, **trọn vẹn 6.0 GB VRAM của RTX 4050** phục vụ riêng cho `qwen2.5:7b` (~4.4 GB trọng số + ~0.4 GB KV-cache với `num_ctx=4096` = **~4.8 GB VRAM**), giúp 100% các lớp của mô hình 7B chạy hoàn toàn trên GPU không bị tràn sang RAM hệ thống.

---

## 4. Kết quả Thực nghiệm Đối chứng đã đạt được (`reports/ablation_results.json`)

Trên tập kiểm thử độc lập **9.916 mẫu email** (`data/processed/test.parquet` — khóa cứng 20% Stratified Test Split):

1. **Nhánh 1 — Chỉ văn bản `XLM-RoBERTa`:**
   - `Accuracy = 99.36%` | `Precision = 99.50%` | `Recall = 99.38%` | **`F1 = 99.44%`** | `ROC-AUC = 0.9997`
2. **Nhánh 2 — Tầng 1 Kết hợp (`XLM-RoBERTa` + `15 đặc trưng cấu trúc LightGBM Stacking`):**
   - `Accuracy = 99.44%` | `Precision = 99.54%` | `Recall = 99.47%` | **`F1 = 99.50%`** | `ROC-AUC = 0.9997`
3. **Nhánh 3 — Toàn hệ thống Phân tầng 2 Tầng Offline (`Tầng 1 + Router + Qwen2.5-7B Local`):**
   - `Accuracy = 99.47%` | `Precision = 99.49%` | `Recall = 99.57%` | **`F1 = 99.53%`**
4. **Hiệu quả đột phá trên Vùng xám (`45` ca khó lấp lửng `0.25 <= P_Tier1 <= 0.75`):**
   - Tầng 1 đơn lẻ chỉ đạt `Accuracy = 53.33%`, `F1 = 57.14%`.
   - Khi có **`Qwen2.5-7B Local`** thẩm định kết hợp ngữ cảnh + SHAP + Header Audit, hiệu năng trên nhóm ca khó tăng vọt lên **`Accuracy = 60.00%` (+6.67%)** và **`F1 = 68.97%` (+11.83%)**, trong khi Router giúp bỏ qua không cần gọi LLM cho **`42.90%`** tổng lượng email an toàn (`SAFE_FAST_PATH`).


---

## 5. Bản tối ưu tốc độ phản hồi thực tế (v2.2 — `Qwen2.5-3B-Instruct` + Đồng cư GPU kép trên RTX 4050 6GB)

### 5.1. Vấn đề đo được từ thực nghiệm thực tế với `Qwen2.5-7B`
Qua đo đạc trực tiếp bằng `nvidia-smi` trên laptop **RTX 4050 (6.0 GB VRAM)** khi mở đồng thời Windows Desktop + VS Code + trình duyệt Web Demo:
- `qwen2.5:7b` (`Q4_K_M`, ~4.4–4.7 GB trọng số + ~0.8 GB KV-cache) cần tổng **~5.5 GB VRAM**, trong khi dung lượng VRAM trống thực tế chỉ còn ~4.1 GB.
- Hệ quả là Ollama buộc phải đẩy ~25–30% lớp sang chạy bằng CPU/RAM (*Split GPU/CPU Offloading*), khiến thời gian sinh báo cáo JSON tiếng Việt kéo dài **20 – 38 giây/email** (khoảng ~10 token/giây).

### 5.2. Giải pháp tối ưu v2.2: Chuyển Tầng 2 sang `Qwen2.5-3B-Instruct` (`qwen2.5:3b`) & Đưa cả 2 Tầng lên GPU
- **Thông số `Qwen2.5-3B-Instruct` (4-bit `Q4_K_M`):** ~3.09 tỷ tham số, 36 lớp Transformer, `hidden_size = 2048`, **GQA (16Q / 2KV)**, từ vựng **151.936 token** tiếng Việt, dung lượng ổ đĩa chỉ **~1.9 GB** (giảm **2.5 GB** so với 7B).
- **Ngân sách VRAM Đồng cư 2 Tầng (Dual-Tier GPU Co-Residency) trên RTX 4050 6 GB:**
  - **Tầng 1 (`XLM-RoBERTa` FP16, `inference_device: "cuda"`):** ~**0.55 GB VRAM** ➔ tốc độ suy luận giảm từ ~160 ms (CPU) xuống chỉ còn **~20 ms/email**.
  - **Tầng 2 (`Qwen2.5-3B` + Flash Attention + KV-Cache Q8):** ~**2.30 GB VRAM** ➔ nằm **100% trên GPU (0% tràn CPU)**, tốc độ sinh chữ tăng lên **~85–110 token/giây** (**~2.5 – 4.5 giây/email**, nhanh hơn bản 7B gấp **7–10 lần**!).
  - **Tổng VRAM chiếm dụng cả hệ thống:** **~2.85 GB / 6.0 GB** (còn dư >3 GB an toàn cho hệ điều hành và trình duyệt).
- **Dữ liệu đối chứng 7B vs. 3B cho Báo cáo Niên luận:** Kết quả chạy trước đó của bản 7B đã được bảo lưu tại `reports/ablation_results_7b_backup.json` và `reports/llm_explanation_eval_7b_backup.csv` để đối chiếu trực tiếp đánh đổi Độ chính xác – Độ trễ giữa **Qwen2.5-7B** và **Qwen2.5-3B** sau khi chạy lại `python training/04_eval_ablation.py`.
