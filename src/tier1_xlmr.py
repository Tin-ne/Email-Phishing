"""
Module huấn luyện và suy luận nhánh ngôn ngữ Tầng 1 sử dụng XLM-RoBERTa (`xlm-roberta-base`) — 100% Local Python.
Tính năng:
- Huấn luyện Fine-tune tự động trên GPU cục bộ (ví dụ NVIDIA RTX 4050 6GB với `fp16=True`, `batch=8, grad_accum=4`).
- Lưu toàn bộ cache và checkpoint trung gian vào `./local_cache/` trên ổ chứa dự án (ổ D:).
- Đồng thiết kế CPU - GPU: Suy luận trên CPU (`inference_device="cpu"`, ~160ms/email) hoặc ONNX INT8 để nhường trọn 6GB VRAM cho `Qwen2.5-7B` (Ollama).
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src.feature_extractor import URGENCY_REGEX, build_xlmr_input_text
from src.utils import get_local_cache_dir, get_logger, get_project_root

logger = get_logger(__name__)


def compute_binary_metrics(eval_pred: Any) -> Dict[str, float]:
    """Hàm tính độ đo đánh giá cho Hugging Face Trainer."""
    logits, labels = eval_pred
    probs = 1.0 / (1.0 + np.exp(-(logits[:, 1] - logits[:, 0])))
    preds = (probs >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(labels, probs))
    except ValueError:
        metrics["roc_auc"] = 0.0
    return metrics


class XLMRPhishingClassifier:
    """Bộ phân loại ngữ nghĩa văn bản email (Subject + Body) dựa trên XLM-RoBERTa."""

    def __init__(
        self,
        model_config: Dict[str, Any],
        project_root: Optional[Path] = None,
        allow_untrained_fallback: bool = True,
    ) -> None:
        self.project_root = project_root or get_project_root()
        self.xlmr_cfg = model_config.get("xlmr", {})
        self.pretrained_name: str = self.xlmr_cfg.get("pretrained_model_name", "xlm-roberta-base")
        self.max_length: int = int(self.xlmr_cfg.get("max_length", 256))
        self.saved_model_dir: Path = self.project_root / self.xlmr_cfg.get("saved_model_dir", "models/xlmr_phishing")
        self.onnx_model_dir: Path = self.project_root / self.xlmr_cfg.get(
            "onnx_model_dir", "models/xlmr_phishing_onnx"
        )
        self.use_onnx_if_available: bool = bool(self.xlmr_cfg.get("use_onnx_if_available", True))
        self.inference_device_pref: str = str(self.xlmr_cfg.get("inference_device", "cpu")).lower()
        self.allow_untrained_fallback = allow_untrained_fallback

        self.tokenizer: Any = None
        self.model: Any = None
        self.ort_session: Any = None
        self.device: str = "cpu"
        self.backend: str = "uninitialized"
        self.is_trained_model: bool = False

    def _has_saved_pytorch_weights(self) -> bool:
        return (self.saved_model_dir / "config.json").exists() and (
            (self.saved_model_dir / "model.safetensors").exists()
            or (self.saved_model_dir / "pytorch_model.bin").exists()
        )

    def _has_saved_onnx_weights(self) -> bool:
        if not self.onnx_model_dir.exists():
            return False
        return any(self.onnx_model_dir.glob("*.onnx"))

    def load_for_inference(self) -> str:
        """
        Nạp trọng số phục vụ suy luận theo thứ tự ưu tiên:
        1. ONNX INT8 (nếu chạy trên CPU và đã xuất file `.onnx`).
        2. PyTorch fine-tuned weights tại `models/xlmr_phishing/` (mặc định trên CPU để giải phóng GPU VRAM cho Qwen 7B).
        3. Chế độ Heuristic Fallback (nếu chưa huấn luyện và `allow_untrained_fallback=True`).
        """
        if self.backend != "uninitialized":
            return self.backend

        has_cuda = False
        try:
            import torch

            has_cuda = torch.cuda.is_available()
            if self.inference_device_pref == "cpu":
                self.device = "cpu"
            elif self.inference_device_pref == "cuda" and has_cuda:
                self.device = "cuda"
            else:
                self.device = "cuda" if has_cuda else "cpu"
        except ImportError:
            self.device = "cpu"

        if self.device == "cpu" and self.use_onnx_if_available and self._has_saved_onnx_weights():
            try:
                import onnxruntime as ort
                from transformers import AutoTokenizer

                onnx_files = sorted(self.onnx_model_dir.glob("*.onnx"))
                self.tokenizer = AutoTokenizer.from_pretrained(str(self.onnx_model_dir))
                self.ort_session = ort.InferenceSession(
                    str(onnx_files[0]),
                    providers=["CPUExecutionProvider"],
                )
                self.backend = "onnx_cpu"
                self.is_trained_model = True
                logger.info(f"Đã nạp mô hình XLM-R ONNX tại {onnx_files[0]}")
                return self.backend
            except Exception as exc:
                logger.warning(f"Không thể nạp ONNX ({exc}), chuyển sang PyTorch...")

        if self._has_saved_pytorch_weights():
            import gc
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            gc.collect()
            if has_cuda:
                torch.cuda.empty_cache()

            use_half = bool(self.device == "cuda" and self.xlmr_cfg.get("fp16", True))
            target_dtype = torch.float16 if use_half else torch.float32

            self.tokenizer = AutoTokenizer.from_pretrained(str(self.saved_model_dir))
            try:
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    str(self.saved_model_dir),
                    dtype=target_dtype,
                    low_cpu_mem_usage=True,
                )
            except TypeError:
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    str(self.saved_model_dir),
                    torch_dtype=target_dtype,
                )
            self.model.to(self.device)
            self.model.eval()
            gc.collect()
            self.backend = f"pytorch_{self.device}"
            self.is_trained_model = True
            logger.info(f"Đã nạp trọng số XLM-R fine-tuned từ {self.saved_model_dir} trên {self.device.upper()}.")
            return self.backend

        if not self.allow_untrained_fallback:
            raise FileNotFoundError(
                f"Chưa tìm thấy trọng số XLM-R đã huấn luyện tại {self.saved_model_dir}. "
                "Hãy chạy `python training/02_train_xlmr.py` trước."
            )

        self.backend = "heuristic_fallback"
        self.is_trained_model = False
        logger.warning(
            f"Chưa có trọng số XLM-R tại {self.saved_model_dir}. "
            "Đang sử dụng bộ ước lượng ngữ nghĩa tạm thời (Heuristic Fallback)."
        )
        return self.backend

    @staticmethod
    def _heuristic_text_score(texts: Sequence[str]) -> np.ndarray:
        scores: List[float] = []
        for txt in texts:
            t = txt or ""
            urg_hits = len(URGENCY_REGEX.findall(t))
            has_link = 1 if ("http://" in t.lower() or "https://" in t.lower() or "www." in t.lower()) else 0
            exclam = min(t.count("!"), 6)
            logit = -2.2 + 0.50 * urg_hits + 0.40 * has_link + 0.22 * exclam
            prob = 1.0 / (1.0 + math.exp(-max(min(logit, 10.0), -10.0)))
            scores.append(float(prob))
        return np.asarray(scores, dtype=np.float32)

    def predict_proba(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Dự đoán mảng xác suất lớp Phishing `P_XLMR` trong đoạn `[0.0, 1.0]` cho danh sách văn bản."""
        self.load_for_inference()
        if not texts:
            return np.zeros(0, dtype=np.float32)

        if self.backend == "heuristic_fallback":
            return self._heuristic_text_score(texts)

        all_probs: List[np.ndarray] = []

        if self.backend == "onnx_cpu":
            input_names = {inp.name for inp in self.ort_session.get_inputs()}
            for start in range(0, len(texts), batch_size):
                batch_texts = list(texts[start : start + batch_size])
                enc = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="np",
                )
                ort_inputs = {k: v for k, v in enc.items() if k in input_names}
                logits = self.ort_session.run(None, ort_inputs)[0]
                exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
                probs = exp_logits[:, 1] / np.sum(exp_logits, axis=-1)
                all_probs.append(probs.astype(np.float32))
            return np.concatenate(all_probs, axis=0)

        import torch

        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_texts = list(texts[start : start + batch_size])
                enc = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                outputs = self.model(**enc)
                probs = torch.softmax(outputs.logits.float(), dim=-1)[:, 1].cpu().numpy()
                all_probs.append(probs.astype(np.float32))

        return np.concatenate(all_probs, axis=0)

    def predict_single(self, subject: str, body: str) -> float:
        """Tính `P_XLMR` cho 1 email từ `subject` và `body`."""
        formatted = build_xlmr_input_text(subject, body)
        return float(self.predict_proba([formatted], batch_size=1)[0])

    def train(
        self,
        train_texts: Sequence[str],
        train_labels: Sequence[int],
        val_texts: Sequence[str],
        val_labels: Sequence[int],
        resume_if_checkpoint_exists: bool = True,
    ) -> Dict[str, Any]:
        """
        Huấn luyện Fine-tune `xlm-roberta-base` trực tiếp trên GPU cục bộ.
        Lưu toàn bộ cache và checkpoint tạm vào `./local_cache/` trên ổ D:, xuất bản tốt nhất ra `models/xlmr_phishing/`.
        """
        cache_root = get_local_cache_dir(self.project_root)
        local_ckpt_dir = cache_root / "xlmr_checkpoints"
        hf_cache_dir = cache_root / "hf_cache"
        ds_cache_dir = hf_cache_dir / "datasets"

        import gc
        import datasets
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )

        datasets.config.HF_DATASETS_CACHE = Path(ds_cache_dir)

        resume_ckpt: Optional[str] = None
        if resume_if_checkpoint_exists:
            local_ckpts = sorted(local_ckpt_dir.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
            valid_ckpts = [p for p in local_ckpts if (p / "trainer_state.json").exists()]
            if valid_ckpts:
                resume_ckpt = str(valid_ckpts[-1])
                logger.info(f"Tìm thấy checkpoint hợp lệ để tiếp tục huấn luyện: {resume_ckpt}")
            else:
                for broken in local_ckpts:
                    shutil.rmtree(broken, ignore_errors=True)

        tokenizer = AutoTokenizer.from_pretrained(self.pretrained_name, cache_dir=str(hf_cache_dir))
        model = AutoModelForSequenceClassification.from_pretrained(
            self.pretrained_name,
            num_labels=2,
            id2label={0: "SAFE", 1: "PHISHING"},
            label2id={"SAFE": 0, "PHISHING": 1},
            cache_dir=str(hf_cache_dir),
        )

        def _tokenize_fn(batch: Dict[str, List[Any]]) -> Dict[str, Any]:
            return tokenizer(batch["text"], truncation=True, max_length=self.max_length)

        train_ds = Dataset.from_dict({"text": list(train_texts), "label": [int(y) for y in train_labels]})
        val_ds = Dataset.from_dict({"text": list(val_texts), "label": [int(y) for y in val_labels]})

        train_ds = train_ds.map(
            _tokenize_fn,
            batched=True,
            remove_columns=["text"],
            cache_file_name=str(ds_cache_dir / "train_xlmr_tokenized.arrow"),
        )
        val_ds = val_ds.map(
            _tokenize_fn,
            batched=True,
            remove_columns=["text"],
            cache_file_name=str(ds_cache_dir / "val_xlmr_tokenized.arrow"),
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        use_fp16 = bool(self.xlmr_cfg.get("fp16", True) and torch.cuda.is_available())
        epochs = float(self.xlmr_cfg.get("epochs", 3))
        train_bs = int(self.xlmr_cfg.get("per_device_train_batch_size", 8))
        eval_bs = int(self.xlmr_cfg.get("per_device_eval_batch_size", 16))
        grad_accum = int(self.xlmr_cfg.get("gradient_accumulation_steps", 4))

        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb < 8.0 and train_bs > 8:
                effective_bs = train_bs * grad_accum
                train_bs = 8
                eval_bs = min(eval_bs, 16)
                grad_accum = max(1, effective_bs // train_bs)
            logger.info(
                f"Huấn luyện XLM-R trên GPU {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM) | "
                f"batch_size={train_bs}, grad_accum={grad_accum}, fp16={use_fp16}"
            )
        else:
            logger.warning("CẢNH BÁO: PyTorch đang chạy trên CPU (torch.cuda.is_available() = False)!")

        steps_per_epoch = max(1, math.ceil(len(train_ds) / (train_bs * grad_accum)))
        total_train_steps = max(1, int(math.ceil(steps_per_epoch * epochs)))
        warmup_ratio = float(self.xlmr_cfg.get("warmup_ratio", 0.1))
        warmup_steps = int(total_train_steps * warmup_ratio)

        training_args = TrainingArguments(
            output_dir=str(local_ckpt_dir),
            num_train_epochs=epochs,
            learning_rate=float(self.xlmr_cfg.get("learning_rate", 2e-5)),
            weight_decay=float(self.xlmr_cfg.get("weight_decay", 0.01)),
            warmup_steps=warmup_steps,
            per_device_train_batch_size=train_bs,
            per_device_eval_batch_size=eval_bs,
            gradient_accumulation_steps=grad_accum,
            fp16=use_fp16,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            logging_steps=50,
            report_to="none",
            seed=42,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=compute_binary_metrics,
        )

        train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
        eval_metrics = trainer.evaluate()

        self.saved_model_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(self.saved_model_dir))
        tokenizer.save_pretrained(str(self.saved_model_dir))
        logger.info(f"Đã lưu trọng số XLM-R tốt nhất vào {self.saved_model_dir}")

        self.tokenizer = tokenizer
        self.model = trainer.model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.backend = f"pytorch_{self.device}"
        self.is_trained_model = True

        return {
            "train_runtime_sec": train_result.metrics.get("train_runtime", 0.0),
            "eval_metrics": eval_metrics,
            "saved_model_dir": str(self.saved_model_dir),
        }

    def export_to_onnx_int8(self) -> Path:
        """Xuất mô hình `models/xlmr_phishing/` sang ONNX INT8 giúp tăng tốc thêm trên CPU."""
        if not self._has_saved_pytorch_weights():
            raise FileNotFoundError(f"Không tìm thấy trọng số tại {self.saved_model_dir} để xuất ONNX.")

        from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig
        from transformers import AutoTokenizer

        raw_onnx_tmp = get_local_cache_dir(self.project_root) / "onnx_export_tmp"
        if raw_onnx_tmp.exists():
            shutil.rmtree(raw_onnx_tmp)
        raw_onnx_tmp.mkdir(parents=True, exist_ok=True)

        ort_model = ORTModelForSequenceClassification.from_pretrained(str(self.saved_model_dir), export=True)
        ort_model.save_pretrained(str(raw_onnx_tmp))

        self.onnx_model_dir.mkdir(parents=True, exist_ok=True)
        quantizer = ORTQuantizer.from_pretrained(raw_onnx_tmp)
        qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
        quantizer.quantize(save_dir=str(self.onnx_model_dir), quantization_config=qconfig)

        tokenizer = AutoTokenizer.from_pretrained(str(self.saved_model_dir))
        tokenizer.save_pretrained(str(self.onnx_model_dir))
        logger.info(f"Đã xuất mô hình ONNX INT8 thành công tại: {self.onnx_model_dir}")
        return self.onnx_model_dir
