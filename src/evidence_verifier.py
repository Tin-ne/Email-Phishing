"""
Bộ kiểm chứng bằng chứng trích dẫn (Evidence Verifier):
Đối chiếu từng câu trích dẫn (`quote`) mà LLM Tầng 2 sinh ra với toàn bộ văn bản gốc của email
(`Subject`, `Sender`, `URLs`, `Body`, `Hidden HTML`, `Attachments`) để chống hiện tượng ảo giác (Hallucination).

Cơ chế kiểm chứng 3 cấp độ:
1. `EXACT`: Khớp chuỗi con chính xác 100% (hoặc không phân biệt hoa/thường).
2. `NORMALIZED`: Khớp chính xác sau khi chuẩn hóa khoảng trắng / ký tự xuống dòng.
3. `FUZZY`: Khớp xấp xỉ cửa sổ trượt (`similarity >= threshold`, mặc định 0.85).
Nếu thấp hơn ngưỡng -> Đánh dấu `UNVERIFIED` (Cảnh báo trích dẫn không xác thực).
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List

from src.eml_parser import ParsedEmail


def _normalize_whitespace(text: str) -> str:
    unescaped = html.unescape(text or "")
    return re.sub(r"\s+", " ", unescaped).strip()


@dataclass
class VerifiedQuote:
    source_field: str
    quote: str
    explanation_vi: str
    is_verified: bool
    match_status: str   # "EXACT" | "NORMALIZED" | "FUZZY" | "TOO_SHORT" | "UNVERIFIED"
    similarity: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_field": self.source_field,
            "quote": self.quote,
            "explanation_vi": self.explanation_vi,
            "is_verified": self.is_verified,
            "match_status": self.match_status,
            "similarity": round(float(self.similarity), 4),
        }


@dataclass
class VerificationReport:
    total_quotes: int = 0
    verified_quotes: int = 0
    unverified_quotes: int = 0
    faithfulness_score: float = 1.0
    items: List[VerifiedQuote] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_quotes": self.total_quotes,
            "verified_quotes": self.verified_quotes,
            "unverified_quotes": self.unverified_quotes,
            "faithfulness_score": round(float(self.faithfulness_score), 4),
            "items": [it.to_dict() for it in self.items],
        }


class EvidenceVerifier:
    """Kiểm tra chéo độ trung thực (Grounding / Faithfulness) của các trích dẫn từ LLM."""

    def __init__(self, fuzzy_threshold: float = 0.85, min_quote_chars: int = 6) -> None:
        self.fuzzy_threshold = float(fuzzy_threshold)
        self.min_quote_chars = int(min_quote_chars)

    def _sliding_best_ratio(self, needle_norm: str, haystack_norm: str) -> float:
        """Tính độ tương đồng cao nhất của `needle_norm` trong `haystack_norm` bằng cửa sổ trượt."""
        if not needle_norm or not haystack_norm:
            return 0.0
        n_len = len(needle_norm)
        h_len = len(haystack_norm)
        if n_len >= h_len:
            return SequenceMatcher(None, needle_norm, haystack_norm).ratio()

        step = max(1, n_len // 4)
        best = 0.0
        # Giới hạn tìm kiếm trên tối đa 20,000 ký tự đầu để đảm bảo tốc độ mili-giây
        hay_limited = haystack_norm[:20000]
        for start in range(0, max(1, len(hay_limited) - n_len + 1), step):
            window = hay_limited[start : start + int(n_len * 1.15)]
            score = SequenceMatcher(None, needle_norm, window).ratio()
            if score > best:
                best = score
                if best >= 0.96:
                    break
        return best

    def verify(
        self,
        evidence_quotes: List[Dict[str, Any]],
        parsed_email: ParsedEmail,
    ) -> VerificationReport:
        """Đối chiếu danh sách `evidence_quotes` của LLM với nội dung gốc của `parsed_email`."""
        if not evidence_quotes:
            return VerificationReport(
                total_quotes=0,
                verified_quotes=0,
                unverified_quotes=0,
                faithfulness_score=1.0,
                items=[],
            )

        raw_haystack = parsed_email.full_searchable_text
        raw_haystack_lower = raw_haystack.lower()
        norm_haystack = _normalize_whitespace(raw_haystack).lower()

        verified_items: List[VerifiedQuote] = []
        verified_count = 0

        for raw_item in evidence_quotes:
            src_field = str(raw_item.get("source_field", "Body"))
            quote = str(raw_item.get("quote", "")).strip()
            explanation_vi = str(raw_item.get("explanation_vi", "")).strip()

            if len(quote) < self.min_quote_chars:
                # Cho phép URL/tên tệp ngắn nếu khớp chính xác hoàn toàn
                if quote and quote.lower() in raw_haystack_lower:
                    verified_count += 1
                    verified_items.append(
                        VerifiedQuote(src_field, quote, explanation_vi, True, "EXACT", 1.0)
                    )
                else:
                    verified_items.append(
                        VerifiedQuote(src_field, quote, explanation_vi, False, "TOO_SHORT", 0.0)
                    )
                continue

            # Cấp 1: Khớp chính xác chuỗi con
            if quote in raw_haystack or quote.lower() in raw_haystack_lower:
                verified_count += 1
                verified_items.append(
                    VerifiedQuote(src_field, quote, explanation_vi, True, "EXACT", 1.0)
                )
                continue

            # Cấp 2: Khớp sau chuẩn hóa khoảng trắng / xuống dòng / HTML entities
            norm_quote = _normalize_whitespace(quote).lower()
            if norm_quote and norm_quote in norm_haystack:
                verified_count += 1
                verified_items.append(
                    VerifiedQuote(src_field, quote, explanation_vi, True, "NORMALIZED", 0.98)
                )
                continue

            # Cấp 3: So khớp mờ (Fuzzy Sliding Window)
            sim = self._sliding_best_ratio(norm_quote, norm_haystack)
            if sim >= self.fuzzy_threshold:
                verified_count += 1
                verified_items.append(
                    VerifiedQuote(src_field, quote, explanation_vi, True, "FUZZY", sim)
                )
            else:
                verified_items.append(
                    VerifiedQuote(src_field, quote, explanation_vi, False, "UNVERIFIED", sim)
                )

        total = len(verified_items)
        unverified = total - verified_count
        faithfulness = float(verified_count) / float(total) if total > 0 else 1.0

        return VerificationReport(
            total_quotes=total,
            verified_quotes=verified_count,
            unverified_quotes=unverified,
            faithfulness_score=faithfulness,
            items=verified_items,
        )
