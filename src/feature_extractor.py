"""
Trích xuất đúng 15 đặc trưng cấu trúc & từ vựng (dùng chung nhất quán cho cả CSV huấn luyện và file .eml / Text suy luận)
cùng hàm chuẩn hóa văn bản đầu vào cho XLM-RoBERTa.
Hỗ trợ song ngữ Anh - Việt để sẵn sàng mở rộng sang tập dữ liệu email lừa đảo tiếng Việt.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Union

import numpy as np
import pandas as pd

from src.eml_parser import (
    ParsedEmail,
    extract_domain_from_url,
    extract_email_and_domain,
    extract_urls_from_text,
)

STRUCTURAL_FEATURE_NAMES: List[str] = [
    "url_count",
    "has_ip_url",
    "shortened_url_count",
    "suspicious_tld_count",
    "deceptive_url_count",
    "sender_freemail_or_missing",
    "sender_brand_spoof",
    "subject_length",
    "subject_caps_ratio",
    "body_length_chars",
    "body_caps_ratio",
    "exclamation_question_count",
    "currency_mention_count",
    "urgency_keyword_count",
    "html_tag_count",
]

ALL_16_FEATURE_NAMES: List[str] = ["p_xlmr"] + STRUCTURAL_FEATURE_NAMES

FEATURE_LABELS_VI: Dict[str, str] = {
    "p_xlmr": "Xác suất ngữ nghĩa XLM-RoBERTa (p_xlmr)",
    "url_count": "Số lượng đường dẫn URL",
    "has_ip_url": "URL dùng địa chỉ IP trực tiếp",
    "shortened_url_count": "Số lượng URL rút gọn (bit.ly, tinyurl...)",
    "suspicious_tld_count": "Số tên miền đuôi rủi ro cao (.top, .xyz, .click...)",
    "deceptive_url_count": "Số URL đánh lừa (@, punycode, lệch anchor, quá nhiều subdomain)",
    "sender_freemail_or_missing": "Người gửi trống hoặc dùng webmail miễn phí",
    "sender_brand_spoof": "Tên hiển thị người gửi mạo danh thương hiệu/email khác",
    "subject_length": "Độ dài tiêu đề (ký tự)",
    "subject_caps_ratio": "Tỷ lệ chữ IN HOA trong tiêu đề",
    "body_length_chars": "Độ dài nội dung email (ký tự)",
    "body_caps_ratio": "Tỷ lệ chữ IN HOA trong nội dung",
    "exclamation_question_count": "Số dấu cảm thán & chấm hỏi (!, ?)",
    "currency_mention_count": "Số lần đề cập tiền tệ & con số tài chính ($, VNĐ, USD...)",
    "urgency_keyword_count": "Số từ khóa khẩn cấp / dụ xác thực (Anh + Việt)",
    "html_tag_count": "Số lượng thẻ HTML / Form nhúng",
}

URL_SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "cutt.ly",
    "rb.gy",
    "rebrand.ly",
    "shorturl.at",
    "tiny.cc",
    "bit.do",
    "clck.ru",
    "s.id",
    "by.com.vn",
}

SUSPICIOUS_TLDS = {
    "xyz",
    "top",
    "club",
    "work",
    "click",
    "link",
    "gq",
    "tk",
    "ml",
    "cf",
    "ga",
    "zip",
    "mov",
    "icu",
    "buzz",
    "pw",
    "cc",
    "info",
    "biz",
    "live",
    "online",
    "site",
    "shop",
    "vip",
    "support",
    "security",
}

FREEMAIL_DOMAINS = {
    "gmail.com",
    "yahoo.com",
    "yahoo.co.uk",
    "hotmail.com",
    "outlook.com",
    "live.com",
    "msn.com",
    "aol.com",
    "mail.com",
    "yandex.com",
    "yandex.ru",
    "protonmail.com",
    "proton.me",
    "icloud.com",
    "gmx.com",
    "zoho.com",
    "maktoob.com",
    "mail.ru",
}

# Các thương hiệu phổ biến quốc tế + Việt Nam hay bị giả mạo trong Display Name
MONITORED_BRANDS: Dict[str, tuple[str, ...]] = {
    "paypal": ("paypal.com",),
    "microsoft": ("microsoft.com", "office.com", "live.com", "microsoftonline.com"),
    "apple": ("apple.com", "icloud.com"),
    "google": ("google.com", "gmail.com"),
    "amazon": ("amazon.com",),
    "netflix": ("netflix.com",),
    "facebook": ("facebook.com", "facebookmail.com", "meta.com"),
    "dhl": ("dhl.com",),
    "fedex": ("fedex.com",),
    "cpanel": ("cpanel.com", "cpanel.net"),
    "ebay": ("ebay.com",),
    "bank of america": ("bankofamerica.com",),
    "chase": ("chase.com",),
    "wells fargo": ("wellsfargo.com",),
    # Thương hiệu ngân hàng / dịch vụ số phổ biến tại Việt Nam
    "vietcombank": ("vietcombank.com.vn",),
    "techcombank": ("techcombank.com.vn",),
    "bidv": ("bidv.com.vn",),
    "vietinbank": ("vietinbank.vn",),
    "mbbank": ("mbbank.com.vn",),
    "agribank": ("agribank.com.vn",),
    "acb": ("acb.com.vn",),
    "vpbank": ("vpbank.com.vn",),
    "tpbank": ("tpb.vn",),
    "sacombank": ("sacombank.com.vn",),
    "momo": ("momo.vn",),
    "zalopay": ("zalopay.vn",),
    "vnpt": ("vnpt.vn",),
    "viettel": ("viettel.com.vn", "viettelpost.com.vn"),
}

IPV4_HOST_REGEX = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
HTML_TAG_REGEX = re.compile(
    r"<\s*(?:html|body|a|form|input|button|script|iframe|img|table|div|span|p|meta|link)\b",
    flags=re.IGNORECASE,
)
STRIP_HTML_REGEX = re.compile(r"<[^>]+>")
WHITESPACE_REGEX = re.compile(r"[ \t]+")

CURRENCY_REGEX = re.compile(
    r"(?:[\$€£¥₫]|\b(?:usd|us\$|eur|gbp|vnd|vnđ|million|billion|trillion|triệu|tỷ\s*đồng)\b)",
    flags=re.IGNORECASE,
)

# Từ khóa khẩn cấp, đe dọa khóa tài khoản, xác thực thông tin, tài chính bất thường (Anh + Việt)
URGENCY_REGEX = re.compile(
    r"\b(?:"
    r"urgent|immediately|verify|verification|suspended|suspension|restrict(?:ed)?|"
    r"unauthorized|confirm|password|credential|login|sign\s*in|click\s+here|"
    r"expire[sd]?|expiring|security\s+alert|update\s+your\s+account|bank\s+account|"
    r"wire\s+transfer|beneficiary|inheritance|confidential|winner|lottery|otp|"
    r"khẩn\s+cấp|ngay\s+lập\s+tức|xác\s+minh|xác\s+nhận|tạm\s+khóa|khóa\s+tài\s+khoản|"
    r"mật\s+khẩu|đăng\s+nhập|bảo\s+mật|giao\s+dịch\s+bất\s+thường|sinh\s+trắc\s+học|"
    r"chuyển\s+khoản|trúng\s+thưởng|quá\s+hạn|mã\s+otp"
    r")\b",
    flags=re.IGNORECASE,
)


def clean_text_for_xlmr(raw_text: str, max_chars: int = 4000) -> str:
    """Làm sạch thẻ HTML thô và khoảng trắng dư thừa để tạo đầu vào chuẩn cho XLM-RoBERTa."""
    if not raw_text:
        return ""
    text = str(raw_text)[: max_chars * 3]
    if "<" in text and ">" in text:
        text = STRIP_HTML_REGEX.sub(" ", text)
    text = WHITESPACE_REGEX.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:max_chars]


def build_xlmr_input_text(subject: str, body: str, max_body_chars: int = 4000) -> str:
    """
    Ghép Subject + Body theo định dạng chuẩn duy nhất dùng cho cả lúc Fine-tune XLM-R
    lẫn lúc Suy luận Online để triệt tiêu độ lệch huấn luyện - suy luận (train-serve skew).
    """
    clean_subj = clean_text_for_xlmr(subject or "", max_chars=512)
    clean_body = clean_text_for_xlmr(body or "", max_chars=max_body_chars)
    return f"Subject: {clean_subj}\nBody: {clean_body}"


def _compute_caps_ratio(text: str) -> float:
    """Tỷ lệ chữ in hoa trên tổng số chữ cái (hỗ trợ đầy đủ Unicode tiếng Việt có dấu)."""
    if not text:
        return 0.0
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if not alpha_chars:
        return 0.0
    upper_count = sum(1 for ch in alpha_chars if ch.isupper())
    return float(upper_count) / float(len(alpha_chars))


def _check_sender_brand_spoof(display_name: str, sender_email: str, sender_domain: str) -> int:
    """
    Kiểm tra xem Display Name có:
    1. Chứa một địa chỉ email khác với địa chỉ thực tế trong `<...>`, HOẶC
    2. Mạo danh tên thương hiệu lớn nhưng domain người gửi không thuộc thương hiệu đó.
    """
    if not display_name:
        return 0
    disp_lower = display_name.lower()

    # 1. Display name cài cắm email giả (ví dụ: "service@paypal.com" <alert@evil.top>)
    embedded_emails = re.findall(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", disp_lower)
    for emb in embedded_emails:
        if sender_email and emb.lower() != sender_email.lower():
            return 1

    # 2. Display name chứa tên thương hiệu nhưng sender_domain không khớp
    for brand_kw, official_domains in MONITORED_BRANDS.items():
        if brand_kw in disp_lower:
            if not sender_domain:
                return 1
            if not any(sender_domain == d or sender_domain.endswith("." + d) for d in official_domains):
                return 1

    return 0


def extract_structural_features(record: Union[ParsedEmail, Mapping[str, Any]]) -> Dict[str, float]:
    """
    Trích xuất chính xác 15 đặc trưng cấu trúc từ một `ParsedEmail` hoặc một dòng dictionary/Series CSV.
    """
    if isinstance(record, ParsedEmail):
        data = record.to_feature_dict()
    else:
        data = dict(record)

    sender_raw = str(data.get("sender") or "")
    subject_raw = str(data.get("subject") or "")
    body_raw = str(data.get("body") or "")
    clean_body = str(data.get("clean_body") or clean_text_for_xlmr(body_raw, max_chars=25000))
    csv_urls_flag = int(pd.to_numeric(data.get("urls", 0), errors="coerce") or 0)
    anchor_mismatch_count = int(data.get("anchor_mismatch_count", 0) or 0)

    # 1. Phân tích URL
    urls_list: List[str] = list(data.get("extracted_urls") or [])
    if not urls_list:
        urls_list = extract_urls_from_text(f"{subject_raw}\n{body_raw}")

    url_count = max(len(urls_list), 1 if csv_urls_flag > 0 else 0)
    has_ip_url = 0
    shortened_url_count = 0
    suspicious_tld_count = 0
    deceptive_url_count = anchor_mismatch_count

    for u in urls_list:
        host = extract_domain_from_url(u)
        if not host:
            continue
        if IPV4_HOST_REGEX.match(host):
            has_ip_url = 1
        if host in URL_SHORTENERS:
            shortened_url_count += 1
        tld = host.rsplit(".", 1)[-1] if "." in host else ""
        if tld in SUSPICIOUS_TLDS:
            suspicious_tld_count += 1
        # URL chứa ký tự '@', punycode 'xn--', hoặc quá nhiều cấp tên miền phụ (>= 4 dấu chấm)
        if "@" in u.split("?", 1)[0] or "xn--" in host or host.count(".") >= 4:
            deceptive_url_count += 1

    # 2. Phân tích người gửi (Sender)
    disp_name, sender_email, sender_domain = extract_email_and_domain(sender_raw)
    if sender_domain:
        sender_tld = sender_domain.rsplit(".", 1)[-1] if "." in sender_domain else ""
        if sender_tld in SUSPICIOUS_TLDS:
            suspicious_tld_count += 1

    sender_freemail_or_missing = 1 if (not sender_domain or sender_domain in FREEMAIL_DOMAINS) else 0
    sender_brand_spoof = _check_sender_brand_spoof(disp_name, sender_email, sender_domain)

    # 3. Đặc trưng hình thái & từ vựng trên Subject + Body
    subj_clean = subject_raw.strip()
    subject_length = len(subj_clean)
    subject_caps_ratio = _compute_caps_ratio(subj_clean)

    body_length_chars = len(clean_body)
    # Giới hạn đoạn đầu 10,000 ký tự khi tính tỷ lệ chữ hoa để tối ưu tốc độ với email quá lớn
    body_caps_ratio = _compute_caps_ratio(clean_body[:10000])

    combined_text = f"{subj_clean}\n{clean_body[:15000]}"
    exclamation_question_count = combined_text.count("!") + combined_text.count("?")
    currency_mention_count = len(CURRENCY_REGEX.findall(combined_text))
    urgency_keyword_count = len(URGENCY_REGEX.findall(combined_text))
    html_tag_count = len(HTML_TAG_REGEX.findall(body_raw[:30000]))

    return {
        "url_count": float(url_count),
        "has_ip_url": float(has_ip_url),
        "shortened_url_count": float(shortened_url_count),
        "suspicious_tld_count": float(suspicious_tld_count),
        "deceptive_url_count": float(deceptive_url_count),
        "sender_freemail_or_missing": float(sender_freemail_or_missing),
        "sender_brand_spoof": float(sender_brand_spoof),
        "subject_length": float(subject_length),
        "subject_caps_ratio": round(float(subject_caps_ratio), 4),
        "body_length_chars": float(body_length_chars),
        "body_caps_ratio": round(float(body_caps_ratio), 4),
        "exclamation_question_count": float(exclamation_question_count),
        "currency_mention_count": float(currency_mention_count),
        "urgency_keyword_count": float(urgency_keyword_count),
        "html_tag_count": float(html_tag_count),
    }


def extract_features_dataframe(df: pd.DataFrame, show_progress: bool = False) -> pd.DataFrame:
    """
    Trích xuất hàng loạt 15 đặc trưng cấu trúc cho DataFrame lớn (~50,000 mẫu) và trả về DataFrame
    có đúng thứ tự 15 cột chuẩn trong `STRUCTURAL_FEATURE_NAMES`.
    """
    records = df[["sender", "subject", "body", "urls"]].to_dict(orient="records")
    iterator = records
    if show_progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(records, desc="Trích xuất 15 đặc trưng cấu trúc")
        except ImportError:
            pass

    feat_rows = [extract_structural_features(rec) for rec in iterator]
    feat_df = pd.DataFrame(feat_rows, index=df.index)
    return feat_df[STRUCTURAL_FEATURE_NAMES].astype(np.float32)


def assemble_16_feature_vector(
    p_xlmr: float,
    structural_features: Mapping[str, float],
) -> pd.DataFrame:
    """Ghép xác suất `p_xlmr` và 15 đặc trưng cấu trúc thành DataFrame 1 dòng đúng 16 cột chuẩn."""
    row = {"p_xlmr": float(p_xlmr)}
    for col in STRUCTURAL_FEATURE_NAMES:
        row[col] = float(structural_features.get(col, 0.0))
    return pd.DataFrame([row], columns=ALL_16_FEATURE_NAMES).astype(np.float32)
