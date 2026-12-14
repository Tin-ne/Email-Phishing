"""
Bộ phân tích cú pháp email RFC 5322 / MIME (.eml) và chuẩn hóa đầu vào văn bản nhanh.
Trích xuất đầy đủ:
- Subject, Sender (Display Name + Email + Domain), Receiver, Reply-To, Return-Path, Date
- Nội dung văn bản thuần (Plain Text), mã HTML thô, và phần văn bản ẩn / HTML comment
- Danh sách URL (từ cả text và thuộc tính href) + cặp bất đối xứng Anchor Text vs. Href
- Danh sách tệp đính kèm (tên file, phần mở rộng, MIME type, dung lượng byte)
- Toàn bộ trường Header phục vụ Security Auditor (SPF, DKIM, DMARC, Received...)
"""

from __future__ import annotations

import email
import email.policy
import re
from dataclasses import dataclass, field
from email.utils import getaddresses, parseaddr
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Comment

URL_REGEX = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'\)\]]+",
    flags=re.IGNORECASE,
)

EMAIL_IN_TEXT_REGEX = re.compile(
    r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
)

DOMAIN_LIKE_REGEX = re.compile(
    r"^(?:https?://)?(?:www\.)?([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+)(?:/.*)?$",
    flags=re.IGNORECASE,
)


@dataclass
class AttachmentInfo:
    filename: str
    extension: str
    content_type: str
    size_bytes: int


@dataclass
class AnchorMismatch:
    visible_text: str
    visible_domain: str
    href_url: str
    href_domain: str


@dataclass
class ParsedEmail:
    subject: str = ""
    sender: str = ""
    sender_name: str = ""
    sender_email: str = ""
    sender_domain: str = ""
    receiver: str = ""
    reply_to: str = ""
    reply_to_email: str = ""
    reply_to_domain: str = ""
    return_path: str = ""
    return_path_domain: str = ""
    date: str = ""
    message_id: str = ""
    body_text: str = ""
    body_html: str = ""
    hidden_or_comment_text: str = ""
    urls: List[str] = field(default_factory=list)
    anchor_mismatches: List[AnchorMismatch] = field(default_factory=list)
    attachments: List[AttachmentInfo] = field(default_factory=list)
    headers: Dict[str, List[str]] = field(default_factory=dict)
    is_eml: bool = False

    @property
    def raw_body_for_features(self) -> str:
        """Trả về HTML gốc (nếu có) kết hợp text để bộ trích xuất đếm chính xác thẻ HTML & URL."""
        if self.body_html and self.body_text:
            return f"{self.body_text}\n{self.body_html}"
        return self.body_html or self.body_text

    @property
    def full_searchable_text(self) -> str:
        """Toàn bộ văn bản xuất hiện trong email phục vụ Evidence Verifier đối chiếu trích dẫn."""
        parts = [
            self.subject,
            self.sender,
            self.reply_to,
            self.return_path,
            self.receiver,
            self.body_text,
            self.hidden_or_comment_text,
            "\n".join(self.urls),
            "\n".join(att.filename for att in self.attachments),
        ]
        return "\n".join(p for p in parts if p)

    def to_feature_dict(self) -> Dict[str, Any]:
        """Chuyển đổi sang dictionary tương thích trực tiếp với `feature_extractor.py`."""
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "date": self.date,
            "subject": self.subject,
            "body": self.raw_body_for_features,
            "clean_body": self.body_text,
            "urls": 1 if len(self.urls) > 0 else 0,
            "extracted_urls": self.urls,
            "anchor_mismatch_count": len(self.anchor_mismatches),
        }


def extract_email_and_domain(raw_address: str) -> Tuple[str, str, str]:
    """Tách `(display_name, email_addr, domain)` an toàn kể cả khi chuỗi From có dấu ngoặc kép lồng nhau."""
    if not raw_address:
        return "", "", ""
    raw_str = str(raw_address).strip()

    # Trường hợp giả mạo dạng: `"PayPal <service@paypal.com>" <alert@evil.top>`
    # `getaddresses` hoặc tìm `<...>` cuối cùng sẽ lấy đúng địa chỉ thực thi SMTP ở cuối
    angle_matches = re.findall(r"<([^<>@\s]+@[^<>@\s]+)>", raw_str)
    if angle_matches:
        real_email = angle_matches[-1].strip().lower()
        last_bracket_idx = raw_str.rfind(f"<{angle_matches[-1]}>")
        display_name = raw_str[:last_bracket_idx].strip().strip('"').strip("'")
    else:
        name, addr = parseaddr(raw_str)
        if addr and "@" in addr:
            real_email = addr.strip().lower()
            display_name = name.strip()
        else:
            found = EMAIL_IN_TEXT_REGEX.findall(raw_str)
            real_email = found[-1].lower() if found else ""
            display_name = raw_str.replace(real_email, "").strip(" <>\"'") if real_email else raw_str

    domain = real_email.split("@", 1)[1].lower().strip() if "@" in real_email else ""
    return display_name, real_email, domain


def extract_domain_from_url(url: str) -> str:
    """Trích xuất hostname chữ thường từ URL."""
    u = url.strip()
    if u.lower().startswith("www."):
        u = "http://" + u
    try:
        parsed = urlparse(u)
        host = (parsed.hostname or "").lower().strip(".")
        if host.startswith("www."):
            host = host[4:]
        return host
    except Exception:
        return ""


def _registrable_root(domain: str) -> str:
    """Lấy phần tên miền gốc gần đúng (2 hoặc 3 nhãn cuối với .com.vn / .co.uk) để so sánh bất đối xứng."""
    if not domain:
        return ""
    parts = domain.lower().strip(".").split(".")
    if len(parts) >= 3 and parts[-2] in {"com", "net", "org", "edu", "gov", "co", "ac"} and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return domain


def parse_html_content(html_str: str) -> Tuple[str, str, List[str], List[AnchorMismatch]]:
    """
    Phân tích nội dung HTML:
    - Trả về `(visible_text, hidden_and_comments_text, href_urls, anchor_mismatches)`.
    - Giữ lại HTML comments và các phần tử ẩn (`display:none`, `font-size:0/1px`, `visibility:hidden`)
      để phát hiện tấn công Prompt Injection ẩn!
    """
    if not html_str:
        return "", "", [], []

    soup = BeautifulSoup(html_str, "html.parser")
    hidden_chunks: List[str] = []

    # 1. Thu thập HTML comments (nơi kẻ tấn công hay giấu lệnh Prompt Injection)
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        c_text = str(comment).strip()
        if c_text:
            hidden_chunks.append(c_text)
        comment.extract()

    # 2. Thu thập thẻ có CSS ẩn (display:none, visibility:hidden, font-size:0/1px)
    for tag in soup.find_all(style=True):
        style_val = (tag.get("style") or "").lower().replace(" ", "")
        if (
            "display:none" in style_val
            or "visibility:hidden" in style_val
            or "opacity:0" in style_val
            or "font-size:0" in style_val
            or "font-size:1px" in style_val
        ):
            h_txt = tag.get_text(" ", strip=True)
            if h_txt:
                hidden_chunks.append(h_txt)

    # 3. Thu thập URL từ thẻ <a href="..."> và kiểm tra lệch tên miền hiển thị
    href_urls: List[str] = []
    mismatches: List[AnchorMismatch] = []
    for a_tag in soup.find_all("a", href=True):
        href = str(a_tag.get("href") or "").strip()
        if not href or href.lower().startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        href_urls.append(href)
        vis_text = a_tag.get_text(" ", strip=True)
        dom_match = DOMAIN_LIKE_REGEX.match(vis_text)
        if dom_match:
            vis_domain = dom_match.group(1).lower()
            if vis_domain.startswith("www."):
                vis_domain = vis_domain[4:]
            href_domain = extract_domain_from_url(href)
            if href_domain and vis_domain and _registrable_root(href_domain) != _registrable_root(vis_domain):
                mismatches.append(
                    AnchorMismatch(
                        visible_text=vis_text,
                        visible_domain=vis_domain,
                        href_url=href,
                        href_domain=href_domain,
                    )
                )

    # Loại bỏ script/style trước khi lấy văn bản đọc được
    for tag in soup(["script", "style", "head", "noscript"]):
        tag.decompose()

    visible_text = soup.get_text(separator="\n", strip=True)
    visible_text = re.sub(r"\n{3,}", "\n\n", visible_text)
    return visible_text, "\n".join(hidden_chunks), href_urls, mismatches


def extract_urls_from_text(text: str) -> List[str]:
    """Trích xuất danh sách URL duy nhất giữ nguyên thứ tự xuất hiện."""
    if not text:
        return []
    found = URL_REGEX.findall(text)
    cleaned: List[str] = []
    seen = set()
    for u in found:
        u_clean = u.rstrip(".,;:!?)>\"'")
        if u_clean and u_clean not in seen:
            seen.add(u_clean)
            cleaned.append(u_clean)
    return cleaned


def parse_eml_bytes(raw_bytes: bytes) -> ParsedEmail:
    """Đọc nội dung nhị phân của tệp `.eml` và trả về đối tượng `ParsedEmail` đầy đủ."""
    msg = email.message_from_bytes(raw_bytes, policy=email.policy.default)

    headers_dict: Dict[str, List[str]] = {}
    for k, v in msg.items():
        key_lower = k.lower()
        headers_dict.setdefault(key_lower, []).append(str(v))

    subject = str(msg.get("Subject", "") or "").strip()
    sender_raw = str(msg.get("From", "") or "").strip()
    receiver_raw = ", ".join(str(x) for x in msg.get_all("To", []) + msg.get_all("Cc", [])).strip()
    reply_to_raw = str(msg.get("Reply-To", "") or "").strip()
    return_path_raw = str(msg.get("Return-Path", "") or "").strip()
    date_raw = str(msg.get("Date", "") or "").strip()
    message_id = str(msg.get("Message-ID", "") or "").strip()

    sender_name, sender_email, sender_domain = extract_email_and_domain(sender_raw)
    _, reply_to_email, reply_to_domain = extract_email_and_domain(reply_to_raw)
    _, return_path_email, return_path_domain = extract_email_and_domain(return_path_raw)

    plain_parts: List[str] = []
    html_parts: List[str] = []
    attachments: List[AttachmentInfo] = []

    if msg.is_multipart():
        for part in msg.walk():
            if part.is_multipart():
                continue
            content_disposition = str(part.get_content_disposition() or "").lower()
            filename = part.get_filename()
            content_type = str(part.get_content_type() or "application/octet-stream").lower()

            if filename or content_disposition == "attachment":
                fname = str(filename or "unnamed_attachment").strip()
                ext = Path(fname).suffix.lower()
                payload_bytes = part.get_payload(decode=True) or b""
                attachments.append(
                    AttachmentInfo(
                        filename=fname,
                        extension=ext,
                        content_type=content_type,
                        size_bytes=len(payload_bytes),
                    )
                )
                continue

            try:
                content = part.get_content()
                if not isinstance(content, str):
                    payload = part.get_payload(decode=True) or b""
                    charset = part.get_content_charset() or "utf-8"
                    content = payload.decode(charset, errors="replace")
            except Exception:
                payload = part.get_payload(decode=True) or b""
                content = payload.decode("utf-8", errors="replace")

            if content_type == "text/plain":
                plain_parts.append(content)
            elif content_type == "text/html":
                html_parts.append(content)
    else:
        content_type = str(msg.get_content_type() or "text/plain").lower()
        try:
            content = msg.get_content()
            if not isinstance(content, str):
                payload = msg.get_payload(decode=True) or b""
                content = payload.decode(msg.get_content_charset() or "utf-8", errors="replace")
        except Exception:
            payload = msg.get_payload(decode=True) or b""
            content = payload.decode("utf-8", errors="replace")

        if content_type == "text/html":
            html_parts.append(content)
        else:
            plain_parts.append(content)

    raw_html = "\n".join(html_parts).strip()
    html_visible_text, hidden_text, href_urls, anchor_mismatches = parse_html_content(raw_html)
    plain_text = "\n".join(plain_parts).strip()

    # Ưu tiên kết hợp plain_text và html_visible_text (nếu plain_text rỗng thì lấy từ HTML)
    body_text = plain_text if plain_text else html_visible_text
    if plain_text and html_visible_text and html_visible_text not in plain_text:
        # Phòng trường hợp multipart/alternative có nội dung khác biệt cố ý giữa text và html
        if len(html_visible_text) > len(plain_text) * 1.3:
            body_text = f"{plain_text}\n{html_visible_text}"

    all_urls: List[str] = []
    seen_urls = set()
    for u in href_urls + extract_urls_from_text(body_text) + extract_urls_from_text(subject):
        if u not in seen_urls:
            seen_urls.add(u)
            all_urls.append(u)

    return ParsedEmail(
        subject=subject,
        sender=sender_raw,
        sender_name=sender_name,
        sender_email=sender_email,
        sender_domain=sender_domain,
        receiver=receiver_raw,
        reply_to=reply_to_raw,
        reply_to_email=reply_to_email or "",
        reply_to_domain=reply_to_domain,
        return_path=return_path_email or return_path_raw,
        return_path_domain=return_path_domain,
        date=date_raw,
        message_id=message_id,
        body_text=body_text,
        body_html=raw_html,
        hidden_or_comment_text=hidden_text,
        urls=all_urls,
        anchor_mismatches=anchor_mismatches,
        attachments=attachments,
        headers=headers_dict,
        is_eml=True,
    )


def parse_eml_file(file_path: Path | str) -> ParsedEmail:
    """Đọc tệp `.eml` từ ổ đĩa."""
    raw_bytes = Path(file_path).read_bytes()
    return parse_eml_bytes(raw_bytes)


def parse_raw_text_input(
    subject: str = "",
    body: str = "",
    sender: str = "",
    receiver: str = "",
) -> ParsedEmail:
    """
    Chuẩn hóa đầu vào khi người dùng nhập nhanh Subject/Body/Sender trên Web Demo
    hoặc khi đánh giá mẫu từ CSV không có tệp `.eml`.
    """
    sender_str = (sender or "").strip()
    subject_str = (subject or "").strip()
    body_str = (body or "").strip()
    receiver_str = (receiver or "").strip()

    sender_name, sender_email, sender_domain = extract_email_and_domain(sender_str)

    looks_like_html = bool(re.search(r"<(?:html|body|div|p|a|table|form|script)\b", body_str, flags=re.IGNORECASE))
    if looks_like_html:
        visible_text, hidden_text, href_urls, mismatches = parse_html_content(body_str)
        raw_html = body_str
        clean_text = visible_text if visible_text else body_str
    else:
        clean_text = body_str
        raw_html = ""
        hidden_text = ""
        href_urls = []
        mismatches = []

    all_urls: List[str] = []
    seen = set()
    for u in href_urls + extract_urls_from_text(body_str) + extract_urls_from_text(subject_str):
        if u not in seen:
            seen.add(u)
            all_urls.append(u)

    return ParsedEmail(
        subject=subject_str,
        sender=sender_str,
        sender_name=sender_name,
        sender_email=sender_email,
        sender_domain=sender_domain,
        receiver=receiver_str,
        body_text=clean_text,
        body_html=raw_html,
        hidden_or_comment_text=hidden_text,
        urls=all_urls,
        anchor_mismatches=mismatches,
        attachments=[],
        headers={},
        is_eml=False,
    )
