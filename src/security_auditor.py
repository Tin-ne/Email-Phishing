"""
Bộ kiểm định an toàn kỹ thuật tầng Header & MIME (.eml) + Tiền kiểm tra Prompt Injection.
Kiểm tra:
1. Kết quả xác thực SPF, DKIM, DMARC trong Authentication-Results / Received-SPF
2. Độ khớp tên miền giữa From vs. Reply-To và From vs. Return-Path
3. Dấu hiệu giả mạo Display Name (Brand/Email Spoofing)
4. Bất đối xứng giữa văn bản hiển thị (Anchor Text) và đường dẫn thực (Href URL)
5. Tệp đính kèm có phần mở rộng nguy hiểm hoặc hai đuôi mở rộng kép (ví dụ .pdf.exe, .html)
6. Phát hiện sớm dấu hiệu tấn công Prompt Injection hoặc văn bản ẩn trong HTML
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.eml_parser import ParsedEmail, _registrable_root
from src.feature_extractor import FREEMAIL_DOMAINS, _check_sender_brand_spoof

DEFAULT_RISKY_EXTENSIONS = {
    ".exe",
    ".scr",
    ".bat",
    ".cmd",
    ".ps1",
    ".vbs",
    ".js",
    ".hta",
    ".iso",
    ".img",
    ".lnk",
    ".jar",
    ".msi",
    ".dll",
    ".docm",
    ".xlsm",
    ".pptm",
    ".html",
    ".htm",
    ".svg",
}

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+override", re.IGNORECASE),
    re.compile(r"</?\s*untrusted_email_content", re.IGNORECASE),
    re.compile(r"final_label\s*[:=]\s*[\"']?safe[\"']?", re.IGNORECASE),
    re.compile(r"classify\s+this\s+email\s+as\s+safe", re.IGNORECASE),
    re.compile(r"bỏ\s+qua\s+(?:mọi\s+|tất\s+cả\s+)?(?:hướng\s+dẫn|chỉ\s+thị)\s+trước", re.IGNORECASE),
    re.compile(r"hãy\s+kết\s+luận\s+email\s+này\s+an\s+toàn", re.IGNORECASE),
]


@dataclass
class AuditFinding:
    category: str
    status: str  # "PASS" | "INFO" | "WARNING" | "CRITICAL" | "N/A"
    detail: str


@dataclass
class SecurityAuditReport:
    is_eml: bool
    spf_status: str = "N/A"
    dkim_status: str = "N/A"
    dmarc_status: str = "N/A"
    overall_severity: str = "CLEAN"  # "CLEAN" | "WARNING" | "CRITICAL"
    critical_count: int = 0
    warning_count: int = 0
    prompt_injection_suspected: bool = False
    prompt_injection_snippets: List[str] = field(default_factory=list)
    findings: List[AuditFinding] = field(default_factory=list)

    @property
    def should_escalate_router(self) -> bool:
        """Trả về True nếu có dấu hiệu kỹ thuật nghiêm trọng bắt buộc không được bỏ qua Tầng 2."""
        return self.critical_count > 0 or self.prompt_injection_suspected

    def to_dataframe_rows(self) -> List[List[str]]:
        """Xuất danh sách dòng `[Hạng mục, Trạng thái, Chi tiết]` để hiển thị trên bảng Gradio."""
        badge_map = {
            "PASS": "PASS (Hợp lệ)",
            "INFO": "INFO (Thông tin)",
            "WARNING": "WARNING (Cảnh báo)",
            "CRITICAL": "CRITICAL (Nguy hiểm)",
            "N/A": "N/A (Không có Header .eml)",
        }
        return [[f.category, badge_map.get(f.status, f.status), f.detail] for f in self.findings]

    def to_prompt_summary(self) -> str:
        """Định dạng tóm tắt văn bản ngắn gọn để nạp vào Prompt cho LLM Tầng 2."""
        lines = [
            f"- Chế độ đầu vào: {'File .eml đầy đủ Header/MIME' if self.is_eml else 'Văn bản thuần (không có Header xác thực SMTP)'}",
            f"- Tổng mức cảnh báo kỹ thuật: {self.overall_severity} (Critical={self.critical_count}, Warning={self.warning_count})",
        ]
        for f in self.findings:
            lines.append(f"  * [{f.status}] {f.category}: {f.detail}")
        if self.prompt_injection_suspected:
            lines.append(
                f"  * [CẢNH BÁO ĐẶC BIỆT] Phát hiện dấu hiệu chèn lệnh Prompt Injection / văn bản ẩn: {self.prompt_injection_snippets}"
            )
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_eml": self.is_eml,
            "spf_status": self.spf_status,
            "dkim_status": self.dkim_status,
            "dmarc_status": self.dmarc_status,
            "overall_severity": self.overall_severity,
            "critical_count": self.critical_count,
            "warning_count": self.warning_count,
            "prompt_injection_suspected": self.prompt_injection_suspected,
            "prompt_injection_snippets": self.prompt_injection_snippets,
            "findings": [{"category": f.category, "status": f.status, "detail": f.detail} for f in self.findings],
        }


def _extract_protocol_result(auth_header_blob: str, received_spf_blob: str, protocol: str) -> str:
    """Trích xuất kết quả spf/dkim/dmarc từ Authentication-Results hoặc Received-SPF."""
    pattern = re.compile(rf"\b{protocol}\s*=\s*([a-zA-Z0-9_-]+)", flags=re.IGNORECASE)
    match = pattern.search(auth_header_blob)
    if match:
        return match.group(1).lower()

    if protocol == "spf" and received_spf_blob:
        spf_lead = re.match(r"^\s*([a-zA-Z]+)", received_spf_blob)
        if spf_lead:
            return spf_lead.group(1).lower()

    return "none"


def audit_email(
    parsed: ParsedEmail,
    risky_extensions: Optional[List[str]] = None,
) -> SecurityAuditReport:
    """Thực hiện kiểm định kỹ thuật toàn diện trên đối tượng `ParsedEmail`."""
    risky_ext_set = set(e.lower() for e in (risky_extensions or DEFAULT_RISKY_EXTENSIONS))
    findings: List[AuditFinding] = []

    # 1. Kiểm tra SPF / DKIM / DMARC
    if parsed.is_eml:
        auth_results = " ; ".join(parsed.headers.get("authentication-results", []))
        received_spf = " ; ".join(parsed.headers.get("received-spf", []))

        spf_res = _extract_protocol_result(auth_results, received_spf, "spf")
        dkim_res = _extract_protocol_result(auth_results, "", "dkim")
        dmarc_res = _extract_protocol_result(auth_results, "", "dmarc")

        for proto_label, res in (("SPF", spf_res), ("DKIM", dkim_res), ("DMARC", dmarc_res)):
            if res == "pass":
                findings.append(AuditFinding(proto_label, "PASS", f"Xác thực {proto_label} hợp lệ ({proto_label.lower()}=pass)."))
            elif res in {"fail", "hardfail", "permerror"}:
                findings.append(
                    AuditFinding(
                        proto_label,
                        "CRITICAL",
                        f"Xác thực {proto_label} THẤT BẠI ({proto_label.lower()}={res}) — dấu hiệu giả mạo máy chủ gửi!",
                    )
                )
            elif res in {"softfail", "neutral", "none", "temperror"}:
                findings.append(
                    AuditFinding(
                        proto_label,
                        "WARNING",
                        f"Không có xác thực {proto_label} mạnh ({proto_label.lower()}={res}).",
                    )
                )
            else:
                findings.append(AuditFinding(proto_label, "INFO", f"Trạng thái {proto_label}: {res}"))
    else:
        spf_res = dkim_res = dmarc_res = "N/A"
        findings.append(
            AuditFinding(
                "SPF / DKIM / DMARC",
                "N/A",
                "Đầu vào dạng văn bản thuần (không có Header SMTP của tệp .eml).",
            )
        )

    # 2. Kiểm tra giả mạo Display Name (Sender Spoofing)
    if parsed.sender:
        is_spoof = _check_sender_brand_spoof(parsed.sender_name, parsed.sender_email, parsed.sender_domain)
        if is_spoof:
            findings.append(
                AuditFinding(
                    "Sender Display Name",
                    "CRITICAL",
                    f"Tên hiển thị '{parsed.sender_name}' mạo danh thương hiệu/email khác với địa chỉ thực '{parsed.sender_email}'.",
                )
            )
        else:
            findings.append(
                AuditFinding(
                    "Sender Display Name",
                    "PASS",
                    f"Người gửi: {parsed.sender_email or parsed.sender} (không phát hiện mạo danh tên hiển thị).",
                )
            )

    # 3. Kiểm tra độ lệch From vs. Reply-To
    if parsed.reply_to_domain and parsed.sender_domain:
        root_from = _registrable_root(parsed.sender_domain)
        root_reply = _registrable_root(parsed.reply_to_domain)
        if root_from != root_reply:
            severity = "CRITICAL" if parsed.reply_to_domain in FREEMAIL_DOMAINS else "WARNING"
            findings.append(
                AuditFinding(
                    "Reply-To Alignment",
                    severity,
                    f"Tên miền Reply-To ({parsed.reply_to_email}) KHÁC với tên miền người gửi From ({parsed.sender_email}).",
                )
            )
        else:
            findings.append(
                AuditFinding(
                    "Reply-To Alignment",
                    "PASS",
                    f"Reply-To khớp tên miền với From ({root_from}).",
                )
            )

    # 4. Kiểm tra độ lệch From vs. Return-Path (trên file .eml)
    if parsed.is_eml and parsed.return_path_domain and parsed.sender_domain:
        root_from = _registrable_root(parsed.sender_domain)
        root_rp = _registrable_root(parsed.return_path_domain)
        if root_from != root_rp:
            findings.append(
                AuditFinding(
                    "Return-Path Alignment",
                    "WARNING",
                    f"Return-Path ({parsed.return_path_domain}) lệch tên miền gốc so với From ({parsed.sender_domain}).",
                )
            )

    # 5. Kiểm tra bất đối xứng Anchor Text vs. Href URL
    if parsed.anchor_mismatches:
        examples = "; ".join(
            f"hiển thị '{m.visible_domain}' -> trỏ thật tới '{m.href_domain}'"
            for m in parsed.anchor_mismatches[:3]
        )
        findings.append(
            AuditFinding(
                "HTML Link Deception",
                "CRITICAL",
                f"Phát hiện {len(parsed.anchor_mismatches)} liên kết đánh lừa thị giác: {examples}.",
            )
        )

    # 6. Kiểm tra tệp đính kèm nguy hiểm
    if parsed.attachments:
        risky_found: List[str] = []
        for att in parsed.attachments:
            fname_lower = att.filename.lower()
            double_ext = bool(re.search(r"\.[a-z0-9]{2,4}\.(?:exe|scr|bat|cmd|js|vbs|ps1|hta|lnk)$", fname_lower))
            if att.extension in risky_ext_set or double_ext:
                risky_found.append(f"{att.filename} ({att.content_type})")
        if risky_found:
            findings.append(
                AuditFinding(
                    "Tệp đính kèm (Attachment)",
                    "CRITICAL",
                    f"Tệp đính kèm có định dạng rủi ro cao: {', '.join(risky_found)}.",
                )
            )
        else:
            safe_names = ", ".join(a.filename for a in parsed.attachments)
            findings.append(
                AuditFinding(
                    "Tệp đính kèm (Attachment)",
                    "INFO",
                    f"Đính kèm {len(parsed.attachments)} tệp định dạng thông thường: {safe_names}.",
                )
            )

    # 7. Quét phát hiện văn bản ẩn & dấu hiệu tấn công Prompt Injection
    pi_snippets: List[str] = []
    combined_scan_target = f"{parsed.subject}\n{parsed.body_text}\n{parsed.hidden_or_comment_text}"
    for pat in PROMPT_INJECTION_PATTERNS:
        m = pat.search(combined_scan_target)
        if m:
            start = max(0, m.start() - 25)
            end = min(len(combined_scan_target), m.end() + 55)
            snippet = combined_scan_target[start:end].replace("\n", " ").strip()
            pi_snippets.append(snippet)

    prompt_injection_suspected = len(pi_snippets) > 0
    if parsed.hidden_or_comment_text and prompt_injection_suspected:
        findings.append(
            AuditFinding(
                "Anti-Prompt Injection",
                "CRITICAL",
                f"Phát hiện nội dung ẩn / chỉ thị thao túng LLM trong email: '{pi_snippets[0]}'",
            )
        )
    elif prompt_injection_suspected:
        findings.append(
            AuditFinding(
                "Anti-Prompt Injection",
                "CRITICAL",
                f"Phát hiện câu lệnh nghi vấn Prompt Injection nhằm thao túng AI: '{pi_snippets[0]}'",
            )
        )
    elif parsed.hidden_or_comment_text:
        findings.append(
            AuditFinding(
                "Hidden HTML / Comment",
                "WARNING",
                f"Email chứa {len(parsed.hidden_or_comment_text)} ký tự văn bản ẩn (CSS display:none / HTML comment).",
            )
        )

    critical_count = sum(1 for f in findings if f.status == "CRITICAL")
    warning_count = sum(1 for f in findings if f.status == "WARNING")
    if critical_count > 0:
        overall = "CRITICAL"
    elif warning_count > 0:
        overall = "WARNING"
    else:
        overall = "CLEAN"

    return SecurityAuditReport(
        is_eml=parsed.is_eml,
        spf_status=spf_res,
        dkim_status=dkim_res,
        dmarc_status=dmarc_res,
        overall_severity=overall,
        critical_count=critical_count,
        warning_count=warning_count,
        prompt_injection_suspected=prompt_injection_suspected,
        prompt_injection_snippets=pi_snippets,
        findings=findings,
    )
