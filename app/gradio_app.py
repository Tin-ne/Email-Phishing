"""Giao diện kiểm tra email phishing với lý giải và bằng chứng từ Qwen."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr

from src.pipeline import PhishingTieredPipeline, PipelineResult

_PIPELINE_INSTANCE: Optional[PhishingTieredPipeline] = None
UIResult = Tuple[Any, str, List[List[str]], Any, List[List[str]]]
GRADIO_MAJOR = int(gr.__version__.split(".")[0])

DARK_MODE_JS = """() => {
    document.documentElement.classList.add('dark');
    document.body.classList.add('dark');
}"""


def get_pipeline() -> PhishingTieredPipeline:
    """Chỉ nạp pipeline khi người dùng bắt đầu phân tích."""
    global _PIPELINE_INSTANCE
    if _PIPELINE_INSTANCE is None:
        _PIPELINE_INSTANCE = PhishingTieredPipeline(
            project_root=PROJECT_ROOT,
            allow_untrained_fallback=True,
        )
    return _PIPELINE_INSTANCE


def _is_qwen_output(res: PipelineResult) -> bool:
    if not res.tier2_invoked or not res.tier2_output:
        return False
    engine = str(res.tier2_output.get("llm_used_model", "")).lower()
    return engine.startswith("ollama/qwen")


def _format_conclusion(res: PipelineResult) -> str:
    lines = [
        "Phát hiện dấu hiệu email lừa đảo."
        if res.final_label == "PHISHING"
        else "Chưa phát hiện dấu hiệu email lừa đảo."
    ]
    if _is_qwen_output(res):
        summary = str(res.tier2_output.get("summary_vi", "")).strip()
        if summary:
            lines.append(summary)
        if res.verification_report and res.verification_report.unverified_quotes:
            lines.append("Một số trích dẫn của Qwen chưa xác minh được trong email gốc.")
    elif res.tier2_invoked:
        lines.append(
            "Kết quả dựa trên bộ phân loại và kiểm định kỹ thuật. "
            "Qwen chưa khả dụng; chưa có lý giải và bằng chứng từ Qwen."
        )
    if res.prompt_injection_detected:
        lines.append("Phát hiện nội dung có dấu hiệu chèn lệnh thao túng AI.")
    if not res.is_tier1_fully_trained:
        lines.append("Lưu ý: bộ phân loại đang dùng chế độ ước lượng dự phòng.")
    return "\n\n".join(lines)


def _audit_rows(res: PipelineResult) -> List[List[str]]:
    statuses = {
        "PASS": "Đạt",
        "INFO": "Thông tin",
        "WARNING": "Cảnh báo",
        "CRITICAL": "Nguy cơ cao",
        "N/A": "Không có dữ liệu",
    }
    return [
        [finding.category, f"{statuses.get(finding.status, finding.status)} — {finding.detail}"]
        for finding in res.security_audit.findings
    ]


def _qwen_evidence_rows(res: PipelineResult) -> List[List[str]]:
    """Chỉ hiển thị trích dẫn từ Qwen đã được đối chiếu với email gốc."""
    if not _is_qwen_output(res) or res.verification_report is None:
        return []
    field_labels = {
        "Subject": "Tiêu đề",
        "Sender": "Người gửi",
        "Body": "Nội dung",
        "URL": "URL",
        "URLs": "URL",
        "Hidden_HTML": "HTML ẩn",
        "Attachments": "Tệp đính kèm",
    }
    return [
        [
            field_labels.get(item.source_field, item.source_field),
            item.quote,
            item.explanation_vi,
        ]
        for item in res.verification_report.items
        if item.is_verified
    ]


def _style_shap_plot(figure: Any) -> Any:
    """Giữ biểu đồ SHAP hiện có và phối màu theo giao diện tối."""
    figure.set_facecolor("#262626")
    figure.set_size_inches(9.2, 4.1)
    for axis in figure.axes:
        axis.set_facecolor("#262626")
        axis.tick_params(colors="#e5e5e5")
        axis.xaxis.label.set_color("#d4d4d4")
        axis.yaxis.label.set_color("#d4d4d4")
        axis.title.set_color("#f5f5f5")
        for spine in axis.spines.values():
            spine.set_color("#525252")
        for text in axis.texts:
            text.set_color("#f5f5f5")
        for gridline in [*axis.get_xgridlines(), *axis.get_ygridlines()]:
            gridline.set_color("#525252")
    figure.tight_layout(pad=1.2)
    return figure


def _present_result(pipe: PhishingTieredPipeline, res: PipelineResult) -> UIResult:
    is_phishing = res.final_label == "PHISHING"
    status_class = "phishing" if is_phishing else "safe"
    verdict = "Có dấu hiệu phishing" if is_phishing else "Chưa phát hiện phishing"
    status = (
        f'<div class="verdict verdict--{status_class}" role="status">'
        f'<span class="verdict-dot" aria-hidden="true"></span>{verdict}</div>'
    )
    figure = _style_shap_plot(pipe.render_shap_plot(res))
    return (
        gr.update(value=status, visible=True),
        _format_conclusion(res),
        _audit_rows(res),
        figure,
        _qwen_evidence_rows(res),
    )


def analyze_eml_handler(uploaded_file: Optional[str]) -> UIResult:
    if not uploaded_file:
        raise gr.Error("Vui lòng tải lên một tệp email .eml.")
    target_path = Path(uploaded_file)
    if target_path.suffix.lower() != ".eml" or not target_path.is_file():
        raise gr.Error("Tệp email không hợp lệ. Vui lòng chọn lại một tệp .eml.")
    pipe = get_pipeline()
    return _present_result(pipe, pipe.predict_eml_file(target_path))


def analyze_text_handler(subject: str, body: str) -> UIResult:
    if not (subject or "").strip() and not (body or "").strip():
        raise gr.Error("Vui lòng nhập tiêu đề hoặc nội dung email cần kiểm tra.")
    pipe = get_pipeline()
    result = pipe.predict_text(subject=subject or "", body=body or "")
    return _present_result(pipe, result)


def _appearance() -> dict:
    theme = gr.themes.Base(
        primary_hue="orange",
        neutral_hue="neutral",
        font=["Arial", "sans-serif"],
        font_mono=["ui-monospace", "monospace"],
    ).set(
        body_background_fill="#101010",
        body_background_fill_dark="#101010",
        body_text_color="#eeeeee",
        body_text_color_dark="#eeeeee",
        block_background_fill="#262626",
        block_background_fill_dark="#262626",
        block_border_color="#383838",
        block_border_color_dark="#383838",
        block_label_text_color="#dedede",
        block_label_text_color_dark="#dedede",
        input_background_fill="#262626",
        input_background_fill_dark="#262626",
        input_border_color="#383838",
        input_border_color_dark="#383838",
        button_primary_background_fill="#f45d00",
        button_primary_background_fill_dark="#f45d00",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
    )
    return {
        "theme": theme,
        "css": Path(__file__).with_name("styles.css").read_text(encoding="utf-8"),
        "js": DARK_MODE_JS,
    }


def build_gradio_interface() -> gr.Blocks:
    # Gradio 6 moved these appearance arguments from Blocks to launch.
    appearance = _appearance() if GRADIO_MAJOR < 6 else {}
    with gr.Blocks(
        title="Kiểm tra email phishing",
        analytics_enabled=False,
        fill_width=True,
        **appearance,
    ) as demo:
        gr.Markdown("# Kiểm tra email phishing", elem_id="page-title")

        with gr.Tabs(elem_id="email-tabs"):
            with gr.Tab("Tải tệp .eml", id="eml"):
                eml_upload = gr.File(
                    label="Email gốc",
                    file_types=[".eml"],
                    type="filepath",
                    height=186,
                    elem_id="email-upload",
                )
                btn_eml = gr.Button(
                    "Phân tích tệp", variant="primary", elem_classes="analyze-button"
                )

            with gr.Tab("Nhập văn bản", id="text"):
                with gr.Group(elem_id="text-inputs", elem_classes="input-card"):
                    txt_subject = gr.Textbox(
                        label="Tiêu đề", lines=1, elem_id="email-subject"
                    )
                    txt_body = gr.Textbox(
                        label="Nội dung", lines=7, elem_id="email-body"
                    )
                btn_text = gr.Button(
                    "Phân tích văn bản", variant="primary", elem_classes="analyze-button"
                )

        with gr.Group(elem_id="result-card"):
            out_status = gr.HTML(value="", visible=False, elem_id="result-status")
            out_conclusion = gr.Textbox(
                label="Kết luận",
                value="",
                lines=2,
                interactive=False,
                elem_id="conclusion",
            )

        with gr.Row(elem_id="analysis-grid", equal_height=True):
            with gr.Column(scale=5, min_width=400, elem_id="audit-col"):
                out_audit = gr.Dataframe(
                    label="Kiểm định kỹ thuật · SPF, DKIM và DMARC theo khai báo trong header",
                    headers=["Hạng mục", "Kết quả"],
                    datatype=["str", "str"],
                    value=[],
                    row_count=0,
                    interactive=False,
                    wrap=True,
                    elem_id="technical-audit",
                )
            with gr.Column(scale=6, min_width=440, elem_id="shap-col"):
                out_shap = gr.Plot(
                    label="Các đặc trưng SHAP ảnh hưởng mạnh nhất",
                    elem_id="shap-plot",
                )
        out_evidence = gr.Dataframe(
            label="Bằng chứng đã đối chiếu",
            headers=["Trường", "Trích dẫn nguyên văn", "Lý giải của Qwen"],
            datatype=["str", "str", "str"],
            value=[],
            row_count=0,
            interactive=False,
            wrap=True,
            elem_id="qwen-evidence",
        )

        outputs = [out_status, out_conclusion, out_audit, out_shap, out_evidence]
        for button, handler, inputs in [
            (btn_eml, analyze_eml_handler, [eml_upload]),
            (btn_text, analyze_text_handler, [txt_subject, txt_body]),
        ]:
            button.click(
                fn=handler,
                inputs=inputs,
                outputs=outputs,
                concurrency_limit=1,
                concurrency_id="email-analysis",
            )

    return demo


def launch_interface(**kwargs: Any):
    demo = build_gradio_interface()
    options = dict(server_name="127.0.0.1", server_port=7860, share=False)
    if GRADIO_MAJOR >= 6:
        options.update(_appearance(), footer_links=[])
    options.update(kwargs)
    return demo.launch(**options)


if __name__ == "__main__":
    launch_interface()

