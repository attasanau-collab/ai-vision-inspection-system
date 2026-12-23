"""
Industrial QC PDF Report Exporter (using fpdf2).
Generates a clean, print-ready Quality Inspection Report including:
- Header & Verdict Badge (OK / NG / REVIEW)
- Product & Work Order Info
- Original & Annotated Inspection Images
- Detected Defects & Confidence Table
- OpenCV & Metrology Summary
- Full 10-Point Verification Checklist
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from fpdf import FPDF


def _find_thai_font() -> Optional[str]:
    candidates = [
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\leelawui.ttf",
        r"C:\Windows\Fonts\angsana.ttc",
        "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path) and path.lower().endswith(".ttf"):
            return path
    return None


def _safe_text(text: Any, unicode_font: bool) -> str:
    s = str(text or "")
    if unicode_font:
        return s
    return s.encode("latin-1", "replace").decode("latin-1")


def generate_inspection_pdf(record: Dict[str, Any], output_path: Path) -> Path:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    font_path = _find_thai_font()
    use_unicode = False
    font_family = "Helvetica"
    if font_path:
        try:
            pdf.add_font("QCFont", "", font_path)
            pdf.add_font("QCFont", "B", font_path)
            font_family = "QCFont"
            use_unicode = True
        except Exception:
            use_unicode = False
            font_family = "Helvetica"

    t = lambda s: _safe_text(s, use_unicode)

    # Header bar
    pdf.set_font(font_family, "B", 16)
    pdf.set_text_color(24, 29, 36)
    pdf.cell(130, 9, t("QUALITY INSPECTION REPORT"), ln=0)

    decision = str(record.get("decision", "REVIEW")).upper()
    if decision == "OK":
        pdf.set_fill_color(22, 163, 74)
    elif decision == "NG":
        pdf.set_fill_color(220, 38, 38)
    else:
        pdf.set_fill_color(217, 119, 6)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(font_family, "B", 12)
    pdf.cell(50, 9, t(f"RESULT: {decision}"), align="C", fill=True, ln=1)

    pdf.set_text_color(91, 101, 115)
    pdf.set_font(font_family, "", 9)
    pdf.cell(
        0,
        6,
        t(f"Inspection ID: {record.get('inspection_code', '')}   |   Date: {record.get('created_at', '')[:19].replace('T', ' ')} UTC"),
        ln=1,
    )
    pdf.ln(3)

    # Product Info box
    pdf.set_fill_color(244, 246, 248)
    pdf.set_text_color(24, 29, 36)
    pdf.set_font(font_family, "B", 10)
    pdf.cell(0, 7, t("1. Product Identification"), fill=True, ln=1)
    pdf.set_font(font_family, "", 9.5)
    info_rows = [
        ("Product ID", record.get("product_id") or "-"),
        ("Part Number", record.get("part_number") or "-"),
        ("Product Name", record.get("product_name") or "-"),
        ("Material", record.get("material") or "-"),
        ("Work Order", record.get("work_order") or "-"),
        ("Model Used", record.get("model_used") or "Not Ready"),
        ("Decision Summary", record.get("decision_reason") or "-"),
    ]
    for label, val in info_rows:
        pdf.set_x(pdf.l_margin)
        pdf.set_font(font_family, "B", 9)
        pdf.cell(42, 6, t(label + ":"), new_x="RIGHT", new_y="TOP")
        pdf.set_font(font_family, "", 9)
        pdf.multi_cell(pdf.epw - 42, 6, t(val), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # Images side by side (Original & Annotated)
    orig_path = Path(record.get("original_image_path", ""))
    ann_path = Path(record.get("annotated_image_path", ""))
    if orig_path.exists() or ann_path.exists():
        pdf.set_x(pdf.l_margin)
        pdf.set_font(font_family, "B", 10)
        pdf.cell(0, 7, t("2. Inspection Evidence Images"), fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        y_img = pdf.get_y()
        if orig_path.exists():
            try:
                pdf.image(str(orig_path), x=14, y=y_img, w=86, h=60, keep_aspect_ratio=True)
            except Exception:
                pass
        if ann_path.exists():
            try:
                pdf.image(str(ann_path), x=108, y=y_img, w=86, h=60, keep_aspect_ratio=True)
            except Exception:
                pass
        pdf.set_y(y_img + 62)

    # Detections
    pdf.set_x(pdf.l_margin)
    pdf.set_font(font_family, "B", 10)
    pdf.cell(0, 7, t("3. AI Vision & OpenCV Findings"), fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(font_family, "", 9)
    dets = record.get("detections", [])
    if not dets:
        pdf.cell(0, 6, t("No bounding box detections recorded."), new_x="LMARGIN", new_y="NEXT")
    else:
        for d in dets:
            conf_pct = round(float(d.get("confidence", 0.0)) * 100, 1)
            line = (
                f"[{d.get('status_tag', 'NOK')}] {d.get('class_name', '')} - "
                f"Confidence: {conf_pct}% | Source: {d.get('source', '')} | Area: {d.get('area_px', 0)} px2"
            )
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 5.5, t(line), new_x="LMARGIN", new_y="NEXT")

    meas = record.get("measurement", {})
    if meas:
        pdf.ln(1)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5.5, t(f"Metrology: {meas.get('summary', '')}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # 10-Point Verification Table
    pdf.set_x(pdf.l_margin)
    pdf.set_font(font_family, "B", 10)
    pdf.cell(0, 7, t("4. 10-Point Quality Verification Checklist"), fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(font_family, "", 8.5)
    for v in record.get("verifications", []):
        st = str(v.get("status", "NOT VERIFIED"))
        line = f"{v.get('step_number')}. {v.get('rule_name')} [{st}] - {v.get('detail', '')}"
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5.2, t(line), new_x="LMARGIN", new_y="NEXT")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))
    return output_path
