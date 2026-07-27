"""Export Service — generates TXT, DOCX, and PDF outputs
from transcript + summary data."""

from datetime import datetime
from pathlib import Path
from typing import Optional

from docx import Document
from docx.shared import Pt, RGBColor

from backend.config.settings import settings

# ─── Helpers ──────────────────────────────────────────────────────────────────


def _sanitize_for_pdf(text: str) -> str:
    """Replace Unicode characters not supported by Helvetica with ASCII equivalents."""
    replacements = {
        "\u2014": "--",  # em-dash
        "\u2013": "-",  # en-dash
        "\u2018": "'",  # left single quote
        "\u2019": "'",  # right single quote
        "\u201c": '"',  # left double quote
        "\u201d": '"',  # right double quote
        "\u2026": "...",  # ellipsis
        "\u2022": "-",  # bullet
        "\u00a0": " ",  # non-breaking space
        "\ufeff": "",  # BOM
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    # Replace remaining non-Latin-1 characters
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _fmt_seconds(sec: float) -> str:
    """Format seconds to HH:MM:SS."""
    h, r = divmod(int(sec), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _build_timestamp_section(doc: Document, timestamps: list[dict]) -> None:
    """Add a timestamp section to a python-docx document."""
    doc.add_page_break()
    doc.add_heading("Timestamps", level=1)
    for t in timestamps:
        start_fmt = _fmt_seconds(t.get("start", 0))
        text = t.get("text", "")
        p = doc.add_paragraph()
        run = p.add_run(f"[{start_fmt}] ")
        run.bold = True
        run.font.size = Pt(10)
        p.add_run(text).font.size = Pt(10)


def _pdf_timestamps(pdf, timestamps: list[dict]) -> None:
    """Add timestamp page(s) to a FPDF object."""
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Timestamps", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    for t in timestamps:
        start_fmt = _fmt_seconds(t.get("start", 0))
        text = t.get("text", "")
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, f"[{start_fmt}]", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, _sanitize_for_pdf(text))
        pdf.ln(2)


# ─── TXT Export ───────────────────────────────────────────────────────────────


def export_txt(
    transcript: str,
    summary: str,
    key_points: list[str],
    telugu_explanation: str,
    timestamps: list[dict],
    output_path: Optional[str] = None,
) -> str:
    """Export as plain text. Returns file path."""
    lines = []
    lines.append("=" * 60)
    lines.append("Transcribo — Transcript & Summary")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 60)
    lines.append("")

    lines.append("TRANSCRIPT")
    lines.append("-" * 40)
    lines.append(transcript)
    lines.append("")

    lines.append("SUMMARY")
    lines.append("-" * 40)
    lines.append(summary)
    lines.append("")

    lines.append("KEY POINTS")
    lines.append("-" * 40)
    for i, kp in enumerate(key_points, 1):
        lines.append(f"{i}. {kp}")
    lines.append("")

    lines.append("TELUGU EXPLANATION")
    lines.append("-" * 40)
    lines.append(telugu_explanation)
    lines.append("")

    lines.append("")
    lines.append("TIMESTAMPS")
    lines.append("-" * 40)
    for t in timestamps:
        start_fmt = _fmt_seconds(t.get("start", 0))
        lines.append(f"[{start_fmt}] {t.get('text', '')}")

    text = "\n".join(lines)
    if output_path:
        Path(output_path).write_text(text, encoding="utf-8")
        return output_path

    out = (
        settings.EXPORTS_DIR
        / f"transcript_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    )
    out.write_text(text, encoding="utf-8")
    return str(out)


# ─── DOCX Export ──────────────────────────────────────────────────────────────


def export_docx(
    transcript: str,
    summary: str,
    key_points: list[str],
    telugu_explanation: str,
    timestamps: list[dict],
    output_path: Optional[str] = None,
) -> str:
    """Export as DOCX. Returns file path."""
    doc = Document()

    # Title
    doc.add_heading("Transcribo", level=0)
    p = doc.add_paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    p.runs[0].font.size = Pt(10)
    p.runs[0].font.color.rgb = RGBColor(120, 120, 120)
    doc.add_paragraph()

    # Transcript
    doc.add_heading("Transcript", level=1)
    doc.add_paragraph(transcript)
    doc.add_paragraph()

    # Summary
    doc.add_heading("Summary", level=1)
    doc.add_paragraph(summary)
    doc.add_paragraph()

    # Key Points
    doc.add_heading("Key Points", level=1)
    for kp in key_points:
        doc.add_paragraph(kp, style="List Bullet")
    doc.add_paragraph()

    # Telugu Explanation
    doc.add_heading("Telugu Explanation", level=1)
    doc.add_paragraph(telugu_explanation)

    # Timestamps (separate section)
    _build_timestamp_section(doc, timestamps)

    if output_path:
        doc.save(output_path)
        return output_path

    out = (
        settings.EXPORTS_DIR
        / f"transcript_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    )
    doc.save(str(out))
    return str(out)


# ─── PDF Export ───────────────────────────────────────────────────────────────


def export_pdf(
    transcript: str,
    summary: str,
    key_points: list[str],
    telugu_explanation: str,
    timestamps: list[dict],
    output_path: Optional[str] = None,
) -> str:
    """Export as PDF with Unicode-safe text, timestamps on separate page."""
    from fpdf import FPDF

    pdf = FPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # Title
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 12, "Transcribo", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        8,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(6)

    # Transcript
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Transcript", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, _sanitize_for_pdf(transcript))
    pdf.ln(6)

    # Summary
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, _sanitize_for_pdf(summary))
    pdf.ln(6)

    # Key Points
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Key Points", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 10)
    for kp in key_points:
        pdf.cell(0, 6, _sanitize_for_pdf(f"  - {kp}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    # Telugu Explanation
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Telugu Explanation", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, _sanitize_for_pdf(telugu_explanation))

    # Timestamps (separate section)
    _pdf_timestamps(pdf, timestamps)

    if output_path:
        pdf.output(output_path)
        return output_path

    out = (
        settings.EXPORTS_DIR
        / f"transcript_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    )
    pdf.output(str(out))
    return str(out)


# ─── Bundled Export ───────────────────────────────────────────────────────────


def export_all(
    transcript: str,
    summary: str,
    key_points: list[str],
    telugu_explanation: str,
    timestamps: list[dict],
    formats: Optional[list[str]] = None,
) -> dict[str, str]:
    """Export to one or more formats. Returns dict of {format: file_path}."""
    if formats is None:
        formats = ["txt", "docx", "pdf"]

    results = {}
    for fmt in formats:
        if fmt == "txt":
            results["txt"] = export_txt(
                transcript, summary, key_points, telugu_explanation, timestamps
            )
        elif fmt == "docx":
            results["docx"] = export_docx(
                transcript, summary, key_points, telugu_explanation, timestamps
            )
        elif fmt == "pdf":
            results["pdf"] = export_pdf(
                transcript, summary, key_points, telugu_explanation, timestamps
            )

    return results
