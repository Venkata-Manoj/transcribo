"""Tests for the export service — output formatting and file generation."""

from __future__ import annotations

from pathlib import Path

from backend.services.export.service import (
    _fmt_seconds,
    _sanitize_for_pdf,
    export_all,
    export_txt,
)

# ── _fmt_seconds ──────────────────────────────────────────────────────────────


class TestFmtSeconds:
    def test_zero(self):
        assert _fmt_seconds(0) == "00:00:00"

    def test_basic_minutes(self):
        assert _fmt_seconds(65) == "00:01:05"

    def test_hours(self):
        assert _fmt_seconds(3661) == "01:01:01"

    def test_large(self):
        assert _fmt_seconds(100000) == "27:46:40"

    def test_float_truncation(self):
        assert _fmt_seconds(90.7) == "00:01:30"


# ── _sanitize_for_pdf ─────────────────────────────────────────────────────────


class TestSanitizeForPdf:
    def test_replaces_em_dash(self):
        assert _sanitize_for_pdf("\u2014") == "--"

    def test_replaces_curly_quotes(self):
        assert _sanitize_for_pdf("\u2018hello\u2019") == "'hello'"
        assert _sanitize_for_pdf("\u201cworld\u201d") == '"world"'

    def test_replaces_ellipsis(self):
        assert _sanitize_for_pdf("\u2026") == "..."

    def test_replaces_bullet(self):
        assert _sanitize_for_pdf("\u2022") == "-"

    def test_normal_text_passes_through(self):
        text = "Hello, world! This is normal text."
        assert _sanitize_for_pdf(text) == text

    def test_bom_removed(self):
        assert _sanitize_for_pdf("\ufeffHello") == "Hello"

    def test_non_breaking_space(self):
        assert _sanitize_for_pdf("hello\u00a0world") == "hello world"


# ── export_txt ────────────────────────────────────────────────────────────────


class TestExportTxt:
    def test_output_contains_sections(self, tmp_path):
        out = tmp_path / "test.txt"
        result = export_txt(
            transcript="Hello world transcript.",
            summary="A test summary.",
            key_points=["Point 1", "Point 2"],
            telugu_explanation="Telugu text here",
            timestamps=[
                {"start": 0.0, "text": "Hello"},
                {"start": 1.5, "text": "world"},
            ],
            output_path=str(out),
        )
        assert result == str(out)
        content = out.read_text(encoding="utf-8")
        assert "TRANSCRIPT" in content
        assert "SUMMARY" in content
        assert "KEY POINTS" in content
        assert "TELUGU EXPLANATION" in content
        assert "TIMESTAMPS" in content
        assert "Hello world transcript." in content
        assert "Point 1" in content
        assert "Telugu text here" in content

    def test_timestamps_in_output(self, tmp_path):
        out = tmp_path / "ts.txt"
        export_txt(
            transcript="T",
            summary="S",
            key_points=[],
            telugu_explanation="E",
            timestamps=[{"start": 65.0, "text": "minute mark"}],
            output_path=str(out),
        )
        content = out.read_text(encoding="utf-8")
        assert "[00:01:05]" in content
        assert "minute mark" in content


# ── export_all ────────────────────────────────────────────────────────────────


class TestExportAll:
    def test_default_formats(self):
        results = export_all(
            transcript="T",
            summary="S",
            key_points=[],
            telugu_explanation="E",
            timestamps=[],
        )
        assert "txt" in results
        assert "docx" in results
        assert "pdf" in results

    def test_selected_formats(self):
        results = export_all(
            transcript="T",
            summary="S",
            key_points=[],
            telugu_explanation="E",
            timestamps=[],
            formats=["txt", "pdf"],
        )
        assert "txt" in results
        assert "pdf" in results
        assert "docx" not in results

    def test_output_files_exist(self):
        results = export_all(
            transcript="Test",
            summary="Summary",
            key_points=["KP"],
            telugu_explanation="Tel",
            timestamps=[{"start": 0.0, "text": "Hello"}],
        )
        for fmt, path_str in results.items():
            assert Path(path_str).exists(), f"Expected {path_str} to exist"
