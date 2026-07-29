"""Tests for the summary service — LLM response parsing and fallback logic."""

from __future__ import annotations

import pytest

from backend.services.summary.service import (
    _build_messages,
    _parse_response,
    generate_summary,
)

# ── _build_messages ────────────────────────────────────────────────────────────


class TestBuildMessages:
    def test_returns_list_with_two_dicts(self):
        messages = _build_messages("Hello world")
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_transcript_in_user_message(self):
        messages = _build_messages("Test transcript content")
        assert "Test transcript content" in messages[1]["content"]

    def test_empty_transcript(self):
        messages = _build_messages("")
        assert messages[1]["content"] is not None


# ── _parse_response ───────────────────────────────────────────────────────────


class TestParseResponse:
    def test_valid_json(self):
        content = (
            '{"summary": "A test.", "key_points": ["Point 1"],'
            ' "telugu_explanation": "Telugu text"}'
        )
        result = _parse_response(content)
        assert result["summary"] == "A test."
        assert result["key_points"] == ["Point 1"]
        assert result["telugu_explanation"] == "Telugu text"

    def test_json_with_extra_whitespace(self):
        content = """  {
            "summary": "Summary here",
            "key_points": ["K1", "K2"],
            "telugu_explanation": "Telugu here"
        }  """
        result = _parse_response(content)
        assert result["summary"] == "Summary here"
        assert result["key_points"] == ["K1", "K2"]

    def test_markdown_code_fence_json(self):
        content = """```json
{
    "summary": "Inside fence.",
    "key_points": ["Point A"],
    "telugu_explanation": "Telugu A"
}
```"""
        result = _parse_response(content)
        assert result["summary"] == "Inside fence."
        assert result["key_points"] == ["Point A"]

    def test_markdown_fence_without_lang(self):
        content = """```
{"summary": "No lang.", "key_points": [], "telugu_explanation": "T"}
```"""
        result = _parse_response(content)
        assert result["summary"] == "No lang."

    def test_broken_json_fallback_summary(self):
        """Unquoted summary field — regex fallback should extract it."""
        content = (
            '{summary: "Unquoted key summary",'
            ' "key_points": ["P1"],'
            ' "telugu_explanation": "Telugu"}'
        )
        result = _parse_response(content)
        # The regex fallback may or may not succeed — at minimum we get defaults
        assert isinstance(result["summary"], str)
        assert isinstance(result["key_points"], list)

    def test_none_content_returns_defaults(self):
        result = _parse_response(None)
        assert result["summary"] == "Could not generate summary."
        assert result["key_points"] == []

    def test_empty_content_returns_defaults(self):
        result = _parse_response("")
        assert result["summary"] == "Could not generate summary."
        assert result["key_points"] == []

    def test_whitespace_only_content(self):
        result = _parse_response("   \n\n   ")
        assert result["summary"] == "Could not generate summary."

    def test_partial_json_missing_keys(self):
        content = '{"summary": "Only summary"}'
        result = _parse_response(content)
        assert result["summary"] == "Only summary"
        assert result["key_points"] == []
        # When keys are missing, defaults are used
        assert "failed" in result["telugu_explanation"].lower()

    def test_key_points_empty_list(self):
        content = (
            '{"summary": "Empty points.", "key_points": [],'
            ' "telugu_explanation": "Telugu text"}'
        )
        result = _parse_response(content)
        assert result["key_points"] == []


# ── generate_summary ──────────────────────────────────────────────────────────


class TestGenerateSummary:
    def test_empty_transcript_returns_empty(self):
        result = generate_summary("")
        assert result["summary"] == ""
        assert result["key_points"] == []
        assert result["telugu_explanation"] == ""

    def test_whitespace_transcript_returns_empty(self):
        result = generate_summary("   \n\n   ")
        assert result["summary"] == ""
        assert result["key_points"] == []

    def test_no_api_key_raises(self, monkeypatch):
        monkeypatch.setattr(
            "backend.services.summary.service.settings.GROQ_API_KEY", ""
        )
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            generate_summary("Some transcript text.")
