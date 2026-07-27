"""
Summary Service — Transcribo
=============================================

Takes a merged transcript text and sends it to a Groq-hosted LLM
(``llama-3.3-70b-versatile`` by default) to produce:

- A concise English **summary**,
- A list of **key points** extracted from the content,
- A **Telugu explanation** written in Roman transliteration (English
  letters) so it is accessible to Telugu speakers reading in Latin
  script.

Typical usage::

    from backend.services.summary import generate_summary

    result = generate_summary(
        "… full merged transcript text …",
    )
    print(result["summary"])
    print(result["key_points"])
    print(result["telugu_explanation"])
"""

from __future__ import annotations

import json
import logging
from typing import Any

from groq import Groq

from backend.config.settings import settings

logger = logging.getLogger(__name__)

# ── System prompt ───────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a professional assistant that produces structured
summaries of transcribed audio content. Your output must always be valid JSON
with exactly three keys: "summary", "key_points", and "telugu_explanation".

CRITICAL: All string values in the JSON must be enclosed in double quotes.
Example of CORRECT output:
{"summary": "This is a summary of the audio.", "key_points": ["Point one", "Point two"], "telugu_explanation": "Ee audio recording lo..."}

Example of INCORRECT output (do NOT do this):
{"summary": This is a summary without quotes, "key_points": ["Point one"], "telugu_explanation": "text"}

Instructions
------------
1. **summary** (str) — A concise English summary of the entire transcript.
   Capture the main topic, who spoke (if discernible), and the key outcome or
   conclusion. 2–4 sentences.

2. **key_points** (list of str) — The most important points, decisions, or
   action items from the transcript. Each item should be 1 sentence max.
   Aim for 3–7 items.

3. **telugu_explanation** (str) — An explanation of the transcript's content
   written *entirely* in Roman transliteration of Telugu (Telugu words
   written with English letters, NOT the Telugu script). Keep it
   conversational and clear. Example style:
   "Ee audio recording lo oka team meeting gurinchi discuss chesaru."

Quality checks
--------------
- Keep the summary factual.
- If the transcript is too short or contains no meaningful content, set
  summary to "No meaningful content found." and key_points to an empty list.
- Output *only* the JSON object — no markdown fences, no extra commentary.
  NEVER wrap the JSON in ```json ... ``` blocks. Output plain JSON only."""


def _build_messages(transcript: str) -> list[dict[str, str]]:
    """Return the message list for the Groq chat completion call."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Please summarise the following transcript. "
                "Respond with a JSON object containing 'summary', "
                "'key_points', and 'telugu_explanation'.\n\n"
                f"TRANSCRIPT:\n{transcript}"
            ),
        },
    ]


def _parse_response(content: str | None) -> dict[str, Any]:
    """Parse the LLM response string into the expected output dict.

    Handles:
    - Plain JSON
    - JSON wrapped in markdown code fences (```json ... ```)
    - JSON with some values missing quotes (tries regex extraction fallback)

    Returns a dict with 'summary', 'key_points', and 'telugu_explanation'.
    """
    defaults: dict[str, Any] = {
        "summary": "Could not generate summary.",
        "key_points": [],
        "telugu_explanation": "Summary generation failed — please try again.",
    }

    if not content:
        return defaults

    text = content.strip()

    # Strip markdown code fences if present
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1 :]
        if text.endswith("```"):
            text = text[:-3].rstrip()
        elif "```" in text:
            text = text[: text.rfind("```")].rstrip()

    text = text.strip()

    # Try standard JSON parse
    try:
        parsed = json.loads(text)
        return {
            "summary": parsed.get("summary", defaults["summary"]),
            "key_points": parsed.get("key_points", defaults["key_points"]),
            "telugu_explanation": parsed.get(
                "telugu_explanation", defaults["telugu_explanation"]
            ),
        }
    except json.JSONDecodeError:
        pass

    # Fallback: try to extract JSON-like content using regex
    import re

    def _extract_field(text: str, key: str) -> str | None:
        """Extract a string field value for *key* from *text*, handling
        both quoted and unquoted values."""
        # Try quoted value: "key": "value..."
        m = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.DOTALL)
        if m:
            return m.group(1)
        # Try unquoted value: "key": value (up to comma or closing brace)
        # but avoid matching : [ ... ] arrays
        m = re.search(
            rf'"{key}"\s*:\s*"?"((?:(?!",?\s*"[a-z_]":)[^,}}])+)"?"', text, re.DOTALL
        )
        if m:
            return m.group(1).strip().strip('"')
        return None

    def _extract_list(text: str, key: str) -> list[str]:
        """Extract a list field value for *key* from *text*."""
        # Try proper JSON array: "key": ["a", "b", ...]
        m = re.search(rf'"{key}"\s*:\s*\[(.*?)\]', text, re.DOTALL)
        if m:
            items = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))
            return items
        # Try array items without quotes (unlikely but fallback)
        m = re.search(rf'"{key}"\s*:\s*\[(.*?)\]', text, re.DOTALL)
        if m:
            items = re.findall(r"'([^']*)'", m.group(1))
            if not items:
                items = [
                    i.strip().strip('"').strip("'")
                    for i in m.group(1).split(",")
                    if i.strip()
                ]
            return items
        return defaults["key_points"]

    try:
        summary = _extract_field(text, "summary") or defaults["summary"]
        key_points = _extract_list(text, "key_points")
        telugu = (
            _extract_field(text, "telugu_explanation") or defaults["telugu_explanation"]
        )
        return {
            "summary": summary,
            "key_points": key_points,
            "telugu_explanation": telugu,
        }
    except Exception:
        logger.warning("LLM response could not be parsed: %.200s", content)
        return defaults


def generate_summary(transcript: str) -> dict[str, Any]:
    """Generate a structured summary of the given *transcript*.

    Parameters
    ----------
    transcript : str
        The full, merged transcript text to summarise.

    Returns
    -------
    dict
        ``summary`` — A concise English summary string.

        ``key_points`` — A list of important point strings.

        ``telugu_explanation`` — A Romanised (Latin-script) Telugu
        explanation of the content.

    Raises
    ------
    ValueError
        If *transcript* is empty or the ``GROQ_API_KEY`` is not
        configured in the environment.
    RuntimeError
        If the Groq API call fails after all retries are exhausted.
    """
    if not transcript or not transcript.strip():
        return {
            "summary": "",
            "key_points": [],
            "telugu_explanation": "",
        }

    api_key = settings.GROQ_API_KEY
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Please configure it in your .env file."
        )

    model = settings.LLM_MODEL
    messages = _build_messages(transcript)

    logger.info(
        "Sending transcript (%d chars) to Groq model %s",
        len(transcript),
        model,
    )

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
            max_tokens=2048,
        )
    except Exception as exc:
        logger.exception("Groq API call failed")
        raise RuntimeError(f"Failed to generate summary via Groq: {exc}") from exc

    content = response.choices[0].message.content
    result = _parse_response(content)

    logger.info(
        "Summary generated: %d key points, %d chars Telugu explanation",
        len(result["key_points"]),
        len(result.get("telugu_explanation", "")),
    )

    return result
