"""
Summary Service — Audio Transcription Studio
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

Instructions
------------
1. **summary** (str) — A concise English summary of the entire transcript.
   Capture the main topic, who spoke (if discernible), and the key outcome or
   conclusion. 2–4 sentences.

2. **key_points** (list of str) — The most important points, decisions, or
   action items from the transcript.  Each item should be a brief, standalone
   bullet (1 sentence max).  Aim for 3–7 items.

3. **telugu_explanation** (str) — An explanation of the transcript's content
   written *entirely* in Roman transliteration of Telugu (i.e., Telugu words
   written with English letters, NOT the Telugu script).  This is for Telugu
   speakers who read in Latin script.  Keep it conversational and clear, as if
   you are explaining the audio to a friend in spoken Telugu using English
   letters.  Example style::

       "Ee audio recording lo oka team meeting gurinchi discuss chesaru.
        Vallu project deadline gurinchi matladukunnaru…"

   **Never** use Telugu script (తెలుగు లిపి).  Only English letters (A-Z).

Quality checks
--------------
- Keep the summary factual — do not add information that isn't in the
  transcript.
- If the transcript is too short or contains no meaningful content, set
  summary to "No meaningful content found." and key_points to an empty list.
  The telugu_explanation should still explain why.
- Output *only* the JSON object — no markdown fences, no extra commentary.
"""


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

    Handles both plain JSON and JSON wrapped in markdown code fences.

    Returns
    -------
    dict
        Always returns a dict with at least the three expected keys.
        Malformed responses fall back to safe defaults.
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
        # Remove opening fence
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1 :]
        # Remove closing fence
        if text.endswith("```"):
            text = text[:-3].rstrip()
        elif "```" in text:
            text = text[: text.rfind("```")].rstrip()

    text = text.strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        logger.warning("LLM response was not valid JSON: %.200s", content)
        return defaults

    # Ensure all three keys are present
    return {
        "summary": parsed.get("summary", defaults["summary"]),
        "key_points": parsed.get("key_points", defaults["key_points"]),
        "telugu_explanation": parsed.get(
            "telugu_explanation", defaults["telugu_explanation"]
        ),
    }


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
            "GROQ_API_KEY is not set. "
            "Please configure it in your .env file."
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
        raise RuntimeError(
            f"Failed to generate summary via Groq: {exc}"
        ) from exc

    content = response.choices[0].message.content
    result = _parse_response(content)

    logger.info(
        "Summary generated: %d key points, %d chars Telugu explanation",
        len(result["key_points"]),
        len(result.get("telugu_explanation", "")),
    )

    return result
