"""Failure fingerprints shared by the fix loop and the engine's stuck detector.

A fingerprint is a short, stable identity for "the same failure again": temp paths,
addresses, timings and numbers are blanked so two runs of one bug compare equal.
"""

from __future__ import annotations

import re

ERROR_LINE_RE = re.compile(
    r"Error|error|FAILED|AssertionError|Traceback|not found|No module named|"
    r"\b[A-Z]{1,4}\d{3,4}\b|^E\s{2,}",
)
_TEMP_PATH_RE = re.compile(r"(?:/private)?/(?:tmp|var/folders)/[^\s:'\"),]*")


def normalize_failure_line(line: str) -> str:
    line = _TEMP_PATH_RE.sub("<tmp>", line)
    line = re.sub(r"0x[0-9a-fA-F]+", "<addr>", line)
    line = re.sub(r"\b\d+(?:\.\d+)?\s*(?:ms|s)\b", "<time>", line)
    line = re.sub(r"\d+", "#", line)
    return " ".join(line.split())


def first_error_line(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return next((ln for ln in lines if ERROR_LINE_RE.search(ln)), lines[0] if lines else "")


def fingerprint(label: str, text: str) -> str:
    """`<label>: <first error line, normalized>`, capped at 240 characters."""
    return f"{label}: {normalize_failure_line(first_error_line(text))}"[:240]


__all__ = ["ERROR_LINE_RE", "fingerprint", "first_error_line", "normalize_failure_line"]
