"""`/review`: one cheap reviewer for the last answer (docs/GEMMA_ON_REQUEST_REVIEW_DESIGN.md).

One model (default `chat.review_model`, Haiku), no tools and a short system prompt in place
of Claude Code's own: it reads only the last question, the answer and the diff of the
files that turn changed. No merger, no copies of the folder. Measured on one exchange:
about 1,060 input tokens, against about 3,600 for each `/supervise` reviewer before it
reads any file (two reviewers plus a merger).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from atlas.engine.policy import is_sensitive_relative_path
from atlas.llm_utils import extract_json_object

QUESTION_MAX_CHARS = 8_000
ANSWER_MAX_CHARS = 12_000
DIFF_MAX_CHARS = 24_000

# Behaviour code: every word is paid for on each `/review`.
QUICK_REVIEW_SYSTEM = """\
You review one exchange between a user and a coding assistant: the user's question, the \
assistant's answer and the diff of the files it changed. Check that the answer is right \
and that the changes do what was asked without breaking anything. Be brief and specific.
Reply with JSON only: verdict (looks_good, has_problems or wrong); summary (one or two \
sentences); issues (short strings, most important first; empty when there are none); edits \
(exact fixes, each {path, old_text, new_text, why}; old_text is copied exactly from the \
file's current text and appears there once). Suggest an edit only when you are sure of it, \
and never for secrets or .env files."""

QUICK_REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["looks_good", "has_problems", "wrong"]},
        "summary": {"type": "string"},
        "issues": {"type": "array", "items": {"type": "string"}},
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    "required": ["verdict", "summary", "issues", "edits"],
}

VERDICT_LABELS = {
    "looks_good": "Looks good",
    "has_problems": "Has problems",
    "wrong": "Wrong",
}


@dataclass(frozen=True)
class ReviewEdit:
    path: str
    old_text: str
    new_text: str
    why: str = ""


@dataclass
class QuickReview:
    verdict: str
    summary: str
    issues: list[str] = field(default_factory=list)
    edits: list[ReviewEdit] = field(default_factory=list)

    @property
    def verdict_label(self) -> str:
        return VERDICT_LABELS.get(self.verdict, self.verdict.replace("_", " ").capitalize())


def _cap(text: str, limit: int, what: str) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[... {what} cut at {limit:,} characters ...]"


def build_review_request(
    *, question: str, answer: str, answered_by: str, diff: str | None, focus: str = ""
) -> str:
    """The reviewer's whole input: question, answer, diff and the user's focus."""
    if diff is None:
        diff_block = "(not available: no checkpoint of the folder before this answer)"
    elif not diff.strip():
        diff_block = "(no files changed)"
    else:
        diff_block = _cap(diff, DIFF_MAX_CHARS, "diff")
    parts = [
        f"QUESTION:\n{_cap(question.strip(), QUESTION_MAX_CHARS, 'question')}",
        f"ANSWER (by {answered_by}):\n{_cap(answer.strip(), ANSWER_MAX_CHARS, 'answer')}",
        f"DIFF OF THE FILES CHANGED FOR THIS ANSWER:\n{diff_block}",
    ]
    if focus.strip():
        parts.append(f"THE USER ASKS YOU TO FOCUS ON:\n{focus.strip()}")
    return "\n\n".join(parts)


def parse_review(text: str) -> QuickReview:
    """The reviewer's JSON reply; raises `ValueError` when it isn't usable."""
    data = extract_json_object(text)
    verdict = str(data.get("verdict") or "").strip().lower()
    summary = str(data.get("summary") or "").strip()
    if not verdict or not summary:
        raise ValueError("the review has no verdict or summary")
    issues = [str(i).strip() for i in data.get("issues") or [] if str(i).strip()]
    edits: list[ReviewEdit] = []
    for raw in data.get("edits") or []:
        if not isinstance(raw, dict):
            continue
        path, old = str(raw.get("path") or "").strip(), raw.get("old_text")
        new = raw.get("new_text")
        if path and isinstance(old, str) and old and isinstance(new, str):
            edits.append(ReviewEdit(path, old, new, str(raw.get("why") or "").strip()))
    return QuickReview(verdict, summary, issues, edits)


def edit_refusal(edit: ReviewEdit) -> str:
    """Why Atlas won't apply a suggested edit, or "" when it may (with the usual approvals)."""
    if is_sensitive_relative_path(edit.path.lstrip("/")):
        return "it touches a secrets file"
    return ""


def review_note(review: QuickReview, reviewer: str, applied: list[str]) -> str:
    """Goes with the user's next message, so the chat model knows what the reviewer said."""
    lines = [
        f"Note from Atlas: the user asked {reviewer} to review your last answer "
        f"(/review). Verdict: {review.verdict_label}. {review.summary}"
    ]
    lines += [f"- {issue}" for issue in review.issues]
    if applied:
        lines.append("Atlas applied the reviewer's edits to: " + ", ".join(applied) + ".")
    return "\n".join(lines)
