"""Spec file resolver and Sonnet-backed chat-to-spec materializer."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import Field

from atlas.harnesses import (
    AntigravityCLIAdapter,
    ClaudeCodeAdapter,
    HarnessInvocationResult,
)
from atlas.pipeline.util import extract_json_object
from atlas.schemas import StrictModel

_REQUIRED_SECTIONS: tuple[str, ...] = (
    "users and use cases",
    "functional requirements",
    "constraints",
    "acceptance criteria",
    "out of scope",
)


class GeneratedSpec(StrictModel):
    """Structured Markdown specification returned by Sonnet/Neon Medium."""

    slug: str = Field(min_length=1)
    title: str = Field(min_length=1)
    markdown: str = Field(min_length=1)


def normalize_spec_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.strip().lower()).strip("-")
    return slug or "generated-app"


def resolve_existing_spec(
    workspace: Path, raw_ref: str, *, specs_dir: str = "specs"
) -> Path | None:
    """Resolve `@specs/foo.md`, `specs/foo.md`, or slug `foo` inside `<workspace>/specs/`."""
    cleaned = raw_ref.strip()
    if not cleaned:
        return None
    if cleaned.startswith("@"):
        cleaned = cleaned[1:].strip()

    specs_root = (workspace / specs_dir).resolve()
    if not specs_root.is_dir():
        return None

    candidates: list[Path] = []
    if "/" in cleaned or cleaned.endswith(".md"):
        rel = Path(cleaned)
        if not rel.is_absolute():
            candidates.append(workspace / rel)
            if rel.parts and rel.parts[0] != specs_dir:
                candidates.append(specs_root / rel)
    else:
        candidates.append(specs_root / f"{cleaned}.md")

    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved == specs_root or specs_root not in resolved.parents:
            raise ValueError(f"Spec reference escapes '{specs_dir}/': {raw_ref}")
        if resolved.is_file():
            return resolved
    return None


def validate_spec_markdown(markdown: str) -> list[str]:
    """Verify the generated Markdown includes required `specs/TEMPLATE.md` sections."""
    lowered = markdown.lower()
    headings = {
        line.lstrip("#").strip().lower()
        for line in lowered.splitlines()
        if line.lstrip().startswith("#")
    }
    missing: list[str] = []
    for section in _REQUIRED_SECTIONS:
        if not any(section in h for h in headings):
            missing.append(section)
    if not re.search(r"^\s*\d+\.\s+", markdown, flags=re.MULTILINE):
        missing.append("numbered functional requirements")
    return missing


_SPEC_WRITER_SYSTEM = """\
You are an expert product and software specification author for Atlas.
Convert the user's description or conversation summary into a clear, testable, offline-verifiable
Markdown specification following `specs/TEMPLATE.md`.

Requirements:
- Return ONLY JSON matching the schema (`slug`, `title`, `markdown`).
- `slug` must be lowercase kebab-case suitable for `specs/<slug>.md` and `app/<slug>/`.
- `markdown` MUST include these exact H2 headings:
  `## Users and use cases`
  `## Functional requirements` (with a numbered `1.`, `2.`, ... list)
  `## Constraints`
  `## Acceptance criteria`
  `## Out of scope`
- Keep tests offline (no paid services or secrets).
"""


async def draft_spec_with_harness(
    *,
    description: str,
    workspace: Path,
    conversation_context: str = "",
    spec_writer: str = "sonnet",
    claude_adapter: ClaudeCodeAdapter | None = None,
    agy_adapter: AntigravityCLIAdapter | None = None,
) -> tuple[GeneratedSpec, HarnessInvocationResult, str | None]:
    """Draft a validated spec via Sonnet (fallback Neon Medium with notice)."""
    resolved_ws = workspace.resolve()
    template_path = resolved_ws / "specs" / "TEMPLATE.md"
    template_text = (
        template_path.read_text(encoding="utf-8", errors="replace")
        if template_path.is_file()
        else ""
    )
    payload = {
        "request": description.strip() or "Synthesize a spec from the conversation context.",
        "conversation_context": conversation_context[-6000:],
        "template_reference": template_text[:3000],
    }
    schema = GeneratedSpec.model_json_schema()
    claude = claude_adapter or ClaudeCodeAdapter()
    agy = agy_adapter or AntigravityCLIAdapter()
    notice: str | None = None

    if spec_writer == "sonnet":
        try:
            res = await claude.run_structured(
                role="chat_spec_writer",
                model="sonnet",
                system=_SPEC_WRITER_SYSTEM,
                user=json.dumps(payload, indent=2),
                json_schema=schema,
                timeout_seconds=180.0,
                auth="subscription",
                max_budget_usd=1.50,
                tools=["Read", "Grep", "Glob"],
                cwd=resolved_ws,
            )
            spec = GeneratedSpec.model_validate(extract_json_object(res.text))
            spec = spec.model_copy(update={"slug": normalize_spec_slug(spec.slug)})
            return spec, res, None
        except Exception as exc:
            notice = f"Sonnet spec writer unavailable ({exc}); using Neon Medium fallback."

    agy_model = "gemini-4-neon-high" if spec_writer == "neon-high" else "gemini-4-neon-medium"
    res = await agy.run_structured(
        role="chat_spec_writer",
        model=agy_model,
        system=_SPEC_WRITER_SYSTEM,
        user=json.dumps(payload, indent=2),
        json_schema=schema,
        timeout_seconds=180.0,
        cwd=resolved_ws,
        mode="plan",
    )
    spec = GeneratedSpec.model_validate(extract_json_object(res.text))
    spec = spec.model_copy(update={"slug": normalize_spec_slug(spec.slug)})
    return spec, res, notice


def next_available_spec_path(workspace: Path, slug: str, *, specs_dir: str = "specs") -> Path:
    """Return `specs/<slug>.md` or `specs/<slug>-v2.md`, never colliding with existing files."""
    specs_root = (workspace / specs_dir).resolve()
    specs_root.mkdir(parents=True, exist_ok=True)
    clean_slug = normalize_spec_slug(slug)
    cand = specs_root / f"{clean_slug}.md"
    if not cand.exists():
        return cand
    idx = 2
    while True:
        alt = specs_root / f"{clean_slug}-v{idx}.md"
        if not alt.exists():
            return alt
        idx += 1


def write_spec_file(path: Path, markdown: str, *, overwrite: bool = False) -> Path:
    """Write `markdown` safely, refusing to silently overwrite unless `overwrite=True`."""
    if path.exists() and not overwrite:
        raise FileExistsError(f"Spec already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    body = markdown if markdown.endswith("\n") else markdown + "\n"
    path.write_text(body, encoding="utf-8")
    return path
