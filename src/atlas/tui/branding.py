"""Interim branding constants and 4-row ANSI pixel mark for the Atlas CLI."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

# 4-row Rich-styled half-block pixel mark inspired by docs/assets/atlas-interim-logo.png
# (emerald/cyan meridian globe atop a stepped cyan/indigo architectural arch with amber key).
_DEFAULT_LOGO_RICH_ROWS: tuple[str, ...] = (
    "  [#34d399]▄[/][#38bdf8]█[/][#34d399]▄[/]  ",
    " [#38bdf8]▄[/][#818cf8]█[/][#fbbf24]█[/][#818cf8]█[/][#38bdf8]▄[/] ",
    "[#38bdf8]██[/][#818cf8]▀[/][#fbbf24]▄[/][#818cf8]▀[/][#38bdf8]██[/]",
    "[#38bdf8]▀▀[/]   [#38bdf8]▀▀[/]",
)

_DEFAULT_LOGO_ASCII_ROWS: tuple[str, ...] = (
    "  /\\  ",
    " /--\\ ",
    "/ || \\",
    "ATLAS ",
)


@dataclass(frozen=True)
class BrandIdentity:
    """Single-source branding configuration so name/logo can be swapped cleanly later."""

    product_name: str = "Atlas"
    cli_command: str = "atlas"
    tagline: str = "Local-First Spec & DIY Coding Agent"
    logo_rich_rows: tuple[str, ...] = _DEFAULT_LOGO_RICH_ROWS
    logo_ascii_rows: tuple[str, ...] = _DEFAULT_LOGO_ASCII_ROWS
    accent_primary: str = "#38bdf8"
    accent_secondary: str = "#34d399"
    accent_supervisor: str = "#818cf8"
    accent_warn: str = "#fbbf24"
    session_dir_name: str = ".atlas"

    def supports_unicode_color(self) -> bool:
        if os.environ.get("NO_COLOR") is not None:
            return False
        term = (os.environ.get("TERM") or "").lower()
        if term == "dumb":
            return False
        enc = (getattr(sys.stdout, "encoding", None) or "").lower()
        return "utf" in enc

    def logo_rows(self, *, unicode_color: bool | None = None) -> tuple[str, ...]:
        use_rich = self.supports_unicode_color() if unicode_color is None else unicode_color
        return self.logo_rich_rows if use_rich else self.logo_ascii_rows


def load_branding(cwd: Path | None = None) -> BrandIdentity:
    """Load optional `config/branding.yaml` overrides over the interim Atlas identity."""
    root = cwd or Path.cwd()
    cfg_path = root / "config" / "branding.yaml"
    if not cfg_path.is_file():
        return BrandIdentity()
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return BrandIdentity()
    if not isinstance(raw, dict):
        return BrandIdentity()
    return BrandIdentity(
        product_name=str(raw.get("product_name") or "Atlas"),
        cli_command=str(raw.get("cli_command") or "atlas"),
        tagline=str(raw.get("tagline") or "Local-First Spec & DIY Coding Agent"),
        logo_rich_rows=tuple(raw["logo_rich_rows"])
        if isinstance(raw.get("logo_rich_rows"), list) and raw["logo_rich_rows"]
        else _DEFAULT_LOGO_RICH_ROWS,
        logo_ascii_rows=tuple(raw["logo_ascii_rows"])
        if isinstance(raw.get("logo_ascii_rows"), list) and raw["logo_ascii_rows"]
        else _DEFAULT_LOGO_ASCII_ROWS,
        accent_primary=str(raw.get("accent_primary") or "#38bdf8"),
        accent_secondary=str(raw.get("accent_secondary") or "#34d399"),
        accent_supervisor=str(raw.get("accent_supervisor") or "#818cf8"),
        accent_warn=str(raw.get("accent_warn") or "#fbbf24"),
        session_dir_name=str(raw.get("session_dir_name") or ".atlas"),
    )
