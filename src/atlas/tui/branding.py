"""Official Lungisi (Atlas) branding constants and 5-row ANSI crest emblem."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

# 5-row Rich-styled half-block crest derived from docs/assets/lungisi-logo.png
# (forest-green acacia tree with brown trunk/branches & golden rays inside a golden globe crest).
_DEFAULT_LOGO_RICH_ROWS: tuple[str, ...] = (
    " [#c98a2c]▄[/] [#4ca32a]▄███▄[/] [#c98a2c]▄[/] ",
    "[#c98a2c]█[/][#2e7d1e]▄[/][#4ca32a]███████[/][#1c4e12]▄[/][#9e5d18]█[/]",
    (
        "[#c98a2c]█[/][#1c4e12]▀[/][#e5a93c]▄[/][#5c3312]▀▄█▄▀[/]"
        "[#e5a93c]▄[/][#1c4e12]▀[/][#9e5d18]█[/]"
    ),
    (
        " [#9e5d18]▀[/][#e5a93c]▄[/][#2e7d1e]▄▄[/][#5c3312]█[/]"
        "[#2e7d1e]▄▄[/][#e5a93c]▄[/][#9e5d18]▀[/] "
    ),
    "  [#c98a2c]▀▄[/][#9e5d18]▀[/][#c98a2c]█[/][#9e5d18]▀[/][#c98a2c]▄▀[/]  ",
)

_DEFAULT_LOGO_ASCII_ROWS: tuple[str, ...] = (
    "  .d888b.  ",
    "( YYYYYYY )",
    "|  \\ | /  |",
    " \\__\\|/__/ ",
    "  LUNGISI  ",
)


@dataclass(frozen=True)
class BrandIdentity:
    """Single-source branding configuration for Lungisi (Atlas)."""

    product_name: str = "Lungisi (Atlas)"
    cli_command: str = "atlas"
    tagline: str = "Local-First Spec & DIY Coding Agent"
    logo_rich_rows: tuple[str, ...] = _DEFAULT_LOGO_RICH_ROWS
    logo_ascii_rows: tuple[str, ...] = _DEFAULT_LOGO_ASCII_ROWS
    accent_primary: str = "#4ca32a"
    accent_secondary: str = "#d99b38"
    accent_supervisor: str = "#e5a93c"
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
    """Load optional `config/branding.yaml` overrides over the default Lungisi identity."""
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
        product_name=str(raw.get("product_name") or "Lungisi (Atlas)"),
        cli_command=str(raw.get("cli_command") or "atlas"),
        tagline=str(raw.get("tagline") or "Local-First Spec & DIY Coding Agent"),
        logo_rich_rows=tuple(raw["logo_rich_rows"])
        if isinstance(raw.get("logo_rich_rows"), list) and raw["logo_rich_rows"]
        else _DEFAULT_LOGO_RICH_ROWS,
        logo_ascii_rows=tuple(raw["logo_ascii_rows"])
        if isinstance(raw.get("logo_ascii_rows"), list) and raw["logo_ascii_rows"]
        else _DEFAULT_LOGO_ASCII_ROWS,
        accent_primary=str(raw.get("accent_primary") or "#4ca32a"),
        accent_secondary=str(raw.get("accent_secondary") or "#d99b38"),
        accent_supervisor=str(raw.get("accent_supervisor") or "#e5a93c"),
        accent_warn=str(raw.get("accent_warn") or "#fbbf24"),
        session_dir_name=str(raw.get("session_dir_name") or ".atlas"),
    )
