"""Official Lungisi (Atlas) branding constants and 5-row ANSI crest emblem."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

# 5-row Rich-styled half-block crest derived from docs/assets/lungisi-logo.png
# (forest-green acacia tree with brown trunk/branches & golden rays inside a golden globe crest).
_DEFAULT_LOGO_RICH_ROWS: tuple[str, ...] = (
    (
        "  [#d89632]▄[/][#c88428]▄[/][#d89632 on #4ca32a]▀[/][#d89632 on #2e7d1e]▀[/]"
        "[#4ca32a]████[/][#d89632 on #2e7d1e]▀[/][#d89632 on #4ca32a]▀[/]"
        "[#c88428]▄[/][#d89632]▄[/]  "
    ),
    (
        "[#d89632]▄[/][#b87320 on #2e7d1e]▀[/][#4ca32a on #1e5210]▀[/]"
        "[#4ca32a]██████[/][#4ca32a on #1e5210]▀[/][#b87320 on #2e7d1e]▀[/][#d89632]▄[/]"
    ),
    (
        "[#b87320]█[/][#1e5210 on #f0b840]▀[/][#f0b840]▄[/][#734218]▀▄██▄▀[/]"
        "[#f0b840]▄[/][#1e5210 on #f0b840]▀[/][#b87320]█[/]"
    ),
    (
        "[#b87320 on #d89632]▀[/][#f0b840 on #1e5210]▀[/][#1e5210 on #b87320]▀[/]"
        "[#2e7d1e]▀[/][#734218 on #2e7d1e]▀[/][#5c3312]██[/][#734218 on #2e7d1e]▀[/]"
        "[#2e7d1e]▀[/][#1e5210 on #b87320]▀[/][#f0b840 on #1e5210]▀[/]"
        "[#b87320 on #d89632]▀[/]"
    ),
    "  [#d89632]▀[/][#b87320]▀[/][#d89632]▄▀██▀▄[/][#b87320]▀[/][#d89632]▀[/]  ",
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
    accent_prompt: str = "#3b82f6"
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
        accent_prompt=str(raw.get("accent_prompt") or "#3b82f6"),
        accent_warn=str(raw.get("accent_warn") or "#fbbf24"),
        session_dir_name=str(raw.get("session_dir_name") or ".atlas"),
    )


@dataclass(frozen=True)
class TUITheme:
    """Color & code-highlight theme tokens for Atlas TUI."""

    name: str
    accent_primary: str
    accent_secondary: str
    accent_supervisor: str
    accent_prompt: str
    accent_warn: str
    code_theme: str = "ansi_dark"
    heading_h4: str = "bold"


BUILTIN_THEMES: dict[str, TUITheme] = {
    "lungisi-dark": TUITheme(
        name="lungisi-dark",
        accent_primary="#4ca32a",
        accent_secondary="#d99b38",
        accent_supervisor="#e5a93c",
        accent_prompt="#3b82f6",
        accent_warn="#fbbf24",
        code_theme="ansi_dark",
    ),
    "lungisi-light": TUITheme(
        name="lungisi-light",
        accent_primary="#1e5210",
        accent_secondary="#9a6510",
        accent_supervisor="#854d0e",
        accent_prompt="#1d4ed8",
        accent_warn="#b45309",
        code_theme="ansi_light",
    ),
    "terminal": TUITheme(
        name="terminal",
        accent_primary="green",
        accent_secondary="yellow",
        accent_supervisor="yellow",
        accent_prompt="blue",
        accent_warn="yellow",
        code_theme="ansi_dark",
    ),
}

THEME_ALIASES: dict[str, str] = {
    "dark": "lungisi-dark",
    "light": "lungisi-light",
    "native": "terminal",
    "transparent": "terminal",
    "terminal-default": "terminal",
    "system": "auto",
}


_LIGHT_ANSI_BACKGROUNDS = frozenset({7, 9, 10, 11, 12, 13, 14, 15})


def detect_os_appearance() -> str:
    """Return `'dark'` or `'light'` for the terminal's background.

    `COLORFGBG` (set by iTerm2, Konsole, rxvt…) describes the terminal itself, so it wins;
    the macOS appearance setting is only a guess, since a light terminal profile on a dark
    Mac (or the reverse) is common.
    """
    colorfgbg = os.environ.get("COLORFGBG", "")
    if ";" in colorfgbg:
        bg_tok = colorfgbg.rsplit(";", 1)[-1].strip()
        if bg_tok.isdigit():
            return "light" if int(bg_tok) in _LIGHT_ANSI_BACKGROUNDS else "dark"
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["defaults", "read", "-g", "AppleInterfaceStyle"],
                capture_output=True,
                text=True,
                check=False,
                timeout=1.0,
            )
            return "dark" if "dark" in (proc.stdout or "").lower() else "light"
        except Exception:
            return "light"
    return "dark"


def resolve_theme(name: str, brand: BrandIdentity | None = None) -> TUITheme:
    """Resolve a theme name or alias (`auto`, `dark`, `light`, `terminal`) into `TUITheme`."""
    norm = THEME_ALIASES.get(name.strip().lower(), name.strip().lower())
    if norm == "auto":
        norm = "lungisi-dark" if detect_os_appearance() == "dark" else "lungisi-light"
    if norm not in BUILTIN_THEMES:
        known = ", ".join([*BUILTIN_THEMES.keys(), "auto"])
        raise ValueError(f"Unknown theme {name!r}. Valid themes: {known}")
    theme = BUILTIN_THEMES[norm]
    if norm == "lungisi-dark" and brand is not None:
        return TUITheme(
            name="lungisi-dark",
            accent_primary=brand.accent_primary,
            accent_secondary=brand.accent_secondary,
            accent_supervisor=brand.accent_supervisor,
            accent_prompt=brand.accent_prompt,
            accent_warn=brand.accent_warn,
            code_theme="ansi_dark",
        )
    return theme
