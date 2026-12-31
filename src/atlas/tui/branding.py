"""Official Lungisi (Atlas) branding constants and 5-row ANSI crest emblem."""

from __future__ import annotations

import colorsys
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

ColorDepth = Literal["truecolor", "256", "16", "none"]

_HEX_COLOR_RE = re.compile(r"^#([0-9a-fA-F]{6})$")
_MARKUP_TAG_RE = re.compile(r"\[([^\[\]]+)\]")
_MARKUP_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}")
_XTERM_CUBE_LEVELS: tuple[int, ...] = (0, 95, 135, 175, 215, 255)
_ANSI16_PALETTE: tuple[tuple[str, int, int, int], ...] = (
    ("black", 0, 0, 0),
    ("red", 128, 0, 0),
    ("green", 0, 128, 0),
    ("yellow", 128, 128, 0),
    ("blue", 0, 0, 128),
    ("magenta", 128, 0, 128),
    ("cyan", 0, 128, 128),
    ("white", 192, 192, 192),
    ("bright_black", 128, 128, 128),
    ("bright_red", 255, 0, 0),
    ("bright_green", 0, 255, 0),
    ("bright_yellow", 255, 255, 0),
    ("bright_blue", 0, 0, 255),
    ("bright_magenta", 255, 0, 255),
    ("bright_cyan", 0, 255, 255),
    ("bright_white", 255, 255, 255),
)
_STANDARD_ANSI_NAMES = frozenset(name for name, _, _, _ in _ANSI16_PALETTE[:8])
_TRUECOLOR_TERM_PROGRAMS = frozenset(
    {"iterm.app", "wezterm", "ghostty", "vscode", "hyper", "rio"}
)
_COLOR_N_RE = re.compile(r"^color\((\d{1,3})\)$")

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


def detect_color_depth(env: Mapping[str, str] | None = None) -> ColorDepth:
    """Detect terminal color depth (`truecolor`, `256`, `16`, or `none`)."""
    e = os.environ if env is None else env
    if e.get("NO_COLOR") is not None:
        return "none"
    term = (e.get("TERM") or "").strip().lower()
    if term == "dumb":
        return "none"
    term_prog = (e.get("TERM_PROGRAM") or "").strip().lower()
    if term_prog == "apple_terminal":
        return "256"
    colorterm = (e.get("COLORTERM") or "").strip().lower()
    if "truecolor" in colorterm or "24bit" in colorterm:
        return "truecolor"
    in_mux = term.startswith(("tmux", "screen"))
    if term_prog in _TRUECOLOR_TERM_PROGRAMS or (
        not in_mux and (e.get("KITTY_WINDOW_ID") or e.get("WT_SESSION"))
    ):
        return "truecolor"
    if "direct" in term or "truecolor" in term:
        return "truecolor"
    if "256color" in term:
        return "256"
    return "16"


def _hex_to_rgb(color: str) -> tuple[int, int, int] | None:
    m = _HEX_COLOR_RE.match(color.strip())
    if not m:
        return None
    val = m.group(1)
    return int(val[0:2], 16), int(val[2:4], 16), int(val[4:6], 16)


def _nearest_xterm256(r: int, g: int, b: int) -> int:
    best_idx = 16
    best_dist = float("inf")
    for ri, rv in enumerate(_XTERM_CUBE_LEVELS):
        dr = r - rv
        for gi, gv in enumerate(_XTERM_CUBE_LEVELS):
            dg = g - gv
            for bi, bv in enumerate(_XTERM_CUBE_LEVELS):
                db = b - bv
                dist = dr * dr + dg * dg + db * db
                if dist < best_dist:
                    best_dist = dist
                    best_idx = 16 + 36 * ri + 6 * gi + bi
    for gi in range(24):
        gv = 8 + 10 * gi
        dr, dg, db = r - gv, g - gv, b - gv
        dist = dr * dr + dg * dg + db * db
        if dist < best_dist:
            best_dist = dist
            best_idx = 232 + gi
    return best_idx


def _xterm256_to_rgb(idx: int) -> tuple[int, int, int]:
    if idx < 16:
        _, r, g, b = _ANSI16_PALETTE[idx]
        return r, g, b
    if idx < 232:
        n = idx - 16
        return (
            _XTERM_CUBE_LEVELS[n // 36],
            _XTERM_CUBE_LEVELS[(n // 6) % 6],
            _XTERM_CUBE_LEVELS[n % 6],
        )
    v = 8 + 10 * (idx - 232)
    return v, v, v


def _nearest_ansi16(r: int, g: int, b: int) -> str:
    """Nearest standard ANSI-16 color (hue-first for chromatic colors, redmean for grays)."""
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    if s >= 0.25 and v >= 0.20:
        # Match saturated colors by hue (keeps `#4ca32a` leaf green from drifting to yellow)
        hue_deg = h * 360.0
        best_base = "white"
        best_diff = 361.0
        for name, ar, ag, ab in _ANSI16_PALETTE[1:7]:  # red, green, yellow, blue, magenta, cyan
            ah, _as, _av = colorsys.rgb_to_hsv(ar / 255.0, ag / 255.0, ab / 255.0)
            diff = abs(hue_deg - ah * 360.0)
            diff = min(diff, 360.0 - diff)
            if diff < best_diff:
                best_diff = diff
                best_base = name
        return f"bright_{best_base}" if v >= 0.80 else best_base
    best_name = "white"
    best_dist = float("inf")
    for name, ar, ag, ab in _ANSI16_PALETTE:
        rmean = (r + ar) / 2.0
        dr, dg, db = r - ar, g - ag, b - ab
        dist = (
            (2.0 + rmean / 256.0) * dr * dr
            + 4.0 * dg * dg
            + (2.0 + (255.0 - rmean) / 256.0) * db * db
        )
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def quantize_color(color: str, depth: ColorDepth) -> str:
    """Quantize a `#RRGGBB` color string to the requested terminal `ColorDepth`."""
    if depth == "none":
        return ""
    if depth == "truecolor":
        return color
    rgb = _hex_to_rgb(color)
    if rgb is None:
        return color
    r, g, b = rgb
    if depth == "256":
        return f"color({_nearest_xterm256(r, g, b)})"
    return _nearest_ansi16(r, g, b)


def rich_color_to_ptk(color: str) -> str:
    """Convert a Rich color token (`#RRGGBB`, `color(N)`, `bright_*`, ANSI name) to PTK syntax."""
    tok = color.strip()
    if not tok or tok == "none":
        return ""
    if _HEX_COLOR_RE.match(tok) or tok.startswith("ansi"):
        return tok
    m = _COLOR_N_RE.match(tok)
    if m:
        idx = int(m.group(1))
        if 0 <= idx <= 15:
            name = _ANSI16_PALETTE[idx][0]
            if name.startswith("bright_"):
                return f"ansibright{name[len('bright_'):]}"
            return f"ansi{name}"
        if 16 <= idx <= 255:
            r, g, b = _xterm256_to_rgb(idx)
            return f"#{r:02x}{g:02x}{b:02x}"
        return ""
    low = tok.lower()
    if low.startswith("bright_") and low[len("bright_") :] in _STANDARD_ANSI_NAMES:
        return f"ansibright{low[len('bright_'):]}"
    if low in _STANDARD_ANSI_NAMES:
        return f"ansi{low}"
    return tok


def quantize_theme(theme: TUITheme, depth: ColorDepth) -> TUITheme:
    """Quantize all accent colors in `theme` for `depth`."""
    if depth == "truecolor":
        return theme
    return TUITheme(
        name=theme.name,
        accent_primary=quantize_color(theme.accent_primary, depth),
        accent_secondary=quantize_color(theme.accent_secondary, depth),
        accent_supervisor=quantize_color(theme.accent_supervisor, depth),
        accent_prompt=quantize_color(theme.accent_prompt, depth),
        accent_warn=quantize_color(theme.accent_warn, depth),
        code_theme="none" if depth == "none" else theme.code_theme,
        heading_h4=theme.heading_h4,
    )


def quantize_rich_markup(markup: str, depth: ColorDepth) -> str:
    """Quantize `#RRGGBB` tokens inside Rich `[...]` markup tags (strip tags when `none`)."""
    if depth == "truecolor":
        return markup
    if depth == "none":
        return _MARKUP_TAG_RE.sub("", markup)

    def _replace_tag(match: re.Match[str]) -> str:
        inner = match.group(1)
        if inner == "/":
            return "[/]"
        return "[" + _MARKUP_HEX_RE.sub(lambda hm: quantize_color(hm.group(0), depth), inner) + "]"

    return _MARKUP_TAG_RE.sub(_replace_tag, markup)


def resolve_theme(
    name: str,
    brand: BrandIdentity | None = None,
    *,
    color_depth: ColorDepth | None = None,
) -> TUITheme:
    """Resolve a theme name or alias (`auto`, `dark`, `light`, `terminal`) into `TUITheme`."""
    norm = THEME_ALIASES.get(name.strip().lower(), name.strip().lower())
    if norm == "auto":
        norm = "lungisi-dark" if detect_os_appearance() == "dark" else "lungisi-light"
    if norm not in BUILTIN_THEMES:
        known = ", ".join([*BUILTIN_THEMES.keys(), "auto"])
        raise ValueError(f"Unknown theme {name!r}. Valid themes: {known}")
    theme = BUILTIN_THEMES[norm]
    if norm == "lungisi-dark" and brand is not None:
        theme = TUITheme(
            name="lungisi-dark",
            accent_primary=brand.accent_primary,
            accent_secondary=brand.accent_secondary,
            accent_supervisor=brand.accent_supervisor,
            accent_prompt=brand.accent_prompt,
            accent_warn=brand.accent_warn,
            code_theme="ansi_dark",
        )
    if color_depth is not None:
        return quantize_theme(theme, color_depth)
    return theme
