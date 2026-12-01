"""Strip terminal *query* escape sequences from captured command output (ADR 0002 A11).

Programs that think they run in a terminal (test runners, dev servers, `npm`) sometimes
ask the terminal about itself: cursor position (`ESC[6n`), device attributes (`ESC[c`),
colours (`OSC 10;?`), clipboard contents (`OSC 52;c;?`), capabilities (`DCS +q`). Atlas
captures their output through pipes, so nobody answers. Replayed into the TUI those bytes
make the real terminal answer into the prompt; fed to a model they are noise.

`strip_pty_queries` removes those queries and window operations but keeps SGR colour
codes (`ESC[...m`) and ordinary text, so coloured test output still renders.
"""

from __future__ import annotations

import re

_ESC = "\x1b"
# String terminator for OSC / DCS: BEL or ESC backslash. Unterminated strings run to EOL.
_ST = r"(?:\x07|\x1b\\)"

_PATTERNS = (
    # DSR: ESC[5n, ESC[6n, ESC[?6n, ESC[?15n ...
    r"\x1b\[\??[0-9;]*n",
    # Device attributes: ESC[c, ESC[0c, ESC[>c, ESC[>0c, ESC[=c
    r"\x1b\[[>=]?[0-9;]*c",
    # Window manipulation / size reports: ESC[14t, ESC[18t, ESC[8;24;80t
    r"\x1b\[[0-9;]*t",
    # XTVERSION: ESC[>0q ; DECSCUSR is ESC[n SP q and is left alone.
    r"\x1b\[>[0-9;]*q",
    # DECRQM: ESC[?2026$p, ESC[4$p
    r"\x1b\[\??[0-9;]*\$p",
    # XTQMODKEYS / XTSMGRAPHICS queries: ESC[?1;1S ... ESC[?u (kitty keyboard query)
    r"\x1b\[\?u",
    # OSC 52 clipboard read or write, always removed.
    r"\x1b\]52;[^\x07\x1b]*" + _ST + "?",
    # Any OSC whose payload is a query (ends in `?`): OSC 10;? / OSC 11;? / OSC 4;1;?
    r"\x1b\][0-9]+(?:;[^\x07\x1b;]*)*;\?" + _ST + "?",
    # DCS requests: XTGETTCAP (DCS +q ...), DECRQSS (DCS $q ...)
    r"\x1bP[+$]q[^\x07\x1b]*" + _ST + "?",
)
_QUERY_RE = re.compile("|".join(f"(?:{p})" for p in _PATTERNS))


def strip_pty_queries(text: str) -> str:
    """Remove terminal query/report escape sequences; keep SGR colours and text."""
    if not text or _ESC not in text:
        return text
    return _QUERY_RE.sub("", text)


__all__ = ["strip_pty_queries"]
