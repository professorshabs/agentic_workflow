"""Append-only run ledger: what happened, and every decision Atlas made on the user's behalf.

Superpowers' ledger rule: a decision that isn't written down was made in secret. Every
`Ruling:` line (what was decided, why, and what it costs if wrong) and every deferred minor
review finding reaches the user in `report.md` ("Decisions made for you", "Deferred minors").
The file lives at `runs/<run-id>/ledger.md` and is only ever appended to.
"""

from __future__ import annotations

from pathlib import Path

_RULING = "- Ruling: "
_MINOR = "- Minor (deferred): "


def _one_line(text: str, limit: int = 400) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


class RunLedger:
    def __init__(self, path: Path, *, run_id: str, spec_path: str) -> None:
        self.path = path
        if not path.exists():
            path.write_text(
                f"# Run ledger — run {run_id}\n\nSpec: `{spec_path}`\n\n", encoding="utf-8"
            )

    def _append(self, line: str) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def note(self, text: str) -> None:
        self._append(f"- {_one_line(text)}")

    def ruling(self, what: str, why: str, cost: str) -> None:
        self._append(f"{_RULING}{_one_line(what)} — {_one_line(why)} — {_one_line(cost)}")

    def minor(self, text: str) -> None:
        self._append(f"{_MINOR}{_one_line(text)}")

    def _lines(self, prefix: str) -> list[str]:
        if not self.path.is_file():
            return []
        return [
            line[len(prefix):].strip()
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.startswith(prefix)
        ]

    def rulings(self) -> list[str]:
        return self._lines(_RULING)

    def minors(self) -> list[str]:
        return self._lines(_MINOR)
