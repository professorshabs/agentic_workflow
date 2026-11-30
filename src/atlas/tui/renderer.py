"""Rich inline-scrollback terminal renderer for Atlas interactive mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from atlas import __version__

from .branding import BrandIdentity
from .session import SessionMetadata


class TUIRenderer:
    """Inline scrollback UI renderer matching `agy` 1.5.15 and Claude Code aesthetics."""

    def __init__(self, brand: BrandIdentity, console: Console | None = None) -> None:
        self.brand = brand
        self.console = console or Console()
        self.expandable_details: list[tuple[str, str]] = []

    def render_banner(
        self,
        *,
        driver_label: str,
        config_path: str,
        cwd: Path,
        permissions: str,
        supervisors_label: str,
        session_id: str,
        history_enabled: bool = True,
    ) -> None:
        rows = self.brand.logo_rows()
        info_lines = [
            f"[bold {self.brand.accent_primary}]{self.brand.product_name} v{__version__}[/] "
            f"[dim]·[/] {driver_label} [dim]· {config_path}[/]",
            f"[dim]{cwd}[/] [dim]· permissions:[/] [bold]{permissions}[/]",
            f"[dim]supervisors:[/] [{self.brand.accent_supervisor}]{supervisors_label}[/]",
            f"[dim]{self.brand.tagline}[/]",
        ]
        grid = Table.grid(padding=(0, 2))
        grid.add_column(no_wrap=True)
        grid.add_column()
        for idx in range(max(len(rows), len(info_lines))):
            logo_part = rows[idx] if idx < len(rows) else ""
            text_part = info_lines[idx] if idx < len(info_lines) else ""
            grid.add_row(logo_part, text_part)
        self.console.print()
        self.console.print(grid)
        if history_enabled:
            self.render_resume_hint(session_id)
        else:
            self.console.print("[dim]History: off (ephemeral session)[/]")
        self.console.print()

    def render_resume_hint(self, session_id: str) -> None:
        cmd = self.brand.cli_command
        self.console.print(
            f"\n[dim]Resume with -c (or command below):[/]\n"
            f"[bold]{cmd} --resume {session_id}[/]"
        )

    def render_bootstrap_line(self, message: str) -> None:
        self.console.print(f"[dim]{message}[/]")

    def render_notice(self, message: str, *, style: str = "yellow") -> None:
        self.console.print(f"[{style}]●[/{style}] {message}")

    def render_error(self, message: str) -> None:
        self.console.print(f"[bold red]✗[/] {message}")

    def render_markdown(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self.console.print(Markdown(cleaned))

    def render_diff(self, diff_text: str, *, title: str = "Proposed changes") -> None:
        if not diff_text.strip():
            self.console.print(f"[dim](no file changes for {title})[/]")
            return
        syntax = Syntax(diff_text, "diff", theme="ansi_dark", word_wrap=False)
        self.console.print(
            Panel(syntax, title=title, border_style=self.brand.accent_primary, padding=(0, 1))
        )

    def record_expandable(self, title: str, detail: str, *, summary_line: str) -> None:
        self.expandable_details.append((title, detail))
        self.console.print(
            f"[{self.brand.accent_secondary}]●[/] {summary_line} [dim](ctrl+o to expand)[/]"
        )

    def show_last_expanded(self) -> None:
        if not self.expandable_details:
            self.console.print("[dim]Nothing to expand yet.[/]")
            return
        title, detail = self.expandable_details[-1]
        self.console.print(
            Panel(
                detail.strip() or "(empty)",
                title=title,
                border_style=self.brand.accent_supervisor,
            )
        )

    def render_spec_preview(
        self, spec_path: Path, app_dir: Path, config_path: Path, markdown: str
    ) -> None:
        preview = "\n".join(markdown.splitlines()[:35])
        if len(markdown.splitlines()) > 35:
            preview += "\n... (truncated)"
        self.console.print(
            Panel(
                Markdown(preview),
                title=f"Spec: {spec_path} → {app_dir}/ ({config_path})",
                border_style=self.brand.accent_primary,
            )
        )

    def render_build_event(self, event: dict[str, Any]) -> None:
        kind = event.get("kind")
        stage = str(event.get("stage") or "run")
        status = str(event.get("status") or "")
        data = event.get("data") or {}
        if kind == "stage" and status in (
            "running",
            "passed",
            "failed",
            "skipped",
            "partial",
            "unverifiable",
        ):
            badge = {
                "running": "[cyan]…[/]",
                "passed": "[green]✓[/]",
                "failed": "[red]✗[/]",
                "skipped": "[dim]⏭[/]",
                "partial": "[yellow]![/]",
                "unverifiable": "[yellow]⚠[/]",
            }.get(status, "•")
            extra = ""
            if stage == "build" and data.get("offloaded_to"):
                extra = f" (offloaded → {data['offloaded_to']})"
            elif stage == "verify" and data.get("round"):
                extra = f" (round {data['round']})"
            self.console.print(f"  {badge} [{stage}] {status}{extra}")
        elif kind == "attempt" and status == "offloaded":
            self.console.print(
                f"  [yellow]↪[/] [build] offloaded from {data.get('attempt')} → {data.get('next')}"
            )
        elif kind == "check":
            badge = "[green]PASS[/]" if status == "passed" else "[red]FAIL[/]"
            self.console.print(f"    {badge} {data.get('name')} (exit={data.get('exit_code')})")

    def render_session_recap(self, meta: SessionMetadata, entries: list[dict[str, Any]]) -> None:
        self.console.print(
            f"[dim]Restored session {meta.session_id} ({meta.turn_count} earlier turn(s))[/]"
        )
        turns = [e for e in entries if e.get("kind") in ("user", "assistant")][-6:]
        for item in turns:
            role = "You" if item.get("kind") == "user" else meta.driver
            raw_txt = str(item.get("text") or "").strip()
            snippet = raw_txt.splitlines()[0][:110] if raw_txt else ""
            if snippet:
                self.console.print(f"  [dim]{role}: {snippet}[/]")

    def render_status_bar(
        self, meta: SessionMetadata, *, local_provider: str | None = None
    ) -> None:
        drv = (
            f"{meta.driver} ({local_provider})"
            if local_provider and meta.driver == "gemma"
            else meta.driver
        )
        parts = [f"driver: {drv}", f"perm: {meta.permissions}", f"{meta.total_tokens:,} tok"]
        if meta.cost_usd is not None and meta.cost_usd > 0:
            parts.append(f"billed ${meta.cost_usd:.4f}")
        if meta.api_cost_usd is not None:
            parts.append(f"≈ ${meta.api_cost_usd:.3f} at API prices")
        self.console.print(Text("  " + " │ ".join(parts), style="dim"))

    def render_tokens(self, meta: SessionMetadata) -> None:
        table = Table(title=f"Session Usage ({meta.session_id[:8]})", show_header=False)
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")
        table.add_row("Driver", meta.driver)
        table.add_row("Calls", str(meta.total_calls))
        table.add_row("Prompt tokens", f"{meta.prompt_tokens:,}")
        table.add_row("Completion tokens", f"{meta.completion_tokens:,}")
        table.add_row("Total tokens", f"{meta.total_tokens:,}")
        table.add_row("Billed USD", f"${meta.cost_usd:.6f}" if meta.cost_usd is not None else "n/a")
        table.add_row(
            "API-equivalent est.",
            f"≈ ${meta.api_cost_usd:.4f}" if meta.api_cost_usd is not None else "n/a",
        )
        if meta.linked_runs:
            table.add_row("Linked builds", ", ".join(meta.linked_runs))
        self.console.print(table)
