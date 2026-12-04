"""mini_harness.py - the core of how Atlas drives Claude Code (`claude`) and Antigravity (`agy`).

A stripped-down, single-file version of the pattern in Atlas's
`src/atlas/harnesses/claude_code.py`, `antigravity.py`, `tui/handoff.py` and
`tui/drivers.py::HarnessChatDriver`. No Atlas imports; Python 3.11+, standard library only.

Three call shapes, same as Atlas:
  1. ask()        - read-only question, JSON answer       (supervisors, reviewers, mergers)
  2. chat_turn()  - the CLI edits a COPY of your folder; you approve the diff
  3. (hand-off)   - chat_turn() with no session id, in a throwaway copy

The flags below are the ones Atlas passes. CLIs change: check `claude --help` and
`agy --help` on your machine before relying on any of them.

Usage:
  python mini_harness.py ask  --provider claude --model sonnet --cwd . "What does main.py do?"
  python mini_harness.py chat --provider agy --model gemini-4-neon-medium --project . "Add a README"
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import difflib
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

# --- 1. A clean environment per CLI (credential scoping + billing guard) -------------------

BASE_ENV = {"PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TMPDIR", "TERM"}
PROVIDER_PREFIXES = {
    "claude": ("ANTHROPIC_", "CLAUDE_"),
    "agy": ("GEMINI_", "GOOGLE_", "ANTIGRAVITY_"),
}
# Paid API keys are removed so the CLI uses your subscription / interactive login instead.
BILLED_KEYS = {
    "claude": {"ANTHROPIC_API_KEY"},
    "agy": {"GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTIGRAVITY_API_KEY"},
}


def scoped_env(provider: str, allow_api_billing: bool = False) -> dict[str, str]:
    drop = set() if allow_api_billing else BILLED_KEYS[provider]
    allowed_prefixes = ("LC_", "XDG_", *PROVIDER_PREFIXES[provider])
    return {
        k: v
        for k, v in os.environ.items()
        if k not in drop and (k in BASE_ENV or k.startswith(allowed_prefixes))
    }


# --- 2. Run a CLI as a subprocess, killing it on timeout or Ctrl+C --------------------------


async def run_cli(
    args: list[str], *, env: dict[str, str], cwd: Path, stdin_text: str | None, timeout: float
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        cwd=str(cwd),
        env=env,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(
            proc.communicate(stdin_text.encode() if stdin_text is not None else None), timeout
        )
    except (TimeoutError, asyncio.CancelledError):
        with contextlib.suppress(ProcessLookupError):
            proc.kill()  # never leave an agent editing files after you stopped waiting
        await proc.wait()
        raise
    return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")


def parse_envelope(stdout: str) -> dict[str, Any]:
    """Both CLIs print one JSON object with --output-format json."""
    data = json.loads(stdout)
    if data.get("is_error") is True:  # claude
        raise RuntimeError(f"claude error: {data.get('result') or data.get('errors')}")
    status = data.get("status")
    if isinstance(status, str) and status.upper() != "SUCCESS":  # agy (can exit 0 on failure)
        raise RuntimeError(f"agy error: {data.get('error') or status}")
    return data


def envelope_text(data: dict[str, Any]) -> str:
    if data.get("structured_output") is not None:  # set when --json-schema was given
        so = data["structured_output"]
        return so if isinstance(so, str) else json.dumps(so)
    for key in ("result", "response", "text", "output"):  # claude: result, agy: response
        if data.get(key) is not None:
            return data[key] if isinstance(data[key], str) else json.dumps(data[key])
    return ""


# --- 3. Call shape 1: read-only question with a JSON answer --------------------------------


async def ask(
    provider: str, model: str, system: str, user: str, *, cwd: Path,
    schema: dict[str, Any] | None = None, timeout: float = 180.0,
) -> str:
    prompt = f"SYSTEM INSTRUCTIONS:\n{system}\n\nUSER REQUEST:\n{user}"
    env = scoped_env(provider)
    with tempfile.TemporaryDirectory() as tmp:
        if provider == "claude":
            # Prompt on stdin: long prompts would overflow the argv limit (128 KiB on Linux).
            args = ["claude", "-p", "--model", model, "--output-format", "json",
                    "--tools", "Read,Grep,Glob"]          # read-only tool set
            if schema:
                args += ["--json-schema", json.dumps(schema)]   # claude takes inline JSON
            stdin_text = prompt
        else:
            args = ["agy", "-p", prompt, "--model", model, "--mode", "plan", "--sandbox",
                    "--disable-slash-commands", "--output-format", "json",
                    "--print-timeout", f"{int(timeout)}s"]
            if schema:
                schema_file = Path(tmp) / "schema.json"       # agy takes a file path
                schema_file.write_text(json.dumps(schema))
                args += ["--json-schema", str(schema_file)]
            stdin_text = None
        before = hash_tree(cwd)
        rc, out, err = await run_cli(args, env=env, cwd=cwd, stdin_text=stdin_text,
                                     timeout=timeout + 10)
        if hash_tree(cwd) != before:  # Atlas's check that a "read-only" call stayed read-only
            print("WARNING: the folder changed during a read-only call")
    if rc != 0:
        raise RuntimeError(f"{provider} exited {rc}: {err.strip() or out.strip()}")
    return envelope_text(parse_envelope(out))


# --- 4. Copy, hash, diff and apply (how edits come back safely) ---------------------------

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build"}
SECRET_NAMES = {".env", ".netrc", ".npmrc", "credentials.json", "id_rsa", "id_ed25519"}
SECRET_SUFFIXES = (".pem", ".key", ".p12", ".token")


def is_secret(rel: Path) -> bool:
    n = rel.name.lower()
    if n in {".env.example", ".env.sample"}:
        return False
    return n in SECRET_NAMES or n.startswith(".env.") or n.endswith(SECRET_SUFFIXES)


def walk_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS
                       and not (Path(dirpath) / d).is_symlink()]
        for name in filenames:
            path = Path(dirpath) / name
            rel = path.relative_to(root)
            if path.is_file() and not path.is_symlink() and not is_secret(rel):
                yield rel, path


def hash_tree(root: Path) -> dict[str, str]:
    return {
        rel.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for rel, p in walk_files(root)
    }


def copy_tree(src: Path, dst: Path) -> None:
    for rel, path in walk_files(src):
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst / rel)


def diff_trees(before: Path, after: Path) -> tuple[str, list[str], list[str], list[str]]:
    b, a = hash_tree(before), hash_tree(after)
    created = sorted(a.keys() - b.keys())
    deleted = sorted(b.keys() - a.keys())
    modified = sorted(k for k in a.keys() & b.keys() if a[k] != b[k])
    chunks: list[str] = []
    for rel in modified + created + deleted:
        old = (before / rel).read_text(errors="replace").splitlines(True) if rel in b else []
        new = (after / rel).read_text(errors="replace").splitlines(True) if rel in a else []
        chunks += difflib.unified_diff(old, new, f"a/{rel}", f"b/{rel}")
    return "".join(chunks), created, modified, deleted


def apply_changes(copy: Path, project: Path, created, modified, deleted) -> None:
    root = project.resolve()
    for rel in [*created, *modified]:
        dst = (root / rel).resolve()
        if root not in dst.parents:
            raise ValueError(f"refusing path outside the project: {rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp")
        shutil.copy2(copy / rel, tmp)
        os.replace(tmp, dst)  # atomic swap: a crash never leaves a half-written file
    for rel in deleted:
        (root / rel).unlink(missing_ok=True)


# --- 5. Call shape 2: a chat turn that edits a copy, then you approve the diff ------------


async def chat_turn(
    provider: str, model: str, prompt: str, *, project: Path,
    session_id: str | None = None, read_only: bool = False, timeout: float = 600.0,
) -> tuple[str, str | None]:
    """Returns (answer text, session id to pass next turn)."""
    project = project.resolve()
    before = hash_tree(project)
    with tempfile.TemporaryDirectory(prefix="harness-copy-") as tmp:
        copy = Path(tmp) / "ws"
        copy.mkdir()
        copy_tree(project, copy)
        env = scoped_env(provider)
        if provider == "claude":
            args = ["claude", "-p", "--model", model, "--output-format", "json",
                    "--permission-mode", "plan" if read_only else "acceptEdits",
                    "--tools", "Read,Grep,Glob" if read_only else "Read,Grep,Glob,Edit,Write"]
            if session_id:
                args += ["--resume", session_id]          # continue the CLI's own memory
            stdin_text: str | None = prompt
        else:
            args = ["agy", "-p", prompt, "--model", model,
                    "--mode", "plan" if read_only else "accept-edits", "--sandbox",
                    "--output-format", "json", "--print-timeout", f"{int(timeout)}s"]
            if session_id:
                args += ["--conversation", session_id]
            stdin_text = None
        rc, out, err = await run_cli(args, env=env, cwd=copy, stdin_text=stdin_text,
                                     timeout=timeout + 15)
        if rc != 0:
            raise RuntimeError(f"{provider} exited {rc}: {err.strip() or out.strip()}")
        data = parse_envelope(out)
        text = envelope_text(data)
        next_id = data.get("session_id") or data.get("conversation_id") or session_id

        diff, created, modified, deleted = diff_trees(project, copy)
        if diff and not read_only:
            print(diff)
            if hash_tree(project) != before:
                text += "\n\n(Your folder changed meanwhile; diff NOT applied.)"
            elif input("Apply these changes? [y/N] ").strip().lower() == "y":
                apply_changes(copy, project, created, modified, deleted)
            else:
                text += "\n\n(Changes declined.)"
    return text, next_id


# --- CLI --------------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("mode", choices=["ask", "chat"])
    p.add_argument("--provider", choices=["claude", "agy"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cwd", "--project", dest="folder", default=".")
    p.add_argument("--session")
    p.add_argument("prompt")
    a = p.parse_args()
    folder = Path(a.folder)
    if a.mode == "ask":
        schema = {"type": "object", "properties": {"answer": {"type": "string"}},
                  "required": ["answer"]}
        print(asyncio.run(ask(a.provider, a.model, "Answer briefly. Do not edit files.",
                              a.prompt, cwd=folder, schema=schema)))
    else:
        text, sid = asyncio.run(chat_turn(a.provider, a.model, a.prompt,
                                          project=folder, session_id=a.session))
        print(text)
        print(f"\n(session id for the next turn: --session {sid})")


if __name__ == "__main__":
    main()
