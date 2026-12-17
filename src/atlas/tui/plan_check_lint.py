"""Deterministic `PLAN.md` parsing, check linting, structural linting, and test-runner analysis.

Split out of `plan_review.py` (Phase 7) so model-free Markdown/shell analysis lives behind
one focused interface independent of supervisor LLM orchestration.
"""

from __future__ import annotations

import posixpath
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable
from datetime import date

# -- Markdown section extraction & `## Check` parsing -------------------------------------------

_HEADING_LINE_RE = re.compile(r"^#{1,3}\s")
_CHECK_HEADING_RE = re.compile(r"^#{1,3}\s*check\b", re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def _fence_after(line: str, fence: str | None) -> str | None:
    """The open code fence after `line` (None outside one): a ``` or ~~~ line opens a fence,
    and only a line starting with the same marker closes it."""
    match = _FENCE_RE.match(line)
    if match is None:
        return fence
    marker = match.group(1)
    if fence is None:
        return marker
    closes = (
        marker[0] == fence[0]
        and len(marker) >= len(fence)
        and not line.strip()[len(marker) :].strip()  # a closing fence has no info string
    )
    return None if closes else fence


def _section_body(plan_text: str, heading_re: re.Pattern[str]) -> str | None:
    """Body lines under the first heading matching `heading_re` outside fenced code, up to
    the next heading outside a fence (a `# comment` line inside a fence is not a heading)."""
    lines = plan_text.splitlines()
    start: int | None = None
    fence: str | None = None
    for idx, line in enumerate(lines):
        was_open = fence is not None
        fence = _fence_after(line, fence)
        if not was_open and fence is None and heading_re.match(line):
            start = idx
            break
    if start is None:
        return None
    body: list[str] = []
    fence = None
    for line in lines[start + 1 :]:
        was_open = fence is not None
        fence = _fence_after(line, fence)
        if not was_open and fence is None and _HEADING_LINE_RE.match(line):
            break
        body.append(line)
    return "\n".join(body)


def _check_section(plan_text: str) -> str | None:
    """The text under the plan's `## Check` heading (see `_section_body`)."""
    body = _section_body(plan_text, _CHECK_HEADING_RE)
    return None if body is None else body + "\n"


def _strip_shell_comment(line: str) -> str:
    """`line` without a trailing `# comment` (a `#` inside quotes or a word is kept)."""
    quote = ""
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
        elif ch == "\\" and quote != "'":
            escaped = True
        elif quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line


_CONTINUES_RE = re.compile(r"(?:&&|\|\||\|)$")


def _join_shell_lines(block: str) -> str:
    """A fenced block's commands as one `&&` chain: comments and `$ ` prompts dropped, `\\`
    continuations joined, trailing `&&`/`||`/`|` continued, and trailing `;` made `&&`."""
    out = ""
    pending = ""
    for raw in block.splitlines():
        line = _strip_shell_comment(raw.strip().removeprefix("$ ").strip()).strip()
        if line.endswith("\\") and not line.endswith("\\\\"):
            pending = f"{pending} {line[:-1].strip()}".strip()
            continue
        line = f"{pending} {line}".strip()
        pending = ""
        if line.endswith(";") and not line.endswith("\\;"):
            line = line[:-1].rstrip()
        if not line:
            continue
        if not out:
            out = line
        elif _CONTINUES_RE.search(out):
            out = f"{out} {line}"
        else:
            out = f"{out} && {line}"
    if pending:
        out = f"{out} && {pending}" if out else pending
    return out


def plan_check_command(plan_text: str) -> str | None:
    """The shell command under the plan's `## Check` heading."""
    body = _check_section(plan_text)
    if body is None:
        return None
    fence = re.search(r"(`{3,}|~{3,})[^\n]*\n(.*?)\1", body, re.DOTALL)
    if fence is not None:
        return _join_shell_lines(fence.group(2)) or None
    inline = re.search(r"`([^`\n]+)`", body)
    if inline is not None:
        return inline.group(1).strip() or None
    for line in body.splitlines():
        cleaned = line.strip().removeprefix("$ ").strip()
        if cleaned:
            return cleaned
    return None


# -- Check command linting & offline bash syntax check ------------------------------------------

_REAL_ENV_RE = re.compile(
    r"\b(?:terraform(?:\s+-\S+)*\s+(?:apply|destroy)"
    r"|databricks(?:\s+-\S+)*\s+bundle\s+(?:deploy|run|destroy)"
    r"|kubectl\s+(?:apply|delete|create)|helm\s+(?:install|upgrade|uninstall)"
    r"|cdk\s+deploy|serverless\s+deploy|pulumi\s+up)\b"
    r"|(?:^|[\s=])prod(?:uction)?(?:\.tfvars|\.env)?(?=\s|$)"
)
_CREDENTIALS_RE = re.compile(
    r"^(?:terraform(?:\s+-\S+)*\s+plan\b|databricks(?:\s+-\S+)*\s+bundle\s+validate\b"
    r"|(?:aws|gcloud|az|gsutil|bq)\s+(?!--?(?:version|help)\b|help\b))"
)
_GREP_RE = re.compile(r"^(?:grep|egrep|fgrep|rg|git\s+grep)\s")
_NEGATED_GREP_RE = re.compile(r"^!\s*(?:grep|egrep|fgrep|rg|git\s+grep)\s")
_ENV_PREFIX_RE = re.compile(
    r"""^(?:env\s+)?(?:[A-Za-z_][A-Za-z0-9_]*=(?:'[^']*'|"[^"]*"|\S*)\s+)+"""
)


def _has_unquoted_pipe(part: str) -> bool:
    quote = ""
    for ch in part:
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "|":
            return True
    return False


def _split_shell_segments(command: str, *, split_pipe: bool) -> list[str]:
    """Split a shell command on unquoted control operators (`&&`, `||`, `;`, `\\n`, and
    optionally `|`), keeping quoted strings like `bash -c 'cd sub && pytest'` intact."""
    parts: list[str] = []
    buf: list[str] = []
    quote = ""
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if quote == "'":
            buf.append(ch)
            if ch == "'":
                quote = ""
            i += 1
            continue
        if quote == '"':
            if ch == "\\" and i + 1 < n:
                buf.append(ch)
                buf.append(command[i + 1])
                i += 2
                continue
            buf.append(ch)
            if ch == '"':
                quote = ""
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(command[i + 1])
            i += 2
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch in ";\n":
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        if command[i : i + 2] in ("&&", "||"):
            parts.append("".join(buf))
            buf = []
            i += 2
            continue
        if split_pipe and ch == "|":
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    if buf:
        parts.append("".join(buf))
    return parts


def lint_check_command_split(check: str) -> tuple[list[str], list[str]]:
    """Split check-command lint into `(blocking, advisory)`.

    Real-environment mutations and cloud-credential requirements are blocking; bare or
    negated `grep` checks are advisory (flagged to reviewers and the user without forcing
    a revision when supervisors approve).
    """
    blocking: list[str] = []
    advisory: list[str] = []
    for raw in _split_shell_segments(check, split_pipe=False):
        part = raw.strip()
        if not part:
            continue
        cmd = _ENV_PREFIX_RE.sub("", part)
        if _NEGATED_GREP_RE.match(cmd):
            advisory.append(
                f"`{part}` also passes on a missing or empty folder, and fails on code that "
                "names the thing in order to deny it: assert the property with a test instead "
                "(a test on the output, or a policy test on the generated config)."
            )
        elif _GREP_RE.match(cmd) and not _has_unquoted_pipe(cmd):
            advisory.append(
                f"`{part}` passes only when it finds a match, and `! grep` also passes on a "
                "missing or empty folder: assert the property with a test instead (a test on "
                "the output, or a policy test on the generated config)."
            )
        if _REAL_ENV_RE.search(part):
            blocking.append(
                f"`{part}` changes or targets a real environment; the check must not "
                "(plan and validate only, against a synthetic or dev target)."
            )
        if _CREDENTIALS_RE.match(cmd):  # independent: `DEPLOY_ENV=prod aws …` is both
            blocking.append(
                f"`{part}` needs cloud credentials, which the check (run from a clean "
                "folder) does not have; run it in CI instead and keep the check offline."
            )
    return blocking, advisory


def lint_check_command(check: str) -> list[str]:
    """Flag bare/negated `grep`, real-environment commands, and cloud-credential commands."""
    blocking, advisory = lint_check_command_split(check)
    return [*advisory, *blocking]


def check_shell_syntax(check: str) -> str | None:
    """Validate `check` with `bash -n` offline (no execution); None when valid or bash absent."""
    if not check or not check.strip():
        return None
    bash = shutil.which("bash")
    if bash is None:
        return None
    try:
        proc = subprocess.run(
            [bash, "-n", "-c", check],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode == 0:
        return None
    detail = " ".join((proc.stderr or proc.stdout or "").split()).strip()
    return f"The ## Check shell command has a syntax error: {detail or f'exit {proc.returncode}'}"


# -- Requirements vs Check test-runner analyzer -------------------------------------------------

_REQUIREMENTS_HEADING_RE = re.compile(r"^#{1,3}\s*requirements\b", re.IGNORECASE)
_FILES_HEADING_RE = re.compile(r"^#{1,3}\s*files?\b", re.IGNORECASE)
_RISKS_HEADING_RE = re.compile(r"^#{1,3}\s*risks?\b", re.IGNORECASE)
_ANY_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_PHASE_HEADING_RE = re.compile(r"\bphase\s+(\d+)\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
_OPEN_DECISION_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s*\*{0,2}open\s+decision\b", re.I)
_TEST_FILE_RE = re.compile(
    r"(?<![\w./-])((?:[\w.-]+/)*(?:test_[\w-]+\.py|[\w-]+_test\.(?:py|go|rs)"
    r"|[\w-]+\.(?:test|spec)\.[cm]?[jt]sx?|tests/(?:[\w-]+/)*[\w-]+\.rs))(?![\w.-])"
)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_REDIRECT_RE = re.compile(r"^\d*[<>]")
_RUN_WRAPPERS = {"uv", "poetry", "pdm", "hatch", "pipenv", "rye", "coverage"}
_PREFIX_WRAPPERS = {"npx", "bunx", "pnpx", "time", "env", "exec", "nice"}
_FLAG_WRAPPERS = {
    "uvx": {"--with", "--from", "--python", "-p"},
    "xvfb-run": {
        "-s", "--server-args", "-n", "--server-num", "-e", "--error-file",
        "-f", "--auth-file", "-w", "--wait",
    },
}
_RUN_FLAG_WRAPPERS = {
    "pipx": {"--spec", "--python"},
    "conda": {"-n", "--name", "-p", "--prefix"},
    "micromamba": {"-n", "--name", "-p", "--prefix"},
}
_WRAPPER_VALUE_FLAGS = {
    "--with", "--python", "-p", "--extra", "--group", "--package",
    "--directory", "--env", "-e", "--source", "--rcfile",
}
_PYTEST_VALUE_FLAGS = {
    "-k", "-m", "-p", "-c", "-o", "-n", "-W", "-r", "--cov", "--cov-report", "--cov-config",
    "--rootdir", "--maxfail", "--durations", "--tb", "--junitxml", "--junit-xml",
    "--log-level", "--basetemp", "--ignore", "--deselect", "--confcutdir", "--import-mode",
    "--color", "--capture", "--dist", "--reruns",
}
_GO_VALUE_FLAGS = {"-run", "-timeout", "-count", "-p", "-tags", "-coverprofile", "-bench", "-cpu"}
_JS_VALUE_FLAGS = {"--config", "-c", "--reporter", "--project", "--testNamePattern", "-t"}
_NODE_VALUE_FLAGS = {
    "--import", "--require", "-r", "--loader", "--experimental-loader", "--test-reporter",
    "--test-reporter-destination", "--test-name-pattern", "--test-skip-pattern",
    "--test-concurrency", "--test-timeout", "--env-file", "--conditions", "-C",
    "--timeout", "--preload", "--rerun-each", "--coverage-dir", "--coverage-reporter",
    "--filter", "--reporter", "--config", "-c",
}
_PLAYWRIGHT_VALUE_FLAGS = {
    "--project", "--config", "-c", "--grep", "-g", "--grep-invert", "--reporter",
    "--workers", "-j", "--retries", "--timeout", "--shard", "--repeat-each", "--output",
}
_PM_SUBCOMMANDS = {
    "install", "i", "ci", "add", "remove", "rm", "uninstall", "update", "up", "upgrade",
    "build", "start", "dev", "lint", "init", "create", "publish", "pack", "link", "audit",
    "outdated", "why", "list", "ls", "config", "set", "store", "cache", "prune", "dedupe",
    "rebuild", "version", "login", "logout", "whoami", "info", "view", "help",
}
_NPM_DIR_FLAGS = {"--prefix", "-C", "--dir", "--cwd"}
_MAKE_TEST_TARGET_RE = re.compile(r"(?:test|tests|check)(?:[-_:][\w-]+)?")
_TEST_SCRIPT_RE = re.compile(r"(?:^|[_-])(?:test|tests|check|checks)(?:\.sh)?$")
_PYTHON_RE = re.compile(r"^python[\d.]*$")
_JS_INTERPRETERS = {"node", "deno", "tsx", "ts-node", "bun"}


def _shell_tokens(part: str) -> list[str]:
    try:
        words = shlex.split(part)
    except ValueError:
        words = part.split()
    out: list[str] = []
    skip = False
    for word in words:
        if skip:
            skip = False
            continue
        if _REDIRECT_RE.match(word):
            skip = word in {">", ">>", "<", "2>", "1>", "2>>"}
            continue
        out.append(word)
    return out


def _skip_flags(words: list[str], value_flags: set[str]) -> list[str]:
    w = list(words)
    while w and w[0].startswith("-"):
        flag = w.pop(0)
        if flag in value_flags and w:
            w.pop(0)
    return w


def _bare_command(words: list[str]) -> tuple[list[str], str]:
    w = list(words)
    changed = True
    while changed and w:
        changed = False
        while w and _ENV_ASSIGN_RE.match(w[0]):
            w.pop(0)
            changed = True
        if not w:
            break
        head = w[0].rsplit("/", 1)[-1]
        if head in _RUN_WRAPPERS and len(w) >= 2 and w[1] == "run":
            w = _skip_flags(w[2:], _WRAPPER_VALUE_FLAGS)
            if w and w[0] == "-m":
                w = w[1:]
            changed = True
        elif head in _PREFIX_WRAPPERS:
            w = w[1:]
            changed = True
        elif head in _FLAG_WRAPPERS:
            w = _skip_flags(w[1:], _FLAG_WRAPPERS[head])
            changed = True
        elif head in _RUN_FLAG_WRAPPERS and len(w) >= 2 and w[1] == "run":
            w = _skip_flags(w[2:], _RUN_FLAG_WRAPPERS[head])
            changed = True
        elif head == "timeout":
            w = _skip_flags(w[1:], {"-s", "--signal", "-k", "--kill-after"})
            w = w[1:]
            changed = True
        elif re.match(r"^python[\d.]*$", head) and len(w) >= 3 and w[1] == "-m":
            w = w[2:]
            changed = True
    if not w:
        return [], ""
    program = w[0] if "/" in w[0] else ""
    w[0] = w[0].rsplit("/", 1)[-1]
    return w, program


def _join_path(cwd: str, path: str) -> str:
    joined = posixpath.normpath(posixpath.join(cwd, path)) if cwd else posixpath.normpath(path)
    return "" if joined == "." else joined.removeprefix("./")


def _under(test_file: str, folder: str) -> bool:
    return not folder or test_file == folder or test_file.startswith(folder + "/")


def _positional(args: list[str], value_flags: set[str]) -> list[str]:
    out: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
            continue
        if arg.startswith("-"):
            skip = arg in value_flags
            continue
        out.append(arg)
    return out


def _test_language(test_file: str) -> str:
    if test_file.endswith(".py"):
        return "py"
    if test_file.endswith(".go"):
        return "go"
    if test_file.endswith(".rs"):
        return "rs"
    return "js"


def _names(test_file: str, cwd: str, path: str) -> bool:
    path = path.split("::", 1)[0]
    return _under(test_file, _join_path(cwd, path)) or bool(
        cwd and _under(test_file, _join_path("", path))
    )


def _paths_match(paths: list[str], cwd: str, test_file: str) -> bool:
    if not paths:
        return _under(test_file, cwd)
    return any(_names(test_file, cwd, p) for p in paths)


def _pytest_excludes(args: list[str]) -> list[str]:
    out: list[str] = []
    for idx, arg in enumerate(args):
        flag, eq, value = arg.partition("=")
        if flag not in {"--ignore", "--deselect"}:
            continue
        if not eq:
            value = args[idx + 1] if idx + 1 < len(args) else ""
        if value and (flag == "--ignore" or "::" not in value):
            out.append(value)
    return out


def _runner_pytest(head: str, args: list[str], cwd: str, test_file: str, lang: str) -> bool:
    del head
    if lang != "py" or any(_names(test_file, cwd, p) for p in _pytest_excludes(args)):
        return False
    paths = [a.split("::", 1)[0] for a in _positional(args, _PYTEST_VALUE_FLAGS)]
    return _paths_match(paths, cwd, test_file)


def _runner_unittest(head: str, args: list[str], cwd: str, test_file: str, lang: str) -> bool:
    del head
    if lang != "py":
        return False
    if args[:1] == ["discover"] or not _positional(args, set()):
        start = "."
        for idx, arg in enumerate(args):
            if arg in {"-s", "--start-directory"} and idx + 1 < len(args):
                start = args[idx + 1]
        return _under(test_file, _join_path(cwd, start))
    for target in _positional(args, set()):
        path = target if target.endswith(".py") or "/" in target else target.replace(".", "/")
        if _names(test_file, cwd, path) or _names(test_file, cwd, path + ".py"):
            return True
    return False


def _runner_js_suite(head: str, args: list[str], cwd: str, test_file: str, lang: str) -> bool:
    if lang != "js":
        return False
    if head == "vitest" and args and args[0] in {"run", "watch", "related"}:
        args = args[1:]
    paths = _positional(args, _JS_VALUE_FLAGS)
    if any(p in test_file for p in paths if "/" not in p and "." not in p):
        return True
    return _paths_match(paths, cwd, test_file)


def _runner_go(head: str, args: list[str], cwd: str, test_file: str, lang: str) -> bool:
    del head
    if args[:1] != ["test"] or lang != "go":
        return False
    packages = _positional(args[1:], _GO_VALUE_FLAGS) or ["."]
    for package in packages:
        folder = _join_path(cwd, package.removesuffix("...").rstrip("/"))
        recursive = package.endswith("...")
        directory = posixpath.dirname(test_file)
        if (recursive and _under(test_file, folder)) or directory == folder:
            return True
    return False


def _runner_package_manager(
    head: str, args: list[str], cwd: str, test_file: str, lang: str
) -> bool:
    del lang
    folder = cwd
    rest: list[str] = []
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg in _NPM_DIR_FLAGS and idx + 1 < len(args):
            folder = _join_path(cwd, args[idx + 1])
            idx += 2
            continue
        flag_name, eq, flag_val = arg.partition("=")
        if eq and flag_name in _NPM_DIR_FLAGS and flag_val:
            folder = _join_path(cwd, flag_val)
            idx += 1
            continue
        if arg.startswith("-C") and len(arg) > 2:
            folder = _join_path(cwd, arg[2:])
            idx += 1
            continue
        if not arg.startswith("-"):
            rest = args[idx:]
            break
        idx += 1
    if not rest:
        return False
    word = rest[0]
    if word == "test" or (_MAKE_TEST_TARGET_RE.fullmatch(word) and head != "npm"):
        return _under(test_file, folder)
    if word == "run":
        script = _positional(rest[1:], set())[:1]
        return bool(script) and bool(_MAKE_TEST_TARGET_RE.fullmatch(script[0])) and _under(
            test_file, folder
        )
    if word in {"exec", "dlx", "x"}:
        tool = rest[1:]
    elif head in {"pnpm", "yarn", "bun"} and word not in _PM_SUBCOMMANDS:
        tool = rest
    else:
        return False
    tool = [t for t in tool if t != "--"] if tool[:1] == ["--"] else tool
    words, program = _bare_command(_skip_flags(tool, set()))
    if not words:
        return False
    rest_args = [a for a in words[1:] if a != "--"]
    return _command_runs([words[0], *rest_args], program, folder, test_file)


def _runner_playwright(head: str, args: list[str], cwd: str, test_file: str, lang: str) -> bool:
    del head
    if args[:1] != ["test"] or lang != "js":
        return False
    return _paths_match(_positional(args[1:], _PLAYWRIGHT_VALUE_FLAGS), cwd, test_file)


def _runner_cypress(head: str, args: list[str], cwd: str, test_file: str, lang: str) -> bool:
    del head
    if args[:1] != ["run"] or lang != "js":
        return False
    specs = [
        spec
        for idx, arg in enumerate(args)
        if arg.startswith("--spec") or arg == "-s"
        for spec in (
            arg.partition("=")[2]
            if "=" in arg
            else (args[idx + 1] if idx + 1 < len(args) else "")
        ).split(",")
        if spec
    ]
    return any(_names(test_file, cwd, spec) for spec in specs) if specs else _under(test_file, cwd)


def _runner_js_interpreter(
    head: str, args: list[str], cwd: str, test_file: str, lang: str
) -> bool:
    if head == "bun" and args[:1] != ["test"]:
        return _runner_package_manager(head, args, cwd, test_file, lang)
    if lang != "js":
        return False
    testing = args[:1] == ["test"] or "--test" in args
    paths = _positional(args[1:] if args[:1] == ["test"] else args, _NODE_VALUE_FLAGS)
    if not testing:
        return bool(paths) and _names(test_file, cwd, paths[0])
    return _paths_match(paths, cwd, test_file)


def _runner_make(head: str, args: list[str], cwd: str, test_file: str, lang: str) -> bool:
    del head, lang
    folder = cwd
    for idx, arg in enumerate(args):
        if arg in {"-C", "--directory"} and idx + 1 < len(args):
            folder = _join_path(cwd, args[idx + 1])
        elif arg.startswith("--directory=") and len(arg) > len("--directory="):
            folder = _join_path(cwd, arg.split("=", 1)[1])
        elif arg.startswith("-C") and len(arg) > 2:
            folder = _join_path(cwd, arg[2:])
    targets = _positional(args, {"-C", "--directory", "-f", "--file", "-j", "--jobs"})
    runs = any(_MAKE_TEST_TARGET_RE.fullmatch(a) for a in targets)
    return runs and _under(test_file, folder)


def _runner_cargo(head: str, args: list[str], cwd: str, test_file: str, lang: str) -> bool:
    del head
    if args[:1] != ["test"] or lang != "rs":
        return False
    cargo_args = args[1:]
    explicit_tests: list[str] = []
    for idx, arg in enumerate(cargo_args):
        if arg == "--test" and idx + 1 < len(cargo_args):
            explicit_tests.append(cargo_args[idx + 1])
        elif arg.startswith("--test=") and len(arg) > len("--test="):
            explicit_tests.append(arg.split("=", 1)[1])
    if explicit_tests:
        stem = posixpath.basename(test_file).removesuffix(".rs")
        return _under(test_file, cwd) and stem in explicit_tests
    return _under(test_file, cwd)


def _runner_tox_nox(head: str, args: list[str], cwd: str, test_file: str, lang: str) -> bool:
    del head, args
    return lang == "py" and _under(test_file, cwd)


def _runner_shell(head: str, args: list[str], cwd: str, test_file: str, lang: str) -> bool:
    del head, lang
    if "-c" in args:
        idx = args.index("-c")
        inner = args[idx + 1] if idx + 1 < len(args) else ""
        prefix = f"cd {shlex.quote(cwd)} && " if cwd else ""
        return bool(inner) and _runs_test_file(prefix + inner, test_file)
    script = _positional(args, set())
    name = script[0].rsplit("/", 1)[-1] if script else ""
    return bool(_TEST_SCRIPT_RE.search(name)) and _under(test_file, cwd)


RunnerHandler = Callable[[str, list[str], str, str, str], bool]

_RUNNER_DISPATCH: dict[str, RunnerHandler] = {
    "pytest": _runner_pytest,
    "py.test": _runner_pytest,
    "unittest": _runner_unittest,
    "vitest": _runner_js_suite,
    "jest": _runner_js_suite,
    "mocha": _runner_js_suite,
    "go": _runner_go,
    "npm": _runner_package_manager,
    "pnpm": _runner_package_manager,
    "yarn": _runner_package_manager,
    "playwright": _runner_playwright,
    "cypress": _runner_cypress,
    "node": _runner_js_interpreter,
    "deno": _runner_js_interpreter,
    "tsx": _runner_js_interpreter,
    "ts-node": _runner_js_interpreter,
    "bun": _runner_js_interpreter,
    "make": _runner_make,
    "cargo": _runner_cargo,
    "tox": _runner_tox_nox,
    "nox": _runner_tox_nox,
    "bash": _runner_shell,
    "sh": _runner_shell,
    "zsh": _runner_shell,
}


def _command_runs(words: list[str], program: str, cwd: str, test_file: str) -> bool:
    """Whether one command (already bare) runs `test_file` from folder `cwd`."""
    head, args = words[0], words[1:]
    lang = _test_language(test_file)
    if program and _names(test_file, cwd, program):
        return True
    if head in {"test", "["}:
        return False
    handler = _RUNNER_DISPATCH.get(head)
    if handler is not None:
        return handler(head, args, cwd, test_file, lang)
    if _PYTHON_RE.match(head):
        script = _positional(args, {"-W", "-X"})
        return lang == "py" and bool(script) and "-c" not in args and _names(
            test_file, cwd, script[0]
        )
    if (program or head.endswith(".sh")) and _TEST_SCRIPT_RE.search(head):
        return _under(test_file, cwd)
    return False


def _requirements_section(plan_text: str) -> str | None:
    return _section_body(plan_text, _REQUIREMENTS_HEADING_RE)


def _files_section(plan_text: str) -> str | None:
    return _section_body(plan_text, _FILES_HEADING_RE)


def _risks_section(plan_text: str) -> str | None:
    return _section_body(plan_text, _RISKS_HEADING_RE)


def _runs_test_file(check: str, test_file: str) -> bool:
    cwd = ""
    for part in _split_shell_segments(check, split_pipe=True):
        words, program = _bare_command(_shell_tokens(part.strip()))
        if not words:
            continue
        if words[0] == "cd":
            cwd = _join_path(cwd, words[1]) if len(words) > 1 else ""
            continue
        if _command_runs(words, program, cwd, test_file):
            return True
    return False


def missing_check_tests(plan_text: str) -> list[str]:
    """Test files named in `## Requirements` or `## Files` that `## Check` never runs."""
    requirements = _requirements_section(plan_text)
    files = _files_section(plan_text)
    check = plan_check_command(plan_text)
    if (requirements is None and files is None) or not check:
        return []
    named: list[str] = []
    for section in (requirements or "", files or ""):
        for match in _TEST_FILE_RE.finditer(section):
            path = match.group(1).removeprefix("./")
            if path not in named:
                named.append(path)
    return [path for path in named if not _runs_test_file(check, path)]


def missing_tests_issue(missing: list[str]) -> str:
    """The issue text for test files the check does not run."""
    return (
        "The ## Check doesn't run these test files named in ## Requirements / ## Files, so it "
        f"cannot prove those requirements: {', '.join(missing)}"
    )


def lint_requirements_tests(plan_text: str) -> list[str]:
    """Flag cloud-credential, mutating or grep commands in `## Requirements` `Test` column."""
    requirements = _requirements_section(plan_text)
    if not requirements:
        return []
    seen: set[str] = set()
    issues: list[str] = []
    for line in requirements.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 3:
            continue
        first_norm = cells[0].lower()
        if first_norm == "requirement" or re.fullmatch(r":?-{2,}:?", cells[0]):
            continue
        test_cell = cells[2]
        candidates = re.findall(r"`([^`\n]+)`", test_cell) or [test_cell]
        for cand in candidates:
            for issue in lint_check_command(cand.strip()):
                msg = f"In ## Requirements: {issue}"
                if msg not in seen:
                    seen.add(msg)
                    issues.append(msg)
    return issues


def _norm_heading(text: str) -> str:
    cleaned = re.sub(r"^\s*(?:\d+(?:\.\d+)*[.)]?)\s+", "", text.strip())
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned.lower())
    return " ".join(cleaned.split())


def lint_plan_structure(plan_text: str, *, today_year: int | None = None) -> list[str]:
    """Deterministic structural checks on `PLAN.md`."""
    issues: list[str] = []
    seen_headings: dict[tuple[int, str], str] = {}
    dup_reported: set[tuple[int, str]] = set()
    last_phase: int | None = None
    fence: str | None = None
    for line in plan_text.splitlines():
        was_open = fence is not None
        fence = _fence_after(line, fence)
        if was_open or fence is not None:
            continue
        m = _ANY_MD_HEADING_RE.match(line)
        if not m:
            continue
        level = len(m.group(1))
        raw_text = m.group(2).strip()
        norm = _norm_heading(raw_text)
        if norm and norm != "review status":
            key = (level, norm)
            if key in seen_headings and key not in dup_reported:
                dup_reported.add(key)
                issues.append(
                    f"Duplicate heading `{'#' * level} {raw_text}` appears more than once; "
                    "merge into a single section so rules do not contradict each other."
                )
            else:
                seen_headings[key] = raw_text
        phase_match = _PHASE_HEADING_RE.search(raw_text)
        if phase_match:
            phase_num = int(phase_match.group(1))
            if last_phase is not None and phase_num < last_phase:
                issues.append(
                    f"Out-of-order phases: `Phase {phase_num}` appears after `Phase {last_phase}`."
                )
            last_phase = phase_num

    year_floor = (today_year if today_year is not None else date.today().year) - 1
    risks = _risks_section(plan_text)
    if risks:
        blocks: list[list[str]] = []
        current: list[str] = []
        for line in risks.splitlines():
            if _OPEN_DECISION_LINE_RE.match(line):
                if current:
                    blocks.append(current)
                current = [line]
            elif current:
                if re.match(r"^\s*(?:[-*+]|\d+[.)])\s", line) and not re.match(r"^\s{2,}", line):
                    blocks.append(current)
                    current = []
                else:
                    current.append(line)
        if current:
            blocks.append(current)
        for block in blocks:
            joined = "\n".join(block).lower()
            missing_parts = []
            if "option" not in joined:
                missing_parts.append("options")
            if "recommend" not in joined:
                missing_parts.append("recommendation")
            if "decider" not in joined and "owner" not in joined:
                missing_parts.append("owner/decider")
            if missing_parts:
                title = block[0].strip().lstrip("-*+ ").strip()[:80]
                issues.append(
                    f"Incomplete open decision ({title}): missing {', '.join(missing_parts)}."
                )

        for date_match in _ISO_DATE_RE.finditer(risks):
            found_year = int(date_match.group(1))
            if found_year < year_floor:
                issues.append(
                    f"Stale date `{date_match.group(0)}` in Risks and open questions; "
                    "use the current date."
                )
    return issues


__all__ = [
    "_CHECK_HEADING_RE",
    "_section_body",
    "check_shell_syntax",
    "lint_check_command",
    "lint_plan_structure",
    "lint_requirements_tests",
    "missing_check_tests",
    "missing_tests_issue",
    "plan_check_command",
]
