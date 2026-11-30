"""`atlas deploy-check`: Dockerfile hygiene, secret scan and container smoke test (plan §3.9)."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

from atlas.deploy_check import (
    context_secret_scan,
    docker_build_and_smoke,
    run_deploy_check,
    static_deploy_checks,
)

GOOD_DOCKERFILE = """FROM python:3.12-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir . && useradd --create-home appuser
USER appuser
ENTRYPOINT ["python", "-m", "greeter"]
"""
GOOD_IGNORE = ".git\n.venv\n.env*\n!.env.example\ntests/\nnode_modules\n*.pem\n*.key\n"


def _product(tmp_path: Path, dockerfile: str = GOOD_DOCKERFILE, ignore: str | None = GOOD_IGNORE):
    root = tmp_path / "product"
    (root / "greeter").mkdir(parents=True)
    (root / "greeter" / "__main__.py").write_text("print('hi')\n")
    (root / "Dockerfile").write_text(dockerfile)
    if ignore is not None:
        (root / ".dockerignore").write_text(ignore)
    return root


def test_well_formed_product_passes_static_checks(tmp_path):
    problems, _ = static_deploy_checks(_product(tmp_path))
    assert problems == []


@pytest.mark.parametrize(
    ("dockerfile", "ignore", "expected"),
    [
        (None, GOOD_IGNORE, "No Dockerfile"),
        (GOOD_DOCKERFILE, None, ".dockerignore"),
        (GOOD_DOCKERFILE, "tests/\n", ".env"),
        (GOOD_DOCKERFILE.replace("USER appuser\n", ""), GOOD_IGNORE, "non-root"),
        (GOOD_DOCKERFILE.replace("USER appuser", "USER root"), GOOD_IGNORE, "non-root"),
        (GOOD_DOCKERFILE.replace("python:3.12-slim", "python:latest"), GOOD_IGNORE, "tag"),
        (GOOD_DOCKERFILE.replace("python:3.12-slim", "python"), GOOD_IGNORE, "tag"),
        (GOOD_DOCKERFILE + "EXPOSE 8000\n", GOOD_IGNORE, "HEALTHCHECK"),
    ],
)
def test_static_checks_flag_unsafe_images(tmp_path, dockerfile, ignore, expected):
    root = _product(tmp_path, dockerfile or "", ignore)
    if dockerfile is None:
        (root / "Dockerfile").unlink()
    problems, _ = static_deploy_checks(root)
    assert any(expected in p for p in problems), problems


def test_service_with_healthcheck_and_digest_pinned_base_passes(tmp_path):
    dockerfile = GOOD_DOCKERFILE.replace(
        "python:3.12-slim", "python@sha256:" + "a" * 64
    ) + "EXPOSE 8000\nHEALTHCHECK CMD python -c 'print(1)'\n"
    problems, _ = static_deploy_checks(_product(tmp_path, dockerfile))
    assert problems == []


def test_secret_scan_finds_keys_in_the_build_context_and_skips_ignored_files(tmp_path):
    root = _product(tmp_path)
    (root / "config").mkdir()
    (root / "config" / "deploy.pem").write_text("-----BEGIN " + "PRIVATE KEY-----\nabc\n")
    (root / "settings.py").write_text('TOKEN = "ghp_' + "x" * 36 + '"\n')
    (root / ".env").write_text("OPENROUTER_API_KEY=sk-or-secret\n")  # excluded by .env*
    (root / ".env.example").write_text("OPENROUTER_API_KEY=\n")
    (root / "notes.md").write_text("Use AKIA keys? no.\n")

    found = context_secret_scan(root)

    assert any("config/deploy.pem" in f for f in found)
    assert any("settings.py" in f and "GitHub token" in f for f in found)
    assert not any(f.startswith(".env") for f in found)
    assert not any("notes.md" in f for f in found)


def test_secret_scan_flags_env_file_when_not_ignored(tmp_path):
    root = _product(tmp_path, ignore=".git\n.venv\n")
    (root / ".env").write_text("X=1\n")
    assert any(f.startswith(".env") for f in context_secret_scan(root))


def _fake_docker(tmp_path: Path, *, run_rc: int = 0) -> tuple[Path, Path]:
    log = tmp_path / "docker-calls.jsonl"
    script = f"""#!{sys.executable}
import json, sys
with open({str(log)!r}, "a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1] == "run":
    print("smoke output")
    sys.exit({run_rc})
sys.exit(0)
"""
    path = tmp_path / "bin" / "docker"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path, log


def test_cli_image_is_built_and_smoke_run_without_network(tmp_path):
    root = _product(tmp_path)
    docker, log = _fake_docker(tmp_path)

    problems = docker_build_and_smoke(root, "atlas-check/greeter:abc1234", docker=str(docker))

    assert problems == []
    build, run = [json.loads(line) for line in log.read_text().splitlines()]
    assert build[:3] == ["build", "-t", "atlas-check/greeter:abc1234"]
    assert run[:4] == ["run", "--rm", "--network=none", "atlas-check/greeter:abc1234"]
    assert run[-1] == "--help"


def test_crashing_container_fails_the_smoke_test(tmp_path):
    root = _product(tmp_path)
    docker, _ = _fake_docker(tmp_path, run_rc=1)
    problems = docker_build_and_smoke(root, "img:1", docker=str(docker), smoke_args=["--version"])
    assert problems and "exited 1" in problems[0]


def test_run_deploy_check_combines_everything_and_reports_json(tmp_path):
    root = _product(tmp_path, ignore=".git\n")
    (root / ".env").write_text("X=1\n")
    report = run_deploy_check(root)
    assert report["passed"] is False
    assert report["secrets"] and report["problems"]
    assert report["build"] is None  # no --build requested


def test_cli_deploy_check_exit_codes(tmp_path, monkeypatch, capsys):
    from atlas import cli

    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: False)
    good = _product(tmp_path)

    def run(*argv: str) -> int:
        monkeypatch.setattr(sys, "argv", ["atlas", "deploy-check", *argv])
        try:
            cli.main()
        except SystemExit as exc:
            return int(exc.code or 0)
        return 0

    assert run(str(good)) == 0
    assert "Deploy check passed" in capsys.readouterr().out
    (good / "Dockerfile").write_text("FROM python:latest\n")
    assert run(str(good), "--json") == 1
    assert json.loads(capsys.readouterr().out)["passed"] is False


@pytest.mark.parametrize(
    ("files", "needs_dockerfile"),
    [
        ({"greeter/__main__.py": "print(1)\n"}, True),
        ({"pyproject.toml": "[project]\nname='g'\n[project.scripts]\ng = 'g:main'\n"}, True),
        ({"package.json": '{"scripts": {"start": "node server.js", "test": "node --test"}}'},
         True),
        ({"package.json": '{"scripts": {"test": "node --test"}}', "lib.js": "export {}\n"}, False),
        ({"index.html": "<html></html>\n"}, False),
        ({"tests/fixtures/__main__.py": "print(1)\n"}, False),
    ],
)
def test_product_contract_requires_a_dockerfile_only_for_runnable_apps(
    tmp_path, files, needs_dockerfile
):
    from atlas.pipeline.verify import check_product_contract

    for rel, content in {"README.md": "# x\n", "requirements.txt": "\n",
                         "tests/test_x.py": "def test_x():\n    assert f() == 1\n",
                         **files}.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    result = check_product_contract(tmp_path)
    assert ("Dockerfile" in result.stderr) is needs_dockerfile
    (tmp_path / "Dockerfile").write_text("FROM python:3.12-slim\n")
    assert "Dockerfile" not in check_product_contract(tmp_path).stderr


def test_multistage_dockerfile_checks_final_stage_user_and_healthcheck(tmp_path):
    from atlas.deploy_check import _exposed_port

    # Earlier stage sets USER, HEALTHCHECK, EXPOSE 9000; final stage omits them, exposes 8000.
    bad_multistage = (
        "FROM python:3.12-slim AS builder\n"
        "RUN useradd --create-home appuser\n"
        "USER appuser\n"
        "EXPOSE 9000\n"
        "HEALTHCHECK CMD true\n"
        "FROM python:3.12-slim\n"
        "WORKDIR /app\n"
        "EXPOSE 8000\n"
        'CMD ["python", "-m", "greeter"]\n'
    )
    root = _product(tmp_path, dockerfile=bad_multistage)
    problems, _ = static_deploy_checks(root)
    assert any("non-root" in p for p in problems), problems
    assert any("HEALTHCHECK" in p for p in problems), problems
    assert _exposed_port(root) == 8000

    # Final stage inherits from named stage `base` that sets USER + HEALTHCHECK -> passes.
    good_inherited = (
        "FROM python:3.12-slim AS base\n"
        "RUN useradd --create-home appuser\n"
        "USER appuser\n"
        "HEALTHCHECK CMD true\n"
        "FROM python:3.12-slim AS builder\n"
        "RUN echo build\n"
        "FROM base\n"
        "WORKDIR /app\n"
        "EXPOSE 8000\n"
        'CMD ["python", "-m", "greeter"]\n'
    )
    (root / "Dockerfile").write_text(good_inherited)
    problems, _ = static_deploy_checks(root)
    assert problems == []
    assert _exposed_port(root) == 8000

    # Inherited HEALTHCHECK disabled via HEALTHCHECK NONE alongside EXPOSE 8000 -> fails.
    (root / "Dockerfile").write_text(good_inherited + "HEALTHCHECK NONE\n")
    problems, _ = static_deploy_checks(root)
    assert any("HEALTHCHECK" in p for p in problems), problems

    # Final stage with no EXPOSE ignores builder's EXPOSE 9000.
    no_expose_final = (
        "FROM python:3.12-slim AS base\n"
        "RUN useradd --create-home appuser\n"
        "USER appuser\n"
        "FROM python:3.12-slim AS builder\n"
        "EXPOSE 9000\n"
        "FROM base\n"
        "WORKDIR /app\n"
        'CMD ["python", "-m", "greeter"]\n'
    )
    (root / "Dockerfile").write_text(no_expose_final)
    assert _exposed_port(root) is None


def test_secret_scan_catches_secrets_in_oversized_files_and_fails_closed(tmp_path, monkeypatch):
    from atlas import deploy_check

    root = _product(tmp_path)
    # 1. Secret > 1 MB offset is still detected.
    large = root / "bundle.js"
    large.write_text("a" * 1_100_000 + "\nTOKEN=ghp_" + "z" * 36 + "\n", encoding="utf-8")
    found = context_secret_scan(root)
    assert any("bundle.js" in f and "GitHub token" in f for f in found), found

    # 2. Secret straddling the streaming chunk boundary is detected.
    large.unlink()
    boundary = root / "chunked.txt"
    chunk_bytes = getattr(deploy_check, "_CHUNK_BYTES", 256 * 1024)
    boundary.write_text("b" * (chunk_bytes - 11) + "=ghp_" + "q" * 36 + "\n", encoding="utf-8")
    found = context_secret_scan(root)
    assert any("chunked.txt" in f and "GitHub token" in f for f in found), found

    # 3. File exceeding hard scan limit fails closed.
    boundary.unlink()
    oversized = root / "huge.bin"
    oversized.write_text("x" * 5000, encoding="utf-8")
    monkeypatch.setattr(deploy_check, "_HARD_SCAN_LIMIT_BYTES", 4096)
    found = context_secret_scan(root)
    assert any("huge.bin" in f and "secret-scan limit" in f for f in found), found
    monkeypatch.undo()

    # 4. Unreadable file fails closed.
    oversized.unlink()
    locked = root / "locked.txt"
    locked.write_text("clean", encoding="utf-8")
    real_open = Path.open

    def deny_locked(self: Path, *args, **kwargs):
        if self.name == "locked.txt":
            raise PermissionError("denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_locked)
    found = context_secret_scan(root)
    assert any("locked.txt" in f and "could not" in f for f in found), found
