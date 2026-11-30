import re
import subprocess
from pathlib import Path

import yaml

from atlas.changes import changed_specs
from atlas.pipeline.util import prompt

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"


def test_prompts_and_template_files_exist_and_load():
    for name in (
        "parse",
        "research",
        "judge",
        "e2e_tests",
        "build",
        "build_workspace",
        "fix",
        "supervisor",
    ):
        text = prompt(name)
        assert len(text.strip()) > 40

    assert "protected_files" in prompt("fix")
    assert (REPO_ROOT / "specs" / "TEMPLATE.md").is_file()
    assert (REPO_ROOT / "specs" / "example-app.md").is_file()
    assert (REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").is_file()
    assert (REPO_ROOT / "ROADMAP.md").is_file()
    assert (REPO_ROOT / "app" / ".gitkeep").is_file()


def test_github_workflows_yaml_and_shell_syntax():
    workflow_files = sorted(WORKFLOW_DIR.glob("*.yml"))
    assert {p.name for p in workflow_files} == {"ci.yml"}

    for wf_path in workflow_files:
        data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        for job_name, job in data.get("jobs", {}).items():
            for idx, step in enumerate(job.get("steps", [])):
                run_script = step.get("run")
                if not run_script:
                    continue
                sanitized = re.sub(r"\$\{\{[^}]+\}\}", "placeholder", run_script)
                res = subprocess.run(
                    ["bash", "-n"],
                    input=sanitized,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                assert res.returncode == 0, (
                    f"{wf_path.name} job={job_name} step={idx} bash -n failed: {res.stderr}"
                )


def test_ci_workflow_runs_framework_quality_checks_only():
    ci = yaml.safe_load((WORKFLOW_DIR / "ci.yml").read_text(encoding="utf-8"))
    triggers = ci.get("on") or ci.get(True)  # PyYAML reads the key `on` as True
    assert triggers["pull_request"]["branches"] == ["main"]
    assert triggers["push"]["branches"] == ["main"]
    assert "workflow_call" not in triggers

    assert set(ci["jobs"]) == {"quality"}
    steps = ci["jobs"]["quality"]["steps"]
    for step in steps:
        run_script = step.get("run")
        if run_script:
            assert "${{" not in run_script

    runs = "\n".join(step.get("run", "") for step in steps)
    assert "ruff check ." in runs
    assert "mypy src/" in runs
    assert "pytest --cov=atlas" in runs
    assert "pip-audit" in runs


def test_changed_specs_git_detection_and_template_exclusion(tmp_path):
    repo = tmp_path / "repo"
    (repo / "specs").mkdir(parents=True)
    (repo / "specs" / "TEMPLATE.md").write_text("# Template\n", encoding="utf-8")
    (repo / "specs" / "example-app.md").write_text("# Example\n", encoding="utf-8")

    def git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

    git("init", "-b", "main")
    git("config", "user.name", "Tester")
    git("config", "user.email", "tester@example.com")
    git("add", ".")
    git("commit", "-m", "initial")
    first = git("rev-parse", "HEAD")

    # The first commit of a repo must not trigger a spec diff build.
    assert changed_specs(repo, "0" * 40, first) == []

    (repo / "specs" / "001-demo.md").write_text("# Demo\nBuild demo.\n", encoding="utf-8")
    git("add", "specs/001-demo.md")
    git("commit", "-m", "add spec 001")
    (repo / "notes.txt").write_text("notes\n", encoding="utf-8")
    git("add", "notes.txt")
    git("commit", "-m", "notes")
    head = git("rev-parse", "HEAD")

    assert changed_specs(repo, first, head) == ["specs/001-demo.md"]

    (repo / "specs" / "TEMPLATE.md").write_text("# Updated Template\n", encoding="utf-8")
    git("add", "specs/TEMPLATE.md")
    git("commit", "-m", "edit template")
    assert changed_specs(repo, head, git("rev-parse", "HEAD")) == []
