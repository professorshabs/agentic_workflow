import re
import subprocess
from pathlib import Path

import yaml

from atlas.llm_utils import prompt

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"


def test_prompts_and_template_files_exist_and_load():
    for name in (
        "skill_outline",
        "skill_distill",
        "skill_reduce",
        "skill_synth",
    ):
        text = prompt(name)
        assert len(text.strip()) > 40

    assert (REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").is_file()
    assert (REPO_ROOT / "ROADMAP.md").is_file()


def test_github_workflows_yaml_and_shell_syntax():
    workflow_files = sorted(WORKFLOW_DIR.glob("*.yml"))
    assert {p.name for p in workflow_files} == {"ci.yml", "release.yml"}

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
    # The skill-generator tests import pypdf (`atlas[pdf]`).
    assert 'pip install -e ".[dev,pdf]"' in runs
