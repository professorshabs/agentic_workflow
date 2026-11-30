# Files to move into place by hand

Claude's remote tools may not write CI workflows, the PR template or git-hook config, so
these four files from the superpowers Phase 0–1 work are parked here. From the repo root:

```bash
mv docs/pending/cd.yml .github/workflows/cd.yml
mv docs/pending/ci.yml .github/workflows/ci.yml
mv docs/pending/PULL_REQUEST_TEMPLATE.md .github/PULL_REQUEST_TEMPLATE.md
mv docs/pending/pre-commit-config.yaml .pre-commit-config.yaml
rm docs/pending/README.md && rmdir docs/pending
```

Until `cd.yml` is moved, `tests/test_workflows.py::test_cd_workflow_structure_and_guards`
fails (it checks the new two-job CD design).

- `cd.yml`: `atlas deploy-check --build` (Dockerfile hygiene, secret scan, smoke run) before
  any push; pushes only `:<sha>`; `promote-latest` moves `:latest` after approval in the
  `production` environment. The placeholder `python --version` image is gone.
- `ci.yml`: also runs on pushes to `main`; coverage floor 84%.
- `PULL_REQUEST_TEMPLATE.md`: who/what wrote the change, human summary, evidence, evals.
- `pre-commit-config.yaml`: private-key / large-file / YAML checks, a guard against
  committing `answers.json` or `.env`, ruff check; mypy and pytest on pre-push. `ruff format`
  is a manual stage until the one-off format commit.
