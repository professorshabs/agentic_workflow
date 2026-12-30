# Extending `atlas verify` for Go, TypeScript, and dbt — Design Note

**Status:** Approved & Implemented (2026-12-30, branch `feat/verify-go-ts-dbt`)
**Roadmap item:** `ROADMAP.md` Next — *"Add verification for more stacks when real projects need it (Go, TypeScript, dbt)."*

---

## 1. Why

Previously `detect_stack()` in `src/atlas/verify.py` only recognized `"python"`, `"node"`, `"mixed"` (Python + Node), and `"other"`. TypeScript projects without a `typecheck` script skipped `tsc --noEmit`, Go projects (`go.mod` / `*.go`) failed with `stack-detection`, and dbt projects (`dbt_project.yml`) were misclassified as `"other"` (or `"python"` if a stray script existed) and never ran `dbt parse`.

## 2. Decisions

1. **Multi-stack detection (`detect_stacks` + backwards-compatible `detect_stack`):**
   - `detect_stacks(app_dir)` returns matched stacks in canonical order `("python", "node", "typescript", "go", "dbt")`, ignoring `dbt_packages/`.
   - `detect_stack(app_dir)` returns:
     - `"mixed"` when two or more core stacks are present (or `"typescript"` alongside a non-Node core stack like `"python"`).
     - `"typescript"` when `tsconfig.json` is present alongside only Node or standalone TypeScript.
     - `"node"` when `package.json` + `*.ts` exist without `tsconfig.json` (preserving backwards compatibility).
     - Otherwise the single detected stack (`"python"`, `"node"`, `"go"`, `"dbt"`) or `"other"`.
   - `WorkspaceBuildResult.stack` (`src/atlas/schemas.py`) is widened to `Literal["python", "node", "typescript", "go", "dbt", "mixed", "other"]`.
2. **Go (`_verify_go`):**
   - Uses `shutil.which("go")`; fails with `go-binary` (`exit_code=127`) when missing.
   - Runs `go vet ./...` (`go-vet`), `go build ./...` (`go-build`, when `go.mod` exists), and `go test ./...` (`go-test`) under `credential_free_env()`.
   - Appends `[no test files]` to `go-test.stdout` when zero `*_test.go` files exist and `go test` passes.
3. **TypeScript (`_verify_typescript`):**
   - Skips `ts-typecheck` if `package.json` already defines a non-empty `scripts.typecheck` (already run by `_verify_node`).
   - Prefers `<app_dir>/node_modules/.bin/tsc` (or `tsc.cmd` on Windows), falling back to `shutil.which("tsc")`.
   - Runs `tsc --noEmit -p tsconfig.json` when `tsconfig.json` exists, else passes discovered relative `.ts`/`.tsx`/`.mts`/`.cts` files.
   - Standalone `tsconfig.json` projects (without `package.json`) run `ts-typecheck` without emitting `node-tests-present`.
4. **dbt (`_verify_dbt`):**
   - Prefers `<app_dir>/.venv/bin/dbt`, then sibling of `_discover_target_python(app_dir)`, then `_find_tool("dbt")`.
   - Runs **only** `dbt parse --no-use-colors --profiles-dir <dir>` with `credential_free_env()` and `DBT_SEND_ANONYMOUS_USAGE_STATS=false` (never `run`, `build`, or live warehouse `test`).
   - Uses `<app_dir>` when `<app_dir>/profiles.yml` exists; otherwise isolates `--profiles-dir` to a temp directory (never `~/.dbt/profiles.yml`) and appends an offline hint to `stderr` if parsing fails.
5. **Tests:**
   - `tests/test_verify_stacks.py` covers detection, Go, TypeScript, dbt, credential stripping, offline profile isolation, and mixed-stack dispatch with zero external tool or warehouse dependencies.
