# Design note: standalone `curl -fsSL` binary distribution for Atlas / Lungisi (2026-12-07)

> **Status:** Approach A (`scripts/install.sh` + `uv` runtime + `atlas`/`lungisi` + all 8 packaging blockers) **implemented (`2026-12-07`)**; default release repo confirmed as `professorshabs/agentic_workflow` (Phase 2 optional `PyApp` native wrapper remains deferred).
> **Related:** [docs/HARNESS_FULL_POWER_PLAN.md](HARNESS_FULL_POWER_PLAN.md) (§10, §12) · [docs/TESTING_AND_DEPLOYING.md](TESTING_AND_DEPLOYING.md) · [ROADMAP.md](../ROADMAP.md)

---

## 1. Why

Today Atlas only works reliably from an editable source checkout inside a preconfigured local virtualenv (`pip install -e .` at the repo root). Running `atlas` from an installed wheel or on a fresh macOS/Linux machine fails across config lookup, frozen subprocess assumptions, project-Python discovery, and hardcoded owner paths.

Delivering a clean one-line install (`curl -fsSL https://.../install.sh | sh`) unlocks zero-friction installation, deterministic upgrades (`atlas update`), and clean uninstalls (`atlas uninstall`), matching the distribution polish of `pingdotgg/t3code` (`scripts/install.sh`) and `xai-org/grok-build` (`curl -fsSL https://x.ai/cli/install.sh | bash`).

---

## 2. Goals

1. Install Atlas (and optionally `lungisi`) on macOS (`arm64`, `x86_64`) and Linux (`x86_64`, `aarch64`) via a single POSIX `curl -fsSL ... | sh` command without requiring the user to manage Python, `pip`, or git clones manually.
2. Fix all 8 verified packaging blockers in `src/atlas/` so `atlas`, `atlas doctor`, `atlas verify`, `atlas generate-skill`, and the live Claude approval bridge work identically from an isolated runtime or wheel in any working directory.
3. Verify SHA-256 checksums before installing, support `ATLAS_VERSION`, `ATLAS_BIN_DIR`, `ATLAS_HOME`, and `ATLAS_CHANNEL`, and avoid `curl --retry` unbounded `Retry-After` stalls.
4. Keep user data (`~/.atlas/sessions/`, `~/.atlas/usage/`, `~/.atlas/config.yaml`, `~/.atlas/.env`) separated from the versioned runtime (`~/.atlas/runtime/versions/<version>/`) so `atlas update` is atomic and `atlas uninstall` is non-destructive by default.
5. Preserve warm CLI startup under `~120 ms` (after lazy `litellm` import).

## 3. Non-goals

- Shipping a PyInstaller / Nuitka `--onefile` bundle (rejected: unpack latency, Apple codesigning overhead, fragile dynamic imports in `litellm` / `tiktoken` / `certifi`).
- Windows native installer in Wave 1 (`install.ps1` / Winget can be added once macOS + Linux release CI is proven).
- Auto-modifying `~/.zshrc` / `~/.bashrc` silently without explicit user opt-in.

---

## 4. Verified Packaging Blockers in `src/atlas/` (Must Fix Before Release)

Audited directly against `HEAD` (`fcc07c3`):

1. **YAML configs omitted from wheel & `parents[2]` lookup fails in `site-packages/`**
   - *Where:* `pyproject.toml:40-41` (`atlas = ["prompts/*.md"]` omits YAML files); `src/atlas/router.py:26` (`DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "models.yaml"`).
   - *Fix:* Package portable default configs inside `src/atlas/defaults/{harness,models}.yaml` (`package-data` in `pyproject.toml`) and load them with `importlib.resources.files("atlas.defaults")`.
2. **`resolve_chat_config()` ignores `~/.atlas/config.yaml`**
   - *Where:* `src/atlas/router.py:304-320` never checks `~/.atlas/config.yaml` even though `router.py:103` and `src/atlas/tui/background.py:230` reference it; `router.py:101` rejects `chat.status_line_command` globally.
   - *Fix:* Resolve configs in order: `--config` → `ATLAS_CONFIG` → `./config/harness.yaml` (or cwd override) → `~/.atlas/config.yaml` → packaged `atlas.defaults`. Allow `chat.status_line_command` when loaded from `~/.atlas/config.yaml`.
3. **Owner-specific Mac paths & symlinks hardcoded in defaults**
   - *Where:* `config/harness.yaml:91,179,182,191-192` (`~/Documents/skills`, `~/Documents/brain/open_brain`, `[knowledge_base, ee_playbooks__active]`), `src/atlas/skill_gen/resolve.py:52` (`_BRAIN_HUMAN_ROOT`), and macOS symlinks noted in `ROADMAP.md:38`.
   - *Fix:* Keep owner-specific paths in `~/.atlas/config.yaml` (and repo-local `config/harness.yaml` for local dev), while packaged `src/atlas/defaults/harness.yaml` uses portable defaults (`~/.atlas/skills`, `.agents/skills`, `auto_context: off` until Qdrant/Brain is configured). Publish portable skills separately per `ROADMAP.md:38`.
4. **`approval_bridge.py` assumes `sys.executable` is a plain Python interpreter**
   - *Where:* `src/atlas/harnesses/approval_bridge.py:90-91` spawns `[sys.executable, "-I", str(APPROVAL_MCP_SCRIPT)]`. Fails if Atlas is ever invoked via a frozen binary wrapper or non-standard runtime entrypoint.
   - *Fix:* Add a hidden `atlas _approval-mcp` subcommand that runs `approval_mcp.main()` directly, and select it when frozen (`getattr(sys, "frozen", False)`).
5. **`verify.py` uses Atlas's own `sys.executable` for target projects**
   - *Where:* `src/atlas/verify.py:85,306,314,320` uses `sys.executable` to create target project virtualenvs and invoke `pytest` / `compileall`. In an isolated runtime (`~/.atlas/runtime/...`), that couples user project checks to Atlas's private interpreter and installed packages.
   - *Fix:* Discover the target project's Python interpreter (`.venv/bin/python`, or system `python3` when running inside `.atlas/runtime/` or a frozen build) and check `_python_has_pytest(target_python)` directly rather than inspecting Atlas's own interpreter.
6. **`skill_gen` `parents[3]` repo-root destination guard breaks in `site-packages/`**
   - *Where:* `src/atlas/skill_gen/preview.py:23` and `src/atlas/skill_gen/install.py:131` compute `_ATLAS_REPO_ROOT = Path(__file__).resolve().parents[3]` and pass it into `check_destination()` (`src/atlas/skill_gen/resolve.py:431-448`), which refuses writing generated skills inside Atlas's own checkout. In a wheel install (`.../lib/python3.12/site-packages/atlas/skill_gen/install.py`), `parents[3]` resolves to `lib/python3.12/` (or a parent dir under `$HOME`), guarding the wrong directory tree.
   - *Fix:* Check explicitly whether an ancestor looks like an editable Atlas checkout (`(cand / "pyproject.toml").is_file() and (cand / "src/atlas").is_dir()`); otherwise guard only `Path(atlas.__file__).resolve().parent`.
7. **Global `~/.atlas/.env` is not loaded outside the repo**
   - *Where:* `src/atlas/cli.py` calls `load_dotenv()`, which searches upwards from `Path.cwd()` only (contrary to `docs/TESTING_AND_DEPLOYING.md:59`).
   - *Fix:* Load the Atlas checkout's `.env` (source installs only), then `~/.atlas/.env`, both with `override=False`, so precedence is shell env > checkout `.env` > `~/.atlas/.env` (`cli._load_env_files`). The `.env` of the folder Atlas runs in is never loaded: in a cloned project, values such as `ANTHROPIC_BASE_URL` (passed to `claude`) or `HTTPS_PROXY` would redirect requests and credentials.
8. **Optional `lungisi` CLI alias**
   - *Where:* `pyproject.toml:35` only registers `atlas = "atlas.cli:main"` (`ROADMAP.md:31`).
   - *Fix:* Optionally expose `lungisi = "atlas.cli:main"` alongside `atlas` in `[project.scripts]` and symlink both in `install.sh`.

---

## 5. Packaging Approaches Comparison

| Option | Mechanism | Warm Startup (after lazy `litellm`) | Native Ext Risk (`tiktoken`, `pydantic-core`, `pypdf`, `litellm`) | macOS Gatekeeper / Codesigning | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **A. `scripts/install.sh` + `uv`-managed isolated runtime** *(Astral / Claude Code pattern)* | POSIX `install.sh` verifies release wheel `SHA256SUMS.txt`, ensures standalone `uv` (`~/.atlas/bin/uv` if absent), installs pinned Python 3.12 + wheel into `~/.atlas/runtime/versions/<ver>/venv`, swaps `~/.local/bin/atlas` symlink atomically. | **~80–120 ms** | **Zero** — real Python + official macOS/manylinux wheels | **None needed** (uses signed upstream `uv` + `python-build-standalone`) | **Recommended (Phase 1)** |
| **B. `PyApp` (`ofek/pyapp`) Rust bootstrap binary** | Compiles a ~5–15 MB native Rust binary per target triple embedding the wheel + `uv` bootstrap; extracts runtime on first run; built-in `self update`. | **~90–130 ms** | **Low** — real Python inside managed dir | Needs Apple Developer ID signing + notarization to avoid Gatekeeper blocks on downloaded Mach-O binaries | **Optional (Phase 2)** |
| **C. PyInstaller / Nuitka `--onefile`** | Bundles Python + `litellm` + `tiktoken` + `pydantic` into an 80–180 MB self-extracting binary. | Slow (unpack on start) | **High** (`litellm` dynamic provider imports, `tiktoken` encodings, `certifi`, `sys.executable`) | Requires Apple Developer ID + notarization | **Rejected** |

---

## 6. Decision

Adopt **Approach A (`scripts/install.sh` + `uv`-managed isolated runtime)** first, with the option to layer **Approach B (`PyApp`)** in Phase 2 if a single downloadable binary file per OS/arch triple is desired.

---

## 7. Installer & Release Blueprint

### 7.1 Target Command & Environment Overrides
```sh
curl -fsSL https://raw.githubusercontent.com/professorshabs/agentic_workflow/main/scripts/install.sh | sh
```
*(Or via a dedicated custom domain such as `https://get.lungisi.dev/install.sh`.)*

Supported environment variables:
- `ATLAS_VERSION` — target tag (default `latest`)
- `ATLAS_CHANNEL` — `stable` (default) or `nightly`
- `ATLAS_BIN_DIR` — symlink destination (default `~/.local/bin`)
- `ATLAS_HOME` — runtime & metadata root (default `~/.atlas`)
- `ATLAS_NO_MODIFY_PATH=1` — suppress shell profile advice if already managed

### 7.2 `scripts/install.sh` Behaviour (Borrowed from `t3code` & `grok-build`)
- Pure POSIX `sh` (`set -eu`), requiring only standard tools (`curl` or `wget`, `tar`, `shasum` / `sha256sum`).
- Detects OS (`Darwin` / `Linux`) and architecture (`arm64` / `aarch64` / `x86_64`) and refuses unsupported platforms with an actionable error.
- **Network resilience (`t3code` pattern):** Bounded retry backoff (`1s`, `2s`, `4s`) on `408`/`429`/`5xx`, avoiding `curl --retry`'s unbounded `Retry-After` waits; exit code `44` on `404`.
- **TTY-aware progress (`t3code` pattern):** Render ANSI progress output on `stderr` only when `[ -t 2 ]`; keep piped/CI output clean.
- **Integrity first:** Download the release wheel (or archive) and `SHA256SUMS.txt` into a `mktemp -d` staging folder and verify the SHA-256 digest **before** touching `$ATLAS_HOME` or `$ATLAS_BIN_DIR`.
- **Versioned atomic layout & pinned bootstrap:**
  - Validate release tags (`semver`), wrap execution in `main()`, and verify dependency constraints (`requirements.lock.txt` in `SHA256SUMS.txt` when present).
  - Install into `$ATLAS_HOME/runtime/versions/<version>/venv` using `uv` (reusing system `uv` if present, otherwise downloading pinned `uv 0.12.9` tarball and verifying hardcoded per-triple SHA-256 checksums without piping a remote install script to `sh`), then atomically swap `$ATLAS_BIN_DIR/{atlas,lungisi}` symlinks.
  - Record `$ATLAS_HOME/install.json` (`version`, `channel`, `method`, `wheel_sha256`, `installed_at`, `repo`).
- **Post-install verification:** Check whether `$ATLAS_BIN_DIR` is on `$PATH` (print a one-line export snippet if missing), run `atlas --version` as a smoke check, and suggest `atlas doctor`.

### 7.3 Lifecycle Commands (`grok-build` `xai-grok-update` Pattern)
- **`atlas update [--channel stable|nightly] [--version vX.Y.Z]`:** Queries GitHub Releases metadata (`latest.json` or `nightly.json` / `ATLAS_CHANNEL`), downloads the new wheel + `requirements.lock.txt` + `SHA256SUMS.txt`, verifies SHA-256, installs into a fresh `$ATLAS_HOME/runtime/versions/<new>/venv`, swaps symlinks atomically, and garbage-collects older runtime versions (retaining the previous 1 version for instant rollback).
- **`atlas uninstall [--purge] [--yes]`:** Unlinks `$ATLAS_BIN_DIR/{atlas,lungisi}` **only** when their symlink targets live inside `$ATLAS_HOME/runtime/` (preserving editable dev symlinks) and removes `$ATLAS_HOME/runtime/` + `$ATLAS_HOME/install.json`. Preserves sessions, usage, `config.yaml`, and `.env` unless `--purge` is passed (with interactive confirmation or `--yes`, plus path safety checks).

### 7.4 Release CI Pipeline (`.github/workflows/release.yml`)
- Triggered on pushed semver tags `v*.*.*` after `.github/workflows/ci.yml` (`ruff`, `mypy`, `pytest`, `pip-audit`, coverage floor) passes.
- Builds sdist + wheel via `python -m build`, verifies wheel contents include `atlas/defaults/*.yaml` and `atlas/prompts/*.md`, and generates `SHA256SUMS.txt`.
- Optionally builds `PyApp` native binaries for `aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`, and `aarch64-unknown-linux-gnu` in Phase 2.
- Uploads wheel, sdist, `SHA256SUMS.txt`, and `scripts/install.sh` to the GitHub Release.
- **Public hosting prerequisite:** `git remote -v` currently points to `https://github.com/professorshabs/agentic_workflow.git`. Unauthenticated `curl -fsSL` requires either making that repository public or publishing release artifacts to a dedicated public release repository (e.g., `professorshabs/atlas` or `professorshabs/lungisi`).

---

## 8. Verification Plan (When Implemented)

1. **Packaged wheel smoke suite (isolated `HOME` & `cwd=/tmp`):**
   - Build wheel (`python -m build`), install into a clean temp venv outside the repo, and run with `HOME=$(mktemp -d)` and `cd /tmp`:
     - `atlas --version` & `atlas --help` (verify `< 150 ms` warm import without loading `litellm`)
     - `atlas doctor` (verify packaged `defaults/harness.yaml` + `defaults/models.yaml` load cleanly)
     - `atlas _approval-mcp --help` (or protocol smoke test)
     - `atlas verify` on a throwaway sample project in `/tmp` (verify project Python discovery rather than Atlas `sys.executable`)
     - `skill_gen` destination check when installed in `site-packages/` (verify it guards `site-packages/atlas`, not `$HOME` or `lib/python3.12`)
     - `~/.atlas/.env` and `~/.atlas/config.yaml` resolution from `/tmp`.
2. **Installer checks:**
   - `sh -n scripts/install.sh` and `shellcheck scripts/install.sh`.
   - End-to-end installer test against a local mock HTTP release server serving a built wheel + `SHA256SUMS.txt` into a fresh `ATLAS_HOME` & `ATLAS_BIN_DIR` (including bad-checksum failure and `404` exit-code-`44` tests).
3. **Full repo gates:** `ruff check .`, `mypy src/ --ignore-missing-imports`, `PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider`.

---

## 9. Owner Decisions (Resolved 2026-12-07)

1. **Default release repository:** `professorshabs/agentic_workflow` (must be public or use a GitHub Release token for unauthenticated `curl -fsSL`).
2. **Packaging approach:** **Approach A** (`scripts/install.sh` + `uv` isolated runtime) for Phase 1; **Approach B** (`PyApp` native binary + Apple notarization) deferred to Phase 2.
3. **CLI branding:** Both `atlas` and `lungisi` exposed in `pyproject.toml` and symlinked by `scripts/install.sh` and `atlas update`.
