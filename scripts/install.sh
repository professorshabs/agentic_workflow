#!/bin/sh
# Standalone POSIX installer for Atlas / Lungisi.
# Usage: curl -fsSL https://raw.githubusercontent.com/<owner>/<repo>/main/scripts/install.sh | sh
set -eu

ATLAS_REPO="${ATLAS_REPO:-professorshabs/agentic_workflow}"
ATLAS_VERSION="${ATLAS_VERSION:-latest}"
ATLAS_CHANNEL="${ATLAS_CHANNEL:-stable}"
ATLAS_BIN_DIR="${ATLAS_BIN_DIR:-$HOME/.local/bin}"
ATLAS_HOME="${ATLAS_HOME:-$HOME/.atlas}"
ATLAS_RELEASE_BASE_URL="${ATLAS_RELEASE_BASE_URL:-}"
ATLAS_NO_MODIFY_PATH="${ATLAS_NO_MODIFY_PATH:-0}"
ATLAS_USE_PYTHON3="${ATLAS_USE_PYTHON3:-0}"
ATLAS_PYTHON="${ATLAS_PYTHON:-python3}"
ATLAS_UV_VERSION="${ATLAS_UV_VERSION:-0.12.9}"

if [ -t 2 ]; then
  _IS_TTY=1
else
  _IS_TTY=0
fi

log() {
  printf '%s\n' "$*" >&2
}

step() {
  if [ "$_IS_TTY" -eq 1 ]; then
    printf '\033[1;32m==>\033[0m %s\n' "$*" >&2
  else
    printf '==> %s\n' "$*" >&2
  fi
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

validate_channel() {
  case "$ATLAS_CHANNEL" in
    stable|nightly) ;;
    *) die "Unsupported ATLAS_CHANNEL '$ATLAS_CHANNEL' (expected 'stable' or 'nightly')" ;;
  esac
}

validate_tag() {
  _tag_val="$1"
  case "$_tag_val" in
    ""|*/*|*..*|*\ *)
      die "Invalid release tag '$_tag_val'"
      ;;
  esac
  printf '%s' "$_tag_val" | grep -Eq '^v?[0-9]+\.[0-9]+\.[0-9]+([._+-][A-Za-z0-9._+-]+)?$' \
    || die "Invalid release tag '$_tag_val' (expected semver like v0.2.0)"
}

detect_platform() {
  _os="$(uname -s)"
  _arch="$(uname -m)"
  case "$_os" in
    Darwin) _os="darwin" ;;
    Linux) _os="linux" ;;
    *) die "Unsupported OS: $_os (Atlas supports macOS and Linux)" ;;
  esac
  case "$_arch" in
    arm64|aarch64) _arch="arm64" ;;
    x86_64|amd64) _arch="x86_64" ;;
    *) die "Unsupported architecture: $_arch" ;;
  esac
}

download_file() {
  _url="$1"
  _dest="$2"
  _attempt=0
  for _delay in 1 2 4; do
    _attempt=$((_attempt + 1))
    if command -v curl >/dev/null 2>&1; then
      set +e
      if [ "$_IS_TTY" -eq 1 ]; then
        _code="$(curl -fL -# -o "$_dest" -w '%{http_code}' "$_url")"
      else
        _code="$(curl -fL -sS -o "$_dest" -w '%{http_code}' "$_url" 2>/dev/null)"
      fi
      _rc=$?
      set -e
      if [ "$_rc" -eq 0 ] && [ "$_code" = "200" ]; then
        return 0
      fi
      if [ "$_code" = "404" ]; then
        log "Not found (HTTP 404): $_url"
        exit 44
      fi
      case "$_code" in
        408|429|5??|000|"")
          if [ "$_attempt" -lt 3 ]; then
            log "Transient download error (HTTP $_code) for $_url; retrying in ${_delay}s..."
            sleep "$_delay"
            continue
          fi
          ;;
      esac
      die "Failed to download $_url (curl exit=$_rc, http=$_code)"
    elif command -v wget >/dev/null 2>&1; then
      if wget -q -O "$_dest" "$_url"; then
        return 0
      fi
      if [ "$_attempt" -lt 3 ]; then
        log "Retrying download of $_url in ${_delay}s..."
        sleep "$_delay"
        continue
      fi
      die "Failed to download $_url with wget"
    else
      die "Neither curl nor wget is available on PATH."
    fi
  done
  die "Failed to download $_url after retries"
}

compute_sha256() {
  _file="$1"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$_file" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$_file" | awk '{print $1}'
  else
    die "Neither shasum nor sha256sum is installed."
  fi
}

resolve_latest_tag() {
  _meta_file="$1"
  if [ "$ATLAS_CHANNEL" = "nightly" ]; then
    if [ -n "$ATLAS_RELEASE_BASE_URL" ]; then
      download_file "${ATLAS_RELEASE_BASE_URL%/}/nightly.json" "$_meta_file"
    else
      download_file "https://api.github.com/repos/${ATLAS_REPO}/releases?per_page=10" "$_meta_file"
    fi
  else
    if [ -n "$ATLAS_RELEASE_BASE_URL" ]; then
      download_file "${ATLAS_RELEASE_BASE_URL%/}/latest.json" "$_meta_file"
    else
      download_file "https://api.github.com/repos/${ATLAS_REPO}/releases/latest" "$_meta_file"
    fi
  fi
  # The first tag_name is the newest release, whether the JSON is one line or pretty-printed.
  _tag="$(grep -o '"tag_name"[[:space:]]*:[[:space:]]*"[^"]*"' "$_meta_file" | head -n 1 | sed 's/.*"\([^"]*\)"$/\1/')"
  [ -n "$_tag" ] || die "Could not parse tag_name from release metadata"
  validate_tag "$_tag"
  printf '%s' "$_tag"
}

uv_target_triple() {
  case "${_os}:${_arch}" in
    darwin:arm64) printf '%s' "aarch64-apple-darwin" ;;
    darwin:x86_64) printf '%s' "x86_64-apple-darwin" ;;
    linux:x86_64) printf '%s' "x86_64-unknown-linux-gnu" ;;
    linux:arm64) printf '%s' "aarch64-unknown-linux-gnu" ;;
    *) die "No prebuilt uv archive for ${_os}/${_arch}" ;;
  esac
}

uv_pinned_sha256() {
  _triple="$1"
  if [ "$ATLAS_UV_VERSION" != "0.12.9" ]; then
    [ -n "${ATLAS_UV_SHA256:-}" ] || die "ATLAS_UV_SHA256 is required when overriding ATLAS_UV_VERSION=$ATLAS_UV_VERSION"
    printf '%s' "$ATLAS_UV_SHA256"
    return 0
  fi
  case "$_triple" in
    aarch64-apple-darwin) printf '%s' "301f72afaf54060f92da7016cb0115bd077f43a9c8e39c1d8170a0bac80fd398" ;;
    x86_64-apple-darwin) printf '%s' "e1ca175824f1056589ce9908f7631879ebc3c36535b5e63dc06510beb370b4c1" ;;
    x86_64-unknown-linux-gnu) printf '%s' "ec7a99cd05e0cd7f80243f135ce1361c76835cb0ee60055d14d20eba8eba1460" ;;
    aarch64-unknown-linux-gnu) printf '%s' "c36fe17937ff6bd16dc42fc13854b5465999fcab2efe0af559381e945e3c6001" ;;
    *) die "Unsupported uv target triple: $_triple" ;;
  esac
}

ensure_uv() {
  if [ "$ATLAS_USE_PYTHON3" = "1" ]; then
    return 1
  fi
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return 0
  fi
  if [ -x "$ATLAS_HOME/bin/uv" ]; then
    printf '%s' "$ATLAS_HOME/bin/uv"
    return 0
  fi

  _triple="$(uv_target_triple)"
  _expected_uv_sha="$(uv_pinned_sha256 "$_triple")"
  _uv_url="https://github.com/astral-sh/uv/releases/download/${ATLAS_UV_VERSION}/uv-${_triple}.tar.gz"
  _uv_tgz="$_TMPDIR/uv-${_triple}.tar.gz"
  _uv_unpack="$_TMPDIR/uv-unpack"

  step "Installing pinned uv ${ATLAS_UV_VERSION} into $ATLAS_HOME/bin"
  mkdir -p "$ATLAS_HOME/bin" "$_uv_unpack"
  download_file "$_uv_url" "$_uv_tgz"
  _actual_uv_sha="$(compute_sha256 "$_uv_tgz")"
  if [ "$_actual_uv_sha" != "$_expected_uv_sha" ]; then
    die "SHA-256 mismatch for uv-${_triple}.tar.gz (expected $_expected_uv_sha, got $_actual_uv_sha)"
  fi
  tar -xzf "$_uv_tgz" -C "$_uv_unpack"
  _uv_found="$(find "$_uv_unpack" -type f -name uv | head -n 1 || true)"
  [ -n "$_uv_found" ] || die "Downloaded uv archive did not contain a 'uv' executable"
  cp "$_uv_found" "$ATLAS_HOME/bin/uv"
  chmod 755 "$ATLAS_HOME/bin/uv"
  printf '%s' "$ATLAS_HOME/bin/uv"
}

check_python_min_version() {
  command -v "$ATLAS_PYTHON" >/dev/null 2>&1 || die "Python interpreter '$ATLAS_PYTHON' not found on PATH."
  if ! "$ATLAS_PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
    _py_ver="$("$ATLAS_PYTHON" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || echo unknown)"
    die "Atlas requires Python >= 3.11, but '$ATLAS_PYTHON' is ${_py_ver}."
  fi
}

atomic_symlink() {
  _target="$1"
  _link="$2"
  mkdir -p "$(dirname "$_link")"
  _tmp_link="${_link}.tmp.$$"
  rm -f "$_tmp_link"
  ln -s "$_target" "$_tmp_link"
  mv -f "$_tmp_link" "$_link"
}

main() {
  validate_channel
  detect_platform
  _TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/atlas-install.XXXXXX")"
  trap 'rm -rf "$_TMPDIR"' EXIT INT TERM

  if [ "$ATLAS_VERSION" = "latest" ]; then
    step "Checking latest Atlas release ($ATLAS_CHANNEL)"
    _TAG="$(resolve_latest_tag "$_TMPDIR/latest.json")"
  else
    validate_tag "$ATLAS_VERSION"
    _TAG="$ATLAS_VERSION"
  fi

  if [ -n "$ATLAS_RELEASE_BASE_URL" ]; then
    _DL_BASE="${ATLAS_RELEASE_BASE_URL%/}/releases/download/${_TAG}"
  else
    _DL_BASE="https://github.com/${ATLAS_REPO}/releases/download/${_TAG}"
  fi

  step "Downloading SHA256SUMS.txt for $_TAG"
  _SUMS_FILE="$_TMPDIR/SHA256SUMS.txt"
  download_file "${_DL_BASE}/SHA256SUMS.txt" "$_SUMS_FILE"

  _WHEEL_LINE="$(grep '\.whl$' "$_SUMS_FILE" | head -n 1 || true)"
  [ -n "$_WHEEL_LINE" ] || die "No .whl entry found in SHA256SUMS.txt"
  _EXPECTED_SHA="$(printf '%s' "$_WHEEL_LINE" | awk '{print $1}')"
  _WHEEL_NAME="$(printf '%s' "$_WHEEL_LINE" | awk '{print $NF}' | sed 's/^\*//')"
  _WHEEL_NAME="$(basename "$_WHEEL_NAME")"

  step "Downloading $_WHEEL_NAME"
  _WHEEL_FILE="$_TMPDIR/$_WHEEL_NAME"
  download_file "${_DL_BASE}/${_WHEEL_NAME}" "$_WHEEL_FILE"

  _ACTUAL_SHA="$(compute_sha256 "$_WHEEL_FILE")"
  if [ "$_ACTUAL_SHA" != "$_EXPECTED_SHA" ]; then
    die "SHA-256 mismatch for $_WHEEL_NAME (expected $_EXPECTED_SHA, got $_ACTUAL_SHA)"
  fi
  _SHORT_SHA="$(printf '%.12s' "$_ACTUAL_SHA")"
  step "Verified SHA-256 (${_SHORT_SHA}...)"

  _LOCK_FLAG=""
  _LOCK_FILE=""
  _LOCK_LINE="$(grep 'requirements\.lock\.txt$' "$_SUMS_FILE" | head -n 1 || true)"
  if [ -n "$_LOCK_LINE" ]; then
    _EXPECTED_LOCK_SHA="$(printf '%s' "$_LOCK_LINE" | awk '{print $1}')"
    _LOCK_NAME="$(printf '%s' "$_LOCK_LINE" | awk '{print $NF}' | sed 's/^\*//')"
    _LOCK_NAME="$(basename "$_LOCK_NAME")"
    _LOCK_FILE="$_TMPDIR/$_LOCK_NAME"
    download_file "${_DL_BASE}/${_LOCK_NAME}" "$_LOCK_FILE"
    _ACTUAL_LOCK_SHA="$(compute_sha256 "$_LOCK_FILE")"
    if [ "$_ACTUAL_LOCK_SHA" != "$_EXPECTED_LOCK_SHA" ]; then
      die "SHA-256 mismatch for $_LOCK_NAME (expected $_EXPECTED_LOCK_SHA, got $_ACTUAL_LOCK_SHA)"
    fi
    _LOCK_FLAG="-c"
  fi

  _VENV_DIR="$ATLAS_HOME/runtime/versions/$_TAG/venv"
  rm -rf "$_VENV_DIR"
  mkdir -p "$(dirname "$_VENV_DIR")"

  if _UV_BIN="$(ensure_uv)"; then
    _METHOD="uv-venv"
    step "Creating isolated Python 3.12 runtime via uv"
    "$_UV_BIN" venv --python 3.12 "$_VENV_DIR" >/dev/null
    if [ -n "$_LOCK_FLAG" ]; then
      "$_UV_BIN" pip install --python "$_VENV_DIR/bin/python" -c "$_LOCK_FILE" "$_WHEEL_FILE" >/dev/null
    else
      "$_UV_BIN" pip install --python "$_VENV_DIR/bin/python" "$_WHEEL_FILE" >/dev/null
    fi
  else
    _METHOD="python-venv"
    check_python_min_version
    step "Creating isolated Python runtime via $ATLAS_PYTHON"
    "$ATLAS_PYTHON" -m venv "$_VENV_DIR"
    if [ -n "$_LOCK_FLAG" ]; then
      "$_VENV_DIR/bin/python" -m pip install -q -c "$_LOCK_FILE" "$_WHEEL_FILE"
    else
      "$_VENV_DIR/bin/python" -m pip install -q "$_WHEEL_FILE"
    fi
  fi

  for _cmd in atlas lungisi; do
    if [ -x "$_VENV_DIR/bin/$_cmd" ]; then
      atomic_symlink "$_VENV_DIR/bin/$_cmd" "$ATLAS_BIN_DIR/$_cmd"
    fi
  done

  _INSTALLED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  mkdir -p "$ATLAS_HOME"
  cat >"$ATLAS_HOME/install.json" <<EOF
{
  "version": "$_TAG",
  "channel": "$ATLAS_CHANNEL",
  "method": "$_METHOD",
  "repo": "$ATLAS_REPO",
  "wheel": "$_WHEEL_NAME",
  "wheel_sha256": "$_ACTUAL_SHA",
  "bin_dir": "$ATLAS_BIN_DIR",
  "installed_at": "$_INSTALLED_AT"
}
EOF

  step "Installed Atlas $_TAG to $ATLAS_BIN_DIR"
  "$ATLAS_BIN_DIR/atlas" --version >&2 || true

  if [ "$ATLAS_NO_MODIFY_PATH" != "1" ]; then
    case ":${PATH:-}:" in
      *":${ATLAS_BIN_DIR}:"*) ;;
      *)
        log ""
        log "Add $ATLAS_BIN_DIR to your PATH (e.g. in ~/.zshrc or ~/.bashrc):"
        log "  export PATH=\"$ATLAS_BIN_DIR:\$PATH\""
        ;;
    esac
  fi
  log "Run 'atlas doctor' to verify harnesses and local models."
}

main "$@"
