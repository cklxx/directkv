#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${DIRECTKV_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BLOAT_SCRIPT="$SCRIPT_DIR/check-pr-bloat.py"
[ -f "$BLOAT_SCRIPT" ] || BLOAT_SCRIPT="$SCRIPT_DIR/directkv-check-pr-bloat.py"
cd "$ROOT"

if ! command -v cargo >/dev/null 2>&1; then
  for d in \
    /data00/spawn-toolchain/rustup/toolchains/1.95.0-x86_64-unknown-linux-gnu/bin \
    /data00/spawn-toolchain/cargo/bin \
    /data00/spawn-toolchain/bin \
    "$HOME/.cargo/bin" \
    "$HOME/.local/bin"; do
    if [ -x "$d/cargo" ]; then
      export PATH="$d:$PATH"
    fi
  done
fi

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"

echo "==> [D1] hygiene (no rm -rf + secret scan)"
python3 -I - <<'PY'
import os
import re
import sys
from pathlib import Path

root = Path.cwd().resolve()
skip_dirs = {".git", "target", "__pycache__", ".claude", ".spawn"}
rm_rf_re = re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r\b")
secret_patterns = [
    re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
]
code_suffixes = {".sh", ".py", ".rs", ".cpp", ".cc", ".h", ".hpp"}
scan_suffixes = code_suffixes | {".json", ".md", ".toml", ".yml", ".yaml"}

failures: list[str] = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
    base = Path(dirpath)
    for name in sorted(filenames):
        if name == ".git":
            continue
        path = base / name
        rel = path.relative_to(root).as_posix()
        if path.suffix in code_suffixes and rel != "scripts/check.sh":
            text = path.read_text(encoding="utf-8", errors="replace")
            if rm_rf_re.search(text):
                failures.append(f"forbidden rm -rf in {rel}")
        if path.suffix in scan_suffixes:
            text = path.read_text(encoding="utf-8", errors="replace")
            for pat in secret_patterns:
                if pat.search(text):
                    failures.append(f"possible plaintext secret in {rel}")

if failures:
    for msg in failures:
        print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)
print("hygiene: OK (no rm -rf, no plaintext secrets)")
PY

echo "==> [D1.5] Cairn proof SHA-256 & optional cairnc lint"
python3 -I - <<'PY'
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

root = Path.cwd().resolve()
mapping = [
    ("spec/cairn/swim_crdt.ca", "spec/cairn/swim_crdt.proof.json", "crates/directkv-cluster/src/swim_crdt_verified.rs"),
    ("spec/cairn/hlc_lww.ca", "spec/cairn/hlc_lww.proof.json", "crates/directkv-storage/src/hlc_lww_verified.rs"),
]
l0_pair = ("spec/cairn/l0_cache_policy.ca", "spec/cairn/l0_cache_policy.proof.json", "crates/directkv-client/src/l0_cache_verified.rs")
if (root / l0_pair[1]).is_file():
    mapping.append(l0_pair)

cairnc = shutil.which("cairnc")
if not cairnc:
    for cand in (Path("/data00/spawn-toolchain/bin/cairnc"), Path("/data01/cairn-bin/cairnc")):
        if cand.is_file() and os.access(cand, os.X_OK):
            cairnc = str(cand)
            break

for ca_rel, proof_rel, rs_rel in mapping:
    proof = json.loads((root / proof_rel).read_text(encoding="utf-8"))
    ca_bytes = (root / ca_rel).read_bytes()
    rs_bytes = (root / rs_rel).read_bytes()
    ca_sha = hashlib.sha256(ca_bytes).hexdigest()
    rs_sha = hashlib.sha256(rs_bytes).hexdigest()
    src_name = Path(ca_rel).name
    src_entry = next((s for s in proof.get("sources", []) if s.get("path") == src_name), None)
    if not src_entry or src_entry.get("sha256") != ca_sha:
        print(f"FAIL: {ca_rel} SHA-256 drift vs {proof_rel}", file=sys.stderr)
        sys.exit(1)
    if proof.get("rust_sha256") != rs_sha:
        print(f"FAIL: {rs_rel} SHA-256 drift vs {proof_rel}", file=sys.stderr)
        sys.exit(1)
    if cairnc:
        r = subprocess.run([cairnc, "lint", str(root / ca_rel), "--json"], capture_output=True, text=True, check=False)
        if r.returncode != 0:
            print(f"FAIL: cairnc lint {ca_rel}: {r.stdout} {r.stderr}", file=sys.stderr)
            sys.exit(1)
print(f"cairn: OK ({len(mapping)} proved kernels verified, lint={'ok' if cairnc else 'skipped'})")
PY

echo "==> [D2] PR anti-bloat gate (in-memory rustfmt delta LOC + file caps)"
python3 -I "$BLOAT_SCRIPT" --self-test
PR_BASE="${DIRECTKV_PR_BASE:-}"
PR_HEAD=""
if [ -z "$PR_BASE" ] && [ "${GITHUB_ACTIONS:-}" = "true" ] && [ "${GITHUB_EVENT_NAME:-}" = "pull_request" ]; then
  if [ -z "${GITHUB_BASE_REF:-}" ]; then
    echo "PR BLOAT GATE ERROR: GITHUB_BASE_REF is empty for pull_request event" >&2
    exit 1
  fi
  PR_BASE="origin/${GITHUB_BASE_REF}"
  PR_HEAD="HEAD"
  if [ "$(git rev-parse --is-shallow-repository 2>/dev/null || echo false)" = "true" ]; then
    git fetch --no-tags --unshallow origin
  fi
  git fetch --no-tags origin "+refs/heads/${GITHUB_BASE_REF}:refs/remotes/origin/${GITHUB_BASE_REF}"
fi
if [ -n "$PR_BASE" ]; then
  if [ -n "$PR_HEAD" ]; then
    python3 -I "$BLOAT_SCRIPT" --repo "$ROOT" --base "$PR_BASE" --head "$PR_HEAD"
  else
    python3 -I "$BLOAT_SCRIPT" --repo "$ROOT" --base "$PR_BASE"
  fi
fi

echo "==> [D3] cargo clippy (--workspace --all-targets -D warnings)"
cargo clippy --workspace --all-targets -- -D warnings

echo "==> [D4] cargo test (--workspace)"
cargo test --workspace

echo "ALL DIRECTKV CHECKS PASSED"
