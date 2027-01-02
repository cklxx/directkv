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

echo "==> [D1.5] Cairn manifest SHA-256 verification & optional cairnc proof/lint"
python3 -I - <<'PY'
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

root = Path.cwd().resolve()
manifest_path = root / "cairn.manifest.json"
if not manifest_path.is_file():
    print("FAIL: missing cairn.manifest.json at repo root", file=sys.stderr)
    sys.exit(1)

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
if manifest.get("schema") != "cairn.manifest.v1":
    print(f"FAIL: unexpected cairn.manifest.json schema {manifest.get('schema')!r}", file=sys.stderr)
    sys.exit(1)
entries = manifest.get("entries")
if not isinstance(entries, list) or not entries:
    print("FAIL: cairn.manifest.json must contain a non-empty entries list", file=sys.stderr)
    sys.exit(1)

ca_files: list[Path] = []
total_cases = 0
for entry in entries:
    name = entry.get("name", "<unnamed>")
    proof_rel = entry.get("proof")
    rust_rel = entry.get("rust")
    src_root = root / entry.get("source_root", ".")
    if not proof_rel or not rust_rel:
        print(f"FAIL: manifest entry {name!r} missing proof or rust path", file=sys.stderr)
        sys.exit(1)
    proof = json.loads((root / proof_rel).read_text(encoding="utf-8"))
    sources = proof.get("sources") or []
    if not sources:
        print(f"FAIL: {proof_rel} lists no sources", file=sys.stderr)
        sys.exit(1)
    for src in sources:
        ca_path = src_root / src["path"]
        ca_sha = hashlib.sha256(ca_path.read_bytes()).hexdigest()
        if src.get("sha256") != ca_sha:
            print(f"FAIL: {ca_path.relative_to(root)} SHA-256 drift vs {proof_rel}", file=sys.stderr)
            sys.exit(1)
        if ca_path not in ca_files:
            ca_files.append(ca_path)
    rs_sha = hashlib.sha256((root / rust_rel).read_bytes()).hexdigest()
    if proof.get("rust_sha256") != rs_sha:
        print(f"FAIL: {rust_rel} SHA-256 drift vs {proof_rel}", file=sys.stderr)
        sys.exit(1)
    if entry.get("strict_targets"):
        expected_targets = sorted(k for k in ("rust", "go", "ts", "py") if entry.get(k))
        if sorted(proof.get("emitted_targets") or []) != expected_targets:
            print(
                f"FAIL: {proof_rel} emitted_targets {proof.get('emitted_targets')!r} != {expected_targets!r}",
                file=sys.stderr,
            )
            sys.exit(1)
    if entry.get("require_real_externs"):
        if proof.get("extern_policy") != "require_real" or proof.get("extern_stubbed"):
            print(f"FAIL: {proof_rel} violates require_real_externs", file=sys.stderr)
            sys.exit(1)
    total_cases += int(proof.get("verified_cases", 0))

cairnc = shutil.which("cairnc")
if not cairnc:
    for cand in (
        Path("/data00/spawn-toolchain/bin/cairnc"),
        Path.home() / ".local/bin/cairnc",
        Path("/data01/cairn-bin/cairnc"),
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            cairnc = str(cand)
            break

if cairnc:
    r = subprocess.run(
        [cairnc, "proof", "verify", "--manifest", str(manifest_path), "--strict-targets", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        print(f"FAIL: cairnc proof verify --manifest: {r.stdout} {r.stderr}", file=sys.stderr)
        sys.exit(1)
    report = json.loads(r.stdout)
    if not report.get("ok") or report.get("verified") != len(entries):
        print(f"FAIL: cairnc proof verify report mismatch: {r.stdout}", file=sys.stderr)
        sys.exit(1)
    for ca_path in ca_files:
        lr = subprocess.run(
            [cairnc, "lint", str(ca_path), "--check-total-rules", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        if lr.returncode != 0:
            print(f"FAIL: cairnc lint {ca_path.relative_to(root)}: {lr.stdout} {lr.stderr}", file=sys.stderr)
            sys.exit(1)

print(
    f"cairn: OK ({len(entries)} manifest kernels, {total_cases} verified cases, "
    f"cairnc={'verify+lint ok' if cairnc else 'sha256-only'})"
)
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
