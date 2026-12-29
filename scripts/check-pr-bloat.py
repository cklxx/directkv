#!/usr/bin/env python3
"""In-memory rustfmt delta LOC + file-count PR anti-bloat gate for thinkseek/directkv.

Formats ONLY git-changed `crates/*/src/**/*.rs` files in memory via `rustfmt`
(edition auto-detected from Cargo.toml, defaulting to 2021) to defeat
single-line format-packing while ignoring pre-existing formatting drift in
untouched files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EDITION = "2021"
DEFAULT_MAX_NET_LOC = 600
DEFAULT_MAX_SRC_FILES = 8
DEFAULT_MAX_NEW_SRC_FILES = 2

ALLOW_ATTR_RE = re.compile(r"^\s*#!?\[allow\(")
BANNER_WALL_RE = re.compile(r"^\s*//\s*([=\-*#])\1{5,}\s*$")
EDITION_RE = re.compile(r'^edition\s*=\s*"(\d{4})"$')


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc


def is_prod_rust(rel: str) -> bool:
    parts = rel.split("/")
    return len(parts) >= 4 and parts[0] == "crates" and parts[2] == "src" and parts[-1].endswith(".rs")


def parse_cargo_edition(cargo_toml: Path, target_section: str) -> str | None:
    if not cargo_toml.is_file():
        return None
    section = ""
    for raw in cargo_toml.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if section == target_section:
            m = EDITION_RE.match(line)
            if m:
                return m.group(1)
    return None


def detect_workspace_edition(repo: Path, fallback: str = DEFAULT_EDITION) -> str:
    root_toml = repo / "Cargo.toml"
    return (
        parse_cargo_edition(root_toml, "workspace.package")
        or parse_cargo_edition(root_toml, "package")
        or fallback
    )


def resolve_file_edition(
    repo: Path,
    rel: str,
    workspace_edition: str,
    cache: dict[str, str],
) -> str:
    crate = rel.split("/", 2)[1]
    if crate not in cache:
        cache[crate] = parse_cargo_edition(repo / "crates" / crate / "Cargo.toml", "package") or workspace_edition
    return cache[crate]


def format_rust_in_memory(source: str, edition: str, label: str) -> str:
    if not source.strip():
        return ""
    try:
        proc = subprocess.run(
            ["rustfmt", f"--edition={edition}"], input=source, capture_output=True, text=True, check=False
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "rustfmt not found on PATH; install it with `rustup component add rustfmt` to run the PR anti-bloat gate"
        ) from exc
    if proc.returncode != 0:
        raise RuntimeError(f"rustfmt failed on {label}: {(proc.stderr or proc.stdout).strip()}")
    return proc.stdout


def count_code_loc(formatted_source: str) -> int:
    return sum(1 for ln in formatted_source.splitlines() if ln.strip() and not ln.strip().startswith("//"))


def git_show_optional(repo: Path, rev: str, rel: str) -> str | None:
    proc = git(repo, "show", f"{rev}:{rel}", check=False)
    return proc.stdout if proc.returncode == 0 else None


def read_target_source(repo: Path, head: str | None, rel: str) -> str | None:
    if head is None:
        p = repo / rel
        return p.read_text(encoding="utf-8") if p.is_file() else None
    return git_show_optional(repo, head, rel)


def added_lines_for_file(
    repo: Path, merge_base: str, head: str | None, rel: str, untracked: bool
) -> list[str]:
    if untracked:
        p = repo / rel
        return p.read_text(encoding="utf-8").splitlines() if p.is_file() else []
    diff_range = [merge_base] if head is None else [merge_base, head]
    proc = git(repo, "diff", "-U0", "--no-color", *diff_range, "--", rel)
    return [ln[1:] for ln in proc.stdout.splitlines() if ln.startswith("+") and not ln.startswith("+++")]


def evaluate_pr_bloat(
    repo: Path,
    base: str,
    head: str | None,
    max_net_loc: int,
    max_src_files: int,
    max_new_src_files: int,
    edition: str | None = None,
) -> dict[str, object]:
    workspace_edition = edition or detect_workspace_edition(repo, DEFAULT_EDITION)
    crate_editions: dict[str, str] = {}
    merge_base = git(repo, "merge-base", base, head or "HEAD").stdout.strip()
    diff_range = [merge_base] if head is None else [merge_base, head]
    touched_src: set[str] = set()
    added_src: set[str] = set()
    untracked_src: set[str] = set()

    for raw in git(repo, "diff", "--name-status", "--no-renames", *diff_range).stdout.splitlines():
        if not raw.strip():
            continue
        status, rel = raw.split("\t", 1)
        if is_prod_rust(rel):
            touched_src.add(rel)
            if status == "A":
                added_src.add(rel)

    if head is None:
        for rel in git(repo, "ls-files", "--others", "--exclude-standard", "--", "crates").stdout.splitlines():
            if is_prod_rust(rel):
                touched_src.add(rel)
                added_src.add(rel)
                untracked_src.add(rel)

    per_file: list[dict[str, object]] = []
    violations: list[str] = []
    net_loc = 0

    for rel in sorted(touched_src):
        file_edition = edition or resolve_file_edition(repo, rel, workspace_edition, crate_editions)
        base_src = git_show_optional(repo, merge_base, rel)
        new_src = read_target_source(repo, head, rel)
        base_loc = (
            count_code_loc(format_rust_in_memory(base_src, file_edition, f"{merge_base[:8]}:{rel}"))
            if base_src is not None
            else 0
        )
        new_loc = (
            count_code_loc(format_rust_in_memory(new_src, file_edition, f"{head or 'worktree'}:{rel}"))
            if new_src is not None
            else 0
        )
        delta = new_loc - base_loc
        net_loc += delta
        per_file.append({"file": rel, "edition": file_edition, "base_loc": base_loc, "new_loc": new_loc, "delta": delta})
        for line in added_lines_for_file(repo, merge_base, head, rel, rel in untracked_src):
            if ALLOW_ATTR_RE.match(line):
                violations.append(f"{rel}: forbidden added #[allow(...)] attribute: {line.strip()}")
            elif BANNER_WALL_RE.match(line):
                violations.append(f"{rel}: forbidden comment banner wall: {line.strip()}")

    if net_loc > max_net_loc:
        violations.append(f"net formatted crates/*/src/ code LOC delta {net_loc:+d} exceeds limit +{max_net_loc}")
    if len(touched_src) > max_src_files:
        violations.append(f"touched crates/*/src/**/*.rs file count {len(touched_src)} exceeds limit {max_src_files}")
    if len(added_src) > max_new_src_files:
        violations.append(f"newly added crates/*/src/**/*.rs file count {len(added_src)} exceeds limit {max_new_src_files}")

    return {
        "ok": len(violations) == 0,
        "merge_base": merge_base[:12],
        "workspace_edition": workspace_edition,
        "net_prod_loc": net_loc,
        "max_net_loc": max_net_loc,
        "touched_src_files": len(touched_src),
        "max_src_files": max_src_files,
        "added_src_files": len(added_src),
        "max_new_src_files": max_new_src_files,
        "files": per_file,
        "violations": violations,
    }


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="directkv-bloat-selftest-") as td:
        repo = Path(td)
        git(repo, "init", "-q")
        git(repo, "config", "user.email", "test@example.com")
        git(repo, "config", "user.name", "Test")
        (repo / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/alpha", "crates/beta"]\n\n[workspace.package]\nedition = "2021"\n', encoding="utf-8")
        (repo / "crates/alpha/src").mkdir(parents=True)
        (repo / "crates/beta/src/nested").mkdir(parents=True)
        (repo / "crates/alpha/tests").mkdir(parents=True)
        (repo / "crates/alpha/Cargo.toml").write_text('[package]\nname = "alpha"\nedition.workspace = true\n', encoding="utf-8")
        (repo / "crates/beta/Cargo.toml").write_text('[package]\nname = "beta"\nedition = "2024"\n', encoding="utf-8")
        (repo / "crates/alpha/src/untouched.rs").write_text("pub fn ugly(a:i32,b:i32)->i32{let x=a+b;let y=x*2;y}\n", encoding="utf-8")
        (repo / "crates/alpha/src/core.rs").write_text("pub fn id(x: i32) -> i32 {\n    let a = x + 1;\n    let b = a - 1;\n    b\n}\n", encoding="utf-8")
        (repo / "crates/beta/src/lib.rs").write_text("pub fn b() -> i32 {\n    1\n}\n", encoding="utf-8")
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "base")
        base_sha = git(repo, "rev-parse", "HEAD").stdout.strip()

        assert detect_workspace_edition(repo) == "2021"
        cache: dict[str, str] = {}
        assert resolve_file_edition(repo, "crates/alpha/src/core.rs", "2021", cache) == "2021"
        assert resolve_file_edition(repo, "crates/beta/src/lib.rs", "2021", cache) == "2024"

        (repo / "crates/alpha/src/core.rs").write_text("pub fn id(x: i32) -> i32 {\n    x\n}\n", encoding="utf-8")
        (repo / "crates/alpha/tests/ignored.rs").write_text("pub fn t() {}\n", encoding="utf-8")
        (repo / "crates/alpha/build.rs").write_text("fn main() {}\n", encoding="utf-8")
        res_shrink = evaluate_pr_bloat(repo, base_sha, None, 10, 4, 2)
        assert res_shrink["ok"] is True and res_shrink["net_prod_loc"] == -2 and res_shrink["touched_src_files"] == 1, res_shrink
        assert res_shrink["workspace_edition"] == "2021", res_shrink

        (repo / "crates/alpha/src/core.rs").write_text("pub fn id(x:i32)->i32{let a=x+1;let b=a+2;let c=b+3;let d=c+4;let e=d+5;let f=e+6;f}\n", encoding="utf-8")
        res_pack = evaluate_pr_bloat(repo, base_sha, None, 3, 4, 2)
        assert res_pack["ok"] is False and res_pack["net_prod_loc"] == 4, res_pack

        (repo / "crates/alpha/src/core.rs").write_text("// ========\n#[allow(dead_code)]\npub fn id(x: i32) -> i32 {\n    x\n}\n", encoding="utf-8")
        res_smell = evaluate_pr_bloat(repo, base_sha, None, 50, 4, 2)
        assert res_smell["ok"] is False and len(res_smell["violations"]) == 2, res_smell

        (repo / "crates/alpha/src/core.rs").write_text("pub fn id(x: i32) -> i32 {\n    x\n}\n", encoding="utf-8")
        (repo / "crates/alpha/src/extra_0.rs").write_text("pub fn f() {}\n", encoding="utf-8")
        (repo / "crates/beta/src/extra_1.rs").write_text("pub fn f() {}\n", encoding="utf-8")
        (repo / "crates/beta/src/nested/extra_2.rs").write_text("pub fn f() {}\n", encoding="utf-8")
        res_untracked = evaluate_pr_bloat(repo, base_sha, None, 50, 8, 2)
        assert res_untracked["ok"] is False and res_untracked["added_src_files"] == 3, res_untracked
        editions = {entry["file"]: entry["edition"] for entry in res_untracked["files"]}
        assert editions["crates/alpha/src/extra_0.rs"] == "2021" and editions["crates/beta/src/nested/extra_2.rs"] == "2024", editions

        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "sprawl")
        res_sprawl = evaluate_pr_bloat(repo, base_sha, "HEAD", 50, 8, 2)
        assert res_sprawl["ok"] is False and res_sprawl["added_src_files"] == 3, res_sprawl

        old_path = os.environ.get("PATH")
        try:
            os.environ["PATH"] = ""
            format_rust_in_memory("fn main() {}\n", "2021", "missing.rs")
            raise AssertionError("expected RuntimeError when rustfmt is missing")
        except RuntimeError as exc:
            assert "rustfmt not found on PATH" in str(exc), exc
        finally:
            if old_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = old_path


def main() -> None:
    parser = argparse.ArgumentParser(description="In-memory rustfmt delta LOC + file-count PR gate")
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--head", default=None)
    parser.add_argument("--max-net-loc", type=int, default=DEFAULT_MAX_NET_LOC)
    parser.add_argument("--max-src-files", type=int, default=DEFAULT_MAX_SRC_FILES)
    parser.add_argument("--max-new-src-files", type=int, default=DEFAULT_MAX_NEW_SRC_FILES)
    parser.add_argument("--edition", default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test:
            run_self_test()
            print("check-pr-bloat (directkv): self-test OK")
            return
        report = evaluate_pr_bloat(
            args.repo.resolve(),
            args.base,
            args.head,
            args.max_net_loc,
            args.max_src_files,
            args.max_new_src_files,
            args.edition,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(report, sort_keys=True))
    elif report["ok"]:
        print(
            f"check-pr-bloat (directkv): OK (edition={report['workspace_edition']}, "
            f"net_prod_loc={report['net_prod_loc']:+d}/{report['max_net_loc']}, "
            f"src_files={report['touched_src_files']}/{report['max_src_files']}, "
            f"new_src_files={report['added_src_files']}/{report['max_new_src_files']})"
        )
    else:
        for v in report["violations"]:
            print(f"FAIL: {v}", file=sys.stderr)
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
