#!/usr/bin/env python3
"""Map PR changed files to affected Cargo workspace CI jobs.

Inspired by pingdotgg/t3code's `changes` job:
- On push to main, workflow_dispatch, or any root/toolchain/workflow change,
  fails open and runs every CI job.
- On pull_request, computes the exact transitive reverse-dependency closure
  of changed workspace crates via `cargo metadata` so PRs only run jobs that
  can be affected by their diff.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess

ALL_JOBS = (
    "lint",
    "msrv",
    "test_workspace",
    "test_ppl",
    "test_cascade",
    "test_algo",
    "wasm",
    "bindings",
    "miri",
)

PPL_CRATES = frozenset(
    {
        "numenomics-model",
        "numenomics-syntax",
        "numenomics-ref",
        "numenomics-cert",
        "numenomics-passes",
        "numenomics-lower",
        "numenomics-stan-import",
        "numenomics-lsp",
        "numenomics-cli",
    }
)

ROOT_TRIGGER_FILES = frozenset(
    {
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain",
        "rust-toolchain.toml",
        ".github/workflows/ci.yml",
        ".github/scripts/ci_changes.py",
        ".github/scripts/math_routines.py",
    }
)

LINT_ONLY_FILES = frozenset(
    {
        "CHANGELOG.md",
        "scripts/extract_release_notes.py",
        "scripts/test_extract_release_notes.py",
        ".github/scripts/test_ci_changes.py",
    }
)

WASM_SCRIPT_FILES = frozenset(
    {
        "scripts/install_wasm_pack.sh",
        "scripts/wasm_smoke_test.mjs",
    }
)

WASM_CRATES = frozenset(
    {
        "numenomics-kernels",
        "numenomics-core",
        "numenomics-diag",
        "numenomics-algo",
        "numenomics-model",
        "numenomics-syntax",
        "numenomics-passes",
        "numenomics-cert",
        "numenomics-stan-import",
        "numenomics-wasm",
    }
)

MIRI_CRATES = frozenset(
    {
        "numenomics-kernels",
        "numenomics-core",
        "numenomics-ir",
        "numenomics-gpu",
        "numenomics-sbi",
    }
)

BINDINGS_DEPS = frozenset(
    {
        "numenomics-core",
        "numenomics-diag",
        "numenomics-algo",
        "numenomics-stan",
        "numenomics-engine",
        "numenomics-model",
        "numenomics-syntax",
        "numenomics-ref",
        "numenomics-passes",
        "numenomics-cert",
        "numenomics-lower",
        "numenomics-stan-import",
    }
)


def emit(flags: dict[str, bool]) -> None:
    out_path = os.environ.get("GITHUB_OUTPUT")
    lines = [f"{k}={'true' if flags[k] else 'false'}" for k in ALL_JOBS]
    for line in lines:
        print(line)
    if out_path:
        with open(out_path, "a", encoding="utf-8") as fh:
            for line in lines:
                fh.write(line + "\n")


def all_true() -> dict[str, bool]:
    return {k: True for k in ALL_JOBS}


def compute_flags(
    root: pathlib.Path, base_sha: str, event_name: str
) -> dict[str, bool]:
    if event_name != "pull_request" or not base_sha:
        return all_true()

    diff = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", f"{base_sha}...HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if diff.returncode != 0:
        return all_true()

    changed = [line.strip() for line in diff.stdout.splitlines() if line.strip()]
    if not changed:
        return {k: False for k in ALL_JOBS}

    for path in changed:
        if path in ROOT_TRIGGER_FILES or path.startswith(".cargo/"):
            return all_true()

    meta_proc = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if meta_proc.returncode != 0:
        return all_true()

    meta = json.loads(meta_proc.stdout)
    pkgs = {p["name"]: p for p in meta["packages"]}
    crate_dirs: list[tuple[str, str]] = []
    for name, pkg in pkgs.items():
        rel_dir = pathlib.Path(pkg["manifest_path"]).parent.relative_to(root).as_posix()
        crate_dirs.append((rel_dir + "/", name))
    # Sort longest-prefix first so any nested crates match accurately.
    crate_dirs.sort(key=lambda item: -len(item[0]))

    rdeps: dict[str, set[str]] = {name: set() for name in pkgs}
    for name, pkg in pkgs.items():
        for dep in pkg["dependencies"]:
            if dep["name"] in pkgs:
                rdeps[dep["name"]].add(name)

    direct_crates: set[str] = set()
    bindings_direct = False
    lint_direct = False
    ppl_direct = False
    wasm_direct = False
    unknown_rust_path = False

    for path in changed:
        if path in LINT_ONLY_FILES:
            lint_direct = True
            continue
        if path in WASM_SCRIPT_FILES:
            lint_direct = True
            wasm_direct = True
            continue
        if path.startswith(("bindings/numenomics-py/", "bindings/numenomics-r/")):
            # `test-ppl` runs the 3-surface `.num`/R/Python parity test in
            # `numenomics-passes` against `bindings/numenomics-r/R/ppl.R` and
            # `bindings/numenomics-py`.
            bindings_direct = True
            ppl_direct = True
            continue
        if path.startswith("bindings/numenomics-wasm/"):
            # `test-ppl` runs the zero-unsafe gate in `numenomics-cli` against
            # `bindings/numenomics-wasm/src/ppl.rs`.
            ppl_direct = True
        matched = False
        for prefix, crate_name in crate_dirs:
            if path.startswith(prefix):
                direct_crates.add(crate_name)
                matched = True
                break
        if not matched and path.endswith((".rs", "Cargo.toml")):
            unknown_rust_path = True

    if unknown_rust_path:
        return all_true()

    # Transitive reverse-dependency closure across the Cargo workspace.
    affected: set[str] = set(direct_crates)
    stack = list(direct_crates)
    while stack:
        cur = stack.pop()
        for nxt in rdeps.get(cur, ()):
            if nxt not in affected:
                affected.add(nxt)
                stack.append(nxt)

    has_workspace_rust = bool(affected)
    workspace_non_algo_cascade = (
        affected - {"numenomics-algo", "numenomics-cascade"} - PPL_CRATES
    )

    return {
        "lint": has_workspace_rust or lint_direct,
        "msrv": has_workspace_rust,
        "test_workspace": bool(workspace_non_algo_cascade),
        "test_ppl": ppl_direct or bool(affected & PPL_CRATES),
        "test_cascade": "numenomics-cascade" in affected,
        "test_algo": "numenomics-algo" in affected,
        "wasm": wasm_direct or bool(affected & WASM_CRATES),
        "bindings": bindings_direct or bool(affected & BINDINGS_DEPS),
        "miri": bool(affected & MIRI_CRATES),
    }


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent.parent
    base_sha = os.environ.get("PR_BASE_SHA", "")
    event_name = os.environ.get("EVENT_NAME", "")
    flags = compute_flags(root, base_sha, event_name)
    emit(flags)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
