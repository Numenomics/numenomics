#!/usr/bin/env python3
"""Stage a 100% self-contained R package directory for `numenomics`.

`bindings/numenomics-r/src/rust/Cargo.toml` references workspace crates via
`path = "../../../../crates/..."` so in-repo development stays zero-copy.
Standalone `R CMD build`, `R CMD check`, and R-universe require every Rust
source dependency to live inside the R package tree with zero parent-directory
references.

This script deterministically stages a self-contained R package at `--out`:
  1. Copies R package sources (`DESCRIPTION`, `NAMESPACE`, `.Rbuildignore`,
     `R/`, `man/`, `tests/`, `src/*.c`, `src/Makevars*`, `src/rust/src/`).
  2. Computes the transitive closure of local workspace library crates required
     by `bindings/numenomics-r/src/rust/Cargo.toml`.
  3. Copies only library sources (`src/`, excluding `src/bin/`, plus `build.rs`
     if present) and cleaned `Cargo.toml` manifests (stripping `[dev-dependencies]`,
     `[[bin]]`, `[[example]]`, `[[bench]]`, `[[test]]`, and disabling auto-targets)
     into `<out>/src/rust/workspace/crates/<crate>/`.
  4. Rewrites `<out>/src/rust/Cargo.toml` to point to `workspace/crates/<crate>`
     and embeds the root `[workspace]` metadata (`resolver`, `members`,
     `workspace.package`, `workspace.dependencies`, `workspace.lints`).
  5. Generates `<out>/src/rust/Cargo.lock` via `cargo generate-lockfile` and
     verifies via `cargo metadata --locked` that every local crate resolves
     strictly inside `<out>`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

try:
    import tomllib
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit("Python 3.11+ (with stdlib `tomllib`) is required.") from exc


EXCLUDED_CRATE_SECTIONS = frozenset(
    {
        "[dev-dependencies]",
        "[[bin]]",
        "[[example]]",
        "[[bench]]",
        "[[test]]",
    }
)

ROOT_WORKSPACE_SECTIONS = (
    "[workspace.package]",
    "[workspace.dependencies]",
    "[workspace.lints.rust]",
    "[workspace.lints.clippy]",
)


def _split_toml_sections(text: str) -> list[tuple[str | None, list[str]]]:
    """Split TOML text into `(header_line_or_None, lines)` chunks."""
    sections: list[tuple[str | None, list[str]]] = []
    cur_header: str | None = None
    cur_lines: list[str] = []

    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("[") and not stripped.startswith("#"):
            # Strip trailing inline comment for header matching.
            header_key = stripped.split("#", 1)[0].strip()
            sections.append((cur_header, cur_lines))
            cur_header = header_key
            cur_lines = [line]
        else:
            cur_lines.append(line)
    sections.append((cur_header, cur_lines))
    return sections


def _iter_dep_tables(data: dict, *, include_dev: bool = False) -> list[dict]:
    """Return dependency tables across top-level and `[target.*]` sections."""
    keys = ("dependencies", "build-dependencies", "dev-dependencies") if include_dev else (
        "dependencies",
        "build-dependencies",
    )
    dep_tables: list[dict] = []

    for key in keys:
        if isinstance(data.get(key), dict):
            dep_tables.append(data[key])

    targets = data.get("target")
    if isinstance(targets, dict):
        for target_cfg in targets.values():
            if isinstance(target_cfg, dict):
                for key in keys:
                    if isinstance(target_cfg.get(key), dict):
                        dep_tables.append(target_cfg[key])

    return dep_tables


def _extract_root_workspace_sections(
    root_cargo_toml: pathlib.Path,
    staged_crate_manifests: list[str],
) -> str:
    """Extract `[workspace.package]`, `[workspace.dependencies]`, and `[workspace.lints.*]`,
    pruning unused package fields / dependencies so Cargo 1.101 emits zero manifest warnings."""
    used_pkg_fields: set[str] = set()
    used_deps: set[str] = set()
    for text in staged_crate_manifests:
        data = tomllib.loads(text)
        pkg = data.get("package", {})
        if isinstance(pkg, dict):
            for field, val in pkg.items():
                if isinstance(val, dict) and val.get("workspace") is True:
                    used_pkg_fields.add(field)
        for deps in _iter_dep_tables(data):
            for dep_name, val in deps.items():
                if isinstance(val, dict) and val.get("workspace") is True:
                    used_deps.add(dep_name)

    text = root_cargo_toml.read_text(encoding="utf-8")
    sections = _split_toml_sections(text)
    wanted = set(ROOT_WORKSPACE_SECTIONS)
    extracted: list[str] = []
    found: set[str] = set()

    for header, lines in sections:
        if header not in wanted:
            continue
        found.add(header)
        if header == "[workspace.package]":
            kept = [lines[0]]
            for line in lines[1:]:
                m = re.match(r"^\s*([A-Za-z0-9_-]+)\s*=", line)
                if m and m.group(1) not in used_pkg_fields:
                    continue
                kept.append(line)
            extracted.append("".join(kept).rstrip() + "\n")
        elif header == "[workspace.dependencies]":
            kept = [lines[0]]
            for line in lines[1:]:
                m = re.match(r"^\s*([A-Za-z0-9_-]+)\s*=", line)
                if m and m.group(1) not in used_deps:
                    continue
                if line.strip().startswith("#"):
                    continue
                kept.append(line)
            extracted.append("".join(kept).rstrip() + "\n")
        else:
            extracted.append("".join(lines).rstrip() + "\n")

    missing = [s for s in ROOT_WORKSPACE_SECTIONS if s not in found]
    if missing:
        raise RuntimeError(f"Missing expected sections in {root_cargo_toml}: {missing}")
    return "\n".join(extracted)


def _iter_path_deps(manifest_path: pathlib.Path) -> list[pathlib.Path]:
    """Return resolved directory paths for all local `[dependencies]` and `[build-dependencies]`."""
    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    paths: list[pathlib.Path] = []
    for table in _iter_dep_tables(data):
        for spec in table.values():
            if isinstance(spec, dict) and "path" in spec:
                paths.append((base / spec["path"]).resolve())
    return paths


def discover_transitive_crates(
    repo_root: pathlib.Path, r_rust_manifest: pathlib.Path
) -> list[pathlib.Path]:
    """Discover all workspace crates under `crates/` transitively needed by `numenomics-r`."""
    crates_root = (repo_root / "crates").resolve()
    discovered: dict[str, pathlib.Path] = {}
    queue: list[pathlib.Path] = [r_rust_manifest.resolve()]
    visited_manifests: set[pathlib.Path] = set()

    while queue:
        manifest = queue.pop(0)
        if manifest in visited_manifests:
            continue
        visited_manifests.add(manifest)

        for dep_dir in _iter_path_deps(manifest):
            if not dep_dir.is_relative_to(crates_root):
                raise RuntimeError(
                    f"Unexpected path dependency outside crates/: {dep_dir} (from {manifest})"
                )
            rel_name = dep_dir.relative_to(crates_root).as_posix()
            if rel_name not in discovered:
                discovered[rel_name] = dep_dir
                queue.append(dep_dir / "Cargo.toml")

    return [discovered[name] for name in sorted(discovered)]


def _sanitize_crate_manifest(manifest_path: pathlib.Path) -> str:
    """Strip dev-dependencies and non-library targets, and disable Cargo auto-discovery."""
    text = manifest_path.read_text(encoding="utf-8")
    sections = _split_toml_sections(text)
    out_chunks: list[str] = []

    for header, lines in sections:
        if header is not None:
            if header in EXCLUDED_CRATE_SECTIONS:
                continue
            if re.fullmatch(r"\[target\.[^\]]+\.dev-dependencies\]", header):
                continue

        if header == "[package]":
            # Strip `readme` so staged R package builds do not require workspace README files.
            kept_lines = [
                ln for ln in lines if not re.match(r"^\s*readme(?:\.workspace)?\s*=", ln)
            ]
            block = "".join(kept_lines)
            additions: list[str] = []
            for flag in ("autobins", "autoexamples", "autotests", "autobenches"):
                if not re.search(rf"^\s*{flag}\s*=", block, flags=re.MULTILINE):
                    additions.append(f"{flag} = false\n")
            if additions:
                # Insert before trailing blank lines of the [package] section.
                trimmed = block.rstrip("\n") + "\n"
                block = trimmed + "".join(additions) + "\n"
            out_chunks.append(block)
        else:
            out_chunks.append("".join(lines))

    return "".join(out_chunks)


def _copy_crate_library(crate_dir: pathlib.Path, dest_dir: pathlib.Path) -> None:
    """Copy a workspace crate's library sources and sanitized Cargo.toml."""
    dest_dir.mkdir(parents=True, exist_ok=True)

    sanitized = _sanitize_crate_manifest(crate_dir / "Cargo.toml")
    (dest_dir / "Cargo.toml").write_text(sanitized, encoding="utf-8")

    src_dir = crate_dir / "src"
    if not src_dir.is_dir():
        raise RuntimeError(f"Missing src/ directory in crate {crate_dir}")

    def _ignore_src(directory: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        if pathlib.Path(directory).resolve() == src_dir.resolve() and "bin" in names:
            ignored.add("bin")
        for n in names:
            if n in {".DS_Store", "__pycache__"} or n.endswith(".rs.bk"):
                ignored.add(n)
        return ignored

    shutil.copytree(src_dir, dest_dir / "src", ignore=_ignore_src)

    build_rs = crate_dir / "build.rs"
    if build_rs.is_file():
        shutil.copy2(build_rs, dest_dir / "build.rs")


def _rewrite_r_rust_manifest(
    r_rust_manifest: pathlib.Path,
    root_cargo_toml: pathlib.Path,
    crate_names: list[str],
    staged_crate_manifests: list[str],
) -> str:
    """Rewrite `src/rust/Cargo.toml` with local workspace members and rewritten crate paths."""
    text = r_rust_manifest.read_text(encoding="utf-8")

    # Rewrite relative paths from `../../../../crates/<name>` to `workspace/crates/<name>`.
    rewritten = re.sub(
        r'path\s*=\s*"(?:\.\./)+crates/([^"]+)"',
        r'path = "workspace/crates/\1"',
        text,
    )

    if "../" in rewritten:
        raise RuntimeError(
            "Found unexpected parent-directory `../` path left in rewritten src/rust/Cargo.toml"
        )

    members_toml = "\n".join(f'    "workspace/crates/{name}",' for name in crate_names)
    workspace_block = (
        "# Self-contained workspace staged by scripts/stage_r_package.py\n"
        "[workspace]\n"
        'resolver = "3"\n'
        "members = [\n"
        f"{members_toml}\n"
        "]\n"
    )

    # Replace the bare `[workspace]` marker in `bindings/numenomics-r/src/rust/Cargo.toml`.
    replaced, count = re.subn(
        r"(?m)^(?:#[^\n]*\n)*\[workspace\]\s*$",
        workspace_block.rstrip("\n"),
        rewritten,
        count=1,
    )
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one standalone `[workspace]` table in {r_rust_manifest}, found {count}"
        )

    workspace_shared = _extract_root_workspace_sections(root_cargo_toml, staged_crate_manifests)
    lints_opt_out = "\n[lints]\n" if "[lints]" not in replaced else ""
    return replaced.rstrip() + "\n\n" + workspace_shared + lints_opt_out


def _copy_r_package_skeleton(r_src_root: pathlib.Path, out_dir: pathlib.Path) -> None:
    """Copy R package metadata, R code, docs, tests, C glue, Makevars, and Rust entrypoints."""
    out_dir.mkdir(parents=True, exist_ok=True)

    for rel_file in (
        "DESCRIPTION",
        "NAMESPACE",
        ".Rbuildignore",
        "src/entrypoint.c",
        "src/numenomics_interrupt_trampoline.c",
        "src/Makevars",
        "src/Makevars.win",
    ):
        src = r_src_root / rel_file
        if not src.is_file():
            raise RuntimeError(f"Expected R package file missing: {src}")
        dst = out_dir / rel_file
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    def _ignore_junk(_directory: str, names: list[str]) -> set[str]:
        return {n for n in names if n in {".DS_Store", "__pycache__", ".Rhistory", ".RData"}}

    for rel_dir in ("R", "man", "tests", "src/rust/src"):
        src = r_src_root / rel_dir
        if src.is_dir():
            shutil.copytree(src, out_dir / rel_dir, ignore=_ignore_junk)


def _verify_staged_tree(
    out_dir: pathlib.Path, cargo_bin: str, generate_lock: bool, offline: bool
) -> None:
    """Generate `src/rust/Cargo.lock` and assert zero external path references."""
    manifest = out_dir / "src" / "rust" / "Cargo.toml"

    # Static check: no Cargo.toml inside staged tree may escape `<out>/src/rust/workspace/`.
    for toml_file in sorted((out_dir / "src" / "rust").rglob("Cargo.toml")):
        data = tomllib.loads(toml_file.read_text(encoding="utf-8"))
        for table in _iter_dep_tables(data, include_dev=True):
            for dep_name, spec in table.items():
                if isinstance(spec, dict) and "path" in spec:
                    resolved = (toml_file.parent / spec["path"]).resolve()
                    if not resolved.is_relative_to(out_dir.resolve()):
                        raise RuntimeError(
                            f"Staged manifest {toml_file} dependency `{dep_name}` escapes package: {resolved}"
                        )

    if not generate_lock:
        return

    env = os.environ.copy()
    lock_cmd = [cargo_bin, "generate-lockfile", "--manifest-path", str(manifest)]
    if offline:
        lock_cmd.append("--offline")
    subprocess.run(lock_cmd, check=True, env=env)

    meta_cmd = [
        cargo_bin,
        "metadata",
        "--locked",
        "--format-version",
        "1",
        "--manifest-path",
        str(manifest),
    ]
    if offline:
        meta_cmd.append("--offline")
    meta_out = subprocess.check_output(meta_cmd, text=True, env=env)
    meta = json.loads(meta_out)
    staged_root = out_dir.resolve()
    for pkg in meta["packages"]:
        if pkg.get("source") is None:
            pkg_manifest = pathlib.Path(pkg["manifest_path"]).resolve()
            if not pkg_manifest.is_relative_to(staged_root):
                raise RuntimeError(
                    f"Cargo resolved local package `{pkg['name']}` outside staged dir: {pkg_manifest}"
                )


def stage_r_package(
    repo_root: pathlib.Path,
    out_dir: pathlib.Path,
    cargo_bin: str = "cargo",
    generate_lock: bool = True,
    offline: bool = False,
) -> list[str]:
    """Stage a fresh, self-contained R package at `out_dir` and return bundled crate names."""
    repo_root = repo_root.resolve()
    out_dir = out_dir.resolve()
    r_src_root = repo_root / "bindings" / "numenomics-r"
    r_rust_manifest = r_src_root / "src" / "rust" / "Cargo.toml"
    root_cargo_toml = repo_root / "Cargo.toml"

    if out_dir.exists():
        shutil.rmtree(out_dir)

    _copy_r_package_skeleton(r_src_root, out_dir)

    crates = discover_transitive_crates(repo_root, r_rust_manifest)
    crates_root = (repo_root / "crates").resolve()
    crate_names: list[str] = []
    staged_crate_manifests: list[str] = []

    for crate_dir in crates:
        name = crate_dir.relative_to(crates_root).as_posix()
        crate_names.append(name)
        dest_dir = out_dir / "src" / "rust" / "workspace" / "crates" / name
        _copy_crate_library(crate_dir, dest_dir)
        staged_crate_manifests.append((dest_dir / "Cargo.toml").read_text(encoding="utf-8"))

    rewritten_manifest = _rewrite_r_rust_manifest(
        r_rust_manifest, root_cargo_toml, crate_names, staged_crate_manifests
    )
    (out_dir / "src" / "rust" / "Cargo.toml").write_text(rewritten_manifest, encoding="utf-8")

    _verify_staged_tree(out_dir, cargo_bin=cargo_bin, generate_lock=generate_lock, offline=offline)
    return crate_names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage a self-contained numenomics R package for R CMD build / R-universe."
    )
    parser.add_argument(
        "--out",
        required=True,
        type=pathlib.Path,
        help="Destination directory for the staged self-contained R package (replaced if exists).",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to the Numenomics repository root.",
    )
    parser.add_argument(
        "--cargo",
        default=os.environ.get("CARGO", "cargo"),
        help="Cargo executable to invoke for lockfile generation and metadata verification.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Pass --offline to cargo generate-lockfile / cargo metadata.",
    )
    parser.add_argument(
        "--skip-lock",
        action="store_true",
        help="Skip generating src/rust/Cargo.lock (not recommended for release builds).",
    )

    args = parser.parse_args(argv)
    crates = stage_r_package(
        repo_root=args.repo_root,
        out_dir=args.out,
        cargo_bin=args.cargo,
        generate_lock=not args.skip_lock,
        offline=args.offline,
    )
    print(f"Staged self-contained R package at {args.out.resolve()}")
    print(f"Bundled {len(crates)} workspace crates: {', '.join(crates)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
