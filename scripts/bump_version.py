#!/usr/bin/env python3
"""Check and update the unified Numenomics ecosystem version across all manifests.

Managed manifests:
  - Cargo.toml                                ([workspace.package].version)
  - crates/*/Cargo.toml                       (internal `numenomics-*` path dependency versions)
  - bindings/julia/Project.toml               (top-level `version`)
  - bindings/numenomics-py/pyproject.toml     ([project].version)
  - bindings/numenomics-py/Cargo.toml         ([package].version)
  - bindings/numenomics-r/DESCRIPTION         (Version:)
  - bindings/numenomics-r/src/rust/Cargo.toml ([package].version)
  - bindings/numenomics-wasm/Cargo.toml       (must inherit workspace version or match)

Usage:
  python3 scripts/bump_version.py --check
  python3 scripts/bump_version.py --check --expect 0.10.0
  python3 scripts/bump_version.py --check --expect-tag v0.10.0
  python3 scripts/bump_version.py bump 0.10.0
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)

INTERNAL_DEP_VERSION_RE = re.compile(
    r'^(\s*numenomics-[a-z0-9-]+\s*=\s*\{[^}\n]*\bversion\s*=\s*")([^"]+)("[^}\n]*\bpath\s*=\s*"\.\./[^"]+"[^}\n]*\}.*)$'
)


def _find_section_version(text: str, section_header: str) -> tuple[int, int, str]:
    """Return (start, end, version_value) for `version = "..."` inside a TOML section."""
    lines = text.splitlines(keepends=True)
    in_section = False
    offset = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and not stripped.startswith("[["):
            in_section = stripped == section_header
        elif in_section:
            m = re.match(r'^(\s*version\s*=\s*")([^"]+)(".*)$', line)
            if m:
                val_start = offset + len(m.group(1))
                val_end = val_start + len(m.group(2))
                return val_start, val_end, m.group(2)
            ws = re.match(r"^\s*version\.workspace\s*=\s*true\s*(?:#.*)?$", line)
            if ws:
                return -1, -1, "<workspace>"
        offset += len(line)
    raise ValueError(f"Could not find `version` in section {section_header}")


def _find_top_level_version(text: str) -> tuple[int, int, str]:
    """Return (start, end, version_value) for a top-level `version = "..."` (e.g. Julia Project.toml)."""
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("["):
            break
        m = re.match(r'^(\s*version\s*=\s*")([^"]+)(".*)$', line)
        if m:
            val_start = offset + len(m.group(1))
            val_end = val_start + len(m.group(2))
            return val_start, val_end, m.group(2)
        offset += len(line)
    raise ValueError("Could not find top-level `version` field")


def _find_description_version(text: str) -> tuple[int, int, str]:
    """Return (start, end, version_value) for `Version: ...` in an R DESCRIPTION file."""
    offset = 0
    for line in text.splitlines(keepends=True):
        m = re.match(r"^(Version:\s*)(\S+)(\s*)$", line)
        if m:
            val_start = offset + len(m.group(1))
            val_end = val_start + len(m.group(2))
            return val_start, val_end, m.group(2)
        offset += len(line)
    raise ValueError("Could not find `Version:` field in DESCRIPTION")


def _read_internal_dep_versions(root: pathlib.Path) -> list[tuple[str, str]]:
    """Return `(rel_path, version)` entries for all versioned internal path deps in `crates/*/Cargo.toml`."""
    found: list[tuple[str, str]] = []
    crates_dir = root / "crates"
    if not crates_dir.is_dir():
        return found
    for manifest in sorted(crates_dir.glob("*/Cargo.toml")):
        rel = manifest.relative_to(root).as_posix()
        for line in manifest.read_text(encoding="utf-8").splitlines():
            m = INTERNAL_DEP_VERSION_RE.match(line)
            if m:
                found.append((rel, m.group(2)))
    return found


def read_versions(root: pathlib.Path) -> dict[str, str]:
    """Read versions from every managed manifest relative to repo root."""
    specs: list[tuple[str, str]] = [
        ("Cargo.toml", "[workspace.package]"),
        ("bindings/julia/Project.toml", "<top-level>"),
        ("bindings/numenomics-py/pyproject.toml", "[project]"),
        ("bindings/numenomics-py/Cargo.toml", "[package]"),
        ("bindings/numenomics-r/DESCRIPTION", "<description>"),
        ("bindings/numenomics-r/src/rust/Cargo.toml", "[package]"),
        ("bindings/numenomics-wasm/Cargo.toml", "[package]"),
    ]
    versions: dict[str, str] = {}
    for rel, mode in specs:
        path = root / rel
        text = path.read_text(encoding="utf-8")
        if mode == "<description>":
            _, _, ver = _find_description_version(text)
        elif mode == "<top-level>":
            _, _, ver = _find_top_level_version(text)
        else:
            _, _, ver = _find_section_version(text, mode)
        versions[rel] = ver

    workspace_ver = versions["Cargo.toml"]
    if versions["bindings/numenomics-wasm/Cargo.toml"] == "<workspace>":
        versions["bindings/numenomics-wasm/Cargo.toml"] = workspace_ver
    return versions


def check_versions(root: pathlib.Path, expected: str | None = None) -> int:
    versions = read_versions(root)
    internal_deps = _read_internal_dep_versions(root)
    unique = set(versions.values()) | {ver for _, ver in internal_deps}

    for rel, ver in versions.items():
        print(f"  {rel:45s} {ver}")
    if internal_deps:
        dep_vers = sorted({ver for _, ver in internal_deps})
        print(
            f"  {'crates/*/Cargo.toml (internal path deps)':45s} {', '.join(dep_vers)} ({len(internal_deps)} refs)"
        )

    errors: list[str] = []
    for rel, ver in versions.items():
        if not SEMVER_RE.match(ver):
            errors.append(f"{rel}: `{ver}` is not a valid SemVer version")
    for rel, ver in internal_deps:
        if not SEMVER_RE.match(ver):
            errors.append(
                f"{rel}: internal dependency `{ver}` is not a valid SemVer version"
            )

    if len(unique) != 1:
        errors.append(f"Version drift detected across manifests: {sorted(unique)}")

    if expected is not None:
        if not SEMVER_RE.match(expected):
            errors.append(f"Expected version `{expected}` is not valid SemVer")
        elif unique != {expected}:
            errors.append(
                f"Expected unified version `{expected}`, found {sorted(unique)}"
            )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    unified = next(iter(unique))
    print(f"OK: all manifests are unified at version {unified}")
    return 0


def bump_versions(root: pathlib.Path, new_version: str) -> int:
    if not SEMVER_RE.match(new_version):
        print(f"ERROR: `{new_version}` is not a valid SemVer version", file=sys.stderr)
        return 1

    specs: list[tuple[str, str]] = [
        ("Cargo.toml", "[workspace.package]"),
        ("bindings/julia/Project.toml", "<top-level>"),
        ("bindings/numenomics-py/pyproject.toml", "[project]"),
        ("bindings/numenomics-py/Cargo.toml", "[package]"),
        ("bindings/numenomics-r/DESCRIPTION", "<description>"),
        ("bindings/numenomics-r/src/rust/Cargo.toml", "[package]"),
        ("bindings/numenomics-wasm/Cargo.toml", "[package]"),
    ]

    for rel, mode in specs:
        path = root / rel
        text = path.read_text(encoding="utf-8")
        if mode == "<description>":
            start, end, old = _find_description_version(text)
        elif mode == "<top-level>":
            start, end, old = _find_top_level_version(text)
        else:
            start, end, old = _find_section_version(text, mode)

        if old == "<workspace>":
            print(f"  kept     {rel:45s} (inherits workspace {new_version})")
            continue
        if old == new_version:
            print(f"  unchanged {rel:44s} ({new_version})")
            continue

        updated = text[:start] + new_version + text[end:]
        path.write_text(updated, encoding="utf-8")
        print(f"  updated  {rel:45s} {old} -> {new_version}")

    # Update internal path dependency versions across crates/*/Cargo.toml
    crates_dir = root / "crates"
    if crates_dir.is_dir():
        for manifest in sorted(crates_dir.glob("*/Cargo.toml")):
            lines = manifest.read_text(encoding="utf-8").splitlines(keepends=True)
            changed = 0
            new_lines: list[str] = []
            for line in lines:
                m = INTERNAL_DEP_VERSION_RE.match(line.rstrip("\n"))
                if m and m.group(2) != new_version:
                    ending = "\n" if line.endswith("\n") else ""
                    new_lines.append(f"{m.group(1)}{new_version}{m.group(3)}{ending}")
                    changed += 1
                else:
                    new_lines.append(line)
            if changed:
                manifest.write_text("".join(new_lines), encoding="utf-8")
                rel = manifest.relative_to(root).as_posix()
                print(
                    f"  updated  {rel:45s} ({changed} internal dep(s) -> {new_version})"
                )

    print(
        "\nDone. Run `cargo update --workspace` (or `cargo check --workspace`) to refresh Cargo.lock."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check or bump the unified Numenomics ecosystem version."
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to the Numenomics repository root.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify all manifests share one valid SemVer version.",
    )
    parser.add_argument(
        "--expect",
        metavar="VERSION",
        help="Require the unified version to equal VERSION (implies --check).",
    )
    parser.add_argument(
        "--expect-tag",
        metavar="TAG",
        help="Require TAG to be `v<VERSION>` matching the unified version (implies --check).",
    )
    parser.add_argument(
        "--print-version",
        action="store_true",
        help="Print the unified version to stdout and exit 0 (fails if drifted).",
    )

    subparsers = parser.add_subparsers(dest="command")
    bump_parser = subparsers.add_parser(
        "bump", help="Bump all manifests to a new SemVer version."
    )
    bump_parser.add_argument("version", help="Target SemVer version (e.g. 0.8.0).")

    args = parser.parse_args(argv)
    root = args.repo_root.resolve()

    if args.command == "bump":
        return bump_versions(root, args.version)

    if args.print_version:
        versions = read_versions(root)
        internal_deps = _read_internal_dep_versions(root)
        unique = set(versions.values()) | {ver for _, ver in internal_deps}
        if len(unique) != 1:
            print(f"ERROR: Version drift detected: {sorted(unique)}", file=sys.stderr)
            return 1
        print(next(iter(unique)))
        return 0

    expected = args.expect
    if args.expect_tag is not None:
        if not args.expect_tag.startswith("v"):
            print(
                f"ERROR: Release tag `{args.expect_tag}` must start with `v` (e.g. v0.8.0)",
                file=sys.stderr,
            )
            return 1
        tag_ver = args.expect_tag[1:]
        if expected is not None and expected != tag_ver:
            print(
                f"ERROR: --expect ({expected}) disagrees with --expect-tag ({args.expect_tag})",
                file=sys.stderr,
            )
            return 1
        expected = tag_ver

    if args.check or expected is not None:
        return check_versions(root, expected=expected)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
