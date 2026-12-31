#!/usr/bin/env python3
"""Audit, dry-run, and idempotently publish Numenomics workspace crates to crates.io.

Computes the exact topological dependency order (including `dev-dependencies`)
from the workspace `Cargo.toml` manifests, checks crates.io metadata completeness,
and supports:
  - `--list`: print topological publish order and audit crates.io metadata.
  - `--dry-run`: audit metadata and run `cargo publish --workspace --dry-run --locked`.
  - `--publish`: idempotently publish each publishable crate in strict topological
    order, skipping versions already live on the crates.io sparse index and waiting
    for index visibility before publishing downstream dependents.

Usage:
  python3 scripts/publish_crates.py --list
  python3 scripts/publish_crates.py --dry-run [--allow-dirty]
  CARGO_REGISTRY_TOKEN=... python3 scripts/publish_crates.py --publish
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict

try:
    import tomllib
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit("Python 3.11+ (with stdlib `tomllib`) is required.") from exc


REQUIRED_CRATE_FIELDS = (
    "description",
    "license",
    "repository",
    "homepage",
    "documentation",
    "readme",
    "keywords",
    "categories",
)

USER_AGENT = (
    "numenomics-release-publisher/0.10 (https://github.com/Numenomics/numenomics)"
)


def _sparse_index_url(crate_name: str) -> str:
    lower = crate_name.lower()
    if len(lower) == 1:
        prefix = "1"
    elif len(lower) == 2:
        prefix = "2"
    elif len(lower) == 3:
        prefix = f"3/{lower[0]}"
    else:
        prefix = f"{lower[:2]}/{lower[2:4]}"
    return f"https://index.crates.io/{prefix}/{lower}"


def is_published_on_crates_io(crate_name: str, version: str) -> bool:
    """Return True if `crate_name@version` is already visible in the crates.io sparse index."""
    url = _sparse_index_url(crate_name)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        entry = json.loads(line)
        if entry.get("vers") == version:
            return True
    return False


def wait_for_sparse_index(
    crate_name: str, version: str, timeout_secs: int = 180
) -> None:
    """Poll the crates.io sparse index until `crate_name@version` is visible."""
    deadline = time.monotonic() + timeout_secs
    delay = 3.0
    while time.monotonic() < deadline:
        try:
            if is_published_on_crates_io(crate_name, version):
                return
        except urllib.error.URLError as exc:
            print(
                f"  (transient index check error for {crate_name}: {exc})",
                file=sys.stderr,
            )
        time.sleep(delay)
        delay = min(delay * 1.5, 15.0)
    raise TimeoutError(
        f"Timed out after {timeout_secs}s waiting for {crate_name}@{version} on index.crates.io"
    )


def load_publishable_graph(
    root: pathlib.Path,
) -> tuple[list[tuple[str, str, pathlib.Path]], list[str]]:
    """Return `(topologically_sorted_crates, errors)` for all publishable workspace crates.

    Each entry is `(crate_name, version, manifest_path)`.
    """
    ws_data = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    ws_pkg = ws_data.get("workspace", {}).get("package", {})
    ws_version = ws_pkg.get("version")
    members = ws_data.get("workspace", {}).get("members", [])

    errors: list[str] = []
    publishable: dict[str, tuple[str, pathlib.Path, dict]] = {}

    for rel in members:
        manifest = root / rel / "Cargo.toml"
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        pkg = data.get("package", {})
        name = pkg.get("name")
        if not name:
            errors.append(f"{rel}/Cargo.toml: missing [package].name")
            continue
        if pkg.get("publish", True) is False:
            continue

        ver_field = pkg.get("version")
        if isinstance(ver_field, dict) and ver_field.get("workspace") is True:
            version = ws_version
        else:
            version = ver_field
        if not isinstance(version, str) or not version:
            errors.append(f"{name}: could not determine package version")
            continue

        for field in REQUIRED_CRATE_FIELDS:
            val = pkg.get(field)
            if isinstance(val, dict) and val.get("workspace") is True:
                resolved = ws_pkg.get(field)
            else:
                resolved = val
            if not resolved:
                errors.append(f"{name}: missing crates.io metadata `{field}`")

        # Verify readme file actually exists on disk.
        readme_val = pkg.get("readme")
        if isinstance(readme_val, dict) and readme_val.get("workspace") is True:
            readme_path = root / str(ws_pkg.get("readme", ""))
        elif isinstance(readme_val, str):
            readme_path = manifest.parent / readme_val
        else:
            readme_path = None
        if readme_path is not None and not readme_path.is_file():
            errors.append(f"{name}: readme file not found at {readme_path}")

        publishable[name] = (version, manifest, data)

    # Build dependency graph (normal + build + dev) among publishable crates.
    deps: dict[str, set[str]] = defaultdict(set)
    rdeps: dict[str, set[str]] = defaultdict(set)

    for name, (version, manifest, data) in publishable.items():
        for sec in ("dependencies", "build-dependencies", "dev-dependencies"):
            table = data.get(sec, {})
            if not isinstance(table, dict):
                continue
            for dep_name, spec in table.items():
                if not isinstance(spec, dict) or "path" not in spec:
                    continue
                if dep_name not in publishable:
                    errors.append(
                        f"{name} ({sec}): depends on non-publishable local crate `{dep_name}`"
                    )
                    continue
                if "version" not in spec:
                    errors.append(
                        f"{name} ({sec}): path dependency `{dep_name}` is missing explicit `version`"
                    )
                elif spec["version"] != version:
                    errors.append(
                        f"{name} ({sec}): dependency `{dep_name}` version `{spec['version']}` "
                        f"does not match crate version `{version}`"
                    )
                deps[name].add(dep_name)
                rdeps[dep_name].add(name)

    # Deterministic Kahn topological sort.
    indeg = {n: len(deps[n]) for n in publishable}
    ready = sorted(n for n, deg in indeg.items() if deg == 0)
    ordered: list[tuple[str, str, pathlib.Path]] = []

    while ready:
        cur = ready.pop(0)
        ver, manifest, _ = publishable[cur]
        ordered.append((cur, ver, manifest))
        for nxt in sorted(rdeps[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort()

    if len(ordered) != len(publishable):
        remaining = sorted(set(publishable) - {n for n, _, _ in ordered})
        errors.append(f"Cyclic dependency among publishable crates: {remaining}")

    return ordered, errors


def run_dry_run(root: pathlib.Path, cargo_bin: str, allow_dirty: bool) -> int:
    ordered, errors = load_publishable_graph(root)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(f"Verified metadata & DAG for {len(ordered)} publishable crates.")
    cmd = [cargo_bin, "publish", "--workspace", "--dry-run", "--locked"]
    if allow_dirty:
        cmd.append("--allow-dirty")
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(root), check=True)
    return 0


def run_publish(
    root: pathlib.Path,
    cargo_bin: str,
    allow_dirty: bool,
    index_wait_secs: int,
) -> int:
    ordered, errors = load_publishable_graph(root)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    published_count = 0
    skipped_count = 0

    for idx, (name, version, _manifest) in enumerate(ordered, 1):
        prefix = f"[{idx:2d}/{len(ordered)}]"
        if is_published_on_crates_io(name, version):
            print(f"{prefix} SKIP    {name}@{version} (already published on crates.io)")
            skipped_count += 1
            continue

        cmd = [cargo_bin, "publish", "--locked", "-p", name]
        if allow_dirty:
            cmd.append("--allow-dirty")
        print(f"{prefix} PUBLISH {name}@{version} ...")
        subprocess.run(cmd, cwd=str(root), check=True)
        published_count += 1

        # Ensure sparse index reflects this crate before publishing downstream dependents.
        if idx < len(ordered):
            print(f"{prefix} WAIT    {name}@{version} on index.crates.io ...")
            wait_for_sparse_index(name, version, timeout_secs=index_wait_secs)

    print(
        f"\nDone: published {published_count} crate(s), skipped {skipped_count} already-published crate(s)."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit, dry-run, and idempotently publish Numenomics crates to crates.io."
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
        help="Cargo executable to invoke.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Pass --allow-dirty to cargo publish (useful for local verification).",
    )
    parser.add_argument(
        "--index-wait-secs",
        type=int,
        default=180,
        help="Max seconds to wait for each newly published crate to appear in index.crates.io.",
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--list",
        action="store_true",
        help="Audit metadata and print topological publish order.",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit metadata and run `cargo publish --workspace --dry-run --locked`.",
    )
    mode.add_argument(
        "--publish",
        action="store_true",
        help="Idempotently publish all publishable workspace crates in topological order.",
    )

    args = parser.parse_args(argv)
    root = args.repo_root.resolve()

    if args.list:
        ordered, errors = load_publishable_graph(root)
        for idx, (name, version, manifest) in enumerate(ordered, 1):
            rel = manifest.parent.relative_to(root).as_posix()
            print(f"  {idx:2d}. {name:24s} {version:10s} ({rel})")
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(
            f"OK: {len(ordered)} publishable crates verified with complete crates.io metadata."
        )
        return 0

    if args.dry_run:
        return run_dry_run(root, cargo_bin=args.cargo, allow_dirty=args.allow_dirty)

    return run_publish(
        root,
        cargo_bin=args.cargo,
        allow_dirty=args.allow_dirty,
        index_wait_secs=args.index_wait_secs,
    )


if __name__ == "__main__":
    raise SystemExit(main())
