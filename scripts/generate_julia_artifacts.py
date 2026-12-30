#!/usr/bin/env python3
"""Deterministic Julia `Pkg.Artifacts` tarball packager and `Artifacts.toml` generator.

Zero external dependencies (Python 3.11+ stdlib only).

Subcommands:
  package   Bundle `libnumenomics_ffi.{so,dylib,dll}` + `LICENSE` into a reproducible
            POSIX `.tar.gz` archive with normalized metadata and permissions.
  generate  Compute exact SHA-256 and Git tree SHA-1 (`git-tree-sha1`) digests for
            per-platform `numenomics-ffi-<VERSION_TAG>-<TARGET>.tar.gz` tarballs and
            emit a valid `bindings/julia/Artifacts.toml`.

Self-test:
  python3 scripts/generate_julia_artifacts.py --check
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from typing import Any

ARTIFACT_NAME = "numenomics_ffi"
DEFAULT_REPO = "Numenomics/numenomics"

# Canonical Rust target triple -> Julia Base.BinaryPlatforms.Platform table fields.
TARGET_PLATFORMS: dict[str, dict[str, str]] = {
    "x86_64-unknown-linux-gnu": {"arch": "x86_64", "libc": "glibc", "os": "linux"},
    "aarch64-unknown-linux-gnu": {"arch": "aarch64", "libc": "glibc", "os": "linux"},
    "x86_64-unknown-linux-musl": {"arch": "x86_64", "libc": "musl", "os": "linux"},
    "aarch64-unknown-linux-musl": {"arch": "aarch64", "libc": "musl", "os": "linux"},
    "aarch64-apple-darwin": {"arch": "aarch64", "os": "macos"},
    "x86_64-apple-darwin": {"arch": "x86_64", "os": "macos"},
    "x86_64-pc-windows-msvc": {"arch": "x86_64", "os": "windows"},
}

TARGET_ORDER = tuple(TARGET_PLATFORMS.keys())


def sha256_file(path: pathlib.Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(data: bytes) -> bytes:
    """Return raw 20-byte Git blob SHA-1 digest."""
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).digest()


def _has_windows_drive_prefix(path: str) -> bool:
    return len(path) >= 2 and path[0].isalpha() and path[1] == ":"


def _normalize_tar_path(name: str) -> list[str]:
    """Validate and normalize a relative tar member path into components.

    Rejects NUL bytes, absolute paths (leading `/` or `\\`), Windows drive
    prefixes (`C:...`), and any `..` traversal component.
    """
    if "\x00" in name:
        raise ValueError(f"Tarball member path contains NUL byte: {name!r}")
    if name.startswith(("/", "\\")):
        raise ValueError(f"Absolute tarball member path is not allowed: {name!r}")
    if _has_windows_drive_prefix(name):
        raise ValueError(f"Drive-qualified tarball member path is not allowed: {name!r}")

    cleaned = name.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned == ".":
        return []
    if cleaned.startswith("/"):
        raise ValueError(f"Absolute tarball member path is not allowed: {name!r}")
    if _has_windows_drive_prefix(cleaned):
        raise ValueError(f"Drive-qualified tarball member path is not allowed: {name!r}")

    parts = [p for p in cleaned.split("/") if p and p != "."]
    for part in parts:
        if part == ".." or _has_windows_drive_prefix(part):
            raise ValueError(f"Tarball member escapes archive root: {name!r}")
    return parts


MAX_SYMLINK_HOPS = 40


def _validate_symlink_syntax(member_parts: tuple[str, ...] | list[str], linkname: str) -> None:
    """Validate basic safety properties of a tar symlink target string."""
    if not linkname or "\x00" in linkname:
        raise ValueError(
            f"Symlink {'/'.join(member_parts)!r} has invalid target {linkname!r}"
        )
    if linkname.startswith(("/", "\\")):
        raise ValueError(
            f"Symlink {'/'.join(member_parts)!r} has absolute target {linkname!r}"
        )
    if _has_windows_drive_prefix(linkname):
        raise ValueError(
            f"Symlink {'/'.join(member_parts)!r} has drive-qualified target {linkname!r}"
        )
    for part in linkname.replace("\\", "/").split("/"):
        if _has_windows_drive_prefix(part):
            raise ValueError(
                f"Symlink {'/'.join(member_parts)!r} has drive-qualified target {linkname!r}"
            )


def _validate_archive_symlinks(
    symlinks: dict[tuple[str, ...], str],
    all_members: list[tuple[str, ...]],
) -> None:
    """Iteratively resolve all archive symlinks (and member parent paths) within the archive root.

    Rejects chained symlink escapes (e.g. `alias -> .` followed by `link -> alias/../outside`),
    symlink cycles, excessive indirection (`> MAX_SYMLINK_HOPS`), and members traversing through
    symlinked parent directories that escape the archive root.
    """

    def _resolve(origin: tuple[str, ...], start_dir: list[str], linkname: str) -> None:
        _validate_symlink_syntax(origin, linkname)
        resolved: list[str] = []
        pending: list[str] = list(start_dir) + [
            p for p in linkname.replace("\\", "/").split("/") if p and p != "."
        ]
        hops = 0
        seen_states: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

        while pending:
            state = (tuple(resolved), tuple(pending))
            if state in seen_states:
                raise ValueError(
                    f"Symlink cycle detected while resolving {'/'.join(origin)!r} -> {linkname!r}"
                )
            seen_states.add(state)

            part = pending.pop(0)
            if not part or part == ".":
                continue
            if _has_windows_drive_prefix(part):
                raise ValueError(
                    f"Symlink {'/'.join(origin)!r} target {linkname!r} has drive-qualified component"
                )
            if part == "..":
                if not resolved:
                    raise ValueError(
                        f"Symlink {'/'.join(origin)!r} target {linkname!r} escapes archive root"
                    )
                resolved.pop()
                continue

            resolved.append(part)
            cur = tuple(resolved)
            if cur in symlinks:
                hops += 1
                if hops > MAX_SYMLINK_HOPS:
                    raise ValueError(
                        f"Symlink chain/cycle exceeded {MAX_SYMLINK_HOPS} hops for {'/'.join(origin)!r}"
                    )
                target = symlinks[cur]
                _validate_symlink_syntax(cur, target)
                resolved.pop()
                target_parts = [p for p in target.replace("\\", "/").split("/") if p and p != "."]
                pending = target_parts + pending

    for member_parts, linkname in symlinks.items():
        _resolve(member_parts, list(member_parts[:-1]), linkname)

    for member_parts in all_members:
        for i in range(1, len(member_parts)):
            if member_parts[:i] in symlinks:
                raise ValueError(
                    f"Tarball member {'/'.join(member_parts)!r} traverses symlink {'/'.join(member_parts[:i])!r}"
                )


def _validate_lib_name(lib_name: str) -> str:
    """Validate that `lib_name` is a plain non-empty basename (no separators, traversal, or LICENSE)."""
    if (
        not lib_name
        or lib_name in {".", ".."}
        or "/" in lib_name
        or "\\" in lib_name
        or "\x00" in lib_name
        or ".." in lib_name
        or _has_windows_drive_prefix(lib_name)
    ):
        raise ValueError(f"Invalid --lib-name (must be a plain basename): {lib_name!r}")
    if lib_name == "LICENSE":
        raise ValueError("Invalid --lib-name: cannot be 'LICENSE'")
    return lib_name


def _hash_git_tree(tree: dict[str, Any]) -> bytes:
    """Recursively compute raw 20-byte Git tree SHA-1 matching `git write-tree`."""
    entries: list[tuple[bytes, bytes, bytes, bytes]] = []
    for name, value in tree.items():
        name_bytes = name.encode("utf-8")
        if isinstance(value, dict):
            if not value:
                # Git trees and Julia's Tar.tree_hash omit empty directories.
                continue
            sub_digest = _hash_git_tree(value)
            # Git sorts directories as if suffixed with `/` (`base_name_compare`).
            entries.append((name_bytes + b"/", b"40000", name_bytes, sub_digest))
        else:
            mode_str, blob_digest = value
            entries.append((name_bytes, mode_str.encode("ascii"), name_bytes, blob_digest))

    entries.sort(key=lambda item: item[0])
    payload = b"".join(
        mode + b" " + name_bytes + b"\x00" + digest for _, mode, name_bytes, digest in entries
    )
    header = f"tree {len(payload)}\0".encode("ascii")
    return hashlib.sha1(header + payload).digest()


def git_tree_sha1_from_tarball(tarball_path: pathlib.Path) -> str:
    """Compute exact 40-char hex `git-tree-sha1` of an unpacked tarball.

    Follows Git tree object semantics (identical to `git write-tree` and Julia's
    `Tar.tree_hash`):
      - Regular files: `100755` if owner-executable (`mode & 0o100`), else `100644`.
      - Symlinks: `120000` with blob content equal to UTF-8 link target bytes.
      - Directories: `40000`, sorted with trailing `/` per Git's `base_name_compare`.
    """
    root: dict[str, Any] = {}
    recorded_files: dict[tuple[str, ...], tuple[str, bytes]] = {}
    symlinks: dict[tuple[str, ...], str] = {}
    all_members: list[tuple[str, ...]] = []

    def _insert(parts: list[str], leaf: tuple[str, bytes]) -> None:
        node = root
        for part in parts[:-1]:
            child = node.get(part)
            if child is None:
                child = {}
                node[part] = child
            elif not isinstance(child, dict):
                raise ValueError(f"Path conflict in tarball at {'/'.join(parts)!r}")
            node = child
        node[parts[-1]] = leaf
        recorded_files[tuple(parts)] = leaf

    with tarfile.open(tarball_path, "r:*") as tf:
        for member in tf.getmembers():
            parts = _normalize_tar_path(member.name)
            if not parts:
                continue
            all_members.append(tuple(parts))
            if member.isdir():
                continue
            if member.issym():
                _validate_symlink_syntax(parts, member.linkname)
                symlinks[tuple(parts)] = member.linkname
                digest = git_blob_sha1(member.linkname.encode("utf-8"))
                _insert(parts, ("120000", digest))
            elif member.islnk():
                target_parts = tuple(_normalize_tar_path(member.linkname))
                if target_parts not in recorded_files:
                    raise ValueError(
                        f"Hardlink {member.name!r} targets unknown member {member.linkname!r}"
                    )
                _insert(parts, recorded_files[target_parts])
            elif member.isfile():
                extracted = tf.extractfile(member)
                if extracted is None:
                    raise ValueError(f"Could not read regular file member {member.name!r}")
                data = extracted.read()
                mode_str = "100755" if (member.mode & 0o100) else "100644"
                _insert(parts, (mode_str, git_blob_sha1(data)))
            else:
                raise ValueError(
                    f"Unsupported tar member type for {member.name!r}: {member.type!r}"
                )

    if symlinks:
        _validate_archive_symlinks(symlinks, all_members)

    return _hash_git_tree(root).hex()


def package_ffi_tarball(
    lib_path: pathlib.Path,
    license_path: pathlib.Path,
    output_path: pathlib.Path,
    lib_name: str | None = None,
) -> pathlib.Path:
    """Create a deterministic POSIX `.tar.gz` containing `<lib_name>` and `LICENSE` at root."""
    if not lib_path.is_file():
        raise FileNotFoundError(f"Shared library not found: {lib_path}")
    if not license_path.is_file():
        raise FileNotFoundError(f"LICENSE file not found: {license_path}")

    dest_lib_name = _validate_lib_name(lib_path.name if lib_name is None else lib_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    members = sorted(
        [
            ("LICENSE", license_path.read_bytes(), 0o644),
            (dest_lib_name, lib_path.read_bytes(), 0o755),
        ],
        key=lambda item: item[0],
    )

    with output_path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(fileobj=gz_fh, mode="w", format=tarfile.USTAR_FORMAT) as tf:
                for arcname, payload, mode in members:
                    info = tarfile.TarInfo(name=arcname)
                    info.size = len(payload)
                    info.mode = mode
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    tf.addfile(info, io.BytesIO(payload))

    return output_path


def parse_tarball_target(tarball_path: pathlib.Path, version_tag: str) -> str:
    """Extract and validate the Rust target triple from a tarball filename."""
    prefix = f"numenomics-ffi-{version_tag}-"
    suffix = ".tar.gz"
    name = tarball_path.name
    if not (name.startswith(prefix) and name.endswith(suffix)):
        raise ValueError(
            f"Tarball filename {name!r} does not match `{prefix}<TARGET>{suffix}`"
        )
    target = name[len(prefix) : -len(suffix)]
    if target not in TARGET_PLATFORMS:
        raise ValueError(
            f"Unsupported target triple {target!r}; known targets: {sorted(TARGET_PLATFORMS)}"
        )
    return target


def discover_tarballs(tarballs_dir: pathlib.Path, version_tag: str) -> list[tuple[str, pathlib.Path]]:
    """Discover matching `numenomics-ffi-<VERSION_TAG>-<TARGET>.tar.gz` files in a directory."""
    found: dict[str, pathlib.Path] = {}
    prefix = f"numenomics-ffi-{version_tag}-"
    for path in sorted(tarballs_dir.glob(f"{prefix}*.tar.gz")):
        target = parse_tarball_target(path, version_tag)
        found[target] = path
    return _sort_target_pairs(found)


def _sort_target_pairs(mapping: dict[str, pathlib.Path]) -> list[tuple[str, pathlib.Path]]:
    order_index = {target: idx for idx, target in enumerate(TARGET_ORDER)}
    return sorted(
        mapping.items(),
        key=lambda item: (order_index.get(item[0], len(TARGET_ORDER)), item[0]),
    )


def _toml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def generate_artifacts_toml(
    tarballs: list[tuple[str, pathlib.Path]],
    version_tag: str,
    *,
    base_url: str | None = None,
    repo: str = DEFAULT_REPO,
    artifact_name: str = ARTIFACT_NAME,
) -> str:
    """Render deterministic `Artifacts.toml` content for the provided platform tarballs."""
    if not tarballs:
        raise ValueError("At least one platform tarball is required to generate Artifacts.toml")

    resolved_base_url = (
        base_url.rstrip("/")
        if base_url is not None
        else f"https://github.com/{repo}/releases/download/{version_tag}"
    )

    blocks: list[str] = [
        f"# Generated by scripts/generate_julia_artifacts.py for {version_tag}\n"
    ]
    for target, tarball_path in tarballs:
        platform = TARGET_PLATFORMS[target]
        tree_sha1 = git_tree_sha1_from_tarball(tarball_path)
        archive_sha256 = sha256_file(tarball_path)
        url = f"{resolved_base_url}/{tarball_path.name}"

        lines = [f"[[{artifact_name}]]"]
        entry_fields: dict[str, str] = {**platform, "git-tree-sha1": tree_sha1}
        for key in sorted(entry_fields):
            lines.append(f"{key} = {_toml_quote(entry_fields[key])}")
        lines.append("")
        lines.append(f"    [[{artifact_name}.download]]")
        lines.append(f"    sha256 = {_toml_quote(archive_sha256)}")
        lines.append(f"    url = {_toml_quote(url)}")
        blocks.append("\n".join(lines) + "\n")

    rendered = "\n".join(blocks)
    # Self-validate with stdlib tomllib before returning.
    parsed = tomllib.loads(rendered)
    if artifact_name not in parsed or len(parsed[artifact_name]) != len(tarballs):
        raise RuntimeError("Generated Artifacts.toml failed structural TOML validation")
    return rendered


def run_self_check() -> int:
    """Verify `git_tree_sha1_from_tarball` matches `git write-tree` bit-identically."""
    with tempfile.TemporaryDirectory(prefix="numenomics-julia-artifacts-check-") as tmp:
        tmp_path = pathlib.Path(tmp)

        # Case 1: Flat FFI tarball via `package_ffi_tarball` (0644 LICENSE + 0755 shared lib)
        fake_lib = tmp_path / "libnumenomics_ffi.so"
        fake_lib.write_bytes(b"\x7fELF-numenomics-test-binary-payload\n")
        fake_license = tmp_path / "LICENSE"
        fake_license.write_text("Apache-2.0 License\n", encoding="utf-8")

        flat_tar = tmp_path / "numenomics-ffi-v0.9.0-x86_64-unknown-linux-gnu.tar.gz"
        package_ffi_tarball(fake_lib, fake_license, flat_tar)
        computed_flat = git_tree_sha1_from_tarball(flat_tar)
        git_flat = _git_write_tree_from_tarball(flat_tar, tmp_path / "repo_flat")
        if computed_flat != git_flat:
            raise AssertionError(
                f"Flat tarball git-tree-sha1 mismatch: computed={computed_flat} != git={git_flat}"
            )

        # Case 2: Nested tree testing executable bits, Git directory sort order (`foo-bar` vs `foo/`),
        # and symlinks (`120000`).
        nested_tar = tmp_path / "nested.tar.gz"
        with tarfile.open(nested_tar, "w:gz", format=tarfile.PAX_FORMAT) as tf:
            for name, content, mode in [
                ("foo-bar", b"dash sorts before slash\n", 0o644),
                ("foo/run.sh", b"#!/bin/sh\necho ok\n", 0o755),
                ("foo/data.txt", b"hello\n", 0o644),
                ("LICENSE", b"Apache-2.0\n", 0o644),
            ]:
                info = tarfile.TarInfo(name=name)
                info.size = len(content)
                info.mode = mode
                tf.addfile(info, io.BytesIO(content))
            sym = tarfile.TarInfo(name="foo/latest")
            sym.type = tarfile.SYMTYPE
            sym.linkname = "run.sh"
            tf.addfile(sym)

        computed_nested = git_tree_sha1_from_tarball(nested_tar)
        git_nested = _git_write_tree_from_tarball(nested_tar, tmp_path / "repo_nested")
        if computed_nested != git_nested:
            raise AssertionError(
                f"Nested tarball git-tree-sha1 mismatch: computed={computed_nested} != git={git_nested}"
            )

        # Case 3: End-to-end Artifacts.toml generation & validation
        rendered = generate_artifacts_toml(
            [("x86_64-unknown-linux-gnu", flat_tar)],
            version_tag="v0.9.0",
        )
        parsed = tomllib.loads(rendered)
        entry = parsed[ARTIFACT_NAME][0]
        assert entry["arch"] == "x86_64"
        assert entry["os"] == "linux"
        assert entry["libc"] == "glibc"
        assert entry["git-tree-sha1"] == git_flat
        assert entry["download"][0]["sha256"] == sha256_file(flat_tar)
        assert entry["download"][0]["url"].endswith(
            "/releases/download/v0.9.0/numenomics-ffi-v0.9.0-x86_64-unknown-linux-gnu.tar.gz"
        )

    print(
        f"OK: git-tree-sha1 matches `git write-tree` identically "
        f"(flat={computed_flat}, nested={computed_nested})"
    )
    return 0


def _git_write_tree_from_tarball(tarball_path: pathlib.Path, workdir: pathlib.Path) -> str:
    """Unpack `tarball_path` into a scratch Git repository and return `git write-tree`."""
    workdir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball_path, "r:*") as tf:
        tf.extractall(workdir, filter="tar")
    env = {
        **os.environ,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }
    subprocess.run(
        ["git", "init", "--quiet"],
        cwd=workdir,
        env=env,
        check=True,
    )
    subprocess.run(
        ["git", "add", "--all"],
        cwd=workdir,
        env=env,
        check=True,
    )
    out = subprocess.check_output(
        ["git", "write-tree"],
        cwd=workdir,
        env=env,
        text=True,
    )
    return out.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package Julia Artifacts FFI tarballs and generate bindings/julia/Artifacts.toml."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run self-test verifying git-tree-sha1 matches `git write-tree` identically.",
    )
    subparsers = parser.add_subparsers(dest="command")

    pkg_parser = subparsers.add_parser(
        "package",
        help="Package libnumenomics_ffi + LICENSE into a deterministic .tar.gz artifact.",
    )
    pkg_parser.add_argument("--lib", required=True, type=pathlib.Path, help="Path to shared library.")
    pkg_parser.add_argument("--license", required=True, type=pathlib.Path, help="Path to LICENSE.")
    pkg_parser.add_argument("--output", required=True, type=pathlib.Path, help="Output .tar.gz path.")
    pkg_parser.add_argument(
        "--lib-name",
        default=None,
        help="Optional filename to store the library under inside the tarball (defaults to basename).",
    )

    gen_parser = subparsers.add_parser(
        "generate",
        help="Generate bindings/julia/Artifacts.toml from per-platform FFI tarballs.",
    )
    gen_parser.add_argument(
        "--version-tag",
        required=True,
        help="Release tag (e.g. v0.9.1) used in tarball filenames and download URLs.",
    )
    gen_parser.add_argument(
        "--tarballs-dir",
        type=pathlib.Path,
        default=None,
        help="Directory containing `numenomics-ffi-<VERSION_TAG>-<TARGET>.tar.gz` archives.",
    )
    gen_parser.add_argument(
        "--tarball",
        action="append",
        type=pathlib.Path,
        default=[],
        help="Explicit tarball path (may be passed multiple times).",
    )
    gen_parser.add_argument(
        "--output",
        required=True,
        type=pathlib.Path,
        help="Destination path for generated Artifacts.toml.",
    )
    gen_parser.add_argument(
        "--base-url",
        default=None,
        help="Override download base URL (defaults to GitHub Releases URL for --repo and --version-tag).",
    )
    gen_parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"GitHub repository slug (default: {DEFAULT_REPO}).",
    )

    args = parser.parse_args(argv)

    if args.check:
        return run_self_check()

    if args.command == "package":
        out = package_ffi_tarball(
            lib_path=args.lib,
            license_path=args.license,
            output_path=args.output,
            lib_name=args.lib_name,
        )
        print(
            f"Packaged {out} (sha256={sha256_file(out)}, "
            f"git-tree-sha1={git_tree_sha1_from_tarball(out)})"
        )
        return 0

    if args.command == "generate":
        mapping: dict[str, pathlib.Path] = {}
        if args.tarballs_dir is not None:
            for target, path in discover_tarballs(args.tarballs_dir, args.version_tag):
                mapping[target] = path
        for tb in args.tarball:
            target = parse_tarball_target(tb, args.version_tag)
            mapping[target] = tb

        pairs = _sort_target_pairs(mapping)
        rendered = generate_artifacts_toml(
            pairs,
            version_tag=args.version_tag,
            base_url=args.base_url,
            repo=args.repo,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote {args.output} with {len(pairs)} platform(s): {', '.join(t for t, _ in pairs)}")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
