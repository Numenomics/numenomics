#!/usr/bin/env python3
"""Extract versioned release notes from CHANGELOG.md and render GitHub Release bodies.

Zero external dependencies (Python 3.11+ stdlib only).

Behavior:
  - For versioned `v*` tags (e.g. `v0.9.1`, `v0.10.0`, `v0.10.0-rc.1`), extracts
    the exact matching `## [<version>]` section from `CHANGELOG.md` and fails fast
    (exit code 1) if the section is missing, duplicated, or empty.
  - Appends a `**Full Changelog**: https://github.com/<repo>/compare/<prev>...<tag>`
    link against the immediately preceding `v*` SemVer tag when available, followed
    by Quick Install and Included assets sections.
  - For rolling `nightly` pre-releases, skips `CHANGELOG.md` lookup cleanly without
    requiring a changelog section.

Usage:
  python3 scripts/extract_release_notes.py --tag v0.9.1 --check
  python3 scripts/extract_release_notes.py --tag v0.9.1 --output release-notes.md
  python3 scripts/extract_release_notes.py --tag v0.9.1 --section-only
  python3 scripts/extract_release_notes.py --tag nightly --check
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import pathlib
import re
import subprocess
import sys
from collections.abc import Iterable

DEFAULT_REPO = "Numenomics/numenomics"

SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)

H2_HEADING_RE = re.compile(r"^##\s+")
LINK_REF_RE = re.compile(r"^\[[^\]]+\]:\s+\S+")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


class ReleaseNotesError(ValueError):
    """Raised when release notes cannot be extracted or validated."""


@dataclasses.dataclass(frozen=True, order=True)
class SemVerKey:
    """SemVer 2.0.0 sortable comparison key (stable > prerelease for equal X.Y.Z)."""

    major: int
    minor: int
    patch: int
    is_stable: int
    prerelease: tuple[tuple[int, int | str], ...]

    @property
    def is_prerelease(self) -> bool:
        return self.is_stable == 0


def is_nightly_tag(tag: str) -> bool:
    """Return True when `tag` refers to the rolling `nightly` pre-release."""
    return tag.strip().lower() == "nightly"


def parse_semver(version: str) -> SemVerKey | None:
    """Parse a SemVer string (without leading `v`) into a sortable `SemVerKey`."""
    match = SEMVER_RE.match(version)
    if not match:
        return None
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    pre_raw = match.group(4)
    if pre_raw is None:
        return SemVerKey(
            major=major, minor=minor, patch=patch, is_stable=1, prerelease=()
        )

    pre_parts: list[tuple[int, int | str]] = []
    for ident in pre_raw.split("."):
        if ident.isdigit():
            # SemVer 2.0.0 §11.4.1/11.4.3: numeric identifiers compare as integers
            # and always have lower precedence than non-numeric identifiers.
            pre_parts.append((0, int(ident)))
        else:
            pre_parts.append((1, ident))
    return SemVerKey(
        major=major,
        minor=minor,
        patch=patch,
        is_stable=0,
        prerelease=tuple(pre_parts),
    )


def parse_semver_tag(tag: str) -> SemVerKey | None:
    """Parse a `vX.Y.Z...` tag into a sortable `SemVerKey`, or None if non-SemVer."""
    if not tag.startswith("v"):
        return None
    return parse_semver(tag[1:])


def normalize_version_tag(tag: str) -> tuple[str, str]:
    """Validate a versioned release tag (`vX.Y.Z...`) and return `(version, tag)`."""
    cleaned = tag.strip()
    if not cleaned.startswith("v"):
        raise ReleaseNotesError(
            f"Release tag {cleaned!r} must start with 'v' (e.g. 'v0.10.0') or be 'nightly'."
        )
    version = cleaned[1:]
    if parse_semver(version) is None:
        raise ReleaseNotesError(
            f"Release tag {cleaned!r} does not contain a valid SemVer version."
        )
    return version, cleaned


def find_previous_version_tag(current_tag: str, tags: Iterable[str]) -> str | None:
    """Return the immediately preceding `v*` SemVer tag strictly lower than `current_tag`.

    For stable releases, prefers the latest prior stable `v*` tag so full-changelog
    compare links span stable-to-stable (falling back to prior prereleases only if
    no prior stable tag exists). For prereleases, compares against the latest prior
    `v*` tag of any kind.
    """
    current_key = parse_semver_tag(current_tag)
    if current_key is None:
        return None

    candidates: list[tuple[SemVerKey, str]] = []
    seen: set[str] = set()
    for raw in tags:
        tag = raw.strip()
        if not tag or tag in seen:
            continue
        seen.add(tag)
        key = parse_semver_tag(tag)
        if key is not None and key < current_key:
            candidates.append((key, tag))

    if not candidates:
        return None

    if not current_key.is_prerelease:
        stable_candidates = [item for item in candidates if not item[0].is_prerelease]
        if stable_candidates:
            return max(stable_candidates, key=lambda item: item[0])[1]

    return max(candidates, key=lambda item: item[0])[1]


def list_git_version_tags(repo_root: pathlib.Path) -> list[str]:
    """Return all `v*` tags known to the git repository at `repo_root`."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "tag", "-l", "v*"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ReleaseNotesError(
            f"Failed to list git tags in {repo_root}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def extract_changelog_section(changelog_text: str, version: str) -> str:
    """Extract the exact `## [<version>]` section body from `CHANGELOG.md`.

    Raises `ReleaseNotesError` if the section is missing, duplicated, or empty.
    """
    heading_re = re.compile(rf"^##\s+\[v?{re.escape(version)}\](?:\s|$|\(|-)")
    lines = changelog_text.splitlines()

    match_indices = [idx for idx, line in enumerate(lines) if heading_re.match(line)]
    if not match_indices:
        raise ReleaseNotesError(
            f"CHANGELOG.md is missing a '## [{version}]' section. "
            f"Add release notes for version {version} before tagging v{version}."
        )
    if len(match_indices) > 1:
        raise ReleaseNotesError(
            f"CHANGELOG.md contains duplicate '## [{version}]' sections."
        )

    start = match_indices[0] + 1
    end = len(lines)
    for idx in range(start, len(lines)):
        if H2_HEADING_RE.match(lines[idx]):
            end = idx
            break

    section_lines = lines[start:end]
    # Strip trailing Keep-a-Changelog reference link definitions (e.g. `[0.9.1]: https://...`).
    while section_lines and (
        not section_lines[-1].strip() or LINK_REF_RE.match(section_lines[-1].strip())
    ):
        section_lines.pop()

    body = "\n".join(section_lines).strip()
    meaningful = HTML_COMMENT_RE.sub("", body).strip()
    if not meaningful:
        raise ReleaseNotesError(
            f"CHANGELOG.md section '## [{version}]' is empty. "
            f"Document user-facing changes for version {version} before tagging v{version}."
        )
    return body


def render_nightly_release_body(
    *,
    short_sha: str | None = None,
    build_date: str | None = None,
) -> str:
    """Render the rolling nightly pre-release body (does not require CHANGELOG.md)."""
    date_str = build_date or datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d")
    sha_part = f" commit `{short_sha}`" if short_sha else ""
    return "\n".join(
        [
            f"Rolling nightly build from `main`{sha_part} ({date_str} UTC).",
            "",
            "### Included assets",
            (
                "- **Native CLI, LSP & FFI** (`numenomics-nightly-<target>.{tar.gz,zip}`): "
                "`numenomics`, `numenomics-lsp`, `numenomics-worker`, `numenomics-stan-worker`, "
                "`libnumenomics_ffi`, `include/numenomics.h`, and `include/numenomics_ppl.h` "
                "for Linux x86_64, Linux aarch64, macOS arm64, and Windows x86_64"
            ),
            (
                "- **Python cp310-abi3 wheels & sdist** (`numenomics-*.whl`, `numenomics-*.tar.gz`): "
                "install with `pip install <wheel-url>` (Python 3.10+)"
            ),
            (
                "- **R packages** (self-contained source tarball + platform binaries, also mirrored to "
                "[numenomics.r-universe.dev](https://numenomics.r-universe.dev)): install with "
                '`install.packages("numenomics", repos = c("https://numenomics.r-universe.dev", '
                '"https://cloud.r-project.org"))`'
            ),
            "- **Checksums**: `SHA256SUMS.txt`",
            "",
        ]
    )


def render_release_body(
    tag: str,
    changelog_text: str | None,
    *,
    repo: str = DEFAULT_REPO,
    prev_tag: str | None = None,
    short_sha: str | None = None,
    build_date: str | None = None,
) -> str:
    """Render the full GitHub Release Markdown body for `tag`."""
    if is_nightly_tag(tag):
        return render_nightly_release_body(short_sha=short_sha, build_date=build_date)

    version, version_tag = normalize_version_tag(tag)
    if changelog_text is None:
        raise ReleaseNotesError(
            f"CHANGELOG.md content is required for versioned release tag {version_tag}."
        )
    section = extract_changelog_section(changelog_text, version)

    parts: list[str] = [
        f"## Numenomics {version_tag}",
        "",
        section,
    ]
    if prev_tag:
        parts.extend(
            [
                "",
                f"**Full Changelog**: https://github.com/{repo}/compare/{prev_tag}...{version_tag}",
            ]
        )

    parts.extend(
        [
            "",
            "### Quick Install",
            f"- **Rust (crates.io):** `cargo add numenomics-engine@{version}`",
            (
                f"- **CLI & LSP:** `cargo binstall numenomics-cli numenomics-lsp` or download "
                f"`numenomics-{version_tag}-<target>.{{tar.gz,zip}}` below"
            ),
            (
                f"- **Python (PyPI):** `pip install numenomics=={version}` "
                "(universal `cp310-abi3` wheels for Python 3.10+)"
            ),
            (
                '- **R (R-universe):** `install.packages("numenomics", repos = '
                'c("https://numenomics.r-universe.dev", "https://cloud.r-project.org"))`'
            ),
            (
                f'- **Julia (General Registry):** `Pkg.add("Numenomics")` '
                f"(backed by `Artifacts.toml` and `numenomics-ffi-{version_tag}-<target>.tar.gz`)"
            ),
            (
                f"- **WebAssembly (Browser / JS):** download `numenomics-wasm-{version_tag}.tar.gz` "
                "below (`wasm-pack --target web`, `+simd128`, with TypeScript `.d.ts` definitions)"
            ),
            "",
            "### Included assets",
            (
                f"- **Native CLI, LSP, workers & C/Julia FFI** "
                f"(`numenomics-{version_tag}-<target>.{{tar.gz,zip}}`): `numenomics`, `numenomics-lsp`, "
                "`numenomics-worker`, `numenomics-stan-worker`, `libnumenomics_ffi`, "
                "`include/numenomics.h`, `include/numenomics_ppl.h`"
            ),
            (
                f"- **Julia Pkg.Artifacts FFI tarballs & manifest** "
                f"(`numenomics-ffi-{version_tag}-<target>.tar.gz`, `Artifacts.toml`)"
            ),
            (
                f"- **WebAssembly browser bundle** "
                f"(`numenomics-wasm-{version_tag}.tar.gz`, `numenomics-wasm-{version_tag}.tar.gz.sha256`): "
                "compiled `+simd128` `.wasm` binary, ES module JS glue, `package.json`, and `.d.ts` types"
            ),
            (
                f"- **Python wheels & sdist** "
                f"(`numenomics-{version}-*.whl`, `numenomics-{version}.tar.gz`)"
            ),
            (
                f"- **R source & binary packages** "
                f"(`numenomics_{version}.tar.gz`, `numenomics-{version_tag}-r-<platform>.{{tar.gz,tgz,zip}}`)"
            ),
            "- **Checksums**: `SHA256SUMS.txt`",
            "",
        ]
    )
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract CHANGELOG.md release notes and render GitHub Release bodies."
    )
    parser.add_argument(
        "--tag",
        required=True,
        help="Release tag (e.g. `v0.9.1`, `v0.10.0`, or `nightly`).",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to the Numenomics repository root.",
    )
    parser.add_argument(
        "--changelog",
        type=pathlib.Path,
        default=None,
        help="Path to CHANGELOG.md (defaults to `<repo-root>/CHANGELOG.md`).",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"GitHub repository slug (default: {DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--prev-tag",
        default=None,
        help="Explicit previous `v*` tag for the Full Changelog compare link.",
    )
    parser.add_argument(
        "--no-git-tags",
        action="store_true",
        help="Disable automatic previous-tag discovery via `git tag`.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate that release notes exist and are non-empty (skips cleanly for `nightly`).",
    )
    parser.add_argument(
        "--section-only",
        action="store_true",
        help="Output only the extracted CHANGELOG.md section body.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Write rendered release notes to this file instead of stdout.",
    )

    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    changelog_path = (
        args.changelog.resolve()
        if args.changelog is not None
        else repo_root / "CHANGELOG.md"
    )

    try:
        if is_nightly_tag(args.tag):
            if args.check:
                print("OK: skipping CHANGELOG.md check for nightly pre-release")
                return 0
            rendered = "" if args.section_only else render_release_body(args.tag, None)
        else:
            version, version_tag = normalize_version_tag(args.tag)
            if not changelog_path.is_file():
                raise ReleaseNotesError(f"CHANGELOG.md not found at {changelog_path}")
            changelog_text = changelog_path.read_text(encoding="utf-8")
            section = extract_changelog_section(changelog_text, version)
            if args.check:
                print(
                    f"OK: found non-empty CHANGELOG.md section for {version_tag} "
                    f"({len(section.splitlines())} lines)"
                )
                return 0
            if args.section_only:
                rendered = section + "\n"
            else:
                prev_tag = args.prev_tag
                if prev_tag is None and not args.no_git_tags:
                    git_tags = list_git_version_tags(repo_root)
                    prev_tag = find_previous_version_tag(version_tag, git_tags)
                rendered = render_release_body(
                    version_tag,
                    changelog_text,
                    repo=args.repo,
                    prev_tag=prev_tag,
                )
    except ReleaseNotesError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
