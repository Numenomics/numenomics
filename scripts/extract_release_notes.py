#!/usr/bin/env python3
"""Extract versioned release notes from CHANGELOG.md and render GitHub Release bodies.

Zero external dependencies (Python 3.11+ stdlib only).

Behavior:
  - For versioned `v*` tags (e.g. `v0.9.1`, `v0.10.0`, `v0.10.0-rc.1`), extracts
    the exact matching `## [<version>]` section from `CHANGELOG.md` and fails fast
    (exit code 1) if the section is missing, duplicated, empty, or contains only
    empty subheadings/comments.
  - Ignores `##` headings inside fenced code blocks (backtick or tilde) and
    single/multiline HTML comments, while honoring CommonMark 0-3 space H2
    indentation.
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

# SemVer 2.0.0 §9: numeric pre-release identifiers MUST NOT include leading zeroes.
_PRERELEASE_IDENT = r"(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
SEMVER_RE = re.compile(
    rf"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    rf"(?:-({_PRERELEASE_IDENT}(?:\.{_PRERELEASE_IDENT})*))?"
    rf"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)

H2_BOUNDARY_RE = re.compile(r"^ {0,3}##(?:\s+|$)")
ATX_HEADING_RE = re.compile(r"^ {0,3}#{1,6}(?:\s+.*)?$")
THEMATIC_BREAK_RE = re.compile(r"^ {0,3}(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})$")
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d{1,9}[.)])(?:\s+|$)")
BLOCKQUOTE_RE = re.compile(r"^ {0,3}>")
FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
LINK_REF_RE = re.compile(r"^\[[^\]]+\]:\s+\S+")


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
    """Parse a strict SemVer 2.0.0 string (without leading `v`) into a `SemVerKey`."""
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
            if len(ident) > 1 and ident.startswith("0"):
                return None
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


def _find_closing_backticks(line: str, start: int, tick_count: int) -> int | None:
    """Return index right after a matching CommonMark closing backtick run, or None."""
    length = len(line)
    pos = start
    while pos < length:
        if line[pos] == "`":
            run_end = pos
            while run_end < length and line[run_end] == "`":
                run_end += 1
            if run_end - pos == tick_count:
                return run_end
            pos = run_end
        else:
            pos += 1
    return None


def _is_paragraph_break(line: str) -> bool:
    """Return True if `line` terminates a CommonMark paragraph (so inline code spans cannot cross it)."""
    return (
        not line.strip()
        or _match_fence_open(line) is not None
        or bool(ATX_HEADING_RE.match(line))
        or bool(THEMATIC_BREAK_RE.match(line))
        or bool(LIST_ITEM_RE.match(line))
        or bool(BLOCKQUOTE_RE.match(line))
    )


def _has_closing_backticks_in_paragraph(
    lines: list[str],
    start_idx: int,
    tick_count: int,
) -> bool:
    """Return True if a matching closing run of `tick_count` backticks occurs before the next block boundary."""
    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        if _is_paragraph_break(line):
            return False
        if _find_closing_backticks(line, 0, tick_count) is not None:
            return True
    return False


def _strip_html_comments_line(
    lines: list[str],
    line_idx: int,
    in_comment: bool,
    open_code_ticks: int | None = None,
) -> tuple[str, bool, int | None]:
    """Strip HTML comments from `lines[line_idx]`, tracking multiline comments and inline code spans."""
    line = lines[line_idx]
    out: list[str] = []
    pos = 0
    length = len(line)
    while pos < length:
        if in_comment:
            end = line.find("-->", pos)
            if end == -1:
                return "".join(out), True, None
            pos = end + 3
            in_comment = False
            continue

        if open_code_ticks is not None:
            close_end = _find_closing_backticks(line, pos, open_code_ticks)
            if close_end is None:
                out.append(line[pos:])
                return "".join(out), False, open_code_ticks
            out.append(line[pos:close_end])
            pos = close_end
            open_code_ticks = None
            continue

        ch = line[pos]
        if ch == "\\" and pos + 1 < length:
            out.append(line[pos : pos + 2])
            pos += 2
            continue

        if ch == "`":
            run_end = pos
            while run_end < length and line[run_end] == "`":
                run_end += 1
            tick_count = run_end - pos
            close_end = _find_closing_backticks(line, run_end, tick_count)
            # ATX headings are single-line CommonMark blocks; backticks on a heading
            # line must never look ahead into subsequent lines.
            on_atx_heading = bool(ATX_HEADING_RE.match("".join(out)))
            if close_end is not None:
                out.append(line[pos:close_end])
                pos = close_end
            elif not on_atx_heading and _has_closing_backticks_in_paragraph(
                lines, line_idx + 1, tick_count
            ):
                out.append(line[pos:])
                return "".join(out), False, tick_count
            else:
                out.append(line[pos:run_end])
                pos = run_end
            continue

        if line.startswith("<!--", pos):
            pos += 4
            in_comment = True
            continue

        out.append(ch)
        pos += 1

    return "".join(out), in_comment, open_code_ticks


def _strip_leading_comment_continuation(section_lines: list[str]) -> list[str]:
    """Strip the remainder of a multiline HTML comment opened on the preceding heading line."""
    cleaned: list[str] = []
    in_comment = True
    for line in section_lines:
        if not in_comment:
            cleaned.append(line)
            continue
        end = line.find("-->")
        if end == -1:
            continue
        in_comment = False
        remainder = line[end + 3 :]
        if remainder.strip():
            cleaned.append(remainder)
    return cleaned


def _match_fence_open(line: str) -> tuple[str, int] | None:
    """Return `(fence_char, fence_len)` if `line` opens a CommonMark fenced code block."""
    match = FENCE_OPEN_RE.match(line)
    if not match:
        return None
    fence, info = match.group(1), match.group(2)
    fence_char = fence[0]
    # CommonMark §4.5: backtick info strings cannot contain backticks.
    if fence_char == "`" and "`" in info:
        return None
    return fence_char, len(fence)


def _is_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    """Return True if `line` closes the active CommonMark fenced code block."""
    stripped = line.rstrip(" \t")
    leading = len(stripped) - len(stripped.lstrip(" "))
    if leading > 3:
        return False
    marker = stripped[leading:]
    return len(marker) >= fence_len and set(marker) == {fence_char}


def _has_substantive_content(section_lines: list[str]) -> bool:
    """Return True iff `section_lines` contains real release content beyond empty headings/comments."""
    fence: tuple[str, int] | None = None
    in_comment = False
    open_code_ticks: int | None = None

    for idx, line in enumerate(section_lines):
        if fence is not None:
            if _is_fence_close(line, fence[0], fence[1]):
                fence = None
            elif line.strip():
                return True
            continue

        visible, in_comment, open_code_ticks = _strip_html_comments_line(
            section_lines, idx, in_comment, open_code_ticks
        )
        if not visible.strip():
            continue

        if open_code_ticks is None:
            opened = _match_fence_open(visible)
            if opened is not None:
                fence = opened
                continue

            if ATX_HEADING_RE.match(visible) or THEMATIC_BREAK_RE.match(visible):
                continue

        return True

    return False


def extract_changelog_section(changelog_text: str, version: str) -> str:
    """Extract the exact `## [<version>]` section body from `CHANGELOG.md`.

    Ignores headings inside fenced code blocks or HTML comments, supports CommonMark
    0-3 leading spaces on H2 headings, and raises `ReleaseNotesError` if the section
    is missing, duplicated, or lacks substantive release notes.
    """
    heading_re = re.compile(rf"^ {{0,3}}##\s+\[v?{re.escape(version)}\](?:\s|$|\(|-)")
    lines = changelog_text.splitlines()

    h2_indices: list[int] = []
    match_entries: list[tuple[int, bool]] = []
    fence: tuple[str, int] | None = None
    in_comment = False
    open_code_ticks: int | None = None

    for idx, line in enumerate(lines):
        if fence is not None:
            if _is_fence_close(line, fence[0], fence[1]):
                fence = None
            continue

        visible, in_comment, open_code_ticks = _strip_html_comments_line(
            lines, idx, in_comment, open_code_ticks
        )
        if open_code_ticks is None:
            opened = _match_fence_open(visible)
            if opened is not None:
                fence = opened
                continue

            if H2_BOUNDARY_RE.match(visible):
                h2_indices.append(idx)
                if heading_re.match(visible):
                    match_entries.append((idx, in_comment))

    if not match_entries:
        raise ReleaseNotesError(
            f"CHANGELOG.md is missing a '## [{version}]' section. "
            f"Add release notes for version {version} before tagging v{version}."
        )
    if len(match_entries) > 1:
        raise ReleaseNotesError(
            f"CHANGELOG.md contains duplicate '## [{version}]' sections."
        )

    start_heading_idx, heading_opens_comment = match_entries[0]
    start = start_heading_idx + 1
    end = len(lines)
    for h2_idx in h2_indices:
        if h2_idx > start_heading_idx:
            end = h2_idx
            break

    section_lines = lines[start:end]
    if heading_opens_comment:
        section_lines = _strip_leading_comment_continuation(section_lines)
    # Strip trailing Keep-a-Changelog reference link definitions (e.g. `[0.9.1]: https://...`).
    while section_lines and (
        not section_lines[-1].strip() or LINK_REF_RE.match(section_lines[-1].strip())
    ):
        section_lines.pop()

    body = "\n".join(section_lines).strip()
    if not body or not _has_substantive_content(section_lines):
        raise ReleaseNotesError(
            f"CHANGELOG.md section '## [{version}]' is empty or has no substantive release notes. "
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
                '- **Julia:** `Pkg.add(url="https://github.com/Numenomics/numenomics", subdir="bindings/julia")` '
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
