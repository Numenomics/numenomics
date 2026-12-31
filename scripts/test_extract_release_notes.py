#!/usr/bin/env python3
"""Unit tests for `scripts/extract_release_notes.py`."""

from __future__ import annotations

import io
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import extract_release_notes as ern

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CHANGELOG_PATH = REPO_ROOT / "CHANGELOG.md"


def _isolated_git_env() -> dict[str, str]:
    return {
        **os.environ,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Test User",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test User",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }


class ExtractReleaseNotesTests(unittest.TestCase):
    def test_extracts_real_changelog_versions_and_user_facing_cleanliness(self) -> None:
        changelog = CHANGELOG_PATH.read_text(encoding="utf-8")

        # Verify no internal dev-process artifacts remain anywhere in CHANGELOG.md.
        for forbidden in (
            "Hostile Audit",
            "13-Shard",
            "COMPILER_ABI_VERSION",
            "Greenlight",
            "paranoid.yml",
            "18/18 green",
            "pudding#",
            ".github/workflows/",
            "CI guardrail",
            "run `52747500498`",
        ):
            self.assertNotIn(forbidden, changelog)

        # No raw commit SHAs on release headings.
        for line in changelog.splitlines():
            if line.startswith("## ["):
                self.assertIsNone(
                    re.search(r"`[0-9a-f]{7,40}`", line),
                    f"Release heading should not contain a raw commit SHA: {line}",
                )

        sec_091 = ern.extract_changelog_section(changelog, "0.9.1")
        self.assertIn("First-class Julia `Pkg.Artifacts` packaging", sec_091)
        self.assertIn(
            "Binary-prediction Bayes-factor simulation-based calibration", sec_091
        )
        self.assertNotIn("## [0.9.0]", sec_091)

        sec_090 = ern.extract_changelog_section(changelog, "0.9.0")
        self.assertIn("### Soundness & Numerical Hardening", sec_090)
        self.assertIn("### Everyday-CPU Zero-Alloc & Compiler Fast Paths", sec_090)
        self.assertNotIn("P0", sec_090)
        self.assertNotIn("P1", sec_090)
        self.assertNotIn("P2", sec_090)
        self.assertNotIn("## [0.8.1]", sec_090)

        sec_081 = ern.extract_changelog_section(changelog, "0.8.1")
        self.assertIn("Certified Pass 4 dense RBF GP marginalization", sec_081)

        sec_080 = ern.extract_changelog_section(changelog, "0.8.0")
        self.assertIn("Unified multi-language ecosystem release", sec_080)
        self.assertIn("Numenomics PPL (`.num`)", sec_080)

    def test_exact_version_matching_does_not_prefix_match(self) -> None:
        sample = "# Changelog\n\n## [0.9.10] - 2026-12-31\n\n- Tenth patch.\n"
        with self.assertRaises(ern.ReleaseNotesError) as ctx:
            ern.extract_changelog_section(sample, "0.9.1")
        self.assertIn("missing", str(ctx.exception).lower())

    def test_missing_version_fails_fast_via_cli(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            rc = ern.main(
                [
                    "--tag",
                    "v0.99.0",
                    "--changelog",
                    str(CHANGELOG_PATH),
                    "--no-git-tags",
                    "--check",
                ]
            )
        self.assertEqual(rc, 1)
        self.assertIn("missing", stderr.getvalue().lower())
        self.assertIn("0.99.0", stderr.getvalue())

    def test_empty_section_and_heading_only_section_fail_fast(self) -> None:
        comment_only = (
            "# Changelog\n\n"
            "## [0.10.0] - 2027-01-01\n\n"
            "<!-- TODO: fill in -->\n\n"
            "## [0.9.1] - 2026-12-30\n\n"
            "- Something real.\n"
        )
        with self.assertRaises(ern.ReleaseNotesError) as ctx:
            ern.extract_changelog_section(comment_only, "0.10.0")
        self.assertIn("empty", str(ctx.exception).lower())

        headings_only = (
            "# Changelog\n\n"
            "## [0.10.0] - 2027-01-01\n\n"
            "### Added\n\n"
            "### Fixed\n"
            "<!-- pending -->\n\n"
            "---\n\n"
            "## [0.9.1] - 2026-12-30\n\n"
            "- Something real.\n"
        )
        with self.assertRaises(ern.ReleaseNotesError) as ctx2:
            ern.extract_changelog_section(headings_only, "0.10.0")
        self.assertIn("substantive", str(ctx2.exception).lower())

        with tempfile.TemporaryDirectory() as tmp:
            cl = pathlib.Path(tmp) / "CHANGELOG.md"
            cl.write_text(headings_only, encoding="utf-8")
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                rc = ern.main(
                    [
                        "--tag",
                        "v0.10.0",
                        "--changelog",
                        str(cl),
                        "--no-git-tags",
                        "--check",
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("substantive", stderr.getvalue().lower())

    def test_ignores_h2_inside_multiline_comments_and_fenced_code_blocks(self) -> None:
        sample = (
            "# Changelog\n\n"
            "<!--\n"
            "## [0.10.0] - commented draft\n"
            "- Should not be matched as a real heading.\n"
            "-->\n\n"
            "## [0.10.0] - 2027-01-01\n\n"
            "- Added markdown example:\n\n"
            "```markdown\n"
            "## [0.10.0] - inside backtick fence\n"
            "## [0.9.1] - also inside backtick fence\n"
            "```\n\n"
            "~~~\n"
            "## [0.9.0] - inside tilde fence\n"
            "~~~\n\n"
            "- Final bullet after fences.\n\n"
            "## [0.9.1] - 2026-12-30\n\n"
            "- Previous release.\n"
        )
        sec = ern.extract_changelog_section(sample, "0.10.0")
        self.assertIn("Added markdown example", sec)
        self.assertIn("## [0.9.1] - also inside backtick fence", sec)
        self.assertIn("## [0.9.0] - inside tilde fence", sec)
        self.assertIn("Final bullet after fences.", sec)
        self.assertNotIn("Previous release.", sec)

        # Commented-out only heading must be rejected as missing.
        commented_only = "# Changelog\n\n<!--\n## [0.11.0]\n- Hidden\n-->\n"
        with self.assertRaises(ern.ReleaseNotesError) as ctx:
            ern.extract_changelog_section(commented_only, "0.11.0")
        self.assertIn("missing", str(ctx.exception).lower())

    def test_inline_code_span_comment_delimiter_does_not_open_html_comment(
        self,
    ) -> None:
        sample = (
            "# Changelog\n\n"
            "## [1.0.0]\n"
            "- Use `<!--` to start a comment and `` `<!--` `` for nested ticks.\n"
            "## [0.9.0]\n"
            "- Old notes\n"
        )
        sec_100 = ern.extract_changelog_section(sample, "1.0.0")
        self.assertEqual(
            sec_100,
            "- Use `<!--` to start a comment and `` `<!--` `` for nested ticks.",
        )
        sec_090 = ern.extract_changelog_section(sample, "0.9.0")
        self.assertEqual(sec_090, "- Old notes")

    def test_multiline_inline_code_span_and_unclosed_backtick_behavior(self) -> None:
        multiline_code = (
            "# Changelog\n\n"
            "## [1.0.0]\n"
            "- Use `<!--\n"
            "  draft` here.\n"
            "## [0.9.0]\n"
            "- Older\n"
        )
        sec_100 = ern.extract_changelog_section(multiline_code, "1.0.0")
        self.assertEqual(sec_100, "- Use `<!--\n  draft` here.")
        sec_090 = ern.extract_changelog_section(multiline_code, "0.9.0")
        self.assertEqual(sec_090, "- Older")

        # An unclosed stray backtick must NOT suppress a real HTML comment in a later paragraph.
        unclosed_then_comment = (
            "# Changelog\n\n"
            "## [1.0.0]\n"
            "- Mention a stray ` backtick in this paragraph.\n\n"
            "<!--\n"
            "## [0.9.0]\n"
            "- Commented-out draft heading must still be ignored.\n"
            "-->\n"
            "- Second real bullet.\n"
            "## [0.8.0]\n"
            "- Previous real release.\n"
        )
        sec = ern.extract_changelog_section(unclosed_then_comment, "1.0.0")
        self.assertIn("Mention a stray ` backtick", sec)
        self.assertIn("Second real bullet.", sec)
        self.assertNotIn("Previous real release.", sec)
        with self.assertRaises(ern.ReleaseNotesError):
            ern.extract_changelog_section(unclosed_then_comment, "0.9.0")

    def test_atx_heading_list_item_and_blockquote_isolate_stray_backticks(self) -> None:
        # 1. Stray backtick on an ATX heading line must not pair with a backtick on the next line.
        with self.subTest("atx_heading"):
            heading_stray_tick = (
                "# Changelog\n\n"
                "## [1.0.0] — `foo\n"
                "<!-- hidden ` backtick before heading\n"
                "## [0.9.0]\n"
                "- Still inside comment\n"
                "-->\n"
                "- Real release note.\n"
                "## [0.8.0]\n"
                "- Older release.\n"
            )
            sec_heading = ern.extract_changelog_section(heading_stray_tick, "1.0.0")
            self.assertIn("- Real release note.", sec_heading)
            self.assertNotIn("Older release.", sec_heading)
            with self.assertRaises(ern.ReleaseNotesError):
                ern.extract_changelog_section(heading_stray_tick, "0.9.0")

        # 2. Stray backtick in one list item must not pair across a new list item boundary.
        with self.subTest("list_item"):
            list_boundary = (
                "# Changelog\n\n"
                "## [1.0.0]\n"
                "- First item with stray ` backtick\n"
                "- Second item <!-- hidden ` backtick before heading\n"
                "## [0.9.0]\n"
                "- Still inside list comment\n"
                "-->\n"
                "- Real third item.\n"
                "## [0.8.0]\n"
                "- Older release.\n"
            )
            sec_list = ern.extract_changelog_section(list_boundary, "1.0.0")
            self.assertIn("- Real third item.", sec_list)
            self.assertNotIn("Older release.", sec_list)
            with self.assertRaises(ern.ReleaseNotesError):
                ern.extract_changelog_section(list_boundary, "0.9.0")

        # 3. Stray backtick in an ordered list item must not pair across a blockquote boundary.
        with self.subTest("blockquote"):
            blockquote_boundary = (
                "# Changelog\n\n"
                "## [1.0.0]\n"
                "1. Ordered item with stray ` backtick\n"
                "> Blockquote <!-- hidden ` backtick before heading\n"
                "## [0.8.5]\n"
                "- Still inside blockquote comment\n"
                "-->\n"
                "- Real note after blockquote.\n"
                "## [0.8.0]\n"
                "- Older release.\n"
            )
            sec_quote = ern.extract_changelog_section(blockquote_boundary, "1.0.0")
            self.assertIn("- Real note after blockquote.", sec_quote)
            self.assertNotIn("Older release.", sec_quote)
            with self.assertRaises(ern.ReleaseNotesError):
                ern.extract_changelog_section(blockquote_boundary, "0.8.5")

    def test_multiline_html_comment_starting_on_heading_line(self) -> None:
        comment_only_from_heading = (
            "# Changelog\n\n"
            "## [1.0.0] <!--\n"
            "hidden notes\n"
            "-->\n"
            "## [0.9.0]\n"
            "- Old notes\n"
        )
        with self.assertRaises(ern.ReleaseNotesError) as ctx:
            ern.extract_changelog_section(comment_only_from_heading, "1.0.0")
        self.assertIn("empty", str(ctx.exception).lower())

        comment_then_real = (
            "# Changelog\n\n"
            "## [1.0.0] <!--\n"
            "internal draft note\n"
            "-->\n"
            "- Real user-facing change.\n"
            "## [0.9.0]\n"
            "- Old notes\n"
        )
        sec = ern.extract_changelog_section(comment_then_real, "1.0.0")
        self.assertEqual(sec, "- Real user-facing change.")
        self.assertNotIn("internal draft note", sec)
        self.assertNotIn("-->", sec)

    def test_commonmark_h2_leading_space_indentation(self) -> None:
        sample = (
            "# Changelog\n\n"
            "  ## [0.10.0] - 2027-01-01\n\n"
            "- Leading 2-space H2 is valid CommonMark.\n\n"
            "    ## [0.9.9] - indented 4 spaces is a code block, not an H2\n\n"
            "   ## [0.9.1] - 2026-12-30\n\n"
            "- Next release bounded by 3-space H2.\n"
        )
        sec = ern.extract_changelog_section(sample, "0.10.0")
        self.assertIn("Leading 2-space H2 is valid CommonMark.", sec)
        self.assertIn("## [0.9.9] - indented 4 spaces", sec)
        self.assertNotIn("Next release bounded by 3-space H2.", sec)

        with self.assertRaises(ern.ReleaseNotesError):
            ern.extract_changelog_section(sample, "0.9.9")

    def test_duplicate_section_fails_fast(self) -> None:
        sample = "# Changelog\n\n## [0.10.0]\n- First\n\n## [0.10.0]\n- Second\n"
        with self.assertRaises(ern.ReleaseNotesError) as ctx:
            ern.extract_changelog_section(sample, "0.10.0")
        self.assertIn("duplicate", str(ctx.exception).lower())

    def test_nightly_skips_changelog_requirement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_cl = pathlib.Path(tmp) / "DOES_NOT_EXIST.md"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                rc = ern.main(
                    [
                        "--tag",
                        "nightly",
                        "--changelog",
                        str(missing_cl),
                        "--check",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("nightly", stdout.getvalue().lower())
            self.assertEqual(stderr.getvalue(), "")

            body = ern.render_release_body(
                "nightly", None, short_sha="abc1234", build_date="2026-12-31"
            )
            self.assertIn("Rolling nightly build", body)
            self.assertIn("`abc1234`", body)

    def test_strict_semver_prerelease_validation(self) -> None:
        # Numeric prerelease identifiers with leading zeroes violate SemVer 2.0.0 §9.
        for invalid in (
            "v0.10.0-rc.01",
            "v0.10.0-01",
            "v0.10.0-00",
            "v0.10.0-alpha.007",
        ):
            self.assertIsNone(
                ern.parse_semver_tag(invalid), f"expected {invalid} to be rejected"
            )
            with self.assertRaises(ern.ReleaseNotesError):
                ern.normalize_version_tag(invalid)

        # Single zero and alphanumeric identifiers starting with digits are valid.
        for valid in ("v0.10.0-rc.0", "v0.10.0-rc.1", "v0.10.0-01a", "v0.10.0-0a.10"):
            self.assertIsNotNone(
                ern.parse_semver_tag(valid), f"expected {valid} to be accepted"
            )
            ver, tag = ern.normalize_version_tag(valid)
            self.assertEqual(tag, valid)
            self.assertEqual(f"v{ver}", valid)

    def test_previous_tag_selection_and_compare_link(self) -> None:
        tags = [
            "nightly",
            "tmp-w129",
            "cascade-v0.3",
            "v0.2.0",
            "v0.8.0",
            "v0.8.1",
            "v0.9.0",
            "v0.9.1",
            "v0.10.0-rc.01",  # invalid SemVer prerelease, must be ignored
            "v0.10.0-rc.1",
            "v0.10.0-rc.2",
        ]
        self.assertEqual(ern.find_previous_version_tag("v0.9.1", tags), "v0.9.0")
        self.assertEqual(ern.find_previous_version_tag("v0.9.0", tags), "v0.8.1")
        self.assertEqual(
            ern.find_previous_version_tag("v0.10.0-rc.2", tags), "v0.10.0-rc.1"
        )
        self.assertEqual(ern.find_previous_version_tag("v0.10.0-rc.1", tags), "v0.9.1")
        # Stable release prefers previous stable tag over rc tags.
        self.assertEqual(ern.find_previous_version_tag("v0.10.0", tags), "v0.9.1")
        self.assertIsNone(ern.find_previous_version_tag("v0.2.0", tags))

    def test_render_release_body_layout_and_wasm_asset(self) -> None:
        changelog = CHANGELOG_PATH.read_text(encoding="utf-8")
        body = ern.render_release_body(
            "v0.9.1",
            changelog,
            prev_tag="v0.9.0",
        )
        idx_heading = body.index("## Numenomics v0.9.1")
        idx_changelog = body.index("### Packaging & Multi-Language Bindings")
        idx_compare = body.index(
            "**Full Changelog**: https://github.com/Numenomics/numenomics/compare/v0.9.0...v0.9.1"
        )
        idx_quick = body.index("### Quick Install")
        idx_assets = body.index("### Included assets")

        self.assertLess(idx_heading, idx_changelog)
        self.assertLess(idx_changelog, idx_compare)
        self.assertLess(idx_compare, idx_quick)
        self.assertLess(idx_quick, idx_assets)
        self.assertIn("numenomics-wasm-v0.9.1.tar.gz", body)
        self.assertIn("numenomics-wasm-v0.9.1.tar.gz.sha256", body)
        self.assertIn(
            'Pkg.add(url="https://github.com/Numenomics/numenomics", subdir="bindings/julia")',
            body,
        )
        self.assertNotIn('Pkg.add("Numenomics")', body)

    def test_cli_writes_output_file_and_discovers_git_tags_hermetically(self) -> None:
        env = _isolated_git_env()
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "fixture-repo"
            repo.mkdir()
            subprocess.run(["git", "init", "--quiet"], cwd=repo, env=env, check=True)

            changelog = repo / "CHANGELOG.md"
            for tag, body in [
                (
                    "v0.8.0",
                    "# Changelog\n\n## [0.8.0] - 2026-12-29\n\n- Initial release.\n",
                ),
                (
                    "v0.9.0",
                    (
                        "# Changelog\n\n## [0.9.0] - 2026-12-30\n\n- Second release.\n\n"
                        "## [0.8.0] - 2026-12-29\n\n- Initial release.\n"
                    ),
                ),
                (
                    "v0.9.1",
                    (
                        "# Changelog\n\n## [0.9.1] - 2026-12-30\n\n- Patch release notes.\n\n"
                        "## [0.9.0] - 2026-12-30\n\n- Second release.\n\n"
                        "## [0.8.0] - 2026-12-29\n\n- Initial release.\n"
                    ),
                ),
            ]:
                changelog.write_text(body, encoding="utf-8")
                subprocess.run(
                    ["git", "add", "CHANGELOG.md"], cwd=repo, env=env, check=True
                )
                subprocess.run(
                    ["git", "commit", "--quiet", "-m", f"release {tag}"],
                    cwd=repo,
                    env=env,
                    check=True,
                )
                subprocess.run(["git", "tag", tag], cwd=repo, env=env, check=True)

            out_path = pathlib.Path(tmp) / "notes.md"
            rc = ern.main(
                [
                    "--tag",
                    "v0.9.1",
                    "--repo-root",
                    str(repo),
                    "--output",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            text = out_path.read_text(encoding="utf-8")
            self.assertIn("## Numenomics v0.9.1", text)
            self.assertIn("- Patch release notes.", text)
            self.assertIn(
                "**Full Changelog**: https://github.com/Numenomics/numenomics/compare/v0.9.0...v0.9.1",
                text,
            )


if __name__ == "__main__":
    unittest.main()
