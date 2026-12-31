#!/usr/bin/env python3
"""Unit tests for `scripts/extract_release_notes.py`."""

from __future__ import annotations

import io
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import extract_release_notes as ern

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CHANGELOG_PATH = REPO_ROOT / "CHANGELOG.md"


class ExtractReleaseNotesTests(unittest.TestCase):
    def test_extracts_real_changelog_versions(self) -> None:
        changelog = CHANGELOG_PATH.read_text(encoding="utf-8")

        sec_091 = ern.extract_changelog_section(changelog, "0.9.1")
        self.assertIn("First-class Julia `Pkg.Artifacts` packaging", sec_091)
        self.assertIn(
            "Binary-prediction Bayes-factor simulation-based calibration", sec_091
        )
        self.assertNotIn("## [0.9.0]", sec_091)

        sec_090 = ern.extract_changelog_section(changelog, "0.9.0")
        self.assertIn("### Soundness & Numerical Hardening", sec_090)
        self.assertIn("### Everyday-CPU Zero-Alloc & Compiler Fast Paths", sec_090)
        self.assertNotIn("Hostile Audit", sec_090)
        self.assertNotIn("13-Shard", sec_090)
        self.assertNotIn("P0", sec_090)
        self.assertNotIn("P1", sec_090)
        self.assertNotIn("P2", sec_090)
        self.assertNotIn("COMPILER_ABI_VERSION", sec_090)
        self.assertNotIn("Greenlight", sec_090)
        self.assertNotIn("## [0.8.1]", sec_090)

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

    def test_empty_section_fails_fast(self) -> None:
        sample = (
            "# Changelog\n\n"
            "## [0.10.0] - 2027-01-01\n\n"
            "<!-- TODO: fill in -->\n\n"
            "## [0.9.1] - 2026-12-30\n\n"
            "- Something real.\n"
        )
        with self.assertRaises(ern.ReleaseNotesError) as ctx:
            ern.extract_changelog_section(sample, "0.10.0")
        self.assertIn("empty", str(ctx.exception).lower())

        with tempfile.TemporaryDirectory() as tmp:
            cl = pathlib.Path(tmp) / "CHANGELOG.md"
            cl.write_text(sample, encoding="utf-8")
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
            self.assertIn("empty", stderr.getvalue().lower())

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

    def test_cli_writes_output_file_and_discovers_git_tags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "notes.md"
            rc = ern.main(
                [
                    "--tag",
                    "v0.9.1",
                    "--repo-root",
                    str(REPO_ROOT),
                    "--output",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            text = out_path.read_text(encoding="utf-8")
            self.assertIn("## Numenomics v0.9.1", text)
            self.assertIn(
                "**Full Changelog**: https://github.com/Numenomics/numenomics/compare/v0.9.0...v0.9.1",
                text,
            )


if __name__ == "__main__":
    unittest.main()
