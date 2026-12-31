#!/usr/bin/env python3
"""Unit & regression tests for fail-closed invariants in `scripts/run_pudding_diff_fuzz.py`."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_pudding_diff_fuzz as runner


MOCK_VALIDATOR_SCRIPT = """#!/usr/bin/env python3
import json, os, sys

sub, path = sys.argv[1], sys.argv[2]
doc = json.loads(open(path, encoding="utf-8").read())
force_bad_count = os.environ.get("MOCK_MISMATCH_COUNT") == "1"
is_bad = "bad" in os.path.basename(path)

if sub in ("check-walnuts", "check-cert", "check-structural", "check-sampler-gates"):
    cases = doc.get("cases", [])
    reported_count = len(cases) + 1 if force_bad_count else len(cases)
    results = [{"case": i, "matched": not is_bad} for i in range(reported_count)]
    receipt = {
        "status": "REJECTED" if is_bad else "ACCEPTED",
        "mode": sub,
        "case_count": reported_count,
        "results": results,
        "proved_if_assumptions_hold": [] if is_bad else ["proved"],
        "assumed": ["assumed"],
        "claimed_by_optimizer": ["claimed"],
        "errors": [{"code": "MOCK_MISMATCH", "message": "drift"}] if is_bad else [],
    }
else:
    receipt = {
        "status": "REJECTED" if is_bad else "ACCEPTED",
        "mode": sub,
        "proved_if_assumptions_hold": [] if is_bad else ["proved"],
        "assumed": ["assumed"],
        "claimed_by_optimizer": ["claimed"],
        "errors": [{"code": "MOCK_DRIFT", "message": "drift"}] if is_bad else [],
    }

print(json.dumps(receipt))
sys.exit(1 if is_bad else 0)
"""


def build_valid_corpus(root: Path) -> tuple[Path, dict]:
    """Creates a minimal valid 7-subcommand corpus with positive + negative controls."""
    validator = root / "mock_plan_validator.py"
    validator.write_text(MOCK_VALIDATOR_SCRIPT, encoding="utf-8")
    validator.chmod(validator.stat().st_mode | stat.S_IXUSR)

    entries: list[dict] = []
    for sub in sorted(runner.REQUIRED_SUBCOMMANDS):
        sub_dir = root / sub.replace("-", "_")
        sub_dir.mkdir(parents=True, exist_ok=True)
        tier = "spec_conformance" if sub == "check-structural" else "production_backed"

        if sub in runner.BATCH_SUBCOMMANDS:
            good_path = sub_dir / "good.json"
            bad_path = sub_dir / "bad.json"
            good_path.write_text(json.dumps({"schema": "v1", "cases": [{"a": 1}, {"a": 2}]}), encoding="utf-8")
            bad_path.write_text(json.dumps({"schema": "v1", "cases": [{"a": 3}]}), encoding="utf-8")
            good_count = 2
            bad_count = 1
            bad_code = "MOCK_MISMATCH"
        else:
            good_path = sub_dir / "good.json"
            bad_path = sub_dir / "bad.json"
            good_path.write_text(json.dumps({"schema": "v3"}), encoding="utf-8")
            bad_path.write_text(json.dumps({"schema": "v3"}), encoding="utf-8")
            good_count = 1
            bad_count = 1
            bad_code = "MOCK_DRIFT"

        entries.append(
            {
                "label": f"{sub} good",
                "subcommand": sub,
                "coverage_tier": tier,
                "path": str(good_path.relative_to(root)),
                "expect_status": "ACCEPTED",
                "expect_code": None,
                "case_count": good_count,
            }
        )
        entries.append(
            {
                "label": f"{sub} bad",
                "subcommand": sub,
                "coverage_tier": tier,
                "path": str(bad_path.relative_to(root)),
                "expect_status": "REJECTED",
                "expect_code": bad_code,
                "case_count": bad_count,
            }
        )

    manifest = {
        "seed": 1,
        "pudding_commit": runner.PINNED_PUDDING_COMMIT,
        "entries": entries,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return validator, manifest


def run_cli(validator: Path, corpus_dir: Path, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "run_pudding_diff_fuzz.py"),
            "--plan-validator",
            str(validator),
            "--out-dir",
            str(corpus_dir),
            "--skip-generate",
            "--jobs",
            "2",
        ],
        capture_output=True,
        text=True,
        env=env,
    )


class TestRunPuddingDiffFuzzFailClosed(unittest.TestCase):
    def test_valid_seven_subcommand_corpus_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validator, _ = build_valid_corpus(root)
            proc = run_cli(validator, root)
            self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("PASS:", proc.stdout)

    def test_empty_entries_fails_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validator, manifest = build_valid_corpus(root)
            manifest["entries"] = []
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            proc = run_cli(validator, root)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("non-empty list", proc.stderr)

    def test_missing_any_of_seven_subcommands_fails_nonzero(self) -> None:
        for omitted in sorted(runner.REQUIRED_SUBCOMMANDS):
            with self.subTest(omitted=omitted):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    validator, manifest = build_valid_corpus(root)
                    manifest["entries"] = [
                        e for e in manifest["entries"] if e["subcommand"] != omitted
                    ]
                    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                    proc = run_cli(validator, root)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(omitted, proc.stderr)

    def test_missing_negative_control_for_any_subcommand_fails_nonzero(self) -> None:
        for sub in sorted(runner.REQUIRED_SUBCOMMANDS):
            with self.subTest(sub=sub):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    validator, manifest = build_valid_corpus(root)
                    manifest["entries"] = [
                        e
                        for e in manifest["entries"]
                        if not (e["subcommand"] == sub and e["expect_status"] == "REJECTED")
                    ]
                    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                    proc = run_cli(validator, root)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("negative-control REJECTED", proc.stderr)
                    self.assertIn(sub, proc.stderr)

    def test_missing_positive_entry_fails_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validator, manifest = build_valid_corpus(root)
            manifest["entries"] = [
                e
                for e in manifest["entries"]
                if not (e["subcommand"] == "check-plan" and e["expect_status"] == "ACCEPTED")
            ]
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            proc = run_cli(validator, root)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("positive ACCEPTED", proc.stderr)

    def test_zero_count_batch_fails_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validator, manifest = build_valid_corpus(root)
            for e in manifest["entries"]:
                if e["subcommand"] == "check-walnuts" and e["expect_status"] == "ACCEPTED":
                    e["case_count"] = 0
                    (root / e["path"]).write_text(
                        json.dumps({"schema": "v1", "cases": []}), encoding="utf-8"
                    )
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            proc = run_cli(validator, root)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("positive integer", proc.stderr)

    def test_empty_input_cases_with_nonzero_manifest_count_fails_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validator, manifest = build_valid_corpus(root)
            for e in manifest["entries"]:
                if e["subcommand"] == "check-cert" and e["expect_status"] == "ACCEPTED":
                    (root / e["path"]).write_text(
                        json.dumps({"schema": "v1", "cases": []}), encoding="utf-8"
                    )
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            proc = run_cli(validator, root)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("has 0 cases", proc.stderr)

    def test_mismatched_receipt_case_count_fails_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validator, _ = build_valid_corpus(root)
            proc = run_cli(validator, root, extra_env={"MOCK_MISMATCH_COUNT": "1"})
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("receipt case_count=", proc.stderr)

    def test_disallowed_expect_status_fails_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validator, manifest = build_valid_corpus(root)
            manifest["entries"][0]["expect_status"] = "VERIFIED"
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            proc = run_cli(validator, root)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("invalid expect_status", proc.stderr)

    def test_unknown_subcommand_fails_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validator, manifest = build_valid_corpus(root)
            manifest["entries"].append(
                {
                    "label": "bogus",
                    "subcommand": "check-bogus",
                    "coverage_tier": "production_backed",
                    "path": manifest["entries"][0]["path"],
                    "expect_status": "ACCEPTED",
                    "expect_code": None,
                    "case_count": 1,
                }
            )
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            proc = run_cli(validator, root)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("unsupported subcommand", proc.stderr)


if __name__ == "__main__":
    unittest.main()
