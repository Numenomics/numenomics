#!/usr/bin/env python3
"""Unit tests for `.github/scripts/ci_changes.py`."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ci_changes

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def _fake_metadata(root: pathlib.Path) -> str:
    packages = [
        {
            "name": "numenomics-core",
            "manifest_path": str(root / "crates/numenomics-core/Cargo.toml"),
            "dependencies": [],
        },
        {
            "name": "numenomics-passes",
            "manifest_path": str(root / "crates/numenomics-passes/Cargo.toml"),
            "dependencies": [{"name": "numenomics-core"}],
        },
        {
            "name": "numenomics-cli",
            "manifest_path": str(root / "crates/numenomics-cli/Cargo.toml"),
            "dependencies": [{"name": "numenomics-passes"}],
        },
        {
            "name": "numenomics-gpu",
            "manifest_path": str(root / "crates/numenomics-gpu/Cargo.toml"),
            "dependencies": [{"name": "numenomics-core"}],
        },
        {
            "name": "numenomics-wasm",
            "manifest_path": str(root / "bindings/numenomics-wasm/Cargo.toml"),
            "dependencies": [
                {"name": "numenomics-core"},
                {"name": "numenomics-passes"},
            ],
        },
    ]
    return json.dumps({"packages": packages})


def _compute_for_changed_paths(changed_paths: list[str]) -> dict[str, bool]:
    metadata_json = _fake_metadata(REPO_ROOT)

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:1] == ["git"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="\n".join(changed_paths) + "\n", stderr=""
            )
        if cmd[:2] == ["cargo", "metadata"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=metadata_json, stderr="")
        raise AssertionError(f"Unexpected subprocess call: {cmd}")

    with mock.patch.object(ci_changes.subprocess, "run", side_effect=fake_run):
        return ci_changes.compute_flags(REPO_ROOT, "base123", "pull_request")


class CiChangesRoutingTests(unittest.TestCase):
    def test_python_binding_only_triggers_bindings_and_test_ppl(self) -> None:
        flags = _compute_for_changed_paths(["bindings/numenomics-py/numenomics/ppl.py"])
        self.assertTrue(flags["bindings"])
        self.assertTrue(flags["test_ppl"])
        self.assertFalse(flags["lint"])
        self.assertFalse(flags["msrv"])
        self.assertFalse(flags["test_workspace"])
        self.assertFalse(flags["wasm"])
        self.assertFalse(flags["miri"])

    def test_r_binding_only_triggers_bindings_and_test_ppl(self) -> None:
        flags = _compute_for_changed_paths(["bindings/numenomics-r/R/ppl.R"])
        self.assertTrue(flags["bindings"])
        self.assertTrue(flags["test_ppl"])
        self.assertFalse(flags["lint"])
        self.assertFalse(flags["msrv"])
        self.assertFalse(flags["test_workspace"])
        self.assertFalse(flags["wasm"])
        self.assertFalse(flags["miri"])

    def test_wasm_binding_only_triggers_wasm_workspace_and_test_ppl(self) -> None:
        flags = _compute_for_changed_paths(["bindings/numenomics-wasm/src/ppl.rs"])
        self.assertTrue(flags["test_ppl"])
        self.assertTrue(flags["wasm"])
        self.assertTrue(flags["test_workspace"])
        self.assertTrue(flags["lint"])
        self.assertTrue(flags["msrv"])
        self.assertFalse(flags["bindings"])
        self.assertFalse(flags["test_cascade"])
        self.assertFalse(flags["test_algo"])
        self.assertFalse(flags["miri"])

    def test_unrelated_crate_does_not_trigger_test_ppl(self) -> None:
        flags = _compute_for_changed_paths(["crates/numenomics-gpu/src/lib.rs"])
        self.assertFalse(flags["test_ppl"])
        self.assertTrue(flags["test_workspace"])
        self.assertTrue(flags["miri"])
        self.assertTrue(flags["lint"])

    def test_ci_changes_test_file_triggers_lint_only(self) -> None:
        flags = _compute_for_changed_paths([".github/scripts/test_ci_changes.py"])
        self.assertTrue(flags["lint"])
        self.assertFalse(flags["test_ppl"])
        self.assertFalse(flags["test_workspace"])
        self.assertFalse(flags["bindings"])
        self.assertFalse(flags["wasm"])


if __name__ == "__main__":
    unittest.main()
