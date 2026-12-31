#!/usr/bin/env python3
"""Unit and smoke tests for `scripts/build_pgo.py`."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_pgo


class BuildPgoTests(unittest.TestCase):
    def test_default_profile_is_dist_unwind(self) -> None:
        args = build_pgo.build_arg_parser().parse_args([])
        self.assertEqual(args.profile, "dist")
        opt_in = build_pgo.build_arg_parser().parse_args(["--profile", "dist-bin"])
        self.assertEqual(opt_in.profile, "dist-bin")

    def test_encoded_rustflags_preserves_existing_and_handles_spaces(self) -> None:
        flag = "-Cprofile-generate=/tmp/my pgo dir/run 1"
        env = build_pgo.build_encoded_rustflags_env(
            {
                "CARGO_ENCODED_RUSTFLAGS": "-Copt-level=2",
                "RUSTFLAGS": "-Cshould-be-ignored",
            },
            [flag],
        )
        self.assertNotIn("RUSTFLAGS", env)
        self.assertEqual(
            env["CARGO_ENCODED_RUSTFLAGS"].split(build_pgo.ENCODED_RUSTFLAGS_SEP),
            ["-Copt-level=2", flag],
        )

    def test_encoded_rustflags_falls_back_to_rustflags_when_unset(self) -> None:
        flag = "-Cprofile-use=/tmp/dir with spaces/merged.profdata"
        env = build_pgo.build_encoded_rustflags_env(
            {"RUSTFLAGS": "-D warnings -C target-cpu=native"},
            [flag],
        )
        self.assertNotIn("RUSTFLAGS", env)
        self.assertEqual(
            env["CARGO_ENCODED_RUSTFLAGS"].split(build_pgo.ENCODED_RUSTFLAGS_SEP),
            ["-D", "warnings", "-C", "target-cpu=native", flag],
        )

    def test_encoded_rustflags_respects_empty_encoded_override(self) -> None:
        flag = "-Cprofile-generate=/tmp/pgo path/run"
        env = build_pgo.build_encoded_rustflags_env(
            {"CARGO_ENCODED_RUSTFLAGS": "", "RUSTFLAGS": "-Cignored"},
            [flag],
        )
        self.assertNotIn("RUSTFLAGS", env)
        self.assertEqual(
            env["CARGO_ENCODED_RUSTFLAGS"].split(build_pgo.ENCODED_RUSTFLAGS_SEP),
            [flag],
        )

    def test_main_preserves_preexisting_pgo_dir_and_handles_spaces_and_encoded_flags(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="pgo test root ") as td:
            root = Path(td)
            pgo_dir = root / "caller pgo dir"
            pgo_dir.mkdir()
            sentinel_file = pgo_dir / "keep_me.txt"
            sentinel_file.write_text("do not delete", encoding="utf-8")
            sentinel_subdir = pgo_dir / "nested"
            sentinel_subdir.mkdir()
            (sentinel_subdir / "important.dat").write_text("safe", encoding="utf-8")

            target_dir = root / "target with spaces"
            out_copy = root / "out copy" / "numenomics-bin"
            recorded_envs: list[tuple[list[str], dict[str, str]]] = []

            def fake_run_cmd(
                cmd: list[str],
                env: dict[str, str],
                cwd: Path,
                quiet: bool = False,
            ) -> None:
                del cwd, quiet
                recorded_envs.append((cmd, env.copy()))
                if cmd[:2] == ["cargo", "build"]:
                    prof = cmd[cmd.index("--profile") + 1]
                    ext = ".exe" if os.name == "nt" else ""
                    out_bin = (
                        target_dir / build_pgo.profile_subdir(prof) / f"numenomics{ext}"
                    )
                    out_bin.parent.mkdir(parents=True, exist_ok=True)
                    out_bin.write_bytes(b"fake-binary")
                elif "merge" in cmd:
                    merged_path = Path(cmd[cmd.index("-o") + 1])
                    merged_path.write_bytes(b"merged-profdata")

            def fake_train(
                binary: Path,
                corpus: dict[str, tuple[Path, Path]],
                env: dict[str, str],
                cwd: Path,
            ) -> None:
                del binary, corpus, cwd
                prof_pattern = Path(env["LLVM_PROFILE_FILE"])
                self.assertEqual(prof_pattern.parent.parent, pgo_dir.resolve())
                (prof_pattern.parent / "default_1_2.profraw").write_bytes(b"raw")

            with (
                mock.patch.dict(
                    os.environ,
                    {"CARGO_ENCODED_RUSTFLAGS": "-Copt-level=2"},
                    clear=False,
                ),
                mock.patch.object(
                    build_pgo,
                    "find_llvm_profdata",
                    return_value=Path("/usr/bin/llvm-profdata"),
                ),
                mock.patch.object(build_pgo, "run_cmd", side_effect=fake_run_cmd),
                mock.patch.object(
                    build_pgo, "run_training_workloads", side_effect=fake_train
                ),
            ):
                rc = build_pgo.main(
                    [
                        "--pgo-dir",
                        str(pgo_dir),
                        "--target-dir",
                        str(target_dir),
                        "--out-copy",
                        str(out_copy),
                    ]
                )

            self.assertEqual(rc, 0)
            # Pre-existing files in caller-supplied --pgo-dir survive completely intact.
            self.assertEqual(sentinel_file.read_text(encoding="utf-8"), "do not delete")
            self.assertEqual(
                (sentinel_subdir / "important.dat").read_text(encoding="utf-8"), "safe"
            )
            # Script-owned run subdir was cleaned up automatically.
            self.assertEqual(list(pgo_dir.glob("numenomics-pgo-run-*")), [])
            # Output binary copied cleanly.
            self.assertEqual(out_copy.read_bytes(), b"fake-binary")

            # Verify Stage 1 and Stage 4 Cargo invocations preserved existing
            # CARGO_ENCODED_RUSTFLAGS, removed RUSTFLAGS, and kept space-containing paths intact.
            cargo_calls = [
                (cmd, env)
                for cmd, env in recorded_envs
                if cmd[:2] == ["cargo", "build"]
            ]
            self.assertEqual(len(cargo_calls), 2)
            # Stage 4 defaulted to `--profile dist` (panic=unwind).
            self.assertEqual(
                cargo_calls[1][0][cargo_calls[1][0].index("--profile") + 1], "dist"
            )
            for idx, prefix in [(0, "-Cprofile-generate="), (1, "-Cprofile-use=")]:
                env = cargo_calls[idx][1]
                self.assertNotIn("RUSTFLAGS", env)
                parts = env["CARGO_ENCODED_RUSTFLAGS"].split(
                    build_pgo.ENCODED_RUSTFLAGS_SEP
                )
                self.assertEqual(parts[0], "-Copt-level=2")
                self.assertTrue(parts[1].startswith(prefix), parts)
                self.assertIn("caller pgo dir", parts[1])

    def test_main_cleans_only_run_dir_on_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pgo fail ") as td:
            root = Path(td)
            pgo_dir = root / "user dir"
            pgo_dir.mkdir()
            sentinel = pgo_dir / "precious.txt"
            sentinel.write_text("intact", encoding="utf-8")

            with (
                mock.patch.object(
                    build_pgo,
                    "find_llvm_profdata",
                    return_value=Path("/usr/bin/llvm-profdata"),
                ),
                mock.patch.object(
                    build_pgo, "run_cmd", side_effect=RuntimeError("boom")
                ),
                self.assertRaises(RuntimeError),
            ):
                build_pgo.main(["--pgo-dir", str(pgo_dir)])

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "intact")
            self.assertEqual(list(pgo_dir.glob("numenomics-pgo-run-*")), [])


if __name__ == "__main__":
    unittest.main()
