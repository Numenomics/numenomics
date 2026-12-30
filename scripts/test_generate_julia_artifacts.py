#!/usr/bin/env python3
"""Unit tests for `scripts/generate_julia_artifacts.py`."""

from __future__ import annotations

import io
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import generate_julia_artifacts as gja


def _git_hash_tree(tarball: pathlib.Path, workdir: pathlib.Path) -> str:
    workdir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball, "r:*") as tf:
        tf.extractall(workdir, filter="tar")
    env = {
        **os.environ,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }
    subprocess.run(["git", "init", "--quiet"], cwd=workdir, env=env, check=True)
    subprocess.run(["git", "add", "--all"], cwd=workdir, env=env, check=True)
    return subprocess.check_output(["git", "write-tree"], cwd=workdir, env=env, text=True).strip()


class GenerateJuliaArtifactsTests(unittest.TestCase):
    def test_self_check_passes(self) -> None:
        self.assertEqual(gja.run_self_check(), 0)

    def test_package_tarball_is_deterministic_and_matches_git_write_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            lib = root / "libnumenomics_ffi.so"
            lib.write_bytes(b"binary-bytes-12345")
            lic = root / "LICENSE"
            lic.write_text("Apache-2.0\n", encoding="utf-8")

            tb1 = root / "numenomics-ffi-v0.9.1-x86_64-unknown-linux-gnu.tar.gz"
            tb2 = root / "copy.tar.gz"
            gja.package_ffi_tarball(lib, lic, tb1)
            gja.package_ffi_tarball(lib, lic, tb2)

            self.assertEqual(tb1.read_bytes(), tb2.read_bytes())
            computed = gja.git_tree_sha1_from_tarball(tb1)
            expected = _git_hash_tree(tb1, root / "git_check")
            self.assertEqual(computed, expected)

    def test_git_tree_sha1_matches_git_with_exec_nested_and_sort_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            tar_path = root / "complex.tar.gz"
            with tarfile.open(tar_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
                files = [
                    ("./a-file", b"dash before slash\n", 0o644),
                    ("./a/exec.bin", b"\x00\x01\x02\x03", 0o755),
                    ("./a/plain.txt", b"plain\n", 0o644),
                    ("./z/deep/nested.so", b"nested-shared-lib", 0o755),
                ]
                for name, payload, mode in files:
                    info = tarfile.TarInfo(name=name)
                    info.size = len(payload)
                    info.mode = mode
                    tf.addfile(info, io.BytesIO(payload))
                sym = tarfile.TarInfo(name="./a/link")
                sym.type = tarfile.SYMTYPE
                sym.linkname = "plain.txt"
                tf.addfile(sym)

            self.assertEqual(
                gja.git_tree_sha1_from_tarball(tar_path),
                _git_hash_tree(tar_path, root / "git_complex"),
            )

    def test_generate_multi_platform_artifacts_toml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            lic = root / "LICENSE"
            lic.write_text("Apache-2.0\n", encoding="utf-8")

            targets = [
                ("x86_64-unknown-linux-gnu", "libnumenomics_ffi.so"),
                ("aarch64-unknown-linux-gnu", "libnumenomics_ffi.so"),
                ("aarch64-apple-darwin", "libnumenomics_ffi.dylib"),
                ("x86_64-pc-windows-msvc", "numenomics_ffi.dll"),
            ]
            for target, lib_name in targets:
                lib = root / f"{target}_{lib_name}"
                lib.write_bytes(f"payload-{target}".encode("utf-8"))
                out = root / f"numenomics-ffi-v0.9.1-{target}.tar.gz"
                gja.package_ffi_tarball(lib, lic, out, lib_name=lib_name)

            pairs = gja.discover_tarballs(root, "v0.9.1")
            self.assertEqual([t for t, _ in pairs], [t for t, _ in targets])

            toml_text = gja.generate_artifacts_toml(pairs, version_tag="v0.9.1")
            parsed = tomllib.loads(toml_text)
            entries = parsed["numenomics_ffi"]
            self.assertEqual(len(entries), 4)

            # Verify platform metadata (Linux has libc="glibc", macOS/Windows do not)
            by_os_arch = {(e["os"], e["arch"]): e for e in entries}
            self.assertEqual(by_os_arch[("linux", "x86_64")]["libc"], "glibc")
            self.assertEqual(by_os_arch[("linux", "aarch64")]["libc"], "glibc")
            self.assertNotIn("libc", by_os_arch[("macos", "aarch64")])
            self.assertNotIn("libc", by_os_arch[("windows", "x86_64")])

            for target, tb in pairs:
                plat = gja.TARGET_PLATFORMS[target]
                entry = by_os_arch[(plat["os"], plat["arch"])]
                self.assertEqual(entry["git-tree-sha1"], gja.git_tree_sha1_from_tarball(tb))
                self.assertEqual(entry["download"][0]["sha256"], gja.sha256_file(tb))
                self.assertEqual(
                    entry["download"][0]["url"],
                    f"https://github.com/Numenomics/numenomics/releases/download/v0.9.1/{tb.name}",
                )

    def test_base_url_override_for_file_scheme(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            lib = root / "libnumenomics_ffi.so"
            lib.write_bytes(b"ffi")
            lic = root / "LICENSE"
            lic.write_text("Apache-2.0\n", encoding="utf-8")
            tb = root / "numenomics-ffi-v0.9.0-x86_64-unknown-linux-gnu.tar.gz"
            gja.package_ffi_tarball(lib, lic, tb)

            toml_text = gja.generate_artifacts_toml(
                [("x86_64-unknown-linux-gnu", tb)],
                version_tag="v0.9.0",
                base_url=f"file://{root}",
            )
            parsed = tomllib.loads(toml_text)
            self.assertEqual(
                parsed["numenomics_ffi"][0]["download"][0]["url"],
                f"file://{tb}",
            )

    def test_prerelease_version_tag_parsing(self) -> None:
        tb = pathlib.Path("numenomics-ffi-v0.9.1-rc.1-aarch64-unknown-linux-gnu.tar.gz")
        self.assertEqual(
            gja.parse_tarball_target(tb, "v0.9.1-rc.1"),
            "aarch64-unknown-linux-gnu",
        )

    def test_unsafe_tar_member_paths_rejected(self) -> None:
        bad_names = [
            "../escape.txt",
            "foo/../../escape.txt",
            "foo\\..\\..\\escape.txt",
            "/etc/passwd",
            "\\windows\\system32\\evil.dll",
            "C:/evil.dll",
            "C:\\evil.dll",
            "./C:/evil.dll",
        ]
        for bad_name in bad_names:
            with self.subTest(bad_name=bad_name):
                with tempfile.TemporaryDirectory() as tmp:
                    bad_tar = pathlib.Path(tmp) / "bad.tar.gz"
                    with tarfile.open(bad_tar, "w:gz") as tf:
                        info = tarfile.TarInfo(name=bad_name)
                        info.size = 3
                        tf.addfile(info, io.BytesIO(b"bad"))
                    with self.assertRaises(ValueError):
                        gja.git_tree_sha1_from_tarball(bad_tar)

    def test_unsafe_symlink_targets_rejected_and_safe_relative_accepted(self) -> None:
        unsafe_targets = [
            "",
            "/etc/passwd",
            "\\windows\\win.ini",
            "C:/Windows/win.ini",
            "C:\\Windows\\win.ini",
            "../../escape",
            "../escape",
        ]
        for target in unsafe_targets:
            with self.subTest(target=target):
                with tempfile.TemporaryDirectory() as tmp:
                    bad_tar = pathlib.Path(tmp) / "bad_sym.tar.gz"
                    with tarfile.open(bad_tar, "w:gz") as tf:
                        sym = tarfile.TarInfo(name="link")
                        sym.type = tarfile.SYMTYPE
                        sym.linkname = target
                        tf.addfile(sym)
                    with self.assertRaises(ValueError):
                        gja.git_tree_sha1_from_tarball(bad_tar)

        # Safe relative symlink inside a subdirectory pointing up to sibling in archive root
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ok_tar = root / "ok_sym.tar.gz"
            with tarfile.open(ok_tar, "w:gz", format=tarfile.PAX_FORMAT) as tf:
                finfo = tarfile.TarInfo(name="target.txt")
                finfo.size = 2
                finfo.mode = 0o644
                tf.addfile(finfo, io.BytesIO(b"ok"))
                sym = tarfile.TarInfo(name="sub/link")
                sym.type = tarfile.SYMTYPE
                sym.linkname = "../target.txt"
                tf.addfile(sym)
            self.assertEqual(
                gja.git_tree_sha1_from_tarball(ok_tar),
                _git_hash_tree(ok_tar, root / "git_ok_sym"),
            )

    def test_invalid_lib_names_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            lib = root / "libnumenomics_ffi.so"
            lib.write_bytes(b"ffi")
            lic = root / "LICENSE"
            lic.write_text("Apache-2.0\n", encoding="utf-8")
            out = root / "out.tar.gz"

            for bad in ["", ".", "..", "sub/lib.so", "sub\\lib.so", "../lib.so", "C:lib.dll", "LICENSE", "lib\x00.so"]:
                with self.subTest(lib_name=bad):
                    with self.assertRaises(ValueError):
                        gja.package_ffi_tarball(lib, lic, out, lib_name=bad)

    def test_chained_symlink_escape_cycle_and_nul_rejected(self) -> None:
        # (a) Chained symlink escape: `alias -> .` followed by `link -> alias/../outside`
        with tempfile.TemporaryDirectory() as tmp:
            tar_path = pathlib.Path(tmp) / "chained_escape.tar.gz"
            with tarfile.open(tar_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
                s1 = tarfile.TarInfo(name="alias")
                s1.type = tarfile.SYMTYPE
                s1.linkname = "."
                tf.addfile(s1)
                s2 = tarfile.TarInfo(name="link")
                s2.type = tarfile.SYMTYPE
                s2.linkname = "alias/../outside"
                tf.addfile(s2)
            with self.assertRaises(ValueError):
                gja.git_tree_sha1_from_tarball(tar_path)

        # (b) Symlink cycle (`a -> b`, `b -> a`) and self-cycle (`self -> self`)
        for pairs in [[("a", "b"), ("b", "a")], [("self", "self")], [("grow", "grow/sub")]]:
            with self.subTest(cycle=pairs):
                with tempfile.TemporaryDirectory() as tmp:
                    tar_path = pathlib.Path(tmp) / "cycle.tar.gz"
                    with tarfile.open(tar_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
                        for name, target in pairs:
                            s = tarfile.TarInfo(name=name)
                            s.type = tarfile.SYMTYPE
                            s.linkname = target
                            tf.addfile(s)
                    with self.assertRaises(ValueError):
                        gja.git_tree_sha1_from_tarball(tar_path)

        # (c) NUL byte in member path or symlink target (tested directly & via PAX headers)
        with self.assertRaises(ValueError):
            gja._normalize_tar_path("bad\x00name.so")
        with self.assertRaises(ValueError):
            gja._validate_symlink_syntax(["link"], "target\x00evil")
        with tempfile.TemporaryDirectory() as tmp:
            tar_path = pathlib.Path(tmp) / "nul_sym.tar.gz"
            with tarfile.open(tar_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
                s = tarfile.TarInfo(name="link")
                s.type = tarfile.SYMTYPE
                s.linkname = "foo"
                s.pax_headers = {"linkpath": "foo\x00bar"}
                tf.addfile(s)
            with self.assertRaises(ValueError):
                gja.git_tree_sha1_from_tarball(tar_path)
        with tempfile.TemporaryDirectory() as tmp:
            tar_path = pathlib.Path(tmp) / "nul_path.tar.gz"
            with tarfile.open(tar_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
                info = tarfile.TarInfo(name="bad")
                info.size = 3
                info.pax_headers = {"path": "bad\x00name.so"}
                tf.addfile(info, io.BytesIO(b"bad"))
            with self.assertRaises(ValueError):
                gja.git_tree_sha1_from_tarball(tar_path)

        # (d) Directory entry traversing through a symlinked parent rejected
        with tempfile.TemporaryDirectory() as tmp:
            tar_path = pathlib.Path(tmp) / "dir_under_sym.tar.gz"
            with tarfile.open(tar_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
                s = tarfile.TarInfo(name="alias")
                s.type = tarfile.SYMTYPE
                s.linkname = "."
                tf.addfile(s)
                d = tarfile.TarInfo(name="alias/subdir")
                d.type = tarfile.DIRTYPE
                tf.addfile(d)
            with self.assertRaises(ValueError):
                gja.git_tree_sha1_from_tarball(tar_path)


if __name__ == "__main__":
    unittest.main()
