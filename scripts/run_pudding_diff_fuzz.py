#!/usr/bin/env python3
"""Offline Layer-2 Lean<->Rust Differential Fuzzing & `--plan-json` Gate.

Generates deterministic + seeded fuzz corpora directly from the REAL Rust
implementations (`numenomics-kernels`, `numenomics-algo`, `numenomics-passes`,
`numenomics-cert`, `numenomics-cli`) and validates every positive and
negative-control artifact against `Numenomics/pudding`'s Lean 4
`plan_validator` binary across:

  - check-plan
  - check-rewrite
  - check-contract
  - check-walnuts
  - check-cert
  - check-structural
  - check-sampler-gates

Zero runtime overhead (0 ns on the sampling hot path).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

PINNED_PUDDING_COMMIT = "7693f8fb54c0c33fd9b522668e22d3805ab8a59d"


def run_generator(repo_root: Path, out_dir: Path, seed: int, generator_bin: Path | None) -> None:
    if generator_bin is not None:
        cmd = [str(generator_bin), "--out-dir", str(out_dir), "--seed", str(seed)]
    else:
        cmd = [
            "cargo",
            "run",
            "--locked",
            "-p",
            "numenomics-cli",
            "--example",
            "pudding_diff_fuzz",
            "--",
            "--out-dir",
            str(out_dir),
            "--seed",
            str(seed),
        ]
    env = os.environ.copy()
    env["CARGO_INCREMENTAL"] = "0"
    proc = subprocess.run(cmd, cwd=repo_root, env=env, text=True)
    if proc.returncode != 0:
        sys.exit(f"ERROR: Rust differential fuzz generator failed (exit {proc.returncode})")


def check_one(validator_bin: Path, out_dir: Path, entry: dict) -> tuple[dict, str | None]:
    subcommand = entry["subcommand"]
    file_path = out_dir / entry["path"]
    expect_status = entry["expect_status"]
    expect_code = entry.get("expect_code")
    expect_rc = 0 if expect_status == "ACCEPTED" else 1

    proc = subprocess.run(
        [str(validator_bin), subcommand, str(file_path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != expect_rc:
        return (
            entry,
            f"FAIL [{entry['label']}]: expected exit {expect_rc}, got {proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
    try:
        receipt = json.loads(proc.stdout)
    except Exception as exc:
        return (
            entry,
            f"FAIL [{entry['label']}]: invalid JSON receipt ({exc}):\n{proc.stdout}",
        )

    status = receipt.get("status")
    if status != expect_status or status == "VERIFIED":
        return (
            entry,
            f"FAIL [{entry['label']}]: expected status={expect_status!r}, got {status!r}",
        )

    for key in ("proved_if_assumptions_hold", "assumed", "claimed_by_optimizer", "errors"):
        if key not in receipt or not isinstance(receipt[key], list):
            return (
                entry,
                f"FAIL [{entry['label']}]: receipt missing required list field {key!r}",
            )

    if expect_rc == 0 and receipt["errors"]:
        return (
            entry,
            f"FAIL [{entry['label']}]: ACCEPTED receipt has non-empty errors: {receipt['errors']}",
        )
    if expect_code is not None:
        codes = [e.get("code") for e in receipt["errors"]]
        if expect_code not in codes:
            return (
                entry,
                f"FAIL [{entry['label']}]: expected error code {expect_code!r}, got {codes!r}",
            )

    return entry, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan-validator",
        type=Path,
        required=True,
        help="Path to compiled pudding `plan_validator` binary",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to Numenomics/numenomics repository root",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory for generated JSON artifacts (default: temporary directory)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0x5EED_CAFE_2026_0100,
        help="Deterministic PRNG seed for fuzz cases",
    )
    parser.add_argument(
        "--generator-bin",
        type=Path,
        default=None,
        help="Optional pre-built pudding_diff_fuzz binary (skips `cargo run`)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Parallel worker threads for plan_validator invocations",
    )
    args = parser.parse_args()

    validator_bin = args.plan_validator.resolve()
    if not validator_bin.is_file() or not os.access(validator_bin, os.X_OK):
        sys.exit(f"ERROR: plan_validator binary not found or not executable: {validator_bin}")

    t0 = time.monotonic()
    temp_ctx = None
    if args.out_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="pudding_diff_fuzz_")
        out_dir = Path(temp_ctx.name)
    else:
        out_dir = args.out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

    try:
        run_generator(args.repo_root.resolve(), out_dir, args.seed, args.generator_bin)
        manifest_path = out_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("pudding_commit") != PINNED_PUDDING_COMMIT:
            sys.exit(
                f"ERROR: manifest pudding_commit={manifest.get('pudding_commit')!r} "
                f"!= pinned {PINNED_PUDDING_COMMIT!r}"
            )

        entries = manifest["entries"]
        failures: list[str] = []
        accepted_cases: dict[str, int] = defaultdict(int)
        accepted_files: dict[str, int] = defaultdict(int)
        rejected_files: dict[str, int] = defaultdict(int)
        rejected_cases: dict[str, int] = defaultdict(int)

        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futures = [pool.submit(check_one, validator_bin, out_dir, e) for e in entries]
            for fut in futures:
                entry, err = fut.result()
                if err is not None:
                    failures.append(err)
                else:
                    sub = entry["subcommand"]
                    if entry["expect_status"] == "ACCEPTED":
                        accepted_files[sub] += 1
                        accepted_cases[sub] += int(entry["case_count"])
                    else:
                        rejected_files[sub] += 1
                        rejected_cases[sub] += int(entry["case_count"])

        if failures:
            for msg in failures:
                sys.stderr.write(msg + "\n")
            return 1

        elapsed = time.monotonic() - t0
        print(
            f"PASS: Lean<->Rust pudding@{PINNED_PUDDING_COMMIT[:8]} differential fuzzing "
            f"verified in {elapsed:.2f}s (seed={args.seed})"
        )
        all_subs = sorted(set(accepted_files) | set(rejected_files))
        total_acc_cases = 0
        total_rej_files = 0
        for sub in all_subs:
            ac = accepted_cases[sub]
            af = accepted_files[sub]
            rf = rejected_files[sub]
            rc = rejected_cases[sub]
            total_acc_cases += ac
            total_rej_files += rf
            print(
                f"  {sub:<20} ACCEPTED: {ac:>4} case(s) across {af:>2} file(s)  |  "
                f"negative-control REJECTED: {rf:>2} file(s) ({rc:>2} case(s))"
            )
        print(
            f"  {'TOTAL':<20} ACCEPTED: {total_acc_cases:>4} case(s)  |  "
            f"negative-control REJECTED: {total_rej_files:>2} file(s)"
        )
        return 0
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
