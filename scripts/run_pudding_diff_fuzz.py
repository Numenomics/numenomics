#!/usr/bin/env python3
"""Offline Layer-2 Lean<->Rust Differential Fuzzing & `--plan-json` Gate.

Generates deterministic + seeded fuzz corpora directly from the Rust
implementations (`numenomics-kernels`, `numenomics-algo`, `numenomics-passes`,
`numenomics-cert`, `numenomics-cli`) and validates every positive and
negative-control artifact against `Numenomics/pudding`'s Lean 4
`plan_validator` binary across all 7 required subcommands:

  - check-plan
  - check-rewrite
  - check-contract
  - check-walnuts
  - check-cert
  - check-structural
  - check-sampler-gates

Fail-closed invariants enforced:
  - Non-empty manifest pinned to `PINNED_PUDDING_COMMIT`.
  - Strict allowlists for subcommands, `expect_status` (`ACCEPTED` / `REJECTED`),
    and `coverage_tier` (`production_backed` / `spec_conformance`).
  - Positive case counts on every entry, cross-checked against actual input batch
    sizes AND `plan_validator` receipt `case_count` / `results` lengths.
  - Mandatory coverage of ALL 7 subcommands with BOTH `>= 1` `ACCEPTED` and
    `>= 1` negative-control `REJECTED` entry for every subcommand.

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

PINNED_PUDDING_COMMIT = "8c71b251326b3822e9315233c6a683b9f505a550"

REQUIRED_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "check-cert",
        "check-contract",
        "check-plan",
        "check-rewrite",
        "check-sampler-gates",
        "check-structural",
        "check-walnuts",
    }
)

BATCH_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "check-cert",
        "check-sampler-gates",
        "check-structural",
        "check-walnuts",
    }
)

ALLOWED_EXPECT_STATUSES: frozenset[str] = frozenset({"ACCEPTED", "REJECTED"})
ALLOWED_COVERAGE_TIERS: frozenset[str] = frozenset({"production_backed", "spec_conformance"})
PRE_BATCH_ERROR_CODES: frozenset[str] = frozenset({"PARSE_ERROR", "IO_ERROR"})


def is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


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


def validate_manifest(manifest: object, out_dir: Path) -> tuple[list[dict], dict[int, int]]:
    """Validates manifest schema and fail-closed coverage invariants.

    Returns `(entries, actual_input_counts_by_index)` or raises `ValueError`.
    """
    if not isinstance(manifest, dict):
        raise ValueError("manifest root must be a JSON object")

    commit = manifest.get("pudding_commit")
    if commit != PINNED_PUDDING_COMMIT:
        raise ValueError(
            f"manifest pudding_commit={commit!r} != pinned {PINNED_PUDDING_COMMIT!r}"
        )

    entries = manifest.get("entries")
    if not isinstance(entries, list) or len(entries) == 0:
        raise ValueError("manifest `entries` must be a non-empty list")

    accepted_by_sub: dict[str, int] = defaultdict(int)
    rejected_by_sub: dict[str, int] = defaultdict(int)
    actual_counts: dict[int, int] = {}

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"manifest entry[{idx}] must be an object")

        label = entry.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"manifest entry[{idx}] missing non-empty `label`")

        sub = entry.get("subcommand")
        if not isinstance(sub, str) or sub not in REQUIRED_SUBCOMMANDS:
            raise ValueError(
                f"manifest entry[{idx}] ({label}): unsupported subcommand {sub!r} "
                f"(allowed: {sorted(REQUIRED_SUBCOMMANDS)})"
            )

        expect_status = entry.get("expect_status")
        if not isinstance(expect_status, str) or expect_status not in ALLOWED_EXPECT_STATUSES:
            raise ValueError(
                f"manifest entry[{idx}] ({label}): invalid expect_status {expect_status!r} "
                f"(allowed: {sorted(ALLOWED_EXPECT_STATUSES)})"
            )

        tier = entry.get("coverage_tier")
        if not isinstance(tier, str) or tier not in ALLOWED_COVERAGE_TIERS:
            raise ValueError(
                f"manifest entry[{idx}] ({label}): invalid coverage_tier {tier!r} "
                f"(allowed: {sorted(ALLOWED_COVERAGE_TIERS)})"
            )

        case_count = entry.get("case_count")
        if not is_positive_int(case_count):
            raise ValueError(
                f"manifest entry[{idx}] ({label}): case_count must be a positive integer, got {case_count!r}"
            )

        rel_path = entry.get("path")
        if not isinstance(rel_path, str) or not rel_path:
            raise ValueError(f"manifest entry[{idx}] ({label}): missing non-empty `path`")
        file_path = out_dir / rel_path
        if not file_path.is_file():
            raise ValueError(
                f"manifest entry[{idx}] ({label}): artifact file not found: {file_path}"
            )

        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(
                f"manifest entry[{idx}] ({label}): failed to parse JSON artifact {rel_path}: {exc}"
            ) from exc

        if sub in BATCH_SUBCOMMANDS:
            if isinstance(payload, dict) and isinstance(payload.get("cases"), list):
                actual_count = len(payload["cases"])
            elif isinstance(payload, list):
                actual_count = len(payload)
            else:
                raise ValueError(
                    f"manifest entry[{idx}] ({label}): batch artifact {rel_path} missing `cases` array"
                )
            if actual_count <= 0:
                raise ValueError(
                    f"manifest entry[{idx}] ({label}): batch artifact {rel_path} has 0 cases"
                )
            if actual_count != case_count:
                raise ValueError(
                    f"manifest entry[{idx}] ({label}): manifest case_count={case_count} "
                    f"!= actual input batch size {actual_count} in {rel_path}"
                )
            actual_counts[idx] = actual_count
        else:
            if case_count != 1:
                raise ValueError(
                    f"manifest entry[{idx}] ({label}): single-artifact subcommand {sub!r} "
                    f"must have case_count == 1, got {case_count}"
                )
            actual_counts[idx] = 1

        if expect_status == "ACCEPTED":
            accepted_by_sub[sub] += 1
        else:
            rejected_by_sub[sub] += 1

    missing_subs = sorted(REQUIRED_SUBCOMMANDS - (set(accepted_by_sub) | set(rejected_by_sub)))
    if missing_subs:
        raise ValueError(f"manifest missing required subcommand(s): {missing_subs}")

    missing_accepted = sorted(s for s in REQUIRED_SUBCOMMANDS if accepted_by_sub[s] < 1)
    if missing_accepted:
        raise ValueError(
            f"manifest missing positive ACCEPTED entry for subcommand(s): {missing_accepted}"
        )

    missing_rejected = sorted(s for s in REQUIRED_SUBCOMMANDS if rejected_by_sub[s] < 1)
    if missing_rejected:
        raise ValueError(
            f"manifest missing negative-control REJECTED entry for subcommand(s): {missing_rejected}"
        )

    return entries, actual_counts


def check_one(
    validator_bin: Path, out_dir: Path, entry: dict, actual_input_count: int
) -> tuple[dict, int, str | None]:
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
            actual_input_count,
            f"FAIL [{entry['label']}]: expected exit {expect_rc}, got {proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
    try:
        receipt = json.loads(proc.stdout)
    except Exception as exc:
        return (
            entry,
            actual_input_count,
            f"FAIL [{entry['label']}]: invalid JSON receipt ({exc}):\n{proc.stdout}",
        )

    status = receipt.get("status")
    if status != expect_status or status == "VERIFIED":
        return (
            entry,
            actual_input_count,
            f"FAIL [{entry['label']}]: expected status={expect_status!r}, got {status!r}",
        )

    for key in ("proved_if_assumptions_hold", "assumed", "claimed_by_optimizer", "errors"):
        if key not in receipt or not isinstance(receipt[key], list):
            return (
                entry,
                actual_input_count,
                f"FAIL [{entry['label']}]: receipt missing required list field {key!r}",
            )

    if expect_rc == 0 and receipt["errors"]:
        return (
            entry,
            actual_input_count,
            f"FAIL [{entry['label']}]: ACCEPTED receipt has non-empty errors: {receipt['errors']}",
        )
    if expect_rc != 0 and not receipt["errors"]:
        return (
            entry,
            actual_input_count,
            f"FAIL [{entry['label']}]: REJECTED receipt has empty errors list",
        )
    if expect_code is not None:
        codes = [e.get("code") for e in receipt["errors"]]
        if expect_code not in codes:
            return (
                entry,
                actual_input_count,
                f"FAIL [{entry['label']}]: expected error code {expect_code!r}, got {codes!r}",
            )

    # Cross-check batch receipt counts against actual input batch sizes (not just trusting manifest).
    if subcommand in BATCH_SUBCOMMANDS:
        error_codes = {e.get("code") for e in receipt["errors"] if isinstance(e, dict)}
        is_pre_batch_reject = expect_rc != 0 and bool(error_codes & PRE_BATCH_ERROR_CODES)
        if not is_pre_batch_reject:
            rc_count = receipt.get("case_count")
            if not is_positive_int(rc_count):
                return (
                    entry,
                    actual_input_count,
                    f"FAIL [{entry['label']}]: batch receipt missing positive integer `case_count`, got {rc_count!r}",
                )
            if rc_count != actual_input_count:
                return (
                    entry,
                    actual_input_count,
                    f"FAIL [{entry['label']}]: receipt case_count={rc_count} != actual input batch size {actual_input_count}",
                )
            results = receipt.get("results")
            if not isinstance(results, list) or len(results) != actual_input_count:
                got_len = len(results) if isinstance(results, list) else type(results).__name__
                return (
                    entry,
                    actual_input_count,
                    f"FAIL [{entry['label']}]: receipt `results` length ({got_len}) != actual input batch size {actual_input_count}",
                )

    return entry, actual_input_count, None


def verify_corpus(
    validator_bin: Path, out_dir: Path, jobs: int
) -> tuple[int, dict[str, dict[str, int]], list[str]]:
    """Validates `out_dir/manifest.json` and runs `validator_bin` on every entry.

    Returns `(exit_code, summary_counts, errors)`.
    """
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return 1, {}, [f"ERROR: manifest not found: {manifest_path}"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries, actual_counts = validate_manifest(manifest, out_dir)
    except Exception as exc:
        return 1, {}, [f"ERROR: manifest validation failed: {exc}"]

    failures: list[str] = []
    summary: dict[str, dict[str, int]] = {
        sub: {
            "accepted_cases": 0,
            "accepted_files": 0,
            "rejected_cases": 0,
            "rejected_files": 0,
            "production_accepted_cases": 0,
            "spec_accepted_cases": 0,
        }
        for sub in sorted(REQUIRED_SUBCOMMANDS)
    }

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = [
            pool.submit(check_one, validator_bin, out_dir, entry, actual_counts[idx])
            for idx, entry in enumerate(entries)
        ]
        for fut in futures:
            entry, verified_count, err = fut.result()
            if err is not None:
                failures.append(err)
                continue
            sub = entry["subcommand"]
            tier = entry["coverage_tier"]
            if entry["expect_status"] == "ACCEPTED":
                summary[sub]["accepted_files"] += 1
                summary[sub]["accepted_cases"] += verified_count
                if tier == "production_backed":
                    summary[sub]["production_accepted_cases"] += verified_count
                else:
                    summary[sub]["spec_accepted_cases"] += verified_count
            else:
                summary[sub]["rejected_files"] += 1
                summary[sub]["rejected_cases"] += verified_count

    if failures:
        return 1, summary, failures

    # Final post-execution coverage assertion across all 7 required subcommands.
    for sub in sorted(REQUIRED_SUBCOMMANDS):
        if summary[sub]["accepted_cases"] < 1 or summary[sub]["rejected_files"] < 1:
            failures.append(
                f"ERROR: incomplete verified coverage for {sub!r}: "
                f"accepted_cases={summary[sub]['accepted_cases']}, "
                f"rejected_files={summary[sub]['rejected_files']}"
            )
    if failures:
        return 1, summary, failures

    return 0, summary, []


def main(argv: list[str] | None = None) -> int:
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
        "--skip-generate",
        action="store_true",
        help="Validate an existing `--out-dir` manifest without invoking the Rust generator",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Parallel worker threads for plan_validator invocations",
    )
    args = parser.parse_args(argv)

    validator_bin = args.plan_validator.resolve()
    if not validator_bin.is_file() or not os.access(validator_bin, os.X_OK):
        sys.exit(f"ERROR: plan_validator binary not found or not executable: {validator_bin}")

    t0 = time.monotonic()
    temp_ctx = None
    if args.out_dir is None:
        if args.skip_generate:
            sys.exit("ERROR: `--skip-generate` requires `--out-dir`")
        temp_ctx = tempfile.TemporaryDirectory(prefix="pudding_diff_fuzz_")
        out_dir = Path(temp_ctx.name)
    else:
        out_dir = args.out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

    try:
        if not args.skip_generate:
            run_generator(args.repo_root.resolve(), out_dir, args.seed, args.generator_bin)

        rc, summary, failures = verify_corpus(validator_bin, out_dir, args.jobs)
        if rc != 0:
            for msg in failures:
                sys.stderr.write(msg + "\n")
            return rc

        elapsed = time.monotonic() - t0
        print(
            f"PASS: Lean<->Rust pudding@{PINNED_PUDDING_COMMIT[:8]} differential fuzzing "
            f"verified in {elapsed:.2f}s (seed={args.seed})"
        )
        total_acc_cases = 0
        total_prod_cases = 0
        total_spec_cases = 0
        total_rej_files = 0
        for sub in sorted(REQUIRED_SUBCOMMANDS):
            s = summary[sub]
            ac = s["accepted_cases"]
            af = s["accepted_files"]
            rf = s["rejected_files"]
            rc_cases = s["rejected_cases"]
            pc = s["production_accepted_cases"]
            sc = s["spec_accepted_cases"]
            total_acc_cases += ac
            total_prod_cases += pc
            total_spec_cases += sc
            total_rej_files += rf
            print(
                f"  {sub:<20} ACCEPTED: {ac:>4} case(s) [prod={pc:>3}, spec={sc:>3}] across {af:>2} file(s)  |  "
                f"negative-control REJECTED: {rf:>2} file(s) ({rc_cases:>2} case(s))"
            )
        print(
            f"  {'TOTAL':<20} ACCEPTED: {total_acc_cases:>4} case(s) [prod={total_prod_cases:>3}, spec={total_spec_cases:>3}]  |  "
            f"negative-control REJECTED: {total_rej_files:>2} file(s)"
        )
        return 0
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
