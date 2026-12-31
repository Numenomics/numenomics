#!/usr/bin/env python3
"""Profile-Guided Optimization (PGO) build pipeline for Numenomics native binaries.

Runs a 4-stage PGO build using rustc's bundled `llvm-profdata` (matching LLVM version):
  1. Instrument: build `numenomics` with `-Cprofile-generate=<pgo-dir>` (`CARGO_INCREMENTAL=0`).
  2. Train:      execute a self-contained multi-shape PPL + Cascade + NUTS + IR corpus
                 (low-D hierarchical, medium-D nonlinear transcendental, GP/Cholesky,
                 high-D regression, plus `check`, `explain`, `bench`, `optimize`, `laplace`).
  3. Merge:      combine `.profraw` files via `llvm-profdata merge`.
  4. Optimize:   rebuild target binary(s) with `-Cprofile-use=<merged.profdata>` under
                 `--profile dist` (default, `panic = "unwind"`, safe for `numenomics mcp`
                 and `stan_lift` `catch_unwind` isolation) or opt-in `--profile dist-bin`
                 (`panic = "abort"`, standalone batch CLI only).

Usage:
  python3 scripts/build_pgo.py
  python3 scripts/build_pgo.py --profile dist --out-copy /tmp/numenomics-pgo
  python3 scripts/build_pgo.py --profile dist-bin --out-copy /tmp/numenomics-batch-pgo
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TRAIN_SEEDS = [701, 702]
ENCODED_RUSTFLAGS_SEP = "\x1f"


def build_encoded_rustflags_env(
    base_env: dict[str, str], extra_flags: list[str]
) -> dict[str, str]:
    """Append rustc flags via `CARGO_ENCODED_RUSTFLAGS` (safe with spaces & existing flags).

    Cargo ignores `RUSTFLAGS` whenever `CARGO_ENCODED_RUSTFLAGS` is set, and splits
    `RUSTFLAGS` on whitespace (breaking profile paths that contain spaces). This helper
    preserves existing flags from `CARGO_ENCODED_RUSTFLAGS` (matching Cargo precedence)
    or falls back to `shlex.split(RUSTFLAGS)`, appends `extra_flags` as individual
    `\\x1f`-delimited arguments, and removes `RUSTFLAGS` from the returned env.
    """
    env = base_env.copy()
    existing_encoded = env.get("CARGO_ENCODED_RUSTFLAGS")
    if existing_encoded is not None:
        flags = (
            existing_encoded.split(ENCODED_RUSTFLAGS_SEP) if existing_encoded else []
        )
    else:
        existing_plain = env.get("RUSTFLAGS", "").strip()
        flags = shlex.split(existing_plain) if existing_plain else []
    flags.extend(extra_flags)
    env["CARGO_ENCODED_RUSTFLAGS"] = ENCODED_RUSTFLAGS_SEP.join(flags)
    env.pop("RUSTFLAGS", None)
    return env


def prepare_pgo_run_dir(pgo_base_dir: Path) -> Path:
    """Create a unique script-owned run directory inside `pgo_base_dir` without wiping it."""
    pgo_base_dir.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="numenomics-pgo-run-", dir=pgo_base_dir))


def find_llvm_profdata() -> Path:
    """Locate rustc's bundled `llvm-profdata` first so LLVM versions match exactly."""
    sysroot = subprocess.check_output(
        ["rustc", "--print", "sysroot"], text=True
    ).strip()
    vv = subprocess.check_output(["rustc", "-vV"], text=True)
    host = None
    for line in vv.splitlines():
        if line.startswith("host:"):
            host = line.split(":", 1)[1].strip()
            break
    if host:
        ext = ".exe" if os.name == "nt" else ""
        bundled = (
            Path(sysroot) / "lib" / "rustlib" / host / "bin" / f"llvm-profdata{ext}"
        )
        if bundled.is_file():
            return bundled
    found = shutil.which("llvm-profdata")
    if found:
        return Path(found)
    raise FileNotFoundError(
        "llvm-profdata not found. Install it with `rustup component add llvm-tools`."
    )


def write_training_corpus(corpus_dir: Path) -> dict[str, tuple[Path, Path]]:
    """Generate a diverse, self-contained PGO training corpus (distinct from eval models)."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20260701)

    # 1. Low-D hierarchical normal + logistic (d = 12, N = 96)
    m_low = corpus_dir / "train_hier_d12.num"
    m_low.write_text(
        """model train_hier_d12[N, P](X: real[N, P], y: int[N]) {
    mu ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.5)
    beta: real[P] ~ normal(mu, tau)
    lin = X @ beta
    plate i in N {
        eta = 0.5 * lin[i] + 0.5 * tanh(lin[i])
        observe y[i] ~ bernoulli_logit(eta)
    }
}
""",
        encoding="utf-8",
    )
    n1, p1 = 96, 10
    x1 = [[round(rng.gauss(0.0, 0.5), 6) for _ in range(p1)] for _ in range(n1)]
    y1 = [rng.randint(0, 1) for _ in range(n1)]
    d_low = corpus_dir / "train_hier_d12.json"
    d_low.write_text(json.dumps({"N": n1, "P": p1, "X": x1, "y": y1}), encoding="utf-8")

    # 2. Medium-D transcendental IR (d = 48, N = 200): softplus, sigmoid, tanh, log_add_exp
    m_med = corpus_dir / "train_trans_d48.num"
    m_med.write_text(
        """model train_trans_d48[N, P](X: real[N, P], y: int[N], z: real[N]) {
    alpha ~ normal(0.0, 2.0)
    beta: real[P] ~ normal(0.0, 0.8)
    sigma: positive ~ exponential(1.0)
    lin = X @ beta
    plate i in N {
        eta = alpha + tanh(lin[i])
        observe y[i] ~ bernoulli_logit(eta)
        s = log1p_exp(lin[i]) + 0.4 * sigmoid(0.5 * lin[i])
        potential(beta, alpha, sigma) += log_add_exp(-0.5 * ((z[i] - s) / sigma)^2, -0.5 * ((z[i] + s) / sigma)^2) - log(sigma)
    }
}
""",
        encoding="utf-8",
    )
    n2, p2 = 200, 46
    x2 = [[round(rng.gauss(0.0, 0.2), 6) for _ in range(p2)] for _ in range(n2)]
    y2 = [rng.randint(0, 1) for _ in range(n2)]
    z2 = [round(rng.gauss(0.4, 1.0), 6) for _ in range(n2)]
    d_med = corpus_dir / "train_trans_d48.json"
    d_med.write_text(
        json.dumps({"N": n2, "P": p2, "X": x2, "y": y2, "z": z2}), encoding="utf-8"
    )

    # 3. Dense GP RBF centered (N = 32, exercises dense Cholesky / faer / Pass 4)
    m_gp = corpus_dir / "train_gp_d35.num"
    m_gp.write_text(
        """model train_gp_d35[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-3, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
""",
        encoding="utf-8",
    )
    n3 = 32
    x3 = [round(-2.0 + 4.0 * i / (n3 - 1), 6) for i in range(n3)]
    y3 = [round(math.sin(xi) + rng.gauss(0.0, 0.2), 6) for xi in x3]
    d_gp = corpus_dir / "train_gp_d35.json"
    d_gp.write_text(json.dumps({"N": n3, "x": x3, "y": y3}), encoding="utf-8")

    # 4. High-D logistic + tanh regression (d = 192, N = 192)
    m_hi = corpus_dir / "train_high_d192.num"
    m_hi.write_text(
        """model train_high_d192[N, P](X: real[N, P], y: int[N]) {
    alpha ~ normal(0.0, 2.0)
    beta: real[P] ~ normal(0.0, 0.8)
    scale: positive ~ exponential(1.0)
    lin = X @ beta
    plate i in N {
        eta = alpha + scale * tanh(lin[i]) + 0.25 * lin[i]
        observe y[i] ~ bernoulli_logit(eta)
    }
}
""",
        encoding="utf-8",
    )
    n4, p4 = 192, 190
    x4 = [[round(rng.gauss(0.0, 0.14), 6) for _ in range(p4)] for _ in range(n4)]
    y4 = [rng.randint(0, 1) for _ in range(n4)]
    d_hi = corpus_dir / "train_high_d192.json"
    d_hi.write_text(json.dumps({"N": n4, "P": p4, "X": x4, "y": y4}), encoding="utf-8")

    return {
        "hier_d12": (m_low, d_low),
        "trans_d48": (m_med, d_med),
        "gp_d35": (m_gp, d_gp),
        "high_d192": (m_hi, d_hi),
    }


def run_cmd(
    cmd: list[str], env: dict[str, str], cwd: Path, quiet: bool = False
) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    if quiet:
        res = subprocess.run(
            cmd,
            env=env,
            cwd=cwd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            sys.stderr.write(res.stderr)
            raise RuntimeError(f"command failed ({res.returncode}): {' '.join(cmd)}")
    else:
        subprocess.run(cmd, env=env, cwd=cwd, check=True)


def run_training_workloads(
    binary: Path, corpus: dict[str, tuple[Path, Path]], env: dict[str, str], cwd: Path
) -> None:
    b = str(binary)
    # Front-end compiler / pass stack / bench
    for key in ("hier_d12", "trans_d48", "gp_d35", "high_d192"):
        m, d = corpus[key]
        run_cmd([b, "check", str(m)], env, cwd, quiet=True)
        run_cmd([b, "explain", str(m), "--data", str(d)], env, cwd, quiet=True)
        run_cmd(
            [b, "bench", str(m), "--data", str(d), "--iters", "300", "--json"],
            env,
            cwd,
            quiet=True,
        )

    # Fast modes (optimize / laplace / pathfinder)
    run_cmd(
        [
            b,
            "optimize",
            str(corpus["trans_d48"][0]),
            "--data",
            str(corpus["trans_d48"][1]),
            "--json",
        ],
        env,
        cwd,
        quiet=True,
    )
    run_cmd(
        [
            b,
            "laplace",
            str(corpus["hier_d12"][0]),
            "--data",
            str(corpus["hier_d12"][1]),
            "--draws",
            "100",
            "--json",
        ],
        env,
        cwd,
        quiet=True,
    )
    run_cmd(
        [
            b,
            "pathfinder",
            str(corpus["trans_d48"][0]),
            "--data",
            str(corpus["trans_d48"][1]),
            "--draws",
            "100",
            "--json",
        ],
        env,
        cwd,
        quiet=True,
    )

    # Cascade & NUTS multi-chain sampling across low-D, medium-D, GP, and high-D
    for seed in TRAIN_SEEDS:
        run_cmd(
            [
                b,
                "sample",
                str(corpus["hier_d12"][0]),
                "--data",
                str(corpus["hier_d12"][1]),
                "--engine",
                "cascade",
                "--chains",
                "4",
                "--warmup",
                "150",
                "--draws",
                "250",
                "--seed",
                str(seed),
                "--json",
            ],
            env,
            cwd,
            quiet=True,
        )
        run_cmd(
            [
                b,
                "sample",
                str(corpus["trans_d48"][0]),
                "--data",
                str(corpus["trans_d48"][1]),
                "--engine",
                "nuts",
                "--chains",
                "4",
                "--warmup",
                "100",
                "--draws",
                "150",
                "--seed",
                str(seed),
                "--json",
            ],
            env,
            cwd,
            quiet=True,
        )
        run_cmd(
            [
                b,
                "sample",
                str(corpus["trans_d48"][0]),
                "--data",
                str(corpus["trans_d48"][1]),
                "--engine",
                "cascade",
                "--chains",
                "4",
                "--warmup",
                "60",
                "--draws",
                "80",
                "--seed",
                str(seed),
                "--json",
            ],
            env,
            cwd,
            quiet=True,
        )
        run_cmd(
            [
                b,
                "sample",
                str(corpus["gp_d35"][0]),
                "--data",
                str(corpus["gp_d35"][1]),
                "--engine",
                "cascade",
                "--chains",
                "4",
                "--warmup",
                "80",
                "--draws",
                "100",
                "--seed",
                str(seed),
                "--json",
            ],
            env,
            cwd,
            quiet=True,
        )
        run_cmd(
            [
                b,
                "sample",
                str(corpus["high_d192"][0]),
                "--data",
                str(corpus["high_d192"][1]),
                "--engine",
                "nuts",
                "--chains",
                "4",
                "--warmup",
                "80",
                "--draws",
                "100",
                "--seed",
                str(seed),
                "--json",
            ],
            env,
            cwd,
            quiet=True,
        )
        run_cmd(
            [
                b,
                "sample",
                str(corpus["high_d192"][0]),
                "--data",
                str(corpus["high_d192"][1]),
                "--engine",
                "cascade",
                "--chains",
                "4",
                "--warmup",
                "40",
                "--draws",
                "60",
                "--seed",
                str(seed),
                "--json",
            ],
            env,
            cwd,
            quiet=True,
        )


def profile_subdir(profile: str) -> str:
    return "release" if profile == "release" else profile


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build PGO-optimized Numenomics native binary"
    )
    ap.add_argument(
        "--profile",
        default="dist",
        help=(
            "Final Cargo profile (default: dist, panic=unwind, safe for `numenomics mcp` "
            "and `stan_lift`; pass `--profile dist-bin` explicitly for smaller standalone "
            "batch-CLI binaries with panic=abort)"
        ),
    )
    ap.add_argument(
        "--instrument-profile",
        default="release",
        help="Cargo profile for Stage-1 instrumented build (default: release)",
    )
    ap.add_argument(
        "--package",
        default="numenomics-cli",
        help="Cargo package (default: numenomics-cli)",
    )
    ap.add_argument(
        "--bin",
        dest="bin_name",
        default="numenomics",
        help="Binary target (default: numenomics)",
    )
    ap.add_argument(
        "--pgo-dir",
        type=Path,
        default=None,
        help="Parent directory for a unique script-owned PGO run subdirectory",
    )
    ap.add_argument(
        "--target-dir",
        type=Path,
        default=None,
        help="Isolated Cargo target directory for PGO builds",
    )
    ap.add_argument(
        "--out-copy",
        type=Path,
        default=None,
        help="Optional destination path to copy final binary",
    )
    ap.add_argument(
        "--keep-pgo-dir",
        action="store_true",
        help="Keep the script-owned PGO run subdirectory (.profraw + merged.profdata) after build",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    llvm_profdata = find_llvm_profdata()
    print(f"Using llvm-profdata: {llvm_profdata}", flush=True)

    target_dir = (args.target_dir or (repo_root / "target" / "pgo-build")).resolve()
    pgo_base_dir = (args.pgo_dir or (target_dir / "profdata")).resolve()
    run_dir = prepare_pgo_run_dir(pgo_base_dir)
    merged = run_dir / "merged.profdata"

    base_env = os.environ.copy()
    base_env["CARGO_INCREMENTAL"] = "0"
    base_env["CARGO_TARGET_DIR"] = str(target_dir)

    ext = ".exe" if os.name == "nt" else ""
    try:
        # Stage 1: Instrumented build
        print("\n=== Stage 1/4: Building PGO-instrumented binary ===", flush=True)
        inst_env = build_encoded_rustflags_env(
            base_env, [f"-Cprofile-generate={run_dir}"]
        )
        run_cmd(
            [
                "cargo",
                "build",
                "--locked",
                "--profile",
                args.instrument_profile,
                "-p",
                args.package,
                "--bin",
                args.bin_name,
            ],
            inst_env,
            repo_root,
        )
        inst_bin = (
            target_dir
            / profile_subdir(args.instrument_profile)
            / f"{args.bin_name}{ext}"
        )

        # Stage 2: Execute representative training workloads
        print(
            "\n=== Stage 2/4: Running representative PPL + Cascade + NUTS training corpus ===",
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix="numenomics-pgo-corpus-") as tmp:
            corpus = write_training_corpus(Path(tmp))
            train_env = base_env.copy()
            train_env["LLVM_PROFILE_FILE"] = str(run_dir / "default_%m_%p.profraw")
            run_training_workloads(inst_bin, corpus, train_env, repo_root)

        profraws = sorted(run_dir.glob("*.profraw"))
        if not profraws:
            raise RuntimeError(f"No .profraw files generated in {run_dir}")
        print(f"Collected {len(profraws)} .profraw profile files", flush=True)

        # Stage 3: Merge profiles
        print("\n=== Stage 3/4: Merging LLVM profile data ===", flush=True)
        run_cmd(
            [
                str(llvm_profdata),
                "merge",
                "-o",
                str(merged),
                *[str(p) for p in profraws],
            ],
            base_env,
            repo_root,
        )

        # Stage 4: PGO-optimized final build
        print(
            f"\n=== Stage 4/4: Building PGO-optimized binary (--profile {args.profile}) ===",
            flush=True,
        )
        opt_env = build_encoded_rustflags_env(base_env, [f"-Cprofile-use={merged}"])
        run_cmd(
            [
                "cargo",
                "build",
                "--locked",
                "--profile",
                args.profile,
                "-p",
                args.package,
                "--bin",
                args.bin_name,
            ],
            opt_env,
            repo_root,
        )
        final_bin = target_dir / profile_subdir(args.profile) / f"{args.bin_name}{ext}"
        size_mib = final_bin.stat().st_size / (1024 * 1024)
        print(f"\nBuilt PGO binary: {final_bin} ({size_mib:.3f} MiB)", flush=True)

        if args.out_copy:
            args.out_copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(final_bin, args.out_copy)
            print(f"Copied PGO binary to: {args.out_copy}", flush=True)
    finally:
        if args.keep_pgo_dir:
            print(f"Kept PGO run directory: {run_dir}", flush=True)
        else:
            shutil.rmtree(run_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
