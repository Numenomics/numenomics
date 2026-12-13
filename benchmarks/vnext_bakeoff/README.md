# Numenomics Cascade vNext (v0.3) — Scoring-Contract Benchmark Suite

Implements the v0.3 scoring-contract benchmark harness (`docs/CASCADE_VNEXT_DESIGN.md` §6) comparing BlackJAX kernels (`NUTS`, `ChEES-HMC`, `MEADS-GHMC`) across parallel widths ($W=4$ vs $W=256$), Stage-0 algebraic collapses, hierarchical DDM Girsanov collapse + wall-charting, Cascade v0.2 Rust (`cascade.rs`), and heavy-tailed SBI (`TailFlow-SBI` vs Gaussian-base NPE). For the current three-lane Referee v2 bake-off (`SotaPlan` v0.5), see [`Numenomics/apin`](https://github.com/Numenomics/apin).

## Layout

- `metrics.py` — Locked Scoring-Contract metrics:
  - Worst-parameter standardized error $\varepsilon$ across means, scales/variances, tail quantiles ($q_{0.05}, q_{0.95}$), separated mode weights, and custom exact events.
  - Time-to-$\varepsilon$ (both with and without compile/training time) and censored/failed run rates (censored runs are never dropped).
  - Ground-Truth Bias-ESS/s: $1 / (b^2 \cdot t_{\text{total}})$ against exact analytic/quadrature references.
  - Convergence-gated Bulk/Tail MinESS/s: reported only when rank-normalized split-$\hat{R} \le \sqrt{1 + 1/n_{\text{req}}}$ **and** ground-truth $\varepsilon \le \varepsilon_{\text{tol}}$ (`UNCONVERGED` otherwise).
  - SBI Bar: proper log score, split-conformal coverage & sharpness at $1 - \alpha = 0.90$, and dataset-local `LC2ST` across in-distribution, prior-shift, and misspecified regimes.
- `targets.py` — 9 Ground-Truth Gauntlet targets with independent exact analytic/quadrature references (`eight_schools_centered`, `rosenbrock_20d`, `ill_cond_gauss_100d`, `neals_funnel_20d`, `bimodal_separated_20d`, `motorcycle_hsgp`, `birthdays_additive_gp`, `ddm_hierarchical`, `sbi_heavy_tail_cognitive`).
- `run_colab_baselines.py` — Replicated (3-seed) baseline runner producing `results/baselines.json` and `results/baseline_report.md`.
- `rust_v02_baseline/` — Standalone Rust harness invoking `numenomics_engine::run_cascade_parallel` (`CascadeConfig::default()`, v0.2) on the golden exact-reference targets.
- `rust_vnext_bakeoff/` — Head-to-head Rust harness invoking **both** `numenomics_vnext::infer` (`Cascade vNext`) and `numenomics_engine::run_cascade_parallel` (`Cascade v0.2`) on the identical 7 golden & hard targets.
- `score_vnext_bakeoff.py` — Input exporter (`prepare`) and Scoring-Contract evaluator (`score`) producing `results/vnext_vs_v02.json` and `results/vnext_vs_v02_report.md`.
- `results/` — Captured Google Colab T4 empirical scoreboards (`baselines.json`, `baseline_report.md`, `vnext_vs_v02.json`, `vnext_vs_v02_report.md`).

## Reproduction

### Head-to-Head Rust `Cascade vNext` (v0.3) vs. `Cascade v0.2` Bake-Off

```bash
# 1. Export deterministic target inputs (including ddm.mir fixture)
python3 benchmarks/vnext_bakeoff/score_vnext_bakeoff.py prepare \
  --out bakeoff_inputs.json \
  --repo-root .

# 2. Run both Cascade vNext and Cascade v0.2 in release mode
cargo run --release --manifest-path benchmarks/vnext_bakeoff/rust_vnext_bakeoff/Cargo.toml -- \
  bakeoff_inputs.json vnext_vs_v02_raw.json

# 3. Score all 42 runs (7 targets x 2 engines x 3 seeds) through metrics.py
python3 benchmarks/vnext_bakeoff/score_vnext_bakeoff.py score \
  --raw-json vnext_vs_v02_raw.json \
  --out-dir benchmarks/vnext_bakeoff/results
```

### Colab GPU Baselines (Python + Rust v0.2)

```bash
# 1. Export deterministic target inputs and extract the flat 100D precision matrix
python3 benchmarks/vnext_bakeoff/score_vnext_bakeoff.py prepare \
  --out bakeoff_inputs.json \
  --repo-root .
python3 -c 'import json, pathlib; pathlib.Path("ill_cond_prec.json").write_text(json.dumps(json.loads(pathlib.Path("bakeoff_inputs.json").read_text())["ill_cond_prec"]))'

# 2. Run Cascade v0.2 Rust baseline (standalone Cargo manifest)
cargo run --release --manifest-path benchmarks/vnext_bakeoff/rust_v02_baseline/Cargo.toml -- \
  ill_cond_prec.json benchmarks/vnext_bakeoff/results/rust_v02_runs.json

# 3. Run Python/JAX/BlackJAX/PyTorch Scoring-Contract suite
python3 benchmarks/vnext_bakeoff/run_colab_baselines.py \
  --rust-json benchmarks/vnext_bakeoff/results/rust_v02_runs.json \
  --out-dir benchmarks/vnext_bakeoff/results \
  --seeds 0,1,2
```
