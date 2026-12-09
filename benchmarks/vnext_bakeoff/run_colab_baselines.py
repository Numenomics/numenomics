"""Official Scoring-Contract Baseline Bake-Off Runner (Google Colab T4).

Runs replicated (3+ seeds) head-to-head benchmarks across:
1. BlackJAX Kernel Width Crossover: NUTS vs ChEES-HMC vs MEADS-GHMC at W=4 & W=256.
2. Stage-0 Algebraic Collapse: Motorcycle HSGP & Birthdays Additive GP (N=3650).
3. DDM Hierarchical: Raw Joint NUTS vs Exact Girsanov Collapse + Wall-Charted ndt.
4. Cascade v0.2 Rust (`cascade.rs`): Scored from compiled Rust runner JSON.
5. SBI Heavy-Tail Cognitive: Gaussian-base NPE vs Student-t TailFlow-SBI prototype
   across in-distribution, prior-shift, and misspecified regimes.

Outputs structured `results/baselines.json` and `results/baseline_report.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import jax

jax.config.update("jax_enable_x64", True)

import blackjax
import jax.numpy as jnp
import numpy as np
import optax
import torch
import torch.nn as nn

from metrics import (
    ScoringResult,
    TargetReference,
    aggregate_scoring_results,
    evaluate_sbi_metrics,
    evaluate_scoring_contract,
)
from targets import (
    _ill_cond_cov,
    build_birthdays_additive_gp,
    build_ddm_hierarchical,
    build_motorcycle_hsgp,
    get_golden_targets,
    sbi_exact_reference_samples,
    simulate_sbi_heavy_tail_cognitive,
)


# ---------------------------------------------------------------------------
# BlackJAX Compiled Runner Helpers (Compile Time vs Exec Time Separated)
# ---------------------------------------------------------------------------

def _run_blackjax_nuts(
    log_prob_fn: Callable[[jnp.ndarray], jnp.ndarray],
    dim: int,
    n_chains: int,
    n_warmup: int,
    n_draws: int,
    seed: int,
    init_scale: float = 0.5,
    init_center: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run vectorized BlackJAX window_adaptation(nuts) with separated compile/exec timing."""
    rng = np.random.default_rng(seed)
    center = np.zeros(dim) if init_center is None else init_center
    x0 = jnp.asarray(center[None, :] + init_scale * rng.standard_normal((n_chains, dim)), dtype=jnp.float64)
    key = jax.random.PRNGKey(seed)
    k_warm, k_samp = jax.random.split(key)
    warm_keys = jax.random.split(k_warm, n_chains)

    adapt = blackjax.window_adaptation(blackjax.nuts, log_prob_fn)

    @jax.jit
    def _compile_and_run_warmup(wk, pos0):
        return jax.vmap(lambda k, p: adapt.run(k, p, n_warmup))(wk, pos0)

    t_c0 = time.perf_counter()
    warm_compiled = _compile_and_run_warmup.lower(warm_keys, x0).compile()
    t_c1 = time.perf_counter()

    t_e0 = time.perf_counter()
    (states, params), _ = warm_compiled(warm_keys, x0)
    jax.block_until_ready(states.position)
    t_w1 = time.perf_counter()

    # Sampling scan
    def _one_chain_sample(k_chain, st_init, prm):
        kernel = blackjax.nuts(log_prob_fn, **prm)

        def _step(st, k):
            st_new, info = kernel.step(k, st)
            return st_new, (st_new.position, info.is_divergent)

        _, (pos_seq, div_seq) = jax.lax.scan(_step, st_init, jax.random.split(k_chain, n_draws))
        return pos_seq, div_seq

    samp_keys = jax.random.split(k_samp, n_chains)

    @jax.jit
    def _sample_all(sk, sts, prms):
        return jax.vmap(_one_chain_sample)(sk, sts, prms)

    t_c2 = time.perf_counter()
    samp_compiled = _sample_all.lower(samp_keys, states, params).compile()
    t_c3 = time.perf_counter()

    t_s0 = time.perf_counter()
    pos_all, div_all = samp_compiled(samp_keys, states, params)
    jax.block_until_ready(pos_all)
    t_s1 = time.perf_counter()

    compile_time_s = (t_c1 - t_c0) + (t_c3 - t_c2)
    warmup_time_s = t_w1 - t_e0
    sample_time_s = t_s1 - t_s0
    exec_time_s = warmup_time_s + sample_time_s

    draws_np = np.asarray(pos_all, dtype=np.float64)  # (n_chains, n_draws, dim)
    n_div = int(np.sum(np.asarray(div_all)))

    # Checkpoints for time-to-eps
    checkpoints = []
    for frac in (0.1, 0.25, 0.5, 1.0):
        k_end = max(4, int(round(frac * n_draws)))
        t_cp = warmup_time_s + frac * sample_time_s
        checkpoints.append((t_cp, draws_np[:, :k_end, :]))

    return {
        "draws": draws_np,
        "compile_time_s": compile_time_s,
        "exec_time_s": exec_time_s,
        "n_divergences": n_div,
        "checkpoints": checkpoints,
    }


def _run_blackjax_chees(
    log_prob_fn: Callable[[jnp.ndarray], jnp.ndarray],
    dim: int,
    n_chains: int,
    n_warmup: int,
    n_draws: int,
    seed: int,
    init_scale: float = 0.5,
) -> Dict[str, Any]:
    """Run vectorized BlackJAX chees_adaptation + dynamic_hmc."""
    rng = np.random.default_rng(seed)
    x0 = jnp.asarray(init_scale * rng.standard_normal((n_chains, dim)), dtype=jnp.float64)
    key = jax.random.PRNGKey(seed)
    k_warm, k_samp = jax.random.split(key)

    adapt = blackjax.chees_adaptation(log_prob_fn, num_chains=n_chains)
    optim = optax.adam(0.05)

    t_w0 = time.perf_counter()
    (states, params), _ = adapt.run(k_warm, x0, 0.1, optim, num_steps=n_warmup)
    jax.block_until_ready(states.position)
    t_w1 = time.perf_counter()

    kernel = blackjax.dynamic_hmc(log_prob_fn, **params)

    @jax.jit
    def _run_samp(ks, sts):
        def _step(st, k):
            sk = jax.random.split(k, n_chains)
            st_new, info = jax.vmap(kernel.step)(sk, st)
            return st_new, (st_new.position, info.is_divergent)

        _, (pos_seq, div_seq) = jax.lax.scan(_step, sts, jax.random.split(ks, n_draws))
        # pos_seq has shape (n_draws, n_chains, dim) -> transpose to (n_chains, n_draws, dim)
        return jnp.swapaxes(pos_seq, 0, 1), div_seq

    t_c2 = time.perf_counter()
    samp_compiled = _run_samp.lower(k_samp, states).compile()
    t_c3 = time.perf_counter()

    t_s0 = time.perf_counter()
    pos_all, div_all = samp_compiled(k_samp, states)
    jax.block_until_ready(pos_all)
    t_s1 = time.perf_counter()

    compile_time_s = t_c3 - t_c2
    warmup_time_s = t_w1 - t_w0
    sample_time_s = t_s1 - t_s0
    exec_time_s = warmup_time_s + sample_time_s

    draws_np = np.asarray(pos_all, dtype=np.float64)
    n_div = int(np.sum(np.asarray(div_all)))
    checkpoints = [
        (warmup_time_s + frac * sample_time_s, draws_np[:, : max(4, int(round(frac * n_draws))), :])
        for frac in (0.1, 0.25, 0.5, 1.0)
    ]
    return {
        "draws": draws_np,
        "compile_time_s": compile_time_s,
        "exec_time_s": exec_time_s,
        "n_divergences": n_div,
        "checkpoints": checkpoints,
    }


def _run_blackjax_meads(
    log_prob_fn: Callable[[jnp.ndarray], jnp.ndarray],
    dim: int,
    n_chains: int,
    n_warmup: int,
    n_draws: int,
    seed: int,
    init_scale: float = 0.5,
) -> Dict[str, Any]:
    """Run vectorized BlackJAX meads_adaptation + ghmc."""
    rng = np.random.default_rng(seed)
    x0 = jnp.asarray(init_scale * rng.standard_normal((n_chains, dim)), dtype=jnp.float64)
    key = jax.random.PRNGKey(seed)
    k_warm, k_samp = jax.random.split(key)

    adapt = blackjax.meads_adaptation(log_prob_fn, num_chains=n_chains, num_folds=4)

    @jax.jit
    def _run_warm(kw, pos0):
        return adapt.run(kw, pos0, num_steps=n_warmup)

    t_c0 = time.perf_counter()
    warm_compiled = _run_warm.lower(k_warm, x0).compile()
    t_c1 = time.perf_counter()

    t_w0 = time.perf_counter()
    (states, params), _ = warm_compiled(k_warm, x0)
    jax.block_until_ready(states.position)
    t_w1 = time.perf_counter()

    kernel = blackjax.ghmc(log_prob_fn, **params)

    @jax.jit
    def _run_samp(ks, sts):
        def _step(st, k):
            sk = jax.random.split(k, n_chains)
            st_new, info = jax.vmap(kernel.step)(sk, st)
            return st_new, (st_new.position, info.is_divergent)

        _, (pos_seq, div_seq) = jax.lax.scan(_step, sts, jax.random.split(ks, n_draws))
        return jnp.swapaxes(pos_seq, 0, 1), div_seq

    t_c2 = time.perf_counter()
    samp_compiled = _run_samp.lower(k_samp, states).compile()
    t_c3 = time.perf_counter()

    t_s0 = time.perf_counter()
    pos_all, div_all = samp_compiled(k_samp, states)
    jax.block_until_ready(pos_all)
    t_s1 = time.perf_counter()

    compile_time_s = (t_c1 - t_c0) + (t_c3 - t_c2)
    warmup_time_s = t_w1 - t_w0
    sample_time_s = t_s1 - t_s0
    exec_time_s = warmup_time_s + sample_time_s

    draws_np = np.asarray(pos_all, dtype=np.float64)
    n_div = int(np.sum(np.asarray(div_all)))
    checkpoints = [
        (warmup_time_s + frac * sample_time_s, draws_np[:, : max(4, int(round(frac * n_draws))), :])
        for frac in (0.1, 0.25, 0.5, 1.0)
    ]
    return {
        "draws": draws_np,
        "compile_time_s": compile_time_s,
        "exec_time_s": exec_time_s,
        "n_divergences": n_div,
        "checkpoints": checkpoints,
    }


def _score_run(
    run_out: Dict[str, Any],
    ref: TargetReference,
    method: str,
    seed: int,
    eps_tol: float,
    transform_draws: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> ScoringResult:
    draws = run_out["draws"]
    if transform_draws is not None:
        draws = transform_draws(draws)
    cps = []
    for t_cp, cp_draws in run_out["checkpoints"]:
        d_cp = transform_draws(cp_draws) if transform_draws is not None else cp_draws
        cps.append((t_cp, d_cp))

    return evaluate_scoring_contract(
        draws=draws,
        ref=ref,
        method=method,
        seed=seed,
        compile_time_s=run_out["compile_time_s"],
        exec_time_s=run_out["exec_time_s"],
        eps_tol=eps_tol,
        n_divergences=run_out["n_divergences"],
        checkpoints=cps,
    )


# ---------------------------------------------------------------------------
# Section 1: BlackJAX Width Crossover Bake-Off
# ---------------------------------------------------------------------------

def run_width_crossover_bakeoff(seeds: List[int], eps_tol: float = 0.20) -> List[ScoringResult]:
    print("\n=== [1/5] BlackJAX Width Crossover Bake-Off (W=4 vs W=256) ===")
    targets = get_golden_targets()
    results: List[ScoringResult] = []

    arms = [
        ("NUTS_W4", _run_blackjax_nuts, 4, 800, 800),
        ("NUTS_W256", _run_blackjax_nuts, 256, 400, 100),
        ("ChEES_HMC_W4", _run_blackjax_chees, 4, 800, 800),
        ("ChEES_HMC_W256", _run_blackjax_chees, 256, 400, 100),
        ("MEADS_GHMC_W4", _run_blackjax_meads, 4, 800, 800),
        ("MEADS_GHMC_W256", _run_blackjax_meads, 256, 400, 100),
    ]

    for tname, spec in targets.items():
        ref: TargetReference = spec["ref"]
        lp_fn = spec["log_prob_fn"]
        tr_fn = spec["transform_draws"]
        init_scale = spec["init_scale"]
        for arm_name, runner, w, n_warm, n_draw in arms:
            for seed in seeds:
                try:
                    out = runner(lp_fn, ref.dim, w, n_warm, n_draw, seed, init_scale=init_scale)
                    sr = _score_run(out, ref, arm_name, seed, eps_tol, transform_draws=tr_fn)
                except Exception as exc:
                    print(f"  [WARN] {tname} / {arm_name} seed={seed} failed: {exc}")
                    sr = ScoringResult(
                        target_name=tname,
                        method=arm_name,
                        seed=seed,
                        compile_time_s=0.0,
                        exec_time_s=0.0,
                        total_time_s=0.0,
                        worst_eps=float("inf"),
                        mean_eps=float("inf"),
                        mean_err_max=float("inf"),
                        sd_err_max=float("inf"),
                        tail_err_max=float("inf"),
                        mode_weight_err=None,
                        custom_event_err_max=None,
                        log_z_err=None,
                        bias_ess_worst=0.0,
                        bias_ess_per_s_worst=0.0,
                        bias_ess_mean=0.0,
                        bias_ess_per_s_mean=0.0,
                        max_rhat=float("inf"),
                        rhat_gate=1.0,
                        eps_tol=eps_tol,
                        converged=False,
                        status="UNCONVERGED",
                        raw_bulk_min_ess=0.0,
                        raw_tail_min_ess=0.0,
                        gated_bulk_min_ess_per_s=None,
                        gated_tail_min_ess_per_s=None,
                        censored=True,
                        extra={"error": str(exc)},
                    )
                results.append(sr)
                print(
                    f"  {tname:24s} | {arm_name:16s} | seed={seed} | "
                    f"exec={sr.exec_time_s:6.2f}s (comp={sr.compile_time_s:5.2f}s) | "
                    f"eps={sr.worst_eps:7.3f} | BiasESS/s={sr.bias_ess_per_s_worst:8.2f} | {sr.status}"
                )
    return results


# ---------------------------------------------------------------------------
# Section 2: Stage-0 Algebraic Collapse Bake-Off
# ---------------------------------------------------------------------------

def _reference_from_high_budget(
    name: str,
    log_prob_fn: Callable[[jnp.ndarray], jnp.ndarray],
    dim: int,
    scored_indices: np.ndarray,
    init_scale: float = 0.25,
) -> TargetReference:
    out = _run_blackjax_nuts(log_prob_fn, dim, n_chains=8, n_warmup=1500, n_draws=2000, seed=999, init_scale=init_scale)
    flat = out["draws"].reshape(-1, dim)
    mean = np.mean(flat, axis=0)
    sd = np.std(flat, axis=0, ddof=1)
    q05 = np.quantile(flat, 0.05, axis=0)
    q95 = np.quantile(flat, 0.95, axis=0)
    return TargetReference(
        name=name,
        dim=dim,
        mean=mean,
        sd=sd,
        q05=q05,
        q95=q95,
        scored_indices=scored_indices,
    )


def run_stage0_collapse_bakeoff(seeds: List[int], eps_tol: float = 0.20) -> List[ScoringResult]:
    print("\n=== [2/5] Stage-0 Algebraic Collapse Bake-Off ===")
    results: List[ScoringResult] = []

    for builder in (build_motorcycle_hsgp, build_birthdays_additive_gp):
        spec = builder()
        tname = spec["name"]
        scored = spec["scored_indices"]
        ref_collapsed = _reference_from_high_budget(
            tname, spec["log_prob_collapsed"], spec["dim_collapsed"], scored, init_scale=0.25
        )
        # Build matching TargetReference for raw dim (scored_indices are the same leading hyperparameters)
        mean_raw = np.zeros(spec["dim_raw"])
        sd_raw = np.ones(spec["dim_raw"])
        q05_raw = np.full(spec["dim_raw"], -1.645)
        q95_raw = np.full(spec["dim_raw"], 1.645)
        mean_raw[scored] = ref_collapsed.mean[scored]
        sd_raw[scored] = ref_collapsed.sd[scored]
        q05_raw[scored] = ref_collapsed.q05[scored]
        q95_raw[scored] = ref_collapsed.q95[scored]
        ref_raw = TargetReference(
            name=tname,
            dim=spec["dim_raw"],
            mean=mean_raw,
            sd=sd_raw,
            q05=q05_raw,
            q95=q95_raw,
            scored_indices=scored,
        )

        for seed in seeds:
            out_raw = _run_blackjax_nuts(spec["log_prob_raw"], spec["dim_raw"], 4, 800, 800, seed, init_scale=0.25)
            sr_raw = _score_run(out_raw, ref_raw, "Raw_Joint_NUTS_W4", seed, eps_tol)
            results.append(sr_raw)
            print(
                f"  {tname:24s} | Raw_Joint_NUTS_W4    | seed={seed} | "
                f"exec={sr_raw.exec_time_s:6.2f}s | eps={sr_raw.worst_eps:6.3f} | BiasESS/s={sr_raw.bias_ess_per_s_worst:8.2f} | {sr_raw.status}"
            )

            out_col = _run_blackjax_nuts(
                spec["log_prob_collapsed"], spec["dim_collapsed"], 4, 800, 800, seed, init_scale=0.25
            )
            sr_col = _score_run(out_col, ref_collapsed, "Stage0_Collapsed_NUTS", seed, eps_tol)
            results.append(sr_col)
            print(
                f"  {tname:24s} | Stage0_Collapsed_NUTS| seed={seed} | "
                f"exec={sr_col.exec_time_s:6.2f}s | eps={sr_col.worst_eps:6.3f} | BiasESS/s={sr_col.bias_ess_per_s_worst:8.2f} | {sr_col.status}"
            )
    return results


# ---------------------------------------------------------------------------
# Section 3: DDM Hierarchical Bake-Off
# ---------------------------------------------------------------------------

def run_ddm_bakeoff(seeds: List[int], eps_tol: float = 0.25) -> List[ScoringResult]:
    print("\n=== [3/5] DDM Hierarchical Bake-Off (Raw Joint vs Girsanov + Wall-Chart) ===")
    results: List[ScoringResult] = []

    for N, M in [(30, 10), (100, 10)]:
        spec = build_ddm_hierarchical(N=N, M=M, rho=0.0, beta_true=0.5, seed=2026)
        tname = spec["name"]
        scored = spec["scored_indices"]

        # Safe init for raw DDM: alpha[2] = -3.0 so ndt = exp(-3) < rt_min
        init_center_raw = np.zeros(spec["dim_raw"])
        init_center_raw[2] = -3.0
        init_center_col = np.zeros(spec["dim_collapsed"])
        init_center_col[2] = -1.5

        ref_col = _reference_from_high_budget(
            tname, spec["log_prob_collapsed"], spec["dim_collapsed"], scored, init_scale=0.15
        )
        mean_raw = np.zeros(spec["dim_raw"])
        sd_raw = np.ones(spec["dim_raw"])
        q05_raw = np.full(spec["dim_raw"], -1.645)
        q95_raw = np.full(spec["dim_raw"], 1.645)
        mean_raw[scored] = ref_col.mean[scored]
        sd_raw[scored] = ref_col.sd[scored]
        q05_raw[scored] = ref_col.q05[scored]
        q95_raw[scored] = ref_col.q95[scored]
        ref_raw = TargetReference(
            name=tname, dim=spec["dim_raw"], mean=mean_raw, sd=sd_raw, q05=q05_raw, q95=q95_raw, scored_indices=scored
        )

        for seed in seeds:
            out_raw = _run_blackjax_nuts(
                spec["log_prob_raw"], spec["dim_raw"], 4, 300, 300, seed, init_scale=0.15, init_center=init_center_raw
            )
            beta_mae_raw = float(np.mean(np.abs(np.mean(out_raw["draws"][:, :, 7:10], axis=(0, 1)) - 0.5)))
            sr_raw = _score_run(out_raw, ref_raw, "Raw_Joint_DDM_NUTS", seed, eps_tol)
            sr_raw.extra["beta_mae_vs_truth"] = beta_mae_raw
            results.append(sr_raw)
            print(
                f"  {tname:24s} | Raw_Joint_DDM_NUTS   | seed={seed} | "
                f"exec={sr_raw.exec_time_s:6.2f}s | div={sr_raw.n_divergences:4d} | "
                f"beta_MAE={beta_mae_raw:.3f} | eps={sr_raw.worst_eps:6.3f}"
            )

            out_col = _run_blackjax_nuts(
                spec["log_prob_collapsed"],
                spec["dim_collapsed"],
                4,
                300,
                300,
                seed,
                init_scale=0.15,
                init_center=init_center_col,
            )
            beta_mae_col = float(np.mean(np.abs(np.mean(out_col["draws"][:, :, 7:10], axis=(0, 1)) - 0.5)))
            sr_col = _score_run(out_col, ref_col, "Girsanov_WallChart_NUTS", seed, eps_tol)
            sr_col.extra["beta_mae_vs_truth"] = beta_mae_col
            results.append(sr_col)
            print(
                f"  {tname:24s} | Girsanov_WallChart   | seed={seed} | "
                f"exec={sr_col.exec_time_s:6.2f}s | div={sr_col.n_divergences:4d} | "
                f"beta_MAE={beta_mae_col:.3f} | eps={sr_col.worst_eps:6.3f}"
            )
    return results


# ---------------------------------------------------------------------------
# Section 4: Cascade v0.2 Rust Baseline Ingestion
# ---------------------------------------------------------------------------

def score_rust_v02_baseline(rust_json_path: Optional[str], eps_tol: float = 0.20) -> List[ScoringResult]:
    if not rust_json_path or not os.path.exists(rust_json_path):
        print("\n=== [4/5] Cascade v0.2 Rust Baseline: SKIPPED (no --rust-json found) ===")
        return []
    print(f"\n=== [4/5] Cascade v0.2 Rust Baseline ({rust_json_path}) ===")
    targets = get_golden_targets()
    with open(rust_json_path, "r") as f:
        runs = json.load(f)

    results: List[ScoringResult] = []
    for r in runs:
        tname = r["target_name"]
        if tname not in targets:
            continue
        spec = targets[tname]
        ref: TargetReference = spec["ref"]
        draws = np.asarray(r["draws"], dtype=np.float64)
        if spec["transform_draws"] is not None:
            draws = spec["transform_draws"](draws)
        sr = evaluate_scoring_contract(
            draws=draws,
            ref=ref,
            method="Cascade_v02_Rust",
            seed=int(r["seed"]),
            compile_time_s=0.0,
            exec_time_s=float(r["exec_time_s"]),
            eps_tol=eps_tol,
            n_divergences=int(r["n_divergences"]),
            extra={"evals": int(r["evals"])},
        )
        results.append(sr)
        print(
            f"  {tname:24s} | Cascade_v02_Rust | seed={sr.seed} | "
            f"exec={sr.exec_time_s:6.2f}s | eps={sr.worst_eps:6.3f} | BiasESS/s={sr.bias_ess_per_s_worst:8.2f} | {sr.status}"
        )
    return results


# ---------------------------------------------------------------------------
# Section 5: SBI Heavy-Tail Cognitive Bake-Off (PyTorch on T4 GPU)
# ---------------------------------------------------------------------------

class _AffineCouplingFlow(nn.Module):
    """Lightweight conditional RealNVP flow with selectable Gaussian or Student-t base."""

    def __init__(self, dim: int = 4, cond_dim: int = 4, hidden: int = 128, n_blocks: int = 4, heavy_tail: bool = False):
        super().__init__()
        self.dim = dim
        self.heavy_tail = heavy_tail
        self.masks = [torch.tensor([(i + b) % 2 for i in range(dim)], dtype=torch.float32) for b in range(n_blocks)]
        self.nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim + cond_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 2 * dim),
            )
            for _ in range(n_blocks)
        ])
        if heavy_tail:
            # Learnable log(nu - 2.1) per coordinate for Student-t base
            self.raw_df = nn.Parameter(torch.full((dim,), 0.5))

    def _base_df(self) -> torch.Tensor:
        return 2.1 + torch.nn.functional.softplus(self.raw_df)

    def _base_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        if not self.heavy_tail:
            return -0.5 * torch.sum(z ** 2 + math.log(2.0 * math.pi), dim=-1)
        nu = self._base_df()
        # Student-t logpdf per dim
        half_nu = 0.5 * nu
        half_nup1 = 0.5 * (nu + 1.0)
        c = torch.lgamma(half_nup1) - torch.lgamma(half_nu) - 0.5 * torch.log(nu * math.pi)
        return torch.sum(c - half_nup1 * torch.log1p((z ** 2) / nu), dim=-1)

    def _sample_base(self, n: int, device: torch.device) -> torch.Tensor:
        z = torch.randn(n, self.dim, device=device)
        if not self.heavy_tail:
            return z
        nu = self._base_df()
        chi2 = torch.distributions.Chi2(nu).sample((n,)).to(device)
        return z * torch.sqrt(nu / chi2)

    def log_prob(self, theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        z = theta
        log_det = torch.zeros(theta.shape[0], device=theta.device)
        for mask, net in zip(self.masks, self.nets):
            m = mask.to(theta.device)
            z_m = z * m
            st = net(torch.cat([z_m, x], dim=-1))
            s, t = st.chunk(2, dim=-1)
            s = 2.0 * torch.tanh(s / 2.0) * (1.0 - m)
            t = t * (1.0 - m)
            z = z_m + (1.0 - m) * (z * torch.exp(s) + t)
            log_det = log_det + torch.sum(s, dim=-1)
        return self._base_log_prob(z) + log_det

    @torch.no_grad()
    def sample(self, x: torch.Tensor, n_samples: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # x shape (B, cond_dim) -> returns (B, n_samples, dim), log_probs (B, n_samples)
        B = x.shape[0]
        x_rep = x.unsqueeze(1).expand(B, n_samples, -1).reshape(B * n_samples, -1)
        z = self._sample_base(B * n_samples, x.device)
        theta = z
        for mask, net in reversed(list(zip(self.masks, self.nets))):
            m = mask.to(x.device)
            th_m = theta * m
            st = net(torch.cat([th_m, x_rep], dim=-1))
            s, t = st.chunk(2, dim=-1)
            s = 2.0 * torch.tanh(s / 2.0) * (1.0 - m)
            t = t * (1.0 - m)
            theta = th_m + (1.0 - m) * ((theta - t) * torch.exp(-s))
        lp = self.log_prob(theta, x_rep)
        return theta.reshape(B, n_samples, self.dim), lp.reshape(B, n_samples)


def run_sbi_bakeoff(seeds: List[int]) -> List[Dict[str, Any]]:
    print("\n=== [5/5] SBI Heavy-Tail Cognitive Bake-Off (Gaussian NPE vs TailFlow-SBI) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sbi_results: List[Dict[str, Any]] = []

    n_train = 8000
    n_cal = 1000
    n_test = 1000
    epochs = 35
    batch_size = 256
    x_obs_fixed = np.array([1.5, -0.8, 0.4, 2.2], dtype=np.float32)
    ref_x_obs = sbi_exact_reference_samples(x_obs_fixed, n_samples=2000, seed=42)

    for seed in seeds:
        train_data = simulate_sbi_heavy_tail_cognitive(n_train, regime="in_dist", seed=100 + seed)
        cal_data = simulate_sbi_heavy_tail_cognitive(n_cal, regime="in_dist", seed=200 + seed)

        th_tr = torch.from_numpy(train_data["theta"]).to(device)
        x_tr = torch.from_numpy(train_data["x"]).to(device)
        th_cal = torch.from_numpy(cal_data["theta"]).to(device)
        x_cal = torch.from_numpy(cal_data["x"]).to(device)

        for arm_name, heavy_tail in [("Gaussian_NPE_Baseline", False), ("TailFlow_SBI_Prototype", True)]:
            torch.manual_seed(seed)
            model = _AffineCouplingFlow(dim=4, cond_dim=4, hidden=128, n_blocks=4, heavy_tail=heavy_tail).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)

            t0 = time.perf_counter()
            model.train()
            for ep in range(epochs):
                perm = torch.randperm(n_train, device=device)
                for i in range(0, n_train, batch_size):
                    idx = perm[i : i + batch_size]
                    loss = -model.log_prob(th_tr[idx], x_tr[idx]).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            train_time_s = time.perf_counter() - t0

            model.eval()
            with torch.no_grad():
                cal_lp = model.log_prob(th_cal, x_cal).cpu().numpy()
                x_obs_t = torch.from_numpy(x_obs_fixed[None, :]).to(device)
                mod_x_obs, _ = model.sample(x_obs_t, 2000)
                mod_x_obs_np = mod_x_obs[0].cpu().numpy()

            for regime in ("in_dist", "prior_shift", "misspecified"):
                test_data = simulate_sbi_heavy_tail_cognitive(n_test, regime=regime, seed=300 + seed)
                th_te = torch.from_numpy(test_data["theta"]).to(device)
                x_te = torch.from_numpy(test_data["x"]).to(device)
                with torch.no_grad():
                    test_lp = model.log_prob(th_te, x_te).cpu().numpy()
                    post_samps, post_lps = model.sample(x_te[:200], 200)

                m = evaluate_sbi_metrics(
                    test_log_probs=test_lp,
                    cal_log_probs=cal_lp,
                    posterior_samples=post_samps.cpu().numpy(),
                    posterior_sample_log_probs=post_lps.cpu().numpy(),
                    ref_samples_at_x_obs=ref_x_obs if regime == "in_dist" else None,
                    model_samples_at_x_obs=mod_x_obs_np if regime == "in_dist" else None,
                    alpha=0.10,
                    seed=seed,
                )
                row = {"method": arm_name, "regime": regime, "seed": seed, "train_time_s": train_time_s, **m}
                sbi_results.append(row)
                lc_str = f" | LC2ST={m['lc2st']['lc2st_stat']:.4f}" if "lc2st" in m else ""
                print(
                    f"  {arm_name:22s} | {regime:12s} | seed={seed} | "
                    f"logScore={m['proper_log_score']:7.3f} | cov={m['split_conformal_coverage']:.3f} | "
                    f"width90={m['mean_marginal_90_width']:.3f}{lc_str}"
                )
    return sbi_results


# ---------------------------------------------------------------------------
# Report Generation & Main
# ---------------------------------------------------------------------------

def _fmt(v: Optional[float], fmt: str = ".3f", suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "CENSORED"
    return f"{v:{fmt}}{suffix}"


def write_markdown_report(
    mcmc_results: List[ScoringResult],
    sbi_results: List[Dict[str, Any]],
    out_md: Path,
    hw_info: Dict[str, Any],
) -> None:
    lines: List[str] = []
    lines.append("# Numenomics Cascade vNext — Official Scoring-Contract Baseline Report\n")
    lines.append(f"- **Hardware:** {hw_info.get('gpu', 'Unknown GPU')} · {hw_info.get('cpu_cores', '?')} CPU cores · JAX {hw_info.get('jax_version', '?')} · BlackJAX {hw_info.get('blackjax_version', '?')}")
    lines.append(f"- **Contract:** `docs/CASCADE_VNEXT_DESIGN.md` §6 (worst-parameter standardized error $\\varepsilon$, time-to-$\\varepsilon$ w/ & w/o compile time, Ground-Truth Bias-ESS/s, convergence-gated MinESS/s, SBI split-conformal coverage & sharpness + `LC2ST`).\n")

    # Group MCMC results by (target_name, method)
    grouped: Dict[Tuple[str, str], List[ScoringResult]] = {}
    for r in mcmc_results:
        grouped.setdefault((r.target_name, r.method), []).append(r)

    lines.append("## 1. MCMC / SMC Scoring-Contract Scoreboard (3-Seed Medians)\n")
    lines.append("| Target | Method | Median $\\varepsilon_{\\text{worst}}$ | Bias-ESS/s | $t_{\\to\\varepsilon}$ (exec / total) | Censored | Status | Divs |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |")
    for (tname, method), grp in grouped.items():
        agg = aggregate_scoring_results(grp)
        t_exec = _fmt(agg["median_time_to_eps_exec_s"], ".2f", "s")
        t_tot = _fmt(agg["median_time_to_eps_total_s"], ".2f", "s")
        status = "CONVERGED" if agg["converged_rate"] >= 0.5 else "UNCONVERGED"
        lines.append(
            f"| `{tname}` | `{method}` | {_fmt(agg['median_worst_eps'])} | "
            f"{_fmt(agg['median_bias_ess_per_s'], '.2f')} | {t_exec} / {t_tot} | "
            f"{agg['censored_rate']*100:.0f}% | {status} | {agg['total_divergences']} |"
        )

    lines.append("\n## 2. SBI Heavy-Tail Cognitive Scoreboard (3-Seed Means, Target Coverage = 0.90)\n")
    lines.append("| Method | Regime | Proper Log Score | Split-Conformal Coverage | Mean 90% Width | LC2ST Stat |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
    sbi_grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in sbi_results:
        sbi_grouped.setdefault((r["method"], r["regime"]), []).append(r)
    for (method, regime), grp in sbi_grouped.items():
        ls = float(np.mean([g["proper_log_score"] for g in grp]))
        cov = float(np.mean([g["split_conformal_coverage"] for g in grp]))
        w90 = float(np.mean([g["mean_marginal_90_width"] for g in grp]))
        lc_vals = [g["lc2st"]["lc2st_stat"] for g in grp if "lc2st" in g]
        lc_str = f"{np.mean(lc_vals):.4f}" if lc_vals else "—"
        lines.append(f"| `{method}` | `{regime}` | {ls:.3f} | {cov:.3f} | {w90:.3f} | {lc_str} |")

    out_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cascade vNext Official Scoring-Contract Baseline Bake-Off")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--rust-json", type=str, default="")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import subprocess
    hw_info = {
        "gpu": subprocess.getoutput("nvidia-smi --query-gpu=name --format=csv,noheader").strip() or "CPU",
        "cpu_cores": os.cpu_count(),
        "jax_version": jax.__version__,
        "blackjax_version": getattr(blackjax, "__version__", "unknown"),
        "torch_version": torch.__version__,
    }

    mcmc_results: List[ScoringResult] = []
    sbi_results: List[Dict[str, Any]] = []

    def _save_checkpoint() -> None:
        payload = {
            "hardware": hw_info,
            "seeds": seeds,
            "mcmc_runs": [r.to_dict() for r in mcmc_results],
            "sbi_runs": sbi_results,
        }
        json_path = out_dir / "baselines.json"
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2, default=lambda x: None if isinstance(x, float) and not math.isfinite(x) else str(x))
        md_path = out_dir / "baseline_report.md"
        write_markdown_report(mcmc_results, sbi_results, md_path, hw_info)

    mcmc_results.extend(score_rust_v02_baseline(args.rust_json))
    _save_checkpoint()
    sbi_results = run_sbi_bakeoff(seeds)
    _save_checkpoint()
    mcmc_results.extend(run_stage0_collapse_bakeoff(seeds))
    _save_checkpoint()
    mcmc_results.extend(run_ddm_bakeoff(seeds))
    _save_checkpoint()
    mcmc_results.extend(run_width_crossover_bakeoff(seeds))
    _save_checkpoint()
    print(f"\nSaved {out_dir / 'baselines.json'} and {out_dir / 'baseline_report.md'}")


if __name__ == "__main__":
    main()
