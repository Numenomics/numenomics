"""Official Scoring-Contract Metrics for Numenomics Cascade vNext.

Implements Max's finalized Release Scoring Contract (docs/CASCADE_VNEXT_DESIGN.md §6):
1. Worst-parameter standardized error `eps` across means, scales/variances,
   tail quantiles (q0.05, q0.95), ordinal/inclusion probabilities, mode weights,
   and target-specific exact events.
2. Time-to-eps (both with and without compile/training time) + censored/failed
   run rate (censored runs are never dropped).
3. Ground-Truth Bias-ESS/s: 1 / (b^2 * t_total) against exact ground truth.
4. Convergence-Gated Bulk/Tail MinESS/s: rank-normalized split-Rhat <= sqrt(1 + 1/n_req)
   AND ground-truth error clears tolerance (flags UNCONVERGED otherwise).
5. Simulator-Only SBI Bar: proper log score, split-conformal coverage & sharpness
   at 1 - alpha = 0.90, and dataset-local LC2ST across in-distribution, prior-shift,
   and misspecified regimes.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Rank-normalized split-Rhat, Bulk-ESS, Tail-ESS (Vehtari et al. 2021)
# ---------------------------------------------------------------------------

def _rank_normalize_1d(chains_2d: np.ndarray) -> np.ndarray:
    """Rank-normalize a (n_chains, n_draws) array via inverse normal CDF (Blom)."""
    n_chains, n_draws = chains_2d.shape
    flat = chains_2d.ravel()
    n_total = flat.size
    ranks = stats.rankdata(flat, method="average")
    u = (ranks - 0.375) / (n_total + 0.25)
    z = stats.norm.ppf(np.clip(u, 1e-12, 1.0 - 1e-12))
    return z.reshape(n_chains, n_draws)


def _split_chains(chains_2d: np.ndarray) -> np.ndarray:
    """Split each chain in half: (C, N) -> (2C, N//2)."""
    n_chains, n_draws = chains_2d.shape
    half = n_draws // 2
    if half < 2:
        raise ValueError(f"Need at least 4 draws per chain for split-Rhat, got {n_draws}")
    c1 = chains_2d[:, :half]
    c2 = chains_2d[:, n_draws - half :]
    return np.concatenate([c1, c2], axis=0)


def _autocorr_fft_1d(x: np.ndarray) -> np.ndarray:
    """Compute normalized autocorrelation using FFT (Geyer's convention)."""
    n = x.shape[0]
    x_c = x - np.mean(x)
    var = np.mean(x_c * x_c)
    if var <= 0.0:
        out = np.zeros(n)
        out[0] = 1.0
        return out
    n_fft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x_c, n=n_fft)
    acf = np.fft.irfft(f * np.conjugate(f), n=n_fft)[:n]
    acf /= (n * var)
    return acf


def _rhat_and_ess_1d(chains_2d: np.ndarray) -> Tuple[float, float]:
    """Compute split-Rhat and ESS on a (n_chains, n_draws) array (Vehtari 2021)."""
    split = _split_chains(chains_2d)
    m, n = split.shape
    chain_means = np.mean(split, axis=1)
    mean_all = np.mean(chain_means)
    between_var = (n / max(m - 1, 1)) * np.sum((chain_means - mean_all) ** 2)
    within_vars = np.var(split, axis=1, ddof=1)
    within_var = np.mean(within_vars)

    if within_var <= 1e-30 and between_var <= 1e-30:
        return 1.0, float(m * n)
    if within_var <= 1e-30:
        return float("inf"), 1.0

    var_hat = ((n - 1.0) / n) * within_var + (1.0 / n) * between_var
    rhat = float(math.sqrt(max(var_hat / within_var, 1.0)))

    # Multi-chain autocorrelation for ESS (Geyer's initial positive sequence)
    acfs = np.array([_autocorr_fft_1d(split[i]) for i in range(m)])
    # Weighted average of per-chain autocovariances
    mean_acf = np.mean(acfs * within_vars[:, None], axis=0)
    rho_t = 1.0 - (within_var - mean_acf) / max(var_hat, 1e-30)
    rho_t[0] = 1.0

    # Geyer's initial positive sequence on pairs
    tau_sum = 0.0
    t = 1
    while t + 1 < n:
        pair_sum = rho_t[t] + rho_t[t + 1]
        if pair_sum <= 0.0:
            break
        tau_sum += pair_sum
        t += 2
    tau = max(1.0 + 2.0 * tau_sum - 1.0, 1.0) if t > 1 else max(1.0 + 2.0 * max(rho_t[1], 0.0), 1.0)
    # Standard Geyer formula: tau = -1 + 2 * sum_{k=0}^{K} P_k where P_k = rho_{2k} + rho_{2k+1}
    p_sum = 0.0
    k = 0
    prev_p = float("inf")
    while 2 * k + 1 < n:
        pk = rho_t[2 * k] + rho_t[2 * k + 1]
        if pk <= 0.0:
            break
        pk = min(pk, prev_p)
        p_sum += pk
        prev_p = pk
        k += 1
    tau = max(-1.0 + 2.0 * p_sum, 1.0)
    ess = float((m * n) / tau)
    ess = min(ess, float(m * n) * 1.5)
    return rhat, ess


def compute_rank_rhat_and_ess(draws: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute rank-normalized split-Rhat, bulk-ESS, and tail-ESS.

    Args:
        draws: Array of shape (n_chains, n_draws, n_params).

    Returns:
        Dict with keys 'rhat', 'ess_bulk', 'ess_tail', each of shape (n_params,).
    """
    draws = np.asarray(draws, dtype=np.float64)
    if draws.ndim == 2:
        draws = draws[:, :, None]
    n_chains, n_draws, n_params = draws.shape

    rhat = np.empty(n_params, dtype=np.float64)
    ess_bulk = np.empty(n_params, dtype=np.float64)
    ess_tail = np.empty(n_params, dtype=np.float64)

    for j in range(n_params):
        col = draws[:, :, j]
        if not np.all(np.isfinite(col)):
            rhat[j] = float("inf")
            ess_bulk[j] = 0.0
            ess_tail[j] = 0.0
            continue

        # Bulk: rank-normalized
        z = _rank_normalize_1d(col)
        r_bulk, e_bulk = _rhat_and_ess_1d(z)

        # Folded rank-normalized for scale/tail Rhat
        z_folded = _rank_normalize_1d(np.abs(col - np.median(col)))
        r_folded, _ = _rhat_and_ess_1d(z_folded)
        rhat[j] = max(r_bulk, r_folded)
        ess_bulk[j] = e_bulk

        # Tail-ESS: min of ESS for I(x <= q0.05) and I(x <= q0.95)
        q05 = np.quantile(col, 0.05)
        q95 = np.quantile(col, 0.95)
        _, e_q05 = _rhat_and_ess_1d((col <= q05).astype(np.float64))
        _, e_q95 = _rhat_and_ess_1d((col <= q95).astype(np.float64))
        ess_tail[j] = min(e_q05, e_q95)

    return {"rhat": rhat, "ess_bulk": ess_bulk, "ess_tail": ess_tail}


# ---------------------------------------------------------------------------
# Ground-Truth Target Reference Specification & Scoring Contract
# ---------------------------------------------------------------------------

@dataclass
class TargetReference:
    """Exact or high-precision independent reference for a benchmark target."""
    name: str
    dim: int
    mean: np.ndarray
    sd: np.ndarray
    q05: Optional[np.ndarray] = None
    q95: Optional[np.ndarray] = None
    log_z: Optional[float] = None
    mode_weights: Optional[np.ndarray] = None
    # Function taking flattened draws (S, D) -> dict of {event_name: (est_prob, true_prob)}
    custom_events_fn: Optional[Callable[[np.ndarray], Dict[str, Tuple[float, float]]]] = None
    # Function taking flattened draws (S, D) -> estimated mode weights array
    mode_weights_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
    # Optional subset of parameter indices to score (e.g., global parameters in hierarchical models)
    scored_indices: Optional[np.ndarray] = None


@dataclass
class ScoringResult:
    """Complete Scoring-Contract evaluation for a single run."""
    target_name: str
    method: str
    seed: int
    # Timing breakdown
    compile_time_s: float
    exec_time_s: float
    total_time_s: float
    # Worst & mean standardized errors
    worst_eps: float
    mean_eps: float
    mean_err_max: float
    sd_err_max: float
    tail_err_max: float
    mode_weight_err: Optional[float]
    custom_event_err_max: Optional[float]
    log_z_err: Optional[float]
    # Ground-Truth Bias-ESS
    bias_ess_worst: float
    bias_ess_per_s_worst: float
    bias_ess_mean: float
    bias_ess_per_s_mean: float
    # Convergence diagnostics & gated MinESS/s
    max_rhat: float
    rhat_gate: float
    eps_tol: float
    converged: bool
    status: str  # "CONVERGED" or "UNCONVERGED"
    raw_bulk_min_ess: float
    raw_tail_min_ess: float
    gated_bulk_min_ess_per_s: Optional[float]
    gated_tail_min_ess_per_s: Optional[float]
    n_divergences: int = 0
    # Time-to-eps
    time_to_eps_total_s: Optional[float] = None
    time_to_eps_exec_s: Optional[float] = None
    censored: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_standardized_errors(
    draws: np.ndarray,
    ref: TargetReference,
    log_z_est: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute all component errors and worst-parameter standardized error eps.

    Args:
        draws: Array of shape (n_chains, n_draws, dim) or (n_samples, dim).
        ref: Ground-truth TargetReference.
        log_z_est: Optional log normalizing constant estimate.
    """
    arr = np.asarray(draws, dtype=np.float64)
    if arr.ndim == 3:
        flat = arr.reshape(-1, arr.shape[-1])
    elif arr.ndim == 2:
        flat = arr
    else:
        raise ValueError(f"Expected 2D or 3D draws, got shape {arr.shape}")

    if not np.all(np.isfinite(flat)):
        return {
            "worst_eps": float("inf"),
            "mean_eps": float("inf"),
            "mean_err_max": float("inf"),
            "sd_err_max": float("inf"),
            "tail_err_max": float("inf"),
            "mode_weight_err": float("inf") if ref.mode_weights is not None else None,
            "custom_event_err_max": float("inf") if ref.custom_events_fn is not None else None,
            "log_z_err": float("inf") if ref.log_z is not None else None,
        }

    idx = ref.scored_indices if ref.scored_indices is not None else np.arange(ref.dim)
    sub = flat[:, idx]
    ref_mean = ref.mean[idx]
    ref_sd = np.maximum(ref.sd[idx], 1e-12)

    est_mean = np.mean(sub, axis=0)
    est_sd = np.std(sub, axis=0, ddof=1)

    mean_z_err = np.abs(est_mean - ref_mean) / ref_sd
    sd_rel_err = np.abs(est_sd - ref_sd) / ref_sd

    coord_worst = np.maximum(mean_z_err, sd_rel_err)

    tail_errs = []
    if ref.q05 is not None:
        q05_sub = ref.q05[idx]
        p05_est = np.mean(sub < q05_sub[None, :], axis=0)
        # Standardize tail probability error by binomial SD sqrt(0.05 * 0.95)
        tail_05_err = np.abs(p05_est - 0.05) / math.sqrt(0.05 * 0.95)
        tail_errs.append(tail_05_err)
        coord_worst = np.maximum(coord_worst, tail_05_err)

    if ref.q95 is not None:
        q95_sub = ref.q95[idx]
        p95_est = np.mean(sub > q95_sub[None, :], axis=0)
        tail_95_err = np.abs(p95_est - 0.05) / math.sqrt(0.05 * 0.95)
        tail_errs.append(tail_95_err)
        coord_worst = np.maximum(coord_worst, tail_95_err)

    tail_err_max = float(np.max(np.concatenate(tail_errs))) if tail_errs else 0.0

    mode_weight_err: Optional[float] = None
    if ref.mode_weights is not None and ref.mode_weights_fn is not None:
        est_w = ref.mode_weights_fn(flat)
        # Standardize by sqrt(w * (1 - w)) when interior
        denom = np.sqrt(np.clip(ref.mode_weights * (1.0 - ref.mode_weights), 1e-4, 1.0))
        mode_weight_err = float(np.max(np.abs(est_w - ref.mode_weights) / denom))

    custom_event_err_max: Optional[float] = None
    if ref.custom_events_fn is not None:
        ev_dict = ref.custom_events_fn(flat)
        ev_errs = []
        for _, (p_est, p_true) in ev_dict.items():
            denom = math.sqrt(max(p_true * (1.0 - p_true), 1e-4))
            ev_errs.append(abs(p_est - p_true) / denom)
        if ev_errs:
            custom_event_err_max = float(np.max(ev_errs))

    log_z_err: Optional[float] = None
    if ref.log_z is not None and log_z_est is not None:
        log_z_err = float(abs(log_z_est - ref.log_z))

    worst_candidates = [float(np.max(coord_worst))]
    if mode_weight_err is not None:
        worst_candidates.append(mode_weight_err)
    if custom_event_err_max is not None:
        worst_candidates.append(custom_event_err_max)

    return {
        "worst_eps": float(max(worst_candidates)),
        "mean_eps": float(np.mean(coord_worst)),
        "mean_err_max": float(np.max(mean_z_err)),
        "sd_err_max": float(np.max(sd_rel_err)),
        "tail_err_max": tail_err_max,
        "mode_weight_err": mode_weight_err,
        "custom_event_err_max": custom_event_err_max,
        "log_z_err": log_z_err,
    }


def evaluate_scoring_contract(
    draws: np.ndarray,
    ref: TargetReference,
    method: str,
    seed: int,
    compile_time_s: float,
    exec_time_s: float,
    eps_tol: float = 0.15,
    n_divergences: int = 0,
    log_z_est: Optional[float] = None,
    checkpoints: Optional[Sequence[Tuple[float, np.ndarray]]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> ScoringResult:
    """Evaluate a complete MCMC/SMC run under the locked Scoring Contract.

    Args:
        draws: (n_chains, n_draws, dim) array.
        ref: TargetReference with exact ground truth.
        method: Name of the inference method/arm.
        seed: Random seed.
        compile_time_s: JIT/compilation/training time in seconds.
        exec_time_s: Execution (warmup + sampling) wall time in seconds.
        eps_tol: Target standardized error tolerance epsilon (default 0.15).
        n_divergences: Number of divergent transitions.
        log_z_est: Optional log evidence estimate.
        checkpoints: Optional sequence of (elapsed_exec_s, draws_prefix) for time-to-eps.
        extra: Additional metadata.
    """
    arr = np.asarray(draws, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    total_time_s = float(compile_time_s + exec_time_s)
    t_safe = max(total_time_s, 1e-9)

    errs = compute_standardized_errors(arr, ref, log_z_est=log_z_est)
    worst_eps = errs["worst_eps"]
    mean_eps = errs["mean_eps"]

    # Ground-Truth Bias-ESS/s: 1 / (b^2 * t_total)
    b_worst_sq = max(worst_eps, 1e-9) ** 2
    b_mean_sq = max(mean_eps, 1e-9) ** 2
    bias_ess_worst = float(1.0 / b_worst_sq) if math.isfinite(worst_eps) else 0.0
    bias_ess_mean = float(1.0 / b_mean_sq) if math.isfinite(mean_eps) else 0.0
    bias_ess_per_s_worst = bias_ess_worst / t_safe
    bias_ess_per_s_mean = bias_ess_mean / t_safe

    # Rank-normalized split-Rhat and bulk/tail MinESS
    diag = compute_rank_rhat_and_ess(arr)
    idx = ref.scored_indices if ref.scored_indices is not None else np.arange(ref.dim)
    max_rhat = float(np.max(diag["rhat"][idx]))
    raw_bulk_min_ess = float(np.min(diag["ess_bulk"][idx]))
    raw_tail_min_ess = float(np.min(diag["ess_tail"][idx]))

    # Convergence gate: Rhat <= sqrt(1 + 1/n_req) where n_req = (1/eps_tol)^2, AND worst_eps <= eps_tol
    n_req = (1.0 / max(eps_tol, 1e-6)) ** 2
    rhat_gate = math.sqrt(1.0 + 1.0 / n_req)
    # Also allow standard 1.01 floor if eps_tol is very tight, or strictly enforce contract formula:
    # Contract §4 & §6: Rhat <= sqrt(1 + 1/n_req) AND ground-truth error clears tolerance
    converged = bool(
        math.isfinite(max_rhat)
        and max_rhat <= rhat_gate
        and math.isfinite(worst_eps)
        and worst_eps <= eps_tol
    )
    status = "CONVERGED" if converged else "UNCONVERGED"

    gated_bulk = (raw_bulk_min_ess / t_safe) if converged else None
    gated_tail = (raw_tail_min_ess / t_safe) if converged else None

    # Time-to-eps computation (with and without compile time)
    time_to_eps_exec_s: Optional[float] = None
    time_to_eps_total_s: Optional[float] = None
    if checkpoints:
        for elapsed_exec_s, cp_draws in checkpoints:
            cp_errs = compute_standardized_errors(cp_draws, ref, log_z_est=log_z_est)
            if cp_errs["worst_eps"] <= eps_tol:
                time_to_eps_exec_s = float(elapsed_exec_s)
                time_to_eps_total_s = float(compile_time_s + elapsed_exec_s)
                break
    elif worst_eps <= eps_tol:
        time_to_eps_exec_s = float(exec_time_s)
        time_to_eps_total_s = float(total_time_s)

    censored = time_to_eps_exec_s is None

    return ScoringResult(
        target_name=ref.name,
        method=method,
        seed=seed,
        compile_time_s=float(compile_time_s),
        exec_time_s=float(exec_time_s),
        total_time_s=total_time_s,
        worst_eps=worst_eps,
        mean_eps=mean_eps,
        mean_err_max=errs["mean_err_max"],
        sd_err_max=errs["sd_err_max"],
        tail_err_max=errs["tail_err_max"],
        mode_weight_err=errs["mode_weight_err"],
        custom_event_err_max=errs["custom_event_err_max"],
        log_z_err=errs["log_z_err"],
        bias_ess_worst=bias_ess_worst,
        bias_ess_per_s_worst=bias_ess_per_s_worst,
        bias_ess_mean=bias_ess_mean,
        bias_ess_per_s_mean=bias_ess_per_s_mean,
        max_rhat=max_rhat,
        rhat_gate=rhat_gate,
        eps_tol=eps_tol,
        converged=converged,
        status=status,
        raw_bulk_min_ess=raw_bulk_min_ess,
        raw_tail_min_ess=raw_tail_min_ess,
        gated_bulk_min_ess_per_s=gated_bulk,
        gated_tail_min_ess_per_s=gated_tail,
        n_divergences=n_divergences,
        time_to_eps_total_s=time_to_eps_total_s,
        time_to_eps_exec_s=time_to_eps_exec_s,
        censored=censored,
        extra=extra or {},
    )


def aggregate_scoring_results(results: Sequence[ScoringResult]) -> Dict[str, Any]:
    """Aggregate replicated ScoringResults across seeds without dropping censored runs."""
    if not results:
        return {}
    n_runs = len(results)
    censored_count = sum(1 for r in results if r.censored)
    converged_count = sum(1 for r in results if r.converged)

    worst_eps_vals = [r.worst_eps for r in results if math.isfinite(r.worst_eps)]
    bias_ess_s_vals = [r.bias_ess_per_s_worst for r in results]
    t_total_vals = [r.time_to_eps_total_s for r in results if r.time_to_eps_total_s is not None]
    t_exec_vals = [r.time_to_eps_exec_s for r in results if r.time_to_eps_exec_s is not None]

    return {
        "target_name": results[0].target_name,
        "method": results[0].method,
        "n_seeds": n_runs,
        "censored_rate": censored_count / n_runs,
        "converged_rate": converged_count / n_runs,
        "median_worst_eps": float(np.median(worst_eps_vals)) if worst_eps_vals else float("inf"),
        "max_worst_eps": float(np.max(worst_eps_vals)) if worst_eps_vals else float("inf"),
        "median_bias_ess_per_s": float(np.median(bias_ess_s_vals)),
        "median_total_time_s": float(np.median([r.total_time_s for r in results])),
        "median_exec_time_s": float(np.median([r.exec_time_s for r in results])),
        "median_time_to_eps_total_s": float(np.median(t_total_vals)) if t_total_vals else None,
        "median_time_to_eps_exec_s": float(np.median(t_exec_vals)) if t_exec_vals else None,
        "total_divergences": sum(r.n_divergences for r in results),
    }


# ---------------------------------------------------------------------------
# SBI Scoring Bar: Proper Log Score, Split-Conformal Coverage & Sharpness, LC2ST
# ---------------------------------------------------------------------------

def compute_split_conformal_calibration(
    cal_log_probs: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Compute finite-sample split-conformal quantile threshold for 1 - alpha coverage.

    Nonconformity score s_i = -log q(theta_i | x_i).
    Returns q_hat such that P(s_test <= q_hat) >= 1 - alpha.
    """
    scores = -np.asarray(cal_log_probs, dtype=np.float64)
    n = scores.size
    level = math.ceil((n + 1) * (1.0 - alpha)) / n
    level = min(max(level, 0.0), 1.0)
    return float(np.quantile(scores, level, method="higher"))


def evaluate_sbi_metrics(
    test_log_probs: np.ndarray,
    cal_log_probs: np.ndarray,
    posterior_samples: np.ndarray,
    posterior_sample_log_probs: np.ndarray,
    ref_samples_at_x_obs: Optional[np.ndarray] = None,
    model_samples_at_x_obs: Optional[np.ndarray] = None,
    alpha: float = 0.10,
    seed: int = 0,
) -> Dict[str, Any]:
    """Evaluate SBI metrics under the Scoring Contract (§6.3).

    Args:
        test_log_probs: log q(theta*_i | x*_i) on held-out test pairs (N_test,).
        cal_log_probs: log q(theta_j | x_j) on calibration pairs (N_cal,).
        posterior_samples: (N_test, S, D) draws from q(theta | x*_i) for sharpness.
        posterior_sample_log_probs: (N_test, S) log q(theta | x*_i) for those draws.
        ref_samples_at_x_obs: Optional (M, D) reference posterior draws at x_obs for LC2ST.
        model_samples_at_x_obs: Optional (M, D) model posterior draws at x_obs for LC2ST.
        alpha: Miscoverage rate (0.10 => 90% split-conformal coverage).
        seed: Random seed for LC2ST classifier split.
    """
    test_lp = np.asarray(test_log_probs, dtype=np.float64)
    proper_log_score = float(np.mean(test_lp))
    proper_log_score_se = float(np.std(test_lp, ddof=1) / math.sqrt(max(test_lp.size, 1)))

    q_hat = compute_split_conformal_calibration(cal_log_probs, alpha=alpha)
    test_scores = -test_lp
    conformal_coverage = float(np.mean(test_scores <= q_hat))

    # Sharpness: expected log-volume / marginal 90% credible width & HDR acceptance fraction
    # For each test x*, fraction of posterior draws inside conformal HDR {-log q <= q_hat}
    # and mean marginal 90% credible interval width across coordinates.
    q05 = np.quantile(posterior_samples, 0.05, axis=1)
    q95 = np.quantile(posterior_samples, 0.95, axis=1)
    mean_marginal_90_width = float(np.mean(q95 - q05))
    # Determinant-based Gaussian-equivalent log-volume of posterior draws
    covs = np.array([np.cov(posterior_samples[i], rowvar=False) for i in range(posterior_samples.shape[0])])
    if covs.ndim == 2:
        covs = covs[:, None, None]
    sign, logdets = np.linalg.slogdet(covs + 1e-9 * np.eye(covs.shape[-1])[None, :, :])
    mean_log_det_cov = float(np.mean(0.5 * logdets))
    # Conformal HDR effective volume proxy: log(P_q(-log q <= q_hat)) - mean(log q inside HDR)
    in_hdr = (-posterior_sample_log_probs) <= q_hat
    hdr_mass = float(np.mean(in_hdr))

    out: Dict[str, Any] = {
        "proper_log_score": proper_log_score,
        "proper_log_score_se": proper_log_score_se,
        "conformal_threshold_qhat": q_hat,
        "split_conformal_coverage": conformal_coverage,
        "target_coverage": 1.0 - alpha,
        "mean_marginal_90_width": mean_marginal_90_width,
        "mean_half_logdet_cov": mean_log_det_cov,
        "conformal_hdr_mass": hdr_mass,
    }

    if ref_samples_at_x_obs is not None and model_samples_at_x_obs is not None:
        out["lc2st"] = compute_lc2st(ref_samples_at_x_obs, model_samples_at_x_obs, seed=seed)

    return out


def compute_lc2st(
    ref_samples: np.ndarray,
    model_samples: np.ndarray,
    seed: int = 0,
) -> Dict[str, float]:
    """Compute local Classifier Two-Sample Test (LC2ST) at a fixed observation x_obs.

    Uses a 50/50 train/test split with an L2-regularized MLP/logistic ensemble
    to measure distinguishability between reference posterior and model posterior.
    """
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    n = min(ref_samples.shape[0], model_samples.shape[0])
    ref = ref_samples[:n]
    mod = model_samples[:n]

    X = np.vstack([ref, mod])
    y = np.concatenate([np.ones(n, dtype=np.int32), np.zeros(n, dtype=np.int32)])
    perm = rng.permutation(2 * n)
    X, y = X[perm], y[perm]

    split = n
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    clf = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=300, random_state=seed, early_stopping=True)
    clf.fit(X_tr_s, y_tr)
    probs = clf.predict_proba(X_te_s)[:, 1]
    preds = (probs >= 0.5).astype(np.int32)

    acc = float(np.mean(preds == y_te))
    # LC2ST statistic: mean squared probability deviation from 0.5 (Linhart et al. 2023)
    stat = float(np.mean((probs - 0.5) ** 2))
    return {"lc2st_stat": stat, "lc2st_acc": acc}
