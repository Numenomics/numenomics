//! Pooled metric fitting, symmetry projection, mixing diagnostics, and step-size guards.

use numenomics_algo::nuts::{
    LowRankDiagMetric, MAX_DENSE_SPD_DIM, PooledChainState, fit_fisher_diagonal_from_history,
    metric_scale_ratio, pooled_fisher_diag_with_incumbent,
};
use numenomics_core::simd;

use crate::cascade::engine::basin_evidence::align_chains;
use crate::cascade::engine::coordinate_symmetry::CoordinateSymmetry;
use crate::cascade::engine::fisher_damping::{
    FisherDampingConfig, WarmupDisagreementMetrics, fit_whitened_fisher_damped_metric,
    measure_warmup_disagreement,
};
use crate::cascade::engine::scout::DiscoveredBasin;

/// Collect pooled `(positions, grads)` deterministically in `0..states.len()` order,
/// evenly striding if total history exceeds `cap`.
pub(crate) fn collect_pooled_histories(
    states: &[PooledChainState],
    cap: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let total: usize = states.iter().map(|s| s.adapter_histories().0.len()).sum();
    let mut pos = Vec::with_capacity(total.min(cap));
    let mut grad = Vec::with_capacity(total.min(cap));
    if total == 0 {
        return (pos, grad);
    }
    if total <= cap {
        for s in states {
            let (ph, gh) = s.adapter_histories();
            pos.extend(ph.iter().cloned());
            grad.extend(gh.iter().cloned());
        }
    } else {
        let active = states
            .iter()
            .filter(|s| !s.adapter_histories().0.is_empty())
            .count()
            .max(1);
        let per_chain = (cap / active).max(16);
        for s in states {
            let (ph, gh) = s.adapter_histories();
            if ph.is_empty() {
                continue;
            }
            if ph.len() <= per_chain {
                pos.extend(ph.iter().cloned());
                grad.extend(gh.iter().cloned());
            } else {
                for k in 0..per_chain {
                    let idx = (k * ph.len()) / per_chain;
                    pos.push(ph[idx].clone());
                    grad.push(gh[idx].clone());
                }
            }
        }
    }
    (pos, grad)
}

/// Clamp relative scout initial scales around their geometric mean so `s_j / geo_mean(s)`
/// stays inside `[1e-4, 1e4]` (strictly scale-equivariant under uniform coordinate rescaling).
#[allow(clippy::cast_precision_loss)]
pub(in crate::cascade::engine) fn clamp_relative_scales(scales: &[f64]) -> Vec<f64> {
    let d = scales.len();
    if d == 0 {
        return Vec::new();
    }
    let mut log_sum = 0.0_f64;
    let mut count = 0_usize;
    for &s in scales {
        if s.is_finite() && s > 0.0 {
            log_sum += s.ln();
            count += 1;
        }
    }
    if count == 0 {
        return vec![1.0; d];
    }
    let geo_mean = (log_sum / (count as f64)).exp();
    if !geo_mean.is_finite() || geo_mean <= 0.0 {
        return vec![1.0; d];
    }
    let lo = geo_mean * 1e-4;
    let hi = geo_mean * 1e4;
    scales
        .iter()
        .map(|&s| {
            if s.is_finite() && s > 0.0 {
                s.clamp(lo, hi)
            } else {
                geo_mean
            }
        })
        .collect()
}

/// Memory-bounded pooled history cap for metric estimation (avoids `O(n * d)` RAM blowup on
/// `d > 2048` while preserving full `2048` history for `100 < d <= 512`).
#[inline]
pub(super) fn cascade_hist_cap(dim: usize) -> usize {
    if dim > 100 {
        2048_usize.min((1_048_576 / dim.max(1)).max(256))
    } else {
        1024
    }
}

/// Verify that Stage-0 draws in `metric`-whitened coordinates `(u = S^{-1} x, h = S^T g)` satisfy
/// the Gaussian identity `Var(u_j) ≈ 1` and `Var(h_j) ≈ 1` individually (not merely their ratio
/// `Var(u_j) / Var(h_j)`, which can cancel on skewed or curved non-Gaussian posteriors).
/// Requires at least 64 pooled draws so short low-chain warmups never preserve a stale MAP factor.
#[allow(clippy::cast_precision_loss)]
pub(super) fn whitened_stage0_matches_gaussian(
    u_list: &[Vec<f64>],
    h_list: &[Vec<f64>],
    d: usize,
) -> bool {
    let n = u_list.len().min(h_list.len());
    if n < 64 || d == 0 {
        return false;
    }
    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let mut abs_lu = Vec::with_capacity(d);
    let mut abs_lh = Vec::with_capacity(d);
    let mut log_det_ratio = 0.0_f64;
    for j in 0..d {
        let mut mu = 0.0_f64;
        let mut mh = 0.0_f64;
        for t in 0..n {
            mu += u_list[t][j];
            mh += h_list[t][j];
        }
        mu *= inv_n;
        mh *= inv_n;
        let mut vu = 0.0_f64;
        let mut vh = 0.0_f64;
        for t in 0..n {
            let du = u_list[t][j] - mu;
            let dh = h_list[t][j] - mh;
            vu += du * du;
            vh += dh * dh;
        }
        vu *= inv_nm1;
        vh *= inv_nm1;
        if !vu.is_finite()
            || !vh.is_finite()
            || !(0.30..=3.3).contains(&vu)
            || !(0.30..=3.3).contains(&vh)
        {
            return false;
        }
        let lu = vu.ln();
        let lh = vh.ln();
        abs_lu.push(lu.abs());
        abs_lh.push(lh.abs());
        log_det_ratio += 0.5 * (lu - lh);
    }
    let w_scale = metric_scale_ratio(0.0, log_det_ratio, d);
    if !w_scale.is_finite() || !(0.65..=1.55).contains(&w_scale) {
        return false;
    }
    abs_lu.sort_by(f64::total_cmp);
    abs_lh.sort_by(f64::total_cmp);
    let med_u = abs_lu[abs_lu.len() / 2];
    let med_h = abs_lh[abs_lh.len() / 2];
    med_u <= 0.45 && med_h <= 0.45
}

/// Build a dense Fisher [`LowRankDiagMetric`] directly from a Phase-0 Laplace inverse-Hessian
/// Cholesky factor `L` (`M^{-1} = L L^T`), clamping relative diagonal scales and validating
/// correlation conditioning (`min_diag(L_corr) >= 1e-2`), dynamic range (`max_sd / min_sd <= 100`),
/// and agreement with Phase-0 bulk ELBO scales (`diag_sd[i] / diag_scale[i] in [0.25, 4.0]`).
/// Returns `None` on invalid, ill-conditioned, or funnel-neck factors so the caller falls back
/// safely to diagonal scales.
pub(super) fn metric_from_local_chol(
    local_chol: &[f64],
    diag_scale: &[f64],
    d: usize,
) -> Option<LowRankDiagMetric> {
    if !(2..=MAX_DENSE_SPD_DIM).contains(&d)
        || local_chol.len() != d * d
        || diag_scale.len() != d
        || !local_chol.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let mut diag_sd = vec![0.0_f64; d];
    for i in 0..d {
        let mut var = 0.0_f64;
        for j in 0..=i {
            let v = local_chol[i * d + j];
            var += v * v;
        }
        if !var.is_finite() || var <= 0.0 {
            return None;
        }
        let sd = var.sqrt();
        let bulk = diag_scale[i];
        if !bulk.is_finite() || bulk <= 0.0 || !(0.25..=4.0).contains(&(sd / bulk)) {
            return None;
        }
        diag_sd[i] = sd;
    }
    let clamped_sd = clamp_relative_scales(&diag_sd);
    let inv_mass_diag: Vec<f64> = clamped_sd.iter().map(|&s| s * s).collect();
    // `D^{-1/2} L` is already lower-triangular and satisfies `(D^{-1/2} L)(D^{-1/2} L)^T = C`.
    let mut l_corr = vec![0.0_f64; d * d];
    let mut min_diag = f64::INFINITY;
    for i in 0..d {
        let inv_s = diag_sd[i].recip();
        for j in 0..=i {
            let v = local_chol[i * d + j] * inv_s;
            if !v.is_finite() {
                return None;
            }
            l_corr[i * d + j] = v;
        }
        let d_ii = l_corr[i * d + i];
        if d_ii <= 0.0 {
            return None;
        }
        min_diag = min_diag.min(d_ii);
    }
    if !min_diag.is_finite() || min_diag < 1e-2 {
        return None;
    }
    let min_sd = diag_sd.iter().copied().fold(f64::INFINITY, f64::min);
    let max_sd = diag_sd.iter().copied().fold(0.0_f64, f64::max);
    if !min_sd.is_finite() || !max_sd.is_finite() || min_sd <= 0.0 || max_sd / min_sd > 100.0 {
        return None;
    }
    let m = LowRankDiagMetric::from_dense_cholesky(&inv_mass_diag, &l_corr);
    m.has_dense().then_some(m)
}

/// Fit the Fisher geometric-mean metric from pre-collected `(pos, grad)` histories:
/// - respects divergence-triggered `max_rank_override` (defers to `BdLr`) and
///   `corr_thresh_override` (requires `n >= (6 * d).max(64)` and strengthens shrinkage floor
///   `min_alpha >= 0.10` when dense Fisher damping runs under high warmup divergences),
/// - otherwise promotes via scale-equivariant Ledoit-Wolf (`τ = 1.0`) shrunk empirical Fisher
///   and generalized-eigenvalue spectral damping ([`fit_whitened_fisher_damped_metric`]) when
///   `allow_dense && fisher_damping.enabled`,
/// - falls back seamlessly to [`fit_structured_metric`] (Dense / PlateShared / BdLr).
#[allow(clippy::too_many_arguments)]
pub(super) fn fit_metric_from_pooled_histories(
    pos: &[Vec<f64>],
    grad: &[Vec<f64>],
    diag: &[f64],
    allow_dense: bool,
    max_dense_dim: usize,
    corr_thresh_override: Option<f64>,
    max_rank_override: Option<usize>,
    plate_blocks: Option<&[Vec<usize>]>,
    fisher_damping: &FisherDampingConfig,
) -> (LowRankDiagMetric, Option<f64>) {
    let dim = diag.len();
    let prefer_plate = allow_dense && dim > 100 && plate_blocks.is_some();
    let allow_damped_dense = allow_dense
        && !prefer_plate
        && fisher_damping.enabled
        && max_rank_override.is_none()
        && (corr_thresh_override.is_none() || pos.len() >= (6 * dim).max(64));
    let mut eff_allow_dense = allow_dense;
    if allow_damped_dense {
        let mut eff_cfg = *fisher_damping;
        if corr_thresh_override.is_some() {
            eff_cfg.min_alpha = eff_cfg.min_alpha.max(0.10);
        }
        if let Some(promoted) =
            fit_whitened_fisher_damped_metric(pos, grad, diag, &eff_cfg, max_dense_dim)
        {
            if dim > 64 && promoted.has_severe_pencil_mismatch() {
                // High-D bimodal or severely nonlinearly curved target where `Cov(q)` and
                // `Cov(g)^{-1}` disagree by orders of magnitude: defer cleanly to `BdLr`
                // instead of falling through to unregularized dense fitting.
                eff_allow_dense = false;
            } else {
                return (promoted.metric, Some(promoted.shrinkage_alpha));
            }
        }
    }
    let base = fit_structured_metric(
        pos,
        grad,
        diag,
        eff_allow_dense,
        max_dense_dim,
        corr_thresh_override,
        max_rank_override,
        plate_blocks,
    );
    (base, None)
}

/// Merge newly collected extra-window `(new_pos, new_grad)` into an existing pooled
/// `(pooled_pos, pooled_grad)` history up to `cap`, preserving all recent draws while
/// evenly striding older draws so sample size never shrinks across extra windows.
pub(super) fn merge_pooled_histories(
    pooled_pos: &mut Vec<Vec<f64>>,
    pooled_grad: &mut Vec<Vec<f64>>,
    new_pos: Vec<Vec<f64>>,
    new_grad: Vec<Vec<f64>>,
    cap: usize,
) {
    let n_new = new_pos.len().min(new_grad.len());
    if n_new == 0 {
        return;
    }
    let total = pooled_pos.len() + n_new;
    if total <= cap {
        pooled_pos.extend(new_pos.into_iter().take(n_new));
        pooled_grad.extend(new_grad.into_iter().take(n_new));
        return;
    }
    let keep_old = cap.saturating_sub(n_new);
    if keep_old == 0 {
        *pooled_pos = new_pos.into_iter().take(cap).collect();
        *pooled_grad = new_grad.into_iter().take(cap).collect();
        return;
    }
    let old_len = pooled_pos.len();
    let mut kept_pos = Vec::with_capacity(cap);
    let mut kept_grad = Vec::with_capacity(cap);
    for k in 0..keep_old {
        let idx = (k * old_len) / keep_old;
        kept_pos.push(pooled_pos[idx].clone());
        kept_grad.push(pooled_grad[idx].clone());
    }
    kept_pos.extend(new_pos.into_iter().take(n_new));
    kept_grad.extend(new_grad.into_iter().take(n_new));
    *pooled_pos = kept_pos;
    *pooled_grad = kept_grad;
}

/// Fit the Fisher geometric-mean metric (no `d > 64` diagonal cliff!):
/// - `d <= max_dense_dim` (default `100`, capped at `MAX_DENSE_SPD_DIM`) AND `n >= (6 * d).max(64)` ->
///   regularized Dense Fisher SPD (`d / n <= 0.167` keeps off-diagonals clean and well-conditioned),
/// - `d > 100` with uniform exchangeable `plate_blocks` -> plate-shared block metric
///   `D^{1/2} (I_K ⊗ B) D^{1/2}` (accepted only if finite & SPD),
/// - otherwise -> balanced high-rank `BdLr` (`fit_block_diag_low_rank_with_budget`,
///   `max_rank = 36` for `d <= 100`, `48` for `d > 100`, 50/50 stiff/wide split),
/// - optionally promoted via certified Ledoit-Wolf (`τ = 1.0`) shrunk empirical Fisher +
///   generalized-eigenvalue spectral damping ([`fit_whitened_fisher_damped_metric`]) when
///   `allow_dense && !diag_only`.
#[allow(clippy::too_many_arguments)]
pub(super) fn fit_cascade_metric_with_damping(
    states: &[PooledChainState],
    incumbent: &LowRankDiagMetric,
    allow_dense: bool,
    max_dense_dim: usize,
    diag_only: bool,
    corr_thresh_override: Option<f64>,
    max_rank_override: Option<usize>,
    plate_blocks: Option<&[Vec<usize>]>,
    fisher_damping: &FisherDampingConfig,
) -> (LowRankDiagMetric, Option<f64>) {
    let dim = incumbent.dim();
    let hist_cap = cascade_hist_cap(dim);
    let (pos, grad) = collect_pooled_histories(states, hist_cap);
    let diag = if pos.len() >= 8 {
        fit_fisher_diagonal_from_history(&pos, &grad, incumbent.inv_mass_diag())
    } else {
        pooled_fisher_diag_with_incumbent(states, dim, Some(incumbent.inv_mass_diag()))
    };
    if diag_only {
        return (LowRankDiagMetric::diagonal(&diag), None);
    }
    // Under severe cross-chain log-density disagreement (`lp_rhat > 1.25`, e.g., chains sitting
    // in separated basins with different local curvatures), pooling across chains corrupts a
    // full `d x d` dense covariance with between-mode variance. Defer cleanly to `BdLr` so the
    // per-coordinate geometric-mean Fisher diagonal is preserved and only Fisher-coherent
    // off-diagonal structure is installed.
    let eff_allow_dense = allow_dense && !defer_dense_for_window_lp_disagreement(dim, states);
    fit_metric_from_pooled_histories(
        &pos,
        &grad,
        &diag,
        eff_allow_dense,
        max_dense_dim,
        corr_thresh_override,
        max_rank_override,
        plate_blocks,
        fisher_damping,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fit_cascade_metric(
    states: &[PooledChainState],
    incumbent: &LowRankDiagMetric,
    allow_dense: bool,
    max_dense_dim: usize,
    diag_only: bool,
    corr_thresh_override: Option<f64>,
    max_rank_override: Option<usize>,
    plate_blocks: Option<&[Vec<usize>]>,
) -> LowRankDiagMetric {
    fit_cascade_metric_with_damping(
        states,
        incumbent,
        allow_dense,
        max_dense_dim,
        diag_only,
        corr_thresh_override,
        max_rank_override,
        plate_blocks,
        &FisherDampingConfig::disabled(),
    )
    .0
}

/// Fit the off-diagonal structure that the number of draws supports on top of `diag`.
#[allow(clippy::too_many_arguments)]
pub(in crate::cascade::engine) fn fit_structured_metric(
    pos: &[Vec<f64>],
    grad: &[Vec<f64>],
    diag: &[f64],
    allow_dense: bool,
    max_dense_dim: usize,
    corr_thresh_override: Option<f64>,
    max_rank_override: Option<usize>,
    plate_blocks: Option<&[Vec<usize>]>,
) -> LowRankDiagMetric {
    let dim = diag.len();
    if pos.len() < 48 || dim < 2 {
        return LowRankDiagMetric::diagonal(diag);
    }
    let dense_cap = max_dense_dim.min(MAX_DENSE_SPD_DIM);
    let dense_min = (6 * dim).max(64);
    if allow_dense
        && dim > 100
        && let Some(blocks) = plate_blocks
    {
        let cand = LowRankDiagMetric::fit_plate_shared_fisher_from_history(pos, grad, diag, blocks);
        if cand.has_plate()
            && cand.log_det_inv_mass().is_finite()
            && cand
                .inv_mass_diag()
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
        {
            return cand;
        }
    }
    if allow_dense && dim <= dense_cap && pos.len() >= dense_min {
        return LowRankDiagMetric::fit_dense_fisher_from_history(pos, grad, diag);
    }
    let max_rank = max_rank_override.unwrap_or(if dim > 100 { 48 } else { 36 });
    let corr_thresh = corr_thresh_override.unwrap_or(if pos.len() >= 240 { 0.25 } else { 0.32 });
    LowRankDiagMetric::fit_block_diag_low_rank_with_budget(pos, grad, diag, max_rank, corr_thresh)
}

/// Scale- & translation-invariant check that per-chain log-density histories contain no
/// extreme spikes or heavy negative tails. Requires every chain to have at least 8 finite
/// observations.
#[allow(clippy::cast_precision_loss)]
pub(super) fn check_energy_tail_ok(states: &[PooledChainState], dim: usize) -> bool {
    if states.is_empty() {
        return false;
    }
    let thresh = (6.0 * (0.5 * (dim.max(1) as f64)).sqrt()).max(18.0);
    for st in states {
        let mut lps: Vec<f64> = st
            .window_lps
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        if lps.len() < 8 {
            return false;
        }
        lps.sort_by(f64::total_cmp);
        let mid = lps.len() / 2;
        let med = if lps.len() % 2 == 1 {
            lps[mid]
        } else {
            0.5 * (lps[mid - 1] + lps[mid])
        };
        let min_lp = lps[0];
        let max_lp = lps[lps.len() - 1];
        if !med.is_finite()
            || !min_lp.is_finite()
            || !max_lp.is_finite()
            || (med - min_lp) > thresh
            || (max_lp - med) > thresh
        {
            return false;
        }
    }
    true
}

/// Check if the Stage-1 metric and freshly fit candidate metric agree closely in global scale,
/// structure (rank/blocks/dense/plate), per-coordinate diagonal variances, and deterministic
/// non-axis directional quadratic forms.
#[allow(clippy::cast_precision_loss)]
pub(super) fn metric_is_stable(old: &LowRankDiagMetric, new: &LowRankDiagMetric) -> bool {
    let d = old.dim();
    if d == 0
        || d != new.dim()
        || old.has_dense() != new.has_dense()
        || old.has_plate() != new.has_plate()
        || old.rank() != new.rank()
        || old.num_blocks() != new.num_blocks()
    {
        return false;
    }
    let scale = metric_scale_ratio(old.log_det_inv_mass(), new.log_det_inv_mass(), d);
    if !scale.is_finite() || !(0.80..=1.25).contains(&scale) {
        return false;
    }
    for (&vo, &vn) in old.inv_mass_diag().iter().zip(new.inv_mass_diag().iter()) {
        if !vo.is_finite() || !vn.is_finite() || vo <= 0.0 || vn <= 0.0 {
            return false;
        }
        if (vn / vo).ln().abs() > 0.40 {
            return false;
        }
    }
    if d >= 2 {
        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
        let mut v = vec![0.0_f64; d];
        let mut out_old = vec![0.0_f64; d];
        let mut out_new = vec![0.0_f64; d];
        let check_dir = |v: &[f64], out_old: &mut [f64], out_new: &mut [f64]| -> bool {
            old.apply_inv_mass(v, out_old);
            new.apply_inv_mass(v, out_new);
            let q_old: f64 = v.iter().zip(out_old.iter()).map(|(a, b)| a * b).sum();
            let q_new: f64 = v.iter().zip(out_new.iter()).map(|(a, b)| a * b).sum();
            q_old.is_finite()
                && q_new.is_finite()
                && q_old > 0.0
                && q_new > 0.0
                && (q_new / q_old).ln().abs() <= 0.40
        };
        let step = (d / 16).max(1);
        for i in (0..d - 1).step_by(step) {
            for sign in [1.0_f64, -1.0_f64] {
                v[i] = inv_sqrt2;
                v[i + 1] = sign * inv_sqrt2;
                let ok = check_dir(&v, &mut out_old, &mut out_new);
                v[i] = 0.0;
                v[i + 1] = 0.0;
                if !ok {
                    return false;
                }
            }
        }
        let inv_sqrt_d = (d as f64).sqrt().recip();
        for pat in 0..4_u64 {
            for (i, vi) in v.iter_mut().enumerate() {
                let bit = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ pat.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    >> 63;
                *vi = if bit == 0 { inv_sqrt_d } else { -inv_sqrt_d };
            }
            if !check_dir(&v, &mut out_old, &mut out_new) {
                return false;
            }
        }
    }
    true
}

/// Check whether per-chain step sizes are mutually aligned and settled relative to `final_step_size`.
pub(super) fn eps_is_aligned(states: &[PooledChainState]) -> bool {
    let mut min_eps = f64::INFINITY;
    let mut max_eps = 0.0_f64;
    for st in states {
        let f_eps = st.final_step_size();
        if !f_eps.is_finite() || f_eps <= 0.0 || !st.eps.is_finite() || st.eps <= 0.0 {
            return false;
        }
        if (st.eps / f_eps).ln().abs() > 0.40 {
            return false;
        }
        min_eps = min_eps.min(f_eps);
        max_eps = max_eps.max(f_eps);
    }
    min_eps.is_finite() && min_eps > 0.0 && (max_eps / min_eps) <= 1.8
}

/// Compute across-chain split-Rhat on the recent window log-densities, or `None` if fewer
/// than 2 chains / 16 finite samples are available or if the statistic is undefined (`NaN`,
/// e.g. identical constant chains).
///
/// Preserves `+inf` returned by `numenomics-diag` for distinct constant chains (e.g. chains
/// stuck at different log-density levels) so severe-disagreement guards (`> 1.25`) treat
/// distinct frozen chains as maximally disagreeing rather than silently skipping deferral.
pub(super) fn window_lp_rhat(states: &[PooledChainState]) -> Option<f64> {
    let n_chains = states.len();
    if n_chains < 2 {
        return None;
    }
    let min_len = states.iter().map(|s| s.window_lps.len()).min().unwrap_or(0);
    if min_len < 16 {
        return None;
    }
    let mut flat = Vec::with_capacity(n_chains * min_len);
    for s in states {
        let tail = &s.window_lps[s.window_lps.len() - min_len..];
        if !simd::all_finite(tail) {
            return None;
        }
        flat.extend_from_slice(tail);
    }
    let mut ws = numenomics_diag::DiagnosticWorkspace::new(n_chains, min_len);
    let rhat = ws.compute_rhat_contiguous(&flat, n_chains, min_len).value;
    (rhat.is_finite() || (rhat.is_infinite() && rhat.is_sign_positive())).then_some(rhat)
}

/// Whether current-window cross-chain log-density disagreement is severe (`rhat > 1.25`,
/// including `+inf` for distinct constant chains) at `dim >= 32`, deferring dense promotion to
/// structured `BdLr`.
#[inline]
pub(super) fn defer_dense_for_window_lp_disagreement(
    dim: usize,
    states: &[PooledChainState],
) -> bool {
    dim >= 32 && window_lp_rhat(states).is_some_and(|rh| rh > 1.25)
}

/// Check whether across-chain split-Rhat on the recent window log-densities is clean (`<= 1.05`).
pub(super) fn window_lp_rhat_clean(states: &[PooledChainState]) -> bool {
    window_lp_rhat(states).is_some_and(|rhat| rhat <= 1.05)
}

/// Stage-2 high-D mixing summary across `window_lps` and all coordinates (or symmetry
/// invariants when `symmetry` is active).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Stage2MixingStats {
    pub(super) lp_rhat: f64,
    pub(super) lp_ess: f64,
    pub(super) n_lp_total: usize,
    pub(super) med_rhat: f64,
    pub(super) med_ess: f64,
    pub(super) n_draws_total: usize,
}

/// Measure Stage-2 mixing across `window_lps` and the tail 75% of Stage-2 draws, reusing one
/// [`numenomics_diag::DiagnosticWorkspace`] and contiguous draw buffer across all coordinates.
#[allow(clippy::cast_precision_loss)]
pub(super) fn measure_stage2_mixing(
    states: &[PooledChainState],
    symmetry: Option<&CoordinateSymmetry>,
) -> Option<Stage2MixingStats> {
    let n_chains = states.len();
    if n_chains < 2 {
        return None;
    }
    let lp_min = states.iter().map(|s| s.window_lps.len()).min().unwrap_or(0);
    if lp_min < 32 {
        return None;
    }
    let mut lp_flat = Vec::with_capacity(n_chains * lp_min);
    for s in states {
        let tail = &s.window_lps[s.window_lps.len() - lp_min..];
        if !simd::all_finite(tail) {
            return None;
        }
        lp_flat.extend_from_slice(tail);
    }
    let mut ws = numenomics_diag::DiagnosticWorkspace::new(n_chains, lp_min);
    let (lp_rhat, lp_ess) = ws.compute_rhat_and_bulk_ess_contiguous(&lp_flat, n_chains, lp_min);
    let lp_rhat = lp_rhat.value;

    let min_len = states
        .iter()
        .map(|s| s.adapter_histories().0.len())
        .min()
        .unwrap_or(0);
    let tail_len = min_len.saturating_sub(min_len / 4);
    if tail_len < 32 {
        return None;
    }
    let chains: Vec<&[Vec<f64>]> = states
        .iter()
        .map(|s| {
            let h = s.adapter_histories().0;
            &h[h.len() - tail_len..]
        })
        .collect();
    let d = chains[0][0].len();
    if d == 0 {
        return None;
    }

    ws.prepare(n_chains, tail_len);
    let mut flat = Vec::with_capacity(n_chains * tail_len);
    let n_series = symmetry.map_or(d, |s| s.invariants().len());
    let mut rhats = Vec::with_capacity(n_series);
    let mut esss = Vec::with_capacity(n_series);

    if let Some(sym) = symmetry {
        let invariants = sym.invariants();
        if invariants.is_empty() {
            return None;
        }
        for inv in &invariants {
            flat.clear();
            for ch in &chains {
                for x in *ch {
                    let v = inv(x);
                    if !v.is_finite() {
                        return None;
                    }
                    flat.push(v);
                }
            }
            let (rh, es) = ws.compute_rhat_and_bulk_ess_contiguous(&flat, n_chains, tail_len);
            let rh = rh.value;
            if !rh.is_finite() || !es.is_finite() {
                return None;
            }
            rhats.push(rh);
            esss.push(es);
        }
    } else {
        for coord in 0..d {
            flat.clear();
            for ch in &chains {
                for x in *ch {
                    let v = x[coord];
                    if !v.is_finite() {
                        return None;
                    }
                    flat.push(v);
                }
            }
            let (rh, es) = ws.compute_rhat_and_bulk_ess_contiguous(&flat, n_chains, tail_len);
            let rh = rh.value;
            if !rh.is_finite() || !es.is_finite() {
                return None;
            }
            rhats.push(rh);
            esss.push(es);
        }
    }

    rhats.sort_by(f64::total_cmp);
    esss.sort_by(f64::total_cmp);
    let med_rhat = rhats[rhats.len() / 2];
    let med_ess = esss[esss.len() / 2];
    Some(Stage2MixingStats {
        lp_rhat,
        lp_ess,
        n_lp_total: lp_min * n_chains,
        med_rhat,
        med_ess,
        n_draws_total: tail_len * n_chains,
    })
}

/// Measure Stage-3 `(lp_rhat, lp_ess, n_lp_total)` across chains.
pub(super) fn measure_window_lp_mixing(states: &[PooledChainState]) -> Option<(f64, f64, usize)> {
    let n_chains = states.len();
    if n_chains < 2 {
        return None;
    }
    let min_len = states.iter().map(|s| s.window_lps.len()).min().unwrap_or(0);
    if min_len < 32 {
        return None;
    }
    let mut flat = Vec::with_capacity(n_chains * min_len);
    for s in states {
        let tail = &s.window_lps[s.window_lps.len() - min_len..];
        if !simd::all_finite(tail) {
            return None;
        }
        flat.extend_from_slice(tail);
    }
    let mut ws = numenomics_diag::DiagnosticWorkspace::new(n_chains, min_len);
    let (rhat, ess) = ws.compute_rhat_and_bulk_ess_contiguous(&flat, n_chains, min_len);
    let rhat = rhat.value;
    if rhat.is_finite() && ess.is_finite() {
        Some((rhat, ess, min_len * n_chains))
    } else {
        None
    }
}

/// Symmetrize a `PlateShared` block-diagonal metric (`M^{-1} = D^{1/2} (I_K ⊗ B) D^{1/2}`)
/// in `O(K m^2 + m^3)` time with zero `d x d` dense allocation, preserving exact `G`-invariance
/// even when `d > MAX_DENSE_SPD_DIM`.
#[allow(clippy::cast_precision_loss)]
pub(super) fn symmetrize_plate_metric(
    metric: &LowRankDiagMetric,
    symmetry: &CoordinateSymmetry,
    blocks: &[Vec<usize>],
) -> Option<LowRankDiagMetric> {
    let d = metric.dim();
    if !metric.has_plate() || blocks.len() < 2 {
        return None;
    }
    let m = blocks[0].len();
    if !(2..=MAX_DENSE_SPD_DIM).contains(&m) || blocks.iter().any(|b| b.len() != m) {
        return None;
    }
    let mut seen = vec![false; d];
    for blk in blocks {
        for &idx in blk {
            if idx >= d || seen[idx] {
                return None;
            }
            seen[idx] = true;
        }
    }

    // Two independent orbit probes verify cross-block orbit alignment and flag any intra-block
    // coordinate orbit collisions in O(d).
    let mut p1: Vec<f64> = (0..d)
        .map(|i| 2.0 + ((i as f64 + 1.0) * std::f64::consts::GOLDEN_RATIO).sin())
        .collect();
    let mut p2: Vec<f64> = (0..d)
        .map(|i| 2.0 + ((i as f64 + 1.0) * core::f64::consts::E).cos())
        .collect();
    symmetry.symmetrize_diag(&mut p1);
    symmetry.symmetrize_diag(&mut p2);

    let base = &blocks[0];
    for blk in blocks.iter().skip(1) {
        for r in 0..m {
            if (p1[blk[r]] - p1[base[r]]).abs() > 1e-10 || (p2[blk[r]] - p2[base[r]]).abs() > 1e-10
            {
                return None;
            }
        }
    }

    // Extract the shared `m x m` whitened block `B` directly from `metric` on `blocks[0]`.
    let scales = metric.diag_scales();
    let mut e = vec![0.0_f64; d];
    let mut col = vec![0.0_f64; d];
    let mut b_shared = vec![0.0_f64; m * m];
    for c in 0..m {
        let idx_c = base[c];
        let sc = scales[idx_c];
        if !sc.is_finite() || sc <= 0.0 {
            return None;
        }
        e[idx_c] = 1.0;
        metric.apply_inv_mass(&e, &mut col);
        e[idx_c] = 0.0;
        for r in 0..m {
            let idx_r = base[r];
            let sr = scales[idx_r];
            if !sr.is_finite() || sr <= 0.0 {
                return None;
            }
            b_shared[r * m + c] = col[idx_r] / (sr * sc);
        }
    }

    // Exact block-averaged SPD matrix `M_bar = (1/K) sum_h M_hh`.
    let inv_k = (blocks.len() as f64).recip();
    let mut m_bar = vec![0.0_f64; m * m];
    for r in 0..m {
        for c in 0..=r {
            let mut s_prod = 0.0_f64;
            for blk in blocks {
                s_prod += scales[blk[r]] * scales[blk[c]];
            }
            let b_rc = 0.5 * (b_shared[r * m + c] + b_shared[c * m + r]);
            let val = b_rc * (s_prod * inv_k);
            m_bar[r * m + c] = val;
            m_bar[c * m + r] = val;
        }
    }

    // Zero any off-diagonal entry inside `M_bar` whose coordinates either have differing minimal
    // sign-flip supports or collide in an intra-block permutation orbit (preserving strict SPD
    // and guaranteeing exact `G`-invariance).
    let mut intra_collision = vec![false; m];
    for r in 0..m {
        for c in (r + 1)..m {
            if (p1[base[r]] - p1[base[c]]).abs() <= 1e-10
                && (p2[base[r]] - p2[base[c]]).abs() <= 1e-10
            {
                intra_collision[r] = true;
                intra_collision[c] = true;
            }
        }
    }
    // Verify uniform block sign-flip invariance in O(1) `align` calls when `base` is itself
    // the minimal-support pure sign flip of `base[0]` (no strict subset `S ⊂ base` can be a
    // pure sign flip, else `S` or `base \ S` would strictly beat minimality). Fall back to
    // per-coordinate support checks only for externally supplied `ModelGraph` plates.
    let mut base_sorted = base.clone();
    base_sorted.sort_unstable();
    let uniform_block_flip =
        crate::cascade::engine::minimal_pure_sign_flip_support(symmetry, d, base[0])
            .is_some_and(|sup| sup == base_sorted);
    let sign_supports: Option<Vec<Option<Vec<usize>>>> = if uniform_block_flip {
        None
    } else {
        Some(
            base.iter()
                .map(|&idx| {
                    crate::cascade::engine::minimal_pure_sign_flip_support(symmetry, d, idx)
                })
                .collect(),
        )
    };
    for r in 0..m {
        for c in (r + 1)..m {
            let sign_mismatch = sign_supports
                .as_ref()
                .is_some_and(|sups| sups[r].is_none() || sups[r] != sups[c]);
            if intra_collision[r] || intra_collision[c] || sign_mismatch {
                m_bar[r * m + c] = 0.0;
                m_bar[c * m + r] = 0.0;
            }
        }
    }

    let mut diag_sym = metric.inv_mass_diag().to_vec();
    symmetry.symmetrize_diag(&mut diag_sym);
    for r in 0..m {
        let d_rr = if intra_collision[r] {
            diag_sym[base[r]]
        } else {
            m_bar[r * m + r]
        };
        if !d_rr.is_finite() || d_rr <= 0.0 {
            return None;
        }
        m_bar[r * m + r] = d_rr;
        for blk in blocks {
            diag_sym[blk[r]] = d_rr;
        }
    }
    let inv_sqrt: Vec<f64> = (0..m).map(|r| m_bar[r * m + r].sqrt().recip()).collect();
    let mut corr = vec![0.0_f64; m * m];
    for r in 0..m {
        corr[r * m + r] = 1.0;
        for c in 0..r {
            let v = (m_bar[r * m + c] * inv_sqrt[r] * inv_sqrt[c]).clamp(-0.999_999, 0.999_999);
            corr[r * m + c] = v;
            corr[c * m + r] = v;
        }
    }
    numenomics_ir::linalg::cholesky_f64(&mut corr, m).ok()?;
    let out = LowRankDiagMetric::from_plate_shared_blocks(&diag_sym, blocks.to_vec(), &corr);
    out.has_plate().then_some(out)
}

/// Project a fitted [`LowRankDiagMetric`] onto the exact `G`-invariant SPD subspace via
/// Reynolds averaging ([`CoordinateSymmetry::symmetrize_spd`]), eliminating cross-copy metric
/// distortion when chains traverse connected symmetry copies.
///
/// For `PlateShared` block-diagonal metrics (including `d > MAX_DENSE_SPD_DIM`), preserves and
/// averages the shared `m x m` block in `O(K m^2 + m^3)` instead of collapsing to diagonal.
/// Otherwise respects `allow_dense` and the fitted metric structure via the Anneal-verified
/// `symmetrize_metric_use_dense` gate: only materializes a dense `d × d` Reynolds projection when
/// `allow_dense` is true and `metric.has_dense()` holds.
pub(super) fn symmetrize_metric(
    metric: LowRankDiagMetric,
    symmetry: &CoordinateSymmetry,
    allow_dense: bool,
    plate_blocks: Option<&[Vec<usize>]>,
) -> LowRankDiagMetric {
    let d = metric.dim();
    if d < 2 {
        return metric;
    }
    if metric.has_plate()
        && let Some(blocks) = plate_blocks
        && let Some(sym_plate) = symmetrize_plate_metric(&metric, symmetry, blocks)
    {
        return sym_plate;
    }
    let use_dense = numenomics_kernels::coordinate_symmetry::symmetrize_metric_use_dense(
        u32::from(allow_dense),
        u32::from(metric.has_dense()),
        u32::try_from(d).unwrap_or(u32::MAX),
        u32::try_from(MAX_DENSE_SPD_DIM).unwrap_or(u32::MAX),
    ) == 1;
    if !use_dense {
        let mut diag = metric.inv_mass_diag().to_vec();
        symmetry.symmetrize_diag(&mut diag);
        return LowRankDiagMetric::diagonal(&diag);
    }
    let mut mat = vec![0.0_f64; d * d];
    let mut e = vec![0.0_f64; d];
    let mut col = vec![0.0_f64; d];
    for j in 0..d {
        e[j] = 1.0;
        metric.apply_inv_mass(&e, &mut col);
        e[j] = 0.0;
        for i in 0..d {
            mat[i * d + j] = col[i];
        }
    }
    symmetry.symmetrize_spd(&mut mat, d);

    let mut diag = vec![0.0_f64; d];
    for i in 0..d {
        let v = mat[i * d + i];
        if !v.is_finite() || v <= 0.0 {
            let mut fallback = metric.inv_mass_diag().to_vec();
            symmetry.symmetrize_diag(&mut fallback);
            return LowRankDiagMetric::diagonal(&fallback);
        }
        diag[i] = v;
    }
    let inv_sqrt: Vec<f64> = diag.iter().map(|v| v.sqrt().recip()).collect();
    let mut corr = vec![0.0_f64; d * d];
    for i in 0..d {
        corr[i * d + i] = 1.0;
        for j in 0..i {
            let v = (mat[i * d + j] * inv_sqrt[i] * inv_sqrt[j]).clamp(-0.999_999, 0.999_999);
            corr[i * d + j] = v;
            corr[j * d + i] = v;
        }
    }
    if numenomics_ir::linalg::cholesky_f64(&mut corr, d).is_ok() {
        LowRankDiagMetric::from_dense_cholesky(&diag, &corr)
    } else {
        LowRankDiagMetric::diagonal(&diag)
    }
}

/// Move chains into one copy of the posterior, so that the metric fitted to all of them fits each.
pub(super) fn align_states(
    states: &mut [PooledChainState],
    symmetry: Option<&CoordinateSymmetry>,
    log_density: impl FnMut(&[f64]) -> f64,
) {
    let Some(symmetry) = symmetry else { return };
    let chains: Vec<&[Vec<f64>]> = states.iter().map(|s| s.adapter_histories().0).collect();
    if chains.iter().any(|c| c.is_empty()) {
        return;
    }
    let moves = align_chains(&chains, symmetry, log_density);
    for (state, g) in states.iter_mut().zip(moves) {
        if let Some(g) = g {
            state.map_coordinates(|x| g.apply(x));
        }
    }
}

/// Whether Phase-0 scouting certified a strictly single surviving basin with zero converged pruned
/// modes (`basins.len() == 1 && !pruned_basins.iter().any(|b| b.converged)`). Unconverged tail
/// stalls in `pruned_basins` match [`basins_to_weigh`]'s convention and do not indicate a second
/// stationary mode.
#[inline]
pub(super) fn is_strictly_unimodal_scout(
    basins: &[DiscoveredBasin],
    pruned_basins: &[DiscoveredBasin],
) -> bool {
    basins.len() == 1 && !pruned_basins.iter().any(|b| b.converged)
}

/// Whether any chain currently has a collapsed step size (`min_eps < 0.25 * median_eps`) using
/// `min(final_step_size(), eps)` (must be evaluated BEFORE `refresh_steps_across_chains` clamps
/// step sizes upward).
pub(super) fn has_collapsed_warmup_step(states: &[PooledChainState]) -> bool {
    let mut es: Vec<f64> = states
        .iter()
        .filter_map(|s| {
            let e = if s.eps.is_finite() && s.eps > 0.0 {
                s.final_step_size().min(s.eps)
            } else {
                s.final_step_size()
            };
            (e.is_finite() && e > 0.0).then_some(e)
        })
        .collect();
    if es.len() < 2 {
        return false;
    }
    es.sort_by(f64::total_cmp);
    let med = es[es.len() / 2];
    es[0] < 0.25 * med
}

/// Outcome of a pooled extra-window metric refit shared by the opt-in warmup disagreement guard
/// and the pure-MCMC collapsed-neck warmup continuation loop.
pub(super) struct ExtraWindowMetricOutcome {
    pub(super) metric: LowRankDiagMetric,
    pub(super) best_metric_samples: usize,
    pub(super) fisher_alpha: Option<f64>,
    pub(super) dis_metrics: Option<WarmupDisagreementMetrics>,
    /// `Some((scale, struct_changed))` when `metric` was updated and step sizes should refresh;
    /// `None` when the incumbent metric was preserved to prevent a dense/plate/sample downgrade.
    pub(super) refresh: Option<(f64, bool)>,
}

/// Pool newly collected draws from `states` into `(pooled_pos, pooled_grad)` and refit a metric
/// without ever downgrading an incumbent dense/plate metric or replacing a metric fitted on
/// strictly more draws (e.g. under a budget/deadline-truncated extra window).
#[allow(clippy::too_many_arguments)]
pub(super) fn refit_extra_window_pooled_metric(
    states: &[PooledChainState],
    incumbent: &LowRankDiagMetric,
    pooled_pos: &mut Vec<Vec<f64>>,
    pooled_grad: &mut Vec<Vec<f64>>,
    hist_cap: usize,
    best_metric_samples: usize,
    allow_dense_metric: bool,
    max_dense_dim: usize,
    corr_override: Option<f64>,
    max_rank_override: Option<usize>,
    plate_blocks: Option<&[Vec<usize>]>,
    fisher_damping: &FisherDampingConfig,
    symmetry_connected: bool,
    sym: Option<&CoordinateSymmetry>,
) -> ExtraWindowMetricOutcome {
    let d = incumbent.dim();
    let (ex_pos, ex_grad) = collect_pooled_histories(states, hist_cap);
    merge_pooled_histories(pooled_pos, pooled_grad, ex_pos, ex_grad, hist_cap);

    let old_ld = incumbent.log_det_inv_mass();
    let old_dense = incumbent.has_dense();
    let old_plate = incumbent.has_plate();
    let old_rank = incumbent.rank();
    let pooled_diag = if pooled_pos.len() >= 8 {
        fit_fisher_diagonal_from_history(pooled_pos, pooled_grad, incumbent.inv_mass_diag())
    } else {
        pooled_fisher_diag_with_incumbent(states, d, Some(incumbent.inv_mass_diag()))
    };
    let eff_allow_dense = allow_dense_metric && !defer_dense_for_window_lp_disagreement(d, states);
    let (mut next_metric, next_alpha) = fit_metric_from_pooled_histories(
        pooled_pos,
        pooled_grad,
        &pooled_diag,
        eff_allow_dense,
        max_dense_dim,
        corr_override,
        max_rank_override,
        plate_blocks,
        fisher_damping,
    );
    if symmetry_connected && let Some(s) = sym {
        next_metric = symmetrize_metric(next_metric, s, eff_allow_dense, plate_blocks);
    }

    let would_downgrade = (old_dense && !next_metric.has_dense())
        || (old_plate && !next_metric.has_plate() && !next_metric.has_dense())
        || pooled_pos.len() < best_metric_samples;
    if would_downgrade {
        ExtraWindowMetricOutcome {
            metric: incumbent.clone(),
            best_metric_samples,
            fisher_alpha: None,
            dis_metrics: measure_warmup_disagreement(states, sym, 1.0),
            refresh: None,
        }
    } else {
        let ex_scale = metric_scale_ratio(old_ld, next_metric.log_det_inv_mass(), d);
        let ex_shift = ex_scale.max(ex_scale.recip());
        let ex_struct_changed = old_dense != next_metric.has_dense()
            || old_plate != next_metric.has_plate()
            || (old_rank == 0) != (next_metric.rank() == 0)
            || !(0.35..=3.0).contains(&ex_scale);
        ExtraWindowMetricOutcome {
            metric: next_metric,
            best_metric_samples: pooled_pos.len(),
            fisher_alpha: next_alpha,
            dis_metrics: measure_warmup_disagreement(states, sym, ex_shift),
            refresh: Some((ex_scale, ex_struct_changed)),
        }
    }
}

/// Post-Stage-3 step-size safety clamp: cap excessively large outlier `final_step_size()` values
/// down to `3.0 * median_eps`, while NEVER forcing a converged Stage-3 chain's step size UP past
/// its own adapted stability limit right before production (which would otherwise cause 100%
/// immediate divergences and freeze the chain across all production draws).
///
/// Returns `(chain_idx, eps_i, median_eps)` for every chain whose converged `final_step_size()`
/// collapsed severely (`eps_i < 0.05 * median_eps` or `eps_i < 1e-4`) so the caller can run
/// targeted warmup-only re-adaptation or record an explicit diagnostic warning / abstention rather
/// than silently sending a frozen `1e-6` chain into production.
pub(super) fn clamp_post_stage3_step_sizes_upper(
    states: &mut [PooledChainState],
) -> Vec<(usize, f64, f64)> {
    let mut collapsed = Vec::new();
    if states.len() < 2 {
        return collapsed;
    }
    let mut log_eps: Vec<f64> = states
        .iter()
        .filter_map(|s| {
            let e = s.final_step_size();
            (e.is_finite() && e > 0.0).then(|| e.ln())
        })
        .collect();
    if log_eps.len() < 2 {
        return collapsed;
    }
    log_eps.sort_by(f64::total_cmp);
    let mid = log_eps.len() / 2;
    let median_eps = if log_eps.len().is_multiple_of(2) {
        (0.5 * (log_eps[mid - 1] + log_eps[mid])).exp()
    } else {
        log_eps[mid].exp()
    };
    if !median_eps.is_finite() || median_eps <= 0.0 {
        return collapsed;
    }
    let hi = (3.0 * median_eps).clamp(1e-7, 10.0);
    let collapsed_lo = (0.05 * median_eps).max(1e-4);
    for (idx, st) in states.iter_mut().enumerate() {
        let eps_i = st.final_step_size();
        if !eps_i.is_finite() || eps_i <= 0.0 {
            st.soft_recenter_step_size(median_eps.clamp(1e-7, 10.0));
        } else if eps_i > hi {
            st.soft_recenter_step_size(hi);
        } else if eps_i < collapsed_lo {
            collapsed.push((idx, eps_i, median_eps));
        }
    }
    collapsed
}
