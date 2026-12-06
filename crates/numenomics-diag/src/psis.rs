//! Paper 14 Algorithm 2: Hurwitz-Zeta PSIS (`compute_hz_psis`).
//!
//! Matches `papers/14-psis-hurwitz-concentration/code/python/psis_theory.py`:
//! - Scale-equivariant Zhang & Stephens (2009) empirical-Bayes GPD fit (with and without WIP)
//! - GPD moment ratio `k_hat_gmr` on fitted log-spacings `T_j = ln(1 + (k_raw / sigma_raw) * X_j)`
//! - Signed nested inner-tail drift `drift = k_inner - k_raw` with `M_in = max(20, M // 2)`
//! - Second-order `k_hat_2nd = k_gmr + 0.5 * drift`
//! - Heuristic conservative `k_hat_safe = k_gmr + max(0, 0.5 * drift) + (1 + max(k_gmr, 0)) / sqrt(M)`
//! - Fisher upper-bound baseline `k_hat_fisher = k_std + (1 + max(k_std, 0)) / sqrt(M)`
//! - Midpoint PSIS smoothing `p_j = (j - 0.5) / M` truncated at `w_max`
//! - Accepts legitimate zero-weight particles (`log_w == f64::NEG_INFINITY`)
//! - Explicit [`TiedWeightsPolicy`] distinguishing Paper 08's `TiedWeightsUndefined` from
//!   Paper 14's `TiedWeightsSentinel(f64)`
//! - Honest quality thresholds (`< 0.5`: `Good`, `0.5..0.7`: `WarnInfiniteVar`, `>= 0.7`: `Fail`).

use numenomics_core::result::{ImportanceDiagnostics, TailIndexOutcome, TailIndexQuality};
use serde::{Deserialize, Serialize};

use crate::is_exact_constant;

/// Consumer policy when all importance weights (or upper-tail exceedances) are tied.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TiedWeightsPolicy {
    /// Paper 08 policy: emit `TailIndexOutcome::TiedWeightsUndefined`.
    Undefined,
    /// Paper 14 policy: emit `TailIndexOutcome::TiedWeightsSentinel(val)`.
    Sentinel(f64),
}

/// Complete output of Paper 14 Algorithm 2 Hurwitz-Zeta PSIS.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HzPsisResult {
    /// Primary Pareto tail index outcome (respecting `TiedWeightsPolicy`).
    pub tail_index: TailIndexOutcome,
    /// Zhang–Stephens empirical-Bayes GPD shape parameter `k_hat` (with WIP shrinkage).
    pub k_hat: Option<f64>,
    /// Zhang–Stephens GPD scale parameter `sigma_hat` (on scaled linear weights `exp(lw - max_lw)`).
    pub sigma_hat: Option<f64>,
    /// Fitted log-spacing generalized moment ratio `k_hat_gmr` (Paper 14 Algorithm 2).
    pub k_hat_gmr: Option<f64>,
    /// Signed nested inner-tail drift `k_inner - k_raw` (Paper 14 Algorithm 2).
    pub tail_drift: Option<f64>,
    /// Second-order drift-adjusted tail index `k_hat_2nd = k_gmr + 0.5 * drift`.
    pub k_hat_2nd: Option<f64>,
    /// Heuristic conservative safety diagnostic `k_hat_safe`.
    pub k_hat_safe: Option<f64>,
    /// Fisher-information buffered baseline `k_hat_fisher`.
    pub k_hat_fisher: Option<f64>,
    /// Honest quality tier (`< 0.5`: `Good`, `0.5..0.7`: `WarnInfiniteVar`, `>= 0.7`: `Fail`).
    pub quality: TailIndexQuality,
    /// Kish importance-sampling effective sample size `1 / sum(w_norm^2)`.
    pub ess_is: f64,
    /// Number of upper-tail order statistics `M` used.
    pub tail_len: usize,
    /// Pareto-smoothed normalized log-weights (same length as input).
    pub smoothed_log_weights: Vec<f64>,
}

impl HzPsisResult {
    /// Convert into the Layer 0 [`ImportanceDiagnostics`] value type paired with `WeightedParticles`.
    #[must_use]
    pub const fn to_importance_diagnostics(&self) -> ImportanceDiagnostics {
        ImportanceDiagnostics {
            tail_index: self.tail_index,
            k_hat_gmr: self.k_hat_gmr,
            k_hat_2nd: self.k_hat_2nd,
            k_hat_safe: self.k_hat_safe,
            k_hat_fisher: self.k_hat_fisher,
            tail_drift: self.tail_drift,
            quality: self.quality,
            ess_is: self.ess_is,
            tail_len: self.tail_len,
        }
    }
}

/// Classify a tail index `k` using honest thresholds (`< 0.5`, `0.5..0.7`, `>= 0.7`).
#[must_use]
pub fn classify_tail_index(k: f64) -> TailIndexQuality {
    if !k.is_finite() || k >= 0.7 {
        TailIndexQuality::Fail
    } else if k >= 0.5 {
        TailIndexQuality::WarnInfiniteVar
    } else {
        TailIndexQuality::Good
    }
}

/// Fitted Zhang–Stephens GPD parameters (both unshrunk and WIP-shrunk shape sharing the
/// identical scale parameter `sigma`).
struct GpdFit {
    k_raw: f64,
    k_wip: f64,
    sigma: f64,
}

/// Scale-equivariant Zhang & Stephens (2009) empirical-Bayes GPD fit on sorted non-negative
/// exceedances `x_sorted`, matching `psis_theory.py::gpdfit_zhang_stephens`.
///
/// Computes both the unshrunk (`k_raw`) and weakly-informative-prior shrunk (`k_wip`) shape
/// estimates in a single grid pass. Normalizes `x_sorted` by `x_max` before fitting so
/// multiplying inputs by any `c > 0` leaves `k_hat` invariant and scales `sigma_hat` by `c`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn fit_gpd_zhang_stephens(x_sorted: &[f64]) -> Option<GpdFit> {
    let n = x_sorted.len();
    if n < 5 {
        return None;
    }
    let n_f = n as f64;
    let x_max = x_sorted[n - 1];
    if x_max <= 0.0 || !x_max.is_finite() {
        return None;
    }

    // Dimensionless normalization guarantees exact scale equivariance.
    let xn: Vec<f64> = x_sorted.iter().map(|&x| x / x_max).collect();
    let q25_idx = ((n_f / 4.0 + 0.5).floor() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let mut x_25 = xn[q25_idx];
    if x_25 <= 0.0 {
        x_25 = xn.iter().copied().find(|&v| v > 0.0)?;
    }

    // Grid size m = 30 + floor(sqrt(n)) (Zhang & Stephens 2009; Vehtari et al. 2024).
    let m = 30 + (n_f.sqrt().floor() as usize);
    let m_f = m as f64;
    let mean_xn = xn.iter().sum::<f64>() / n_f;

    let mut theta_grid = Vec::with_capacity(m);
    let mut l_theta = Vec::with_capacity(m);

    for j in 1..=m {
        let j_f = j as f64;
        // Dimensionless prior quantile grid (xn[-1] == 1.0):
        let theta = 1.0 + (1.0 - (m_f / (j_f - 0.5)).sqrt()) / (3.0 * x_25);

        let mut sum_log = 0.0;
        for &xi in &xn {
            let arg = (-theta * xi).max(-1.0 + 1e-300);
            sum_log += arg.ln_1p();
        }
        let k_t = sum_log / n_f;
        let sigma_t = if theta.abs() > 1e-12 {
            -k_t / theta
        } else {
            mean_xn
        };
        if sigma_t <= 0.0 || !sigma_t.is_finite() || !k_t.is_finite() {
            continue;
        }
        let ll = -n_f * (sigma_t.ln() + k_t + 1.0);
        if ll.is_finite() {
            theta_grid.push(theta);
            l_theta.push(ll);
        }
    }

    if theta_grid.is_empty() {
        return Some(GpdFit {
            k_raw: 0.0,
            k_wip: 0.5,
            sigma: x_25 * x_max,
        });
    }

    let max_l = l_theta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut weights = Vec::with_capacity(theta_grid.len());
    let mut sum_w = 0.0;
    for &ll in &l_theta {
        let w = (ll - max_l).exp();
        weights.push(w);
        sum_w += w;
    }

    let theta_hat = if sum_w <= 0.0 || !sum_w.is_finite() {
        let best_idx = l_theta
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx);
        theta_grid[best_idx]
    } else {
        theta_grid
            .iter()
            .zip(weights.iter())
            .map(|(&t, &w)| t * (w / sum_w))
            .sum()
    };

    let mut sum_log = 0.0;
    for &xi in &xn {
        let arg = (-theta_hat * xi).max(-1.0 + 1e-300);
        sum_log += arg.ln_1p();
    }
    let k_raw = sum_log / n_f;
    let sigma_norm = if theta_hat.abs() > 1e-12 {
        -k_raw / theta_hat
    } else {
        mean_xn
    };

    // Weakly informative shrinkage toward 0.5 with prior weight 10 (Vehtari et al. 2024).
    let k_wip = (n_f * k_raw + 10.0 * 0.5) / (n_f + 10.0);

    let sigma = sigma_norm * x_max;
    if k_raw.is_finite() && k_wip.is_finite() && sigma.is_finite() && sigma > 0.0 {
        Some(GpdFit {
            k_raw,
            k_wip,
            sigma,
        })
    } else {
        None
    }
}

/// GPD quantile function `F^{-1}(p; k, sigma)` for `p in (0, 1)`.
#[inline]
fn gpd_quantile(p: f64, k: f64, sigma: f64) -> f64 {
    if k.abs() < 1e-8 {
        -sigma * (-p).ln_1p()
    } else {
        (sigma / k) * ((1.0 - p).powf(-k) - 1.0)
    }
}

/// Compute Kish ESS and normalized log-weights from raw log-weights (accepts `-inf` zero weights).
fn normalize_log_weights_and_ess(log_weights: &[f64]) -> (Vec<f64>, f64) {
    let max_lw = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_lw.is_finite() {
        return (vec![f64::NEG_INFINITY; log_weights.len()], 0.0);
    }
    let mut sum_exp = 0.0;
    for &lw in log_weights {
        if lw.is_finite() {
            sum_exp += (lw - max_lw).exp();
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return (vec![f64::NEG_INFINITY; log_weights.len()], 0.0);
    }
    let lse = max_lw + sum_exp.ln();
    let mut norm_lw = Vec::with_capacity(log_weights.len());
    let mut sum_sq = 0.0;
    for &lw in log_weights {
        if lw.is_finite() {
            let nlw = lw - lse;
            norm_lw.push(nlw);
            let w = nlw.exp();
            sum_sq += w * w;
        } else {
            norm_lw.push(f64::NEG_INFINITY);
        }
    }
    let ess = if sum_sq > 0.0 && sum_sq.is_finite() {
        1.0 / sum_sq
    } else {
        0.0
    };
    (norm_lw, ess)
}

fn empty_fail_result(norm_lw: Vec<f64>, ess_is: f64, tail_len: usize) -> HzPsisResult {
    HzPsisResult {
        tail_index: TailIndexOutcome::TiedWeightsUndefined,
        k_hat: None,
        sigma_hat: None,
        k_hat_gmr: None,
        tail_drift: None,
        k_hat_2nd: None,
        k_hat_safe: None,
        k_hat_fisher: None,
        quality: TailIndexQuality::Fail,
        ess_is,
        tail_len,
        smoothed_log_weights: norm_lw,
    }
}

fn tied_result(
    policy: TiedWeightsPolicy,
    norm_lw: Vec<f64>,
    ess_is: f64,
    tail_len: usize,
) -> HzPsisResult {
    let (tail_index, quality) = match policy {
        TiedWeightsPolicy::Undefined => (
            TailIndexOutcome::TiedWeightsUndefined,
            TailIndexQuality::Fail,
        ),
        TiedWeightsPolicy::Sentinel(val) => (
            TailIndexOutcome::TiedWeightsSentinel(val),
            classify_tail_index(val),
        ),
    };
    HzPsisResult {
        tail_index,
        k_hat: None,
        sigma_hat: None,
        k_hat_gmr: None,
        tail_drift: None,
        k_hat_2nd: None,
        k_hat_safe: None,
        k_hat_fisher: None,
        quality,
        ess_is,
        tail_len,
        smoothed_log_weights: norm_lw,
    }
}

/// Compute Paper 14 Algorithm 2 Hurwitz-Zeta PSIS diagnostics and midpoint-smoothed log-weights.
///
/// Accepts legitimate zero-weight particles (`log_w == f64::NEG_INFINITY`), rejects `NaN` / `+inf`,
/// and matches `psis_theory.py::khat_second_order_diagnostic` (with `z_alpha = 1.0`) and
/// `psis_theory.py::psis_smooth` exactly.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
pub fn compute_hz_psis(log_weights: &[f64], policy: TiedWeightsPolicy) -> HzPsisResult {
    let s = log_weights.len();
    // Reject NaN or +infinity, while permitting legitimate zero-weight particles (-infinity).
    if s < 5
        || log_weights
            .iter()
            .any(|&w| w.is_nan() || w == f64::INFINITY)
    {
        let (norm_lw, ess_is) = normalize_log_weights_and_ess(log_weights);
        return empty_fail_result(norm_lw, ess_is, 0);
    }

    let max_lw = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let (norm_lw, ess_is) = normalize_log_weights_and_ess(log_weights);
    if !max_lw.is_finite() {
        // All weights are -inf (zero mass).
        return empty_fail_result(norm_lw, ess_is, 0);
    }

    // Exact tied-weights detection.
    if is_exact_constant(log_weights) {
        return tied_result(policy, norm_lw, ess_is, 0);
    }

    // Standard tail length M = min(floor(0.2 * S), floor(3 * sqrt(S))).
    // Require 5 <= M < S (matching psis_theory.py: `S < 5 or M < 5 or M >= S`).
    // For S == 5, S - 1 == 4 < 5, so return cleanly without panicking.
    if s < 6 {
        return empty_fail_result(norm_lw, ess_is, 0);
    }
    let s_f = s as f64;
    let m_raw = ((0.2 * s_f).floor() as usize).min((3.0 * s_f.sqrt()).floor() as usize);
    let m = m_raw.clamp(5, s - 1);

    // Convert to overflow-free scaled linear weights w_i = exp(lw_i - max_lw) in [0, 1].
    // Legitimate zero-weight particles (lw_i == -inf) map cleanly to w_i == 0.0.
    let w_scaled: Vec<f64> = log_weights
        .iter()
        .map(|&lw| {
            if lw.is_finite() {
                (lw - max_lw).exp()
            } else {
                0.0
            }
        })
        .collect();

    // Partition at `threshold_idx` in O(S) and sort only the top `m` indices in O(M log M).
    // Tie-breaking by original index `(w_scaled[i], i)` matches stable mergesort bit-for-bit.
    let mut order: Vec<usize> = (0..s).collect();
    let threshold_idx = s - m - 1;
    let cmp_stable =
        |&a: &usize, &b: &usize| w_scaled[a].total_cmp(&w_scaled[b]).then_with(|| a.cmp(&b));
    order.select_nth_unstable_by(threshold_idx, cmp_stable);
    let u = w_scaled[order[threshold_idx]];
    let tail_indices = &mut order[s - m..];
    tail_indices.sort_unstable_by(cmp_stable);
    let tail: Vec<f64> = tail_indices.iter().map(|&idx| w_scaled[idx]).collect();
    let exceedances: Vec<f64> = tail.iter().map(|&w| w - u).collect();

    // If all tail exceedances are zero (tied upper tail).
    if exceedances[m - 1] <= 0.0 {
        return tied_result(policy, norm_lw, ess_is, m);
    }

    // Paper 14 Algorithm 2: single Zhang–Stephens fit yielding both WIP-shrunk (`k_std`)
    // and unshrunk (`k_raw`) shapes with shared scale `sigma_std == sig_raw`.
    let Some(gpd) = fit_gpd_zhang_stephens(&exceedances) else {
        return empty_fail_result(norm_lw, ess_is, m);
    };
    let k_std = gpd.k_wip;
    let sigma_std = gpd.sigma;
    let k_raw = gpd.k_raw;
    let sig_raw = gpd.sigma;

    // GPD moment ratio on fitted log-spacings:
    // T_j = log1p(max((k_raw / sig_raw) * exc_j, 0.0)), k_gmr = M2 / (2 * M1).
    let m_f = m as f64;
    let k_gmr = if k_raw > 1e-4 && sig_raw > 0.0 {
        let ratio = k_raw / sig_raw;
        let mut m1 = 0.0;
        let mut m2 = 0.0;
        for &exc in &exceedances {
            let t = (ratio * exc).max(0.0).ln_1p();
            m1 += t;
            m2 += t * t;
        }
        m1 /= m_f;
        m2 /= m_f;
        if m1 > 1e-12 && m1.is_finite() && m2.is_finite() {
            m2 / (2.0 * m1)
        } else {
            k_raw
        }
    } else {
        k_raw
    };

    // Nested inner threshold M_in = max(20, M // 2) strictly inside the POT tail (unshrunk).
    let m_in = (m / 2).max(20);
    let k_in = if m_in + 2 < m {
        let u_in = tail[m - m_in - 1];
        let inner_exc: Vec<f64> = tail[m - m_in..].iter().map(|&w| w - u_in).collect();
        fit_gpd_zhang_stephens(&inner_exc).map_or(k_raw, |fit| fit.k_raw)
    } else {
        k_raw
    };

    // Signed nested-tail drift, second-order point diagnostic, safety buffer, and Fisher baseline
    // (Paper 14 Algorithm 2 with default z_alpha = 1.0).
    let z_alpha = 1.0_f64;
    let drift = k_in - k_raw;
    let k_2nd = k_gmr + 0.5 * drift;
    let se_fisher = (1.0 + k_gmr.max(0.0)) / m_f.sqrt();
    let k_safe = k_gmr + (0.5 * drift).max(0.0) + z_alpha * se_fisher;
    let se_std = (1.0 + k_std.max(0.0)) / m_f.sqrt();
    let k_fisher = k_std + z_alpha * se_std;

    // Standard Vehtari et al. (2024) midpoint PSIS smoothing: p_j = (j - 0.5) / M, truncated at w_max.
    let mut smoothed_raw = log_weights.to_vec();
    let w_max = tail[m - 1];
    for (rank_0, &orig_idx) in tail_indices.iter().enumerate() {
        let p = ((rank_0 as f64) + 0.5) / m_f;
        let q_gpd = gpd_quantile(p, k_std, sigma_std);
        let w_new = (u + q_gpd).min(w_max);
        smoothed_raw[orig_idx] = if w_new > 0.0 && w_new.is_finite() {
            w_new.ln() + max_lw
        } else {
            f64::NEG_INFINITY
        };
    }
    let (smoothed_log_weights, _) = normalize_log_weights_and_ess(&smoothed_raw);

    let quality = classify_tail_index(k_std);

    HzPsisResult {
        tail_index: TailIndexOutcome::Finite(k_std),
        k_hat: Some(k_std),
        sigma_hat: Some(sigma_std),
        k_hat_gmr: Some(k_gmr),
        tail_drift: Some(drift),
        k_hat_2nd: Some(k_2nd),
        k_hat_safe: Some(k_safe),
        k_hat_fisher: Some(k_fisher),
        quality,
        ess_is,
        tail_len: m,
        smoothed_log_weights,
    }
}
