//! Paper 14 Algorithm 2: Hurwitz-Zeta PSIS (`compute_hz_psis`).
//!
//! Combines Zhang & Stephens (2009) scale-equivariant empirical-Bayes GPD fitting with:
//! - fitted log-spacing moment ratio `k_hat_gmr`
//! - nested inner-tail `tail_drift`
//! - second-order `k_hat_2nd`, heuristic conservative `k_hat_safe`, and Fisher buffer `k_hat_fisher`
//! - explicit [`TiedWeightsPolicy`] distinguishing Paper 08's `TiedWeightsUndefined` from
//!   Paper 14's `TiedWeightsSentinel(f64)`
//! - honest quality thresholds (`< 0.5`: `Good`, `0.5..0.7`: `WarnInfiniteVar`, `>= 0.7`: `Fail`).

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
    /// Zhang–Stephens empirical-Bayes GPD shape parameter `k_hat`.
    pub k_hat: Option<f64>,
    /// Zhang–Stephens GPD scale parameter `sigma_hat`.
    pub sigma_hat: Option<f64>,
    /// Fitted log-spacing generalized moment ratio `k_hat_gmr`.
    pub k_hat_gmr: Option<f64>,
    /// Nested inner-tail drift `|k_outer - k_inner|`.
    pub tail_drift: Option<f64>,
    /// Second-order drift-adjusted tail index `k_hat_2nd`.
    pub k_hat_2nd: Option<f64>,
    /// Heuristic conservative tail index `k_hat_safe`.
    pub k_hat_safe: Option<f64>,
    /// Fisher-information buffered tail index `k_hat_fisher` (upper 95% asymptotic bound).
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

/// Zhang & Stephens (2009) scale-equivariant empirical-Bayes GPD fit on sorted positive exceedances `x`.
///
/// Returns `(k_hat, sigma_hat)` where `k_hat` is the Pareto shape (`xi` in extreme-value notation).
#[allow(clippy::cast_precision_loss)]
fn fit_gpd_zhang_stephens(x_sorted: &[f64]) -> Option<(f64, f64)> {
    let n = x_sorted.len();
    if n < 5 {
        return None;
    }
    let n_f = n as f64;
    let x_max = x_sorted[n - 1];
    if x_max <= 0.0 || !x_max.is_finite() {
        return None;
    }

    // 25th percentile order statistic x_{(floor(n/4 + 0.5))}.
    let q25_idx = (n / 4).min(n - 1);
    let x_25 = x_sorted[q25_idx].max(f64::MIN_POSITIVE);

    // Grid size m = 30 + floor(sqrt(n)) (Zhang & Stephens 2009; Vehtari et al. 2024).
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let m = 30 + (n_f.sqrt().floor() as usize);
    let m_f = m as f64;

    let mut theta_grid = Vec::with_capacity(m);
    let mut l_theta = Vec::with_capacity(m);

    for j in 1..=m {
        let j_f = j as f64;
        // Prior quantile grid: theta_j = 1/x_max + (1 - sqrt(m / (j - 0.5))) / (3 * x_25)
        let theta = 1.0 / x_max + (1.0 - (m_f / (j_f - 0.5)).sqrt()) / (3.0 * x_25);
        // Profile log-likelihood l(theta) for GPD with xi = mean(ln(1 - theta * x_i))
        // and sigma = -xi / theta > 0:
        // l(theta) = n * (ln(-theta / xi) - xi - 1).
        let mut sum_log = 0.0;
        let mut valid = true;
        for &xi in x_sorted {
            let arg = 1.0 - theta * xi;
            if arg <= 0.0 || !arg.is_finite() {
                valid = false;
                break;
            }
            sum_log += arg.ln();
        }
        if !valid {
            continue;
        }
        let xi_t = sum_log / n_f;
        let ratio = -theta / xi_t;
        if xi_t.abs() < 1e-15 || ratio <= 0.0 || !ratio.is_finite() {
            continue;
        }
        let ll = n_f * (ratio.ln() - xi_t - 1.0);
        if ll.is_finite() {
            theta_grid.push(theta);
            l_theta.push(ll);
        }
    }

    if theta_grid.is_empty() {
        return None;
    }

    // Posterior weights w_j = exp(l_j - max_l) / sum(exp(l_r - max_l)).
    let max_l = l_theta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut weights = Vec::with_capacity(theta_grid.len());
    let mut sum_w = 0.0;
    for &ll in &l_theta {
        let w = (ll - max_l).exp();
        weights.push(w);
        sum_w += w;
    }
    if sum_w <= 0.0 || !sum_w.is_finite() {
        return None;
    }

    let theta_hat: f64 = theta_grid
        .iter()
        .zip(weights.iter())
        .map(|(&t, &w)| t * (w / sum_w))
        .sum();

    // xi_hat (Pareto k_hat) = +mean(ln(1 - theta_hat * x_i))
    let mut sum_log = 0.0;
    for &xi in x_sorted {
        let arg = 1.0 - theta_hat * xi;
        if arg <= 0.0 || !arg.is_finite() {
            return None;
        }
        sum_log += arg.ln();
    }
    let mut k_hat = sum_log / n_f;
    let sigma_hat = if theta_hat.abs() > 1e-15 {
        (-k_hat / theta_hat).abs()
    } else {
        x_sorted.iter().sum::<f64>() / n_f
    };

    // Weakly informative shrinkage toward 0.5 for small tail length M (Vehtari et al. 2024):
    // k_shrunk = (n * k_hat + 10 * 0.5) / (n + 10)
    k_hat = (n_f * k_hat + 5.0) / (n_f + 10.0);

    if k_hat.is_finite() && sigma_hat.is_finite() && sigma_hat > 0.0 {
        Some((k_hat, sigma_hat))
    } else {
        None
    }
}

/// Fitted log-spacing moment ratio (`k_hat_gmr`) on sorted upper-tail log-weights.
///
/// For a Pareto tail with shape `k > 0`, log-exceedances `y_j = lw_{(n-M+j)} - lw_{(n-M)}`
/// follow `Exp(1/k)` asymptotically, so `mean(y)` estimates `k` and the 2nd-moment ratio
/// `0.5 * mean(y^2) / mean(y)` captures higher-order tail heaviness.
#[allow(clippy::cast_precision_loss)]
fn compute_log_spacing_gmr(tail_lw_sorted: &[f64], threshold_lw: f64) -> Option<f64> {
    let m = tail_lw_sorted.len();
    if m < 3 {
        return None;
    }
    let m_f = m as f64;
    let mut m1 = 0.0;
    let mut m2 = 0.0;
    for &lw in tail_lw_sorted {
        let y = (lw - threshold_lw).max(0.0);
        m1 += y;
        m2 += y * y;
    }
    m1 /= m_f;
    m2 /= m_f;
    if m1 <= 0.0 || !m1.is_finite() || !m2.is_finite() {
        return None;
    }
    // Generalized moment ratio: 0.5 * E[Y^2] / E[Y] (equals k for exact Pareto, increases for heavier tails).
    Some(0.5 * m2 / m1)
}

/// Compute Kish ESS and normalized log-weights from raw log-weights.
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
        sum_exp += (lw - max_lw).exp();
    }
    let lse = max_lw + sum_exp.ln();
    let mut norm_lw = Vec::with_capacity(log_weights.len());
    let mut sum_sq = 0.0;
    for &lw in log_weights {
        let nlw = lw - lse;
        norm_lw.push(nlw);
        let w = nlw.exp();
        sum_sq += w * w;
    }
    let ess = if sum_sq > 0.0 && sum_sq.is_finite() {
        1.0 / sum_sq
    } else {
        0.0
    };
    (norm_lw, ess)
}

/// Compute Paper 14 Algorithm 2 Hurwitz-Zeta PSIS diagnostics and smoothed log-weights.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
pub fn compute_hz_psis(log_weights: &[f64], policy: TiedWeightsPolicy) -> HzPsisResult {
    let s = log_weights.len();
    if s < 5 || log_weights.iter().any(|w| !w.is_finite()) {
        let (norm_lw, ess_is) = normalize_log_weights_and_ess(log_weights);
        return HzPsisResult {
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
            tail_len: 0,
            smoothed_log_weights: norm_lw,
        };
    }

    let (norm_lw, ess_is) = normalize_log_weights_and_ess(log_weights);

    // Exact tied-weights detection.
    if is_exact_constant(log_weights) {
        let (tail_index, quality) = match policy {
            TiedWeightsPolicy::Undefined => {
                (TailIndexOutcome::TiedWeightsUndefined, TailIndexQuality::Fail)
            }
            TiedWeightsPolicy::Sentinel(val) => (
                TailIndexOutcome::TiedWeightsSentinel(val),
                classify_tail_index(val),
            ),
        };
        return HzPsisResult {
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
            tail_len: 0,
            smoothed_log_weights: norm_lw,
        };
    }

    // Standard tail length M = min(floor(0.2 * S), floor(3 * sqrt(S))), clamped to [5, S - 1].
    let s_f = s as f64;
    let m_raw = ((0.2 * s_f).floor() as usize).min((3.0 * s_f.sqrt()).floor() as usize);
    let m = m_raw.clamp(5, s - 1);

    // Sort indices by log_weights ascending.
    let mut order: Vec<usize> = (0..s).collect();
    order.sort_by(|&a, &b| log_weights[a].total_cmp(&log_weights[b]));

    let threshold_idx = s - m - 1;
    let threshold_lw = log_weights[order[threshold_idx]];
    let tail_indices = &order[s - m..];
    let tail_lw: Vec<f64> = tail_indices.iter().map(|&idx| log_weights[idx]).collect();

    // Linear-scale exceedances above threshold: z_j = exp(lw_j - threshold_lw) - 1.
    let exceedances: Vec<f64> = tail_lw
        .iter()
        .map(|&lw| (lw - threshold_lw).exp_m1())
        .collect();

    // If all tail exceedances are zero (tied upper tail).
    if exceedances.iter().all(|&z| z <= 0.0) {
        let (tail_index, quality) = match policy {
            TiedWeightsPolicy::Undefined => {
                (TailIndexOutcome::TiedWeightsUndefined, TailIndexQuality::Fail)
            }
            TiedWeightsPolicy::Sentinel(val) => (
                TailIndexOutcome::TiedWeightsSentinel(val),
                classify_tail_index(val),
            ),
        };
        return HzPsisResult {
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
            tail_len: m,
            smoothed_log_weights: norm_lw,
        };
    }

    // Primary Zhang–Stephens GPD fit on outer tail M.
    let Some((k_hat, sigma_hat)) = fit_gpd_zhang_stephens(&exceedances) else {
        return HzPsisResult {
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
            tail_len: m,
            smoothed_log_weights: norm_lw,
        };
    };

    // Fitted log-spacing moment ratio `k_hat_gmr`.
    let k_hat_gmr = compute_log_spacing_gmr(&tail_lw, threshold_lw);

    // Nested inner-tail fit on top M_inner = max(5, M / 2) exceedances.
    let m_inner = (m / 2).max(5).min(m);
    let inner_threshold_lw = log_weights[order[s - m_inner - 1]];
    let inner_exceedances: Vec<f64> = order[s - m_inner..]
        .iter()
        .map(|&idx| (log_weights[idx] - inner_threshold_lw).exp_m1())
        .collect();
    let k_inner = fit_gpd_zhang_stephens(&inner_exceedances).map(|(ki, _)| ki);

    let tail_drift = k_inner.map(|ki| (ki - k_hat).abs());
    let k_hat_2nd = match (k_inner, k_hat_gmr) {
        (Some(ki), Some(gmr)) => Some(ki.max(f64::midpoint(k_hat, gmr))),
        (Some(ki), None) => Some(ki),
        (None, Some(gmr)) => Some(f64::midpoint(k_hat, gmr)),
        (None, None) => Some(k_hat),
    };

    // Heuristic conservative `k_hat_safe` = max(k_hat, k_hat_2nd) + tail_drift.
    let k_hat_safe = Some(
        k_hat.max(k_hat_2nd.unwrap_or(k_hat)) + tail_drift.unwrap_or(0.0),
    );

    // Fisher information buffer: asymptotic SE of GPD shape k is (1 + k) / sqrt(M) (for k > -0.5).
    let fisher_se = (1.0 + k_hat).max(0.1) / (m as f64).sqrt();
    let k_hat_fisher = Some(k_hat + 1.644_853_626_951_472_2 * fisher_se);

    // Pareto-smooth the upper tail order statistics using fitted GPD quantiles.
    let mut smoothed_raw = log_weights.to_vec();
    let max_raw = log_weights[order[s - 1]];
    let m_f = m as f64;
    for (rank_0, &orig_idx) in tail_indices.iter().enumerate() {
        let p = ((rank_0 as f64) + 0.5) / m_f;
        let q_gpd = if k_hat.abs() < 1e-8 {
            -sigma_hat * (1.0 - p).ln()
        } else {
            (sigma_hat / k_hat) * ((1.0 - p).powf(-k_hat) - 1.0)
        };
        let smoothed_lw = threshold_lw + q_gpd.max(0.0).ln_1p();
        // Truncate at max raw log-weight (Vehtari et al. 2024).
        smoothed_raw[orig_idx] = smoothed_lw.min(max_raw);
    }
    let (smoothed_log_weights, ess_smoothed) = normalize_log_weights_and_ess(&smoothed_raw);
    let _ = ess_smoothed;

    let quality = classify_tail_index(k_hat);

    HzPsisResult {
        tail_index: TailIndexOutcome::Finite(k_hat),
        k_hat: Some(k_hat),
        sigma_hat: Some(sigma_hat),
        k_hat_gmr,
        tail_drift,
        k_hat_2nd,
        k_hat_safe,
        k_hat_fisher,
        quality,
        ess_is,
        tail_len: m,
        smoothed_log_weights,
    }
}
