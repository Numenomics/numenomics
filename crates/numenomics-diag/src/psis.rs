//! Paper 14 Algorithms 1 & 2: Hurwitz-Zeta Debiased PSIS (`compute_hz_psis`).
//!
//! Matches `papers/14-psis-hurwitz-concentration/code/python/psis_theory.py`:
//! - Machine-precision analytic continuation of the Hurwitz zeta function `zeta(s, a)` via
//!   Euler–Maclaurin summation (DLMF 25.11.43)
//! - Exact Hurwitz-zeta zero `delta*(k)` solving `zeta(k, delta*) = 0` and precomputed degree-10
//!   Chebyshev approximation `hurwitz_zero_offset_fast(k)` on `[0, 0.995]`
//! - Algorithm 1: SE-regularized Hurwitz-zeta plotting-position offset `delta_reg(k_hat, M)` with
//!   `p_j = (j - delta_reg) / M`, `k_eval = min(k_hat, 0.96)`, uncapped on `0 < k_hat < 1`
//!   (plus `PureOffset`, `Analytic`, and `StandardMidpoint` modes via [`HzPsisConfig`])
//! - Scale-equivariant Zhang & Stephens (2009) empirical-Bayes GPD fit (with and without WIP)
//! - Algorithm 2: GPD moment ratio `k_hat_gmr`, signed nested inner-tail drift `drift`,
//!   second-order `k_hat_2nd`, conservative `k_hat_safe`, and Fisher baseline `k_hat_fisher`
//! - Accepts legitimate zero-weight particles (`log_w == f64::NEG_INFINITY`)
//! - Explicit [`TiedWeightsPolicy`] distinguishing Paper 08's `TiedWeightsUndefined` from
//!   Paper 14's `TiedWeightsSentinel(f64)`
//! - Honest quality thresholds (`< 0.5`: `Good`, `0.5..0.7`: `WarnInfiniteVar`, `>= 0.7`: `Fail`).

use numenomics_core::result::{ImportanceDiagnostics, TailIndexOutcome, TailIndexQuality};
use serde::{Deserialize, Serialize};

use crate::{f64_to_sortable_u64, is_exact_constant};

/// Bernoulli numbers `B_{2r} / (2r)!` for `r = 1..=7` (DLMF 25.11.43).
const BERN_OVER_FACT: [f64; 7] = [
    1.0 / 12.0,
    -1.0 / 720.0,
    1.0 / 30_240.0,
    -1.0 / 1_209_600.0,
    1.0 / 47_900_160.0,
    -691.0 / 1_307_674_368_000.0,
    1.0 / 74_724_249_600.0,
];

/// Upper domain endpoint for the precomputed Chebyshev approximation of `delta*(k) / (1 - k)`.
const CHEB_KMAX: f64 = 0.995;

/// Precomputed degree-10 Chebyshev coefficients for `g(k) = delta*(k) / (1 - k)` on `[0, 0.995]`.
/// Grid-verified max `|delta_Cheb(k) - delta*(k)| <= 7.5e-5` (Paper 14 Section 5 / `psis_theory.py`).
#[allow(clippy::excessive_precision)]
const CHEB_COEFFS: [f64; 11] = [
    6.575_232_122_744_175_68e-01,
    2.023_451_884_767_726_31e-01,
    6.225_501_166_917_236_93e-02,
    2.542_045_888_831_086_58e-02,
    1.206_707_293_772_760_72e-02,
    6.327_404_068_806_489_17e-03,
    3.550_592_910_294_178_56e-03,
    2.076_781_324_199_672_08e-03,
    1.226_817_133_963_799_31e-03,
    6.909_960_263_156_926_09e-04,
    3.124_414_238_285_213_77e-04,
];

/// Smoothing mode for Paper 14 Algorithm 1 (`HZ-PSIS`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum HzPsisMode {
    /// Paper 14 Algorithm 1 default: SE-regularized Hurwitz-zeta offset
    /// `p_j = (j - delta_reg(k_hat, M)) / M` with `k_eval = min(k_hat, k_eval_cap)`.
    SeReg,
    /// Unregularized Hurwitz-zero offset `p_j = (j - delta*(min(k_hat, k_cap))) / M`.
    PureOffset {
        /// Upper cap applied to `k_hat` before evaluating `delta*(k)`.
        k_cap: f64,
    },
    /// Midpoint quantiles with SE-regularized multiplicative tail-exceedance rescaling toward
    /// the integrated-GPD excess mean `sigma_hat / (1 - k_eval)`.
    Analytic,
    /// Standard Vehtari et al. (2024) midpoint PSIS (`p_j = (j - 0.5) / M`, capped at `w_max`).
    StandardMidpoint,
}

/// Configuration for Paper 14 Algorithms 1 & 2 ([`compute_hz_psis_with_config`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HzPsisConfig {
    /// Policy when all importance weights (or upper-tail exceedances) are tied.
    pub policy: TiedWeightsPolicy,
    /// Paper 14 Algorithm 1 tail-smoothing mode (default: [`HzPsisMode::SeReg`]).
    pub mode: HzPsisMode,
    /// Regularization scale `c_reg` in `SNR = (1 - k_hat) / (c_reg * SE(k_hat))` (default: `1.5`).
    pub c_reg: f64,
    /// Upper GPD evaluation cap `k_eval_cap` for `0 < k_hat < 1` (default: `0.96`).
    pub k_eval_cap: f64,
    /// Whether to cap smoothed tail weights at the sample maximum `w_{(S)}` on `0 < k_hat < 1`
    /// (default: `false` per Paper 14 Algorithm 1; ignored for `StandardMidpoint`, which always caps).
    pub truncate_max: bool,
    /// Use exact Newton root finding (`hurwitz_zero_offset`) instead of the degree-10 Chebyshev
    /// approximation (`hurwitz_zero_offset_fast`) for `delta*(k_eff)` (default: `false`).
    pub exact_offset: bool,
}

impl Default for HzPsisConfig {
    fn default() -> Self {
        Self {
            policy: TiedWeightsPolicy::Undefined,
            mode: HzPsisMode::SeReg,
            c_reg: 1.5,
            k_eval_cap: 0.96,
            truncate_max: false,
            exact_offset: false,
        }
    }
}

/// Analytic continuation of the Hurwitz zeta function `zeta(s, a)` for `s > 0`, `s != 1`, `a > 0`.
///
/// Uses the Euler–Maclaurin summation identity (DLMF 25.11.43) with `N = 12` direct terms and
/// 7 Bernoulli correction terms (`B_2..B_14`), matching `psis_theory.py::hurwitz_zeta`. Evaluates
/// the integral power `(N + a)^(1 - s)` directly and accumulates the Euler–Maclaurin correction
/// magnitudes in log space to avoid spurious underflow or `inf * 0` `NaN`s on extreme `(s, a)`.
/// Returns `f64::NAN` for out-of-domain inputs (`s <= 0`, `s == 1`, `a <= 0`, or non-finite).
#[must_use]
pub fn hurwitz_zeta(s: f64, a: f64) -> f64 {
    const N: usize = 12;
    if !s.is_finite() || !a.is_finite() || s <= 0.0 || a <= 0.0 || (s - 1.0) == 0.0 {
        return f64::NAN;
    }
    let mut finite_sum = 0.0;
    for n in 0..N {
        #[allow(clippy::cast_precision_loss)]
        let term = (a + (n as f64)).powf(-s);
        finite_sum += term;
    }
    #[allow(clippy::cast_precision_loss)]
    let na = a + (N as f64);
    if !na.is_finite() {
        return finite_sum;
    }
    let integral_term = na.powf(1.0 - s) / (s - 1.0);
    let half_term = 0.5 * na.powf(-s);

    // Accumulate Bernoulli correction terms in log space:
    //   |T_r| = |c_r| * (s / na) * na^(-s) * prod_{j=1}^{r-1} ((s + 2j - 1) / na) * ((s + 2j) / na)
    let ln_na = na.ln();
    let mut log_mag = s.ln() - (s + 1.0) * ln_na;
    let mut em_sum = 0.0;
    for (r_idx, &c_r) in BERN_OVER_FACT.iter().enumerate() {
        if !log_mag.is_nan() {
            let term = c_r * log_mag.exp();
            if term != 0.0 {
                em_sum += term;
            }
        }
        if r_idx + 1 < BERN_OVER_FACT.len() {
            #[allow(clippy::cast_precision_loss)]
            let r = (r_idx + 1) as f64;
            let log_f1 = if s > 1e100 {
                s.ln() - ln_na
            } else {
                (s + (2.0 * r - 1.0)).ln() - ln_na
            };
            let log_f2 = if s > 1e100 {
                s.ln() - ln_na
            } else {
                (s + (2.0 * r)).ln() - ln_na
            };
            log_mag += log_f1 + log_f2;
        }
    }
    finite_sum + integral_term + half_term + em_sum
}

/// Unique zero `delta*(k)` in `(0, 0.5]` solving `zeta(k, delta*) = 0` for `k in [0, 1)`.
///
/// Properties (Paper 14 Proposition 1):
/// - Strictly decreasing on `(0, 1)` since `d/da zeta(k, a) = -k * zeta(k + 1, a) < 0`.
/// - `lim_{k -> 0+} delta*(k) = 0.5` (midpoint rule).
/// - `lim_{k -> 1-} delta*(k) / (1 - k) = 1`.
///
/// Returns `None` if `k` is not finite or lies outside `[0, 1)`.
#[must_use]
pub fn hurwitz_zero_offset(k: f64) -> Option<f64> {
    if !k.is_finite() || !(0.0..1.0).contains(&k) {
        return None;
    }
    if k <= 1e-12 {
        return Some(0.5);
    }
    if k >= 1.0 - 1e-12 {
        return Some(1.0 - k);
    }
    let tol = 1e-14;
    let mut lo = 0.0_f64;
    let mut hi = 0.5_f64;
    let mut delta = (0.5 * (1.0 - k) * (1.0 + 0.5 * k)).clamp(1e-14, 0.499_999);

    for _ in 0..48 {
        let f = hurwitz_zeta(k, delta);
        if !f.is_finite() {
            delta = f64::midpoint(lo, hi);
            continue;
        }
        if f.abs() < tol {
            break;
        }
        // zeta(k, a) is strictly decreasing in a: f > 0 => root is above delta.
        if f > 0.0 {
            lo = lo.max(delta);
        } else {
            hi = hi.min(delta);
        }
        let df = -k * hurwitz_zeta(k + 1.0, delta);
        let next = if df.is_finite() && df < 0.0 {
            let cand = delta - f / df;
            if cand > lo && cand < hi {
                cand
            } else {
                f64::midpoint(lo, hi)
            }
        } else {
            f64::midpoint(lo, hi)
        };
        let step = (next - delta).abs();
        delta = next;
        if step < tol * delta.max(1e-14) {
            break;
        }
    }
    Some(delta)
}

/// Fast precomputed degree-10 Chebyshev approximation to `delta*(k)` on `[0, 0.995]`, matching
/// `psis_theory.py::hurwitz_zero_offset_fast` (max error `<= 7.5e-5` on `[0, 0.995]`, zero
/// special-function calls; falls back to exact Newton [`hurwitz_zero_offset`] on `(0.995, 1)`).
///
/// Returns `None` if `k` is not finite or lies outside `[0, 1)`.
#[must_use]
pub fn hurwitz_zero_offset_fast(k: f64) -> Option<f64> {
    if !k.is_finite() || !(0.0..1.0).contains(&k) {
        return None;
    }
    if k == 0.0 {
        return Some(0.5);
    }
    if k > CHEB_KMAX {
        return hurwitz_zero_offset(k);
    }
    let t = 2.0 * k / CHEB_KMAX - 1.0;
    // Clenshaw recurrence for sum_{n=0}^{10} c_n T_n(t).
    let mut b_next = 0.0_f64;
    let mut b_curr = 0.0_f64;
    for &c in CHEB_COEFFS[1..].iter().rev() {
        let b_new = 2.0 * t * b_curr - b_next + c;
        b_next = b_curr;
        b_curr = b_new;
    }
    let g = t * b_curr - b_next + CHEB_COEFFS[0];
    Some(((1.0 - k) * g).clamp(1e-14, 0.5))
}

/// Numerically stable `SNR^2 / (1 + SNR^2)` for `SNR = num / den` (`num >= 0`, `den > 0`),
/// computed as `(num / hypot(num, den))^2` so extreme `c_reg` never overflows `SNR^2` into `NaN`.
#[inline]
fn stable_snr_blend(num: f64, den: f64) -> f64 {
    let num = num.max(0.0);
    if num == 0.0 {
        return 0.0;
    }
    if den <= 0.0 {
        return 1.0;
    }
    let h = num.hypot(den);
    if !h.is_finite() || h == 0.0 {
        return if num >= den { 1.0 } else { 0.0 };
    }
    let r = num / h;
    r * r
}

/// Compute Paper 14 Algorithm 1's SE-regularized Hurwitz-zeta plotting-position offset
/// `delta_reg(k_hat, M)` and effective GPD evaluation shape `k_eval = min(k_hat, k_eval_cap)`.
///
/// Matches `psis_theory.py::hz_psis_offset` and Paper 14 Equation (eq:delta-reg).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn hz_psis_offset(
    k_hat: f64,
    tail_len: usize,
    c_reg: f64,
    k_eval_cap: f64,
    exact_offset: bool,
) -> (f64, f64) {
    if !k_hat.is_finite()
        || k_hat <= 0.0
        || k_hat >= 1.0
        || tail_len < 1
        || !c_reg.is_finite()
        || c_reg <= 0.0
        || !k_eval_cap.is_finite()
        || !(0.0..1.0).contains(&k_eval_cap)
    {
        return (0.5, k_hat);
    }
    let se_k = (1.0 + k_hat) / (tail_len as f64).sqrt();
    let k_eff = k_hat.min(1.0 - 0.5 * se_k).max(0.0);
    let d_star = if exact_offset {
        hurwitz_zero_offset(k_eff)
    } else {
        hurwitz_zero_offset_fast(k_eff)
    }
    .unwrap_or(0.5);
    let lam = stable_snr_blend((1.0 - k_hat).max(0.0), c_reg * se_k);
    let delta_reg = (0.5 * (1.0 - lam) + lam * d_star).clamp(1e-14, 0.5);
    let k_eval = k_hat.min(k_eval_cap);
    (delta_reg, k_eval)
}

/// Legacy default for `HzPsisResult::delta_used` when deserializing pre-Algorithm-1 JSON.
const fn default_delta_used() -> f64 {
    0.5
}

/// Consumer policy when all importance weights (or upper-tail exceedances) are tied.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TiedWeightsPolicy {
    /// Paper 08 policy: emit `TailIndexOutcome::TiedWeightsUndefined`.
    Undefined,
    /// Paper 14 policy: emit `TailIndexOutcome::TiedWeightsSentinel(val)`.
    Sentinel(f64),
}

/// Complete output of Paper 14 Algorithms 1 & 2 Hurwitz-Zeta PSIS.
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
    /// Plotting-position offset `delta` applied in Paper 14 Algorithm 1 (`delta_reg` on
    /// `0 < k_hat < 1` under `SeReg`, or `0.5` for midpoint / boundary / tied fallbacks).
    #[serde(default = "default_delta_used")]
    pub delta_used: f64,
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

/// GPD quantile function `F^{-1}(1 - q; k, sigma)` parameterized directly by upper-tail
/// probability `one_minus_p = 1 - p in (0, 1]` to avoid cancellation in `1 - p` when `delta` is small.
#[inline]
fn gpd_quantile_from_tail_prob(one_minus_p: f64, k: f64, sigma: f64) -> f64 {
    let neg_log_q = -one_minus_p.ln();
    if k.abs() < 1e-8 {
        sigma * neg_log_q
    } else {
        (sigma / k) * (k * neg_log_q).exp_m1()
    }
}

/// Compute Kish ESS and normalized log-weights from raw log-weights (accepts `-inf` zero weights),
/// normalizing in max-shifted space so extreme constant offsets (e.g. `-1e20`) never lose precision.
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
    let log_sum_exp_shifted = sum_exp.ln();
    let inv_sum = 1.0 / sum_exp;
    let mut norm_lw = Vec::with_capacity(log_weights.len());
    let mut sum_sq = 0.0;
    for &lw in log_weights {
        if lw.is_finite() {
            let shifted = lw - max_lw;
            norm_lw.push(shifted - log_sum_exp_shifted);
            let w = shifted.exp() * inv_sum;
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
        delta_used: 0.5,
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
        delta_used: 0.5,
        smoothed_log_weights: norm_lw,
    }
}

/// Compute Paper 14 Algorithm 1 (SE-regularized Hurwitz-Zeta debiased PSIS) smoothed log-weights
/// together with Algorithm 2 second-order tail diagnostics.
///
/// Accepts legitimate zero-weight particles (`log_w == f64::NEG_INFINITY`), rejects `NaN` / `+inf`,
/// and matches `psis_theory.py::hz_psis_smooth(mode="se_reg")` and
/// `psis_theory.py::khat_second_order_diagnostic(z_alpha=1.0)`.
#[must_use]
pub fn compute_hz_psis(log_weights: &[f64], policy: TiedWeightsPolicy) -> HzPsisResult {
    compute_hz_psis_with_config(
        log_weights,
        &HzPsisConfig {
            policy,
            ..HzPsisConfig::default()
        },
    )
}

/// Compute Paper 14 Algorithms 1 & 2 Hurwitz-Zeta PSIS with full control over smoothing mode
/// ([`HzPsisMode`]), regularization scale `c_reg`, evaluation cap `k_eval_cap`, sample-maximum
/// truncation, and exact vs. Chebyshev Hurwitz-zeta zero evaluation.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
pub fn compute_hz_psis_with_config(log_weights: &[f64], config: &HzPsisConfig) -> HzPsisResult {
    let policy = config.policy;
    let s = log_weights.len();
    // Single pass: validate finiteness (allow -inf, reject NaN / +inf), find max_lw, and
    // check exact constancy.
    if s < 5 {
        let (norm_lw, ess_is) = normalize_log_weights_and_ess(log_weights);
        return empty_fail_result(norm_lw, ess_is, 0);
    }
    let first_lw = log_weights[0];
    let mut max_lw = f64::NEG_INFINITY;
    let mut all_const = true;
    for &w in log_weights {
        if w.is_nan() || w == f64::INFINITY {
            let (norm_lw, ess_is) = normalize_log_weights_and_ess(log_weights);
            return empty_fail_result(norm_lw, ess_is, 0);
        }
        if w > max_lw {
            max_lw = w;
        }
        #[allow(clippy::float_cmp)]
        if w != first_lw {
            all_const = false;
        }
    }
    if !max_lw.is_finite() {
        // All weights are -inf (zero mass).
        return empty_fail_result(vec![f64::NEG_INFINITY; s], 0.0, 0);
    }

    // Standard tail length M = min(floor(0.2 * S), floor(3 * sqrt(S))) (Paper 14 Algorithm 1 Step 1).
    // Require 5 <= M < S without clamping small S up to 5 (so S < 25 always returns raw weights
    // with Fail quality, even if weights are tied).
    let s_f = s as f64;
    let m = ((0.2 * s_f).floor() as usize).min((3.0 * s_f.sqrt()).floor() as usize);
    if m < 5 || m >= s {
        let (norm_lw, ess_is) = normalize_log_weights_and_ess(log_weights);
        return empty_fail_result(norm_lw, ess_is, 0);
    }

    // Exact tied-weights detection (all weights finite and equal).
    if all_const || is_exact_constant(log_weights) {
        let norm_lw = vec![-s_f.ln(); s];
        return tied_result(policy, norm_lw, s_f, 0);
    }

    // Single O(S) exp() pass: compute overflow-free scaled linear weights w_i = exp(lw_i - max_lw)
    // in [0, 1] together with sum_exp and sum_w2 for Kish ESS (replaces 3 redundant exp() passes).
    let mut w_scaled = Vec::with_capacity(s);
    let mut sum_exp = 0.0_f64;
    let mut sum_w2 = 0.0_f64;
    for &lw in log_weights {
        let w = if lw.is_finite() {
            (lw - max_lw).exp()
        } else {
            0.0
        };
        w_scaled.push(w);
        sum_exp += w;
        sum_w2 += w * w;
    }
    let ess_is = if sum_exp > 0.0 && sum_w2 > 0.0 && sum_exp.is_finite() && sum_w2.is_finite() {
        (sum_exp * sum_exp) / sum_w2
    } else {
        0.0
    };

    let build_raw_norm_lw = || -> Vec<f64> {
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return vec![f64::NEG_INFINITY; s];
        }
        let log_sum_exp_shifted = sum_exp.ln();
        log_weights
            .iter()
            .map(|&lw| {
                if lw.is_finite() {
                    (lw - max_lw) - log_sum_exp_shifted
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect()
    };

    // Partition at `threshold_idx` in O(S) and sort only the top `m` indices in O(M log M).
    // Sorting direct `(sortable_u64, orig_idx)` tuples avoids indirect slice loads while matching
    // stable `(w_scaled[i].total_cmp, i)` ordering bit-for-bit.
    let mut order: Vec<(u64, usize)> = w_scaled
        .iter()
        .enumerate()
        .map(|(i, &w)| (f64_to_sortable_u64(w), i))
        .collect();
    let threshold_idx = s - m - 1;
    order.select_nth_unstable(threshold_idx);
    let u = w_scaled[order[threshold_idx].1];
    let tail_pairs = &mut order[s - m..];
    tail_pairs.sort_unstable();
    let mut tail = Vec::with_capacity(m);
    let mut exceedances = Vec::with_capacity(m);
    for &(_, idx) in tail_pairs.iter() {
        let w = w_scaled[idx];
        tail.push(w);
        exceedances.push(w - u);
    }

    // If all tail exceedances are zero (tied upper tail).
    if exceedances[m - 1] <= 0.0 {
        return tied_result(policy, build_raw_norm_lw(), ess_is, m);
    }

    // Paper 14 Algorithm 2: single Zhang–Stephens fit yielding both WIP-shrunk (`k_std`)
    // and unshrunk (`k_raw`) shapes with shared scale `sigma_std == sig_raw`.
    let Some(gpd) = fit_gpd_zhang_stephens(&exceedances) else {
        return empty_fail_result(build_raw_norm_lw(), ess_is, m);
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

    // Paper 14 Algorithm 1 tail smoothing in max-shifted log space (never adding `max_lw` back
    // before normalization, preserving exact shift invariance even for shifts like `-2^52`).
    // Update the `m` tail entries in `w_scaled` directly so normalizing `smoothed_log_weights`
    // needs ZERO additional O(S) `exp()` passes!
    let w_max = tail[m - 1];
    let c_reg = if config.c_reg.is_finite() && config.c_reg > 0.0 {
        config.c_reg
    } else {
        1.5
    };
    let k_eval_cap = if config.k_eval_cap.is_finite() && (0.0..1.0).contains(&config.k_eval_cap) {
        config.k_eval_cap
    } else {
        0.96
    };

    let mut tail_log_w = Vec::with_capacity(m);
    let delta_used = if k_std <= 0.0 || k_std >= 1.0 {
        // Step 4: boundary fallback (k <= 0 or k >= 1) uses capped midpoint quantiles.
        for (rank_0, &(_, orig_idx)) in tail_pairs.iter().enumerate() {
            let one_minus_p = (((m - 1 - rank_0) as f64) + 0.5) / m_f;
            let q_gpd = gpd_quantile_from_tail_prob(one_minus_p, k_std, sigma_std);
            let w_new = (u + q_gpd).min(w_max);
            if w_new > 0.0 && w_new.is_finite() {
                w_scaled[orig_idx] = w_new;
                tail_log_w.push(w_new.ln());
            } else {
                w_scaled[orig_idx] = 0.0;
                tail_log_w.push(f64::NEG_INFINITY);
            }
        }
        0.5
    } else {
        match config.mode {
            HzPsisMode::StandardMidpoint => {
                for (rank_0, &(_, orig_idx)) in tail_pairs.iter().enumerate() {
                    let one_minus_p = (((m - 1 - rank_0) as f64) + 0.5) / m_f;
                    let q_gpd = gpd_quantile_from_tail_prob(one_minus_p, k_std, sigma_std);
                    let w_new = (u + q_gpd).min(w_max);
                    if w_new > 0.0 && w_new.is_finite() {
                        w_scaled[orig_idx] = w_new;
                        tail_log_w.push(w_new.ln());
                    } else {
                        w_scaled[orig_idx] = 0.0;
                        tail_log_w.push(f64::NEG_INFINITY);
                    }
                }
                0.5
            }
            HzPsisMode::SeReg => {
                let (delta_reg, k_eval) =
                    hz_psis_offset(k_std, m, c_reg, k_eval_cap, config.exact_offset);
                for (rank_0, &(_, orig_idx)) in tail_pairs.iter().enumerate() {
                    // p_j = (j - delta_reg) / M => 1 - p_j = (M - j + delta_reg) / M
                    let one_minus_p = (((m - 1 - rank_0) as f64) + delta_reg) / m_f;
                    let q_gpd = gpd_quantile_from_tail_prob(one_minus_p, k_eval, sigma_std);
                    let mut w_new = u + q_gpd;
                    if config.truncate_max {
                        w_new = w_new.min(w_max);
                    }
                    if w_new > 0.0 && w_new.is_finite() {
                        w_scaled[orig_idx] = w_new;
                        tail_log_w.push(w_new.ln());
                    } else {
                        w_scaled[orig_idx] = 0.0;
                        tail_log_w.push(f64::NEG_INFINITY);
                    }
                }
                delta_reg
            }
            HzPsisMode::PureOffset { k_cap } => {
                let k_cap_safe = if k_cap.is_finite() && (0.0..1.0).contains(&k_cap) {
                    k_cap
                } else {
                    0.92
                };
                let k_eval = k_std.min(k_cap_safe);
                let delta_star = if config.exact_offset {
                    hurwitz_zero_offset(k_eval)
                } else {
                    hurwitz_zero_offset_fast(k_eval)
                }
                .unwrap_or(0.5);
                for (rank_0, &(_, orig_idx)) in tail_pairs.iter().enumerate() {
                    let one_minus_p = (((m - 1 - rank_0) as f64) + delta_star) / m_f;
                    let q_gpd = gpd_quantile_from_tail_prob(one_minus_p, k_eval, sigma_std);
                    let mut w_new = u + q_gpd;
                    if config.truncate_max {
                        w_new = w_new.min(w_max);
                    }
                    if w_new > 0.0 && w_new.is_finite() {
                        w_scaled[orig_idx] = w_new;
                        tail_log_w.push(w_new.ln());
                    } else {
                        w_scaled[orig_idx] = 0.0;
                        tail_log_w.push(f64::NEG_INFINITY);
                    }
                }
                delta_star
            }
            HzPsisMode::Analytic => {
                let se_k = (1.0 + k_std) / m_f.sqrt();
                let lam = stable_snr_blend((1.0 - k_std).max(0.0), c_reg * se_k);
                let k_eval = k_std.min(k_eval_cap);
                let mut q_mid = Vec::with_capacity(m);
                let mut sum_q = 0.0;
                for rank_0 in 0..m {
                    let one_minus_p = (((m - 1 - rank_0) as f64) + 0.5) / m_f;
                    let q = gpd_quantile_from_tail_prob(one_minus_p, k_eval, sigma_std);
                    q_mid.push(q);
                    sum_q += q;
                }
                let mean_q = sum_q / m_f;
                let target_mean = sigma_std / (1.0 - k_eval);
                let scale_factor = if mean_q > 0.0 && mean_q.is_finite() {
                    1.0 + lam * ((target_mean / mean_q) - 1.0)
                } else {
                    1.0
                };
                for (rank_0, &(_, orig_idx)) in tail_pairs.iter().enumerate() {
                    let mut w_new = u + q_mid[rank_0] * scale_factor;
                    if config.truncate_max {
                        w_new = w_new.min(w_max);
                    }
                    if w_new > 0.0 && w_new.is_finite() {
                        w_scaled[orig_idx] = w_new;
                        tail_log_w.push(w_new.ln());
                    } else {
                        w_scaled[orig_idx] = 0.0;
                        tail_log_w.push(f64::NEG_INFINITY);
                    }
                }
                0.5
            }
        }
    };

    let sum_smoothed: f64 = w_scaled.iter().sum();
    let smoothed_log_weights = if sum_smoothed > 0.0 && sum_smoothed.is_finite() {
        let log_sum_smoothed = sum_smoothed.ln();
        let mut out: Vec<f64> = log_weights
            .iter()
            .map(|&lw| {
                if lw.is_finite() {
                    (lw - max_lw) - log_sum_smoothed
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        for (&(_, orig_idx), &tl) in tail_pairs.iter().zip(tail_log_w.iter()) {
            out[orig_idx] = if tl.is_finite() {
                tl - log_sum_smoothed
            } else {
                f64::NEG_INFINITY
            };
        }
        out
    } else {
        // Fallback for extreme overflow in un-truncated tail weights.
        let mut smoothed_shifted: Vec<f64> = log_weights
            .iter()
            .map(|&lw| {
                if lw.is_finite() {
                    lw - max_lw
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        for (&(_, orig_idx), &tl) in tail_pairs.iter().zip(tail_log_w.iter()) {
            smoothed_shifted[orig_idx] = tl;
        }
        normalize_log_weights_and_ess(&smoothed_shifted).0
    };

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
        delta_used,
        smoothed_log_weights,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::{PhaseDomain, Substream};

    #[test]
    fn single_pass_psis_extreme_shifts_neg_inf_and_tied_weights() {
        let mut rng = Substream::new(2026, PhaseDomain::Production, 14, 0);
        let s = 400;
        // Half-integer log-weights are exact under addition of -2^52 (ULP = 0.5 in (-2^52, -2^51]).
        let base_lw: Vec<f64> = (0..s)
            .map(|i| {
                if i % 5 == 0 {
                    f64::NEG_INFINITY
                } else {
                    (-0.7 * rng.uniform_f64().ln() * 2.0).round() * 0.5
                }
            })
            .collect();

        // Extreme shift -2^52 (exact power-of-two shift) across all 4 smoothing modes.
        let shift = -f64::from_bits(0x4330_0000_0000_0000); // -2^52 exact
        let shifted_lw: Vec<f64> = base_lw
            .iter()
            .map(|&w| if w.is_finite() { w + shift } else { w })
            .collect();

        let modes = [
            HzPsisMode::SeReg,
            HzPsisMode::PureOffset { k_cap: 0.92 },
            HzPsisMode::Analytic,
            HzPsisMode::StandardMidpoint,
        ];
        for mode in modes {
            let cfg = HzPsisConfig {
                mode,
                ..HzPsisConfig::default()
            };
            let r_base = compute_hz_psis_with_config(&base_lw, &cfg);
            let r_shift = compute_hz_psis_with_config(&shifted_lw, &cfg);
            assert_eq!(r_base.tail_len, r_shift.tail_len);
            assert!(
                (r_base.k_hat.unwrap() - r_shift.k_hat.unwrap()).abs() < 1e-12,
                "mode={mode:?}: k_hat drift under -2^52 shift"
            );
            assert!(
                (r_base.ess_is - r_shift.ess_is).abs() < 1e-10,
                "mode={mode:?}: ess_is drift under -2^52 shift"
            );
            // Normalized smoothed weights must sum to 1.0 and preserve -inf positions.
            let mut sum_w = 0.0;
            for (i, (&a, &b)) in r_base
                .smoothed_log_weights
                .iter()
                .zip(r_shift.smoothed_log_weights.iter())
                .enumerate()
            {
                if base_lw[i].is_infinite() {
                    assert_eq!(a, f64::NEG_INFINITY);
                    assert_eq!(b, f64::NEG_INFINITY);
                } else {
                    assert!(
                        (a - b).abs() < 1e-11,
                        "mode={mode:?} idx={i}: shift diff a={a} b={b}"
                    );
                    sum_w += a.exp();
                }
            }
            assert!(
                (sum_w - 1.0).abs() < 1e-11,
                "mode={mode:?}: smoothed weights sum = {sum_w}"
            );
        }

        // All -inf weights -> Fail with 0 ESS and all -inf smoothed weights
        let all_neg_inf = vec![f64::NEG_INFINITY; 100];
        let r_inf = compute_hz_psis(&all_neg_inf, TiedWeightsPolicy::Undefined);
        assert_eq!(r_inf.quality, TailIndexQuality::Fail);
        assert_eq!(r_inf.ess_is, 0.0);
        assert!(
            r_inf
                .smoothed_log_weights
                .iter()
                .all(|&x| x == f64::NEG_INFINITY)
        );

        // Tied weights at extreme shift (-2^52): both policies work cleanly
        let tied = vec![shift; 200];
        let r_tied_u = compute_hz_psis(&tied, TiedWeightsPolicy::Undefined);
        assert_eq!(r_tied_u.tail_index, TailIndexOutcome::TiedWeightsUndefined);
        assert!((r_tied_u.ess_is - 200.0).abs() < 1e-12);
        let r_tied_s = compute_hz_psis(&tied, TiedWeightsPolicy::Sentinel(0.25));
        assert_eq!(
            r_tied_s.tail_index,
            TailIndexOutcome::TiedWeightsSentinel(0.25)
        );
        assert_eq!(r_tied_s.quality, TailIndexQuality::Good);
    }
}
