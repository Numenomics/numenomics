//! Multinomial No-U-Turn Sampler (NUTS) with dual-averaging step-size adaptation,
//! Welford diagonal mass-matrix adaptation, and `Philox-4x32-10` substreams.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use std::sync::Arc;

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    DensityOracle, EvalOutcome, GradEvaluator, OracleDescriptor, OracleError, SyncOracle,
};
use numenomics_core::plan::{
    ExecutionDevice, InferencePlan, NutsExecutionToken, NutsPlan, PreparedParallelRun, PreparedRun,
};
use numenomics_core::result::{
    ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResultPayload,
};
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{log_add_exp, make_provenance};

/// Diagonal or diagonal-plus-low-rank mass-matrix adaptation estimator used during NUTS warmup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MetricAdaptation {
    /// Classic Stan Welford position-variance estimator.
    #[default]
    WelfordPosition,
    /// Expanding-window geometric mean of position variance and inverse score variance
    /// (`nutpie` / Fisher adaptation), regularized in log-space.
    FisherGeometricMean,
    /// Expanding-window Fisher diagonal adaptation augmented with an `O(k d)` (`k <= 6`)
    /// low-rank whitened subspace metric ([`LowRankDiagMetric`]).
    LowRankFisher,
}

fn default_walnuts_delta_h() -> f64 {
    0.5
}

fn default_walnuts_max_halvings() -> u8 {
    4
}

/// Configuration parameters for Multinomial NUTS.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NutsConfig {
    /// Target Metropolis acceptance statistic for dual averaging (default `0.8`).
    pub target_accept: f64,
    /// Maximum binary tree depth `D` (at most `2^D - 1` leapfrog steps; default `10`).
    pub max_tree_depth: usize,
    /// Energy error threshold above which a transition is flagged divergent (default `1000.0`).
    pub max_delta_h: f64,
    /// Optional fixed initial step size; if `None`, found via Hoffman–Gelman Algorithm 4.
    pub initial_step_size: Option<f64>,
    /// Whether to adapt a diagonal inverse mass matrix during warmup (default `true`).
    pub adapt_mass_matrix: bool,
    /// Diagonal metric adaptation estimator (default `WelfordPosition` for backward compatibility;
    /// Cascade uses `FisherGeometricMean`).
    #[serde(default)]
    pub metric_adaptation: MetricAdaptation,
    /// Enable WALNUTS within-orbit dyadic micro-stepping with exact time-reversibility check
    /// (default `false` in `NutsConfig::default()`, `true` in `CascadeConfig::default()`).
    #[serde(default)]
    pub enable_walnuts_microstep: bool,
    /// Local Hamiltonian energy-error tolerance for WALNUTS micro-stepping (default `0.5`).
    #[serde(default = "default_walnuts_delta_h")]
    pub walnuts_delta_h: f64,
    /// Maximum dyadic halvings `k_max` (`2^k` micro-steps) for WALNUTS (default `4`).
    #[serde(default = "default_walnuts_max_halvings")]
    pub walnuts_max_halvings: u8,
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            target_accept: 0.8,
            max_tree_depth: 10,
            max_delta_h: 1000.0,
            initial_step_size: None,
            adapt_mass_matrix: true,
            metric_adaptation: MetricAdaptation::WelfordPosition,
            enable_walnuts_microstep: false,
            walnuts_delta_h: default_walnuts_delta_h(),
            walnuts_max_halvings: default_walnuts_max_halvings(),
        }
    }
}

/// Output of a single NUTS chain execution.
///
/// Designed so `numenomics-engine` (Layer 3) can invoke [`run_nuts_chain`] concurrently
/// over a `PreparedParallelRun` and then assemble the final [`InferenceResult`] via
/// [`assemble_nuts_result`].
#[derive(Clone, Debug, PartialEq)]
pub struct NutsChainOutput {
    /// Post-warmup draws in row-major `[n_draws, dim]` order.
    pub draws: Vec<f64>,
    /// Hamiltonian energies `H(q, p)` recorded at each post-warmup draw (for E-BFMI).
    pub energies: Vec<f64>,
    /// Count of divergent transitions during post-warmup sampling.
    pub n_divergent: u64,
    /// Adapted step size used during production sampling.
    pub final_step_size: f64,
    /// Adapted diagonal inverse mass matrix `M^{-1}`.
    pub inv_mass_diag: Vec<f64>,
}

/// Dual-averaging step-size adapter (Hoffman & Gelman 2014).
#[derive(Clone, Debug)]
struct DualAveraging {
    mu: f64,
    gamma: f64,
    t0: f64,
    kappa: f64,
    target_accept: f64,
    log_eps: f64,
    log_eps_bar: f64,
    h_bar: f64,
    m: u64,
}

impl DualAveraging {
    fn new(initial_eps: f64, target_accept: f64) -> Self {
        let eps = initial_eps.clamp(1e-7, 10.0);
        Self {
            mu: (10.0 * eps).ln(),
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            target_accept,
            log_eps: eps.ln(),
            log_eps_bar: eps.ln(),
            h_bar: 0.0,
            m: 0,
        }
    }

    fn reset(&mut self, eps: f64) {
        let clamped = eps.clamp(1e-7, 10.0);
        self.mu = (10.0 * clamped).ln();
        self.log_eps = clamped.ln();
        self.log_eps_bar = clamped.ln();
        self.h_bar = 0.0;
        self.m = 0;
    }

    /// Softly recenter dual averaging around `eps` at a window boundary without the
    /// jarring `10x` jump of [`Self::reset`].
    fn soft_recenter(&mut self, eps: f64) {
        let clamped = eps.clamp(1e-7, 10.0);
        let log_e = clamped.ln();
        self.mu = log_e;
        self.log_eps = log_e;
        self.log_eps_bar = log_e;
        self.h_bar = 0.0;
        self.m = 0;
    }

    /// Softly shift dual-averaging center and step-size state by `scale_ratio` without
    /// wiping `h_bar` or `m` momentum (used on smooth early/intermediate metric refreshes).
    fn shift_scale(&mut self, scale_ratio: f64) {
        if !scale_ratio.is_finite() || scale_ratio <= 0.0 {
            return;
        }
        let delta = scale_ratio.ln();
        self.mu = (self.mu + delta).clamp(-16.0, 4.0);
        self.log_eps = (self.log_eps + delta).clamp(-16.0, 4.0);
        self.log_eps_bar = (self.log_eps_bar + delta).clamp(-16.0, 4.0);
    }

    #[allow(clippy::cast_precision_loss)]
    fn update(&mut self, accept_stat: f64) -> f64 {
        self.m += 1;
        let m_f = self.m as f64;
        let stat = if accept_stat.is_finite() {
            accept_stat.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w = 1.0 / (m_f + self.t0);
        self.h_bar = (1.0 - w) * self.h_bar + w * (self.target_accept - stat);
        self.log_eps = (self.mu - (m_f.sqrt() / self.gamma) * self.h_bar).clamp(-16.0, 4.0);
        let eta = m_f.powf(-self.kappa);
        self.log_eps_bar = eta * self.log_eps + (1.0 - eta) * self.log_eps_bar;
        self.log_eps.exp()
    }

    fn final_step_size(&self) -> f64 {
        if self.m == 0 {
            self.log_eps.exp()
        } else {
            self.log_eps_bar.exp()
        }
    }
}

/// Online Welford variance estimator for diagonal mass-matrix adaptation.
#[derive(Clone, Debug)]
struct WelfordDiag {
    n: usize,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl WelfordDiag {
    fn new(dim: usize) -> Self {
        Self {
            n: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; dim],
        }
    }

    fn reset(&mut self) {
        self.n = 0;
        self.mean.fill(0.0);
        self.m2.fill(0.0);
    }

    #[allow(clippy::cast_precision_loss)]
    fn push(&mut self, x: &[f64]) {
        self.n += 1;
        let inv_n = 1.0 / (self.n as f64);
        let n = x.len();
        assert_eq!(self.mean.len(), n);
        assert_eq!(self.m2.len(), n);
        let x = &x[..n];
        let mean = &mut self.mean[..n];
        let m2 = &mut self.m2[..n];
        for i in 0..n {
            let xi = x[i];
            let delta = xi - mean[i];
            let new_mean = mean[i] + delta * inv_n;
            mean[i] = new_mean;
            let delta2 = xi - new_mean;
            m2[i] += delta * delta2;
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn write_regularized_variance(&self, out: &mut [f64]) {
        if self.n < 3 {
            out.fill(1.0);
            return;
        }
        let n_f = self.n as f64;
        // Stan-style shrinkage toward 1e-3 with weight 5 / (n + 5).
        let w = n_f / (n_f + 5.0);
        let shrink = (5.0 / (n_f + 5.0)) * 1e-3;
        for (dst, &m2i) in out.iter_mut().zip(self.m2.iter()) {
            let sample_var = m2i / (n_f - 1.0);
            *dst = (w * sample_var + shrink).clamp(1e-6, 1e6);
        }
    }
}

/// Compute self-normalized, leverage-triggered coordinate winsorization bounds
/// `[x_{(k)}, x_{(n - 1 - k)}]` (`k = max(1, n / 50)`).
///
/// Triggered strictly by the dimensionless variance-domination invariant
/// `max_i (x_i - mean)^2 > max_leverage * sum_j (x_j - mean)^2` (a single observation
/// accounts for more than `max_leverage` of the window's entire variance). Warmup-only
/// (frozen before production draw 0 -> zero bias).
#[allow(clippy::cast_precision_loss)]
pub(crate) fn robust_winsorize_bounds_with_leverage(
    values: &mut [f64],
    max_leverage: f64,
) -> Option<(f64, f64)> {
    let n = values.len();
    if n < 16 {
        return None;
    }
    let n_f = n as f64;
    let mean = values.iter().sum::<f64>() / n_f;
    if !mean.is_finite() {
        return None;
    }
    let mut m2 = 0.0_f64;
    let mut max_sq = 0.0_f64;
    for &v in values.iter() {
        let d = v - mean;
        let sq = d * d;
        m2 += sq;
        if sq > max_sq {
            max_sq = sq;
        }
    }
    let max_possible = ((n_f - 1.0) / n_f) * m2;
    if m2.is_finite() && max_sq <= max_leverage * max_possible {
        return None;
    }
    let k = (n / 50).max(1);
    if 2 * k >= n {
        return None;
    }
    values.select_nth_unstable_by(k, f64::total_cmp);
    let lo = values[k];
    let hi_offset = (n - 1 - k) - (k + 1);
    values[k + 1..].select_nth_unstable_by(hi_offset, f64::total_cmp);
    let hi = values[n - 1 - k];
    if lo.is_finite() && hi.is_finite() && lo < hi {
        Some((lo, hi))
    } else {
        None
    }
}

/// Row-major pre-pass computing per-coordinate `(mean, m2, max_sq)` across a slice of equal-length
/// history rows (`n >= 16`), so callers only perform strided column gathers on rare outlier
/// coordinates whose leverage exceeds `max_leverage * (n - 1) / n`.
#[allow(clippy::cast_precision_loss)]
fn compute_row_major_leverage(
    rows: &[Vec<f64>],
    dim: usize,
    mean: &mut [f64],
    m2: &mut [f64],
    max_sq: &mut [f64],
) {
    assert_eq!(mean.len(), dim);
    assert_eq!(m2.len(), dim);
    assert_eq!(max_sq.len(), dim);
    mean.fill(0.0);
    m2.fill(0.0);
    max_sq.fill(0.0);
    let inv_n = 1.0 / (rows.len() as f64);
    for row in rows {
        let r = &row[..dim];
        for j in 0..dim {
            mean[j] += r[j];
        }
    }
    for m in mean.iter_mut() {
        *m *= inv_n;
    }
    for row in rows {
        let r = &row[..dim];
        for j in 0..dim {
            let d = r[j] - mean[j];
            let sq = d * d;
            m2[j] += sq;
            if sq > max_sq[j] {
                max_sq[j] = sq;
            }
        }
    }
}

/// Position-leverage (`0.5`) winsorization bounds for warmup heavy-tail protection.
#[inline]
pub(crate) fn robust_winsorize_bounds(
    values: &mut [f64],
    _dev_buf: &mut Vec<f64>,
) -> Option<(f64, f64)> {
    robust_winsorize_bounds_with_leverage(values, 0.5)
}

/// Paired `(z, grad)` diagonal metric accumulator for Fisher geometric-mean
/// (`sqrt(v_z / v_g)`) adaptation with log-space shrinkage and warmup-only MAD/Huber
/// winsorization on retained window history (`n >= 16`).
#[derive(Clone, Debug)]
pub(crate) struct PairedMetricAdapter {
    pos: WelfordDiag,
    score: WelfordDiag,
    n_distinct: usize,
    last_pos: Vec<f64>,
    has_last: bool,
    pos_hist: Vec<Vec<f64>>,
    grad_hist: Vec<Vec<f64>>,
    hist_len: usize,
    hist_cursor: usize,
}

impl PairedMetricAdapter {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            pos: WelfordDiag::new(dim),
            score: WelfordDiag::new(dim),
            n_distinct: 0,
            last_pos: vec![0.0; dim],
            has_last: false,
            pos_hist: Vec::new(),
            grad_hist: Vec::new(),
            hist_len: 0,
            hist_cursor: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.pos.reset();
        self.score.reset();
        self.n_distinct = 0;
        self.has_last = false;
        // Retain allocated history row buffers across expanding warmup windows.
        self.hist_len = 0;
        self.hist_cursor = 0;
    }

    pub(crate) fn pos_hist(&self) -> &[Vec<f64>] {
        &self.pos_hist[..self.hist_len]
    }

    pub(crate) fn grad_hist(&self) -> &[Vec<f64>] {
        &self.grad_hist[..self.hist_len]
    }

    pub(crate) fn has_enough_samples(&self) -> bool {
        self.n_distinct >= 10 && self.pos.n >= 10
    }

    /// Accumulate a paired `(z, grad)` sample strictly on non-divergent steps with all-finite
    /// position and gradient vectors.
    pub(crate) fn push(&mut self, z: &[f64], grad: &[f64], divergent: bool) {
        if divergent || !all_finite(z) || !all_finite(grad) {
            return;
        }
        let is_distinct = if self.has_last {
            self.last_pos
                .iter()
                .zip(z.iter())
                .any(|(&a, &b)| (a - b).abs() > 0.0)
        } else {
            true
        };
        if is_distinct {
            self.n_distinct += 1;
            self.last_pos.copy_from_slice(z);
            self.has_last = true;
        }
        self.pos.push(z);
        self.score.push(grad);
        if self.hist_len < LOW_RANK_MAX_HISTORY {
            if self.hist_len < self.pos_hist.len() {
                self.pos_hist[self.hist_len].copy_from_slice(z);
                self.grad_hist[self.hist_len].copy_from_slice(grad);
            } else {
                self.pos_hist.push(z.to_vec());
                self.grad_hist.push(grad.to_vec());
            }
            self.hist_len += 1;
        } else {
            let idx = self.hist_cursor % LOW_RANK_MAX_HISTORY;
            self.pos_hist[idx].copy_from_slice(z);
            self.grad_hist[idx].copy_from_slice(grad);
            self.hist_cursor = self.hist_cursor.wrapping_add(1);
        }
    }

    /// Update diagonal inverse mass matrix `M^{-1}` in-place via Fisher geometric mean
    /// (`sqrt(v_z / v_g)`), shrinking in log-space (`w = n / (n + 5)` toward `0`, regularizing
    /// `v_z, v_g` toward `1.0`), clamping `log(m_j^{-1}) in [-ln(10^3), +ln(10^3)]`, and retaining
    /// `inv_mass[j]` on any failure.
    ///
    /// When `>= 16` samples are retained in the current window history, per-coordinate MAD/Huber
    /// winsorization (`median +/- 4.5 * 1.4826 * MAD`) protects against heavy-tail / funnel spikes.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn write_fisher_inv_mass(&self, inv_mass: &mut [f64]) {
        if self.n_distinct < 10 || self.pos.n < 10 {
            return;
        }
        let max_log = 1_000.0_f64.ln();
        let pos_hist = self.pos_hist();
        let grad_hist = self.grad_hist();
        let n_hist = pos_hist.len();
        let dim = inv_mass.len();

        let welford_n_f = self.pos.n as f64;
        let welford_denom = welford_n_f - 1.0;
        let w = welford_n_f / (welford_n_f + 5.0);

        if n_hist >= 16 {
            let n_f = n_hist as f64;
            let leverage_scale = (n_f - 1.0) / n_f;
            let pos_thresh = 0.5 * leverage_scale;
            let grad_thresh = 0.99 * leverage_scale;

            // Row-major unit-stride pre-pass avoids O(d * n_hist) strided cache misses on the
            // >99% of coordinates whose leverage stays below threshold.
            let mut mean_p = vec![0.0_f64; dim];
            let mut m2_p = vec![0.0_f64; dim];
            let mut max_sq_p = vec![0.0_f64; dim];
            compute_row_major_leverage(pos_hist, dim, &mut mean_p, &mut m2_p, &mut max_sq_p);

            let mut mean_g = vec![0.0_f64; dim];
            let mut m2_g = vec![0.0_f64; dim];
            let mut max_sq_g = vec![0.0_f64; dim];
            compute_row_major_leverage(grad_hist, dim, &mut mean_g, &mut m2_g, &mut max_sq_g);

            let mut val_buf = vec![0.0_f64; n_hist];

            for (j, slot) in inv_mass.iter_mut().enumerate() {
                let need_pos_winsor = mean_p[j].is_finite()
                    && (!m2_p[j].is_finite() || max_sq_p[j] > pos_thresh * m2_p[j]);
                let v_z = if need_pos_winsor {
                    for (t, row) in pos_hist.iter().enumerate() {
                        val_buf[t] = row[j];
                    }
                    if let Some((lo, hi)) = robust_winsorize_bounds_with_leverage(&mut val_buf, 0.5)
                    {
                        let mut mean = 0.0_f64;
                        for v in &mut val_buf {
                            *v = v.clamp(lo, hi);
                            mean += *v;
                        }
                        mean /= n_f;
                        let m2: f64 = val_buf.iter().map(|&v| (v - mean) * (v - mean)).sum();
                        m2 / (n_f - 1.0)
                    } else {
                        self.pos.m2[j] / welford_denom
                    }
                } else {
                    self.pos.m2[j] / welford_denom
                };

                // Gradients only clamp catastrophic singularity spikes (>99% of the exact
                // maximum possible leverage (n - 1)/n from a single observation) so real
                // steep-wall curvature on curved ridges uses exact Welford variance.
                let need_grad_winsor = mean_g[j].is_finite()
                    && (!m2_g[j].is_finite() || max_sq_g[j] > grad_thresh * m2_g[j]);
                let v_g = if need_grad_winsor {
                    for (t, row) in grad_hist.iter().enumerate() {
                        val_buf[t] = row[j];
                    }
                    if let Some((lo, hi)) =
                        robust_winsorize_bounds_with_leverage(&mut val_buf, 0.99)
                    {
                        let mut mean = 0.0_f64;
                        for v in &mut val_buf {
                            *v = v.clamp(lo, hi);
                            mean += *v;
                        }
                        mean /= n_f;
                        let m2: f64 = val_buf.iter().map(|&v| (v - mean) * (v - mean)).sum();
                        m2 / (n_f - 1.0)
                    } else {
                        self.score.m2[j] / welford_denom
                    }
                } else {
                    self.score.m2[j] / welford_denom
                };

                if v_z.is_finite() && v_z > 0.0 && v_g.is_finite() && v_g > 0.0 {
                    let log_var_pos = w * v_z.ln();
                    let log_var_score = w * v_g.ln();
                    let log_inv_m = (0.5 * (log_var_pos - log_var_score)).clamp(-max_log, max_log);
                    let val = log_inv_m.exp();
                    if val.is_finite() && val > 0.0 {
                        *slot = val;
                    }
                }
            }
            return;
        }

        for (j, slot) in inv_mass.iter_mut().enumerate() {
            let v_z = self.pos.m2[j] / welford_denom;
            let v_g = self.score.m2[j] / welford_denom;
            if v_z.is_finite() && v_z > 0.0 && v_g.is_finite() && v_g > 0.0 {
                let log_var_pos = w * v_z.ln();
                let log_var_score = w * v_g.ln();
                let log_inv_m = (0.5 * (log_var_pos - log_var_score)).clamp(-max_log, max_log);
                let val = log_inv_m.exp();
                if val.is_finite() && val > 0.0 {
                    *slot = val;
                }
            }
        }
    }
}

/// Schedule action at the end of a warmup step `step` (0-indexed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlowWindowAction {
    /// Continue accumulating without installing.
    None,
    /// Early fast diagonal-only Fisher install at short-window boundary (resets accumulator
    /// once enough distinct draws were collected, zero SVD cost, smooth `shift_scale`).
    DiagInstallAndReset,
    /// Intermediate full metric refresh without clearing accumulator (smooth `shift_scale`).
    RefreshKeep,
    /// Full metric install at slow-window boundary and reset accumulator for the next window.
    InstallAndReset,
}

/// Build `nutpie`-style expanding slow adaptation schedule for Fisher / `LowRankFisher` warmup.
///
/// Key properties:
/// - Short initial fast buffer (`10%`, clamped to `10..=25` draws) so diagonal Fisher adaptation
///   starts rapidly instead of burning 60–100 un-preconditioned draws.
/// - Early warmup tree-depth cap (`early_depth_end = slow_start + 25` when `n_warmup >= 100`)
///   capping `max_tree_depth` to `min(config.max_tree_depth, 5)` while the metric is identity or
///   settling after the first diagonal update.
/// - Rapid early diagonal-only Fisher windows (`15` then `25` draws, zero SVD cost) followed by
///   expanding full windows (`50`, `100`, `200`, ...) with intermediate `RefreshKeep` updates.
/// - Guaranteed long final slow window (`>= ~45%` of `n_warmup`) so the final diagonal + low-rank
///   metric is fit on converged draws, followed by a `15%` (`20..=50`) terminal step-size freeze.
fn build_warmup_schedule(
    n_warmup: usize,
    adapt_mass: bool,
) -> (usize, usize, usize, Vec<SlowWindowAction>) {
    let mut actions = vec![SlowWindowAction::None; n_warmup];
    if !adapt_mass || n_warmup < 40 {
        return (n_warmup, n_warmup, 0, actions);
    }
    let init_fast = ((n_warmup * 10) / 100).clamp(10, 25);
    let term_fast = if n_warmup >= 100 {
        ((n_warmup * 15) / 100).clamp(20, 50)
    } else {
        ((n_warmup * 15) / 100).clamp(10, 50)
    };
    if init_fast + term_fast + 20 > n_warmup {
        let slow_start = (n_warmup * 10) / 100;
        let slow_end = (n_warmup * 85) / 100;
        if slow_end > slow_start + 10 {
            actions[slow_end - 1] = SlowWindowAction::InstallAndReset;
            return (slow_start, slow_end, 0, actions);
        }
        return (n_warmup, n_warmup, 0, actions);
    }

    let slow_start = init_fast;
    let slow_end = n_warmup - term_fast;
    let early_depth_end = if n_warmup >= 100 {
        (slow_start + 25).min(slow_end)
    } else {
        0
    };
    let min_final_win = ((n_warmup * 38) / 100).max(40);

    let mut cursor = slow_start;
    let mut win_len = 15_usize;
    let mut has_full_window = false;

    while cursor < slow_end {
        let remaining = slow_end - cursor;
        let is_final = remaining < win_len + min_final_win;
        let actual_len = if is_final { remaining } else { win_len };
        let end = cursor + actual_len;
        let diag_only = !is_final && actual_len < 50;

        if diag_only {
            actions[end - 1] = SlowWindowAction::DiagInstallAndReset;
        } else {
            // Inside long windows when no full metric has been installed yet, perform an early
            // intermediate refresh at +50 draws so low-rank subspace preconditioning kicks in
            // promptly while keeping the accumulated final-window samples intact.
            if !has_full_window && actual_len >= 90 && cursor + 75 <= end {
                actions[cursor + 50 - 1] = SlowWindowAction::RefreshKeep;
            }
            // Refresh every <= 100 draws inside long windows (leaving >= 25 draws before end).
            let mut refresh = cursor + 100;
            while refresh + 25 <= end {
                actions[refresh - 1] = SlowWindowAction::RefreshKeep;
                refresh += 100;
            }
            actions[end - 1] = SlowWindowAction::InstallAndReset;
            has_full_window = true;
        }

        cursor = end;
        win_len = match win_len {
            15 => 25,
            _ => (win_len * 2).min(200),
        };
    }

    (slow_start, slow_end, early_depth_end, actions)
}

/// Maximum number of low-rank basis directions stored by [`LowRankDiagMetric`].
const MAX_LOW_RANK_DIRECTIONS: usize = 8;

/// Cap on fitted low-rank directions during Fisher subspace adaptation.
const FIT_MAX_LOW_RANK_DIRECTIONS: usize = 6;

/// Lower eigenvalue clamp `lambda_min` for low-rank metric adjustments.
const LOW_RANK_EIG_MIN: f64 = 0.05;

/// Upper eigenvalue clamp `lambda_max` for low-rank metric adjustments.
const LOW_RANK_EIG_MAX: f64 = 20.0;

/// Maximum per-window history samples retained for `O(k d)` low-rank fitting.
const LOW_RANK_MAX_HISTORY: usize = 256;

/// L1-resident tile length (`256 * 8 B = 2 KiB`) used to fuse low-rank basis projections,
/// linear combinations, and diagonal scaling without re-streaming length-`d` vectors.
const LR_TILE: usize = 256;

/// Diagonal-plus-low-rank Euclidean metric (`O(k d)` per step, zero `O(d^2)` matrices).
///
/// Represents:
/// - `M^{-1} = D^{1/2} (I + sum_{m=0}^{k-1} (lambda_m - 1) u_m u_m^T) D^{1/2}`
/// - `M^{1/2} = D^{-1/2} (I + sum_{m=0}^{k-1} (lambda_m^{-1/2} - 1) u_m u_m^T)`
///
/// where `D = diag(inv_mass_diag)` has strictly positive entries, `{u_m}` are orthonormal
/// in whitened coordinates (`u_i^T u_j = delta_{ij}`), and `lambda_m = 1 + eig_delta[m] > 0`.
/// Because `M = M^{1/2} (M^{1/2})^T` and `(M^{1/2})^T M^{-1} M^{1/2} = I`, drawing
/// `z ~ N(0, I)` and setting `p = M^{1/2} z` yields exact `p ~ N(0, M)` with kinetic
/// energy `0.5 * p^T M^{-1} p = 0.5 * ||z||^2`.
#[derive(Clone, Debug, PartialEq)]
pub struct LowRankDiagMetric {
    /// Diagonal inverse mass `D` (strictly positive).
    inv_mass_diag: Vec<f64>,
    /// Up to `k <= 8` orthonormal rank-1 directions `u_m` in whitened coordinates.
    basis: Vec<Vec<f64>>,
    /// Bounded eigenvalue adjustments `lambda_m - 1.0` (`lambda_m in [0.05, 20.0]`).
    eig_delta: Vec<f64>,
    /// Flat row-major `[k * d]` contiguous copy of `basis` for cache-local SIMD hot paths.
    basis_flat: Vec<f64>,
    /// Precomputed `D^{1/2}` (`inv_mass_diag[i].sqrt()`).
    sqrt_inv_mass: Vec<f64>,
    /// Precomputed `D^{-1/2}` (`inv_mass_diag[i].sqrt().recip()`).
    sqrt_mass: Vec<f64>,
    /// Precomputed `lambda_m^{-1/2} - 1.0` for `O(k d)` momentum sampling and inverse whitening.
    inv_sqrt_eig_delta: Vec<f64>,
    /// Precomputed `lambda_m^{1/2} - 1.0` for `O(k d)` forward whitening (`S_lr`) and force pullback (`S_lr^T`).
    sqrt_eig_delta: Vec<f64>,
}

impl LowRankDiagMetric {
    /// Construct a purely diagonal metric (`k = 0`) from `inv_mass_diag`.
    #[must_use]
    pub fn diagonal(inv_mass_diag: &[f64]) -> Self {
        let mut clean = Vec::with_capacity(inv_mass_diag.len());
        let mut sqrt_inv_mass = Vec::with_capacity(inv_mass_diag.len());
        let mut sqrt_mass = Vec::with_capacity(inv_mass_diag.len());
        for &v in inv_mass_diag {
            let safe = if v.is_finite() && v > 0.0 {
                v.clamp(1e-9, 1e9)
            } else {
                1.0
            };
            let s = safe.sqrt();
            clean.push(safe);
            sqrt_inv_mass.push(s);
            sqrt_mass.push(s.recip());
        }
        Self {
            inv_mass_diag: clean,
            basis: Vec::new(),
            eig_delta: Vec::new(),
            basis_flat: Vec::new(),
            sqrt_inv_mass,
            sqrt_mass,
            inv_sqrt_eig_delta: Vec::new(),
            sqrt_eig_delta: Vec::new(),
        }
    }

    /// Construct a purely diagonal metric (`k = 0`) from whitening scales `s_j`,
    /// setting `inv_mass_diag[j] = scales[j] * scales[j]`.
    #[must_use]
    pub fn from_diag_scales(scales: &[f64]) -> Self {
        let min_s = 1e-9_f64.sqrt();
        let max_s = 1e9_f64.sqrt();
        let mut clean = Vec::with_capacity(scales.len());
        let mut sqrt_inv_mass = Vec::with_capacity(scales.len());
        let mut sqrt_mass = Vec::with_capacity(scales.len());
        for &s in scales {
            let safe_s = if s.is_finite() && s > 0.0 {
                s.clamp(min_s, max_s)
            } else {
                1.0
            };
            clean.push(safe_s * safe_s);
            sqrt_inv_mass.push(safe_s);
            sqrt_mass.push(safe_s.recip());
        }
        Self {
            inv_mass_diag: clean,
            basis: Vec::new(),
            eig_delta: Vec::new(),
            basis_flat: Vec::new(),
            sqrt_inv_mass,
            sqrt_mass,
            inv_sqrt_eig_delta: Vec::new(),
            sqrt_eig_delta: Vec::new(),
        }
    }

    /// Construct a [`LowRankDiagMetric`] from diagonal entries, whitened basis directions,
    /// and eigenvalue adjustments `lambda_m - 1.0`, sanitizing bounds and enforcing exact
    /// basis orthonormality (`k <= 8`, `lambda_m in [0.05, 20.0]`).
    #[must_use]
    pub fn from_parts(inv_mass_diag: &[f64], basis: Vec<Vec<f64>>, eig_delta: &[f64]) -> Self {
        let dim = inv_mass_diag.len();
        let mut metric = Self::diagonal(inv_mass_diag);
        let max_k = basis
            .len()
            .min(eig_delta.len())
            .min(MAX_LOW_RANK_DIRECTIONS)
            .min(dim);
        if max_k == 0 {
            return metric;
        }

        let mut clean_basis: Vec<Vec<f64>> = Vec::with_capacity(max_k);
        let mut clean_delta: Vec<f64> = Vec::with_capacity(max_k);
        let mut clean_inv_sqrt: Vec<f64> = Vec::with_capacity(max_k);
        let mut clean_sqrt: Vec<f64> = Vec::with_capacity(max_k);

        for (u_raw, &delta_raw) in basis.into_iter().zip(eig_delta.iter()).take(max_k) {
            if u_raw.len() != dim || !delta_raw.is_finite() || !all_finite(&u_raw) {
                continue;
            }
            let mut u = u_raw;
            // Double modified Gram-Schmidt against accepted basis vectors.
            for _pass in 0..2 {
                for prev in &clean_basis {
                    let proj = dot_slice(&u, prev);
                    axpy_slice(&mut u, -proj, prev);
                }
            }
            let norm = norm_sq_slice(&u).sqrt();
            if !norm.is_finite() || norm <= 1e-6 {
                continue;
            }
            let inv_norm = norm.recip();
            for ui in &mut u {
                *ui *= inv_norm;
            }
            let lam = (1.0 + delta_raw).clamp(LOW_RANK_EIG_MIN, LOW_RANK_EIG_MAX);
            let sqrt_lam = lam.sqrt();
            clean_basis.push(u);
            clean_delta.push(lam - 1.0);
            clean_inv_sqrt.push(sqrt_lam.recip() - 1.0);
            clean_sqrt.push(sqrt_lam - 1.0);
        }

        let mut basis_flat = Vec::with_capacity(clean_basis.len() * dim);
        for u in &clean_basis {
            basis_flat.extend_from_slice(u);
        }

        metric.basis = clean_basis;
        metric.basis_flat = basis_flat;
        metric.eig_delta = clean_delta;
        metric.inv_sqrt_eig_delta = clean_inv_sqrt;
        metric.sqrt_eig_delta = clean_sqrt;
        metric
    }

    /// Update diagonal entries in-place and clear any low-rank basis terms.
    ///
    /// # Panics
    /// Panics if `inv_mass_diag.len() != self.dim()`.
    pub fn update_diagonal(&mut self, inv_mass_diag: &[f64]) {
        assert_eq!(self.inv_mass_diag.len(), inv_mass_diag.len());
        for (((dst_d, dst_s), dst_m), &v) in self
            .inv_mass_diag
            .iter_mut()
            .zip(self.sqrt_inv_mass.iter_mut())
            .zip(self.sqrt_mass.iter_mut())
            .zip(inv_mass_diag.iter())
        {
            let safe = if v.is_finite() && v > 0.0 {
                v.clamp(1e-9, 1e9)
            } else {
                1.0
            };
            let s = safe.sqrt();
            *dst_d = safe;
            *dst_s = s;
            *dst_m = s.recip();
        }
        self.basis.clear();
        self.basis_flat.clear();
        self.eig_delta.clear();
        self.inv_sqrt_eig_delta.clear();
        self.sqrt_eig_delta.clear();
    }

    /// Parameter dimension `d`.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.inv_mass_diag.len()
    }

    /// Read-only view of the strictly positive diagonal inverse mass `D`.
    #[inline]
    #[must_use]
    pub fn inv_mass_diag(&self) -> &[f64] {
        &self.inv_mass_diag
    }

    /// Read-only view of the orthonormal whitened low-rank basis directions `{u_m}`.
    #[inline]
    #[must_use]
    pub fn basis(&self) -> &[Vec<f64>] {
        &self.basis
    }

    /// Read-only view of the bounded eigenvalue adjustments `lambda_m - 1.0`.
    #[inline]
    #[must_use]
    pub fn eig_delta(&self) -> &[f64] {
        &self.eig_delta
    }

    /// Diagonal whitening scales `D^{1/2}` (`inv_mass_diag[j].sqrt()`).
    #[inline]
    #[must_use]
    pub fn diag_scales(&self) -> &[f64] {
        &self.sqrt_inv_mass
    }

    /// Returns `true` when no low-rank directions are active (purely diagonal fast path).
    #[inline]
    #[must_use]
    pub fn is_diagonal(&self) -> bool {
        self.basis.is_empty()
    }

    /// Number of active low-rank directions `k` (`0 <= k <= 8`).
    #[inline]
    #[must_use]
    pub fn rank(&self) -> usize {
        self.basis.len()
    }

    /// Exact `ln det(M^{-1}) = sum_i ln(D_ii) + sum_m ln(lambda_m)`.
    #[must_use]
    pub fn log_det_inv_mass(&self) -> f64 {
        let diag_log: f64 = self.inv_mass_diag.iter().map(|&v| v.ln()).sum();
        let lr_log: f64 = self.eig_delta.iter().map(|&d| (1.0 + d).ln()).sum();
        diag_log + lr_log
    }

    /// Compute `out = M^{-1} p` in `O(k d)` time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `p.len() != self.dim()` or `out.len() != self.dim()`.
    #[inline]
    pub fn apply_inv_mass(&self, p: &[f64], out: &mut [f64]) {
        let n = self.inv_mass_diag.len();
        assert_eq!(p.len(), n);
        assert_eq!(out.len(), n);

        if self.basis.is_empty() {
            let diag = &self.inv_mass_diag[..n];
            let p = &p[..n];
            let out = &mut out[..n];
            for i in 0..n {
                out[i] = diag[i] * p[i];
            }
            return;
        }

        let k = self.basis.len();
        let s = &self.sqrt_inv_mass[..n];
        let p = &p[..n];
        let out = &mut out[..n];
        let basis_flat = &self.basis_flat[..k * n];
        let eig_delta = &self.eig_delta[..k];

        if n <= LR_TILE {
            for i in 0..n {
                out[i] = s[i] * p[i];
            }
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                proj[m] = dot_slice(&basis_flat[m * n..(m + 1) * n], out);
            }
            for m in 0..k {
                let coeff = eig_delta[m] * proj[m];
                axpy_slice(out, coeff, &basis_flat[m * n..(m + 1) * n]);
            }
            for i in 0..n {
                out[i] *= s[i];
            }
            return;
        }

        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut w_buf = [0.0_f64; LR_TILE];
        let mut start = 0;
        while start < n {
            let end = (start + LR_TILE).min(n);
            let len = end - start;
            let w_blk = &mut w_buf[..len];
            let s_blk = &s[start..end];
            let p_blk = &p[start..end];
            for j in 0..len {
                w_blk[j] = s_blk[j] * p_blk[j];
            }
            for m in 0..k {
                proj[m] += dot_slice(&basis_flat[m * n + start..m * n + end], w_blk);
            }
            start = end;
        }

        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..k {
            coeff[m] = eig_delta[m] * proj[m];
        }

        let mut start = 0;
        while start < n {
            let end = (start + LR_TILE).min(n);
            let len = end - start;
            let acc_blk = &mut w_buf[..len];
            let s_blk = &s[start..end];
            let p_blk = &p[start..end];
            for j in 0..len {
                acc_blk[j] = s_blk[j] * p_blk[j];
            }
            for m in 0..k {
                axpy_slice(acc_blk, coeff[m], &basis_flat[m * n + start..m * n + end]);
            }
            let out_blk = &mut out[start..end];
            for j in 0..len {
                out_blk[j] = s_blk[j] * acc_blk[j];
            }
            start = end;
        }
    }

    /// Compute `out = M^{1/2} z = D^{-1/2} (I + sum_m (lambda_m^{-1/2} - 1) u_m u_m^T) z`
    /// in `O(k d)` time with zero heap allocations.
    #[inline]
    pub fn apply_sqrt_mass(&self, z: &[f64], out: &mut [f64]) {
        apply_lr_left_scaled(
            z,
            &self.sqrt_mass,
            &self.basis_flat,
            &self.inv_sqrt_eig_delta,
            out,
        );
    }

    /// Compute `out = (M^{1/2})^T v = (I + sum_m (lambda_m^{-1/2} - 1) u_m u_m^T) D^{-1/2} v`
    /// in `O(k d)` time with zero heap allocations.
    #[inline]
    pub fn apply_sqrt_mass_transpose(&self, v: &[f64], out: &mut [f64]) {
        apply_lr_right_scaled(
            v,
            &self.sqrt_mass,
            &self.basis_flat,
            &self.inv_sqrt_eig_delta,
            out,
        );
    }

    /// Compute `out = S_lr x = D^{1/2} (I + sum_m (lambda_m^{1/2} - 1) u_m u_m^T) x`
    /// in `O(k d)` time with zero heap allocations.
    ///
    /// Exact inverse of [`Self::apply_sqrt_mass_transpose`] (`S_lr^{-1}`).
    #[inline]
    pub fn apply_whiten_forward(&self, x: &[f64], out: &mut [f64]) {
        apply_lr_left_scaled(
            x,
            &self.sqrt_inv_mass,
            &self.basis_flat,
            &self.sqrt_eig_delta,
            out,
        );
    }

    /// Compute `out = S_lr^T grad_theta = (I + sum_m (lambda_m^{1/2} - 1) u_m u_m^T) D^{1/2} grad_theta`
    /// in `O(k d)` time with zero heap allocations.
    #[inline]
    pub fn apply_whiten_force(&self, grad_theta: &[f64], out: &mut [f64]) {
        apply_lr_right_scaled(
            grad_theta,
            &self.sqrt_inv_mass,
            &self.basis_flat,
            &self.sqrt_eig_delta,
            out,
        );
    }

    /// Fused `x[i] += drift * u[i]`, `theta_out = S_lr x`, and finiteness check of `theta_out`.
    ///
    /// Returns `true` iff every element of `theta_out` is finite.
    #[inline]
    pub(crate) fn drift_and_whiten_forward(
        &self,
        x: &mut [f64],
        u: &[f64],
        drift: f64,
        theta_out: &mut [f64],
    ) -> bool {
        let dim = self.sqrt_inv_mass.len();
        assert_eq!(x.len(), dim);
        assert_eq!(u.len(), dim);
        assert_eq!(theta_out.len(), dim);
        let scales = &self.sqrt_inv_mass[..dim];
        let x = &mut x[..dim];
        let u = &u[..dim];
        let theta_out = &mut theta_out[..dim];

        if self.basis.is_empty() {
            let mut n0 = 0.0_f64;
            let mut n1 = 0.0_f64;
            let mut n2 = 0.0_f64;
            let mut n3 = 0.0_f64;
            let (x_chunks, x_rem) = x.as_chunks_mut::<4>();
            let (u_chunks, u_rem) = u.as_chunks::<4>();
            let (s_chunks, s_rem) = scales.as_chunks::<4>();
            let (t_chunks, t_rem) = theta_out.as_chunks_mut::<4>();
            for (((xx, xu), xs), xt) in x_chunks
                .iter_mut()
                .zip(u_chunks)
                .zip(s_chunks)
                .zip(t_chunks.iter_mut())
            {
                let x0 = xx[0] + drift * xu[0];
                let x1 = xx[1] + drift * xu[1];
                let x2 = xx[2] + drift * xu[2];
                let x3 = xx[3] + drift * xu[3];
                xx[0] = x0;
                xx[1] = x1;
                xx[2] = x2;
                xx[3] = x3;
                let t0 = xs[0] * x0;
                let t1 = xs[1] * x1;
                let t2 = xs[2] * x2;
                let t3 = xs[3] * x3;
                xt[0] = t0;
                xt[1] = t1;
                xt[2] = t2;
                xt[3] = t3;
                n0 += finite_zero(t0);
                n1 += finite_zero(t1);
                n2 += finite_zero(t2);
                n3 += finite_zero(t3);
            }
            let mut nt = 0.0_f64;
            for (((xi, &ui), &si), ti) in
                x_rem.iter_mut().zip(u_rem).zip(s_rem).zip(t_rem.iter_mut())
            {
                let xv = *xi + drift * ui;
                *xi = xv;
                let tv = si * xv;
                *ti = tv;
                nt += finite_zero(tv);
            }
            return (((n0 + n1) + (n2 + n3)) + nt).is_finite();
        }

        let rank = self.basis.len();
        let basis_flat = &self.basis_flat[..rank * dim];
        let eig_coeff = &self.sqrt_eig_delta[..rank];

        // Pass 1 (tiled): update x += drift * u while dotting against all k basis vectors in L1.
        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut start = 0;
        while start < dim {
            let end = (start + LR_TILE).min(dim);
            let len = end - start;
            let x_blk = &mut x[start..end];
            let u_blk = &u[start..end];
            for j in 0..len {
                x_blk[j] += drift * u_blk[j];
            }
            for m in 0..rank {
                proj[m] += dot_slice(&basis_flat[m * dim + start..m * dim + end], x_blk);
            }
            start = end;
        }

        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..rank {
            coeff[m] = eig_coeff[m] * proj[m];
        }

        // Pass 2 (tiled): assemble theta_out = scales * (x + sum_m coeff[m] u_m) and check finiteness.
        finish_lr_left_scaled_checked(x, scales, basis_flat, &coeff[..rank], theta_out)
    }

    /// Fused `x_out[i] = x_src[i] + drift * u[i]`, `theta_out = S_lr x_out`, and finiteness check.
    ///
    /// Eliminates the initial `x_prop.copy_from_slice(&x_cur)` copy at the start of a trajectory.
    #[inline]
    pub(crate) fn init_drift_and_whiten_forward(
        &self,
        x_src: &[f64],
        u: &[f64],
        drift: f64,
        x_out: &mut [f64],
        theta_out: &mut [f64],
    ) -> bool {
        let dim = self.sqrt_inv_mass.len();
        assert_eq!(x_src.len(), dim);
        assert_eq!(u.len(), dim);
        assert_eq!(x_out.len(), dim);
        assert_eq!(theta_out.len(), dim);
        let scales = &self.sqrt_inv_mass[..dim];
        let x_src = &x_src[..dim];
        let u = &u[..dim];
        let x_out = &mut x_out[..dim];
        let theta_out = &mut theta_out[..dim];

        if self.basis.is_empty() {
            let mut n0 = 0.0_f64;
            let mut n1 = 0.0_f64;
            let mut n2 = 0.0_f64;
            let mut n3 = 0.0_f64;
            let (src_chunks, src_rem) = x_src.as_chunks::<4>();
            let (u_chunks, u_rem) = u.as_chunks::<4>();
            let (s_chunks, s_rem) = scales.as_chunks::<4>();
            let (x_chunks, x_rem) = x_out.as_chunks_mut::<4>();
            let (t_chunks, t_rem) = theta_out.as_chunks_mut::<4>();
            for ((((x0s, xu), xs), xx), xt) in src_chunks
                .iter()
                .zip(u_chunks)
                .zip(s_chunks)
                .zip(x_chunks.iter_mut())
                .zip(t_chunks.iter_mut())
            {
                let x0 = x0s[0] + drift * xu[0];
                let x1 = x0s[1] + drift * xu[1];
                let x2 = x0s[2] + drift * xu[2];
                let x3 = x0s[3] + drift * xu[3];
                xx[0] = x0;
                xx[1] = x1;
                xx[2] = x2;
                xx[3] = x3;
                let t0 = xs[0] * x0;
                let t1 = xs[1] * x1;
                let t2 = xs[2] * x2;
                let t3 = xs[3] * x3;
                xt[0] = t0;
                xt[1] = t1;
                xt[2] = t2;
                xt[3] = t3;
                n0 += finite_zero(t0);
                n1 += finite_zero(t1);
                n2 += finite_zero(t2);
                n3 += finite_zero(t3);
            }
            let mut nt = 0.0_f64;
            for ((((&x0i, &ui), &si), xi), ti) in src_rem
                .iter()
                .zip(u_rem)
                .zip(s_rem)
                .zip(x_rem.iter_mut())
                .zip(t_rem.iter_mut())
            {
                let xv = x0i + drift * ui;
                *xi = xv;
                let tv = si * xv;
                *ti = tv;
                nt += finite_zero(tv);
            }
            return (((n0 + n1) + (n2 + n3)) + nt).is_finite();
        }

        let rank = self.basis.len();
        let basis_flat = &self.basis_flat[..rank * dim];
        let eig_coeff = &self.sqrt_eig_delta[..rank];

        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut start = 0;
        while start < dim {
            let end = (start + LR_TILE).min(dim);
            let len = end - start;
            let src_blk = &x_src[start..end];
            let u_blk = &u[start..end];
            let x_blk = &mut x_out[start..end];
            for j in 0..len {
                x_blk[j] = src_blk[j] + drift * u_blk[j];
            }
            for m in 0..rank {
                proj[m] += dot_slice(&basis_flat[m * dim + start..m * dim + end], x_blk);
            }
            start = end;
        }

        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..rank {
            coeff[m] = eig_coeff[m] * proj[m];
        }

        finish_lr_left_scaled_checked(x_out, scales, basis_flat, &coeff[..rank], theta_out)
    }

    /// Fused gradient finiteness check + `force_out = S_lr^T grad_theta` + `(||force_out||^2, <force_out, u>)`.
    ///
    /// Returns `(grad_all_finite, force_sq, dot_force_u)`.
    #[inline]
    #[allow(clippy::too_many_lines)]
    pub(crate) fn whiten_force_with_stats(
        &self,
        grad_theta: &[f64],
        vel: &[f64],
        force_out: &mut [f64],
    ) -> (bool, f64, f64) {
        let dim = self.sqrt_inv_mass.len();
        assert_eq!(grad_theta.len(), dim);
        assert_eq!(vel.len(), dim);
        assert_eq!(force_out.len(), dim);
        let scales = &self.sqrt_inv_mass[..dim];
        let grads = &grad_theta[..dim];
        let vel = &vel[..dim];
        let force = &mut force_out[..dim];

        if self.basis.is_empty() {
            if dim < 16 {
                let mut nan_acc = 0.0_f64;
                let mut force_sq = 0.0_f64;
                let mut dot_fu = 0.0_f64;
                for i in 0..dim {
                    let gi = grads[i];
                    nan_acc += finite_zero(gi);
                    let fv = scales[i] * gi;
                    force[i] = fv;
                    force_sq += fv * fv;
                    dot_fu += fv * vel[i];
                }
                return (nan_acc.is_finite(), force_sq, dot_fu);
            }
            let mut n0 = 0.0_f64;
            let mut n1 = 0.0_f64;
            let mut n2 = 0.0_f64;
            let mut n3 = 0.0_f64;
            let mut fsq0 = 0.0_f64;
            let mut fsq1 = 0.0_f64;
            let mut fsq2 = 0.0_f64;
            let mut fsq3 = 0.0_f64;
            let mut dfu0 = 0.0_f64;
            let mut dfu1 = 0.0_f64;
            let mut dfu2 = 0.0_f64;
            let mut dfu3 = 0.0_f64;
            let (s_chunks, s_rem) = scales.as_chunks::<4>();
            let (g_chunks, g_rem) = grads.as_chunks::<4>();
            let (u_chunks, u_rem) = vel.as_chunks::<4>();
            let (f_chunks, f_rem) = force.as_chunks_mut::<4>();
            for (((xs, xg), xu), xf) in s_chunks
                .iter()
                .zip(g_chunks)
                .zip(u_chunks)
                .zip(f_chunks.iter_mut())
            {
                let g0 = xg[0];
                let g1 = xg[1];
                let g2 = xg[2];
                let g3 = xg[3];
                n0 += finite_zero(g0);
                n1 += finite_zero(g1);
                n2 += finite_zero(g2);
                n3 += finite_zero(g3);
                let f0 = xs[0] * g0;
                let f1 = xs[1] * g1;
                let f2 = xs[2] * g2;
                let f3 = xs[3] * g3;
                xf[0] = f0;
                xf[1] = f1;
                xf[2] = f2;
                xf[3] = f3;
                fsq0 += f0 * f0;
                fsq1 += f1 * f1;
                fsq2 += f2 * f2;
                fsq3 += f3 * f3;
                dfu0 += f0 * xu[0];
                dfu1 += f1 * xu[1];
                dfu2 += f2 * xu[2];
                dfu3 += f3 * xu[3];
            }
            let mut nt = 0.0_f64;
            let mut fsq_t = 0.0_f64;
            let mut dfu_t = 0.0_f64;
            for (((&si, &gi), &ui), fi) in s_rem.iter().zip(g_rem).zip(u_rem).zip(f_rem.iter_mut())
            {
                nt += finite_zero(gi);
                let fv = si * gi;
                *fi = fv;
                fsq_t += fv * fv;
                dfu_t += fv * ui;
            }
            let grad_ok = (((n0 + n1) + (n2 + n3)) + nt).is_finite();
            let force_sq = ((fsq0 + fsq1) + (fsq2 + fsq3)) + fsq_t;
            let dot_fu = ((dfu0 + dfu1) + (dfu2 + dfu3)) + dfu_t;
            return (grad_ok, force_sq, dot_fu);
        }

        let rank = self.basis.len();
        let basis_flat = &self.basis_flat[..rank * dim];
        let eig_coeff = &self.sqrt_eig_delta[..rank];

        if dim <= LR_TILE {
            let mut nan_acc = 0.0_f64;
            for i in 0..dim {
                let gi = grads[i];
                nan_acc += finite_zero(gi);
                force[i] = scales[i] * gi;
            }
            if !nan_acc.is_finite() {
                return (false, 0.0, 0.0);
            }
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..rank {
                proj[m] = dot_slice(&basis_flat[m * dim..(m + 1) * dim], force);
            }
            for m in 0..rank {
                axpy_slice(
                    force,
                    eig_coeff[m] * proj[m],
                    &basis_flat[m * dim..(m + 1) * dim],
                );
            }
            let (force_sq, dot_fu) = norm_sq_and_dot_slice(force, vel);
            return (true, force_sq, dot_fu);
        }

        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut w_buf = [0.0_f64; LR_TILE];
        let mut n0 = 0.0_f64;
        let mut n1 = 0.0_f64;
        let mut n2 = 0.0_f64;
        let mut n3 = 0.0_f64;
        let mut nt = 0.0_f64;
        let mut start = 0;
        while start < dim {
            let end = (start + LR_TILE).min(dim);
            let len = end - start;
            let w_blk = &mut w_buf[..len];
            let s_blk = &scales[start..end];
            let g_blk = &grads[start..end];
            let (s_chunks, s_rem) = s_blk.as_chunks::<4>();
            let (g_chunks, g_rem) = g_blk.as_chunks::<4>();
            let (w_chunks, w_rem) = w_blk.as_chunks_mut::<4>();
            for ((xs, xg), xw) in s_chunks.iter().zip(g_chunks).zip(w_chunks.iter_mut()) {
                n0 += finite_zero(xg[0]);
                n1 += finite_zero(xg[1]);
                n2 += finite_zero(xg[2]);
                n3 += finite_zero(xg[3]);
                xw[0] = xs[0] * xg[0];
                xw[1] = xs[1] * xg[1];
                xw[2] = xs[2] * xg[2];
                xw[3] = xs[3] * xg[3];
            }
            for ((&si, &gi), wi) in s_rem.iter().zip(g_rem).zip(w_rem.iter_mut()) {
                nt += finite_zero(gi);
                *wi = si * gi;
            }
            for m in 0..rank {
                proj[m] += dot_slice(&basis_flat[m * dim + start..m * dim + end], w_blk);
            }
            start = end;
        }

        if !(((n0 + n1) + (n2 + n3)) + nt).is_finite() {
            return (false, 0.0, 0.0);
        }

        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..rank {
            coeff[m] = eig_coeff[m] * proj[m];
        }

        let mut force_sq = 0.0_f64;
        let mut dot_fu = 0.0_f64;
        let mut start = 0;
        while start < dim {
            let end = (start + LR_TILE).min(dim);
            let len = end - start;
            let acc_blk = &mut w_buf[..len];
            let s_blk = &scales[start..end];
            let g_blk = &grads[start..end];
            for j in 0..len {
                acc_blk[j] = s_blk[j] * g_blk[j];
            }
            for m in 0..rank {
                axpy_slice(
                    acc_blk,
                    coeff[m],
                    &basis_flat[m * dim + start..m * dim + end],
                );
            }
            let f_blk = &mut force[start..end];
            let u_blk = &vel[start..end];
            f_blk.copy_from_slice(acc_blk);
            let (blk_sq, blk_dot) = norm_sq_and_dot_slice(acc_blk, u_blk);
            force_sq += blk_sq;
            dot_fu += blk_dot;
            start = end;
        }
        (true, force_sq, dot_fu)
    }

    /// Exact kinetic energy `0.5 * p^T M^{-1} p` in `O(k d)` time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `p.len() != self.dim()`.
    #[inline]
    #[must_use]
    pub fn kinetic_energy(&self, p: &[f64]) -> f64 {
        let n = self.inv_mass_diag.len();
        assert_eq!(p.len(), n);
        let p = &p[..n];

        if self.basis.is_empty() {
            let d = &self.inv_mass_diag[..n];
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let mut s4 = 0.0_f64;
            let mut s5 = 0.0_f64;
            let mut s6 = 0.0_f64;
            let mut s7 = 0.0_f64;
            let (p_chunks, p_rem) = p.as_chunks::<8>();
            let (d_chunks, d_rem) = d.as_chunks::<8>();
            for (xp, xd) in p_chunks.iter().zip(d_chunks) {
                s0 += xd[0] * (xp[0] * xp[0]);
                s1 += xd[1] * (xp[1] * xp[1]);
                s2 += xd[2] * (xp[2] * xp[2]);
                s3 += xd[3] * (xp[3] * xp[3]);
                s4 += xd[4] * (xp[4] * xp[4]);
                s5 += xd[5] * (xp[5] * xp[5]);
                s6 += xd[6] * (xp[6] * xp[6]);
                s7 += xd[7] * (xp[7] * xp[7]);
            }
            let mut tail = 0.0_f64;
            for (&pi, &di) in p_rem.iter().zip(d_rem) {
                tail += di * (pi * pi);
            }
            return 0.5 * ((((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) + tail);
        }

        let k = self.basis.len();
        let s = &self.sqrt_inv_mass[..n];
        let basis_flat = &self.basis_flat[..k * n];
        let mut base = 0.0_f64;
        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut w_buf = [0.0_f64; LR_TILE];
        let mut start = 0;
        while start < n {
            let end = (start + LR_TILE).min(n);
            let len = end - start;
            let w_blk = &mut w_buf[..len];
            let s_blk = &s[start..end];
            let p_blk = &p[start..end];
            for j in 0..len {
                w_blk[j] = s_blk[j] * p_blk[j];
            }
            base += norm_sq_slice(w_blk);
            for m in 0..k {
                proj[m] += dot_slice(&basis_flat[m * n + start..m * n + end], w_blk);
            }
            start = end;
        }
        let lr: f64 = proj
            .iter()
            .zip(self.eig_delta.iter())
            .map(|(&p_m, &delta_m)| delta_m * p_m * p_m)
            .sum();
        f64::midpoint(base, lr)
    }

    /// Sample exact momentum `p ~ N(0, M)` via `p = M^{1/2} z`, `z ~ N(0, I)`, in `O(k d)`
    /// time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `out.len() != self.dim()`.
    #[inline]
    pub fn sample_momentum(&self, rng: &mut Substream, out: &mut [f64]) {
        let n = self.sqrt_mass.len();
        assert_eq!(out.len(), n);
        let sqrt_mass = &self.sqrt_mass[..n];
        let out = &mut out[..n];

        if self.basis.is_empty() {
            for i in 0..n {
                out[i] = rng.normal_f64() * sqrt_mass[i];
            }
            return;
        }

        let k = self.basis.len();
        let basis_flat = &self.basis_flat[..k * n];
        let eig_coeff = &self.inv_sqrt_eig_delta[..k];

        // Generate z ~ N(0, I) in exact 0..n RNG order, accumulating low-rank projections while
        // each tile is hot in L1 cache.
        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        let mut start = 0;
        while start < n {
            let end = (start + LR_TILE).min(n);
            let out_blk = &mut out[start..end];
            rng.fill_normal_f64(out_blk);
            for m in 0..k {
                proj[m] += dot_slice(&basis_flat[m * n + start..m * n + end], out_blk);
            }
            start = end;
        }

        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..k {
            coeff[m] = eig_coeff[m] * proj[m];
        }

        let mut acc = [0.0_f64; LR_TILE];
        let mut start = 0;
        while start < n {
            let end = (start + LR_TILE).min(n);
            let len = end - start;
            let acc_blk = &mut acc[..len];
            let out_blk = &mut out[start..end];
            let sm_blk = &sqrt_mass[start..end];
            acc_blk.copy_from_slice(out_blk);
            for m in 0..k {
                axpy_slice(acc_blk, coeff[m], &basis_flat[m * n + start..m * n + end]);
            }
            for j in 0..len {
                out_blk[j] = acc_blk[j] * sm_blk[j];
            }
            start = end;
        }
    }

    /// Fit an `O(k d)` (`k <= 6`) diagonal-plus-low-rank metric from warmup position and
    /// gradient history in whitened coordinates without ever forming a `d x d` matrix.
    ///
    /// Uses deterministic block power iteration with Rayleigh-Ritz diagonalization on whitened
    /// positions (`D^{-1/2}(q - q_bar)`) and whitened gradients (`D^{1/2}(g - g_bar)`). When
    /// paired gradients are provided, the directional Fisher ratio `sqrt(v_w / v_g)` cancels
    /// finite-sample Marchenko-Pastur noise even when `n < d`. Only activates directions whose
    /// regularized eigenvalue ratio lies outside `[0.5, 2.0]`, strictly clamped to `[0.05, 20.0]`.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    #[must_use]
    pub fn fit_from_history(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
    ) -> Self {
        let dim = inv_mass_diag.len();
        let base = Self::diagonal(inv_mass_diag);
        if dim < 2 || positions.len() < 12 {
            return base;
        }

        let has_grads = grads.len() == positions.len();
        let mut valid_idx: Vec<usize> = Vec::with_capacity(positions.len());
        for (t, q) in positions.iter().enumerate() {
            if q.len() != dim || !all_finite(q) {
                continue;
            }
            if has_grads && (grads[t].len() != dim || !all_finite(&grads[t])) {
                continue;
            }
            valid_idx.push(t);
        }
        let n = valid_idx.len();
        if n < 12 {
            return base;
        }
        let n_f = n as f64;
        let inv_n = 1.0 / n_f;
        let denom = n_f - 1.0;

        // Per-coordinate heavy-tail winsorization bounds on positions only (warmup-only outlier
        // protection when n >= 16 so Cauchy / Pareto position spikes never hijack subspace_top_k;
        // gradients are NEVER clamped because heavy-tailed scores are already bounded while large
        // gradients encode real stiff-wall curvature on curved ridges and funnels).
        // Use a row-major leverage pre-pass so normal coordinates never perform strided gathers.
        let mut q_bounds: Vec<Option<(f64, f64)>> = vec![None; dim];
        let mut any_q_bounds = false;
        let mut mean_q = vec![0.0_f64; dim];
        let mut mean_g = if has_grads {
            vec![0.0_f64; dim]
        } else {
            Vec::new()
        };

        for &t in &valid_idx {
            let q = &positions[t][..dim];
            for j in 0..dim {
                mean_q[j] += q[j];
            }
            if has_grads {
                let g = &grads[t][..dim];
                for j in 0..dim {
                    mean_g[j] += g[j];
                }
            }
        }
        for v in &mut mean_q {
            *v *= inv_n;
        }
        for v in &mut mean_g {
            *v *= inv_n;
        }

        if n >= 16 {
            let mut m2_q = vec![0.0_f64; dim];
            let mut max_sq_q = vec![0.0_f64; dim];
            for &t in &valid_idx {
                let q = &positions[t][..dim];
                for j in 0..dim {
                    let d = q[j] - mean_q[j];
                    let sq = d * d;
                    m2_q[j] += sq;
                    if sq > max_sq_q[j] {
                        max_sq_q[j] = sq;
                    }
                }
            }
            let thresh = 0.5 * ((n_f - 1.0) / n_f);
            let mut val_buf = Vec::new();
            let mut dev_buf = Vec::new();
            for j in 0..dim {
                if mean_q[j].is_finite() && (!m2_q[j].is_finite() || max_sq_q[j] > thresh * m2_q[j])
                {
                    if val_buf.is_empty() {
                        val_buf.resize(n, 0.0_f64);
                    }
                    for (i, &t) in valid_idx.iter().enumerate() {
                        val_buf[i] = positions[t][j];
                    }
                    if let Some((lo, hi)) = robust_winsorize_bounds(&mut val_buf, &mut dev_buf) {
                        q_bounds[j] = Some((lo, hi));
                        any_q_bounds = true;
                        let mut sum_c = 0.0_f64;
                        for &v in &val_buf {
                            sum_c += v.clamp(lo, hi);
                        }
                        mean_q[j] = sum_c * inv_n;
                    }
                }
            }
        }

        // Build contiguous centered whitened positions w = D^{-1/2} (q_clip - mean_q)
        // and whitened gradients g_tilde = D^{1/2} (g - mean_g), plus traces.
        let mut w_flat = vec![0.0_f64; n * dim];
        let mut g_flat = if has_grads {
            vec![0.0_f64; n * dim]
        } else {
            Vec::new()
        };
        let mut sum_sq_w = 0.0_f64;
        let mut sum_sq_g = 0.0_f64;
        let sqrt_mass = &base.sqrt_mass[..dim];
        let sqrt_inv_mass = &base.sqrt_inv_mass[..dim];

        for (row_idx, &t) in valid_idx.iter().enumerate() {
            let q = &positions[t][..dim];
            let w_row = &mut w_flat[row_idx * dim..(row_idx + 1) * dim];
            if any_q_bounds {
                for j in 0..dim {
                    let qj = match q_bounds[j] {
                        Some((lo, hi)) => q[j].clamp(lo, hi),
                        None => q[j],
                    };
                    w_row[j] = (qj - mean_q[j]) * sqrt_mass[j];
                }
            } else {
                for j in 0..dim {
                    w_row[j] = (q[j] - mean_q[j]) * sqrt_mass[j];
                }
            }
            sum_sq_w += norm_sq_slice(w_row);

            if has_grads {
                let g = &grads[t][..dim];
                let g_row = &mut g_flat[row_idx * dim..(row_idx + 1) * dim];
                for j in 0..dim {
                    g_row[j] = (g[j] - mean_g[j]) * sqrt_inv_mass[j];
                }
                sum_sq_g += norm_sq_slice(g_row);
            }
        }
        let tr_w = sum_sq_w / denom;
        let tr_g = sum_sq_g / denom;
        if !tr_w.is_finite() || tr_w <= 1e-18 {
            return base;
        }

        // Extract top whitened position directions (large variance) and whitened gradient
        // directions (stiff / high curvature) via O(n k d) block power iteration, keeping
        // the candidate subspace <= dim / 2 so the residual bulk scale stays well-estimated.
        let max_cand = FIT_MAX_LOW_RANK_DIRECTIONS.min((dim / 2).max(1));
        let r_grad_cap = if has_grads && tr_g.is_finite() && tr_g > 1e-18 {
            2_usize.min(max_cand / 3)
        } else {
            0
        };
        let r_pos = 4_usize.min(max_cand - r_grad_cap).min(n - 1);
        let pos_dirs = subspace_top_k(&w_flat, n, dim, r_pos, 0x4C52_504F_535F_0001_u64);
        let grad_dirs = if r_grad_cap > 0 {
            let r_grad = r_grad_cap.min(n - 1);
            subspace_top_k(&g_flat, n, dim, r_grad, 0x4C52_4752_4144_0002_u64)
        } else {
            Vec::new()
        };

        // Merge and double-orthonormalize candidate directions (capped at 6).
        let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(FIT_MAX_LOW_RANK_DIRECTIONS);
        for mut u in pos_dirs.into_iter().chain(grad_dirs) {
            if candidates.len() >= FIT_MAX_LOW_RANK_DIRECTIONS {
                break;
            }
            for _pass in 0..2 {
                for prev in &candidates {
                    let proj = dot_slice(&u, prev);
                    axpy_slice(&mut u, -proj, prev);
                }
            }
            let norm = norm_sq_slice(&u).sqrt();
            if norm.is_finite() && norm > 1e-3 {
                let inv_norm = norm.recip();
                for ui in &mut u {
                    *ui *= inv_norm;
                }
                candidates.push(u);
            }
        }
        if candidates.is_empty() {
            return base;
        }

        // Compute directional whitened position and score variances.
        let k_cand = candidates.len();
        let mut v_w = vec![0.0_f64; k_cand];
        let mut v_g = vec![0.0_f64; k_cand];
        for (m, u) in candidates.iter().enumerate() {
            let mut acc_w = 0.0_f64;
            for row_idx in 0..n {
                let row = &w_flat[row_idx * dim..(row_idx + 1) * dim];
                let p = dot_slice(u, row);
                acc_w += p * p;
            }
            v_w[m] = acc_w / denom;

            if has_grads {
                let mut acc_g = 0.0_f64;
                for row_idx in 0..n {
                    let row = &g_flat[row_idx * dim..(row_idx + 1) * dim];
                    let p = dot_slice(u, row);
                    acc_g += p * p;
                }
                v_g[m] = acc_g / denom;
            }
        }

        // Estimate residual bulk scale orthogonal to the candidate subspace so directional
        // ratios measure true anisotropy relative to the ambient diagonal bulk.
        let rem_dim = dim.saturating_sub(k_cand);
        let (bulk_w, bulk_g) = if rem_dim > 0 {
            let rem_w = (tr_w - v_w.iter().sum::<f64>()) / (rem_dim as f64);
            let rem_g = if has_grads {
                (tr_g - v_g.iter().sum::<f64>()) / (rem_dim as f64)
            } else {
                1.0
            };
            (
                if rem_w.is_finite() && rem_w > 1e-12 {
                    rem_w
                } else {
                    1.0
                },
                if rem_g.is_finite() && rem_g > 1e-12 {
                    rem_g
                } else {
                    1.0
                },
            )
        } else {
            (1.0, 1.0)
        };

        let w_shrink = if has_grads {
            n_f / (n_f + 10.0)
        } else {
            n_f / (n_f + (dim as f64).max(10.0))
        };

        let mut kept_basis: Vec<Vec<f64>> = Vec::with_capacity(k_cand);
        let mut kept_delta: Vec<f64> = Vec::with_capacity(k_cand);
        for (m, u) in candidates.into_iter().enumerate() {
            let raw_lam = if has_grads {
                if v_w[m].is_finite() && v_w[m] > 1e-15 && v_g[m].is_finite() && v_g[m] > 1e-15 {
                    let ratio_w = v_w[m] / bulk_w;
                    let ratio_g = bulk_g / v_g[m];
                    // Require strong directional Fisher coherence: both global spread and inverse
                    // local gradient variance must meaningfully agree on whether the axis is wide
                    // (> 1.5) or stiff (< 1/1.5). This rejects both contradictory curved-ridge
                    // directions (Rosenbrock bananas) and high-d Marchenko-Pastur noise on
                    // weakly non-Gaussian diagonally-dominated targets (e.g. 1,006-D lsat_model),
                    // where the selected ratio is MP-inflated while the complementary Fisher ratio
                    // remains near 1.0.
                    let coherence_wide_min = 1.5_f64;
                    let coherence_stiff_max = 1.0 / 1.5;
                    let coherent = (ratio_w > coherence_wide_min && ratio_g > coherence_wide_min)
                        || (ratio_w < coherence_stiff_max && ratio_g < coherence_stiff_max);
                    if !coherent {
                        continue;
                    }
                    (ratio_w * ratio_g).sqrt()
                } else {
                    continue;
                }
            } else if v_w[m].is_finite() && v_w[m] > 1e-15 {
                v_w[m] / bulk_w
            } else {
                continue;
            };

            if !raw_lam.is_finite() || raw_lam <= 0.0 {
                continue;
            }
            let lam = (w_shrink * raw_lam.ln()).exp();
            if lam.is_finite() && !(0.5..=2.0).contains(&lam) {
                let clamped = lam.clamp(LOW_RANK_EIG_MIN, LOW_RANK_EIG_MAX);
                kept_basis.push(u);
                kept_delta.push(clamped - 1.0);
            }
        }

        if kept_basis.is_empty() {
            base
        } else {
            Self::from_parts(&base.inv_mass_diag, kept_basis, &kept_delta)
        }
    }
}

/// Returns `+0.0` for every finite IEEE-754 `f64` and `NaN` for `±inf` or `NaN`,
/// enabling branchless SIMD finiteness checks without integer-domain crossings.
#[inline]
#[allow(clippy::eq_op)]
pub(crate) fn finite_zero(x: f64) -> f64 {
    x - x
}

/// Branchless 4-way SIMD-friendly finiteness check over a slice.
#[inline]
pub(crate) fn all_finite(xs: &[f64]) -> bool {
    let mut a0 = 0.0_f64;
    let mut a1 = 0.0_f64;
    let mut a2 = 0.0_f64;
    let mut a3 = 0.0_f64;
    let (chunks, rem) = xs.as_chunks::<4>();
    for c in chunks {
        a0 += finite_zero(c[0]);
        a1 += finite_zero(c[1]);
        a2 += finite_zero(c[2]);
        a3 += finite_zero(c[3]);
    }
    let mut tail = 0.0_f64;
    for &x in rem {
        tail += finite_zero(x);
    }
    (((a0 + a1) + (a2 + a3)) + tail).is_finite()
}

/// Inner product of two equal-length slices using 8-way independent accumulators
/// so LLVM auto-vectorizes across AVX2 / NEON / WASM-SIMD without `-ffast-math`.
#[inline]
pub(crate) fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    if n < 16 {
        let mut sum = 0.0_f64;
        for i in 0..n {
            sum += a[i] * b[i];
        }
        return sum;
    }
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut s4 = 0.0_f64;
    let mut s5 = 0.0_f64;
    let mut s6 = 0.0_f64;
    let mut s7 = 0.0_f64;
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (xa, xb) in a_chunks.iter().zip(b_chunks) {
        s0 += xa[0] * xb[0];
        s1 += xa[1] * xb[1];
        s2 += xa[2] * xb[2];
        s3 += xa[3] * xb[3];
        s4 += xa[4] * xb[4];
        s5 += xa[5] * xb[5];
        s6 += xa[6] * xb[6];
        s7 += xa[7] * xb[7];
    }
    let mut tail = 0.0_f64;
    for (&x, &y) in a_rem.iter().zip(b_rem) {
        tail += x * y;
    }
    (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) + tail
}

/// Squared L2 norm of a slice using 8-way independent accumulators for full SIMD throughput.
#[inline]
pub(crate) fn norm_sq_slice(v: &[f64]) -> f64 {
    let n = v.len();
    if n < 16 {
        let mut sum = 0.0_f64;
        for &x in v {
            sum += x * x;
        }
        return sum;
    }
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut s4 = 0.0_f64;
    let mut s5 = 0.0_f64;
    let mut s6 = 0.0_f64;
    let mut s7 = 0.0_f64;
    let (chunks, rem) = v.as_chunks::<8>();
    for xv in chunks {
        s0 += xv[0] * xv[0];
        s1 += xv[1] * xv[1];
        s2 += xv[2] * xv[2];
        s3 += xv[3] * xv[3];
        s4 += xv[4] * xv[4];
        s5 += xv[5] * xv[5];
        s6 += xv[6] * xv[6];
        s7 += xv[7] * xv[7];
    }
    let mut tail = 0.0_f64;
    for &x in rem {
        tail += x * x;
    }
    (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) + tail
}

/// Fused `(||a||^2, <a, b>)` in a single 4-way SIMD pass.
#[inline]
fn norm_sq_and_dot_slice(a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    let mut n0 = 0.0_f64;
    let mut n1 = 0.0_f64;
    let mut n2 = 0.0_f64;
    let mut n3 = 0.0_f64;
    let mut d0 = 0.0_f64;
    let mut d1 = 0.0_f64;
    let mut d2 = 0.0_f64;
    let mut d3 = 0.0_f64;
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (xa, xb) in a_chunks.iter().zip(b_chunks) {
        n0 += xa[0] * xa[0];
        n1 += xa[1] * xa[1];
        n2 += xa[2] * xa[2];
        n3 += xa[3] * xa[3];
        d0 += xa[0] * xb[0];
        d1 += xa[1] * xb[1];
        d2 += xa[2] * xb[2];
        d3 += xa[3] * xb[3];
    }
    let mut nt = 0.0_f64;
    let mut dt = 0.0_f64;
    for (&x, &y) in a_rem.iter().zip(b_rem) {
        nt += x * x;
        dt += x * y;
    }
    (((n0 + n1) + (n2 + n3)) + nt, ((d0 + d1) + (d2 + d3)) + dt)
}

/// Fused 3-way dot product `(<basis, v0>, <basis, v1>, <basis, v2>)` reading `basis` once in 4-way SIMD lanes.
#[inline]
fn dot3_slice(basis: &[f64], v0: &[f64], v1: &[f64], v2: &[f64]) -> (f64, f64, f64) {
    let len = basis.len();
    assert_eq!(v0.len(), len);
    assert_eq!(v1.len(), len);
    assert_eq!(v2.len(), len);
    let basis = &basis[..len];
    let v0 = &v0[..len];
    let v1 = &v1[..len];
    let v2 = &v2[..len];
    let mut a0 = 0.0_f64;
    let mut a1 = 0.0_f64;
    let mut a2 = 0.0_f64;
    let mut a3 = 0.0_f64;
    let mut b0 = 0.0_f64;
    let mut b1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    let mut b3 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut c3 = 0.0_f64;
    let (u_chunks, u_rem) = basis.as_chunks::<4>();
    let (a_chunks, a_rem) = v0.as_chunks::<4>();
    let (b_chunks, b_rem) = v1.as_chunks::<4>();
    let (c_chunks, c_rem) = v2.as_chunks::<4>();
    for (((xu, xa), xb), xc) in u_chunks.iter().zip(a_chunks).zip(b_chunks).zip(c_chunks) {
        a0 += xu[0] * xa[0];
        a1 += xu[1] * xa[1];
        a2 += xu[2] * xa[2];
        a3 += xu[3] * xa[3];
        b0 += xu[0] * xb[0];
        b1 += xu[1] * xb[1];
        b2 += xu[2] * xb[2];
        b3 += xu[3] * xb[3];
        c0 += xu[0] * xc[0];
        c1 += xu[1] * xc[1];
        c2 += xu[2] * xc[2];
        c3 += xu[3] * xc[3];
    }
    let mut at = 0.0_f64;
    let mut bt = 0.0_f64;
    let mut ct = 0.0_f64;
    for (((&ui, &ai), &bi), &ci) in u_rem.iter().zip(a_rem).zip(b_rem).zip(c_rem) {
        at += ui * ai;
        bt += ui * bi;
        ct += ui * ci;
    }
    (
        ((a0 + a1) + (a2 + a3)) + at,
        ((b0 + b1) + (b2 + b3)) + bt,
        ((c0 + c1) + (c2 + c3)) + ct,
    )
}

/// Bounds-check-free `dst[i] += coeff * src[i]` kernel.
#[inline]
fn axpy_slice(dst: &mut [f64], coeff: f64, src: &[f64]) {
    let n = dst.len();
    assert_eq!(src.len(), n);
    let dst = &mut dst[..n];
    let src = &src[..n];
    for i in 0..n {
        dst[i] += coeff * src[i];
    }
}

/// Shared tiled kernel for `out = diag_scale * (I + sum_m eig_coeff[m] u_m u_m^T) x`.
#[inline]
fn apply_lr_left_scaled(
    x: &[f64],
    diag_scale: &[f64],
    basis_flat: &[f64],
    eig_coeff: &[f64],
    out: &mut [f64],
) {
    let n = diag_scale.len();
    assert_eq!(x.len(), n);
    assert_eq!(out.len(), n);
    let x = &x[..n];
    let diag_scale = &diag_scale[..n];
    let out = &mut out[..n];

    let k = eig_coeff.len();
    if k == 0 {
        for i in 0..n {
            out[i] = diag_scale[i] * x[i];
        }
        return;
    }

    assert_eq!(basis_flat.len(), k * n);
    let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let x_blk = &x[start..end];
        for m in 0..k {
            proj[m] += dot_slice(&basis_flat[m * n + start..m * n + end], x_blk);
        }
        start = end;
    }

    let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    for m in 0..k {
        coeff[m] = eig_coeff[m] * proj[m];
    }

    let mut acc = [0.0_f64; LR_TILE];
    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let acc_blk = &mut acc[..len];
        acc_blk.copy_from_slice(&x[start..end]);
        for m in 0..k {
            axpy_slice(acc_blk, coeff[m], &basis_flat[m * n + start..m * n + end]);
        }
        let scale_blk = &diag_scale[start..end];
        let out_blk = &mut out[start..end];
        for j in 0..len {
            out_blk[j] = scale_blk[j] * acc_blk[j];
        }
        start = end;
    }
}

/// Second pass of left-scaled low-rank whitening with fused 4-way finiteness check on `out`.
#[inline]
fn finish_lr_left_scaled_checked(
    x: &[f64],
    diag_scale: &[f64],
    basis_flat: &[f64],
    coeff: &[f64],
    out: &mut [f64],
) -> bool {
    let n = x.len();
    let k = coeff.len();
    let mut acc = [0.0_f64; LR_TILE];
    let mut n0 = 0.0_f64;
    let mut n1 = 0.0_f64;
    let mut n2 = 0.0_f64;
    let mut n3 = 0.0_f64;
    let mut nt = 0.0_f64;
    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let acc_blk = &mut acc[..len];
        acc_blk.copy_from_slice(&x[start..end]);
        for m in 0..k {
            axpy_slice(acc_blk, coeff[m], &basis_flat[m * n + start..m * n + end]);
        }
        let scale_blk = &diag_scale[start..end];
        let out_blk = &mut out[start..end];
        let (s_chunks, s_rem) = scale_blk.as_chunks::<4>();
        let (a_chunks, a_rem) = acc_blk.as_chunks::<4>();
        let (o_chunks, o_rem) = out_blk.as_chunks_mut::<4>();
        for ((xs, xa), xo) in s_chunks.iter().zip(a_chunks).zip(o_chunks.iter_mut()) {
            let t0 = xs[0] * xa[0];
            let t1 = xs[1] * xa[1];
            let t2 = xs[2] * xa[2];
            let t3 = xs[3] * xa[3];
            xo[0] = t0;
            xo[1] = t1;
            xo[2] = t2;
            xo[3] = t3;
            n0 += finite_zero(t0);
            n1 += finite_zero(t1);
            n2 += finite_zero(t2);
            n3 += finite_zero(t3);
        }
        for ((&si, &ai), oi) in s_rem.iter().zip(a_rem).zip(o_rem.iter_mut()) {
            let tv = si * ai;
            *oi = tv;
            nt += finite_zero(tv);
        }
        start = end;
    }
    (((n0 + n1) + (n2 + n3)) + nt).is_finite()
}

/// Shared tiled kernel for `out = (I + sum_m eig_coeff[m] u_m u_m^T) (diag_scale * v)`.
#[inline]
fn apply_lr_right_scaled(
    v: &[f64],
    diag_scale: &[f64],
    basis_flat: &[f64],
    eig_coeff: &[f64],
    out: &mut [f64],
) {
    let n = diag_scale.len();
    assert_eq!(v.len(), n);
    assert_eq!(out.len(), n);
    let v = &v[..n];
    let diag_scale = &diag_scale[..n];
    let out = &mut out[..n];

    let k = eig_coeff.len();
    if k == 0 {
        for i in 0..n {
            out[i] = diag_scale[i] * v[i];
        }
        return;
    }

    assert_eq!(basis_flat.len(), k * n);
    if n <= LR_TILE {
        for i in 0..n {
            out[i] = diag_scale[i] * v[i];
        }
        let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..k {
            proj[m] = dot_slice(&basis_flat[m * n..(m + 1) * n], out);
        }
        for m in 0..k {
            axpy_slice(out, eig_coeff[m] * proj[m], &basis_flat[m * n..(m + 1) * n]);
        }
        return;
    }

    let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    let mut w_buf = [0.0_f64; LR_TILE];
    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let w_blk = &mut w_buf[..len];
        let s_blk = &diag_scale[start..end];
        let v_blk = &v[start..end];
        for j in 0..len {
            w_blk[j] = s_blk[j] * v_blk[j];
        }
        for m in 0..k {
            proj[m] += dot_slice(&basis_flat[m * n + start..m * n + end], w_blk);
        }
        start = end;
    }

    let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    for m in 0..k {
        coeff[m] = eig_coeff[m] * proj[m];
    }

    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let acc_blk = &mut w_buf[..len];
        let s_blk = &diag_scale[start..end];
        let v_blk = &v[start..end];
        for j in 0..len {
            acc_blk[j] = s_blk[j] * v_blk[j];
        }
        for m in 0..k {
            axpy_slice(acc_blk, coeff[m], &basis_flat[m * n + start..m * n + end]);
        }
        out[start..end].copy_from_slice(acc_blk);
        start = end;
    }
}

/// Geometric-mean step-size rescaling factor across a metric update:
/// `exp(mean(0.5 * (ln(old_inv_mass_i) - ln(new_inv_mass_i))))` generalized via
/// `exp(0.5 * (ln det(M_old^{-1}) - ln det(M_new^{-1})) / d)`.
#[allow(clippy::cast_precision_loss)]
#[inline]
pub(crate) fn metric_scale_ratio(old_log_det: f64, new_log_det: f64, dim: usize) -> f64 {
    if dim == 0 || !old_log_det.is_finite() || !new_log_det.is_finite() {
        return 1.0;
    }
    let mean_half_diff = (0.5 * (old_log_det - new_log_det) / (dim as f64)).clamp(-10.0, 10.0);
    mean_half_diff.exp()
}

/// Symmetric Jacobi eigendecomposition for tiny `r x r` (`r <= 10`) matrices.
///
/// Returns `(eigenvalues, eigenvectors_col_major)` sorted in descending eigenvalue order.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn symmetric_jacobi_eigen(mut a: Vec<f64>, r: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    if r == 0 {
        return (Vec::new(), Vec::new());
    }
    if r == 1 {
        return (vec![a[0]], vec![vec![1.0]]);
    }

    let mut v = vec![0.0_f64; r * r];
    for i in 0..r {
        v[i * r + i] = 1.0;
    }

    let max_sweeps = 64 * r * r;
    for _ in 0..max_sweeps {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0_f64;
        for i in 0..r {
            for j in (i + 1)..r {
                let val = a[i * r + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
        let app = a[p * r + p];
        let aqq = a[q * r + q];
        let apq = a[p * r + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * r + p] = app - t * apq;
        a[q * r + q] = aqq + t * apq;
        a[p * r + q] = 0.0;
        a[q * r + p] = 0.0;

        for k in 0..r {
            if k != p && k != q {
                let akp = a[k * r + p];
                let akq = a[k * r + q];
                let new_kp = c * akp - s * akq;
                let new_kq = s * akp + c * akq;
                a[k * r + p] = new_kp;
                a[p * r + k] = new_kp;
                a[k * r + q] = new_kq;
                a[q * r + k] = new_kq;
            }
        }
        for k in 0..r {
            let vkp = v[k * r + p];
            let vkq = v[k * r + q];
            v[k * r + p] = c * vkp - s * vkq;
            v[k * r + q] = s * vkp + c * vkq;
        }
    }

    let mut order: Vec<usize> = (0..r).collect();
    order.sort_by(|&i, &j| a[j * r + j].total_cmp(&a[i * r + i]));

    let mut evals = Vec::with_capacity(r);
    let mut evecs = Vec::with_capacity(r);
    for col in order {
        evals.push(a[col * r + col]);
        let mut vec_col = Vec::with_capacity(r);
        for row in 0..r {
            vec_col.push(v[row * r + col]);
        }
        evecs.push(vec_col);
    }
    (evals, evecs)
}

/// Deterministic `O(n k d)` block power iteration + Rayleigh-Ritz top-`k` right singular
/// subspace of a flat row-major `n x dim` centered sample matrix `rows_flat`, without forming
/// `d x d` matrices or allocating inside power iterations.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn subspace_top_k(
    rows_flat: &[f64],
    n_rows: usize,
    dim: usize,
    top_k: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    // L2-friendly column tile (2048 * 8 B = 16 KiB per vector) so `rows_flat` streams
    // in a single sequential pass whenever `dim <= 2048`, while `Q` and `Y` stay L2-resident
    // even at `dim = 10,000`.
    const SUBSPACE_TILE: usize = 2048;

    if top_k == 0 || dim == 0 || n_rows < 2 {
        return Vec::new();
    }
    assert_eq!(rows_flat.len(), n_rows * dim);
    let r_work = (top_k + 2).min(dim).min(n_rows - 1);
    if r_work == 0 {
        return Vec::new();
    }

    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
    let mut q_basis = vec![0.0_f64; r_work * dim];
    let mut rank = 0_usize;
    let mut cand = vec![0.0_f64; dim];
    for _ in 0..r_work {
        for vi in &mut cand {
            *vi = rng.normal_f64();
        }
        for _pass in 0..2 {
            for prev_idx in 0..rank {
                let prev = &q_basis[prev_idx * dim..(prev_idx + 1) * dim];
                let proj = dot_slice(&cand, prev);
                axpy_slice(&mut cand, -proj, prev);
            }
        }
        let norm = norm_sq_slice(&cand).sqrt();
        if norm.is_finite() && norm > 1e-12 {
            let inv_norm = norm.recip();
            let dst = &mut q_basis[rank * dim..(rank + 1) * dim];
            for j in 0..dim {
                dst[j] = cand[j] * inv_norm;
            }
            rank += 1;
        }
    }
    if rank == 0 {
        return Vec::new();
    }
    q_basis.truncate(rank * dim);

    // 8 cache-blocked block power iterations on (W^T W) in O(n r d) time with zero inner allocs.
    let mut z_buf = vec![0.0_f64; n_rows * rank];
    let mut y_buf = vec![0.0_f64; rank * dim];

    for _iter in 0..8 {
        // Z = W Q
        z_buf.fill(0.0);
        let mut start = 0;
        while start < dim {
            let end = (start + SUBSPACE_TILE).min(dim);
            for t in 0..n_rows {
                let row_blk = &rows_flat[t * dim + start..t * dim + end];
                let z_row = &mut z_buf[t * rank..(t + 1) * rank];
                for j in 0..rank {
                    let q_blk = &q_basis[j * dim + start..j * dim + end];
                    z_row[j] += dot_slice(row_blk, q_blk);
                }
            }
            start = end;
        }

        // Y = W^T Z
        y_buf.fill(0.0);
        let mut start = 0;
        while start < dim {
            let end = (start + SUBSPACE_TILE).min(dim);
            for t in 0..n_rows {
                let row_blk = &rows_flat[t * dim + start..t * dim + end];
                let z_row = &z_buf[t * rank..(t + 1) * rank];
                for j in 0..rank {
                    let ztj = z_row[j];
                    if ztj != 0.0 {
                        let y_blk = &mut y_buf[j * dim + start..j * dim + end];
                        axpy_slice(y_blk, ztj, row_blk);
                    }
                }
            }
            start = end;
        }

        // Orthonormalize y_buf in-place via double modified Gram-Schmidt.
        let mut ok_count = 0_usize;
        for col in 0..rank {
            let (accepted, rest) = y_buf.split_at_mut(col * dim);
            let cur = &mut rest[..dim];
            for _pass in 0..2 {
                for prev_idx in 0..ok_count {
                    let prev = &accepted[prev_idx * dim..(prev_idx + 1) * dim];
                    let proj = dot_slice(cur, prev);
                    axpy_slice(cur, -proj, prev);
                }
            }
            let norm = norm_sq_slice(cur).sqrt();
            if norm.is_finite() && norm > 1e-12 {
                let inv_norm = norm.recip();
                for x in cur.iter_mut() {
                    *x *= inv_norm;
                }
                if ok_count != col {
                    let (dst_part, src_part) = y_buf.split_at_mut(col * dim);
                    dst_part[ok_count * dim..(ok_count + 1) * dim]
                        .copy_from_slice(&src_part[..dim]);
                }
                ok_count += 1;
            }
        }
        if ok_count < rank {
            break;
        }
        core::mem::swap(&mut q_basis, &mut y_buf);
    }

    let r_final = rank;

    // Final projection Z = W Q (n x r_final) reusing z_buf, and tiny r_final x r_final C = Z^T Z / (n-1).
    z_buf.fill(0.0);
    let mut start = 0;
    while start < dim {
        let end = (start + SUBSPACE_TILE).min(dim);
        for t in 0..n_rows {
            let row_blk = &rows_flat[t * dim + start..t * dim + end];
            let z_row = &mut z_buf[t * r_final..(t + 1) * r_final];
            for j in 0..r_final {
                let q_blk = &q_basis[j * dim + start..j * dim + end];
                z_row[j] += dot_slice(row_blk, q_blk);
            }
        }
        start = end;
    }

    let denom = (n_rows - 1) as f64;
    let mut cov_small = vec![0.0_f64; r_final * r_final];
    for t in 0..n_rows {
        let base_idx = t * r_final;
        for i in 0..r_final {
            let zi = z_buf[base_idx + i];
            for j in i..r_final {
                cov_small[i * r_final + j] += zi * z_buf[base_idx + j];
            }
        }
    }
    for i in 0..r_final {
        for j in i..r_final {
            let val = cov_small[i * r_final + j] / denom;
            cov_small[i * r_final + j] = val;
            cov_small[j * r_final + i] = val;
        }
    }

    let (evals, evecs) = symmetric_jacobi_eigen(cov_small, r_final);
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(top_k.min(r_final));
    for (ev, coeff) in evals.into_iter().zip(evecs).take(top_k) {
        if !ev.is_finite() || ev <= 1e-18 {
            continue;
        }
        let mut u = vec![0.0_f64; dim];
        for (j, &cj) in coeff.iter().enumerate() {
            axpy_slice(&mut u, cj, &q_basis[j * dim..(j + 1) * dim]);
        }
        let norm = norm_sq_slice(&u).sqrt();
        if norm.is_finite() && norm > 1e-12 {
            let inv_norm = norm.recip();
            for ui in &mut u {
                *ui *= inv_norm;
            }
            out.push(u);
        }
    }
    out
}

/// Generalized U-turn criterion (Betancourt 2017):
/// `(q_plus - q_minus) . (M^{-1} p_minus) >= 0 && (q_plus - q_minus) . (M^{-1} p_plus) >= 0`.
///
/// Executes in `O(k d)` time with zero heap allocations.
#[inline]
#[allow(clippy::too_many_lines)]
fn no_u_turn(
    q_minus: &[f64],
    q_plus: &[f64],
    p_minus: &[f64],
    p_plus: &[f64],
    metric: &LowRankDiagMetric,
) -> bool {
    let n = q_minus.len();
    assert_eq!(q_plus.len(), n);
    assert_eq!(p_minus.len(), n);
    assert_eq!(p_plus.len(), n);
    assert_eq!(metric.inv_mass_diag.len(), n);
    let q_lo = &q_minus[..n];
    let q_hi = &q_plus[..n];
    let p_lo = &p_minus[..n];
    let p_hi = &p_plus[..n];

    if metric.is_diagonal() {
        let diag = &metric.inv_mass_diag[..n];
        let mut dm0 = 0.0_f64;
        let mut dm1 = 0.0_f64;
        let mut dm2 = 0.0_f64;
        let mut dm3 = 0.0_f64;
        let mut dp0 = 0.0_f64;
        let mut dp1 = 0.0_f64;
        let mut dp2 = 0.0_f64;
        let mut dp3 = 0.0_f64;
        let (q_lo_c, q_lo_r) = q_lo.as_chunks::<4>();
        let (q_hi_c, q_hi_r) = q_hi.as_chunks::<4>();
        let (p_lo_c, p_lo_r) = p_lo.as_chunks::<4>();
        let (p_hi_c, p_hi_r) = p_hi.as_chunks::<4>();
        let (d_c, d_r) = diag.as_chunks::<4>();
        for ((((xqm, xqp), xpm), xpp), xd) in
            q_lo_c.iter().zip(q_hi_c).zip(p_lo_c).zip(p_hi_c).zip(d_c)
        {
            let dq0 = xqp[0] - xqm[0];
            let dq1 = xqp[1] - xqm[1];
            let dq2 = xqp[2] - xqm[2];
            let dq3 = xqp[3] - xqm[3];
            let dm_s0 = dq0 * xd[0];
            let dm_s1 = dq1 * xd[1];
            let dm_s2 = dq2 * xd[2];
            let dm_s3 = dq3 * xd[3];
            dm0 += dm_s0 * xpm[0];
            dm1 += dm_s1 * xpm[1];
            dm2 += dm_s2 * xpm[2];
            dm3 += dm_s3 * xpm[3];
            dp0 += dm_s0 * xpp[0];
            dp1 += dm_s1 * xpp[1];
            dp2 += dm_s2 * xpp[2];
            dp3 += dm_s3 * xpp[3];
        }
        let mut dmt = 0.0_f64;
        let mut dpt = 0.0_f64;
        for ((((&qmi, &qpi), &pmi), &ppi), &di) in
            q_lo_r.iter().zip(q_hi_r).zip(p_lo_r).zip(p_hi_r).zip(d_r)
        {
            let dq = qpi - qmi;
            let scaled = dq * di;
            dmt += scaled * pmi;
            dpt += scaled * ppi;
        }
        let dot_minus = ((dm0 + dm1) + (dm2 + dm3)) + dmt;
        let dot_plus = ((dp0 + dp1) + (dp2 + dp3)) + dpt;
        return dot_minus >= 0.0 && dot_plus >= 0.0;
    }

    let k = metric.basis.len();
    let scales = &metric.sqrt_inv_mass[..n];
    let basis_flat = &metric.basis_flat[..k * n];
    let mut dot_minus = 0.0_f64;
    let mut dot_plus = 0.0_f64;
    let mut proj_dq = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    let mut proj_minus = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    let mut proj_plus = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];

    let mut w_dq_buf = [0.0_f64; LR_TILE];
    let mut w_minus_buf = [0.0_f64; LR_TILE];
    let mut w_plus_buf = [0.0_f64; LR_TILE];
    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let w_dq = &mut w_dq_buf[..len];
        let w_minus = &mut w_minus_buf[..len];
        let w_plus = &mut w_plus_buf[..len];
        let (s_c, s_r) = scales[start..end].as_chunks::<4>();
        let (q_lo_c, q_lo_r) = q_lo[start..end].as_chunks::<4>();
        let (q_hi_c, q_hi_r) = q_hi[start..end].as_chunks::<4>();
        let (p_lo_c, p_lo_r) = p_lo[start..end].as_chunks::<4>();
        let (p_hi_c, p_hi_r) = p_hi[start..end].as_chunks::<4>();
        let (wdq_c, wdq_r) = w_dq.as_chunks_mut::<4>();
        let (w_lo_c, w_lo_r) = w_minus.as_chunks_mut::<4>();
        let (w_hi_c, w_hi_r) = w_plus.as_chunks_mut::<4>();
        let mut dm0 = 0.0_f64;
        let mut dm1 = 0.0_f64;
        let mut dm2 = 0.0_f64;
        let mut dm3 = 0.0_f64;
        let mut dp0 = 0.0_f64;
        let mut dp1 = 0.0_f64;
        let mut dp2 = 0.0_f64;
        let mut dp3 = 0.0_f64;
        for (((((((xs, xqm), xqp), xpm), xpp), xwdq), xwm), xwp) in s_c
            .iter()
            .zip(q_lo_c)
            .zip(q_hi_c)
            .zip(p_lo_c)
            .zip(p_hi_c)
            .zip(wdq_c.iter_mut())
            .zip(w_lo_c.iter_mut())
            .zip(w_hi_c.iter_mut())
        {
            let d0 = xs[0] * (xqp[0] - xqm[0]);
            let d1 = xs[1] * (xqp[1] - xqm[1]);
            let d2 = xs[2] * (xqp[2] - xqm[2]);
            let d3 = xs[3] * (xqp[3] - xqm[3]);
            let m0 = xs[0] * xpm[0];
            let m1 = xs[1] * xpm[1];
            let m2 = xs[2] * xpm[2];
            let m3 = xs[3] * xpm[3];
            let p0 = xs[0] * xpp[0];
            let p1 = xs[1] * xpp[1];
            let p2 = xs[2] * xpp[2];
            let p3 = xs[3] * xpp[3];
            xwdq[0] = d0;
            xwdq[1] = d1;
            xwdq[2] = d2;
            xwdq[3] = d3;
            xwm[0] = m0;
            xwm[1] = m1;
            xwm[2] = m2;
            xwm[3] = m3;
            xwp[0] = p0;
            xwp[1] = p1;
            xwp[2] = p2;
            xwp[3] = p3;
            dm0 += d0 * m0;
            dm1 += d1 * m1;
            dm2 += d2 * m2;
            dm3 += d3 * m3;
            dp0 += d0 * p0;
            dp1 += d1 * p1;
            dp2 += d2 * p2;
            dp3 += d3 * p3;
        }
        let mut dmt = 0.0_f64;
        let mut dpt = 0.0_f64;
        for (((((((&si, &qmi), &qpi), &pmi), &ppi), odq), om), op) in s_r
            .iter()
            .zip(q_lo_r)
            .zip(q_hi_r)
            .zip(p_lo_r)
            .zip(p_hi_r)
            .zip(wdq_r.iter_mut())
            .zip(w_lo_r.iter_mut())
            .zip(w_hi_r.iter_mut())
        {
            let dv = si * (qpi - qmi);
            let mv = si * pmi;
            let pv = si * ppi;
            *odq = dv;
            *om = mv;
            *op = pv;
            dmt += dv * mv;
            dpt += dv * pv;
        }
        dot_minus += ((dm0 + dm1) + (dm2 + dm3)) + dmt;
        dot_plus += ((dp0 + dp1) + (dp2 + dp3)) + dpt;

        for m in 0..k {
            let (adq, am, ap) = dot3_slice(
                &basis_flat[m * n + start..m * n + end],
                w_dq,
                w_minus,
                w_plus,
            );
            proj_dq[m] += adq;
            proj_minus[m] += am;
            proj_plus[m] += ap;
        }
        start = end;
    }
    for m in 0..k {
        let d = metric.eig_delta[m] * proj_dq[m];
        dot_minus += d * proj_minus[m];
        dot_plus += d * proj_plus[m];
    }
    dot_minus >= 0.0 && dot_plus >= 0.0
}

/// Subtree buffers for recursive multinomial NUTS tree construction (reused across steps).
struct SubTree {
    theta_minus: Vec<f64>,
    p_minus: Vec<f64>,
    grad_minus: Vec<f64>,
    lp_minus: f64,
    h_minus: f64,
    theta_plus: Vec<f64>,
    p_plus: Vec<f64>,
    grad_plus: Vec<f64>,
    lp_plus: f64,
    h_plus: f64,
    theta_prop: Vec<f64>,
    lp_prop: f64,
    grad_prop: Vec<f64>,
    energy_prop: f64,
    min_h: f64,
    max_h: f64,
    log_sum_weight: f64,
    valid: bool,
    divergent: bool,
    sum_alpha: f64,
    n_alpha: usize,
}

impl SubTree {
    fn new(dim: usize) -> Self {
        Self {
            theta_minus: vec![0.0; dim],
            p_minus: vec![0.0; dim],
            grad_minus: vec![0.0; dim],
            lp_minus: f64::NEG_INFINITY,
            h_minus: f64::INFINITY,
            theta_plus: vec![0.0; dim],
            p_plus: vec![0.0; dim],
            grad_plus: vec![0.0; dim],
            lp_plus: f64::NEG_INFINITY,
            h_plus: f64::INFINITY,
            theta_prop: vec![0.0; dim],
            lp_prop: f64::NEG_INFINITY,
            grad_prop: vec![0.0; dim],
            energy_prop: f64::INFINITY,
            min_h: f64::INFINITY,
            max_h: f64::NEG_INFINITY,
            log_sum_weight: f64::NEG_INFINITY,
            valid: false,
            divergent: false,
            sum_alpha: 0.0,
            n_alpha: 0,
        }
    }
}

/// Reusable per-chain NUTS scratch buffers eliminating per-leapfrog and per-draw heap allocations.
struct NutsWorkspace {
    p0: Vec<f64>,
    p_half: Vec<f64>,
    theta_new: Vec<f64>,
    grad_new: Vec<f64>,
    p_new: Vec<f64>,
    walnuts_q: Vec<f64>,
    walnuts_p: Vec<f64>,
    walnuts_g: Vec<f64>,
    walnuts_q_next: Vec<f64>,
    walnuts_p_next: Vec<f64>,
    walnuts_g_next: Vec<f64>,
    vel: Vec<f64>,
    theta_minus: Vec<f64>,
    p_minus: Vec<f64>,
    grad_minus: Vec<f64>,
    lp_minus: f64,
    h_minus: f64,
    theta_plus: Vec<f64>,
    p_plus: Vec<f64>,
    grad_plus: Vec<f64>,
    lp_plus: f64,
    h_plus: f64,
    start_theta: Vec<f64>,
    start_p: Vec<f64>,
    start_grad: Vec<f64>,
    start_lp: f64,
    start_h: f64,
    cur_sub: SubTree,
    first_stack: Vec<SubTree>,
}

impl NutsWorkspace {
    fn new(dim: usize, max_tree_depth: usize) -> Self {
        Self {
            p0: vec![0.0; dim],
            p_half: vec![0.0; dim],
            theta_new: vec![0.0; dim],
            grad_new: vec![0.0; dim],
            p_new: vec![0.0; dim],
            walnuts_q: vec![0.0; dim],
            walnuts_p: vec![0.0; dim],
            walnuts_g: vec![0.0; dim],
            walnuts_q_next: vec![0.0; dim],
            walnuts_p_next: vec![0.0; dim],
            walnuts_g_next: vec![0.0; dim],
            vel: vec![0.0; dim],
            theta_minus: vec![0.0; dim],
            p_minus: vec![0.0; dim],
            grad_minus: vec![0.0; dim],
            lp_minus: f64::NEG_INFINITY,
            h_minus: f64::INFINITY,
            theta_plus: vec![0.0; dim],
            p_plus: vec![0.0; dim],
            grad_plus: vec![0.0; dim],
            lp_plus: f64::NEG_INFINITY,
            h_plus: f64::INFINITY,
            start_theta: vec![0.0; dim],
            start_p: vec![0.0; dim],
            start_grad: vec![0.0; dim],
            start_lp: f64::NEG_INFINITY,
            start_h: f64::INFINITY,
            cur_sub: SubTree::new(dim),
            first_stack: (0..max_tree_depth).map(|_| SubTree::new(dim)).collect(),
        }
    }
}

/// Execute one symplectic leapfrog step in-place with step size `eps` (signed by direction `dir`).
///
/// Uses zero heap allocations: diagonal metrics take the fused scalar loop, while low-rank
/// metrics apply `M^{-1} p_half` into the preallocated `vel` scratch buffer in `O(k d)` time.
///
/// Returns `Ok(Some(lp_new))` on a finite step, or `Ok(None)` on divergence/outside-support.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn leapfrog_step_in_place<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    grad: &[f64],
    metric: &LowRankDiagMetric,
    eps: f64,
    p_half: &mut [f64],
    vel: &mut [f64],
    theta_new: &mut [f64],
    grad_new: &mut [f64],
    p_new: &mut [f64],
) -> Result<Option<f64>, OracleError> {
    let dim = theta.len();
    assert_eq!(p.len(), dim);
    assert_eq!(grad.len(), dim);
    assert_eq!(metric.inv_mass_diag.len(), dim);
    assert_eq!(p_half.len(), dim);
    assert_eq!(vel.len(), dim);
    assert_eq!(theta_new.len(), dim);
    assert_eq!(grad_new.len(), dim);
    assert_eq!(p_new.len(), dim);

    let theta = &theta[..dim];
    let p = &p[..dim];
    let grad = &grad[..dim];
    let p_half = &mut p_half[..dim];
    let vel = &mut vel[..dim];
    let theta_new = &mut theta_new[..dim];
    let grad_new = &mut grad_new[..dim];
    let p_new = &mut p_new[..dim];

    let half_eps = 0.5 * eps;
    if metric.is_diagonal() {
        let inv_mass = &metric.inv_mass_diag[..dim];
        let mut n0 = 0.0_f64;
        let mut n1 = 0.0_f64;
        let mut n2 = 0.0_f64;
        let mut n3 = 0.0_f64;
        let (theta_c, theta_r) = theta.as_chunks::<4>();
        let (mom_c, mom_r) = p.as_chunks::<4>();
        let (grad_c, grad_r) = grad.as_chunks::<4>();
        let (mass_c, mass_r) = inv_mass.as_chunks::<4>();
        let (half_c, half_r) = p_half.as_chunks_mut::<4>();
        let (out_q_c, out_q_r) = theta_new.as_chunks_mut::<4>();
        for (((((xth, xp), xg), xm), xph), xtn) in theta_c
            .iter()
            .zip(mom_c)
            .zip(grad_c)
            .zip(mass_c)
            .zip(half_c.iter_mut())
            .zip(out_q_c.iter_mut())
        {
            let ph0 = xp[0] + half_eps * xg[0];
            let ph1 = xp[1] + half_eps * xg[1];
            let ph2 = xp[2] + half_eps * xg[2];
            let ph3 = xp[3] + half_eps * xg[3];
            let tn0 = xth[0] + eps * xm[0] * ph0;
            let tn1 = xth[1] + eps * xm[1] * ph1;
            let tn2 = xth[2] + eps * xm[2] * ph2;
            let tn3 = xth[3] + eps * xm[3] * ph3;
            xph[0] = ph0;
            xph[1] = ph1;
            xph[2] = ph2;
            xph[3] = ph3;
            xtn[0] = tn0;
            xtn[1] = tn1;
            xtn[2] = tn2;
            xtn[3] = tn3;
            n0 += finite_zero(ph0) + finite_zero(tn0);
            n1 += finite_zero(ph1) + finite_zero(tn1);
            n2 += finite_zero(ph2) + finite_zero(tn2);
            n3 += finite_zero(ph3) + finite_zero(tn3);
        }
        let mut nt = 0.0_f64;
        for (((((&thi, &pi), &gi), &mi), phi), tni) in theta_r
            .iter()
            .zip(mom_r)
            .zip(grad_r)
            .zip(mass_r)
            .zip(half_r.iter_mut())
            .zip(out_q_r.iter_mut())
        {
            let ph = pi + half_eps * gi;
            let tn = thi + eps * mi * ph;
            *phi = ph;
            *tni = tn;
            nt += finite_zero(ph) + finite_zero(tn);
        }
        if !(((n0 + n1) + (n2 + n3)) + nt).is_finite() {
            return Ok(None);
        }
    } else {
        let mut n0 = 0.0_f64;
        let mut n1 = 0.0_f64;
        let mut n2 = 0.0_f64;
        let mut n3 = 0.0_f64;
        let (mom_c, mom_r) = p.as_chunks::<4>();
        let (grad_c, grad_r) = grad.as_chunks::<4>();
        let (half_c, half_r) = p_half.as_chunks_mut::<4>();
        for ((xp, xg), xph) in mom_c.iter().zip(grad_c).zip(half_c.iter_mut()) {
            let ph0 = xp[0] + half_eps * xg[0];
            let ph1 = xp[1] + half_eps * xg[1];
            let ph2 = xp[2] + half_eps * xg[2];
            let ph3 = xp[3] + half_eps * xg[3];
            xph[0] = ph0;
            xph[1] = ph1;
            xph[2] = ph2;
            xph[3] = ph3;
            n0 += finite_zero(ph0);
            n1 += finite_zero(ph1);
            n2 += finite_zero(ph2);
            n3 += finite_zero(ph3);
        }
        let mut nt = 0.0_f64;
        for ((&pi, &gi), phi) in mom_r.iter().zip(grad_r).zip(half_r.iter_mut()) {
            let ph = pi + half_eps * gi;
            *phi = ph;
            nt += finite_zero(ph);
        }
        if !(((n0 + n1) + (n2 + n3)) + nt).is_finite() {
            return Ok(None);
        }

        metric.apply_inv_mass(p_half, vel);

        let mut n0 = 0.0_f64;
        let mut n1 = 0.0_f64;
        let mut n2 = 0.0_f64;
        let mut n3 = 0.0_f64;
        let (theta_c, theta_r) = theta.as_chunks::<4>();
        let (vel_c, vel_r) = vel.as_chunks::<4>();
        let (out_q_c, out_q_r) = theta_new.as_chunks_mut::<4>();
        for ((xth, xv), xtn) in theta_c.iter().zip(vel_c).zip(out_q_c.iter_mut()) {
            let tn0 = xth[0] + eps * xv[0];
            let tn1 = xth[1] + eps * xv[1];
            let tn2 = xth[2] + eps * xv[2];
            let tn3 = xth[3] + eps * xv[3];
            xtn[0] = tn0;
            xtn[1] = tn1;
            xtn[2] = tn2;
            xtn[3] = tn3;
            n0 += finite_zero(tn0);
            n1 += finite_zero(tn1);
            n2 += finite_zero(tn2);
            n3 += finite_zero(tn3);
        }
        let mut nt = 0.0_f64;
        for ((&thi, &vi), tni) in theta_r.iter().zip(vel_r).zip(out_q_r.iter_mut()) {
            let tn = thi + eps * vi;
            *tni = tn;
            nt += finite_zero(tn);
        }
        if !(((n0 + n1) + (n2 + n3)) + nt).is_finite() {
            return Ok(None);
        }
    }

    match eval.log_density_grad(theta_new, grad_new) {
        Ok(EvalOutcome::Finite(lp_new)) => {
            if !lp_new.is_finite() {
                return Ok(None);
            }
            let mut n0 = 0.0_f64;
            let mut n1 = 0.0_f64;
            let mut n2 = 0.0_f64;
            let mut n3 = 0.0_f64;
            let (half_c, half_r) = p_half.as_chunks::<4>();
            let (new_grad_c, new_grad_r) = grad_new.as_chunks::<4>();
            let (out_mom_c, out_mom_r) = p_new.as_chunks_mut::<4>();
            for ((xph, xgn), xpn) in half_c.iter().zip(new_grad_c).zip(out_mom_c.iter_mut()) {
                let g0 = xgn[0];
                let g1 = xgn[1];
                let g2 = xgn[2];
                let g3 = xgn[3];
                let pn0 = xph[0] + half_eps * g0;
                let pn1 = xph[1] + half_eps * g1;
                let pn2 = xph[2] + half_eps * g2;
                let pn3 = xph[3] + half_eps * g3;
                xpn[0] = pn0;
                xpn[1] = pn1;
                xpn[2] = pn2;
                xpn[3] = pn3;
                n0 += finite_zero(g0) + finite_zero(pn0);
                n1 += finite_zero(g1) + finite_zero(pn1);
                n2 += finite_zero(g2) + finite_zero(pn2);
                n3 += finite_zero(g3) + finite_zero(pn3);
            }
            let mut nt = 0.0_f64;
            for ((&phi, &gi), pni) in half_r.iter().zip(new_grad_r).zip(out_mom_r.iter_mut()) {
                let pn = phi + half_eps * gi;
                *pni = pn;
                nt += finite_zero(gi) + finite_zero(pn);
            }
            if !(((n0 + n1) + (n2 + n3)) + nt).is_finite() {
                return Ok(None);
            }
            Ok(Some(lp_new))
        }
        Ok(EvalOutcome::OutsideSupport)
        | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => Ok(None),
        Err(fatal) => Err(fatal),
    }
}

/// Heuristic initial step-size search (Hoffman & Gelman 2014, Algorithm 4).
fn find_reasonable_step_size<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    lp: f64,
    grad: &[f64],
    metric: &LowRankDiagMetric,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<f64, OracleError> {
    metric.sample_momentum(rng, &mut ws.p0);
    let h0 = -lp + metric.kinetic_energy(&ws.p0);

    let mut eps = 1.0_f64;
    let first_log_accept = match leapfrog_step_in_place(
        eval,
        theta,
        &ws.p0,
        grad,
        metric,
        eps,
        &mut ws.p_half,
        &mut ws.vel,
        &mut ws.theta_new,
        &mut ws.grad_new,
        &mut ws.p_new,
    )? {
        Some(lp1) => {
            let h1 = -lp1 + metric.kinetic_energy(&ws.p_new);
            h0 - h1
        }
        None => f64::NEG_INFINITY,
    };

    let target = -(2.0_f64.ln());
    let direction: f64 = if first_log_accept > target { 1.0 } else { -1.0 };

    for _ in 0..30 {
        let next_eps = if direction > 0.0 {
            eps * 2.0
        } else {
            eps * 0.5
        };
        if !(1e-6..=10.0).contains(&next_eps) {
            break;
        }
        eps = next_eps;
        let log_accept = match leapfrog_step_in_place(
            eval,
            theta,
            &ws.p0,
            grad,
            metric,
            eps,
            &mut ws.p_half,
            &mut ws.vel,
            &mut ws.theta_new,
            &mut ws.grad_new,
            &mut ws.p_new,
        )? {
            Some(lp1) => {
                let h1 = -lp1 + metric.kinetic_energy(&ws.p_new);
                h0 - h1
            }
            None => f64::NEG_INFINITY,
        };
        if (direction > 0.0 && log_accept <= target) || (direction < 0.0 && log_accept >= target) {
            break;
        }
    }
    Ok(eps.clamp(1e-5, 2.0))
}

/// Outcome of a single (optionally WALNUTS dyadic micro-stepped) leapfrog macro-step.
enum WalnutsStepOutcome {
    /// Accepted finite, time-reversible step with resulting `log_density`, selected
    /// dyadic halving level `halvings` (`2^halvings` micro-steps), and optional
    /// `k = 0` macro-step acceptance statistic (used for warmup dual averaging so `eps`
    /// adapts to the macro step size rather than blowing up when micro-stepping activates).
    Accepted {
        lp: f64,
        halvings: u8,
        macro_alpha: Option<f64>,
    },
    /// Rejected by the WALNUTS backward coarser-level reversibility check:
    /// terminates subtree with zero weight (`valid = false`) for exact detailed balance,
    /// without counting as a numerical Hamiltonian divergence.
    ReversibilityRejected,
    /// Numerical divergence (non-finite state/gradient or outside support).
    Divergent,
}

/// Public diagnostic outcome for [`walnuts_step_probe`] (exact single-step involution testing).
#[derive(Clone, Debug, PartialEq)]
pub enum WalnutsProbeOutcome {
    /// Step accepted at dyadic halving level `halvings` (`2^halvings` micro-steps).
    Accepted {
        /// Resulting position `q'`.
        theta: Vec<f64>,
        /// Resulting momentum `p'`.
        p: Vec<f64>,
        /// Resulting log-density `log p(q')`.
        lp: f64,
        /// Selected dyadic halving level `k`.
        halvings: u8,
    },
    /// Step rejected by the exact backward coarser-level reversibility check (`j in 0..k`).
    ReversibilityRejected,
    /// Step diverged (non-finite state/gradient or outside support).
    Divergent,
}

/// Execute a single WALNUTS leapfrog macro-step from `(theta, p)` with step size `h`,
/// returning the exact [`WalnutsProbeOutcome`] (used to verify exact involution/reversibility).
///
/// # Errors
/// Propagates any fatal [`OracleError`].
pub fn walnuts_step_probe<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    inv_mass: &[f64],
    h: f64,
    config: &NutsConfig,
) -> Result<WalnutsProbeOutcome, OracleError> {
    let dim = theta.len();
    let mut ws = NutsWorkspace::new(dim, 1);
    ws.start_theta.copy_from_slice(theta);
    ws.start_p.copy_from_slice(p);
    match eval.log_density_grad(&ws.start_theta, &mut ws.start_grad)? {
        EvalOutcome::Finite(lp0)
            if lp0.is_finite() && ws.start_grad.iter().all(|g| g.is_finite()) =>
        {
            ws.start_lp = lp0;
        }
        _ => return Ok(WalnutsProbeOutcome::Divergent),
    }

    let metric = LowRankDiagMetric::diagonal(inv_mass);
    match walnuts_leapfrog_step(eval, &metric, h, config, &mut ws)? {
        WalnutsStepOutcome::Accepted { lp, halvings, .. } => Ok(WalnutsProbeOutcome::Accepted {
            theta: ws.theta_new,
            p: ws.p_new,
            lp,
            halvings,
        }),
        WalnutsStepOutcome::ReversibilityRejected => Ok(WalnutsProbeOutcome::ReversibilityRejected),
        WalnutsStepOutcome::Divergent => Ok(WalnutsProbeOutcome::Divergent),
    }
}

/// Execute one leapfrog step with optional WALNUTS within-orbit dyadic micro-stepping and
/// exact time-reversibility check (detailed balance).
///
/// Writes the resulting `(theta_new, p_new, grad_new)` into `ws.{theta_new, p_new, grad_new}`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn walnuts_leapfrog_step<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    h: f64,
    config: &NutsConfig,
    ws: &mut NutsWorkspace,
) -> Result<WalnutsStepOutcome, OracleError> {
    // Fast path: WALNUTS disabled or k_max == 0 -> single standard leapfrog step.
    if !config.enable_walnuts_microstep || config.walnuts_max_halvings == 0 {
        return Ok(
            match leapfrog_step_in_place(
                eval,
                &ws.start_theta,
                &ws.start_p,
                &ws.start_grad,
                metric,
                h,
                &mut ws.p_half,
                &mut ws.vel,
                &mut ws.theta_new,
                &mut ws.grad_new,
                &mut ws.p_new,
            )? {
                Some(lp1) => WalnutsStepOutcome::Accepted {
                    lp: lp1,
                    halvings: 0,
                    macro_alpha: None,
                },
                None => WalnutsStepOutcome::Divergent,
            },
        );
    }

    let delta_h_tol = config.walnuts_delta_h;
    let k_max = config.walnuts_max_halvings.min(10);
    let h_start = -ws.start_lp + metric.kinetic_energy(&ws.start_p);
    if !h_start.is_finite() {
        return Ok(WalnutsStepOutcome::Divergent);
    }

    // k = 0: try 1 standard leapfrog step first (zero extra oracle calls on well-behaved regions).
    let mut k0_alpha = 0.0_f64;
    if let Some(lp1) = leapfrog_step_in_place(
        eval,
        &ws.start_theta,
        &ws.start_p,
        &ws.start_grad,
        metric,
        h,
        &mut ws.p_half,
        &mut ws.vel,
        &mut ws.theta_new,
        &mut ws.grad_new,
        &mut ws.p_new,
    )? {
        let h1 = -lp1 + metric.kinetic_energy(&ws.p_new);
        let err0 = (h1 - h_start).abs();
        if err0.is_finite() {
            k0_alpha = (-err0).exp().min(1.0);
            if err0 <= delta_h_tol {
                return Ok(WalnutsStepOutcome::Accepted {
                    lp: lp1,
                    halvings: 0,
                    macro_alpha: None,
                });
            }
        }
    }

    // k = 1..=k_max: dyadic micro-stepping with 2^k steps of size h / 2^k.
    for k in 1..=k_max {
        let n_steps = 1_usize << k;
        let dt = h / (n_steps as f64);

        ws.walnuts_q.copy_from_slice(&ws.start_theta);
        ws.walnuts_p.copy_from_slice(&ws.start_p);
        ws.walnuts_g.copy_from_slice(&ws.start_grad);

        let mut lp_cur = ws.start_lp;
        let mut h_end = h_start;
        let mut all_finite = true;

        for _ in 0..n_steps {
            if let Some(lp_j) = leapfrog_step_in_place(
                eval,
                &ws.walnuts_q,
                &ws.walnuts_p,
                &ws.walnuts_g,
                metric,
                dt,
                &mut ws.p_half,
                &mut ws.vel,
                &mut ws.walnuts_q_next,
                &mut ws.walnuts_g_next,
                &mut ws.walnuts_p_next,
            )? {
                let h_j = -lp_j + metric.kinetic_energy(&ws.walnuts_p_next);
                if !h_j.is_finite() {
                    all_finite = false;
                    break;
                }
                h_end = h_j;
                lp_cur = lp_j;
                core::mem::swap(&mut ws.walnuts_q, &mut ws.walnuts_q_next);
                core::mem::swap(&mut ws.walnuts_p, &mut ws.walnuts_p_next);
                core::mem::swap(&mut ws.walnuts_g, &mut ws.walnuts_g_next);
            } else {
                all_finite = false;
                break;
            }
        }

        // Consistent endpoint energy-error criterion across k = 0 and k >= 1.
        // Whenever level k >= 1 is selected (either err_k <= delta_h_tol, or k == k_max fallback),
        // exact time-reversibility requires that from (q_end, -p_end), integrating forward by +h
        // at ALL coarser levels j = 0, 1, ..., k - 1 (testing j = 0 first!) MUST violate
        // delta_h_tol. If ANY j < k would be accepted in reverse, reject for exact symmetry
        // so that k_rev(q_end, -p_end) == k_fwd(q_start, p_start) identically.
        let err_k = (h_end - h_start).abs();
        if all_finite && err_k.is_finite() && (err_k <= delta_h_tol || k == k_max) {
            // Save accepted forward endpoint into ws.{theta_new, p_new, grad_new} in O(1).
            core::mem::swap(&mut ws.theta_new, &mut ws.walnuts_q);
            core::mem::swap(&mut ws.p_new, &mut ws.walnuts_p);
            core::mem::swap(&mut ws.grad_new, &mut ws.walnuts_g);
            let lp_end = lp_cur;

            for j in 0..k {
                let n_coarse = 1_usize << j;
                let dt_bwd = h / (n_coarse as f64);
                ws.walnuts_q.copy_from_slice(&ws.theta_new);
                for (dst, &src) in ws.walnuts_p.iter_mut().zip(ws.p_new.iter()) {
                    *dst = -src;
                }
                ws.walnuts_g.copy_from_slice(&ws.grad_new);

                let mut bwd_h_end = h_end;
                let mut bwd_all_finite = true;
                for _ in 0..n_coarse {
                    if let Some(lp_j) = leapfrog_step_in_place(
                        eval,
                        &ws.walnuts_q,
                        &ws.walnuts_p,
                        &ws.walnuts_g,
                        metric,
                        dt_bwd,
                        &mut ws.p_half,
                        &mut ws.vel,
                        &mut ws.walnuts_q_next,
                        &mut ws.walnuts_g_next,
                        &mut ws.walnuts_p_next,
                    )? {
                        let h_j = -lp_j + metric.kinetic_energy(&ws.walnuts_p_next);
                        if !h_j.is_finite() {
                            bwd_all_finite = false;
                            break;
                        }
                        bwd_h_end = h_j;
                        core::mem::swap(&mut ws.walnuts_q, &mut ws.walnuts_q_next);
                        core::mem::swap(&mut ws.walnuts_p, &mut ws.walnuts_p_next);
                        core::mem::swap(&mut ws.walnuts_g, &mut ws.walnuts_g_next);
                    } else {
                        bwd_all_finite = false;
                        break;
                    }
                }

                let bwd_err = (bwd_h_end - h_end).abs();
                if bwd_all_finite && bwd_err <= delta_h_tol {
                    // Coarser backward check j < k would have stopped earlier -> reject for exact symmetry.
                    return Ok(WalnutsStepOutcome::ReversibilityRejected);
                }
            }

            return Ok(WalnutsStepOutcome::Accepted {
                lp: lp_end,
                halvings: k,
                macro_alpha: Some(k0_alpha),
            });
        }
    }

    Ok(WalnutsStepOutcome::Divergent)
}

/// Recursively build a multinomial NUTS subtree into `ws.cur_sub` starting from `ws.start_*`.
///
/// Uses `ws.first_stack[0..depth]` for intermediate subtrees with zero heap allocations.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_tree<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    dir: f64,
    depth: usize,
    eps: f64,
    h0: f64,
    config: &NutsConfig,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<(), OracleError> {
    if depth == 0 {
        match walnuts_leapfrog_step(eval, metric, dir * eps, config, ws)? {
            WalnutsStepOutcome::Accepted {
                lp: lp1,
                macro_alpha,
                ..
            } => {
                let h1 = -lp1 + metric.kinetic_energy(&ws.p_new);
                let delta_h = h1 - h0;
                // Strictly edge-symmetric divergence guard: |H(z_next) - H(z_prev)| <= max_delta_h,
                // paired with orbit-intrinsic dyadic subtree/merged-tree diameter guards
                // max_H - min_H <= max_delta_h so orbit validity is 100% invariant to starting state.
                let step_delta_h = h1 - ws.start_h;
                let divergent = !h1.is_finite()
                    || !step_delta_h.is_finite()
                    || step_delta_h.abs() > config.max_delta_h;
                let log_w = if divergent {
                    f64::NEG_INFINITY
                } else {
                    -delta_h
                };
                let alpha = if divergent {
                    0.0
                } else if let Some(ma) = macro_alpha {
                    ma
                } else {
                    (-delta_h).exp().min(1.0)
                };
                let sub = &mut ws.cur_sub;
                sub.theta_minus.copy_from_slice(&ws.theta_new);
                sub.theta_plus.copy_from_slice(&ws.theta_new);
                core::mem::swap(&mut sub.theta_prop, &mut ws.theta_new);
                sub.p_minus.copy_from_slice(&ws.p_new);
                core::mem::swap(&mut sub.p_plus, &mut ws.p_new);
                sub.grad_minus.copy_from_slice(&ws.grad_new);
                sub.grad_plus.copy_from_slice(&ws.grad_new);
                core::mem::swap(&mut sub.grad_prop, &mut ws.grad_new);
                sub.lp_minus = lp1;
                sub.lp_plus = lp1;
                sub.h_minus = h1;
                sub.h_plus = h1;
                sub.lp_prop = lp1;
                sub.energy_prop = h1;
                sub.min_h = h1;
                sub.max_h = h1;
                sub.log_sum_weight = log_w;
                sub.valid = !divergent;
                sub.divergent = divergent;
                sub.sum_alpha = alpha;
                sub.n_alpha = 1;
            }
            WalnutsStepOutcome::ReversibilityRejected => {
                let sub = &mut ws.cur_sub;
                sub.theta_minus.copy_from_slice(&ws.start_theta);
                sub.p_minus.copy_from_slice(&ws.start_p);
                sub.grad_minus.copy_from_slice(&ws.start_grad);
                sub.lp_minus = ws.start_lp;
                sub.h_minus = ws.start_h;
                sub.theta_plus.copy_from_slice(&ws.start_theta);
                sub.p_plus.copy_from_slice(&ws.start_p);
                sub.grad_plus.copy_from_slice(&ws.start_grad);
                sub.lp_plus = ws.start_lp;
                sub.h_plus = ws.start_h;
                sub.theta_prop.copy_from_slice(&ws.start_theta);
                sub.grad_prop.copy_from_slice(&ws.start_grad);
                sub.lp_prop = f64::NEG_INFINITY;
                sub.energy_prop = f64::INFINITY;
                sub.min_h = f64::INFINITY;
                sub.max_h = f64::NEG_INFINITY;
                sub.log_sum_weight = f64::NEG_INFINITY;
                sub.valid = false;
                sub.divergent = false;
                sub.sum_alpha = 0.0;
                sub.n_alpha = 1;
            }
            WalnutsStepOutcome::Divergent => {
                let sub = &mut ws.cur_sub;
                sub.theta_minus.copy_from_slice(&ws.start_theta);
                sub.p_minus.copy_from_slice(&ws.start_p);
                sub.grad_minus.copy_from_slice(&ws.start_grad);
                sub.lp_minus = ws.start_lp;
                sub.h_minus = ws.start_h;
                sub.theta_plus.copy_from_slice(&ws.start_theta);
                sub.p_plus.copy_from_slice(&ws.start_p);
                sub.grad_plus.copy_from_slice(&ws.start_grad);
                sub.lp_plus = ws.start_lp;
                sub.h_plus = ws.start_h;
                sub.theta_prop.copy_from_slice(&ws.start_theta);
                sub.grad_prop.copy_from_slice(&ws.start_grad);
                sub.lp_prop = f64::NEG_INFINITY;
                sub.energy_prop = f64::INFINITY;
                sub.min_h = f64::INFINITY;
                sub.max_h = f64::NEG_INFINITY;
                sub.log_sum_weight = f64::NEG_INFINITY;
                sub.valid = false;
                sub.divergent = true;
                sub.sum_alpha = 0.0;
                sub.n_alpha = 1;
            }
        }
        return Ok(());
    }

    build_tree(eval, metric, dir, depth - 1, eps, h0, config, rng, ws)?;
    if !ws.cur_sub.valid {
        return Ok(());
    }

    // Save `first` subtree into `first_stack[depth - 1]` via O(1) pointer swap.
    core::mem::swap(&mut ws.cur_sub, &mut ws.first_stack[depth - 1]);
    {
        let first = &ws.first_stack[depth - 1];
        if dir < 0.0 {
            ws.start_theta.copy_from_slice(&first.theta_minus);
            ws.start_p.copy_from_slice(&first.p_minus);
            ws.start_grad.copy_from_slice(&first.grad_minus);
            ws.start_lp = first.lp_minus;
            ws.start_h = first.h_minus;
        } else {
            ws.start_theta.copy_from_slice(&first.theta_plus);
            ws.start_p.copy_from_slice(&first.p_plus);
            ws.start_grad.copy_from_slice(&first.grad_plus);
            ws.start_lp = first.lp_plus;
            ws.start_h = first.h_plus;
        }
    }

    build_tree(eval, metric, dir, depth - 1, eps, h0, config, rng, ws)?;

    let first = &mut ws.first_stack[depth - 1];
    let second = &mut ws.cur_sub;

    let combined_log_w = log_add_exp(first.log_sum_weight, second.log_sum_weight);
    let choose_second = if second.valid && combined_log_w.is_finite() {
        let p_second = (second.log_sum_weight - combined_log_w).exp();
        rng.uniform_f64() < p_second
    } else {
        false
    };

    if !choose_second {
        core::mem::swap(&mut second.theta_prop, &mut first.theta_prop);
        core::mem::swap(&mut second.grad_prop, &mut first.grad_prop);
        second.lp_prop = first.lp_prop;
        second.energy_prop = first.energy_prop;
    }

    if dir < 0.0 {
        core::mem::swap(&mut second.theta_plus, &mut first.theta_plus);
        core::mem::swap(&mut second.p_plus, &mut first.p_plus);
        core::mem::swap(&mut second.grad_plus, &mut first.grad_plus);
        second.lp_plus = first.lp_plus;
        second.h_plus = first.h_plus;
    } else {
        core::mem::swap(&mut second.theta_minus, &mut first.theta_minus);
        core::mem::swap(&mut second.p_minus, &mut first.p_minus);
        core::mem::swap(&mut second.grad_minus, &mut first.grad_minus);
        second.lp_minus = first.lp_minus;
        second.h_minus = first.h_minus;
    }

    second.min_h = first.min_h.min(second.min_h);
    second.max_h = first.max_h.max(second.max_h);
    second.divergent = first.divergent || second.divergent;

    if second.valid {
        let sub_diam = second.max_h - second.min_h;
        if !sub_diam.is_finite() || sub_diam > config.max_delta_h {
            second.valid = false;
            second.divergent = true;
        } else {
            second.valid = no_u_turn(
                &second.theta_minus,
                &second.theta_plus,
                &second.p_minus,
                &second.p_plus,
                metric,
            );
        }
    }
    second.log_sum_weight = combined_log_w;
    second.sum_alpha += first.sum_alpha;
    second.n_alpha += first.n_alpha;

    Ok(())
}

/// Execute a single multinomial NUTS transition from `(theta, lp, grad)` using reusable `ws`.
/// Returns `(accept_stat, divergent, new_energy)`.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn nuts_transition<E: GradEvaluator>(
    eval: &mut E,
    theta: &mut Vec<f64>,
    lp: &mut f64,
    grad: &mut Vec<f64>,
    metric: &LowRankDiagMetric,
    eps: f64,
    config: &NutsConfig,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<(f64, bool, f64), OracleError> {
    metric.sample_momentum(rng, &mut ws.p0);
    let h0 = -(*lp) + metric.kinetic_energy(&ws.p0);

    ws.theta_minus.copy_from_slice(theta);
    ws.p_minus.copy_from_slice(&ws.p0);
    ws.grad_minus.copy_from_slice(grad);
    ws.lp_minus = *lp;
    ws.h_minus = h0;
    ws.theta_plus.copy_from_slice(theta);
    ws.p_plus.copy_from_slice(&ws.p0);
    ws.grad_plus.copy_from_slice(grad);
    ws.lp_plus = *lp;
    ws.h_plus = h0;

    let mut min_h = h0;
    let mut max_h = h0;
    let mut log_sum_w = 0.0_f64; // log(exp(H0 - H0)) = 0.0
    let mut current_energy = h0;
    let mut sum_alpha = 0.0_f64;
    let mut n_alpha = 0_usize;
    let mut any_divergent = false;

    for depth in 0..config.max_tree_depth {
        let dir = if rng.uniform_f64() < 0.5 { -1.0 } else { 1.0 };
        if dir < 0.0 {
            ws.start_theta.copy_from_slice(&ws.theta_minus);
            ws.start_p.copy_from_slice(&ws.p_minus);
            ws.start_grad.copy_from_slice(&ws.grad_minus);
            ws.start_lp = ws.lp_minus;
            ws.start_h = ws.h_minus;
        } else {
            ws.start_theta.copy_from_slice(&ws.theta_plus);
            ws.start_p.copy_from_slice(&ws.p_plus);
            ws.start_grad.copy_from_slice(&ws.grad_plus);
            ws.start_lp = ws.lp_plus;
            ws.start_h = ws.h_plus;
        }

        build_tree(eval, metric, dir, depth, eps, h0, config, rng, ws)?;

        sum_alpha += ws.cur_sub.sum_alpha;
        n_alpha += ws.cur_sub.n_alpha;

        // Enforce symmetric merged-orbit energy-diameter bound max_H - min_H <= max_delta_h
        // before accepting the new subtree, guaranteeing exact detailed balance across every
        // dyadic merge regardless of which state initiated the orbit.
        let merged_min_h = min_h.min(ws.cur_sub.min_h);
        let merged_max_h = max_h.max(ws.cur_sub.max_h);
        if ws.cur_sub.valid {
            let merged_diam = merged_max_h - merged_min_h;
            if !merged_diam.is_finite() || merged_diam > config.max_delta_h {
                ws.cur_sub.valid = false;
                ws.cur_sub.divergent = true;
            }
        }
        if ws.cur_sub.divergent {
            any_divergent = true;
        }

        if ws.cur_sub.valid {
            // Biased progressive multinomial selection (Betancourt 2017):
            // accept proposal from new subtree with probability min(1, w_sub / w_main).
            let accept_prob = (ws.cur_sub.log_sum_weight - log_sum_w).exp().min(1.0);
            if rng.uniform_f64() < accept_prob {
                core::mem::swap(theta, &mut ws.cur_sub.theta_prop);
                *lp = ws.cur_sub.lp_prop;
                core::mem::swap(grad, &mut ws.cur_sub.grad_prop);
                current_energy = ws.cur_sub.energy_prop;
            }
        }

        if dir < 0.0 {
            core::mem::swap(&mut ws.theta_minus, &mut ws.cur_sub.theta_minus);
            core::mem::swap(&mut ws.p_minus, &mut ws.cur_sub.p_minus);
            core::mem::swap(&mut ws.grad_minus, &mut ws.cur_sub.grad_minus);
            ws.lp_minus = ws.cur_sub.lp_minus;
            ws.h_minus = ws.cur_sub.h_minus;
        } else {
            core::mem::swap(&mut ws.theta_plus, &mut ws.cur_sub.theta_plus);
            core::mem::swap(&mut ws.p_plus, &mut ws.cur_sub.p_plus);
            core::mem::swap(&mut ws.grad_plus, &mut ws.cur_sub.grad_plus);
            ws.lp_plus = ws.cur_sub.lp_plus;
            ws.h_plus = ws.cur_sub.h_plus;
        }

        min_h = merged_min_h;
        max_h = merged_max_h;
        log_sum_w = log_add_exp(log_sum_w, ws.cur_sub.log_sum_weight);

        if !ws.cur_sub.valid
            || !no_u_turn(
                &ws.theta_minus,
                &ws.theta_plus,
                &ws.p_minus,
                &ws.p_plus,
                metric,
            )
        {
            break;
        }
    }

    let accept_stat = if n_alpha > 0 {
        sum_alpha / (n_alpha as f64)
    } else {
        0.0
    };
    Ok((accept_stat, any_divergent, current_energy))
}

/// Find a finite starting point for a chain using `PhaseDomain::Pilot`.
fn initialize_chain<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    rng: &mut Substream,
) -> Result<(Vec<f64>, f64, Vec<f64>), OracleError> {
    let mut theta = vec![0.0; dim];
    let mut grad = vec![0.0; dim];
    for attempt in 0..32 {
        let scale = if attempt == 0 { 0.5 } else { 0.25 };
        for x in &mut theta {
            *x = rng.normal_f64() * scale;
        }
        match eval.log_density_grad(&theta, &mut grad) {
            Ok(EvalOutcome::Finite(lp)) if lp.is_finite() && grad.iter().all(|g| g.is_finite()) => {
                return Ok((theta, lp, grad));
            }
            Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {}
            Err(fatal) => return Err(fatal),
        }
    }
    Err(OracleError::DomainError {
        message: "failed to find finite initial point for NUTS chain".to_owned(),
    })
}

/// Execute a single NUTS chain using `PhaseDomain::Pilot` for warmup and
/// `PhaseDomain::Production` for post-warmup draws.
///
/// Requires a sealed [`NutsExecutionToken`] minted by `PreparedRun` / `PreparedParallelRun`
/// so callers cannot bypass `prepare` validation or forge self-declared measure/capability flags.
///
/// # Errors
/// Returns [`OracleError`] on invalid `NutsConfig` (e.g. `max_tree_depth == 0`), fatal evaluator
/// failure, or if no finite starting state is found.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_nuts_chain<E: GradEvaluator>(
    _token: NutsExecutionToken,
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
) -> Result<NutsChainOutput, OracleError> {
    run_nuts_chain_core(eval, dim, chain_id, n_warmup, n_draws, seed, config, &[])
}

/// Crate-internal NUTS chain execution used by both [`run_nuts_chain`] and Cascade's
/// `FlattenedNuts` route (which validates its own `PreparedRun` and supports ordered
/// initial-point candidates such as `[overdispersed_z0, chart_center]`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_nuts_chain_core<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
) -> Result<NutsChainOutput, OracleError> {
    run_nuts_chain_with_hook(
        eval,
        dim,
        chain_id,
        n_warmup,
        n_draws,
        seed,
        config,
        init_candidates,
        |_step, _eval, _theta, _lp, _grad, _rng| Ok(()),
    )
}

/// Crate-internal NUTS chain execution with an optional per-production-draw Markov hook
/// (used by Cascade's `FlattenedNuts` to interleave exact involutive mode-teleportation
/// MH moves when `K >= 2` charts were discovered).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_nuts_chain_with_hook<E, F>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
    post_draw_hook: F,
) -> Result<NutsChainOutput, OracleError>
where
    E: GradEvaluator,
    F: FnMut(
        usize,
        &mut E,
        &mut [f64],
        &mut f64,
        &mut [f64],
        &mut Substream,
    ) -> Result<(), OracleError>,
{
    run_nuts_chain_with_progress_and_hook(
        eval,
        dim,
        chain_id,
        n_warmup,
        n_draws,
        seed,
        config,
        init_candidates,
        post_draw_hook,
        |_is_draw, _divergent| {},
    )
}

/// Crate-internal NUTS chain execution with both a per-production-draw Markov hook and a
/// per-step progress callback `on_step(is_draw, divergent)` invoked after every warmup and
/// production transition.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_nuts_chain_with_progress_and_hook<E, F, P>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
    mut post_draw_hook: F,
    mut on_step: P,
) -> Result<NutsChainOutput, OracleError>
where
    E: GradEvaluator,
    F: FnMut(
        usize,
        &mut E,
        &mut [f64],
        &mut f64,
        &mut [f64],
        &mut Substream,
    ) -> Result<(), OracleError>,
    P: FnMut(bool, bool),
{
    if config.max_tree_depth == 0 {
        return Err(OracleError::DomainError {
            message: "NutsConfig::max_tree_depth must be >= 1".to_owned(),
        });
    }
    if !config.target_accept.is_finite()
        || config.target_accept <= 0.0
        || config.target_accept >= 1.0
    {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::target_accept must lie in (0, 1), got {}",
                config.target_accept
            ),
        });
    }
    if !config.max_delta_h.is_finite() || config.max_delta_h <= 0.0 {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::max_delta_h must be finite and > 0, got {}",
                config.max_delta_h
            ),
        });
    }
    if config.enable_walnuts_microstep
        && (!config.walnuts_delta_h.is_finite() || config.walnuts_delta_h <= 0.0)
    {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::walnuts_delta_h must be finite and > 0, got {}",
                config.walnuts_delta_h
            ),
        });
    }
    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, 0);
    let mut found_init: Option<(Vec<f64>, f64, Vec<f64>)> = None;
    for &q0 in init_candidates {
        let mut g0 = vec![0.0; dim];
        match eval.log_density_grad(q0, &mut g0) {
            Ok(EvalOutcome::Finite(lp0)) if lp0.is_finite() && g0.iter().all(|g| g.is_finite()) => {
                found_init = Some((q0.to_vec(), lp0, g0));
                break;
            }
            Ok(_) | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {}
            Err(fatal) => return Err(fatal),
        }
    }
    let (mut theta, mut lp, mut grad) = match found_init {
        Some(init) => init,
        None => initialize_chain(eval, dim, &mut init_rng)?,
    };

    let mut inv_mass = vec![1.0; dim];
    let mut metric = LowRankDiagMetric::diagonal(&inv_mass);
    let mut ws = NutsWorkspace::new(dim, config.max_tree_depth);
    let initial_eps = match config.initial_step_size {
        Some(eps) => eps,
        None => {
            find_reasonable_step_size(eval, &theta, lp, &grad, &metric, &mut init_rng, &mut ws)?
        }
    };

    let mut da = DualAveraging::new(initial_eps, config.target_accept);
    let mut eps = initial_eps;

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

    // Disable WALNUTS micro-stepping during warmup so step-size & metric adaptation run
    // standard fast k = 0 leapfrog with zero micro-stepping overhead; during production
    // sampling, activate WALNUTS when `n_warmup == 0` (explicit fixed-step mode) or when
    // late warmup still observed divergences.
    let warmup_config = NutsConfig {
        enable_walnuts_microstep: false,
        ..config.clone()
    };
    let mut late_warmup_divergences = 0_u64;
    let late_warmup_start = n_warmup / 2;

    match config.metric_adaptation {
        MetricAdaptation::WelfordPosition => {
            // Exact legacy schedule: fast initial (15%), slow mass-matrix (70%), fast terminal (15%).
            let mass_start = (n_warmup * 15) / 100;
            let mass_end = (n_warmup * 85) / 100;
            let use_mass_adapt =
                config.adapt_mass_matrix && n_warmup >= 40 && mass_end > mass_start + 5;
            let mut welford = WelfordDiag::new(dim);

            for step in 0..n_warmup {
                let mut step_rng =
                    Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
                let (accept_stat, divergent, _energy) = nuts_transition(
                    eval,
                    &mut theta,
                    &mut lp,
                    &mut grad,
                    &metric,
                    eps,
                    &warmup_config,
                    &mut step_rng,
                    &mut ws,
                )?;
                if divergent && step >= late_warmup_start {
                    late_warmup_divergences += 1;
                }

                if use_mass_adapt && step >= mass_start && step < mass_end {
                    welford.push(&theta);
                }

                eps = da.update(accept_stat);

                if use_mass_adapt && step + 1 == mass_end {
                    welford.write_regularized_variance(&mut inv_mass);
                    metric.update_diagonal(&inv_mass);
                    let refreshed_eps = find_reasonable_step_size(
                        eval,
                        &theta,
                        lp,
                        &grad,
                        &metric,
                        &mut step_rng,
                        &mut ws,
                    )?;
                    da.reset(refreshed_eps);
                    eps = refreshed_eps;
                }
                on_step(false, divergent);
            }
        }
        MetricAdaptation::FisherGeometricMean => {
            // nutpie-style expanding slow adaptation schedule: early tree-depth cap (<= 5),
            // rapid early diagonal Fisher updates (15-25 draws), and a long final slow window
            // (>= ~45% of n_warmup) ending with a terminal step-size-only freeze window.
            let (slow_start, slow_end, early_depth_end, schedule) =
                build_warmup_schedule(n_warmup, config.adapt_mass_matrix);
            let early_warmup_config = NutsConfig {
                max_tree_depth: config.max_tree_depth.min(5),
                ..warmup_config.clone()
            };
            let mut adapter = PairedMetricAdapter::new(dim);

            for (step, &action) in schedule.iter().enumerate().take(n_warmup) {
                let mut step_rng =
                    Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
                let step_cfg = if step < early_depth_end {
                    &early_warmup_config
                } else {
                    &warmup_config
                };
                let (accept_stat, divergent, _energy) = nuts_transition(
                    eval,
                    &mut theta,
                    &mut lp,
                    &mut grad,
                    &metric,
                    eps,
                    step_cfg,
                    &mut step_rng,
                    &mut ws,
                )?;

                if step >= slow_start && step < slow_end {
                    adapter.push(&theta, &grad, divergent);
                }
                if divergent && step >= late_warmup_start {
                    late_warmup_divergences += 1;
                }

                eps = da.update(accept_stat);

                match action {
                    SlowWindowAction::None => {}
                    SlowWindowAction::DiagInstallAndReset => {
                        if adapter.has_enough_samples() {
                            let old_log_det = metric.log_det_inv_mass();
                            adapter.write_fisher_inv_mass(&mut inv_mass);
                            metric.update_diagonal(&inv_mass);
                            adapter.reset();
                            let raw_ratio =
                                metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                            if (0.25..=4.0).contains(&raw_ratio) {
                                eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                                da.shift_scale(raw_ratio);
                            } else {
                                let refreshed_eps = find_reasonable_step_size(
                                    eval,
                                    &theta,
                                    lp,
                                    &grad,
                                    &metric,
                                    &mut step_rng,
                                    &mut ws,
                                )?;
                                da.soft_recenter(refreshed_eps);
                                eps = refreshed_eps;
                            }
                        }
                    }
                    SlowWindowAction::RefreshKeep => {
                        if adapter.has_enough_samples() {
                            let old_log_det = metric.log_det_inv_mass();
                            adapter.write_fisher_inv_mass(&mut inv_mass);
                            metric.update_diagonal(&inv_mass);
                            let raw_ratio =
                                metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                            if (0.25..=4.0).contains(&raw_ratio) {
                                eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                                da.shift_scale(raw_ratio);
                            } else {
                                let refreshed_eps = find_reasonable_step_size(
                                    eval,
                                    &theta,
                                    lp,
                                    &grad,
                                    &metric,
                                    &mut step_rng,
                                    &mut ws,
                                )?;
                                da.soft_recenter(refreshed_eps);
                                eps = refreshed_eps;
                            }
                        }
                    }
                    SlowWindowAction::InstallAndReset => {
                        adapter.write_fisher_inv_mass(&mut inv_mass);
                        metric.update_diagonal(&inv_mass);
                        adapter.reset();
                        let refreshed_eps = find_reasonable_step_size(
                            eval,
                            &theta,
                            lp,
                            &grad,
                            &metric,
                            &mut step_rng,
                            &mut ws,
                        )?;
                        da.reset(refreshed_eps);
                        eps = refreshed_eps;
                    }
                }
                on_step(false, divergent);
            }
        }
        MetricAdaptation::LowRankFisher => {
            // nutpie-style expanding slow adaptation schedule: early tree-depth cap (<= 5),
            // rapid early diagonal-only Fisher updates (15-25 draws, zero SVD cost) with smooth
            // `shift_scale`, then full O(k d) low-rank Fisher updates in larger slow windows
            // (>= 50 draws) including a long final slow window (>= ~45% of n_warmup).
            let (slow_start, slow_end, early_depth_end, schedule) =
                build_warmup_schedule(n_warmup, config.adapt_mass_matrix);
            let early_warmup_config = NutsConfig {
                max_tree_depth: config.max_tree_depth.min(5),
                ..warmup_config.clone()
            };
            let mut adapter = PairedMetricAdapter::new(dim);

            for (step, &action) in schedule.iter().enumerate().take(n_warmup) {
                let mut step_rng =
                    Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
                let step_cfg = if step < early_depth_end {
                    &early_warmup_config
                } else {
                    &warmup_config
                };
                let (accept_stat, divergent, _energy) = nuts_transition(
                    eval,
                    &mut theta,
                    &mut lp,
                    &mut grad,
                    &metric,
                    eps,
                    step_cfg,
                    &mut step_rng,
                    &mut ws,
                )?;

                if step >= slow_start && step < slow_end {
                    adapter.push(&theta, &grad, divergent);
                }
                if divergent && step >= late_warmup_start {
                    late_warmup_divergences += 1;
                }

                eps = da.update(accept_stat);

                match action {
                    SlowWindowAction::None => {}
                    SlowWindowAction::DiagInstallAndReset => {
                        if adapter.has_enough_samples() {
                            let old_log_det = metric.log_det_inv_mass();
                            adapter.write_fisher_inv_mass(&mut inv_mass);
                            metric = LowRankDiagMetric::diagonal(&inv_mass);
                            adapter.reset();
                            let raw_ratio =
                                metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                            if (0.25..=4.0).contains(&raw_ratio) {
                                eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                                da.shift_scale(raw_ratio);
                            } else {
                                let refreshed_eps = find_reasonable_step_size(
                                    eval,
                                    &theta,
                                    lp,
                                    &grad,
                                    &metric,
                                    &mut step_rng,
                                    &mut ws,
                                )?;
                                da.soft_recenter(refreshed_eps);
                                eps = refreshed_eps;
                            }
                        }
                    }
                    SlowWindowAction::RefreshKeep => {
                        if adapter.has_enough_samples() {
                            let old_log_det = metric.log_det_inv_mass();
                            let old_rank = metric.rank();
                            adapter.write_fisher_inv_mass(&mut inv_mass);
                            metric = LowRankDiagMetric::fit_from_history(
                                adapter.pos_hist(),
                                adapter.grad_hist(),
                                &inv_mass,
                            );
                            let raw_ratio =
                                metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                            if metric.rank() == old_rank && (0.25..=4.0).contains(&raw_ratio) {
                                eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                                da.shift_scale(raw_ratio);
                            } else {
                                let refreshed_eps = find_reasonable_step_size(
                                    eval,
                                    &theta,
                                    lp,
                                    &grad,
                                    &metric,
                                    &mut step_rng,
                                    &mut ws,
                                )?;
                                da.reset(refreshed_eps);
                                eps = refreshed_eps;
                            }
                        }
                    }
                    SlowWindowAction::InstallAndReset => {
                        adapter.write_fisher_inv_mass(&mut inv_mass);
                        metric = LowRankDiagMetric::fit_from_history(
                            adapter.pos_hist(),
                            adapter.grad_hist(),
                            &inv_mass,
                        );
                        adapter.reset();
                        let refreshed_eps = find_reasonable_step_size(
                            eval,
                            &theta,
                            lp,
                            &grad,
                            &metric,
                            &mut step_rng,
                            &mut ws,
                        )?;
                        da.reset(refreshed_eps);
                        eps = refreshed_eps;
                    }
                }
                on_step(false, divergent);
            }
        }
    }

    let final_eps = if n_warmup > 0 {
        da.final_step_size()
    } else {
        initial_eps
    };

    let prod_config =
        if config.enable_walnuts_microstep && n_warmup > 0 && late_warmup_divergences == 0 {
            NutsConfig {
                enable_walnuts_microstep: false,
                ..config.clone()
            }
        } else {
            config.clone()
        };

    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;

    for step in 0..n_draws {
        let mut step_rng = Substream::from_phase_key(prod_key, chain_id, step as u64);
        let (_accept_stat, divergent, energy) = nuts_transition(
            eval,
            &mut theta,
            &mut lp,
            &mut grad,
            &metric,
            final_eps,
            &prod_config,
            &mut step_rng,
            &mut ws,
        )?;
        if divergent {
            n_divergent += 1;
        }
        let mut hook_rng = Substream::from_phase_key(
            prod_key,
            chain_id,
            (n_draws as u64).saturating_add(step as u64),
        );
        post_draw_hook(step, eval, &mut theta, &mut lp, &mut grad, &mut hook_rng)?;
        draws.extend_from_slice(&theta);
        energies.push(energy);
        on_step(true, divergent);
    }

    Ok(NutsChainOutput {
        draws,
        energies,
        n_divergent,
        final_step_size: final_eps,
        inv_mass_diag: metric.inv_mass_diag,
    })
}

/// Zero-waste pre-trained NUTS chain entry point.
///
/// Starts directly from `(initial_theta, pretrained_metric)` with the metric frozen, runs only
/// `n_retune_warmup` dual-averaging step-size retune steps (no slow mass-matrix adaptation
/// windows), and then runs `n_draws` production steps with WALNUTS enabled whenever
/// `config.enable_walnuts_microstep` is `true`.
///
/// # Errors
/// Returns [`OracleError`] on invalid `NutsConfig`, dimension mismatch, fatal evaluator failure,
/// or if no finite starting state is found.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_nuts_chain_with_pretrained_metric<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    pretrained_metric: LowRankDiagMetric,
    initial_eps: f64,
    n_retune_warmup: usize,
    n_draws: usize,
    config: &NutsConfig,
    seed: u64,
    chain_id: u32,
    on_step: impl FnMut(bool, bool),
) -> Result<NutsChainOutput, OracleError> {
    run_nuts_chain_with_pretrained_metric_and_hook(
        eval,
        initial_theta,
        pretrained_metric,
        initial_eps,
        n_retune_warmup,
        n_draws,
        config,
        seed,
        chain_id,
        |_, _, _, _, _, _| Ok(()),
        on_step,
    )
}

/// Variant of [`run_nuts_chain_with_pretrained_metric`] supporting an exact per-draw post-transition
/// hook (e.g., global `q_0` IMH cadence for guaranteed Harris ergodicity across disconnected
/// support components).
///
/// # Errors
/// Returns [`OracleError`] on invalid `NutsConfig`, dimension mismatch, fatal evaluator failure,
/// or if `initial_theta` is non-finite / outside support.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_nuts_chain_with_pretrained_metric_and_hook<E, H, F>(
    eval: &mut E,
    initial_theta: &[f64],
    pretrained_metric: LowRankDiagMetric,
    initial_eps: f64,
    n_retune_warmup: usize,
    n_draws: usize,
    config: &NutsConfig,
    seed: u64,
    chain_id: u32,
    mut on_post_draw: H,
    mut on_step: F,
) -> Result<NutsChainOutput, OracleError>
where
    E: GradEvaluator,
    H: FnMut(
        usize,
        &mut E,
        &mut [f64],
        &mut f64,
        &mut [f64],
        &mut Substream,
    ) -> Result<(), OracleError>,
    F: FnMut(bool, bool),
{
    let dim = eval.dim();
    if dim == 0 {
        return Err(OracleError::DomainError {
            message: "NUTS requires dim >= 1".to_owned(),
        });
    }
    if initial_theta.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: initial_theta.len(),
        });
    }
    if pretrained_metric.inv_mass_diag.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: pretrained_metric.inv_mass_diag.len(),
        });
    }
    if config.max_tree_depth == 0 {
        return Err(OracleError::DomainError {
            message: "NutsConfig::max_tree_depth must be >= 1".to_owned(),
        });
    }
    if !config.target_accept.is_finite()
        || config.target_accept <= 0.0
        || config.target_accept >= 1.0
    {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::target_accept must lie in (0, 1), got {}",
                config.target_accept
            ),
        });
    }
    if !config.max_delta_h.is_finite() || config.max_delta_h <= 0.0 {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::max_delta_h must be finite and > 0, got {}",
                config.max_delta_h
            ),
        });
    }
    if config.enable_walnuts_microstep
        && (!config.walnuts_delta_h.is_finite() || config.walnuts_delta_h <= 0.0)
    {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::walnuts_delta_h must be finite and > 0, got {}",
                config.walnuts_delta_h
            ),
        });
    }

    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, 0);
    if !initial_theta.iter().all(|v| v.is_finite()) {
        return Err(OracleError::DomainError {
            message: "pretrained-metric NUTS handoff received non-finite initial_theta".to_owned(),
        });
    }
    let mut grad = vec![0.0; dim];
    let lp0 = match eval.log_density_grad(initial_theta, &mut grad)? {
        EvalOutcome::Finite(v) if v.is_finite() && grad.iter().all(|g| g.is_finite()) => v,
        _ => {
            return Err(OracleError::DomainError {
                message: "pretrained-metric NUTS handoff initial_theta has non-finite log-density or gradient"
                    .to_owned(),
            });
        }
    };
    let mut theta = initial_theta.to_vec();
    let mut lp = lp0;

    let metric = pretrained_metric;
    let mut ws = NutsWorkspace::new(dim, config.max_tree_depth);

    let start_eps = if initial_eps.is_finite() && initial_eps > 0.0 {
        initial_eps.clamp(1e-7, 10.0)
    } else if let Some(cfg_eps) = config.initial_step_size {
        cfg_eps.clamp(1e-7, 10.0)
    } else {
        find_reasonable_step_size(eval, &theta, lp, &grad, &metric, &mut init_rng, &mut ws)?
    };

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

    // Step-size-only retune warmup with frozen metric (no slow mass-matrix windows).
    let final_eps = if n_retune_warmup > 0 {
        let warmup_config = NutsConfig {
            enable_walnuts_microstep: false,
            ..config.clone()
        };
        let mut da = DualAveraging::new(start_eps, config.target_accept);
        da.soft_recenter(start_eps);
        let mut eps = start_eps;

        for step in 0..n_retune_warmup {
            let mut step_rng = Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
            let (accept_stat, divergent, _energy) = nuts_transition(
                eval,
                &mut theta,
                &mut lp,
                &mut grad,
                &metric,
                eps,
                &warmup_config,
                &mut step_rng,
                &mut ws,
            )?;
            eps = da.update(accept_stat);
            on_step(false, divergent);
        }
        da.final_step_size()
    } else {
        start_eps
    };

    // Production draws with WALNUTS enabled whenever `config.enable_walnuts_microstep` is true.
    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;

    for step in 0..n_draws {
        let mut step_rng = Substream::from_phase_key(prod_key, chain_id, step as u64);
        let (_accept_stat, divergent, energy) = nuts_transition(
            eval,
            &mut theta,
            &mut lp,
            &mut grad,
            &metric,
            final_eps,
            config,
            &mut step_rng,
            &mut ws,
        )?;
        if divergent {
            n_divergent += 1;
        }
        let mut hook_rng =
            Substream::from_phase_key(prod_key, chain_id, (step as u64) | (1_u64 << 62));
        on_post_draw(step, eval, &mut theta, &mut lp, &mut grad, &mut hook_rng)?;
        draws.extend_from_slice(&theta);
        energies.push(energy);
        on_step(true, divergent);
    }

    Ok(NutsChainOutput {
        draws,
        energies,
        n_divergent,
        final_step_size: final_eps,
        inv_mass_diag: metric.inv_mass_diag,
    })
}

/// Compute Energy Bayesian Fraction of Missing Information (E-BFMI) for one chain's energies.
#[allow(clippy::cast_precision_loss)]
fn compute_e_bfmi(energies: &[f64]) -> f64 {
    let n = energies.len();
    if n < 2 {
        return f64::NAN;
    }
    let mean = energies.iter().sum::<f64>() / (n as f64);
    let denom: f64 = energies.iter().map(|&e| (e - mean) * (e - mean)).sum();
    if denom <= 0.0 || !denom.is_finite() {
        return f64::NAN;
    }
    let numer: f64 = energies
        .windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            d * d
        })
        .sum();
    numer / denom
}

/// Assemble per-chain [`NutsChainOutput`]s into a canonical [`InferenceResult`]
/// with column-major `[n_draws, n_chains, n_params]` storage and Layer 1 diagnostics.
///
/// # Errors
/// Returns [`OracleError::BackendFailure`] if chain dimensions are inconsistent.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn assemble_nuts_result(
    desc: &OracleDescriptor,
    device: &ExecutionDevice,
    plan: &InferencePlan,
    chains: &[NutsChainOutput],
) -> Result<InferenceResult, OracleError> {
    let n_chains = chains.len();
    let n_draws = plan.n_draws;
    let n_params = desc.dim;

    // Validate chain draw buffers before cache-friendly packing.
    for (c, ch) in chains.iter().enumerate() {
        if ch.draws.len() != n_draws * n_params {
            return Err(OracleError::BackendFailure {
                message: format!(
                    "chain {c} draw buffer mismatch: expected {}, got {}",
                    n_draws * n_params,
                    ch.draws.len()
                ),
            });
        }
    }

    // Pack into canonical column-major [n_draws, n_chains, n_params] with sequential writes:
    // idx = draw + chain * n_draws + param * n_draws * n_chains
    let total = n_draws * n_chains * n_params;
    let mut col_major = vec![0.0; total];
    for p in 0..n_params {
        let param_base = p * n_draws * n_chains;
        for (c, ch) in chains.iter().enumerate() {
            let dst_slice =
                &mut col_major[param_base + c * n_draws..param_base + (c + 1) * n_draws];
            for (d, dst_slot) in dst_slice.iter_mut().enumerate() {
                *dst_slot = ch.draws[d * n_params + p];
            }
        }
    }

    // Compute per-parameter rank-split-Rhat, bulk/tail ESS, and MCSE (parallelized across params).
    let compute_param_diag = |p: usize| {
        let param_base = p * n_draws * n_chains;
        let chain_slices: Vec<&[f64]> = (0..n_chains)
            .map(|c| {
                let start = param_base + c * n_draws;
                &col_major[start..start + n_draws]
            })
            .collect();

        let rhat = rank_split_rhat(&chain_slices);
        let ess = bulk_tail_ess(&chain_slices);

        // Compute pooled sample standard deviation for MCSE = sd / sqrt(ess_bulk).
        let param_all = &col_major[param_base..param_base + n_draws * n_chains];
        let total_n = param_all.len() as f64;
        let mean = param_all.iter().sum::<f64>() / total_n;
        let var = if param_all.len() > 1 {
            param_all
                .iter()
                .map(|&x| (x - mean) * (x - mean))
                .sum::<f64>()
                / (total_n - 1.0)
        } else {
            0.0
        };
        let param_mcse = if ess.ess_bulk > 0.0 && ess.ess_bulk.is_finite() {
            var.sqrt() / ess.ess_bulk.sqrt()
        } else {
            f64::NAN
        };

        (
            rhat.value,
            rhat.status,
            ess.ess_bulk,
            ess.ess_tail,
            param_mcse,
        )
    };

    #[cfg(feature = "parallel")]
    let param_diags: Vec<_> = (0..n_params)
        .into_par_iter()
        .map(compute_param_diag)
        .collect();
    #[cfg(not(feature = "parallel"))]
    let param_diags: Vec<_> = (0..n_params).map(compute_param_diag).collect();

    let mut split_rank_rhat = Vec::with_capacity(n_params);
    let mut rhat_status = Vec::with_capacity(n_params);
    let mut ess_bulk = Vec::with_capacity(n_params);
    let mut ess_tail = Vec::with_capacity(n_params);
    let mut mcse = Vec::with_capacity(n_params);

    for (rhat_val, status, bulk, tail, param_mcse) in param_diags {
        split_rank_rhat.push(rhat_val);
        rhat_status.push(status);
        ess_bulk.push(bulk);
        ess_tail.push(tail);
        mcse.push(param_mcse);
    }

    let e_bfmi: Vec<f64> = chains.iter().map(|c| compute_e_bfmi(&c.energies)).collect();
    let n_divergent: u64 = chains.iter().map(|c| c.n_divergent).sum();

    let archive = ChainDrawsArchive::new(
        n_draws,
        n_chains,
        n_params,
        desc.param_names.clone(),
        Arc::from(col_major),
        None,
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    let diagnostics = ChainDiagnostics {
        split_rank_rhat,
        rhat_status,
        ess_bulk,
        ess_tail,
        mcse,
        e_bfmi,
        n_divergent,
    };

    let notes = vec![
        format!("n_warmup={}", plan.n_warmup),
        format!("n_chains={n_chains}"),
        format!(
            "final_step_sizes={:?}",
            chains.iter().map(|c| c.final_step_size).collect::<Vec<_>>()
        ),
    ];
    let provenance = make_provenance(&plan.method_name, desc, device, plan, notes);

    InferenceResult::new(
        provenance,
        GuaranteeLevel::ExactReplay,
        ResultPayload::ChainDraws {
            data: archive,
            diagnostics,
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })
}

/// Run multinomial NUTS locally on the caller thread with default [`NutsConfig`].
///
/// Uses concrete lifetime bound `O::Evaluator<'o>: GradEvaluator` (zero HRTB `E0521`),
/// so non-`'static` borrowed-slice local oracles compile cleanly.
///
/// # Errors
/// Returns [`OracleError`] if evaluator acquisition or evaluation fails.
pub fn run_nuts_local<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    run_nuts_local_with_config(run, &NutsConfig::default())
}

/// Run multinomial NUTS locally on the caller thread with explicit [`NutsConfig`].
///
/// # Errors
/// Returns [`OracleError`] if evaluator acquisition or evaluation fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_local_with_config<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let token = run.try_nuts_token().map_err(|e| OracleError::DomainError {
        message: e.to_string(),
    })?;
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let mut eval = oracle.acquire_evaluator()?;

    let mut chains = Vec::with_capacity(plan.n_chains);
    for c in 0..plan.n_chains {
        let out = run_nuts_chain(
            token,
            &mut eval,
            desc.dim,
            c as u32,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
            config,
        )?;
        chains.push(out);
    }

    assemble_nuts_result(&desc, run.device(), plan, &chains)
}

/// Run multinomial NUTS locally over a typed [`PreparedRun<'_, O, NutsPlan>`].
///
/// # Errors
/// Returns [`OracleError`] if configuration is invalid or evaluator execution fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_plan_local<'o, O>(
    run: PreparedRun<'o, O, NutsPlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let token = run.nuts_token();
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let nuts_plan = run.method();
    let plan = nuts_plan.to_inference_plan();
    let mut eval = oracle.acquire_evaluator()?;

    let mut chains = Vec::with_capacity(plan.n_chains);
    for c in 0..plan.n_chains {
        let out = run_nuts_chain(
            token,
            &mut eval,
            desc.dim,
            c as u32,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
            config,
        )?;
        chains.push(out);
    }

    assemble_nuts_result(&desc, run.device(), &plan, &chains)
}

/// Run multinomial NUTS chains concurrently via `rayon` (when the `parallel` feature is enabled,
/// falling back to deterministic single-threaded execution when disabled) over a validated
/// [`PreparedParallelRun<'_, O, InferencePlan>`].
///
/// Produces **bit-identical** draws and diagnostics compared to [`run_nuts_local_with_config`]
/// regardless of thread count, because each chain uses its own `Philox-4x32-10` substream
/// keyed by `(seed, phase, chain_id, step)` and results are assembled in deterministic
/// chain-index order.
///
/// # Errors
/// Returns [`OracleError`] if spawning a worker evaluator or running any chain fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let token = run.try_nuts_token().map_err(|e| OracleError::DomainError {
        message: e.to_string(),
    })?;
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_chains = plan.n_chains;
    let n_warmup = plan.n_warmup;
    let n_draws = plan.n_draws;
    let seed = plan.seed;

    #[cfg(feature = "parallel")]
    let chains: Vec<NutsChainOutput> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let mut eval = oracle.spawn_worker_evaluator()?;
            run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let chains: Vec<NutsChainOutput> = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut out = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            out.push(run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )?);
        }
        out
    };

    assemble_nuts_result(&desc, run.device(), plan, &chains)
}

/// Run multinomial NUTS chains concurrently via `rayon` (with deterministic single-threaded
/// fallback when `parallel` is disabled) over a typed [`PreparedParallelRun<'_, O, NutsPlan>`].
///
/// # Errors
/// Returns [`OracleError`] if spawning a worker evaluator or running any chain fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_plan_parallel<O>(
    run: PreparedParallelRun<'_, O, NutsPlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let token = run.nuts_token();
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method().to_inference_plan();
    let dim = desc.dim;
    let n_chains = plan.n_chains;
    let n_warmup = plan.n_warmup;
    let n_draws = plan.n_draws;
    let seed = plan.seed;

    #[cfg(feature = "parallel")]
    let chains: Vec<NutsChainOutput> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let mut eval = oracle.spawn_worker_evaluator()?;
            run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let chains: Vec<NutsChainOutput> = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut out = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            out.push(run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )?);
        }
        out
    };

    assemble_nuts_result(&desc, run.device(), &plan, &chains)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::oracle::DensityEvaluator;

    /// Equicorrelated `d`-dimensional Gaussian `N(0, (1 - rho) I + rho 1 1^T)` with exact
    /// `O(d)` density/gradient evaluation and gradient-evaluation counter.
    struct EquicorrelatedGaussian {
        dim: usize,
        rho: f64,
        eval_count: usize,
    }

    impl EquicorrelatedGaussian {
        fn new(dim: usize, rho: f64) -> Self {
            Self {
                dim,
                rho,
                eval_count: 0,
            }
        }
    }

    impl DensityEvaluator for EquicorrelatedGaussian {
        fn dim(&self) -> usize {
            self.dim
        }

        #[allow(clippy::cast_precision_loss)]
        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let d_f = self.dim as f64;
            let a = 1.0 / (1.0 - self.rho);
            let b = self.rho / ((1.0 - self.rho) * (1.0 + (d_f - 1.0) * self.rho));
            let sum: f64 = theta.iter().sum();
            let sum_sq: f64 = theta.iter().map(|&x| x * x).sum();
            Ok(EvalOutcome::Finite(-0.5 * (a * sum_sq - b * sum * sum)))
        }
    }

    impl GradEvaluator for EquicorrelatedGaussian {
        #[allow(clippy::cast_precision_loss)]
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            self.eval_count += 1;
            let d_f = self.dim as f64;
            let a = 1.0 / (1.0 - self.rho);
            let b = self.rho / ((1.0 - self.rho) * (1.0 + (d_f - 1.0) * self.rho));
            let sum: f64 = theta.iter().sum();
            let mut sum_sq = 0.0;
            for (i, &x) in theta.iter().enumerate() {
                sum_sq += x * x;
                grad_out[i] = -(a * x - b * sum);
            }
            let lp = -0.5 * (a * sum_sq - b * sum * sum);
            Ok(EvalOutcome::Finite(lp))
        }
    }

    /// Anisotropic diagonal Gaussian for testing smooth `RefreshKeep` adaptation.
    struct DiagGaussian {
        prec: Vec<f64>,
    }

    impl DensityEvaluator for DiagGaussian {
        fn dim(&self) -> usize {
            self.prec.len()
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let lp: f64 = theta
                .iter()
                .zip(self.prec.iter())
                .map(|(&x, &p)| -0.5 * p * x * x)
                .sum();
            Ok(EvalOutcome::Finite(lp))
        }
    }

    impl GradEvaluator for DiagGaussian {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0;
            for (i, (&x, &p)) in theta.iter().zip(self.prec.iter()).enumerate() {
                lp -= 0.5 * p * x * x;
                grad_out[i] = -p * x;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    #[test]
    fn low_rank_diag_metric_exact_identity_and_kinetic_energy() {
        let dim = 16;
        let mut rng = Substream::new(2026_0601, PhaseDomain::Pilot, 0, 0);
        let raw_basis: Vec<Vec<f64>> = (0..4)
            .map(|_| (0..dim).map(|_| rng.normal_f64()).collect())
            .collect();
        let deltas = vec![11.0, -0.8, 4.5, -0.6]; // lambdas = [12.0, 0.2, 5.5, 0.4]

        // Case 1: Uniform diagonal D = I -> M^{1/2} is symmetric and M^{1/2} M^{-1} M^{1/2} = I.
        let metric_iso = LowRankDiagMetric::from_parts(&vec![1.0; dim], raw_basis.clone(), &deltas);
        assert_eq!(metric_iso.rank(), 4);

        let mut tmp1 = vec![0.0; dim];
        let mut tmp2 = vec![0.0; dim];
        let mut out = vec![0.0; dim];
        let mut e = vec![0.0; dim];
        for j in 0..dim {
            e.fill(0.0);
            e[j] = 1.0;
            metric_iso.apply_sqrt_mass(&e, &mut tmp1);
            metric_iso.apply_inv_mass(&tmp1, &mut tmp2);
            metric_iso.apply_sqrt_mass(&tmp2, &mut out);
            for (i, &val) in out.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (val - expected).abs() < 1e-12,
                    "uniform D: (M^1/2 M^-1 M^1/2)[{i},{j}] = {val}, expected {expected}",
                );
            }
        }

        // Case 2: Heterogeneous diagonal D -> (M^{1/2})^T M^{-1} M^{1/2} = I,
        // M^{1/2} (M^{1/2})^T M^{-1} = I, and K(M^{1/2} z) == 0.5 * ||z||^2 to < 1e-12.
        let diag: Vec<f64> = (0..i32::try_from(dim).unwrap())
            .map(|i| 0.15 * (1.35_f64).powi(i))
            .collect();
        let metric = LowRankDiagMetric::from_parts(&diag, raw_basis, &deltas);
        assert_eq!(metric.rank(), 4);

        for j in 0..dim {
            e.fill(0.0);
            e[j] = 1.0;
            // (M^{1/2})^T M^{-1} M^{1/2} e_j == e_j
            metric.apply_sqrt_mass(&e, &mut tmp1);
            metric.apply_inv_mass(&tmp1, &mut tmp2);
            metric.apply_sqrt_mass_transpose(&tmp2, &mut out);
            for (i, &val) in out.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (val - expected).abs() < 1e-12,
                    "hetero D: ((M^1/2)^T M^-1 M^1/2)[{i},{j}] = {val}, expected {expected}",
                );
            }
            // M^{1/2} (M^{1/2})^T M^{-1} e_j == e_j
            metric.apply_inv_mass(&e, &mut tmp1);
            metric.apply_sqrt_mass_transpose(&tmp1, &mut tmp2);
            metric.apply_sqrt_mass(&tmp2, &mut out);
            for (i, &val) in out.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (val - expected).abs() < 1e-12,
                    "hetero D: (M^1/2 (M^1/2)^T M^-1)[{i},{j}] = {val}, expected {expected}",
                );
            }
        }

        // Verify exact kinetic energy invariance K(M^{1/2} z) == 0.5 * ||z||^2.
        let z: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        metric.apply_sqrt_mass(&z, &mut tmp1);
        let ke = metric.kinetic_energy(&tmp1);
        let expected_ke = 0.5 * dot_slice(&z, &z);
        assert!(
            (ke - expected_ke).abs() < 1e-12,
            "kinetic energy mismatch: got {ke}, expected {expected_ke}"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn low_rank_fit_from_history_recovers_spike_and_rejects_isotropic_noise() {
        // 1. Strongly correlated 64D Gaussian (rho = 0.95): should recover rank-1 ones mode.
        let dim = 64;
        let rho = 0.95_f64;
        let sqrt_rho = rho.sqrt();
        let sqrt_one_minus_rho = (1.0 - rho).sqrt();
        let mut rng = Substream::new(2026_0602, PhaseDomain::Pilot, 0, 0);
        let mut eval = EquicorrelatedGaussian::new(dim, rho);
        let mut positions = Vec::with_capacity(80);
        let mut grads = Vec::with_capacity(80);
        for _ in 0..80 {
            let shared = rng.normal_f64();
            let q: Vec<f64> = (0..dim)
                .map(|_| sqrt_rho * shared + sqrt_one_minus_rho * rng.normal_f64())
                .collect();
            let mut g = vec![0.0; dim];
            eval.log_density_grad(&q, &mut g).unwrap();
            positions.push(q);
            grads.push(g);
        }

        let inv_diag = vec![0.225; dim];
        let fitted = LowRankDiagMetric::fit_from_history(&positions, &grads, &inv_diag);
        assert_eq!(
            fitted.rank(),
            1,
            "equicorrelated 64D Gaussian should recover exact rank 1, got {}",
            fitted.rank()
        );
        let inv_sqrt_d = 1.0 / (dim as f64).sqrt();
        let align = fitted.basis[0]
            .iter()
            .map(|&v| v * inv_sqrt_d)
            .sum::<f64>()
            .abs();
        assert!(
            align > 0.99,
            "recovered direction should align with (1/sqrt(d))*1, got |dot| = {align}"
        );
        assert!(
            fitted.eig_delta[0] > 18.0 && fitted.eig_delta[0] <= LOW_RANK_EIG_MAX - 1.0 + 1e-12,
            "spike eigenvalue delta should saturate near upper clamp 19.0, got {}",
            fitted.eig_delta[0]
        );

        // 2. Isotropic 128D Gaussian with n = 60 < d: paired Fisher must reject Marchenko-Pastur noise.
        let iso_dim = 128;
        let mut iso_pos = Vec::with_capacity(60);
        let mut iso_grad = Vec::with_capacity(60);
        for _ in 0..60 {
            let q: Vec<f64> = (0..iso_dim).map(|_| rng.normal_f64()).collect();
            let g: Vec<f64> = q.iter().map(|&x| -x).collect();
            iso_pos.push(q);
            iso_grad.push(g);
        }
        let iso_fitted =
            LowRankDiagMetric::fit_from_history(&iso_pos, &iso_grad, &vec![1.0; iso_dim]);
        assert_eq!(
            iso_fitted.rank(),
            0,
            "isotropic 128D Gaussian with n < d must not activate spurious low-rank directions, got rank {}",
            iso_fitted.rank()
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn low_rank_fisher_speeds_up_strongly_correlated_64d_gaussian() {
        let dim = 64;
        let rho = 0.95_f64;
        let n_chains = 4;
        let n_warmup = 250;
        let n_draws = 250;
        let seed = 2026_0603;

        let diag_cfg = NutsConfig {
            metric_adaptation: MetricAdaptation::FisherGeometricMean,
            ..NutsConfig::default()
        };
        let lr_cfg = NutsConfig {
            metric_adaptation: MetricAdaptation::LowRankFisher,
            ..NutsConfig::default()
        };

        let mode_series = |draws: &[f64]| -> Vec<f64> {
            let inv_sqrt_d = 1.0 / (dim as f64).sqrt();
            (0..n_draws)
                .map(|t| {
                    let slice = &draws[t * dim..(t + 1) * dim];
                    slice.iter().sum::<f64>() * inv_sqrt_d
                })
                .collect()
        };

        let mut diag_evals = 0_usize;
        let mut diag_series = Vec::with_capacity(n_chains);
        for c in 0..u32::try_from(n_chains).unwrap() {
            let mut eval = EquicorrelatedGaussian::new(dim, rho);
            let out =
                run_nuts_chain_core(&mut eval, dim, c, n_warmup, n_draws, seed, &diag_cfg, &[])
                    .expect("diagonal Fisher NUTS must succeed");
            diag_evals += eval.eval_count;
            diag_series.push(mode_series(&out.draws));
        }

        let mut lr_evals = 0_usize;
        let mut lr_divergent = 0_u64;
        let mut lr_series = Vec::with_capacity(n_chains);
        for c in 0..u32::try_from(n_chains).unwrap() {
            let mut eval = EquicorrelatedGaussian::new(dim, rho);
            let out = run_nuts_chain_core(&mut eval, dim, c, n_warmup, n_draws, seed, &lr_cfg, &[])
                .expect("low-rank Fisher NUTS must succeed");
            lr_evals += eval.eval_count;
            lr_divergent += out.n_divergent;
            lr_series.push(mode_series(&out.draws));
        }

        assert_eq!(
            lr_divergent, 0,
            "LowRankFisher must have zero divergences on correlated 64D Gaussian"
        );

        let diag_slices: Vec<&[f64]> = diag_series.iter().map(Vec::as_slice).collect();
        let lr_slices: Vec<&[f64]> = lr_series.iter().map(Vec::as_slice).collect();

        let ess_diag = bulk_tail_ess(&diag_slices).ess_bulk;
        let ess_lr = bulk_tail_ess(&lr_slices).ess_bulk;
        let rhat_diag = rank_split_rhat(&diag_slices).value;
        let rhat_lr = rank_split_rhat(&lr_slices).value;
        let eff_diag = ess_diag / (diag_evals as f64);
        let eff_lr = ess_lr / (lr_evals as f64);

        let all_lr: Vec<f64> = lr_series.iter().flatten().copied().collect();
        let mean_lr = all_lr.iter().sum::<f64>() / (all_lr.len() as f64);
        let var_lr = all_lr
            .iter()
            .map(|&x| (x - mean_lr) * (x - mean_lr))
            .sum::<f64>()
            / ((all_lr.len() - 1) as f64);

        assert!(
            eff_lr > 3.0 * eff_diag,
            "LowRankFisher ESS/eval ({eff_lr:.6}, ess={ess_lr:.1}, evals={lr_evals}) should beat diagonal Fisher ({eff_diag:.6}, ess={ess_diag:.1}, evals={diag_evals}) by >3x"
        );
        assert!(
            rhat_lr < 1.15 && rhat_lr < rhat_diag,
            "LowRankFisher R-hat ({rhat_lr:.3}) should converge and beat diagonal Fisher ({rhat_diag:.3})"
        );
        assert!(
            mean_lr.abs() < 2.0,
            "shared mode posterior mean too far from 0: {mean_lr}"
        );
        assert!(
            (35.0..=95.0).contains(&var_lr),
            "shared mode variance should be near 60.85, got {var_lr}"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn smooth_refresh_keep_adapts_cleanly_across_long_windows() {
        let dim = 16;
        let prec: Vec<f64> = (0..dim)
            .map(|i| if i % 2 == 0 { 0.25 } else { 16.0 })
            .collect();
        let mut eval = DiagGaussian { prec: prec.clone() };
        let cfg = NutsConfig {
            metric_adaptation: MetricAdaptation::FisherGeometricMean,
            ..NutsConfig::default()
        };

        // n_warmup = 350 exercises RefreshKeep inside the 200-draw slow window.
        let out = run_nuts_chain_core(&mut eval, dim, 0, 350, 200, 2026_0604, &cfg, &[])
            .expect("smooth FisherGeometricMean NUTS must succeed");
        assert_eq!(out.n_divergent, 0);
        assert!(out.final_step_size.is_finite() && out.final_step_size > 0.05);

        // Verify adapted diagonal inverse mass closely tracks 1 / prec.
        for (j, (&p, &inv_m)) in prec.iter().zip(out.inv_mass_diag.iter()).enumerate() {
            let true_var = 1.0 / p;
            let ratio = inv_m / true_var;
            assert!(
                (0.4..=2.5).contains(&ratio),
                "coord {j}: inv_mass={inv_m} vs true_var={true_var} (ratio={ratio})",
            );
        }
    }

    /// Standard `d`-dimensional multivariate Cauchy (`nu = 1`, infinite variance):
    /// `log p(theta) = -((d + 1) / 2) * log(1 + ||theta||_2^2)`.
    struct MultivariateCauchy {
        dim: usize,
    }

    impl DensityEvaluator for MultivariateCauchy {
        fn dim(&self) -> usize {
            self.dim
        }

        #[allow(clippy::cast_precision_loss)]
        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let r2: f64 = theta.iter().map(|&x| x * x).sum();
            let lp = -0.5 * ((self.dim + 1) as f64) * r2.ln_1p();
            Ok(EvalOutcome::Finite(lp))
        }
    }

    impl GradEvaluator for MultivariateCauchy {
        #[allow(clippy::cast_precision_loss)]
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let r2: f64 = theta.iter().map(|&x| x * x).sum();
            let coeff = ((self.dim + 1) as f64) / (1.0 + r2);
            for (g, &x) in grad_out.iter_mut().zip(theta.iter()) {
                *g = -coeff * x;
            }
            let lp = -0.5 * ((self.dim + 1) as f64) * r2.ln_1p();
            Ok(EvalOutcome::Finite(lp))
        }
    }

    #[test]
    fn low_rank_diag_metric_whiten_inverse_and_adjoint_exact() {
        let dim = 20;
        let mut rng = Substream::new(2026_0701, PhaseDomain::Pilot, 0, 0);
        let raw_basis: Vec<Vec<f64>> = (0..5)
            .map(|_| (0..dim).map(|_| rng.normal_f64()).collect())
            .collect();
        let deltas = vec![14.0, -0.85, 6.2, -0.55, 2.7];
        let diag: Vec<f64> = (0..i32::try_from(dim).unwrap())
            .map(|i| 0.2 * (1.28_f64).powi(i))
            .collect();
        let metric = LowRankDiagMetric::from_parts(&diag, raw_basis, &deltas);
        assert!(!metric.is_diagonal());
        assert_eq!(metric.rank(), 5);

        // Verify from_diag_scales and diagonal fast path.
        let scales: Vec<f64> = diag.iter().map(|&d| d.sqrt()).collect();
        let diag_metric = LowRankDiagMetric::from_diag_scales(&scales);
        assert!(diag_metric.is_diagonal());
        for (&d, &im) in diag.iter().zip(diag_metric.inv_mass_diag.iter()) {
            assert!((d - im).abs() < 1e-12);
        }

        // Exact log_det_inv_mass = sum ln(D_j) + sum ln(lambda_m).
        let expected_log_det: f64 = diag.iter().map(|&d| d.ln()).sum::<f64>()
            + metric
                .eig_delta
                .iter()
                .map(|&d| (1.0 + d).ln())
                .sum::<f64>();
        assert!((metric.log_det_inv_mass() - expected_log_det).abs() < 1e-12);

        // Exact inverse: S_lr * S_lr^{-1} = I and S_lr^{-1} * S_lr = I to < 1e-12.
        let mut tmp = vec![0.0; dim];
        let mut back = vec![0.0; dim];
        for _ in 0..16 {
            let x: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
            let g: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();

            metric.apply_whiten_forward(&x, &mut tmp);
            metric.apply_sqrt_mass_transpose(&tmp, &mut back);
            let fwd_inv_err = x
                .iter()
                .zip(back.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                fwd_inv_err < 1e-12,
                "S_lr^{{-1}} S_lr x != x: max err = {fwd_inv_err:e}"
            );

            metric.apply_sqrt_mass_transpose(&x, &mut tmp);
            metric.apply_whiten_forward(&tmp, &mut back);
            let inv_fwd_err = x
                .iter()
                .zip(back.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                inv_fwd_err < 1e-12,
                "S_lr S_lr^{{-1}} x != x: max err = {inv_fwd_err:e}"
            );

            // Exact adjoint: <S_lr x, g> == <x, S_lr^T g> to < 1e-12.
            metric.apply_whiten_forward(&x, &mut tmp);
            metric.apply_whiten_force(&g, &mut back);
            let lhs = dot_slice(&tmp, &g);
            let rhs = dot_slice(&x, &back);
            assert!(
                (lhs - rhs).abs() < 1e-12,
                "adjoint mismatch: <S_lr x, g> = {lhs}, <x, S_lr^T g> = {rhs}"
            );

            // Diagonal fast path inverse & adjoint.
            diag_metric.apply_whiten_forward(&x, &mut tmp);
            diag_metric.apply_sqrt_mass_transpose(&tmp, &mut back);
            let diag_inv_err = x
                .iter()
                .zip(back.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(diag_inv_err < 1e-12);
            diag_metric.apply_whiten_force(&g, &mut back);
            assert!((dot_slice(&tmp, &g) - dot_slice(&x, &back)).abs() < 1e-12);
        }
    }

    #[test]
    fn mad_huber_warmup_robustness_on_10d_multivariate_cauchy() {
        let dim = 10;
        let mut rng = Substream::new(2026_0702, PhaseDomain::Pilot, 0, 0);
        let mut eval = MultivariateCauchy { dim };

        // 1. Direct stress test on PairedMetricAdapter & LowRankDiagMetric::fit_from_history
        //    with exact iid 10D multivariate Cauchy samples plus extreme synthetic tail spikes.
        let mut adapter = PairedMetricAdapter::new(dim);
        for t in 0..128 {
            let u = rng.normal_f64().abs().max(1e-6); // |N(0,1)| -> Z / |N(0,1)| is exact Cauchy
            let mut q: Vec<f64> = (0..dim).map(|_| rng.normal_f64() / u).collect();
            if t == 17 {
                q[0] = 1.0e6; // Extreme Cauchy excursion
            }
            if t == 53 {
                q[3] = -5.0e5;
            }
            let mut g = vec![0.0; dim];
            eval.log_density_grad(&q, &mut g).unwrap();
            if t == 41 {
                g[5] = 1.0e7; // Extreme horseshoe/funnel gradient spike
            }
            adapter.push(&q, &g, false);
        }

        let mut inv_mass = vec![1.0; dim];
        adapter.write_fisher_inv_mass(&mut inv_mass);
        let min_im = inv_mass.iter().copied().fold(f64::INFINITY, f64::min);
        let max_im = inv_mass.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            inv_mass
                .iter()
                .all(|&v| v.is_finite() && v > 0.05 && v < 100.0),
            "Cauchy inv_mass must stay finite, bounded, and well below 1e3 clamp: {inv_mass:?}"
        );
        assert!(
            max_im / min_im < 20.0,
            "Cauchy inv_mass must stay well-conditioned (ratio = {}): {inv_mass:?}",
            max_im / min_im
        );

        let fitted =
            LowRankDiagMetric::fit_from_history(adapter.pos_hist(), adapter.grad_hist(), &inv_mass);
        assert!(
            fitted
                .inv_mass_diag
                .iter()
                .all(|&v| v.is_finite() && v < 100.0),
            "fitted Cauchy inv_mass_diag exploded: {:?}",
            fitted.inv_mass_diag
        );

        // 2. End-to-end LowRankFisher NUTS warmup on 10D multivariate Cauchy.
        let cfg = NutsConfig {
            metric_adaptation: MetricAdaptation::LowRankFisher,
            ..NutsConfig::default()
        };
        let out = run_nuts_chain_core(&mut eval, dim, 0, 300, 100, 2026_0703, &cfg, &[])
            .expect("LowRankFisher NUTS on 10D Cauchy must succeed");
        let min_end = out
            .inv_mass_diag
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let max_end = out.inv_mass_diag.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            out.inv_mass_diag
                .iter()
                .all(|&v| v.is_finite() && v > 0.05 && v < 250.0),
            "end-to-end 10D Cauchy inv_mass must not slam into 1e3 clamp: {:?}",
            out.inv_mass_diag
        );
        assert!(
            max_end / min_end < 25.0,
            "end-to-end 10D Cauchy inv_mass poorly conditioned (ratio = {}): {:?}",
            max_end / min_end,
            out.inv_mass_diag
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn pretrained_metric_nuts_retunes_and_samples_accurately() {
        let dim = 12;
        let rho = 0.90;
        let mut eval = EquicorrelatedGaussian::new(dim, rho);
        // Exact covariance of equicorrelated Gaussian: (1 - rho) I + rho 1 1^T
        // = (1 - rho) (I + (d * rho / (1 - rho)) u u^T) with u = 1 / sqrt(d).
        let base_var = 1.0 - rho;
        let lam_spike = 1.0 + (dim as f64) * rho / base_var; // clamped to LOW_RANK_EIG_MAX=20.0
        let ones_unit = vec![1.0 / (dim as f64).sqrt(); dim];
        let pretrained = LowRankDiagMetric::from_parts(
            &vec![base_var; dim],
            vec![ones_unit],
            &[lam_spike - 1.0],
        );
        let initial_theta = vec![0.25; dim];
        let cfg = NutsConfig {
            enable_walnuts_microstep: true,
            ..NutsConfig::default()
        };

        let mut warmup_steps = 0_usize;
        let mut draw_steps = 0_usize;
        let out = run_nuts_chain_with_pretrained_metric(
            &mut eval,
            &initial_theta,
            pretrained,
            0.5,
            35,
            400,
            &cfg,
            2026_0704,
            0,
            |is_draw, _div| {
                if is_draw {
                    draw_steps += 1;
                } else {
                    warmup_steps += 1;
                }
            },
        )
        .expect("pretrained NUTS chain must succeed");

        assert_eq!(warmup_steps, 35);
        assert_eq!(draw_steps, 400);
        assert_eq!(out.draws.len(), 400 * dim);
        assert_eq!(out.energies.len(), 400);
        assert_eq!(out.n_divergent, 0);
        assert!(out.final_step_size.is_finite() && out.final_step_size > 0.05);

        let mean0: f64 = (0..400).map(|t| out.draws[t * dim]).sum::<f64>() / 400.0;
        assert!(mean0.abs() < 0.35, "coord 0 mean too far from 0: {mean0}");
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn tiled_low_rank_301d_and_all_finite_edge_cases() {
        // Verify branchless SIMD all_finite across all IEEE-754 edge cases & remainders.
        assert!(all_finite(&[]));
        assert!(all_finite(&[
            0.0,
            -0.0,
            f64::MAX,
            f64::MIN,
            f64::MIN_POSITIVE,
            1e-320
        ]));
        for &bad in &[f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for len in 1..=11 {
                for pos in 0..len {
                    let mut v = vec![1.0_f64; len];
                    v[pos] = bad;
                    assert!(!all_finite(&v), "len={len} pos={pos} bad={bad}");
                }
            }
        }

        // Prime dim > LR_TILE (256) exercises both multi-tile loops and non-multiple-of-4/8 tails.
        let dim = 301_usize;
        let mut rng = Substream::new(2026_0709, PhaseDomain::Pilot, 0, 0);
        let diag: Vec<f64> = (0..dim).map(|i| 0.25 + ((i % 19) as f64) * 0.15).collect();
        let raw_basis: Vec<Vec<f64>> = (0..6)
            .map(|_| (0..dim).map(|_| rng.normal_f64()).collect())
            .collect();
        let deltas = [9.0, -0.75, 4.2, -0.5, 2.1, -0.35];
        let metric = LowRankDiagMetric::from_parts(&diag, raw_basis, &deltas);
        assert_eq!(metric.rank(), 6);

        let x: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let u: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let g: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();

        // Exact inverse S_lr^{-1} S_lr x == x and adjoint <S_lr x, g> == <x, S_lr^T g>.
        let mut tmp = vec![0.0; dim];
        let mut back = vec![0.0; dim];
        metric.apply_whiten_forward(&x, &mut tmp);
        metric.apply_sqrt_mass_transpose(&tmp, &mut back);
        let inv_err = x
            .iter()
            .zip(&back)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(inv_err < 1e-12, "301D S_lr inverse err={inv_err:e}");

        metric.apply_whiten_force(&g, &mut back);
        assert!((dot_slice(&tmp, &g) - dot_slice(&x, &back)).abs() < 1e-11);

        // Fused init_drift_and_whiten_forward and drift_and_whiten_forward match unfused reference.
        let drift = 0.37;
        let mut x_fused = vec![0.0; dim];
        let mut th_fused = vec![0.0; dim];
        assert!(metric.init_drift_and_whiten_forward(&x, &u, drift, &mut x_fused, &mut th_fused));
        let x_ref: Vec<f64> = x.iter().zip(&u).map(|(&xi, &ui)| xi + drift * ui).collect();
        let mut th_ref = vec![0.0; dim];
        metric.apply_whiten_forward(&x_ref, &mut th_ref);
        let th_err = th_fused
            .iter()
            .zip(&th_ref)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(th_err < 1e-12, "301D init_drift_and_whiten err={th_err:e}");

        // Fused whiten_force_with_stats matches apply_whiten_force + norm_sq + dot.
        let mut f_fused = vec![0.0; dim];
        let (ok, f_sq, d_fu) = metric.whiten_force_with_stats(&g, &u, &mut f_fused);
        assert!(ok);
        let f_err = f_fused
            .iter()
            .zip(&back)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(f_err < 1e-12, "301D whiten_force_with_stats err={f_err:e}");
        assert!((f_sq - norm_sq_slice(&back)).abs() < 1e-10);
        assert!((d_fu - dot_slice(&back, &u)).abs() < 1e-10);

        // Exact kinetic energy K(M^{1/2} z) == 0.5 * ||z||^2 and M^{1/2} (M^{1/2})^T M^{-1} x == x.
        metric.apply_sqrt_mass(&x, &mut tmp);
        assert!((metric.kinetic_energy(&tmp) - 0.5 * norm_sq_slice(&x)).abs() < 1e-11);
        metric.apply_inv_mass(&tmp, &mut back);
        metric.apply_sqrt_mass_transpose(&back, &mut tmp);
        let m_err = x
            .iter()
            .zip(&tmp)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(m_err < 1e-12, "301D M^-1 identity err={m_err:e}");

        // no_u_turn agrees with explicit (qp - qm) . (M^{-1} p).
        let qm: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let qp: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let pm: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let pp: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let dq: Vec<f64> = qp.iter().zip(&qm).map(|(&a, &b)| a - b).collect();
        metric.apply_inv_mass(&pm, &mut tmp);
        let ref_m = dot_slice(&dq, &tmp);
        metric.apply_inv_mass(&pp, &mut back);
        let ref_p = dot_slice(&dq, &back);
        assert_eq!(
            no_u_turn(&qm, &qp, &pm, &pp, &metric),
            ref_m >= 0.0 && ref_p >= 0.0
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn walnuts_signed_step_involution_and_fallback() {
        // Verify exact involution for BOTH h > 0 and h < 0, including k = 0, 1 <= k < k_max,
        // and k = k_max fallback (err_k > delta_h_tol).
        let mut eval = DiagGaussian {
            prec: vec![1.0, 4.0, 0.25],
        };
        let inv_mass = vec![1.0; 3];
        let mut rng = Substream::new(2026_0801, PhaseDomain::Pilot, 0, 0);

        for &(delta_h, k_max) in &[(0.5, 4_u8), (1e-5, 2_u8)] {
            let cfg = NutsConfig {
                enable_walnuts_microstep: true,
                walnuts_delta_h: delta_h,
                walnuts_max_halvings: k_max,
                ..NutsConfig::default()
            };
            let mut saw_fallback_or_micro = false;
            for _ in 0..80 {
                let q: Vec<f64> = (0..3).map(|_| rng.normal_f64() * 2.0).collect();
                let p: Vec<f64> = (0..3).map(|_| rng.normal_f64() * 2.0).collect();
                let sign = if rng.uniform_f64() < 0.5 { -1.0 } else { 1.0 };
                let h = sign * (0.4 + 0.8 * rng.uniform_f64());

                if let WalnutsProbeOutcome::Accepted {
                    theta: q1,
                    p: p1,
                    halvings: k_fwd,
                    ..
                } = walnuts_step_probe(&mut eval, &q, &p, &inv_mass, h, &cfg).expect("fwd")
                {
                    if k_fwd >= 1 {
                        saw_fallback_or_micro = true;
                    }
                    // Verify Psi_{-h}(Psi_h(z)) == z (same momentum orientation, negated h).
                    match walnuts_step_probe(&mut eval, &q1, &p1, &inv_mass, -h, &cfg)
                        .expect("rev_neg_h")
                    {
                        WalnutsProbeOutcome::Accepted {
                            theta: q2,
                            p: p2,
                            halvings: k_rev,
                            ..
                        } => {
                            assert_eq!(k_rev, k_fwd);
                            for i in 0..3 {
                                assert!((q2[i] - q[i]).abs() < 1e-10);
                                assert!((p2[i] - p[i]).abs() < 1e-10);
                            }
                        }
                        other => panic!(
                            "Psi_{{-h}}(Psi_h(z)) must accept when Psi_h(z) accepted, got {other:?}"
                        ),
                    }
                    // Verify (R o Psi_h o R)(Psi_h(z)) == z (negated momentum, same h).
                    let p1_neg: Vec<f64> = p1.iter().map(|&v| -v).collect();
                    match walnuts_step_probe(&mut eval, &q1, &p1_neg, &inv_mass, h, &cfg)
                        .expect("rev_flip_p")
                    {
                        WalnutsProbeOutcome::Accepted {
                            theta: q2,
                            p: p2,
                            halvings: k_rev,
                            ..
                        } => {
                            assert_eq!(k_rev, k_fwd);
                            for i in 0..3 {
                                assert!((q2[i] - q[i]).abs() < 1e-10);
                                assert!((p2[i] + p[i]).abs() < 1e-10);
                            }
                        }
                        other => panic!(
                            "Psi_h(R(Psi_h(z))) must accept when Psi_h(z) accepted, got {other:?}"
                        ),
                    }
                }
            }
            assert!(saw_fallback_or_micro);
        }
    }

    #[test]
    fn symmetric_divergence_guard_rejects_both_signs() {
        // 1D standard Gaussian with eps = 1.5 at (q0 = 10, p0 = 0):
        // Forward step drops Hamiltonian energy by -27.6855 < -5.0, and the reversed step
        // raises Hamiltonian energy by +27.6855 > +5.0. Both directions MUST be flagged
        // divergent symmetrically!
        let mut g1d = DiagGaussian { prec: vec![1.0] };
        let metric = LowRankDiagMetric::diagonal(&[1.0]);
        let cfg_sym = NutsConfig {
            max_tree_depth: 1,
            max_delta_h: 5.0,
            enable_walnuts_microstep: false,
            ..NutsConfig::default()
        };
        let mut p_half = [0.0];
        let mut vel = [0.0];
        let mut q1 = [0.0];
        let mut g1 = [0.0];
        let mut p1 = [0.0];
        let lp0 = -50.0_f64;
        let h0 = 50.0_f64;
        let lp1 = leapfrog_step_in_place(
            &mut g1d,
            &[10.0],
            &[0.0],
            &[-10.0],
            &metric,
            1.5,
            &mut p_half,
            &mut vel,
            &mut q1,
            &mut g1,
            &mut p1,
        )
        .unwrap()
        .unwrap();
        let h1 = -lp1 + metric.kinetic_energy(&p1);
        assert!(
            h1 - h0 < -5.0,
            "expected negative energy jump < -5.0, got {}",
            h1 - h0
        );

        let mut ws = NutsWorkspace::new(1, 1);
        let mut rng_bt = Substream::new(2026_0802, PhaseDomain::Production, 0, 0);

        // Direction 1: negative delta_h < -max_delta_h must be rejected as divergent.
        ws.start_theta[0] = 10.0;
        ws.start_p[0] = 0.0;
        ws.start_grad[0] = -10.0;
        ws.start_lp = lp0;
        ws.start_h = h0;
        build_tree(
            &mut g1d,
            &metric,
            1.0,
            0,
            1.5,
            h0,
            &cfg_sym,
            &mut rng_bt,
            &mut ws,
        )
        .unwrap();
        assert!(
            ws.cur_sub.divergent && !ws.cur_sub.valid,
            "symmetric divergence guard must reject negative delta_h = {}",
            h1 - h0
        );

        // Direction 2: reversed positive delta_h > +max_delta_h must also be rejected as divergent.
        ws.start_theta.copy_from_slice(&q1);
        ws.start_p.copy_from_slice(&p1);
        ws.start_grad.copy_from_slice(&g1);
        ws.start_lp = lp1;
        ws.start_h = h1;
        build_tree(
            &mut g1d,
            &metric,
            -1.0,
            0,
            1.5,
            h1,
            &cfg_sym,
            &mut rng_bt,
            &mut ws,
        )
        .unwrap();
        assert!(
            ws.cur_sub.divergent && !ws.cur_sub.valid,
            "symmetric divergence guard must reject positive delta_h = {}",
            h0 - h1
        );
    }

    #[test]
    fn early_warmup_schedule_and_depth_cap_invariants() {
        for &n_warmup in &[100_usize, 200, 250, 300, 350, 500, 1000] {
            let (slow_start, slow_end, early_depth_end, actions) =
                build_warmup_schedule(n_warmup, true);
            assert_eq!(actions.len(), n_warmup);
            assert!(
                (10..=25).contains(&slow_start),
                "n_warmup={n_warmup}: slow_start={slow_start} must be in 10..=25"
            );
            assert_eq!(
                early_depth_end,
                (slow_start + 25).min(slow_end),
                "n_warmup={n_warmup}: early_depth_end mismatch"
            );
            let term_fast = n_warmup - slow_end;
            assert!(
                (20..=50).contains(&term_fast),
                "n_warmup={n_warmup}: term_fast={term_fast} must be in 20..=50"
            );
            // First diagonal update must occur at slow_start + 15 (<= 40).
            let first_update = actions
                .iter()
                .position(|&a| a != SlowWindowAction::None)
                .expect("must have at least one update");
            assert!(
                first_update < slow_start + 16,
                "n_warmup={n_warmup}: first update at step {first_update} too late (slow_start={slow_start})"
            );
            // Final slow window (between last reset before slow_end and slow_end) must be >= 38% of n_warmup.
            let prev_reset = (slow_start..slow_end - 1)
                .rev()
                .find(|&i| {
                    matches!(
                        actions[i],
                        SlowWindowAction::DiagInstallAndReset | SlowWindowAction::InstallAndReset
                    )
                })
                .map_or(slow_start, |i| i + 1);
            let final_win_len = slow_end - prev_reset;
            assert!(
                final_win_len * 100 >= n_warmup * 38,
                "n_warmup={n_warmup}: final slow window {final_win_len} is < 38% of n_warmup"
            );
            assert_eq!(actions[slow_end - 1], SlowWindowAction::InstallAndReset);
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn low_rank_fit_rejects_1006d_non_gaussian_diagonal_and_recovers_500d_equicorr() {
        let mut rng = Substream::new(2026_0803, PhaseDomain::Pilot, 0, 0);

        // 1. 1,006-D diagonally-dominated non-Gaussian target (independent skewed logistic/IRT-like
        //    coordinates: log p(q_j) = -0.5 * q_j^2 / s_j^2 - 0.5 * ln(1 + exp(-q_j / s_j))) with
        //    n = 120 << d = 1006: LowRankDiagMetric::fit_from_history must return rank == 0!
        let dim_lsat = 1006_usize;
        let scales: Vec<f64> = (0..dim_lsat)
            .map(|j| 0.3 + 2.0 * (((j * 37) % 100) as f64 / 100.0))
            .collect();
        let inv_diag: Vec<f64> = scales.iter().map(|&s| s * s).collect();
        let n_hist = 120_usize;
        let mut pos_lsat = Vec::with_capacity(n_hist);
        let mut grad_lsat = Vec::with_capacity(n_hist);
        for _ in 0..n_hist {
            let mut pos_row = Vec::with_capacity(dim_lsat);
            let mut grad_row = Vec::with_capacity(dim_lsat);
            for &scale in &scales {
                // Slightly skewed non-Gaussian marginal draw around scale * N(0, 1).
                let std_norm = rng.normal_f64();
                let val = scale * (std_norm + 0.08 * (std_norm * std_norm - 1.0));
                let unit = val / scale;
                let sig = 1.0 / (1.0 + unit.exp());
                let gx = -(val / (scale * scale)) + 0.5 * sig / scale;
                pos_row.push(val);
                grad_row.push(gx);
            }
            pos_lsat.push(pos_row);
            grad_lsat.push(grad_row);
        }
        let fitted_lsat = LowRankDiagMetric::fit_from_history(&pos_lsat, &grad_lsat, &inv_diag);
        assert_eq!(
            fitted_lsat.rank(),
            0,
            "1,006-D diagonally-dominated non-Gaussian target must yield rank 0, got {}",
            fitted_lsat.rank()
        );

        // 2. 500-D equicorrelated Gaussian (rho = 0.95) with n = 120 < d: must recover exact rank 1!
        let dim_eq = 500_usize;
        let rho = 0.95_f64;
        let sqrt_rho = rho.sqrt();
        let sqrt_1m_rho = (1.0 - rho).sqrt();
        let mut eval_eq = EquicorrelatedGaussian::new(dim_eq, rho);
        let mut pos_eq = Vec::with_capacity(120);
        let mut grad_eq = Vec::with_capacity(120);
        for _ in 0..120 {
            let shared = rng.normal_f64();
            let q: Vec<f64> = (0..dim_eq)
                .map(|_| sqrt_rho * shared + sqrt_1m_rho * rng.normal_f64())
                .collect();
            let mut g = vec![0.0; dim_eq];
            eval_eq.log_density_grad(&q, &mut g).unwrap();
            pos_eq.push(q);
            grad_eq.push(g);
        }
        let fitted_eq =
            LowRankDiagMetric::fit_from_history(&pos_eq, &grad_eq, &vec![0.225; dim_eq]);
        assert_eq!(
            fitted_eq.rank(),
            1,
            "500-D equicorrelated Gaussian must recover exact rank 1, got {}",
            fitted_eq.rank()
        );
        let inv_sqrt_d = 1.0 / (dim_eq as f64).sqrt();
        let align = fitted_eq.basis[0]
            .iter()
            .map(|&v| v * inv_sqrt_d)
            .sum::<f64>()
            .abs();
        assert!(
            align > 0.99,
            "500-D equicorr recovered direction alignment = {align}, expected > 0.99"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn early_warmup_depth_cap_accelerates_ill_conditioned_diagonal_target() {
        /// Counting wrapper around an ill-conditioned diagonal Gaussian (`cond = 1e6`).
        struct CountingDiagGaussian {
            prec: Vec<f64>,
            eval_count: usize,
        }
        impl DensityEvaluator for CountingDiagGaussian {
            fn dim(&self) -> usize {
                self.prec.len()
            }
            fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
                let lp: f64 = theta
                    .iter()
                    .zip(&self.prec)
                    .map(|(&x, &p)| -0.5 * p * x * x)
                    .sum();
                Ok(EvalOutcome::Finite(lp))
            }
        }
        impl GradEvaluator for CountingDiagGaussian {
            fn log_density_grad(
                &mut self,
                theta: &[f64],
                grad_out: &mut [f64],
            ) -> Result<EvalOutcome<f64>, OracleError> {
                self.eval_count += 1;
                let mut lp = 0.0;
                for (i, (&x, &p)) in theta.iter().zip(&self.prec).enumerate() {
                    lp -= 0.5 * p * x * x;
                    grad_out[i] = -p * x;
                }
                Ok(EvalOutcome::Finite(lp))
            }
        }

        // 128-D diagonal Gaussian spanning 4 orders of magnitude in variance (1e-2 .. 1e2).
        let dim = 128_usize;
        let prec: Vec<f64> = (0..dim)
            .map(|j| {
                let frac = (j as f64) / ((dim - 1) as f64);
                10.0_f64.powf(-2.0 + 4.0 * frac)
            })
            .collect();
        let cfg = NutsConfig {
            metric_adaptation: MetricAdaptation::LowRankFisher,
            ..NutsConfig::default()
        };
        let mut eval = CountingDiagGaussian {
            prec: prec.clone(),
            eval_count: 0,
        };
        let out = run_nuts_chain_core(&mut eval, dim, 0, 300, 200, 2026_0804, &cfg, &[])
            .expect("ill-conditioned 128D LowRankFisher NUTS must succeed");
        assert_eq!(out.n_divergent, 0);
        // Without early depth cap & early diagonal Fisher, 70+ un-preconditioned draws at
        // cond = 1e4 burn > 30,000+ gradient evals; with early depth cap + early diagonal
        // Fisher, total evals (300 warmup + 200 draws) stay well below 15,000.
        assert!(
            eval.eval_count < 15_000,
            "expected < 15,000 total gradient evals on 128D ill-conditioned diagonal target, got {}",
            eval.eval_count
        );
        // Verify adapted diagonal scales accurately track 1 / prec across 4 orders of magnitude.
        let mut max_log_err = 0.0_f64;
        for (&p, &im) in prec.iter().zip(&out.inv_mass_diag) {
            let log_err = (im * p).ln().abs();
            if log_err > max_log_err {
                max_log_err = log_err;
            }
        }
        assert!(
            max_log_err < 1.2,
            "diagonal inverse mass log-error too large: {max_log_err:.3}"
        );
    }
}
