//! Multinomial No-U-Turn Sampler (NUTS) with dual-averaging step-size adaptation,
//! Welford diagonal mass-matrix adaptation, and `Philox-4x32-10` substreams.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use std::sync::Arc;

#[cfg(test)]
use faer::Side;
use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::evd::{
    ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd, self_adjoint_evd_scratch,
};
use faer::linalg::matmul::triangular::{self as tri_matmul, BlockStructure};
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::{Auto, Mat, MatMut, MatRef, Par, Spec};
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
use numenomics_core::simd;
use numenomics_core::special::log_add_exp;
use numenomics_core::stats;
use numenomics_diag::DiagnosticWorkspace;
#[cfg(test)]
use numenomics_diag::ess::bulk_tail_ess;
#[cfg(test)]
use numenomics_diag::rhat::rank_split_rhat;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::make_provenance;

/// Diagonal or diagonal-plus-low-rank mass-matrix adaptation estimator used during NUTS warmup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MetricAdaptation {
    /// Classic Stan Welford position-variance estimator.
    #[default]
    WelfordPosition,
    /// Expanding-window geometric mean of position variance and inverse score variance
    /// (`nutpie` / Fisher adaptation), regularized in log-space.
    FisherGeometricMean,
    /// Expanding-window Fisher diagonal adaptation augmented with an `O(k d)` (`k <= 16`)
    /// low-rank whitened subspace metric ([`LowRankDiagMetric`]).
    LowRankFisher,
    /// Expanding-window Fisher diagonal adaptation augmented with disjoint Fisher-coherent
    /// small SPD blocks (`b <= 12`) plus up to `k <= 8` global low-rank whitened directions
    /// (`BdLr` metric inside [`LowRankDiagMetric`]).
    BlockDiagLowRankFisher,
}

/// Symplectic integrator splitting used per NUTS macro-step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SymplecticIntegrator {
    /// Classic 1-stage velocity-Verlet / leapfrog splitting (1 gradient eval per macro-step).
    #[default]
    Leapfrog,
    /// 2-stage Blanes–Casas–Sanz-Serna / Omelyan–Mryglod–Folk minimum-norm symmetric
    /// splitting (`lambda = 0.1931833275037836`, 2 gradient evals per macro-step).
    OmelyanMn2,
}

fn default_walnuts_randomized() -> bool {
    true
}

fn default_walnuts_delta_h() -> f64 {
    0.5
}

fn default_walnuts_max_halvings() -> u8 {
    4
}

/// Configuration parameters for Multinomial NUTS.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)] // Preserve the independent serialized adaptation and WALNUTS switches.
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
    /// Enable WALNUTS within-orbit dyadic micro-stepping (default `false`).
    #[serde(default)]
    pub enable_walnuts_microstep: bool,
    /// Sample dyadic levels and correct their path probabilities. Set to false for
    /// the hard threshold and deterministic backward coarsening check.
    #[serde(default = "default_walnuts_randomized")]
    pub walnuts_randomized: bool,
    /// Local Hamiltonian energy-error tolerance for WALNUTS micro-stepping (default `0.5`).
    #[serde(default = "default_walnuts_delta_h")]
    pub walnuts_delta_h: f64,
    /// Maximum dyadic halvings `k_max` (`2^k` micro-steps) for WALNUTS (default `4`).
    #[serde(default = "default_walnuts_max_halvings")]
    pub walnuts_max_halvings: u8,
    /// Symplectic integrator splitting used per NUTS macro-step (default `Leapfrog`).
    #[serde(default)]
    pub integrator: SymplecticIntegrator,
    /// Keep WALNUTS micro-stepping active in production even when late warmup observed zero
    /// divergences (default `false`).
    ///
    /// With the default `false`, production auto-disables WALNUTS after a divergence-free late
    /// warmup window. That heuristic is unsafe on funnels: a chain that adapted in the wide
    /// mouth sees no divergences, switches WALNUTS off, and then enters the neck in production
    /// with a step size the neck cannot support. Set `true` to keep the micro-stepper on.
    #[serde(default)]
    pub walnuts_always_in_production: bool,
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
            walnuts_randomized: default_walnuts_randomized(),
            walnuts_delta_h: default_walnuts_delta_h(),
            walnuts_max_halvings: default_walnuts_max_halvings(),
            integrator: SymplecticIntegrator::Leapfrog,
            walnuts_always_in_production: false,
        }
    }
}

impl NutsConfig {
    /// Configuration used for production draws after `n_warmup` warmup steps that observed
    /// `late_warmup_divergences` late-window divergences.
    ///
    /// WALNUTS stays enabled iff `enable_walnuts_microstep && (walnuts_always_in_production
    /// || late_warmup_divergences > 0 || n_warmup == 0)`. When WALNUTS micro-stepping is active
    /// (`enable_walnuts_microstep && walnuts_max_halvings > 0`), the micro-stepper executes
    /// 1-stage Leapfrog steps, so `integrator` reverts cleanly to [`SymplecticIntegrator::Leapfrog`]
    /// (and callers rescale step size by `0.5x` if warmup ran [`SymplecticIntegrator::OmelyanMn2`]).
    #[must_use]
    pub fn production_config(&self, n_warmup: usize, late_warmup_divergences: u64) -> Self {
        let keep_walnuts = self.enable_walnuts_microstep
            && (self.walnuts_always_in_production || late_warmup_divergences > 0 || n_warmup == 0);
        let integrator = if keep_walnuts && self.walnuts_max_halvings > 0 {
            SymplecticIntegrator::Leapfrog
        } else {
            self.integrator
        };
        Self {
            enable_walnuts_microstep: keep_walnuts,
            integrator,
            ..self.clone()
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
    /// Count of post-warmup transitions that hit `max_tree_depth` without U-turning.
    pub n_max_treedepth: u64,
    /// Post-warmup transitions stopped by deterministic backward coarsening.
    pub n_walnuts_reversibility_rejects: u64,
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
    fn merge_from(&mut self, other: &Self) {
        if other.n == 0 {
            return;
        }
        assert_eq!(self.mean.len(), other.mean.len());
        if self.n == 0 {
            self.n = other.n;
            self.mean.copy_from_slice(&other.mean);
            self.m2.copy_from_slice(&other.m2);
            return;
        }
        let na = self.n as f64;
        let nb = other.n as f64;
        let n_tot = na + nb;
        let w_other = nb / n_tot;
        let w_cross = (na * nb) / n_tot;
        for i in 0..self.mean.len() {
            let delta = other.mean[i] - self.mean[i];
            self.mean[i] += delta * w_other;
            self.m2[i] += other.m2[i] + delta * delta * w_cross;
        }
        self.n += other.n;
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
    lp_hist: Vec<f64>,
    lp_hist_synced: bool,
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
            lp_hist: Vec::new(),
            lp_hist_synced: true,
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
        self.lp_hist_synced = true;
        self.hist_len = 0;
        self.hist_cursor = 0;
    }

    pub(crate) fn pos_hist(&self) -> &[Vec<f64>] {
        &self.pos_hist[..self.hist_len]
    }

    pub(crate) fn grad_hist(&self) -> &[Vec<f64>] {
        &self.grad_hist[..self.hist_len]
    }

    pub(crate) fn lp_hist(&self) -> &[f64] {
        if self.lp_hist_synced && self.lp_hist.len() >= self.hist_len {
            &self.lp_hist[..self.hist_len]
        } else {
            &[]
        }
    }

    /// Replace all samples by their images under `map`, a signed permutation of the coordinates.
    fn map_coordinates(&mut self, map: impl Fn(&[f64]) -> Vec<f64>) {
        for moments in [&mut self.pos, &mut self.score] {
            moments.mean = map(&moments.mean);
            // Sums of squares have no sign.
            moments.m2 = map(&moments.m2).iter().map(|v| v.abs()).collect();
        }
        self.last_pos = map(&self.last_pos);
        let positions = self.pos_hist[..self.hist_len].iter_mut();
        for x in positions.chain(&mut self.grad_hist[..self.hist_len]) {
            *x = map(x);
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.pos.n
    }

    pub(crate) fn has_enough_samples(&self) -> bool {
        self.n_distinct >= 10 && self.pos.n >= 10
    }

    /// Accumulate a paired `(z, grad)` sample strictly on non-divergent steps with all-finite
    /// position and gradient vectors (marks `lp_hist` unsynced until the next [`Self::reset`]).
    pub(crate) fn push(&mut self, z: &[f64], grad: &[f64], divergent: bool) {
        self.push_inner(z, grad, None, divergent);
    }

    /// Accumulate a paired `(z, grad, lp)` sample strictly on non-divergent steps with all-finite
    /// position, gradient, and log-density values.
    pub(crate) fn push_with_lp(&mut self, z: &[f64], grad: &[f64], lp: f64, divergent: bool) {
        if !lp.is_finite() {
            return;
        }
        self.push_inner(z, grad, Some(lp), divergent);
    }

    fn push_inner(&mut self, z: &[f64], grad: &[f64], lp: Option<f64>, divergent: bool) {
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
            if let Some(lp_val) = lp {
                if self.lp_hist_synced {
                    if self.hist_len < self.lp_hist.len() {
                        self.lp_hist[self.hist_len] = lp_val;
                    } else {
                        self.lp_hist.push(lp_val);
                    }
                }
            } else {
                self.lp_hist_synced = false;
            }
            self.hist_len += 1;
        } else {
            let idx = self.hist_cursor % LOW_RANK_MAX_HISTORY;
            self.pos_hist[idx].copy_from_slice(z);
            self.grad_hist[idx].copy_from_slice(grad);
            if let Some(lp_val) = lp {
                if self.lp_hist_synced && idx < self.lp_hist.len() {
                    self.lp_hist[idx] = lp_val;
                } else {
                    self.lp_hist_synced = false;
                }
            } else {
                self.lp_hist_synced = false;
            }
            self.hist_cursor = self.hist_cursor.wrapping_add(1);
        }
    }

    /// Update diagonal inverse mass matrix `M^{-1}` in-place via Fisher geometric mean
    /// (`sqrt(v_z / v_g)`), shrinking in log-space with weight `5 / (n + 5)` toward the incumbent
    /// `inv_mass[j]`, which is also retained on any failure.
    ///
    /// When `>= 16` samples are retained in the current window history, per-coordinate MAD/Huber
    /// winsorization (`median +/- 4.5 * 1.4826 * MAD`) protects against heavy-tail / funnel spikes.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn write_fisher_inv_mass(&self, inv_mass: &mut [f64]) {
        if !self.has_enough_samples() {
            return;
        }
        write_fisher_inv_mass_from_parts(
            &self.pos,
            &self.score,
            self.pos_hist(),
            self.grad_hist(),
            inv_mass,
        );
    }
}

/// Smallest and largest inverse mass kept by a diagonal metric. These only guard against
/// overflow: a tighter absolute bound would make adaptation depend on the units of a parameter
/// (a coefficient with posterior sd `1e-3` has variance `1e-6`).
const INV_MASS_MIN: f64 = 1e-18;
const INV_MASS_MAX: f64 = 1e18;

/// Fisher geometric mean `sqrt(v_z / v_g)` shrunk in log space toward `incumbent` with weight
/// `1 - w`. Rescaling a coordinate rescales `incumbent`, `v_z` and `1 / v_g` alike, so the
/// result rescales with them.
fn shrink_inv_mass(incumbent: f64, v_z: f64, v_g: f64, w: f64) -> f64 {
    let prior = if incumbent.is_finite() && incumbent > 0.0 {
        incumbent
    } else {
        1.0
    };
    let log_fit = 0.5 * (v_z.ln() - v_g.ln());
    (w * log_fit + (1.0 - w) * prior.ln())
        .exp()
        .clamp(INV_MASS_MIN, INV_MASS_MAX)
}

/// Shared Fisher geometric-mean diagonal inverse-mass estimator operating on Welford
/// accumulators plus retained paired `(pos_hist, grad_hist)` samples.
#[allow(clippy::cast_precision_loss)]
fn write_fisher_inv_mass_from_parts(
    pos: &WelfordDiag,
    score: &WelfordDiag,
    pos_hist: &[Vec<f64>],
    grad_hist: &[Vec<f64>],
    inv_mass: &mut [f64],
) {
    if pos.n < 2 {
        return;
    }
    let n_hist = pos_hist.len().min(grad_hist.len());
    let dim = inv_mass.len();

    let welford_n_f = pos.n as f64;
    let welford_denom = welford_n_f - 1.0;
    let w = welford_n_f / (welford_n_f + 5.0);

    if n_hist >= 16 {
        let pos_hist = &pos_hist[..n_hist];
        let grad_hist = &grad_hist[..n_hist];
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
                if let Some((lo, hi)) = robust_winsorize_bounds_with_leverage(&mut val_buf, 0.5) {
                    let mut mean = 0.0_f64;
                    for v in &mut val_buf {
                        *v = v.clamp(lo, hi);
                        mean += *v;
                    }
                    mean /= n_f;
                    let m2: f64 = val_buf.iter().map(|&v| (v - mean) * (v - mean)).sum();
                    m2 / (n_f - 1.0)
                } else {
                    pos.m2[j] / welford_denom
                }
            } else {
                pos.m2[j] / welford_denom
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
                if let Some((lo, hi)) = robust_winsorize_bounds_with_leverage(&mut val_buf, 0.99) {
                    let mut mean = 0.0_f64;
                    for v in &mut val_buf {
                        *v = v.clamp(lo, hi);
                        mean += *v;
                    }
                    mean /= n_f;
                    let m2: f64 = val_buf.iter().map(|&v| (v - mean) * (v - mean)).sum();
                    m2 / (n_f - 1.0)
                } else {
                    score.m2[j] / welford_denom
                }
            } else {
                score.m2[j] / welford_denom
            };

            if v_z.is_finite() && v_z > 0.0 && v_g.is_finite() && v_g > 0.0 {
                *slot = shrink_inv_mass(*slot, v_z, v_g, w);
            }
        }
        return;
    }

    for (j, slot) in inv_mass.iter_mut().enumerate() {
        let v_z = pos.m2[j] / welford_denom;
        let v_g = score.m2[j] / welford_denom;
        if v_z.is_finite() && v_z > 0.0 && v_g.is_finite() && v_g > 0.0 {
            *slot = shrink_inv_mass(*slot, v_z, v_g, w);
        }
    }
}

/// Schedule action at the end of a warmup step `step` (0-indexed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlowWindowAction {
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
const MAX_LOW_RANK_DIRECTIONS: usize = 48;

/// Cap on fitted low-rank directions during Fisher subspace adaptation.
const FIT_MAX_LOW_RANK_DIRECTIONS: usize = 16;

/// Lower eigenvalue clamp `lambda_min` for Fisher-coherent low-rank / block metric adjustments.
const LOW_RANK_EIG_MIN: f64 = 0.01;

/// Upper eigenvalue clamp `lambda_max` for Fisher-coherent low-rank / block metric adjustments.
const LOW_RANK_EIG_MAX: f64 = 100.0;

/// Maximum per-window history samples retained for `O(k d)` low-rank fitting.
const LOW_RANK_MAX_HISTORY: usize = 256;

/// L1-resident tile length (`256 * 8 B = 2 KiB`) used to fuse low-rank basis projections,
/// linear combinations, and diagonal scaling without re-streaming length-`d` vectors.
const LR_TILE: usize = 256;

/// Maximum coordinate block size `b` in a block-diagonal SPD metric factor (`BdLr`).
const MAX_SPD_BLOCK_SIZE: usize = 12;

/// Maximum parameter dimension `d` supported by [`DenseSpdFactor`].
pub const MAX_DENSE_SPD_DIM: usize = 200;

/// Cap on global low-rank residual directions in `BlockDiagLowRankFisher` (`BdLr`).
const BDLR_MAX_LOW_RANK_DIRECTIONS: usize = 8;

/// Full dense SPD factor (`2 <= d <= MAX_DENSE_SPD_DIM`) in diagonal-whitened coordinates.
///
/// Represents `A = L L^T` where:
/// - `chol_inv_mass` stores the row-major `d x d` lower-triangular Cholesky factor `L`
///   (`L_{ij} = 0` for `j > i`, `L_{ii} > 0`), and
/// - `chol_mass` stores the row-major `d x d` upper-triangular inverse transpose `R = L^{-T}`
///   (`R_{ij} = 0` for `j < i`) so `A^{-1} = R R^T`, `R^T = L^{-1}`, and all `O(d^2)`
///   triangular matvecs execute using stack buffers with zero heap allocations per step.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseSpdFactor {
    dim: usize,
    chol_inv_mass: Vec<f64>,
    chol_inv_mass_t: Vec<f64>,
    chol_mass: Vec<f64>,
}

impl DenseSpdFactor {
    /// Construct a [`DenseSpdFactor`] from dimension `dim` (`2 <= dim <= MAX_DENSE_SPD_DIM`)
    /// and a row-major `dim x dim` lower-triangular Cholesky factor `L` (`A = L L^T`),
    /// computing `chol_mass = L^{-T}`.
    ///
    /// Returns `None` if `dim` is out of range, `chol_inv_mass.len() != dim * dim`,
    /// or `L` is non-finite / singular.
    #[must_use]
    pub fn from_lower_cholesky(dim: usize, chol_inv_mass: &[f64]) -> Option<Self> {
        if !(2..=MAX_DENSE_SPD_DIM).contains(&dim) || chol_inv_mass.len() != dim * dim {
            return None;
        }
        if !all_finite(chol_inv_mass) {
            return None;
        }
        let mut l_clean = vec![0.0_f64; dim * dim];
        let mut l_trans = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            let diag = chol_inv_mass[i * dim + i];
            if !diag.is_finite() || diag <= 1e-12 {
                return None;
            }
            for j in 0..=i {
                let v = chol_inv_mass[i * dim + j];
                l_clean[i * dim + j] = v;
                l_trans[j * dim + i] = v;
            }
        }
        // Invert lower-triangular L -> L^{-1} via faer blocked triangular solve (Par::Seq).
        // `l_trans` is row-major L^T, i.e., column-major L with unit-stride columns.
        // Solving L * X = I into column-major `chol_mass` writes X[(i, j)] = (L^{-1})_{ij}
        // at `chol_mass[j * dim + i] = (L^{-T})_{ji}`, yielding row-major R = L^{-T} in place.
        let mut chol_mass = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            chol_mass[i * dim + i] = 1.0;
        }
        solve_lower_triangular_in_place(
            MatRef::from_column_major_slice(&l_trans, dim, dim),
            MatMut::from_column_major_slice_mut(&mut chol_mass, dim, dim),
            Par::Seq,
        );
        simd::vzeroupper();
        if !all_finite(&chol_mass) {
            return None;
        }
        Some(Self {
            dim,
            chol_inv_mass: l_clean,
            chol_inv_mass_t: l_trans,
            chol_mass,
        })
    }

    /// Factor dimension `d`.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Row-major `d x d` lower-triangular Cholesky factor `L` (`A = L L^T`).
    #[inline]
    #[must_use]
    pub fn chol_inv_mass(&self) -> &[f64] {
        &self.chol_inv_mass
    }

    /// Row-major `d x d` upper-triangular inverse-transpose factor `R = L^{-T}` (`A^{-1} = R R^T`).
    #[inline]
    #[must_use]
    pub fn chol_mass(&self) -> &[f64] {
        &self.chol_mass
    }

    /// Exact `ln det(A) = 2 * sum_i ln(L_{ii})`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn log_det_inv_mass(&self) -> f64 {
        let d = self.dim;
        let mut acc = 0.0_f64;
        for i in 0..d {
            acc += self.chol_inv_mass[i * d + i].ln();
        }
        2.0 * acc
    }

    /// In-place `v <- L * v` using a stack buffer and 4-row SIMD lower-triangular matvec.
    #[inline]
    fn apply_l_in_place(&self, v: &mut [f64]) {
        let d = self.dim;
        assert_eq!(v.len(), d);
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        x[..d].copy_from_slice(v);
        simd::lower_tri_matvec(&self.chol_inv_mass, d, &x[..d], v);
    }

    /// In-place `v <- L^T * v` using pre-transposed upper-triangular `L^T` and 4-row SIMD matvec.
    #[inline]
    fn apply_lt_in_place(&self, v: &mut [f64]) {
        let d = self.dim;
        assert_eq!(v.len(), d);
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        x[..d].copy_from_slice(v);
        simd::upper_tri_matvec(&self.chol_inv_mass_t, d, &x[..d], v);
    }

    /// In-place `v <- R * v = L^{-T} * v` using 4-row SIMD upper-triangular matvec.
    #[inline]
    fn apply_r_in_place(&self, v: &mut [f64]) {
        let d = self.dim;
        assert_eq!(v.len(), d);
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        x[..d].copy_from_slice(v);
        simd::upper_tri_matvec(&self.chol_mass, d, &x[..d], v);
    }

    /// In-place `v <- R^T * v = L^{-1} * v` using a stack buffer and unit-stride row-major axpy.
    #[inline]
    fn apply_rt_in_place(&self, v: &mut [f64]) {
        let d = self.dim;
        assert_eq!(v.len(), d);
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        x[..d].copy_from_slice(v);
        v.fill(0.0);
        for (j, &xj) in x[..d].iter().enumerate() {
            let row = j * d;
            axpy_slice(&mut v[j..d], xj, &self.chol_mass[row + j..row + d]);
        }
    }
}

/// Small dense SPD block factor (`2 <= b <= 12`) in diagonal-whitened coordinates.
///
/// Represents `M_block^{-1} = L L^T` on the disjoint coordinate subset `indices`, where:
/// - `chol_inv_mass` stores the row-major `b x b` lower-triangular Cholesky factor `L`
///   (`L_{ij} = 0` for `j > i`, `L_{ii} > 0`), and
/// - `chol_mass` stores the row-major `b x b` upper-triangular inverse transpose `R = L^{-T}`
///   (`R_{ij} = 0` for `j < i`) so `M_block = R R^T`, `R^T = L^{-1}`, and all `O(b^2)`
///   block matvecs (`L`, `L^T`, `L^{-T}`, `L^{-1}`) execute with zero heap allocations.
#[derive(Clone, Debug, PartialEq)]
pub struct SpdBlock {
    /// Distinct parameter indices belonging to this block (`2 <= len <= 12`).
    pub indices: Vec<usize>,
    /// Row-major `b x b` lower-triangular Cholesky factor `L` (`M_block^{-1} = L L^T`).
    pub chol_inv_mass: Vec<f64>,
    /// Row-major `b x b` upper-triangular factor `R = L^{-T}` (`M_block = R R^T`).
    pub chol_mass: Vec<f64>,
}

impl SpdBlock {
    /// Construct an [`SpdBlock`] from coordinate indices and a row-major `b x b`
    /// lower-triangular Cholesky factor `L` (`M_block^{-1} = L L^T`), automatically
    /// computing `chol_mass = L^{-T}`.
    ///
    /// Returns `None` if `indices.len()` is outside `2..=12`, `chol_inv_mass.len() != b * b`,
    /// or `L` is non-finite / singular.
    #[must_use]
    pub fn from_lower_cholesky(indices: Vec<usize>, chol_inv_mass: &[f64]) -> Option<Self> {
        let b = indices.len();
        if !(2..=MAX_SPD_BLOCK_SIZE).contains(&b) || chol_inv_mass.len() != b * b {
            return None;
        }
        if !all_finite(chol_inv_mass) {
            return None;
        }
        let mut l_clean = vec![0.0_f64; b * b];
        for i in 0..b {
            let diag = chol_inv_mass[i * b + i];
            if !diag.is_finite() || diag <= 1e-12 {
                return None;
            }
            for j in 0..=i {
                l_clean[i * b + j] = chol_inv_mass[i * b + j];
            }
        }
        // Invert lower-triangular L -> L^{-1}, then transpose to upper-triangular R = L^{-T}.
        let mut l_inv = vec![0.0_f64; b * b];
        for i in 0..b {
            let inv_d = l_clean[i * b + i].recip();
            l_inv[i * b + i] = inv_d;
            for j in 0..i {
                let mut sum = 0.0_f64;
                for k in j..i {
                    sum += l_clean[i * b + k] * l_inv[k * b + j];
                }
                l_inv[i * b + j] = -sum * inv_d;
            }
        }
        if !all_finite(&l_inv) {
            return None;
        }
        let mut chol_mass = vec![0.0_f64; b * b];
        for i in 0..b {
            for j in 0..=i {
                chol_mass[j * b + i] = l_inv[i * b + j];
            }
        }
        Some(Self {
            indices,
            chol_inv_mass: l_clean,
            chol_mass,
        })
    }

    /// Block dimension `b`.
    #[inline]
    #[must_use]
    pub fn block_dim(&self) -> usize {
        self.indices.len()
    }

    /// Exact `ln det(M_block^{-1}) = 2 * sum_i ln(L_{ii})`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn log_det_inv_mass(&self) -> f64 {
        let b = self.indices.len();
        let mut acc = 0.0_f64;
        for i in 0..b {
            acc += self.chol_inv_mass[i * b + i].ln();
        }
        2.0 * acc
    }

    /// In-place `v[B] <- L * v[B]`.
    #[inline]
    fn apply_l_in_place(&self, v: &mut [f64]) {
        let b = self.indices.len();
        let mut x = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        for (r, &idx) in self.indices.iter().enumerate() {
            x[r] = v[idx];
        }
        for i in 0..b {
            let row = i * b;
            let mut sum = 0.0_f64;
            for (j, &xj) in x.iter().enumerate().take(i + 1) {
                sum += self.chol_inv_mass[row + j] * xj;
            }
            v[self.indices[i]] = sum;
        }
    }

    /// Fused in-place block inverse-mass application on `out[B] = D_B^{1/2} L_B L_B^T D_B^{1/2} p[B]`.
    #[inline]
    fn apply_inv_mass_into(&self, p: &[f64], scales: &[f64], out: &mut [f64]) {
        let b = self.indices.len();
        let mut x = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        let mut t = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        for (r, &idx) in self.indices.iter().enumerate() {
            x[r] = scales[idx] * p[idx];
        }
        // t = L^T * x (row-wise axpy over row-major L)
        for (j, &xj) in x.iter().enumerate().take(b) {
            let row = j * b;
            for (ti, &lji) in t.iter_mut().take(j + 1).zip(&self.chol_inv_mass[row..]) {
                *ti += lji * xj;
            }
        }
        // out[idx] = s[idx] * (L * t)[i]
        for (i, &idx) in self.indices.iter().enumerate() {
            let row = i * b;
            let mut sum = 0.0_f64;
            for (&lij, &tj) in self.chol_inv_mass[row..=(row + i)].iter().zip(&t) {
                sum += lij * tj;
            }
            out[idx] = scales[idx] * sum;
        }
    }

    /// In-place `v[B] <- L^T * v[B]`.
    #[inline]
    fn apply_lt_in_place(&self, v: &mut [f64]) {
        let b = self.indices.len();
        let mut x = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        let mut y = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        for (r, &idx) in self.indices.iter().enumerate() {
            x[r] = v[idx];
        }
        for (j, &xj) in x.iter().enumerate().take(b) {
            let row = j * b;
            for (yi, &lji) in y.iter_mut().take(j + 1).zip(&self.chol_inv_mass[row..]) {
                *yi += lji * xj;
            }
        }
        for (i, &idx) in self.indices.iter().enumerate() {
            v[idx] = y[i];
        }
    }

    /// In-place `v[B] <- L^{-T} * v[B]` (`chol_mass * v[B]`).
    #[inline]
    fn apply_r_in_place(&self, v: &mut [f64]) {
        let b = self.indices.len();
        let mut x = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        for (r, &idx) in self.indices.iter().enumerate() {
            x[r] = v[idx];
        }
        for i in 0..b {
            let row = i * b;
            let mut sum = 0.0_f64;
            for (j, &xj) in x.iter().enumerate().take(b).skip(i) {
                sum += self.chol_mass[row + j] * xj;
            }
            v[self.indices[i]] = sum;
        }
    }

    /// In-place `v[B] <- L^{-1} * v[B]` (`chol_mass^T * v[B]`).
    #[inline]
    fn apply_rt_in_place(&self, v: &mut [f64]) {
        let b = self.indices.len();
        let mut x = [0.0_f64; MAX_SPD_BLOCK_SIZE];
        for (r, &idx) in self.indices.iter().enumerate() {
            x[r] = v[idx];
        }
        for i in 0..b {
            let mut sum = 0.0_f64;
            for (j, &xj) in x.iter().enumerate().take(i + 1) {
                sum += self.chol_mass[j * b + i] * xj;
            }
            v[self.indices[i]] = sum;
        }
    }
}

/// Plate-shared block-diagonal SPD factor (`I_K ⊗ B`) in diagonal-whitened coordinates.
///
/// Pools `K * n` whitened samples from `K` exchangeable coordinate blocks of equal size `m`
/// (e.g. `K = 8` BNN hidden units of size `m = 30`) into a SINGLE regularized `m × m` SPD
/// Fisher geometric-mean block `B = L L^T`, applied identically to every plate unit in
/// `O(K m^2)` time with zero heap allocations on the hot path.
#[derive(Clone, Debug, PartialEq)]
pub struct PlateSharedBlockMetric {
    /// `K` disjoint coordinate blocks, each of length `block_dim`.
    block_indices: Vec<Vec<usize>>,
    /// Equal block size `m` (`2 <= m <= MAX_DENSE_SPD_DIM`).
    block_dim: usize,
    /// Shared row-major `m × m` lower-triangular Cholesky factor `L` (`B = L L^T`).
    chol_inv_mass: Vec<f64>,
    /// Pre-transposed row-major `m × m` upper-triangular factor `L^T`.
    chol_inv_mass_t: Vec<f64>,
    /// Shared row-major `m × m` upper-triangular inverse transpose `R = L^{-T}` (`B^{-1} = R R^T`).
    chol_mass: Vec<f64>,
    /// Precomputed row-major symmetric `B = L L^T` for single-pass `apply_inv_mass`.
    inv_mass_block: Vec<f64>,
}

impl PlateSharedBlockMetric {
    /// Construct from disjoint equal-length `block_indices` and a row-major `m × m`
    /// lower-triangular Cholesky factor `L` (`B = L L^T`).
    #[must_use]
    pub fn from_lower_cholesky(
        dim: usize,
        block_indices: Vec<Vec<usize>>,
        chol_inv_mass: &[f64],
    ) -> Option<Self> {
        let k_blocks = block_indices.len();
        if k_blocks == 0 {
            return None;
        }
        let m = block_indices[0].len();
        if !(2..=MAX_DENSE_SPD_DIM).contains(&m) || chol_inv_mass.len() != m * m {
            return None;
        }
        let mut used = vec![false; dim];
        for blk in &block_indices {
            if blk.len() != m {
                return None;
            }
            for &idx in blk {
                if idx >= dim || used[idx] {
                    return None;
                }
                used[idx] = true;
            }
        }
        let df = DenseSpdFactor::from_lower_cholesky(m, chol_inv_mass)?;
        let inv_mass_block = lower_tri_gram_from_col_major(&df.chol_inv_mass_t, m);
        Some(Self {
            block_indices,
            block_dim: m,
            chol_inv_mass: df.chol_inv_mass,
            chol_inv_mass_t: df.chol_inv_mass_t,
            chol_mass: df.chol_mass,
            inv_mass_block,
        })
    }

    /// Number of exchangeable plate units `K`.
    #[inline]
    #[must_use]
    pub fn num_units(&self) -> usize {
        self.block_indices.len()
    }

    /// Block dimension `m` per plate unit.
    #[inline]
    #[must_use]
    pub const fn block_dim(&self) -> usize {
        self.block_dim
    }

    /// Exact `ln det(I_K ⊗ B) = K * 2 * sum_i ln(L_{ii})`.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn log_det_inv_mass(&self) -> f64 {
        let m = self.block_dim;
        let mut acc = 0.0_f64;
        for i in 0..m {
            acc += self.chol_inv_mass[i * m + i].ln();
        }
        (self.block_indices.len() as f64) * 2.0 * acc
    }

    #[inline]
    fn apply_block_l_in_place(&self, v: &mut [f64]) {
        let m = self.block_dim;
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut y = [0.0_f64; MAX_DENSE_SPD_DIM];
        for blk in &self.block_indices {
            for (r, &idx) in blk.iter().enumerate() {
                x[r] = v[idx];
            }
            simd::lower_tri_matvec(&self.chol_inv_mass, m, &x[..m], &mut y[..m]);
            for (r, &idx) in blk.iter().enumerate() {
                v[idx] = y[r];
            }
        }
    }

    #[inline]
    fn apply_block_lt_in_place(&self, v: &mut [f64]) {
        let m = self.block_dim;
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut y = [0.0_f64; MAX_DENSE_SPD_DIM];
        for blk in &self.block_indices {
            for (r, &idx) in blk.iter().enumerate() {
                x[r] = v[idx];
            }
            simd::upper_tri_matvec(&self.chol_inv_mass_t, m, &x[..m], &mut y[..m]);
            for (r, &idx) in blk.iter().enumerate() {
                v[idx] = y[r];
            }
        }
    }

    #[inline]
    fn apply_block_r_in_place(&self, v: &mut [f64]) {
        let m = self.block_dim;
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut y = [0.0_f64; MAX_DENSE_SPD_DIM];
        for blk in &self.block_indices {
            for (r, &idx) in blk.iter().enumerate() {
                x[r] = v[idx];
            }
            simd::upper_tri_matvec(&self.chol_mass, m, &x[..m], &mut y[..m]);
            for (r, &idx) in blk.iter().enumerate() {
                v[idx] = y[r];
            }
        }
    }

    #[inline]
    fn apply_block_rt_in_place(&self, v: &mut [f64]) {
        let m = self.block_dim;
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut y = [0.0_f64; MAX_DENSE_SPD_DIM];
        for blk in &self.block_indices {
            for (r, &idx) in blk.iter().enumerate() {
                x[r] = v[idx];
            }
            y[..m].fill(0.0);
            for (j, &xj) in x[..m].iter().enumerate() {
                let row = j * m;
                axpy_slice(&mut y[j..m], xj, &self.chol_mass[row + j..row + m]);
            }
            for (r, &idx) in blk.iter().enumerate() {
                v[idx] = y[r];
            }
        }
    }

    #[inline]
    fn apply_inv_mass_scaled(&self, p: &[f64], scales: &[f64], out: &mut [f64]) {
        let m = self.block_dim;
        let mut x = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut y = [0.0_f64; MAX_DENSE_SPD_DIM];
        for (i, (&si, &pi)) in scales.iter().zip(p).enumerate() {
            out[i] = si * si * pi;
        }
        for blk in &self.block_indices {
            for (r, &idx) in blk.iter().enumerate() {
                x[r] = scales[idx] * p[idx];
            }
            simd::gemv_row_major(&self.inv_mass_block, m, m, &x[..m], &mut y[..m]);
            for (r, &idx) in blk.iter().enumerate() {
                out[idx] = scales[idx] * y[r];
            }
        }
    }

    #[inline]
    fn kinetic_energy_delta(&self, p: &[f64], scales: &[f64]) -> f64 {
        let m = self.block_dim;
        let mut d_p = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut lt_p = [0.0_f64; MAX_DENSE_SPD_DIM];
        let mut delta = 0.0_f64;
        for blk in &self.block_indices {
            let mut old_sq = 0.0_f64;
            for (r, &idx) in blk.iter().enumerate() {
                let sp = scales[idx] * p[idx];
                d_p[r] = sp;
                old_sq += sp * sp;
            }
            simd::upper_tri_matvec(&self.chol_inv_mass_t, m, &d_p[..m], &mut lt_p[..m]);
            let new_sq = simd::norm_sq(&lt_p[..m]);
            delta += new_sq - old_sq;
        }
        delta
    }
}

#[derive(Clone, Debug, PartialEq)]
struct DenseMetricCache {
    factor: DenseSpdFactor,
    /// Precomputed row-major symmetric `M^{-1} = D^{1/2} L L^T D^{1/2}`.
    inv_mass_full: Vec<f64>,
    /// Precomputed row-major upper-triangular `U = L^T D^{1/2}`.
    lt_scaled: Vec<f64>,
}

/// Diagonal-plus-block-diagonal-plus-low-rank (`BdLr`) Euclidean metric (`O(k d + sum b^2)` per
/// step, zero `O(d^2)` matrices).
///
/// Represents the exact whitening factor `S = D^{1/2} L_blk C_lr`, where:
/// - `D = diag(inv_mass_diag)` has strictly positive entries,
/// - `L_blk` is block-diagonal lower-triangular (`L_B` on disjoint small blocks `b <= 12`, `I` elsewhere),
/// - `C_lr = I + sum_{m=0}^{k-1} (lambda_m^{1/2} - 1) u_m u_m^T` with orthonormal `{u_m}`.
///
/// Hence:
/// - `M^{-1} = S S^T = D^{1/2} L_blk (I + sum_m (lambda_m - 1) u_m u_m^T) L_blk^T D^{1/2}`
/// - `M^{1/2} = S^{-T} = D^{-1/2} L_blk^{-T} (I + sum_m (lambda_m^{-1/2} - 1) u_m u_m^T)`
///
/// Because `M = M^{1/2} (M^{1/2})^T` and `(M^{1/2})^T M^{-1} M^{1/2} = I`, drawing
/// `z ~ N(0, I)` and setting `p = M^{1/2} z` yields exact `p ~ N(0, M)` with kinetic
/// energy `0.5 * p^T M^{-1} p = 0.5 * ||z||^2`.
#[derive(Clone, Debug, PartialEq)]
pub struct LowRankDiagMetric {
    /// Diagonal inverse mass `D` (strictly positive).
    inv_mass_diag: Vec<f64>,
    /// Optional boxed full dense SPD factor + fused `M^{-1}` / `L^T D^{1/2}` caches
    /// (`d <= MAX_DENSE_SPD_DIM`). Boxed so diagonal/BdLr metrics stay compact.
    dense: Option<Box<DenseMetricCache>>,
    /// Optional boxed plate-shared block-diagonal SPD factor (`I_K ⊗ B`).
    plate: Option<Box<PlateSharedBlockMetric>>,
    /// Optional disjoint small SPD blocks (`b <= 12`) applied in diagonal-whitened coordinates.
    blocks: Vec<SpdBlock>,
    /// Up to `k <= 16` orthonormal rank-1 directions `u_m` in block-whitened coordinates.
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
    /// Construct a purely diagonal metric (`k = 0`, zero blocks) from `inv_mass_diag`.
    #[must_use]
    pub fn diagonal(inv_mass_diag: &[f64]) -> Self {
        let mut clean = Vec::with_capacity(inv_mass_diag.len());
        let mut sqrt_inv_mass = Vec::with_capacity(inv_mass_diag.len());
        let mut sqrt_mass = Vec::with_capacity(inv_mass_diag.len());
        for &v in inv_mass_diag {
            let safe = if v.is_finite() && v > 0.0 {
                v.clamp(INV_MASS_MIN, INV_MASS_MAX)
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
            dense: None,
            plate: None,
            blocks: Vec::new(),
            basis: Vec::new(),
            eig_delta: Vec::new(),
            basis_flat: Vec::new(),
            sqrt_inv_mass,
            sqrt_mass,
            inv_sqrt_eig_delta: Vec::new(),
            sqrt_eig_delta: Vec::new(),
        }
    }

    /// Precompute fused dense matrices `lt_scaled = L^T D^{1/2}` and
    /// `inv_mass_full = D^{1/2} L L^T D^{1/2}` so hot-path `apply_inv_mass`,
    /// `kinetic_energy`, and `no_u_turn_rho` execute in a single SIMD pass.
    fn install_dense(&mut self, df: DenseSpdFactor) {
        let d = df.dim;
        let s = &self.sqrt_inv_mass[..d];
        let mut lt_scaled = vec![0.0_f64; d * d];
        for i in 0..d {
            let row = i * d;
            for j in i..d {
                lt_scaled[row + j] = df.chol_inv_mass_t[row + j] * s[j];
            }
        }
        // `lt_scaled` is row-major L^T D^{1/2}, so viewed column-major it is D^{1/2} L
        // (lower triangular with unit-stride columns). Its Gram matrix is D^{1/2} L L^T D^{1/2}.
        let m_inv = lower_tri_gram_from_col_major(&lt_scaled, d);
        self.dense = Some(Box::new(DenseMetricCache {
            factor: df,
            inv_mass_full: m_inv,
            lt_scaled,
        }));
    }

    /// Construct a purely diagonal metric (`k = 0`, zero blocks) from whitening scales `s_j`,
    /// setting `inv_mass_diag[j] = scales[j] * scales[j]`.
    #[must_use]
    pub fn from_diag_scales(scales: &[f64]) -> Self {
        let min_s = INV_MASS_MIN.sqrt();
        let max_s = INV_MASS_MAX.sqrt();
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
            dense: None,
            plate: None,
            blocks: Vec::new(),
            basis: Vec::new(),
            eig_delta: Vec::new(),
            basis_flat: Vec::new(),
            sqrt_inv_mass,
            sqrt_mass,
            inv_sqrt_eig_delta: Vec::new(),
            sqrt_eig_delta: Vec::new(),
        }
    }

    /// Construct a metric carrying a frozen plate-shared block-diagonal SPD factor
    /// (`M^{-1} = D^{1/2} (I_K ⊗ B) D^{1/2}` where `B = L L^T`).
    ///
    /// Falls back to [`Self::diagonal`] if validation or Cholesky inversion fails.
    #[must_use]
    pub fn from_plate_shared_blocks(
        inv_mass_diag: &[f64],
        block_indices: Vec<Vec<usize>>,
        chol_block: &[f64],
    ) -> Self {
        let mut metric = Self::diagonal(inv_mass_diag);
        if let Some(plate) = PlateSharedBlockMetric::from_lower_cholesky(
            inv_mass_diag.len(),
            block_indices,
            chol_block,
        ) {
            metric.plate = Some(Box::new(plate));
        }
        metric
    }

    /// Pool `K * n` whitened samples across `K` exchangeable coordinate blocks of equal size `m`
    /// into a single regularized `m × m` SPD Fisher geometric-mean block `B`, returning the
    /// frozen plate-shared metric `D^{1/2} (I_K ⊗ B) D^{1/2}` (`O(K m^2)` per step).
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn fit_plate_shared_fisher_from_history(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
        block_indices: &[Vec<usize>],
    ) -> Self {
        let dim = inv_mass_diag.len();
        let base = Self::diagonal(inv_mass_diag);
        let k_blocks = block_indices.len();
        if k_blocks == 0 || grads.len() != positions.len() {
            return base;
        }
        let m = block_indices[0].len();
        if !(2..=MAX_DENSE_SPD_DIM).contains(&m) || block_indices.iter().any(|b| b.len() != m) {
            return base;
        }
        let mut valid_idx: Vec<usize> = Vec::with_capacity(positions.len());
        for (t, q) in positions.iter().enumerate() {
            if q.len() == dim && all_finite(q) && grads[t].len() == dim && all_finite(&grads[t]) {
                valid_idx.push(t);
            }
        }
        let n = valid_idx.len();
        let total_samples = k_blocks.saturating_mul(n);
        if n < 2 || total_samples < (2 * m).max(16) {
            return base;
        }

        let (w_flat, g_flat, _norm_u_sq, _norm_v_sq) =
            prepare_whitened_history_with_norms(positions, grads, &valid_idx, &base);
        let mut u_pool = vec![0.0_f64; total_samples * m];
        let mut g_pool = vec![0.0_f64; total_samples * m];
        let mut row_out = 0_usize;
        for blk in block_indices {
            for t in 0..n {
                let src_row = t * dim;
                let dst_row = row_out * m;
                for (r, &idx) in blk.iter().enumerate() {
                    if idx >= dim {
                        return base;
                    }
                    u_pool[dst_row + r] = w_flat[src_row + idx];
                    g_pool[dst_row + r] = g_flat[src_row + idx];
                }
                row_out += 1;
            }
        }
        let n_eff = total_samples as f64;
        let inv_denom = (n_eff - 1.0).recip();
        let u_mat = faer::MatRef::from_row_major_slice(&u_pool, total_samples, m);
        let v_mat = faer::MatRef::from_row_major_slice(&g_pool, total_samples, m);
        let mut c_q = Mat::zeros(m, m);
        let mut c_g = Mat::zeros(m, m);
        faer::linalg::matmul::matmul(
            c_q.as_mut(),
            faer::Accum::Replace,
            u_mat.transpose(),
            u_mat,
            inv_denom,
            faer::Par::Seq,
        );
        faer::linalg::matmul::matmul(
            c_g.as_mut(),
            faer::Accum::Replace,
            v_mat.transpose(),
            v_mat,
            inv_denom,
            faer::Par::Seq,
        );
        simd::vzeroupper();
        symmetrize_mat_in_place(&mut c_q);
        symmetrize_mat_in_place(&mut c_g);
        if !all_finite_mat(&c_q) || !all_finite_mat(&c_g) {
            return base;
        }

        let ridge = ((m as f64) / ((total_samples + m) as f64)).clamp(1e-4, 0.40);
        let keep = 1.0 - ridge;
        for i in 0..m {
            for j in 0..m {
                c_q[(i, j)] *= keep;
                c_g[(i, j)] *= keep;
            }
            c_q[(i, i)] += ridge;
            c_g[(i, i)] += ridge;
        }

        let Some(m_inv_raw) = spd_fisher_geom_mean(&c_q, &c_g) else {
            return base;
        };
        let Some((s_m, u_m)) = sym_evd_seq(&m_inv_raw) else {
            return base;
        };

        let w = n_eff / (n_eff + 2.0 * (m as f64));
        let mut max_dev = 0.0_f64;
        let mut lam_shrunk = Vec::with_capacity(m);
        for &raw_s in &s_m {
            let raw_lam = raw_s.max(1e-8);
            let lam = (w * raw_lam.ln())
                .exp()
                .clamp(LOW_RANK_EIG_MIN, LOW_RANK_EIG_MAX);
            if !lam.is_finite() {
                return base;
            }
            max_dev = max_dev.max((lam - 1.0).abs());
            lam_shrunk.push(lam);
        }
        if max_dev < 0.05 {
            return base;
        }
        let b_mat = reconstruct_sym_from_evd(u_m.as_ref(), &lam_shrunk);
        if !all_finite_mat(&b_mat) {
            return base;
        }
        let Some(l_mat) = chol_lower_seq(&b_mat) else {
            return base;
        };
        let l_ref = l_mat.as_ref();
        let mut l_flat = vec![0.0_f64; m * m];
        for i in 0..m {
            let diag = l_ref[(i, i)];
            if !diag.is_finite() || diag <= 1e-12 {
                return base;
            }
            for j in 0..=i {
                l_flat[i * m + j] = l_ref[(i, j)];
            }
        }
        Self::from_plate_shared_blocks(inv_mass_diag, block_indices.to_vec(), &l_flat)
    }

    /// Construct a metric carrying a full dense SPD factor (`M^{-1} = D^{1/2} L L^T D^{1/2}`)
    /// from diagonal inverse mass entries and a row-major lower-triangular Cholesky factor `L`.
    ///
    /// Falls back to [`Self::diagonal`] if [`DenseSpdFactor::from_lower_cholesky`] fails.
    #[must_use]
    pub fn from_dense_cholesky(inv_mass_diag: &[f64], chol_inv_mass: &[f64]) -> Self {
        let mut metric = Self::diagonal(inv_mass_diag);
        if let Some(df) = DenseSpdFactor::from_lower_cholesky(inv_mass_diag.len(), chol_inv_mass) {
            metric.install_dense(df);
        }
        metric
    }

    /// Construct a [`LowRankDiagMetric`] from diagonal entries, whitened basis directions,
    /// and eigenvalue adjustments `lambda_m - 1.0`, sanitizing bounds and enforcing exact
    /// basis orthonormality (`k <= 16`, `lambda_m in [0.05, 20.0]`).
    #[must_use]
    pub fn from_parts(inv_mass_diag: &[f64], basis: Vec<Vec<f64>>, eig_delta: &[f64]) -> Self {
        Self::from_parts_with_blocks(inv_mass_diag, Vec::new(), basis, eig_delta)
    }

    /// Construct a block-diagonal + low-rank (`BdLr`) [`LowRankDiagMetric`] from diagonal entries,
    /// disjoint [`SpdBlock`]s, block-whitened basis directions, and eigenvalue adjustments
    /// `lambda_m - 1.0`, sanitizing bounds, enforcing block disjointness, and orthonormalizing
    /// the low-rank basis.
    #[must_use]
    pub fn from_parts_with_blocks(
        inv_mass_diag: &[f64],
        blocks: Vec<SpdBlock>,
        basis: Vec<Vec<f64>>,
        eig_delta: &[f64],
    ) -> Self {
        let dim = inv_mass_diag.len();
        let mut metric = Self::diagonal(inv_mass_diag);

        if !blocks.is_empty() {
            let mut used = vec![false; dim];
            let mut clean_blocks = Vec::with_capacity(blocks.len());
            for blk in blocks {
                let b = blk.indices.len();
                if !(2..=MAX_SPD_BLOCK_SIZE).contains(&b)
                    || blk.chol_inv_mass.len() != b * b
                    || blk.chol_mass.len() != b * b
                {
                    continue;
                }
                let mut indices_ok = true;
                let mut local_seen = [usize::MAX; MAX_SPD_BLOCK_SIZE];
                for (r, &idx) in blk.indices.iter().enumerate() {
                    if idx >= dim || used[idx] || local_seen[..r].contains(&idx) {
                        indices_ok = false;
                        break;
                    }
                    local_seen[r] = idx;
                }
                if !indices_ok {
                    continue;
                }
                if let Some(clean_blk) =
                    SpdBlock::from_lower_cholesky(blk.indices, &blk.chol_inv_mass)
                {
                    for &idx in &clean_blk.indices {
                        used[idx] = true;
                    }
                    clean_blocks.push(clean_blk);
                }
            }
            metric.blocks = clean_blocks;
        }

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
                    let proj = simd::dot(&u, prev);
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
                v.clamp(INV_MASS_MIN, INV_MASS_MAX)
            } else {
                1.0
            };
            let s = safe.sqrt();
            *dst_d = safe;
            *dst_s = s;
            *dst_m = s.recip();
        }
        self.dense = None;
        self.plate = None;
        self.blocks.clear();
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

    /// Read-only view of the active disjoint SPD blocks (`b <= 12`).
    #[inline]
    #[must_use]
    pub fn blocks(&self) -> &[SpdBlock] {
        &self.blocks
    }

    /// Number of active disjoint SPD blocks.
    #[inline]
    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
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

    /// Returns `true` when a full dense SPD factor is active.
    #[inline]
    #[must_use]
    pub fn has_dense(&self) -> bool {
        self.dense.is_some()
    }

    /// Returns `true` when a plate-shared block-diagonal SPD factor (`I_K ⊗ B`) is active.
    #[inline]
    #[must_use]
    pub fn has_plate(&self) -> bool {
        self.plate.is_some()
    }

    /// Returns `true` when neither a dense factor, plate-shared factor, SPD blocks, nor low-rank directions are active
    /// (purely diagonal fast path).
    #[inline]
    #[must_use]
    pub fn is_diagonal(&self) -> bool {
        self.basis.is_empty()
            && self.blocks.is_empty()
            && self.dense.is_none()
            && self.plate.is_none()
    }

    /// Number of active low-rank directions `k` (`0 <= k <= 16`).
    #[inline]
    #[must_use]
    pub fn rank(&self) -> usize {
        self.basis.len()
    }

    /// Exact `ln det(M^{-1}) = sum_i ln(D_ii) + ln det(A_dense) + ln det(I_K ⊗ B) + sum_B 2 * sum_r ln(L_{B,rr}) + sum_m ln(lambda_m)`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn log_det_inv_mass(&self) -> f64 {
        let diag_log: f64 = self.inv_mass_diag.iter().map(|&v| v.ln()).sum();
        let dense_log: f64 = self
            .dense
            .as_ref()
            .map_or(0.0, |c| c.factor.log_det_inv_mass());
        let plate_log: f64 = self.plate.as_ref().map_or(0.0, |p| p.log_det_inv_mass());
        let blk_log: f64 = self.blocks.iter().map(SpdBlock::log_det_inv_mass).sum();
        let lr_log: f64 = self.eig_delta.iter().map(|&d| (1.0 + d).ln()).sum();
        diag_log + dense_log + plate_log + blk_log + lr_log
    }

    /// Compute `out = M^{-1} p` in `O(k d + sum b^2)` time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `p.len() != self.dim()` or `out.len() != self.dim()`.
    #[inline]
    #[allow(clippy::too_many_lines)]
    pub fn apply_inv_mass(&self, p: &[f64], out: &mut [f64]) {
        let n = self.inv_mass_diag.len();
        assert_eq!(p.len(), n);
        assert_eq!(out.len(), n);

        if let Some(dc) = &self.dense {
            simd::gemv_row_major(&dc.inv_mass_full, n, n, p, out);
            return;
        }

        if let Some(pl) = &self.plate {
            pl.apply_inv_mass_scaled(p, &self.sqrt_inv_mass[..n], out);
            return;
        }

        if self.blocks.is_empty() && self.basis.is_empty() {
            let diag = &self.inv_mass_diag[..n];
            let p = &p[..n];
            let out = &mut out[..n];
            for i in 0..n {
                out[i] = diag[i] * p[i];
            }
            return;
        }

        if !self.blocks.is_empty() {
            let k = self.basis.len();
            if k == 0 {
                let diag = &self.inv_mass_diag[..n];
                let s = &self.sqrt_inv_mass[..n];
                for i in 0..n {
                    out[i] = diag[i] * p[i];
                }
                for blk in &self.blocks {
                    blk.apply_inv_mass_into(p, s, out);
                }
                return;
            }
            let s = &self.sqrt_inv_mass[..n];
            let p = &p[..n];
            let out = &mut out[..n];
            for i in 0..n {
                out[i] = s[i] * p[i];
            }
            for blk in &self.blocks {
                blk.apply_lt_in_place(out);
            }
            let basis_flat = &self.basis_flat[..k * n];
            let eig_delta = &self.eig_delta[..k];
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            simd::gemv_row_major(basis_flat, k, n, out, &mut proj[..k]);
            let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                coeff[m] = eig_delta[m] * proj[m];
            }
            simd::gemv_t_accum_strided(basis_flat, k, n, n, &coeff[..k], out);
            for blk in &self.blocks {
                blk.apply_l_in_place(out);
            }
            for i in 0..n {
                out[i] *= s[i];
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
            simd::gemv_row_major(basis_flat, k, n, out, &mut proj[..k]);
            let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                coeff[m] = eig_delta[m] * proj[m];
            }
            simd::gemv_t_accum_strided(basis_flat, k, n, n, &coeff[..k], out);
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
            simd::gemv_row_major_accum_strided(
                &basis_flat[start..],
                k,
                len,
                n,
                w_blk,
                &mut proj[..k],
            );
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
            simd::gemv_t_accum_strided(&basis_flat[start..], k, len, n, &coeff[..k], acc_blk);
            let out_blk = &mut out[start..end];
            for j in 0..len {
                out_blk[j] = s_blk[j] * acc_blk[j];
            }
            start = end;
        }
    }

    /// Compute `out = M^{1/2} z = D^{-1/2} L_blk^{-T} (I + sum_m (lambda_m^{-1/2} - 1) u_m u_m^T) z`
    /// in `O(k d + sum b^2)` time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `z.len() != self.dim()` or `out.len() != self.dim()`.
    #[inline]
    pub fn apply_sqrt_mass(&self, z: &[f64], out: &mut [f64]) {
        if let Some(dc) = &self.dense {
            let n = self.sqrt_mass.len();
            assert_eq!(z.len(), n);
            assert_eq!(out.len(), n);
            out.copy_from_slice(z);
            dc.factor.apply_r_in_place(out);
            for (dst, &sm) in out.iter_mut().zip(&self.sqrt_mass) {
                *dst *= sm;
            }
            return;
        }
        if let Some(pl) = &self.plate {
            let n = self.sqrt_mass.len();
            assert_eq!(z.len(), n);
            assert_eq!(out.len(), n);
            out.copy_from_slice(z);
            pl.apply_block_r_in_place(out);
            for (dst, &sm) in out.iter_mut().zip(&self.sqrt_mass) {
                *dst *= sm;
            }
            return;
        }
        if self.blocks.is_empty() {
            apply_lr_left_scaled(
                z,
                &self.sqrt_mass,
                &self.basis_flat,
                &self.inv_sqrt_eig_delta,
                out,
            );
            return;
        }
        let n = self.sqrt_mass.len();
        assert_eq!(z.len(), n);
        assert_eq!(out.len(), n);
        out.copy_from_slice(z);
        let k = self.basis.len();
        if k > 0 {
            let basis_flat = &self.basis_flat[..k * n];
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                proj[m] = simd::dot(&basis_flat[m * n..(m + 1) * n], z);
            }
            for m in 0..k {
                axpy_slice(
                    out,
                    self.inv_sqrt_eig_delta[m] * proj[m],
                    &basis_flat[m * n..(m + 1) * n],
                );
            }
        }
        for blk in &self.blocks {
            blk.apply_r_in_place(out);
        }
        for (dst, &sm) in out.iter_mut().zip(&self.sqrt_mass) {
            *dst *= sm;
        }
    }

    /// Compute `out = (M^{1/2})^T v = (I + sum_m (lambda_m^{-1/2} - 1) u_m u_m^T) L_blk^{-1} D^{-1/2} v`
    /// in `O(k d + sum b^2)` time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `v.len() != self.dim()` or `out.len() != self.dim()`.
    #[inline]
    pub fn apply_sqrt_mass_transpose(&self, v: &[f64], out: &mut [f64]) {
        if let Some(dc) = &self.dense {
            let n = self.sqrt_mass.len();
            assert_eq!(v.len(), n);
            assert_eq!(out.len(), n);
            for i in 0..n {
                out[i] = self.sqrt_mass[i] * v[i];
            }
            dc.factor.apply_rt_in_place(out);
            return;
        }
        if let Some(pl) = &self.plate {
            let n = self.sqrt_mass.len();
            assert_eq!(v.len(), n);
            assert_eq!(out.len(), n);
            for i in 0..n {
                out[i] = self.sqrt_mass[i] * v[i];
            }
            pl.apply_block_rt_in_place(out);
            return;
        }
        if self.blocks.is_empty() {
            apply_lr_right_scaled(
                v,
                &self.sqrt_mass,
                &self.basis_flat,
                &self.inv_sqrt_eig_delta,
                out,
            );
            return;
        }
        let n = self.sqrt_mass.len();
        assert_eq!(v.len(), n);
        assert_eq!(out.len(), n);
        for i in 0..n {
            out[i] = self.sqrt_mass[i] * v[i];
        }
        for blk in &self.blocks {
            blk.apply_rt_in_place(out);
        }
        let k = self.basis.len();
        if k > 0 {
            let basis_flat = &self.basis_flat[..k * n];
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                proj[m] = simd::dot(&basis_flat[m * n..(m + 1) * n], out);
            }
            for m in 0..k {
                axpy_slice(
                    out,
                    self.inv_sqrt_eig_delta[m] * proj[m],
                    &basis_flat[m * n..(m + 1) * n],
                );
            }
        }
    }

    /// Compute `out = S x = D^{1/2} L_blk (I + sum_m (lambda_m^{1/2} - 1) u_m u_m^T) x`
    /// in `O(k d + sum b^2)` time with zero heap allocations.
    ///
    /// Exact inverse of [`Self::apply_sqrt_mass_transpose`] (`S^{-1}`).
    ///
    /// # Panics
    /// Panics if `x.len() != self.dim()` or `out.len() != self.dim()`.
    #[inline]
    pub fn apply_whiten_forward(&self, x: &[f64], out: &mut [f64]) {
        if let Some(dc) = &self.dense {
            let n = self.sqrt_inv_mass.len();
            assert_eq!(x.len(), n);
            assert_eq!(out.len(), n);
            out.copy_from_slice(x);
            dc.factor.apply_l_in_place(out);
            for (dst, &s) in out.iter_mut().zip(&self.sqrt_inv_mass) {
                *dst *= s;
            }
            return;
        }
        if let Some(pl) = &self.plate {
            let n = self.sqrt_inv_mass.len();
            assert_eq!(x.len(), n);
            assert_eq!(out.len(), n);
            out.copy_from_slice(x);
            pl.apply_block_l_in_place(out);
            for (dst, &s) in out.iter_mut().zip(&self.sqrt_inv_mass) {
                *dst *= s;
            }
            return;
        }
        if self.blocks.is_empty() {
            apply_lr_left_scaled(
                x,
                &self.sqrt_inv_mass,
                &self.basis_flat,
                &self.sqrt_eig_delta,
                out,
            );
            return;
        }
        let n = self.sqrt_inv_mass.len();
        assert_eq!(x.len(), n);
        assert_eq!(out.len(), n);
        out.copy_from_slice(x);
        let k = self.basis.len();
        if k > 0 {
            let basis_flat = &self.basis_flat[..k * n];
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                proj[m] = simd::dot(&basis_flat[m * n..(m + 1) * n], x);
            }
            for m in 0..k {
                axpy_slice(
                    out,
                    self.sqrt_eig_delta[m] * proj[m],
                    &basis_flat[m * n..(m + 1) * n],
                );
            }
        }
        for blk in &self.blocks {
            blk.apply_l_in_place(out);
        }
        for (dst, &s) in out.iter_mut().zip(&self.sqrt_inv_mass) {
            *dst *= s;
        }
    }

    /// Compute `out = S^T grad_theta = (I + sum_m (lambda_m^{1/2} - 1) u_m u_m^T) L_blk^T D^{1/2} grad_theta`
    /// in `O(k d + sum b^2)` time with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `grad_theta.len() != self.dim()` or `out.len() != self.dim()`.
    #[inline]
    pub fn apply_whiten_force(&self, grad_theta: &[f64], out: &mut [f64]) {
        if let Some(dc) = &self.dense {
            let n = self.sqrt_inv_mass.len();
            assert_eq!(grad_theta.len(), n);
            assert_eq!(out.len(), n);
            for i in 0..n {
                out[i] = self.sqrt_inv_mass[i] * grad_theta[i];
            }
            dc.factor.apply_lt_in_place(out);
            return;
        }
        if let Some(pl) = &self.plate {
            let n = self.sqrt_inv_mass.len();
            assert_eq!(grad_theta.len(), n);
            assert_eq!(out.len(), n);
            for i in 0..n {
                out[i] = self.sqrt_inv_mass[i] * grad_theta[i];
            }
            pl.apply_block_lt_in_place(out);
            return;
        }
        if self.blocks.is_empty() {
            apply_lr_right_scaled(
                grad_theta,
                &self.sqrt_inv_mass,
                &self.basis_flat,
                &self.sqrt_eig_delta,
                out,
            );
            return;
        }
        let n = self.sqrt_inv_mass.len();
        assert_eq!(grad_theta.len(), n);
        assert_eq!(out.len(), n);
        for i in 0..n {
            out[i] = self.sqrt_inv_mass[i] * grad_theta[i];
        }
        for blk in &self.blocks {
            blk.apply_lt_in_place(out);
        }
        let k = self.basis.len();
        if k > 0 {
            let basis_flat = &self.basis_flat[..k * n];
            let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
            for m in 0..k {
                proj[m] = simd::dot(&basis_flat[m * n..(m + 1) * n], out);
            }
            for m in 0..k {
                axpy_slice(
                    out,
                    self.sqrt_eig_delta[m] * proj[m],
                    &basis_flat[m * n..(m + 1) * n],
                );
            }
        }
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

        if self.dense.is_some() || self.plate.is_some() || !self.blocks.is_empty() {
            for i in 0..dim {
                x[i] += drift * u[i];
            }
            self.apply_whiten_forward(x, theta_out);
            return all_finite(theta_out);
        }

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
                proj[m] += simd::dot(&basis_flat[m * dim + start..m * dim + end], x_blk);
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

        if self.dense.is_some() || self.plate.is_some() || !self.blocks.is_empty() {
            for i in 0..dim {
                x_out[i] = x_src[i] + drift * u[i];
            }
            self.apply_whiten_forward(x_out, theta_out);
            return all_finite(theta_out);
        }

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
                proj[m] += simd::dot(&basis_flat[m * dim + start..m * dim + end], x_blk);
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

        if self.dense.is_some() || self.plate.is_some() || !self.blocks.is_empty() {
            if !all_finite(grads) {
                return (false, 0.0, 0.0);
            }
            self.apply_whiten_force(grads, force);
            let (force_sq, dot_fu) = simd::norm_sq_and_dot(force, vel);
            return (true, force_sq, dot_fu);
        }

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
                proj[m] = simd::dot(&basis_flat[m * dim..(m + 1) * dim], force);
            }
            for m in 0..rank {
                axpy_slice(
                    force,
                    eig_coeff[m] * proj[m],
                    &basis_flat[m * dim..(m + 1) * dim],
                );
            }
            let (force_sq, dot_fu) = simd::norm_sq_and_dot(force, vel);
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
                proj[m] += simd::dot(&basis_flat[m * dim + start..m * dim + end], w_blk);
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
            let (blk_sq, blk_dot) = simd::norm_sq_and_dot(acc_blk, u_blk);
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
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn kinetic_energy(&self, p: &[f64]) -> f64 {
        let n = self.inv_mass_diag.len();
        assert_eq!(p.len(), n);
        let p = &p[..n];

        if let Some(dc) = &self.dense {
            return 0.5 * simd::upper_tri_matvec_norm_sq(&dc.lt_scaled, n, p);
        }

        if let Some(pl) = &self.plate {
            let base = simd::weighted_norm_sq(&self.inv_mass_diag, p);
            return f64::midpoint(base, pl.kinetic_energy_delta(p, &self.sqrt_inv_mass[..n]));
        }

        if self.blocks.is_empty() && self.basis.is_empty() {
            return 0.5 * simd::weighted_norm_sq(&self.inv_mass_diag, p);
        }

        let k = self.basis.len();
        let s = &self.sqrt_inv_mass[..n];
        if k == 0 {
            let mut base = simd::weighted_norm_sq(&self.inv_mass_diag, p);
            for blk in &self.blocks {
                let blk_len = blk.indices.len();
                let mut d_p = [0.0_f64; MAX_SPD_BLOCK_SIZE];
                let mut lt_p = [0.0_f64; MAX_SPD_BLOCK_SIZE];
                let mut old_sq = 0.0_f64;
                for (r, &idx) in blk.indices.iter().enumerate() {
                    let scaled_p = s[idx] * p[idx];
                    d_p[r] = scaled_p;
                    old_sq += scaled_p * scaled_p;
                }
                for (j, &dpj) in d_p.iter().enumerate().take(blk_len) {
                    let row = j * blk_len;
                    for (lt_i, &lji) in lt_p.iter_mut().take(j + 1).zip(&blk.chol_inv_mass[row..]) {
                        *lt_i += lji * dpj;
                    }
                }
                let mut new_sq = 0.0_f64;
                for &v in &lt_p[..blk_len] {
                    new_sq += v * v;
                }
                base += new_sq - old_sq;
            }
            return 0.5 * base;
        }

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
            base += simd::norm_sq(w_blk);
            simd::gemv_row_major_accum_strided(
                &basis_flat[start..],
                k,
                len,
                n,
                w_blk,
                &mut proj[..k],
            );
            start = end;
        }
        if !self.blocks.is_empty() {
            for blk in &self.blocks {
                let blk_len = blk.indices.len();
                let mut d_p = [0.0_f64; MAX_SPD_BLOCK_SIZE];
                let mut lt_p = [0.0_f64; MAX_SPD_BLOCK_SIZE];
                let mut old_sq = 0.0_f64;
                for (r, &idx) in blk.indices.iter().enumerate() {
                    let scaled_p = s[idx] * p[idx];
                    d_p[r] = scaled_p;
                    old_sq += scaled_p * scaled_p;
                }
                for (j, &dpj) in d_p.iter().enumerate().take(blk_len) {
                    let row = j * blk_len;
                    for (lt_i, &lji) in lt_p.iter_mut().take(j + 1).zip(&blk.chol_inv_mass[row..]) {
                        *lt_i += lji * dpj;
                    }
                }
                let mut new_sq = 0.0_f64;
                for &v in &lt_p[..blk_len] {
                    new_sq += v * v;
                }
                base += new_sq - old_sq;
                for m in 0..k {
                    let u_m = &basis_flat[m * n..(m + 1) * n];
                    let mut delta_proj = 0.0_f64;
                    for (r, &idx) in blk.indices.iter().enumerate() {
                        delta_proj += u_m[idx] * (lt_p[r] - d_p[r]);
                    }
                    proj[m] += delta_proj;
                }
            }
        }
        let lr: f64 = proj
            .iter()
            .zip(self.eig_delta.iter())
            .map(|(&p_m, &delta_m)| delta_m * p_m * p_m)
            .sum();
        f64::midpoint(base, lr)
    }

    /// Sample exact momentum `p ~ N(0, M)` via `p = M^{1/2} z`, `z ~ N(0, I)`, in `O(k d + sum b^2)`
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

        if let Some(dc) = &self.dense {
            rng.fill_normal_f64(out);
            dc.factor.apply_r_in_place(out);
            simd::mul_in_place(out, sqrt_mass);
            return;
        }

        if let Some(pl) = &self.plate {
            rng.fill_normal_f64(out);
            pl.apply_block_r_in_place(out);
            simd::mul_in_place(out, sqrt_mass);
            return;
        }

        if self.blocks.is_empty() && self.basis.is_empty() {
            // Keep scalar `rng.normal_f64()` here so diagonal NUTS momentum draws stay 100%
            // bit-exact across AVX2+FMA and portable/non-FMA CPUs (avoiding the ~3e-15 AVX2
            // Box-Muller shift relative to `main` that perturbs chaotic funnel warmup seeds).
            for (dst, &sm) in out.iter_mut().zip(sqrt_mass) {
                *dst = rng.normal_f64() * sm;
            }
            return;
        }

        if !self.blocks.is_empty() {
            rng.fill_normal_f64(out);
            let k = self.basis.len();
            if k > 0 {
                let basis_flat = &self.basis_flat[..k * n];
                let mut proj = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
                for m in 0..k {
                    proj[m] = simd::dot(&basis_flat[m * n..(m + 1) * n], out);
                }
                for m in 0..k {
                    axpy_slice(
                        out,
                        self.inv_sqrt_eig_delta[m] * proj[m],
                        &basis_flat[m * n..(m + 1) * n],
                    );
                }
            }
            for blk in &self.blocks {
                blk.apply_r_in_place(out);
            }
            simd::mul_in_place(out, sqrt_mass);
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
            let len = end - start;
            let out_blk = &mut out[start..end];
            rng.fill_normal_f64(out_blk);
            simd::gemv_row_major_accum_strided(
                &basis_flat[start..],
                k,
                len,
                n,
                out_blk,
                &mut proj[..k],
            );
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
            simd::gemv_t_accum_strided(&basis_flat[start..], k, len, n, &coeff[..k], acc_blk);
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
        Self::fit_ranked(positions, grads, inv_mass_diag, FIT_MAX_LOW_RANK_DIRECTIONS)
    }

    fn fit_ranked(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
        rank: usize,
    ) -> Self {
        Self::fit_ranked_inner(positions, grads, inv_mass_diag, rank, false)
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn fit_ranked_inner(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
        rank: usize,
        balanced_rank_budget: bool,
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

        let (kept_basis, kept_delta) = fit_low_rank_from_whitened(
            &w_flat,
            &g_flat,
            has_grads,
            tr_w,
            tr_g,
            n,
            dim,
            rank,
            balanced_rank_budget,
        );

        if kept_basis.is_empty() {
            base
        } else {
            Self::from_parts(&base.inv_mass_diag, kept_basis, &kept_delta)
        }
    }

    /// Fit a block-diagonal + low-rank (`BdLr`) Fisher metric from paired warmup `(positions, grads)`
    /// history after diagonal Fisher whitening `D^{1/2}`.
    ///
    /// - Activates block discovery only when `n >= 48`, `4 <= dim <= 2048`, and paired gradients
    ///   are available (otherwise falls back to [`Self::fit_from_history`]).
    /// - Accepts coordinate edges `(i, j)` only when diagonal-whitened position correlation `rho_u`
    ///   and score correlation `rho_v` are both strong (`|rho_u| > 0.35`, `|rho_v| > 0.35`) and
    ///   opposite in sign (`rho_u * rho_v < 0.0`), cancelling finite-sample Marchenko–Pastur noise.
    /// - Greedily groups strongest edges into disjoint blocks capped at `b <= 12`, fits each block's
    ///   regularized SPD Fisher geometric mean `M_B^{-1} = C_q^{1/2} (C_q^{1/2} C_g C_q^{1/2})^{-1/2} C_q^{1/2}`
    ///   shrunk toward `I_b` by `n / (n + 2 b)` with eigenvalues clamped to `[0.05, 20.0]`, and
    ///   then extracts up to `k <= 8` global low-rank directions on the block-whitened residual.
    #[must_use]
    pub fn fit_block_diag_low_rank_from_history(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
    ) -> Self {
        Self::fit_block_diag_low_rank_core(
            positions,
            grads,
            inv_mass_diag,
            BDLR_MAX_LOW_RANK_DIRECTIONS,
            0.35,
            false,
        )
    }

    /// Budget-controlled `BdLr` Fisher metric fitter using
    /// [`numenomics_kernels::v06_schedule::v06_dplr_rank_budget`] for the low-rank residual cap
    /// and a caller-supplied Fisher-coherent edge threshold (clamped to `[0.15, 0.50]`).
    #[must_use]
    pub fn fit_block_diag_low_rank_with_budget(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
        max_rank: usize,
        corr_thresh: f64,
    ) -> Self {
        let clamped_thresh = corr_thresh.clamp(0.15, 0.50);
        Self::fit_block_diag_low_rank_core(
            positions,
            grads,
            inv_mass_diag,
            max_rank.min(MAX_LOW_RANK_DIRECTIONS),
            clamped_thresh,
            true,
        )
    }

    /// Fit a regularized full dense SPD Fisher geometric-mean metric
    /// (`M^{-1} = D^{1/2} A D^{1/2}` with `A = L L^T`) from paired warmup `(positions, grads)`
    /// history for moderate dimensions (`2 <= dim <= MAX_DENSE_SPD_DIM`) when sufficient finite
    /// samples (`n >= (2 * dim).max(32)`) are available.
    ///
    /// Falls back to [`Self::fit_block_diag_low_rank_from_history`] when sample count or dimension
    /// is outside the activation envelope or if Cholesky/eigendecomposition fails. Returns pure
    /// diagonal when all shrunk eigenvalues lie within `0.05` of `1.0`.
    #[allow(
        clippy::cast_precision_loss,
        clippy::similar_names,
        clippy::too_many_lines
    )]
    #[must_use]
    pub fn fit_dense_fisher_from_history(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
    ) -> Self {
        let dim = inv_mass_diag.len();
        let has_grads = grads.len() == positions.len();
        let min_samples = (2 * dim).max(32);
        if !has_grads || !(2..=MAX_DENSE_SPD_DIM).contains(&dim) || positions.len() < min_samples {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        }

        let base = Self::diagonal(inv_mass_diag);
        let mut valid_idx: Vec<usize> = Vec::with_capacity(positions.len());
        for (t, q) in positions.iter().enumerate() {
            if q.len() != dim || !all_finite(q) || grads[t].len() != dim || !all_finite(&grads[t]) {
                continue;
            }
            valid_idx.push(t);
        }
        let n = valid_idx.len();
        if n < min_samples {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        }

        let (w_flat, g_flat, _norm_u_sq, _norm_v_sq) =
            prepare_whitened_history_with_norms(positions, grads, &valid_idx, &base);
        let n_f = n as f64;
        let inv_denom = (n_f - 1.0).recip();

        let u_mat = faer::MatRef::from_row_major_slice(&w_flat, n, dim);
        let v_mat = faer::MatRef::from_row_major_slice(&g_flat, n, dim);
        let mut c_q = Mat::zeros(dim, dim);
        let mut c_g = Mat::zeros(dim, dim);
        if dim >= 64 {
            tri_matmul::matmul(
                c_q.as_mut(),
                BlockStructure::TriangularLower,
                faer::Accum::Replace,
                u_mat.transpose(),
                BlockStructure::Rectangular,
                u_mat,
                BlockStructure::Rectangular,
                inv_denom,
                faer::Par::Seq,
            );
            tri_matmul::matmul(
                c_g.as_mut(),
                BlockStructure::TriangularLower,
                faer::Accum::Replace,
                v_mat.transpose(),
                BlockStructure::Rectangular,
                v_mat,
                BlockStructure::Rectangular,
                inv_denom,
                faer::Par::Seq,
            );
            simd::vzeroupper();
            mirror_lower_mat_in_place(&mut c_q);
            mirror_lower_mat_in_place(&mut c_g);
        } else {
            faer::linalg::matmul::matmul(
                c_q.as_mut(),
                faer::Accum::Replace,
                u_mat.transpose(),
                u_mat,
                inv_denom,
                faer::Par::Seq,
            );
            faer::linalg::matmul::matmul(
                c_g.as_mut(),
                faer::Accum::Replace,
                v_mat.transpose(),
                v_mat,
                inv_denom,
                faer::Par::Seq,
            );
            simd::vzeroupper();
            symmetrize_mat_in_place(&mut c_q);
            symmetrize_mat_in_place(&mut c_g);
        }
        if !all_finite_mat(&c_q) || !all_finite_mat(&c_g) {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        }

        // Ridge / Ledoit-Wolf shrinkage before geometric mean keeps both factors strictly SPD.
        let ridge = ((dim as f64) / ((n + dim) as f64)).clamp(1e-4, 0.40);
        let keep = 1.0 - ridge;
        for i in 0..dim {
            for j in 0..dim {
                c_q[(i, j)] *= keep;
                c_g[(i, j)] *= keep;
            }
            c_q[(i, i)] += ridge;
            c_g[(i, i)] += ridge;
        }

        // M^{-1} = C_q_reg # C_g_reg^{-1} via Cholesky congruence (EVD fallback if near-singular).
        let Some(m_inv_raw) = spd_fisher_geom_mean(&c_q, &c_g) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };
        let Some((s_m, u_m)) = sym_evd_seq(&m_inv_raw) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };

        let w = n_f / (n_f + 2.0 * (dim as f64));
        let mut max_dev = 0.0_f64;
        let mut lam_shrunk = Vec::with_capacity(dim);
        for &raw_s in &s_m {
            let raw_lam = raw_s.max(1e-8);
            let lam = (w * raw_lam.ln())
                .exp()
                .clamp(LOW_RANK_EIG_MIN, LOW_RANK_EIG_MAX);
            if !lam.is_finite() {
                return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
            }
            max_dev = max_dev.max((lam - 1.0).abs());
            lam_shrunk.push(lam);
        }
        if max_dev < 0.05 {
            return base;
        }

        let a_mat = reconstruct_sym_from_evd(u_m.as_ref(), &lam_shrunk);
        if !all_finite_mat(&a_mat) {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        }
        let Some(l_mat) = chol_lower_seq(&a_mat) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };
        let l_ref = l_mat.as_ref();
        let mut l_flat = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            let diag = l_ref[(i, i)];
            if !diag.is_finite() || diag <= 1e-12 {
                return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
            }
            for j in 0..=i {
                l_flat[i * dim + j] = l_ref[(i, j)];
            }
        }
        let Some(dense_factor) = DenseSpdFactor::from_lower_cholesky(dim, &l_flat) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };
        let mut out = base;
        out.install_dense(dense_factor);
        out
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::many_single_char_names
    )]
    fn fit_block_diag_low_rank_core(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
        max_rank: usize,
        corr_thresh: f64,
        apply_dplr_rank_budget: bool,
    ) -> Self {
        const CORR_TILE: usize = 256;
        const HIGH_DIM_FULL_CORR_CAP: usize = 2048;
        const HIGH_DIM_BAND_HALF_WIDTH: usize = 32;

        let dim = inv_mass_diag.len();
        let has_grads = grads.len() == positions.len();
        let fallback_rank = |n_valid: usize| {
            if apply_dplr_rank_budget {
                let dim_u32 = u32::try_from(dim).unwrap_or(u32::MAX);
                let n_u32 = u32::try_from(n_valid).unwrap_or(u32::MAX);
                let max_u32 = u32::try_from(max_rank).unwrap_or(u32::MAX);
                numenomics_kernels::v06_schedule::v06_dplr_rank_budget(dim_u32, n_u32, max_u32)
                    as usize
            } else {
                max_rank
            }
        };
        if !has_grads || dim < 4 || positions.len() < 48 {
            return Self::fit_ranked_inner(
                positions,
                grads,
                inv_mass_diag,
                fallback_rank(positions.len()),
                apply_dplr_rank_budget,
            );
        }

        let base = Self::diagonal(inv_mass_diag);
        let mut valid_idx: Vec<usize> = Vec::with_capacity(positions.len());
        for (t, q) in positions.iter().enumerate() {
            if q.len() != dim || !all_finite(q) || grads[t].len() != dim || !all_finite(&grads[t]) {
                continue;
            }
            valid_idx.push(t);
        }
        let n = valid_idx.len();
        if n < 48 {
            return Self::fit_ranked_inner(
                positions,
                grads,
                inv_mass_diag,
                fallback_rank(n),
                apply_dplr_rank_budget,
            );
        }

        let denom = (n as f64) - 1.0;
        let (mut w_flat, mut g_flat, norm_u_sq, norm_v_sq) =
            prepare_whitened_history_with_norms(positions, grads, &valid_idx, &base);

        // Smooth correlation edge discovery without any `d > 2048` cliff or `O(n d^2)` wall-time
        // spike:
        // - For `dim <= 2048`, subsample up to `n_corr = 256` evenly strided rows for the tiled
        //   pairwise correlation GEMM when `dim > 256` (8x faster at `d = 2048` while preserving
        //   all `n` rows for exact block Fisher estimation and low-rank residual extraction).
        // - For `dim > 2048`, scan adjacent/local-band pairs `|i - j| <= 32` in
        //   `O(n_corr * 32 * dim)` with zero `d x d` allocation, eliminating the local-band
        //   correlation cliff at `d > 2048` while arbitrary long-range non-local pairs
        //   `(i, j)` with `|i - j| > 32` stay outside the local band and are captured by the
        //   balanced low-rank residual factor.
        let mut edges: Vec<(f64, usize, usize)> = Vec::new();
        if dim <= HIGH_DIM_FULL_CORR_CAP {
            let n_corr = if dim > 256 { n.min(256) } else { n };
            let corr_rows: Vec<usize> = if n_corr == n {
                (0..n).collect()
            } else {
                (0..n_corr).map(|k| (k * n) / n_corr).collect()
            };
            let mut inv_norm_u = vec![0.0_f64; dim];
            let mut inv_norm_v = vec![0.0_f64; dim];
            let mut valid_col = vec![false; dim];
            if n_corr == n {
                for j in 0..dim {
                    let nu = norm_u_sq[j].sqrt();
                    let nv = norm_v_sq[j].sqrt();
                    if nu.is_finite() && nu > 1e-12 && nv.is_finite() && nv > 1e-12 {
                        inv_norm_u[j] = nu.recip();
                        inv_norm_v[j] = nv.recip();
                        valid_col[j] = true;
                    }
                }
            } else {
                let mut su = vec![0.0_f64; dim];
                let mut sv = vec![0.0_f64; dim];
                for &r in &corr_rows {
                    let wr = &w_flat[r * dim..(r + 1) * dim];
                    let gr = &g_flat[r * dim..(r + 1) * dim];
                    for j in 0..dim {
                        su[j] += wr[j] * wr[j];
                        sv[j] += gr[j] * gr[j];
                    }
                }
                for j in 0..dim {
                    let nu = su[j].sqrt();
                    let nv = sv[j].sqrt();
                    if nu.is_finite() && nu > 1e-12 && nv.is_finite() && nv > 1e-12 {
                        inv_norm_u[j] = nu.recip();
                        inv_norm_v[j] = nv.recip();
                        valid_col[j] = true;
                    }
                }
            }

            let u_hat = Mat::from_fn(n_corr, dim, |ri, c| {
                w_flat[corr_rows[ri] * dim + c] * inv_norm_u[c]
            });
            let v_hat = Mat::from_fn(n_corr, dim, |ri, c| {
                g_flat[corr_rows[ri] * dim + c] * inv_norm_v[c]
            });

            let mut tile_u = Mat::zeros(CORR_TILE.min(dim), CORR_TILE.min(dim));
            let mut tile_v = Mat::zeros(CORR_TILE.min(dim), CORR_TILE.min(dim));

            let mut bi = 0;
            while bi < dim {
                let ni = (dim - bi).min(CORR_TILE);
                let u_bi = u_hat.submatrix(0, bi, n_corr, ni);
                let v_bi = v_hat.submatrix(0, bi, n_corr, ni);
                let mut bj = bi;
                while bj < dim {
                    let nj = (dim - bj).min(CORR_TILE);
                    let u_bj = u_hat.submatrix(0, bj, n_corr, nj);
                    let v_bj = v_hat.submatrix(0, bj, n_corr, nj);

                    let mut tu = tile_u.submatrix_mut(0, 0, ni, nj);
                    let mut tv = tile_v.submatrix_mut(0, 0, ni, nj);
                    if bi == bj {
                        tri_matmul::matmul(
                            tu.as_mut(),
                            BlockStructure::TriangularLower,
                            faer::Accum::Replace,
                            u_bi.transpose(),
                            BlockStructure::Rectangular,
                            u_bi,
                            BlockStructure::Rectangular,
                            1.0,
                            faer::Par::Seq,
                        );
                        tri_matmul::matmul(
                            tv.as_mut(),
                            BlockStructure::TriangularLower,
                            faer::Accum::Replace,
                            v_bi.transpose(),
                            BlockStructure::Rectangular,
                            v_bi,
                            BlockStructure::Rectangular,
                            1.0,
                            faer::Par::Seq,
                        );
                    } else {
                        faer::linalg::matmul::matmul(
                            tu.as_mut(),
                            faer::Accum::Replace,
                            u_bi.transpose(),
                            u_bj,
                            1.0,
                            faer::Par::Seq,
                        );
                        faer::linalg::matmul::matmul(
                            tv.as_mut(),
                            faer::Accum::Replace,
                            v_bi.transpose(),
                            v_bj,
                            1.0,
                            faer::Par::Seq,
                        );
                    }
                    simd::vzeroupper();

                    for li in 0..ni {
                        let i = bi + li;
                        if !valid_col[i] {
                            continue;
                        }
                        let lj_start = if bi == bj { li + 1 } else { 0 };
                        for lj in lj_start..nj {
                            let j = bj + lj;
                            if !valid_col[j] {
                                continue;
                            }
                            let (ru, rv) = if bi == bj {
                                (tu[(lj, li)], tv[(lj, li)])
                            } else {
                                (tu[(li, lj)], tv[(li, lj)])
                            };
                            if ru.is_finite()
                                && rv.is_finite()
                                && ru.abs() > corr_thresh
                                && rv.abs() > corr_thresh
                                && ru * rv < 0.0
                            {
                                edges.push((ru.abs() + rv.abs(), i, j));
                            }
                        }
                    }
                    bj += CORR_TILE;
                }
                bi += CORR_TILE;
            }
        } else {
            // O(n_corr * 32 * dim) column-major local-band correlation scan for `d > 2048`:
            // eliminates the adjacent/local-band correlation cliff without `O(d^2)` memory (long-
            // range non-local pairs with `|i - j| > 32` remain out of band and are left to the
            // balanced low-rank residual factor).
            let n_corr = n.min(128);
            let corr_rows: Vec<usize> = (0..n_corr).map(|k| (k * n) / n_corr).collect();
            let mut u_cols = vec![0.0_f64; dim * n_corr];
            let mut v_cols = vec![0.0_f64; dim * n_corr];
            let mut valid_col = vec![false; dim];
            for (ri, &r) in corr_rows.iter().enumerate() {
                let wr = &w_flat[r * dim..(r + 1) * dim];
                let gr = &g_flat[r * dim..(r + 1) * dim];
                for j in 0..dim {
                    u_cols[j * n_corr + ri] = wr[j];
                    v_cols[j * n_corr + ri] = gr[j];
                }
            }
            for j in 0..dim {
                let uc = &mut u_cols[j * n_corr..(j + 1) * n_corr];
                let vc = &mut v_cols[j * n_corr..(j + 1) * n_corr];
                let nu = norm_sq_slice(uc).sqrt();
                let nv = norm_sq_slice(vc).sqrt();
                if nu.is_finite() && nu > 1e-12 && nv.is_finite() && nv > 1e-12 {
                    let inv_u = nu.recip();
                    let inv_v = nv.recip();
                    for x in uc.iter_mut() {
                        *x *= inv_u;
                    }
                    for x in vc.iter_mut() {
                        *x *= inv_v;
                    }
                    valid_col[j] = true;
                }
            }
            for i in 0..dim {
                if !valid_col[i] {
                    continue;
                }
                let ui = &u_cols[i * n_corr..(i + 1) * n_corr];
                let vi = &v_cols[i * n_corr..(i + 1) * n_corr];
                let j_end = (i + 1 + HIGH_DIM_BAND_HALF_WIDTH).min(dim);
                for j in (i + 1)..j_end {
                    if !valid_col[j] {
                        continue;
                    }
                    let ru = simd::dot(ui, &u_cols[j * n_corr..(j + 1) * n_corr]);
                    let rv = simd::dot(vi, &v_cols[j * n_corr..(j + 1) * n_corr]);
                    if ru.is_finite()
                        && rv.is_finite()
                        && ru.abs() > corr_thresh
                        && rv.abs() > corr_thresh
                        && ru * rv < 0.0
                    {
                        edges.push((ru.abs() + rv.abs(), i, j));
                    }
                }
            }
        }

        // Greedy union-find grouping of strongest Fisher-coherent edges into disjoint blocks (b <= 12).
        edges.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
        });

        let mut parent: Vec<usize> = (0..dim).collect();
        let mut comp_size = vec![1_usize; dim];
        let find_root = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        for &(_score, i, j) in &edges {
            let ri = find_root(&mut parent, i);
            let rj = find_root(&mut parent, j);
            if ri != rj && comp_size[ri] + comp_size[rj] <= MAX_SPD_BLOCK_SIZE {
                let (lo, hi) = if ri < rj { (ri, rj) } else { (rj, ri) };
                parent[hi] = lo;
                comp_size[lo] += comp_size[hi];
                comp_size[hi] = 0;
            }
        }

        let mut comp_members: Vec<Vec<usize>> = vec![Vec::new(); dim];
        for i in 0..dim {
            let r = find_root(&mut parent, i);
            if comp_size[r] >= 2 {
                comp_members[r].push(i);
            }
        }

        let mut blocks: Vec<SpdBlock> = Vec::new();
        for mut members in comp_members {
            if members.len() < 2 {
                continue;
            }
            members.sort_unstable();
            if let Some(blk) = fit_spd_block_fisher_geom_mean(&w_flat, &g_flat, n, dim, members) {
                blocks.push(blk);
            }
        }

        // Block-whiten residuals: u_tilde = L_blk^{-1} u, v_tilde = L_blk^T v.
        if !blocks.is_empty() {
            for row_idx in 0..n {
                let w_row = &mut w_flat[row_idx * dim..(row_idx + 1) * dim];
                let g_row = &mut g_flat[row_idx * dim..(row_idx + 1) * dim];
                for blk in &blocks {
                    blk.apply_rt_in_place(w_row);
                    blk.apply_lt_in_place(g_row);
                }
            }
        }

        let mut sum_sq_w = 0.0_f64;
        let mut sum_sq_g = 0.0_f64;
        for row_idx in 0..n {
            sum_sq_w += norm_sq_slice(&w_flat[row_idx * dim..(row_idx + 1) * dim]);
            sum_sq_g += norm_sq_slice(&g_flat[row_idx * dim..(row_idx + 1) * dim]);
        }
        let tr_w = sum_sq_w / denom;
        let tr_g = sum_sq_g / denom;

        let lr_cap = if apply_dplr_rank_budget {
            let dim_u32 = u32::try_from(dim).unwrap_or(u32::MAX);
            let n_u32 = u32::try_from(n).unwrap_or(u32::MAX);
            let max_u32 = u32::try_from(max_rank).unwrap_or(u32::MAX);
            numenomics_kernels::v06_schedule::v06_dplr_rank_budget(dim_u32, n_u32, max_u32) as usize
        } else {
            max_rank
        };
        let (kept_basis, kept_delta) = if lr_cap > 0 && tr_w.is_finite() && tr_w > 1e-18 {
            fit_low_rank_from_whitened(
                &w_flat,
                &g_flat,
                true,
                tr_w,
                tr_g,
                n,
                dim,
                lr_cap,
                apply_dplr_rank_budget,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        if blocks.is_empty() && kept_basis.is_empty() {
            base
        } else {
            Self::from_parts_with_blocks(&base.inv_mass_diag, blocks, kept_basis, &kept_delta)
        }
    }
}

/// Center, leverage-winsorize positions, and diagonal-whiten paired `(positions, grads)` rows
/// indexed by `valid_idx`, returning `(w_flat, g_flat, norm_u_sq, norm_v_sq)`.
#[allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names
)]
fn prepare_whitened_history_with_norms(
    positions: &[Vec<f64>],
    grads: &[Vec<f64>],
    valid_idx: &[usize],
    base: &LowRankDiagMetric,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let dim = base.dim();
    let n = valid_idx.len();
    let n_f = n as f64;
    let inv_n = 1.0 / n_f;

    let mut q_bounds: Vec<Option<(f64, f64)>> = vec![None; dim];
    let mut any_q_bounds = false;
    let mut mean_q = vec![0.0_f64; dim];
    let mut mean_g = vec![0.0_f64; dim];
    for &t in valid_idx {
        let q = &positions[t][..dim];
        let g = &grads[t][..dim];
        for j in 0..dim {
            mean_q[j] += q[j];
            mean_g[j] += g[j];
        }
    }
    for j in 0..dim {
        mean_q[j] *= inv_n;
        mean_g[j] *= inv_n;
    }

    let mut m2_q = vec![0.0_f64; dim];
    let mut max_sq_q = vec![0.0_f64; dim];
    for &t in valid_idx {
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
        if mean_q[j].is_finite() && (!m2_q[j].is_finite() || max_sq_q[j] > thresh * m2_q[j]) {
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

    let mut w_flat = vec![0.0_f64; n * dim];
    let mut g_flat = vec![0.0_f64; n * dim];
    let mut norm_u_sq = vec![0.0_f64; dim];
    let mut norm_v_sq = vec![0.0_f64; dim];
    let sqrt_mass = &base.sqrt_mass[..dim];
    let sqrt_inv_mass = &base.sqrt_inv_mass[..dim];

    for (row_idx, &t) in valid_idx.iter().enumerate() {
        let q = &positions[t][..dim];
        let g = &grads[t][..dim];
        let w_row = &mut w_flat[row_idx * dim..(row_idx + 1) * dim];
        let g_row = &mut g_flat[row_idx * dim..(row_idx + 1) * dim];
        if any_q_bounds {
            for j in 0..dim {
                let qj = match q_bounds[j] {
                    Some((lo, hi)) => q[j].clamp(lo, hi),
                    None => q[j],
                };
                let u = (qj - mean_q[j]) * sqrt_mass[j];
                let v = (g[j] - mean_g[j]) * sqrt_inv_mass[j];
                w_row[j] = u;
                g_row[j] = v;
                norm_u_sq[j] += u * u;
                norm_v_sq[j] += v * v;
            }
        } else {
            for j in 0..dim {
                let u = (q[j] - mean_q[j]) * sqrt_mass[j];
                let v = (g[j] - mean_g[j]) * sqrt_inv_mass[j];
                w_row[j] = u;
                g_row[j] = v;
                norm_u_sq[j] += u * u;
                norm_v_sq[j] += v * v;
            }
        }
    }

    (w_flat, g_flat, norm_u_sq, norm_v_sq)
}

fn symmetrize_mat_in_place(m: &mut Mat<f64>) {
    let d = m.nrows();
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = f64::midpoint(m[(i, j)], m[(j, i)]);
            m[(i, j)] = avg;
            m[(j, i)] = avg;
        }
    }
}

fn all_finite_mat(m: &Mat<f64>) -> bool {
    let rows = m.nrows();
    let cols = m.ncols();
    for j in 0..cols {
        for i in 0..rows {
            if !m[(i, j)].is_finite() {
                return false;
            }
        }
    }
    true
}

/// Compute symmetric `L L^T` into a row-major `d x d` vector given column-major lower-triangular `L`
/// (equivalently row-major `L^T`), using `faer`'s blocked triangular SYRK (`Par::Seq`).
fn lower_tri_gram_from_col_major(l_col_major: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; d * d];
    let l_view = MatRef::from_column_major_slice(l_col_major, d, d);
    tri_matmul::matmul(
        MatMut::from_column_major_slice_mut(&mut out, d, d),
        BlockStructure::TriangularLower,
        faer::Accum::Replace,
        l_view,
        BlockStructure::TriangularLower,
        l_view.transpose(),
        BlockStructure::TriangularUpper,
        1.0,
        Par::Seq,
    );
    simd::vzeroupper();
    // Mirror the computed lower triangle into the upper triangle (symmetric -> row == col major).
    for j in 0..d {
        for i in (j + 1)..d {
            out[i * d + j] = out[j * d + i];
        }
    }
    out
}

/// Sequential (`Par::Seq`) self-adjoint eigendecomposition with D&C threshold lowered to 32.
fn sym_evd_seq(mat: &Mat<f64>) -> Option<(Vec<f64>, Mat<f64>)> {
    let n = mat.nrows();
    if n == 0 {
        return Some((Vec::new(), Mat::zeros(0, 0)));
    }
    let mut params = <SelfAdjointEvdParams as Auto<f64>>::auto();
    params.recursion_threshold = 32;
    let spec: Spec<SelfAdjointEvdParams, f64> = params.into();
    let mut s = Diag::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        n,
        ComputeEigenvectors::Yes,
        Par::Seq,
        spec,
    ));
    let res = self_adjoint_evd(
        mat.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        spec,
    );
    simd::vzeroupper();
    res.ok()?;
    let s_col = s.column_vector();
    let mut vals = Vec::with_capacity(n);
    for k in 0..n {
        let v = s_col[k];
        if !v.is_finite() {
            return None;
        }
        vals.push(v);
    }
    if !all_finite_mat(&u) {
        return None;
    }
    Some((vals, u))
}

/// Lower-triangular Cholesky factorization `A = L L^T` with explicit `faer::Par::Seq`
/// (avoiding `faer::get_global_parallelism()` inside outer Rayon chain/particle loops).
fn chol_lower_seq(mat: &Mat<f64>) -> Option<Mat<f64>> {
    let n = mat.nrows();
    if n != mat.ncols() {
        return None;
    }
    if n == 0 {
        return Some(Mat::zeros(0, 0));
    }
    let mut l = mat.clone();
    let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
        n,
        Par::Seq,
        Spec::default(),
    ));
    let res = cholesky_in_place(
        l.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    );
    simd::vzeroupper();
    res.ok()?;
    for j in 0..n {
        for i in 0..j {
            l[(i, j)] = 0.0;
        }
    }
    Some(l)
}

fn mirror_lower_mat_in_place(m: &mut Mat<f64>) {
    let d = m.nrows();
    for j in 0..d {
        for i in (j + 1)..d {
            m[(j, i)] = m[(i, j)];
        }
    }
}

fn reconstruct_sym_from_evd(u_mat: faer::MatRef<'_, f64>, weights: &[f64]) -> Mat<f64> {
    let d = weights.len();
    let mut u_scaled = Mat::zeros(d, d);
    for (k, &wk) in weights.iter().enumerate() {
        for i in 0..d {
            u_scaled[(i, k)] = u_mat[(i, k)] * wk;
        }
    }
    let mut out = Mat::zeros(d, d);
    tri_matmul::matmul(
        out.as_mut(),
        BlockStructure::TriangularLower,
        faer::Accum::Replace,
        u_scaled.as_ref(),
        BlockStructure::Rectangular,
        u_mat.transpose(),
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
    simd::vzeroupper();
    mirror_lower_mat_in_place(&mut out);
    out
}

fn sym_sandwich_faer(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let d = a.nrows();
    let mut tmp = Mat::zeros(d, d);
    let mut out = Mat::zeros(d, d);
    faer::linalg::matmul::matmul(
        tmp.as_mut(),
        faer::Accum::Replace,
        a.as_ref(),
        b.as_ref(),
        1.0,
        Par::Seq,
    );
    tri_matmul::matmul(
        out.as_mut(),
        BlockStructure::TriangularLower,
        faer::Accum::Replace,
        tmp.as_ref(),
        BlockStructure::Rectangular,
        a.as_ref(),
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
    simd::vzeroupper();
    mirror_lower_mat_in_place(&mut out);
    out
}

/// Compute the SPD matrix geometric mean `M = C_q # C_g^{-1}` solving `M C_g M = C_q`.
///
/// Uses the Cholesky congruence identity (`Cascade.Transforms.FisherCongruence`):
/// factoring `C_q = L_q L_q^T`, forming `S = L_q^T C_g L_q = U diag(s) U^T`, setting
/// `B = L_q U diag(s^{-1/4})`, and returning `M = B B^T = L_q S^{-1/2} L_q^T`.
/// Falls back to the symmetric-square-root EVD formula if `C_q` is near-singular or
/// Cholesky fails.
fn spd_fisher_geom_mean(c_q: &Mat<f64>, c_g: &Mat<f64>) -> Option<Mat<f64>> {
    let d = c_q.nrows();
    if d == 0 {
        return Some(Mat::zeros(0, 0));
    }
    if let Some(l_q_mat) = chol_lower_seq(c_q) {
        let l_q = l_q_mat.as_ref();
        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;
        for i in 0..d {
            let v = l_q[(i, i)];
            if !v.is_finite() || v <= 0.0 {
                min_diag = 0.0;
                break;
            }
            min_diag = min_diag.min(v);
            max_diag = max_diag.max(v);
        }
        // Use Cholesky congruence when L_q is well-conditioned (cond(C_q) <= ~1e12);
        // otherwise fall through to the spectral-clamping EVD fallback below.
        if min_diag > 0.0 && max_diag.is_finite() && min_diag > 1e-6 * max_diag {
            // T1 = C_g * L_q (lower-triangular RHS), then S = L_q^T * T1 (symmetric lower).
            let mut t1 = Mat::<f64>::zeros(d, d);
            tri_matmul::matmul(
                t1.as_mut(),
                BlockStructure::Rectangular,
                faer::Accum::Replace,
                c_g.as_ref(),
                BlockStructure::Rectangular,
                l_q,
                BlockStructure::TriangularLower,
                1.0,
                Par::Seq,
            );
            let mut s_mat = Mat::<f64>::zeros(d, d);
            tri_matmul::matmul(
                s_mat.as_mut(),
                BlockStructure::TriangularLower,
                faer::Accum::Replace,
                l_q.transpose(),
                BlockStructure::TriangularUpper,
                t1.as_ref(),
                BlockStructure::Rectangular,
                1.0,
                Par::Seq,
            );
            mirror_lower_mat_in_place(&mut s_mat);
            if all_finite_mat(&s_mat)
                && let Some((s_vals, u_s)) = sym_evd_seq(&s_mat)
            {
                // W = U_s * diag(s^{-1/4}), B = L_q * W, M = B * B^T.
                let mut w_mat = Mat::<f64>::zeros(d, d);
                for (k, &sk) in s_vals.iter().enumerate() {
                    let scale = sk.max(1e-8).sqrt().sqrt().recip();
                    for i in 0..d {
                        w_mat[(i, k)] = u_s[(i, k)] * scale;
                    }
                }
                let mut b_mat = Mat::<f64>::zeros(d, d);
                tri_matmul::matmul(
                    b_mat.as_mut(),
                    BlockStructure::Rectangular,
                    faer::Accum::Replace,
                    l_q,
                    BlockStructure::TriangularLower,
                    w_mat.as_ref(),
                    BlockStructure::Rectangular,
                    1.0,
                    Par::Seq,
                );
                let mut m_mat = Mat::<f64>::zeros(d, d);
                tri_matmul::matmul(
                    m_mat.as_mut(),
                    BlockStructure::TriangularLower,
                    faer::Accum::Replace,
                    b_mat.as_ref(),
                    BlockStructure::Rectangular,
                    b_mat.transpose(),
                    BlockStructure::Rectangular,
                    1.0,
                    Par::Seq,
                );
                mirror_lower_mat_in_place(&mut m_mat);
                if all_finite_mat(&m_mat) {
                    return Some(m_mat);
                }
            }
        }
    }

    // Safe EVD fallback for near-singular / ill-conditioned C_q.
    let (s_q, u_q) = sym_evd_seq(c_q)?;
    let w_q: Vec<f64> = s_q.iter().map(|&v| v.max(1e-8).sqrt()).collect();
    let cq_half = reconstruct_sym_from_evd(u_q.as_ref(), &w_q);
    let t_mat = sym_sandwich_faer(&cq_half, c_g);
    if !all_finite_mat(&t_mat) {
        return None;
    }
    let (s_t, u_t) = sym_evd_seq(&t_mat)?;
    let w_t: Vec<f64> = s_t.iter().map(|&v| v.max(1e-8).sqrt().recip()).collect();
    let t_inv_half = reconstruct_sym_from_evd(u_t.as_ref(), &w_t);
    let m_inv_raw = sym_sandwich_faer(&cq_half, &t_inv_half);
    all_finite_mat(&m_inv_raw).then_some(m_inv_raw)
}

/// Shared low-rank Fisher subspace extraction on pre-whitened `(w_flat, g_flat)` rows.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn fit_low_rank_from_whitened(
    w_flat: &[f64],
    g_flat: &[f64],
    has_grads: bool,
    tr_w: f64,
    tr_g: f64,
    n: usize,
    dim: usize,
    max_directions: usize,
    balanced_rank_budget: bool,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    if max_directions == 0 || n < 2 || dim == 0 {
        return (Vec::new(), Vec::new());
    }
    let n_f = n as f64;
    let denom = n_f - 1.0;

    // Extract top whitened position directions (large variance) and whitened gradient
    // directions (stiff / high curvature) via O(n k d) block power iteration, keeping
    // the candidate subspace <= dim / 2 so the residual bulk scale stays well-estimated.
    let dim_frac_cap = if balanced_rank_budget {
        dim / 4
    } else {
        dim / 8
    };
    let sample_cap = if balanced_rank_budget { n / 10 } else { n / 15 };
    let min_floor = 4.min(max_directions);
    let max_cand = max_directions
        .min(dim_frac_cap.clamp(min_floor, max_directions))
        .min(sample_cap.max(min_floor))
        .min((dim / 2).max(1));
    let r_grad_cap = if has_grads && tr_g.is_finite() && tr_g > 1e-18 {
        let g_floor = 2.min(max_cand);
        if balanced_rank_budget {
            (max_cand / 2).max(g_floor).min(max_cand)
        } else {
            (max_cand / 3).max(g_floor).min(max_cand / 2).min(max_cand)
        }
    } else {
        0
    };
    let r_pos = (max_cand - r_grad_cap).min(n - 1);
    let pos_dirs = if r_pos > 0 {
        subspace_top_k(w_flat, n, dim, r_pos, 0x4C52_504F_535F_0001_u64)
    } else {
        Vec::new()
    };
    let grad_dirs = if r_grad_cap > 0 {
        let r_grad = r_grad_cap.min(n - 1);
        subspace_top_k(g_flat, n, dim, r_grad, 0x4C52_4752_4144_0002_u64)
    } else {
        Vec::new()
    };

    // Merge and double-orthonormalize candidate directions (capped at max_directions).
    let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(max_directions);
    for mut u in pos_dirs.into_iter().chain(grad_dirs) {
        if candidates.len() >= max_directions {
            break;
        }
        for _pass in 0..2 {
            for prev in &candidates {
                let proj = simd::dot(&u, prev);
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
        return (Vec::new(), Vec::new());
    }

    // Compute directional whitened position and score variances in two single-pass GEMMs
    // (reading `w_flat` and `g_flat` once instead of `k_cand` times).
    let k_cand = candidates.len();
    let mut v_w = vec![0.0_f64; k_cand];
    let mut v_g = vec![0.0_f64; k_cand];
    let u_mat = Mat::from_fn(dim, k_cand, |c, m| candidates[m][c]);
    let w_view = faer::MatRef::from_row_major_slice(w_flat, n, dim);
    let mut proj_w = Mat::zeros(n, k_cand);
    faer::linalg::matmul::matmul(
        proj_w.as_mut(),
        faer::Accum::Replace,
        w_view,
        u_mat.as_ref(),
        1.0,
        faer::Par::Seq,
    );
    simd::vzeroupper();
    for m in 0..k_cand {
        let mut acc_w = 0.0_f64;
        for row_idx in 0..n {
            let p = proj_w[(row_idx, m)];
            acc_w += p * p;
        }
        v_w[m] = acc_w / denom;
    }
    let proj_g_opt = if has_grads {
        let g_view = faer::MatRef::from_row_major_slice(g_flat, n, dim);
        let mut proj_g = Mat::zeros(n, k_cand);
        faer::linalg::matmul::matmul(
            proj_g.as_mut(),
            faer::Accum::Replace,
            g_view,
            u_mat.as_ref(),
            1.0,
            faer::Par::Seq,
        );
        simd::vzeroupper();
        for m in 0..k_cand {
            let mut acc_g = 0.0_f64;
            for row_idx in 0..n {
                let p = proj_g[(row_idx, m)];
                acc_g += p * p;
            }
            v_g[m] = acc_g / denom;
        }
        Some(proj_g)
    } else {
        None
    };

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

    let mp_edge = (1.0 + (dim as f64 / n_f).sqrt()).powi(2);

    // When gradients are available, compute the exact small subspace matrix geometric mean
    // `A = C^{1/2} (C^{1/2} G C^{1/2})^{-1/2} C^{1/2}` on the orthonormal candidate subspace `U`
    // (`C = U^T C_q U / bulk_w`, `G = U^T C_g U / bulk_g`) instead of discarding coupled
    // directions where scalar position and inverse-score thresholds disagree.
    if let Some(proj_g) = proj_g_opt {
        let mut c_sub = Mat::zeros(k_cand, k_cand);
        let mut g_sub = Mat::zeros(k_cand, k_cand);
        faer::linalg::matmul::matmul(
            c_sub.as_mut(),
            faer::Accum::Replace,
            proj_w.transpose(),
            proj_w.as_ref(),
            (denom * bulk_w).recip(),
            faer::Par::Seq,
        );
        faer::linalg::matmul::matmul(
            g_sub.as_mut(),
            faer::Accum::Replace,
            proj_g.transpose(),
            proj_g.as_ref(),
            (denom * bulk_g).recip(),
            faer::Par::Seq,
        );
        simd::vzeroupper();
        symmetrize_mat_in_place(&mut c_sub);
        symmetrize_mat_in_place(&mut g_sub);
        if all_finite_mat(&c_sub) && all_finite_mat(&g_sub) {
            let ridge = ((k_cand as f64) / ((n + k_cand) as f64)).clamp(1e-4, 0.40);
            let keep = 1.0 - ridge;
            for i in 0..k_cand {
                for j in 0..k_cand {
                    c_sub[(i, j)] *= keep;
                    g_sub[(i, j)] *= keep;
                }
                c_sub[(i, i)] += ridge;
                g_sub[(i, i)] += ridge;
            }
            if let Some(a_mat) = spd_fisher_geom_mean(&c_sub, &g_sub)
                && let Some((s_a, u_a)) = sym_evd_seq(&a_mat)
            {
                let v_a = u_a.as_ref();
                let w_shrink = n_f / (n_f + (2.0 * (k_cand as f64)).max(10.0));
                let high_rank_thresh = if balanced_rank_budget && n >= 256 {
                    24
                } else {
                    6
                };
                let mut kept_basis: Vec<Vec<f64>> = Vec::with_capacity(k_cand);
                let mut kept_delta: Vec<f64> = Vec::with_capacity(k_cand);
                let mut order: Vec<usize> = (0..k_cand).collect();
                order.sort_by(|&a, &b| {
                    let da = s_a[a].max(1e-12).ln().abs();
                    let db = s_a[b].max(1e-12).ln().abs();
                    db.total_cmp(&da)
                });
                for idx in order {
                    let raw_lam = s_a[idx];
                    if !raw_lam.is_finite() || raw_lam <= 0.0 {
                        continue;
                    }
                    let high_rank = kept_basis.len() >= high_rank_thresh;
                    let base_coh = if balanced_rank_budget && !high_rank {
                        1.35_f64
                    } else if high_rank {
                        2.0_f64
                    } else {
                        1.5_f64
                    };
                    let mp_factor = if balanced_rank_budget { 0.65 } else { 0.85 };
                    let coh = base_coh.max(mp_factor * mp_edge);
                    // Directional Fisher coherence check: accept an eigenvector only if
                    // position variance and inverse gradient variance agree in direction.
                    let mut r_c = 0.0_f64;
                    let mut g_quad = 0.0_f64;
                    for i in 0..k_cand {
                        let vi = v_a[(i, idx)];
                        let mut ci = 0.0_f64;
                        let mut gi = 0.0_f64;
                        for j in 0..k_cand {
                            let vj = v_a[(j, idx)];
                            ci += c_sub[(i, j)] * vj;
                            gi += g_sub[(i, j)] * vj;
                        }
                        r_c += vi * ci;
                        g_quad += vi * gi;
                    }
                    let r_g = g_quad.max(1e-12).recip();
                    let coherent = r_c.is_finite()
                        && r_g.is_finite()
                        && ((r_c > coh && r_g > coh) || (r_c < coh.recip() && r_g < coh.recip()));
                    // Shrink incoherent directions toward 1.0 (filtered out by deadband).
                    let lam = if coherent {
                        (w_shrink * raw_lam.ln()).exp()
                    } else {
                        1.0
                    };
                    let dead_hi = if high_rank {
                        2.5_f64.max(mp_edge)
                    } else {
                        1.65_f64.max(0.75 * mp_edge)
                    };
                    let dead_lo = dead_hi.recip();
                    if !lam.is_finite() || (dead_lo..=dead_hi).contains(&lam) {
                        continue;
                    }
                    let mut u_rot = vec![0.0_f64; dim];
                    for m in 0..k_cand {
                        axpy_slice(&mut u_rot, v_a[(m, idx)], &candidates[m]);
                    }
                    let norm = norm_sq_slice(&u_rot).sqrt();
                    if norm.is_finite() && norm > 1e-6 {
                        let inv_norm = norm.recip();
                        for ui in &mut u_rot {
                            *ui *= inv_norm;
                        }
                        let clamped = lam.clamp(LOW_RANK_EIG_MIN, LOW_RANK_EIG_MAX);
                        kept_basis.push(u_rot);
                        kept_delta.push(clamped - 1.0);
                    }
                }
                return (kept_basis, kept_delta);
            }
        }
        return (Vec::new(), Vec::new());
    }

    let w_shrink = n_f / (n_f + (dim as f64).max(10.0));
    let mut kept_basis: Vec<Vec<f64>> = Vec::with_capacity(k_cand);
    let mut kept_delta: Vec<f64> = Vec::with_capacity(k_cand);
    for (m, u) in candidates.into_iter().enumerate() {
        let high_rank = kept_basis.len() >= 6;
        let raw_lam = if v_w[m].is_finite() && v_w[m] > 1e-15 {
            v_w[m] / bulk_w
        } else {
            continue;
        };

        if !raw_lam.is_finite() || raw_lam <= 0.0 {
            continue;
        }
        let lam = (w_shrink * raw_lam.ln()).exp();
        let dead_hi = (if high_rank { 3.0_f64 } else { 2.0_f64 }).max(mp_edge);
        let dead_lo = dead_hi.recip();
        if lam.is_finite() && !(dead_lo..=dead_hi).contains(&lam) {
            let clamped = lam.clamp(0.05, 20.0);
            kept_basis.push(u);
            kept_delta.push(clamped - 1.0);
        }
    }

    (kept_basis, kept_delta)
}

/// Small `b x b` (`b <= 12`) symmetric sandwich product `A * B * A` for symmetric `A, B`.
fn small_sym_sandwich(a: &[f64], b_mat: &[f64], b: usize) -> Vec<f64> {
    let mut tmp = vec![0.0_f64; b * b];
    for i in 0..b {
        for j in 0..b {
            let mut sum = 0.0_f64;
            for k in 0..b {
                sum += a[i * b + k] * b_mat[k * b + j];
            }
            tmp[i * b + j] = sum;
        }
    }
    let mut out = vec![0.0_f64; b * b];
    for i in 0..b {
        for j in i..b {
            let mut sum = 0.0_f64;
            for k in 0..b {
                sum += tmp[i * b + k] * a[k * b + j];
            }
            out[i * b + j] = sum;
            out[j * b + i] = sum;
        }
    }
    out
}

/// Fit one regularized `b x b` (`2 <= b <= 12`) Fisher geometric-mean SPD block
/// `M_B^{-1} = C_q^{1/2} (C_q^{1/2} C_g C_q^{1/2})^{-1/2} C_q^{1/2}`, shrunk smoothly
/// toward `I_b` by `n / (n + 2 b)` in log-eigenvalue space with eigenvalues clamped to `[0.05, 20.0]`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn fit_spd_block_fisher_geom_mean(
    u_flat: &[f64],
    v_flat: &[f64],
    n: usize,
    dim: usize,
    indices: Vec<usize>,
) -> Option<SpdBlock> {
    let b = indices.len();
    if !(2..=MAX_SPD_BLOCK_SIZE).contains(&b) || n < 2 {
        return None;
    }
    let denom = (n - 1) as f64;
    let mut c_q = vec![0.0_f64; b * b];
    let mut c_g = vec![0.0_f64; b * b];
    for row in 0..n {
        let u_row = &u_flat[row * dim..(row + 1) * dim];
        let v_row = &v_flat[row * dim..(row + 1) * dim];
        for r in 0..b {
            let ur = u_row[indices[r]];
            let vr = v_row[indices[r]];
            for c in r..b {
                c_q[r * b + c] += ur * u_row[indices[c]];
                c_g[r * b + c] += vr * v_row[indices[c]];
            }
        }
    }
    for r in 0..b {
        for c in r..b {
            let vq = c_q[r * b + c] / denom;
            let vg = c_g[r * b + c] / denom;
            c_q[r * b + c] = vq;
            c_q[c * b + r] = vq;
            c_g[r * b + c] = vg;
            c_g[c * b + r] = vg;
        }
    }
    if !all_finite(&c_q) || !all_finite(&c_g) {
        return None;
    }

    // C_q^{1/2}
    let (evals_q, evecs_q) = symmetric_jacobi_eigen(c_q, b);
    let mut cq_half = vec![0.0_f64; b * b];
    for k in 0..b {
        let s = evals_q[k].max(1e-8).sqrt();
        let ev = &evecs_q[k];
        for i in 0..b {
            for j in i..b {
                let inc = s * ev[i] * ev[j];
                cq_half[i * b + j] += inc;
                if i != j {
                    cq_half[j * b + i] += inc;
                }
            }
        }
    }

    // T = C_q^{1/2} C_g C_q^{1/2}, then T^{-1/2}
    let t_mat = small_sym_sandwich(&cq_half, &c_g, b);
    let (evals_t, evecs_t) = symmetric_jacobi_eigen(t_mat, b);
    let mut t_inv_half = vec![0.0_f64; b * b];
    for k in 0..b {
        let inv_s = evals_t[k].max(1e-8).sqrt().recip();
        let ev = &evecs_t[k];
        for i in 0..b {
            for j in i..b {
                let inc = inv_s * ev[i] * ev[j];
                t_inv_half[i * b + j] += inc;
                if i != j {
                    t_inv_half[j * b + i] += inc;
                }
            }
        }
    }

    // M_B^{-1} = C_q^{1/2} T^{-1/2} C_q^{1/2}
    let m_inv_raw = small_sym_sandwich(&cq_half, &t_inv_half, b);
    let (evals_m, evecs_m) = symmetric_jacobi_eigen(m_inv_raw, b);

    let n_f = n as f64;
    let w = n_f / (n_f + 2.0 * (b as f64));
    let mut max_dev = 0.0_f64;
    let mut a_blk = vec![0.0_f64; b * b];
    for k in 0..b {
        let raw_lam = evals_m[k].max(1e-8);
        let lam = (w * raw_lam.ln())
            .exp()
            .clamp(LOW_RANK_EIG_MIN, LOW_RANK_EIG_MAX);
        max_dev = max_dev.max((lam - 1.0).abs());
        let ev = &evecs_m[k];
        for i in 0..b {
            for j in i..b {
                let inc = lam * ev[i] * ev[j];
                a_blk[i * b + j] += inc;
                if i != j {
                    a_blk[j * b + i] += inc;
                }
            }
        }
    }
    if max_dev < 0.05 || !all_finite(&a_blk) {
        return None;
    }

    // Exact lower-triangular Cholesky A_B = L L^T.
    let mut l_mat = vec![0.0_f64; b * b];
    for i in 0..b {
        for j in 0..=i {
            let mut sum = a_blk[i * b + j];
            for k in 0..j {
                sum -= l_mat[i * b + k] * l_mat[j * b + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-12 {
                    return None;
                }
                l_mat[i * b + i] = sum.sqrt();
            } else {
                l_mat[i * b + j] = sum / l_mat[j * b + j];
            }
        }
    }

    SpdBlock::from_lower_cholesky(indices, &l_mat)
}

/// Returns `+0.0` for every finite IEEE-754 `f64` and `NaN` for `±inf` or `NaN`,
/// enabling branchless SIMD finiteness checks without integer-domain crossings.
#[inline]
#[allow(clippy::eq_op)]
pub(crate) fn finite_zero(x: f64) -> f64 {
    x - x
}

/// Branchless SIMD finiteness check over a slice.
#[inline]
pub(crate) fn all_finite(xs: &[f64]) -> bool {
    simd::all_finite(xs)
}

/// Squared L2 norm of a slice (AVX2+FMA on `x86_64`, 4-way fallback elsewhere).
#[inline]
pub(crate) fn norm_sq_slice(v: &[f64]) -> f64 {
    simd::norm_sq(v)
}

/// SIMD `dst[i] += coeff * src[i]` kernel.
#[inline]
fn axpy_slice(dst: &mut [f64], coeff: f64, src: &[f64]) {
    simd::axpy(dst, coeff, src);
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
        let len = end - start;
        let x_blk = &x[start..end];
        simd::gemv_row_major_accum_strided(&basis_flat[start..], k, len, n, x_blk, &mut proj[..k]);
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
        simd::gemv_t_accum_strided(&basis_flat[start..], k, len, n, &coeff[..k], acc_blk);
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
        simd::gemv_row_major(basis_flat, k, n, out, &mut proj[..k]);
        let mut coeff = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
        for m in 0..k {
            coeff[m] = eig_coeff[m] * proj[m];
        }
        simd::gemv_t_accum_strided(basis_flat, k, n, n, &coeff[..k], out);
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
        simd::gemv_row_major_accum_strided(&basis_flat[start..], k, len, n, w_blk, &mut proj[..k]);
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
        simd::gemv_t_accum_strided(&basis_flat[start..], k, len, n, &coeff[..k], acc_blk);
        out[start..end].copy_from_slice(acc_blk);
        start = end;
    }
}

/// Geometric-mean step-size rescaling factor across a metric update:
/// `exp(mean(0.5 * (ln(old_inv_mass_i) - ln(new_inv_mass_i))))` generalized via
/// `exp(0.5 * (ln det(M_old^{-1}) - ln det(M_new^{-1})) / d)`.
#[allow(clippy::cast_precision_loss)]
#[inline]
#[must_use]
pub fn metric_scale_ratio(old_log_det: f64, new_log_det: f64, dim: usize) -> f64 {
    if dim == 0 || !old_log_det.is_finite() || !new_log_det.is_finite() {
        return 1.0;
    }
    let mean_half_diff = (0.5 * (old_log_det - new_log_det) / (dim as f64)).clamp(-10.0, 10.0);
    mean_half_diff.exp()
}

/// Symmetric eigendecomposition for small-to-medium `r x r` (`r <= 50`) matrices.
///
/// Dispatches to `numenomics_core::dense::symmetric_eigen` (Householder+QL) for `r < 32`,
/// `faer::linalg::evd::self_adjoint_evd` (`Par::Seq`) for `r >= 32`, and falls back to
/// classical Jacobi on non-finite inputs or solver failure.
///
/// Returns `(eigenvalues, eigenvectors_col_major)` sorted in descending eigenvalue order.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn symmetric_jacobi_eigen(a: Vec<f64>, r: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    if r == 0 {
        return (Vec::new(), Vec::new());
    }
    if r == 1 {
        return (vec![a[0]], vec![vec![1.0]]);
    }
    if all_finite(&a) {
        if r < 32 {
            let mut m = vec![0.0_f64; r * r];
            for i in 0..r {
                m[i * r + i] = a[i * r + i];
                for j in 0..i {
                    let s = f64::midpoint(a[i * r + j], a[j * r + i]);
                    m[i * r + j] = s;
                    m[j * r + i] = s;
                }
            }
            let mut w = vec![0.0_f64; r];
            let mut v = vec![0.0_f64; r * r];
            let mut work = vec![0.0_f64; 2 * r];
            if numenomics_core::dense::symmetric_eigen(&mut m, &mut w, &mut v, &mut work)
                && all_finite(&w)
                && all_finite(&v)
            {
                let mut evals = Vec::with_capacity(r);
                let mut evecs = Vec::with_capacity(r);
                // `symmetric_eigen` returns eigenvalues in ascending order; reverse for descending.
                for col in (0..r).rev() {
                    evals.push(w[col]);
                    evecs.push(v[col * r..(col + 1) * r].to_vec());
                }
                return (evals, evecs);
            }
        } else {
            let mat = Mat::from_fn(r, r, |i, j| {
                if i >= j {
                    f64::midpoint(a[i * r + j], a[j * r + i])
                } else {
                    0.0
                }
            });
            if let Some((vals, u)) = sym_evd_seq(&mat) {
                let mut order: Vec<usize> = (0..r).collect();
                order.sort_by(|&i, &j| vals[j].total_cmp(&vals[i]));
                let mut evals = Vec::with_capacity(r);
                let mut evecs = Vec::with_capacity(r);
                for col in order {
                    evals.push(vals[col]);
                    let mut vec_col = Vec::with_capacity(r);
                    for row in 0..r {
                        vec_col.push(u[(row, col)]);
                    }
                    evecs.push(vec_col);
                }
                return (evals, evecs);
            }
        }
    }
    symmetric_jacobi_eigen_fallback(a, r)
}

#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn symmetric_jacobi_eigen_fallback(mut a: Vec<f64>, r: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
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
                let proj = simd::dot(&cand, prev);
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

    // 8 SIMD-accelerated block power iterations on (W^T W) via deterministic zero-copy `faer` GEMM.
    let w_mat = faer::MatRef::from_row_major_slice(rows_flat, n_rows, dim);
    let mut q_mat = Mat::from_fn(dim, rank, |c, j| q_basis[j * dim + c]);
    let mut z_mat = Mat::zeros(n_rows, rank);
    let mut y_mat = Mat::zeros(dim, rank);

    for _iter in 0..8 {
        // Z = W * Q  (n_rows x rank)
        faer::linalg::matmul::matmul(
            z_mat.as_mut(),
            faer::Accum::Replace,
            w_mat,
            q_mat.as_ref(),
            1.0,
            faer::Par::Seq,
        );
        // Y = W^T * Z  (dim x rank)
        faer::linalg::matmul::matmul(
            y_mat.as_mut(),
            faer::Accum::Replace,
            w_mat.transpose(),
            z_mat.as_ref(),
            1.0,
            faer::Par::Seq,
        );

        // Copy columns of Y into contiguous row-major `q_basis` and orthonormalize via double MGS.
        for j in 0..rank {
            let dst = &mut q_basis[j * dim..(j + 1) * dim];
            for c in 0..dim {
                dst[c] = y_mat[(c, j)];
            }
        }
        let mut ok_count = 0_usize;
        for col in 0..rank {
            let (accepted, rest) = q_basis.split_at_mut(col * dim);
            let cur = &mut rest[..dim];
            for _pass in 0..2 {
                for prev_idx in 0..ok_count {
                    let prev = &accepted[prev_idx * dim..(prev_idx + 1) * dim];
                    let proj = simd::dot(cur, prev);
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
                    let (dst_part, src_part) = q_basis.split_at_mut(col * dim);
                    dst_part[ok_count * dim..(ok_count + 1) * dim]
                        .copy_from_slice(&src_part[..dim]);
                }
                ok_count += 1;
            }
        }
        if ok_count < rank {
            break;
        }
        for j in 0..rank {
            let src = &q_basis[j * dim..(j + 1) * dim];
            for c in 0..dim {
                q_mat[(c, j)] = src[c];
            }
        }
    }

    let r_final = rank;

    // Final projection Z = W * Q and small r_final x r_final C = Z^T Z / (n - 1).
    faer::linalg::matmul::matmul(
        z_mat.as_mut(),
        faer::Accum::Replace,
        w_mat,
        q_mat.as_ref(),
        1.0,
        faer::Par::Seq,
    );

    let denom = (n_rows - 1) as f64;
    let mut cov_mat = Mat::zeros(r_final, r_final);
    faer::linalg::matmul::matmul(
        cov_mat.as_mut(),
        faer::Accum::Replace,
        z_mat.transpose(),
        z_mat.as_ref(),
        denom.recip(),
        faer::Par::Seq,
    );
    simd::vzeroupper();
    let mut cov_small = vec![0.0_f64; r_final * r_final];
    for i in 0..r_final {
        for j in i..r_final {
            let val = f64::midpoint(cov_mat[(i, j)], cov_mat[(j, i)]);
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

/// Generalized momentum-sum U-turn criterion (Betancourt 2017; Stan / `nuts-rs`):
/// with cumulative momentum sum `rho = sum_{i in subtree} p_i`,
/// returns `rho . (M^{-1} p_minus) >= 0 && rho . (M^{-1} p_plus) >= 0`.
///
/// Strictly invariant under orbit reversal `(rho, p_minus, p_plus) -> (-rho, -p_plus, -p_minus)`.
/// Executes in `O(k d)` time with zero heap allocations.
#[cfg(test)]
#[inline]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn no_u_turn_rho(rho: &[f64], p_minus: &[f64], p_plus: &[f64], metric: &LowRankDiagMetric) -> bool {
    let n = rho.len();
    assert_eq!(p_minus.len(), n);
    assert_eq!(p_plus.len(), n);
    assert_eq!(metric.inv_mass_diag.len(), n);
    let r_sl = &rho[..n];
    let p_lo = &p_minus[..n];
    let p_hi = &p_plus[..n];

    if let Some(dc) = &metric.dense {
        let mut m_inv_rho = [0.0_f64; MAX_DENSE_SPD_DIM];
        let v = &mut m_inv_rho[..n];
        simd::gemv_row_major(&dc.inv_mass_full, n, n, r_sl, v);
        let (dot_minus, dot_plus) = simd::dot2(v, p_lo, p_hi);
        return dot_minus >= 0.0 && dot_plus >= 0.0;
    }

    if let Some(pl) = &metric.plate {
        let mut v_buf = vec![0.0_f64; n];
        pl.apply_inv_mass_scaled(r_sl, &metric.sqrt_inv_mass[..n], &mut v_buf);
        let (dot_minus, dot_plus) = simd::dot2(&v_buf, p_lo, p_hi);
        return dot_minus >= 0.0 && dot_plus >= 0.0;
    }

    if metric.is_diagonal() {
        let (dot_minus, dot_plus) = simd::diag_uturn_dots(r_sl, p_lo, p_hi, &metric.inv_mass_diag);
        return dot_minus >= 0.0 && dot_plus >= 0.0;
    }

    let k = metric.basis.len();
    let scales = &metric.sqrt_inv_mass[..n];
    if k == 0 {
        let (mut dot_minus, mut dot_plus) =
            simd::diag_uturn_dots(r_sl, p_lo, p_hi, &metric.inv_mass_diag);
        for blk in &metric.blocks {
            let b = blk.indices.len();
            let mut d_rt = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut d_pm = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut d_pp = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_rt = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_pm = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_pp = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            for (r, &idx) in blk.indices.iter().enumerate() {
                let si = scales[idx];
                d_rt[r] = si * r_sl[idx];
                d_pm[r] = si * p_lo[idx];
                d_pp[r] = si * p_hi[idx];
            }
            for j in 0..b {
                let dr = d_rt[j];
                let dm = d_pm[j];
                let dp = d_pp[j];
                let row = j * b;
                for i in 0..=j {
                    let lji = blk.chol_inv_mass[row + i];
                    lt_rt[i] += lji * dr;
                    lt_pm[i] += lji * dm;
                    lt_pp[i] += lji * dp;
                }
            }
            for i in 0..b {
                dot_minus += lt_rt[i] * lt_pm[i] - d_rt[i] * d_pm[i];
                dot_plus += lt_rt[i] * lt_pp[i] - d_rt[i] * d_pp[i];
            }
        }
        return dot_minus >= 0.0 && dot_plus >= 0.0;
    }
    let basis_flat = &metric.basis_flat[..k * n];
    let mut dot_minus = 0.0_f64;
    let mut dot_plus = 0.0_f64;
    let mut proj_rt = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    let mut proj_minus = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];
    let mut proj_plus = [0.0_f64; MAX_LOW_RANK_DIRECTIONS];

    let mut w_rt_buf = [0.0_f64; LR_TILE];
    let mut w_minus_buf = [0.0_f64; LR_TILE];
    let mut w_plus_buf = [0.0_f64; LR_TILE];
    let mut start = 0;
    while start < n {
        let end = (start + LR_TILE).min(n);
        let len = end - start;
        let w_rt = &mut w_rt_buf[..len];
        let w_minus = &mut w_minus_buf[..len];
        let w_plus = &mut w_plus_buf[..len];
        let (s_c, s_r) = scales[start..end].as_chunks::<4>();
        let (r_c, r_r) = r_sl[start..end].as_chunks::<4>();
        let (p_lo_c, p_lo_r) = p_lo[start..end].as_chunks::<4>();
        let (p_hi_c, p_hi_r) = p_hi[start..end].as_chunks::<4>();
        let (wrt_c, wrt_r) = w_rt.as_chunks_mut::<4>();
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
        for ((((((xs, xr), xpm), xpp), xwrt), xwm), xwp) in s_c
            .iter()
            .zip(r_c)
            .zip(p_lo_c)
            .zip(p_hi_c)
            .zip(wrt_c.iter_mut())
            .zip(w_lo_c.iter_mut())
            .zip(w_hi_c.iter_mut())
        {
            let d0 = xs[0] * xr[0];
            let d1 = xs[1] * xr[1];
            let d2 = xs[2] * xr[2];
            let d3 = xs[3] * xr[3];
            let m0 = xs[0] * xpm[0];
            let m1 = xs[1] * xpm[1];
            let m2 = xs[2] * xpm[2];
            let m3 = xs[3] * xpm[3];
            let p0 = xs[0] * xpp[0];
            let p1 = xs[1] * xpp[1];
            let p2 = xs[2] * xpp[2];
            let p3 = xs[3] * xpp[3];
            xwrt[0] = d0;
            xwrt[1] = d1;
            xwrt[2] = d2;
            xwrt[3] = d3;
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
        for ((((((&si, &ri), &pmi), &ppi), ort), om), op) in s_r
            .iter()
            .zip(r_r)
            .zip(p_lo_r)
            .zip(p_hi_r)
            .zip(wrt_r.iter_mut())
            .zip(w_lo_r.iter_mut())
            .zip(w_hi_r.iter_mut())
        {
            let dv = si * ri;
            let mv = si * pmi;
            let pv = si * ppi;
            *ort = dv;
            *om = mv;
            *op = pv;
            dmt += dv * mv;
            dpt += dv * pv;
        }
        dot_minus += ((dm0 + dm1) + (dm2 + dm3)) + dmt;
        dot_plus += ((dp0 + dp1) + (dp2 + dp3)) + dpt;

        for m in 0..k {
            let (art, am, ap) = simd::dot3(
                &basis_flat[m * n + start..m * n + end],
                w_rt,
                w_minus,
                w_plus,
            );
            proj_rt[m] += art;
            proj_minus[m] += am;
            proj_plus[m] += ap;
        }
        start = end;
    }
    if !metric.blocks.is_empty() {
        for blk in &metric.blocks {
            let b = blk.indices.len();
            let mut d_rt = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut d_pm = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut d_pp = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_rt = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_pm = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            let mut lt_pp = [0.0_f64; MAX_SPD_BLOCK_SIZE];
            for (r, &idx) in blk.indices.iter().enumerate() {
                let si = scales[idx];
                d_rt[r] = si * r_sl[idx];
                d_pm[r] = si * p_lo[idx];
                d_pp[r] = si * p_hi[idx];
            }
            for i in 0..b {
                let mut srt = 0.0_f64;
                let mut spm = 0.0_f64;
                let mut spp = 0.0_f64;
                for j in i..b {
                    let lji = blk.chol_inv_mass[j * b + i];
                    srt += lji * d_rt[j];
                    spm += lji * d_pm[j];
                    spp += lji * d_pp[j];
                }
                lt_rt[i] = srt;
                lt_pm[i] = spm;
                lt_pp[i] = spp;
                dot_minus += srt * spm - d_rt[i] * d_pm[i];
                dot_plus += srt * spp - d_rt[i] * d_pp[i];
            }
            for m in 0..k {
                let u_m = &basis_flat[m * n..(m + 1) * n];
                let mut drt = 0.0_f64;
                let mut dpm = 0.0_f64;
                let mut dpp = 0.0_f64;
                for (r, &idx) in blk.indices.iter().enumerate() {
                    let u_idx = u_m[idx];
                    drt += u_idx * (lt_rt[r] - d_rt[r]);
                    dpm += u_idx * (lt_pm[r] - d_pm[r]);
                    dpp += u_idx * (lt_pp[r] - d_pp[r]);
                }
                proj_rt[m] += drt;
                proj_minus[m] += dpm;
                proj_plus[m] += dpp;
            }
        }
    }
    for m in 0..k {
        let d = metric.eig_delta[m] * proj_rt[m];
        dot_minus += d * proj_minus[m];
        dot_plus += d * proj_plus[m];
    }
    dot_minus >= 0.0 && dot_plus >= 0.0
}

/// Full merged + cross-boundary generalized U-turn check on `(left, right)` subtrees.
///
/// - Diagonal metrics (`vel`-free): single-pass fused `simd::diag_uturn_dots_sum` directly over
///   momenta (`p`) and `inv_mass_diag` with zero `vel` buffer and zero `p_sum_tmp` writes.
/// - Non-diagonal metrics: single-pass fused `simd::dot2_sum` over precomputed cached velocities
///   `v = M^{-1} p` (`O(d)` SIMD, zero GEMVs, zero `p_sum_tmp` writes).
#[inline]
#[allow(clippy::similar_names)]
fn check_merged_no_u_turn(
    pool: &OrbitPool,
    metric: &LowRankDiagMetric,
    left: OrbitSpan<'_>,
    right: OrbitSpan<'_>,
    check_cross: bool,
) -> bool {
    if metric.is_diagonal() {
        let inv_mass = &metric.inv_mass_diag;
        let straight = |a: &[f64], b: &[f64], from: OrbitId, to: OrbitId| {
            let (dm, dp) = simd::diag_uturn_dots_sum(a, b, pool.p(from), pool.p(to), inv_mass);
            !(dm < 0.0 || dp < 0.0)
        };
        straight(left.p_sum, right.p_sum, left.minus, right.plus)
            && (!check_cross
                || straight(left.p_sum, pool.p(right.minus), left.minus, right.minus)
                    && straight(pool.p(left.plus), right.p_sum, left.plus, right.plus))
    } else {
        let straight = |a: &[f64], b: &[f64], from: OrbitId, to: OrbitId| {
            let (dm, dp) = simd::dot2_sum(a, b, pool.vel(from), pool.vel(to));
            !(dm < 0.0 || dp < 0.0)
        };
        straight(left.p_sum, right.p_sum, left.minus, right.plus)
            && (!check_cross
                || straight(left.p_sum, pool.p(right.minus), left.minus, right.minus)
                    && straight(pool.p(left.plus), right.p_sum, left.plus, right.plus))
    }
}

/// Edges and summed momentum of a stretch of orbit.
#[derive(Clone, Copy)]
struct OrbitSpan<'a> {
    minus: OrbitId,
    plus: OrbitId,
    p_sum: &'a [f64],
}

impl SubTree {
    fn span(&self) -> OrbitSpan<'_> {
        OrbitSpan {
            minus: self.minus,
            plus: self.plus,
            p_sum: &self.p_sum,
        }
    }
}

/// Compact handle into [`OrbitPool`]'s contiguous flat slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OrbitId(u32);

/// Scalar metadata and non-atomic reference count for one [`OrbitPool`] slot.
#[derive(Clone, Copy, Debug)]
struct OrbitMeta {
    lp: f64,
    h: f64,
    log_path: f64,
    refcount: u32,
}

/// Flat-slab, non-atomic reference-counted arena for NUTS orbit endpoints and proposals.
///
/// Every slot packs `[theta | p | grad]` (diagonal `vel`-free mode, `stride = 3 * dim`) or
/// `[theta | p | grad | vel]` (non-diagonal mode, `stride = 4 * dim`) contiguously into one
/// reusable `Vec<f64>` slab, eliminating per-point `Arc` atomic refcounts and scattered
/// `Vec<f64>` heap allocations.
#[derive(Debug)]
struct OrbitPool {
    dim: usize,
    store_vel: bool,
    stride: usize,
    slab: Vec<f64>,
    meta: Vec<OrbitMeta>,
    free: Vec<u32>,
}

impl OrbitPool {
    fn new(dim: usize, store_vel: bool, max_tree_depth: usize) -> Self {
        let stride = dim * if store_vel { 4 } else { 3 };
        // Pre-reserve enough slots for a full binary tree (`3 * depth + 8`) in one allocation.
        let initial_cap = max_tree_depth.saturating_mul(3).saturating_add(8);
        let mut pool = Self {
            dim,
            store_vel,
            stride,
            slab: Vec::with_capacity(initial_cap.saturating_mul(stride)),
            meta: Vec::with_capacity(initial_cap),
            free: Vec::with_capacity(initial_cap),
        };
        let _sentinel = pool.alloc();
        pool
    }

    /// Reconfigure `store_vel` when a chain switches between diagonal and non-diagonal metrics.
    fn reset_with_vel(&mut self, store_vel: bool) -> OrbitId {
        self.store_vel = store_vel;
        self.stride = self.dim * if store_vel { 4 } else { 3 };
        self.slab.clear();
        self.meta.clear();
        self.free.clear();
        self.alloc()
    }

    /// Allocate a fresh slot with `refcount == 1`.
    #[inline]
    fn alloc(&mut self) -> OrbitId {
        if let Some(id) = self.free.pop() {
            let m = &mut self.meta[id as usize];
            debug_assert_eq!(m.refcount, 0);
            m.refcount = 1;
            return OrbitId(id);
        }
        #[allow(clippy::cast_possible_truncation)]
        let id = self.meta.len() as u32;
        self.slab.resize(self.slab.len() + self.stride, 0.0);
        self.meta.push(OrbitMeta {
            lp: f64::NEG_INFINITY,
            h: f64::INFINITY,
            log_path: 0.0,
            refcount: 1,
        });
        OrbitId(id)
    }

    #[inline]
    fn retain(&mut self, id: OrbitId) {
        let m = &mut self.meta[id.0 as usize];
        debug_assert!(m.refcount > 0);
        m.refcount += 1;
    }

    #[inline]
    fn release(&mut self, id: OrbitId) {
        let m = &mut self.meta[id.0 as usize];
        debug_assert!(m.refcount > 0);
        m.refcount -= 1;
        if m.refcount == 0 {
            self.free.push(id.0);
        }
    }

    /// Point `slot` at `state`, updating non-atomic refcounts and recycling dead slots.
    #[inline]
    fn assign(&mut self, slot: &mut OrbitId, state: OrbitId) {
        let old = *slot;
        if old == state {
            return;
        }
        self.retain(state);
        *slot = state;
        self.release(old);
    }

    /// Move an already-owned (`refcount >= 1`) `owned` handle into `slot` without an extra
    /// retain/release pair.
    #[inline]
    fn move_into(&mut self, slot: &mut OrbitId, owned: OrbitId) {
        let old = core::mem::replace(slot, owned);
        self.release(old);
    }

    /// Assign an owned (`refcount == 1`) leaf `owned` to all three subtree slots `(a, b, c)`.
    #[inline]
    fn set_triple(&mut self, a: &mut OrbitId, b: &mut OrbitId, c: &mut OrbitId, owned: OrbitId) {
        let old_a = core::mem::replace(a, owned);
        let old_b = core::mem::replace(b, owned);
        let old_c = core::mem::replace(c, owned);
        self.meta[owned.0 as usize].refcount += 2;
        self.release(old_a);
        self.release(old_b);
        self.release(old_c);
    }

    #[inline]
    fn meta(&self, id: OrbitId) -> OrbitMeta {
        self.meta[id.0 as usize]
    }

    #[inline]
    fn set_meta(&mut self, id: OrbitId, lp: f64, h: f64, log_path: f64) {
        let m = &mut self.meta[id.0 as usize];
        m.lp = lp;
        m.h = h;
        m.log_path = log_path;
    }

    #[inline]
    fn theta(&self, id: OrbitId) -> &[f64] {
        let base = (id.0 as usize) * self.stride;
        &self.slab[base..base + self.dim]
    }

    #[inline]
    fn p(&self, id: OrbitId) -> &[f64] {
        let base = (id.0 as usize) * self.stride + self.dim;
        &self.slab[base..base + self.dim]
    }

    #[inline]
    fn grad(&self, id: OrbitId) -> &[f64] {
        let base = (id.0 as usize) * self.stride + 2 * self.dim;
        &self.slab[base..base + self.dim]
    }

    #[inline]
    fn vel(&self, id: OrbitId) -> &[f64] {
        debug_assert!(self.store_vel);
        let base = (id.0 as usize) * self.stride + 3 * self.dim;
        &self.slab[base..base + self.dim]
    }

    #[inline]
    #[allow(clippy::type_complexity)]
    fn slot_mut(
        &mut self,
        id: OrbitId,
    ) -> (&mut [f64], &mut [f64], &mut [f64], Option<&mut [f64]>) {
        let dim = self.dim;
        let base = (id.0 as usize) * self.stride;
        let slice = &mut self.slab[base..base + self.stride];
        let (theta, rest) = slice.split_at_mut(dim);
        let (p, rest) = rest.split_at_mut(dim);
        let (grad, vel_rest) = rest.split_at_mut(dim);
        let vel = if self.store_vel {
            Some(&mut vel_rest[..dim])
        } else {
            None
        };
        (theta, p, grad, vel)
    }

    /// Borrow `(p, vel)` of a non-diagonal slot simultaneously without copying.
    #[inline]
    fn p_and_vel_mut(&mut self, id: OrbitId) -> (&[f64], &mut [f64]) {
        debug_assert!(self.store_vel);
        let dim = self.dim;
        let base = (id.0 as usize) * self.stride;
        let slice = &mut self.slab[base..base + self.stride];
        let (_, rest) = slice.split_at_mut(dim);
        let (p, rest) = rest.split_at_mut(dim);
        let (_, vel) = rest.split_at_mut(dim);
        (p, &mut vel[..dim])
    }

    /// Disjoint borrow of immutable `src` and mutable `dst` slots inside the flat slab.
    #[inline]
    fn split_pair_mut(&mut self, src: OrbitId, dst: OrbitId) -> (&[f64], &mut [f64]) {
        assert_ne!(src, dst);
        let s = self.stride;
        let i = src.0 as usize;
        let j = dst.0 as usize;
        if i < j {
            let (lo, hi) = self.slab.split_at_mut(j * s);
            (&lo[i * s..(i + 1) * s], &mut hi[..s])
        } else {
            let (lo, hi) = self.slab.split_at_mut(i * s);
            (&hi[..s], &mut lo[j * s..(j + 1) * s])
        }
    }
}

/// Subtree of the recursive multinomial NUTS construction (reused across steps).
#[derive(Debug)]
struct SubTree {
    minus: OrbitId,
    plus: OrbitId,
    prop: OrbitId,
    p_sum: Vec<f64>,
    min_h: f64,
    max_h: f64,
    log_sum_weight: f64,
    valid: bool,
    divergent: bool,
    sum_alpha: f64,
    n_alpha: usize,
}

impl SubTree {
    fn new(dim: usize, pool: &mut OrbitPool, origin: OrbitId) -> Self {
        pool.retain(origin);
        pool.retain(origin);
        pool.retain(origin);
        Self {
            minus: origin,
            plus: origin,
            prop: origin,
            p_sum: vec![0.0; dim],
            min_h: f64::INFINITY,
            max_h: f64::NEG_INFINITY,
            log_sum_weight: f64::NEG_INFINITY,
            valid: false,
            divergent: false,
            sum_alpha: 0.0,
            n_alpha: 0,
        }
    }

    fn reset_handles(&mut self, pool: &mut OrbitPool, origin: OrbitId) {
        pool.retain(origin);
        pool.retain(origin);
        pool.retain(origin);
        self.minus = origin;
        self.plus = origin;
        self.prop = origin;
    }
}

/// Reusable per-chain NUTS scratch buffers eliminating per-leapfrog and per-draw heap allocations.
#[derive(Debug)]
struct NutsWorkspace {
    p0: Vec<f64>,
    p_half: Vec<f64>,
    theta_new: Vec<f64>,
    grad_new: Vec<f64>,
    p_new: Vec<f64>,
    vel_new: Vec<f64>,
    walnuts_q: Vec<f64>,
    walnuts_p: Vec<f64>,
    walnuts_g: Vec<f64>,
    walnuts_q_next: Vec<f64>,
    walnuts_p_next: Vec<f64>,
    walnuts_g_next: Vec<f64>,
    vel: Vec<f64>,
    p_sum: Vec<f64>,
    pool: OrbitPool,
    /// Point the next step starts from.
    start: OrbitId,
    /// Edges of the main orbit.
    minus: OrbitId,
    plus: OrbitId,
    n_walnuts_reversibility_rejects: u64,
    hit_max_treedepth: bool,
    subdivided: bool,
    cur_sub: SubTree,
    first_stack: Vec<SubTree>,
}

impl NutsWorkspace {
    fn new(dim: usize, max_tree_depth: usize) -> Self {
        let mut pool = OrbitPool::new(dim, false, max_tree_depth);
        let origin = OrbitId(0);
        // `origin` starts with refcount == 1 (used for `start`); retain for `minus` and `plus`.
        pool.retain(origin);
        pool.retain(origin);
        let cur_sub = SubTree::new(dim, &mut pool, origin);
        let first_stack = (0..max_tree_depth)
            .map(|_| SubTree::new(dim, &mut pool, origin))
            .collect();
        Self {
            p0: vec![0.0; dim],
            p_half: vec![0.0; dim],
            theta_new: vec![0.0; dim],
            grad_new: vec![0.0; dim],
            p_new: vec![0.0; dim],
            vel_new: Vec::new(),
            walnuts_q: Vec::new(),
            walnuts_p: Vec::new(),
            walnuts_g: Vec::new(),
            walnuts_q_next: Vec::new(),
            walnuts_p_next: Vec::new(),
            walnuts_g_next: Vec::new(),
            vel: vec![0.0; dim],
            p_sum: vec![0.0; dim],
            pool,
            start: origin,
            minus: origin,
            plus: origin,
            n_walnuts_reversibility_rejects: 0,
            hit_max_treedepth: false,
            subdivided: false,
            cur_sub,
            first_stack,
        }
    }

    /// Ensure the flat-slab pool's `vel` storage matches `metric.is_diagonal()`.
    #[inline]
    fn ensure_pool_for_metric(&mut self, metric: &LowRankDiagMetric) {
        let need_vel = !metric.is_diagonal();
        if self.pool.store_vel != need_vel {
            let origin = self.pool.reset_with_vel(need_vel);
            self.pool.retain(origin);
            self.pool.retain(origin);
            self.start = origin;
            self.minus = origin;
            self.plus = origin;
            self.cur_sub.reset_handles(&mut self.pool, origin);
            for sub in &mut self.first_stack {
                sub.reset_handles(&mut self.pool, origin);
            }
        }
    }

    /// Ensure `first_stack` can accommodate trees up to `max_tree_depth`.
    #[inline]
    fn ensure_tree_depth(&mut self, max_tree_depth: usize) {
        if max_tree_depth > self.first_stack.len() {
            let dim = self.pool.dim;
            let origin = self.start;
            while self.first_stack.len() < max_tree_depth {
                self.first_stack
                    .push(SubTree::new(dim, &mut self.pool, origin));
            }
        }
    }

    /// Start the next step from a new point filled by `fill`, returning `(lp, h, log_path)`.
    fn start_from(
        &mut self,
        fill: impl FnOnce(&mut [f64], &mut [f64], &mut [f64], Option<&mut [f64]>) -> (f64, f64, f64),
    ) {
        let id = self.pool.alloc();
        let (theta, p, grad, vel) = self.pool.slot_mut(id);
        let (lp, h, log_path) = fill(theta, p, grad, vel);
        self.pool.set_meta(id, lp, h, log_path);
        self.pool.move_into(&mut self.start, id);
    }

    /// Lazily allocate WALNUTS micro-stepping scratch buffers on first `k > 0` subdivision.
    #[cold]
    fn ensure_walnuts_scratch(&mut self, need_vel: bool) {
        let dim = self.pool.dim;
        if self.walnuts_q.len() != dim {
            self.walnuts_q.resize(dim, 0.0);
            self.walnuts_p.resize(dim, 0.0);
            self.walnuts_g.resize(dim, 0.0);
            self.walnuts_q_next.resize(dim, 0.0);
            self.walnuts_p_next.resize(dim, 0.0);
            self.walnuts_g_next.resize(dim, 0.0);
        }
        if need_vel && self.vel_new.len() != dim {
            self.vel_new.resize(dim, 0.0);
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
        if !simd::leapfrog_diag_kick_drift(
            theta,
            p,
            grad,
            &metric.inv_mass_diag[..dim],
            half_eps,
            eps,
            p_half,
            theta_new,
        ) {
            return Ok(None);
        }
    } else {
        if !simd::affine_update_checked(p, grad, half_eps, p_half, false) {
            return Ok(None);
        }
        metric.apply_inv_mass(p_half, vel);
        if !simd::affine_update_checked(theta, vel, eps, theta_new, false) {
            return Ok(None);
        }
    }

    match eval.log_density_grad_checked_caller(theta_new, grad_new) {
        Ok(EvalOutcome::Finite(lp_new)) => {
            if !lp_new.is_finite() {
                return Ok(None);
            }
            if !simd::affine_update_checked(p_half, grad_new, half_eps, p_new, true) {
                return Ok(None);
            }
            Ok(Some(lp_new))
        }
        Ok(EvalOutcome::OutsideSupport)
        | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => Ok(None),
        Err(fatal) => Err(fatal),
    }
}

/// Optimal 2-stage minimum-norm symmetric splitting constant
/// (Omelyan–Mryglod–Folk 2002 / Blanes–Casas–Sanz-Serna 2014).
const LAMBDA_MN2: f64 = 0.193_183_327_503_783_6;

/// Exact deterministic WALNUTS micro-step outcome matching [`walnuts_leapfrog_step_with_h`]
/// when `level_rng` is `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WalnutsDeterministicVerdict {
    /// Step accepted at dyadic level `k`.
    Accepted,
    /// Rejected because a coarser reverse trial fell within `tol`.
    ReversibilityRejected,
    /// Forward error exceeded `tol` while `k < k_max`; subdivide finer.
    ContinueFiner,
}

/// Shared zero-overhead symmetric energy-error bound `abs_diff <= max_dh`.
///
/// Called by both the NUTS hot path ([`walnuts_energy_guard_f64`]) and the offline
/// integer-scaled Lean↔Rust differential checker ([`walnuts_energy_guard_int`]).
#[inline]
#[must_use]
pub fn walnuts_energy_within_bound<T: PartialOrd + Copy>(abs_diff: T, max_dh: T) -> bool {
    abs_diff <= max_dh
}

/// Production symmetric energy-error guard `|h_end - h_start| <= max_dh` for `f64`
/// Hamiltonian states (returns `false` on any non-finite energy or difference).
#[inline]
#[must_use]
pub fn walnuts_energy_guard_f64(h_start: f64, h_end: f64, max_dh: f64) -> bool {
    let step_delta_h = h_end - h_start;
    h_start.is_finite()
        && h_end.is_finite()
        && max_dh.is_finite()
        && step_delta_h.is_finite()
        && walnuts_energy_within_bound(step_delta_h.abs(), max_dh)
}

/// Overflow-free integer-scaled symmetric energy-error guard `|h_end - h_start| <= max_dh`,
/// sharing the exact [`walnuts_energy_within_bound`] comparator used on the NUTS hot path.
#[inline]
#[must_use]
pub fn walnuts_energy_guard_int(h_start: i64, h_end: i64, max_dh: u64) -> bool {
    walnuts_energy_within_bound(h_end.abs_diff(h_start), max_dh)
}

/// Shared zero-overhead deterministic WALNUTS forward-subdivision decision (`k < k_max && fwd_err > tol`).
///
/// Called directly inside [`walnuts_leapfrog_step_with_h`] and [`walnuts_deterministic_step`].
#[inline]
#[must_use]
pub fn walnuts_should_continue_finer<T: PartialOrd + Copy>(
    k: usize,
    k_max: usize,
    fwd_err: T,
    tol: T,
) -> bool {
    k < k_max && fwd_err > tol
}

/// Shared zero-overhead deterministic WALNUTS reverse-trial rejection decision (`rev_err <= tol`).
///
/// Called directly inside [`walnuts_leapfrog_step_with_h`] and [`walnuts_deterministic_step`].
#[inline]
#[must_use]
pub fn walnuts_reverse_trial_rejects<T: PartialOrd + Copy>(rev_err: T, tol: T) -> bool {
    rev_err <= tol
}

/// Shared deterministic WALNUTS micro-step verdict at dyadic level `k <= k_max`,
/// delegating to the exact production [`walnuts_should_continue_finer`] and
/// [`walnuts_reverse_trial_rejects`] helpers.
#[inline]
#[must_use]
pub fn walnuts_deterministic_step<T: PartialOrd + Copy>(
    k: usize,
    k_max: usize,
    fwd_err: T,
    tol: T,
    rev_errors: &[Option<T>],
) -> WalnutsDeterministicVerdict {
    if walnuts_should_continue_finer(k, k_max, fwd_err, tol) {
        WalnutsDeterministicVerdict::ContinueFiner
    } else if rev_errors
        .iter()
        .any(|e| matches!(*e, Some(err) if walnuts_reverse_trial_rejects(err, tol)))
    {
        WalnutsDeterministicVerdict::ReversibilityRejected
    } else {
        WalnutsDeterministicVerdict::Accepted
    }
}

/// Shared zero-overhead production admission gate for [`SymplecticIntegrator::OmelyanMn2`],
/// called both by [`validate_nuts_config`] and the offline Lean↔Rust differential checker
/// (`NumenomicsPlan.DiffRef.checkOmelyanMn2Gate`).
#[inline]
#[must_use]
#[allow(clippy::fn_params_excessive_bools)]
pub const fn check_omelyan_mn2_production_gate(
    frozen_in_production: bool,
    symmetric_dh_guard: bool,
    max_dh_positive: bool,
    num_steps: usize,
    stage_weights_sum_unity: bool,
    smooth_target: bool,
) -> bool {
    frozen_in_production
        && symmetric_dh_guard
        && max_dh_positive
        && num_steps >= 1
        && stage_weights_sum_unity
        && smooth_target
}

/// Execute one 2-stage Blanes–Casas–Sanz-Serna / Omelyan MN2 symmetric symplectic step
/// in-place with signed step `h = dir * eps` and zero heap allocations (2 gradient evaluations).
///
/// Splitting:
/// 1. Kick `p += LAMBDA_MN2 * h * grad`
/// 2. Drift `q += 0.5 * h * M^{-1} p`
/// 3. Eval `grad_mid = grad(q)`
/// 4. Kick `p += (1.0 - 2.0 * LAMBDA_MN2) * h * grad_mid`
/// 5. Drift `q += 0.5 * h * M^{-1} p`
/// 6. Eval `grad_end = grad(q)`
/// 7. Kick `p += LAMBDA_MN2 * h * grad_end`
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn omelyan_mn2_step_in_place<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    grad: &[f64],
    metric: &LowRankDiagMetric,
    h: f64,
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

    let k1 = LAMBDA_MN2 * h;
    let k2 = (1.0 - 2.0 * LAMBDA_MN2) * h;
    let half_h = 0.5 * h;
    let is_diag = metric.is_diagonal();

    // Stage 1 (kick) + Stage 2 (half-drift).
    if is_diag {
        if !simd::leapfrog_diag_kick_drift(
            theta,
            p,
            grad,
            &metric.inv_mass_diag[..dim],
            k1,
            half_h,
            p_half,
            theta_new,
        ) {
            return Ok(None);
        }
    } else {
        if !simd::affine_update_checked(p, grad, k1, p_half, false) {
            return Ok(None);
        }
        metric.apply_inv_mass(p_half, vel);
        if !simd::affine_update_checked(theta, vel, half_h, theta_new, false) {
            return Ok(None);
        }
    }

    // Stage 3: evaluate midpoint gradient.
    match eval.log_density_grad_checked_caller(theta_new, grad_new) {
        Ok(EvalOutcome::Finite(lp_mid)) => {
            if !lp_mid.is_finite() {
                return Ok(None);
            }
        }
        Ok(EvalOutcome::OutsideSupport)
        | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
            return Ok(None);
        }
        Err(fatal) => return Err(fatal),
    }

    // Stage 4 (mid-kick) + Stage 5 (second half-drift).
    if is_diag {
        let inv_mass = &metric.inv_mass_diag[..dim];
        let mut nan_acc = 0.0_f64;
        for i in 0..dim {
            let g_mid = grad_new[i];
            let p2 = p_half[i] + k2 * g_mid;
            let q2 = theta_new[i] + half_h * inv_mass[i] * p2;
            p_half[i] = p2;
            theta_new[i] = q2;
            nan_acc += finite_zero(g_mid) + finite_zero(p2) + finite_zero(q2);
        }
        if !nan_acc.is_finite() {
            return Ok(None);
        }
    } else {
        let mut nan_acc = 0.0_f64;
        for i in 0..dim {
            let g_mid = grad_new[i];
            let p2 = p_half[i] + k2 * g_mid;
            p_half[i] = p2;
            nan_acc += finite_zero(g_mid) + finite_zero(p2);
        }
        if !nan_acc.is_finite() {
            return Ok(None);
        }
        metric.apply_inv_mass(p_half, vel);
        let mut nan_q = 0.0_f64;
        for i in 0..dim {
            let q2 = theta_new[i] + half_h * vel[i];
            theta_new[i] = q2;
            nan_q += finite_zero(q2);
        }
        if !nan_q.is_finite() {
            return Ok(None);
        }
    }

    // Stage 6 (endpoint eval) + Stage 7 (closing kick).
    match eval.log_density_grad_checked_caller(theta_new, grad_new) {
        Ok(EvalOutcome::Finite(lp_new)) => {
            if !lp_new.is_finite() {
                return Ok(None);
            }
            if !simd::affine_update_checked(p_half, grad_new, k1, p_new, true) {
                return Ok(None);
            }
            Ok(Some(lp_new))
        }
        Ok(EvalOutcome::OutsideSupport)
        | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => Ok(None),
        Err(fatal) => Err(fatal),
    }
}

/// Dispatch one symplectic step in-place according to `integrator`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn symplectic_step_in_place<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    grad: &[f64],
    metric: &LowRankDiagMetric,
    h: f64,
    integrator: SymplecticIntegrator,
    p_half: &mut [f64],
    vel: &mut [f64],
    theta_new: &mut [f64],
    grad_new: &mut [f64],
    p_new: &mut [f64],
) -> Result<Option<f64>, OracleError> {
    match integrator {
        SymplecticIntegrator::Leapfrog => leapfrog_step_in_place(
            eval, theta, p, grad, metric, h, p_half, vel, theta_new, grad_new, p_new,
        ),
        SymplecticIntegrator::OmelyanMn2 => omelyan_mn2_step_in_place(
            eval, theta, p, grad, metric, h, p_half, vel, theta_new, grad_new, p_new,
        ),
    }
}

/// Heuristic initial step-size search (Hoffman & Gelman 2014, Algorithm 4).
#[allow(clippy::too_many_arguments)]
fn find_reasonable_step_size<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    lp: f64,
    grad: &[f64],
    metric: &LowRankDiagMetric,
    integrator: SymplecticIntegrator,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<f64, OracleError> {
    metric.sample_momentum(rng, &mut ws.p0);
    let h0 = -lp + metric.kinetic_energy(&ws.p0);

    let mut eps = 1.0_f64;
    let first_log_accept = match symplectic_step_in_place(
        eval,
        theta,
        &ws.p0,
        grad,
        metric,
        eps,
        integrator,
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
        let log_accept = match symplectic_step_in_place(
            eval,
            theta,
            &ws.p0,
            grad,
            metric,
            eps,
            integrator,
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
    let max_init_eps = match integrator {
        SymplecticIntegrator::Leapfrog => 2.0,
        SymplecticIntegrator::OmelyanMn2 => 5.0,
    };
    Ok(eps.clamp(1e-5, max_init_eps))
}

/// Outcome of a single (optionally WALNUTS dyadic micro-stepped) symplectic macro-step.
enum WalnutsStepOutcome {
    /// Accepted finite, time-reversible step with resulting `log_density`, selected
    /// dyadic halving level `halvings` (`2^halvings` micro-steps), and optional
    /// `k = 0` macro-step acceptance statistic (used for warmup dual averaging so `eps`
    /// adapts to the macro step size rather than blowing up when micro-stepping activates).
    Accepted {
        lp: f64,
        energy: Option<f64>,
        halvings: u8,
        macro_alpha: Option<f64>,
        log_ratio: f64,
    },
    /// Rejected by the WALNUTS backward coarser-level reversibility check:
    /// terminates subtree with zero weight (`valid = false`) for exact detailed balance
    /// and is counted separately from numerical divergences.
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

/// Execute a single deterministic WALNUTS leapfrog macro-step (ignores `walnuts_randomized`) from `(theta, p)` with step size `h`,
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
    let mut grad = vec![0.0; dim];
    let lp0 = match eval.log_density_grad(theta, &mut grad)? {
        EvalOutcome::Finite(lp0) if lp0.is_finite() && grad.iter().all(|g| g.is_finite()) => lp0,
        _ => return Ok(WalnutsProbeOutcome::Divergent),
    };
    let metric = LowRankDiagMetric::diagonal(inv_mass);
    let h_start = -lp0 + metric.kinetic_energy(p);
    ws.start_from(|st_theta, st_p, st_grad, _| {
        st_theta.copy_from_slice(theta);
        st_p.copy_from_slice(p);
        st_grad.copy_from_slice(&grad);
        (lp0, h_start, 0.0)
    });
    let dst = ws.pool.alloc();
    let res =
        walnuts_leapfrog_step_with_h(eval, &metric, h, Some(h_start), config, None, dst, &mut ws)?;
    match res {
        WalnutsStepOutcome::Accepted { lp, halvings, .. } => {
            let out = WalnutsProbeOutcome::Accepted {
                theta: ws.pool.theta(dst).to_vec(),
                p: ws.pool.p(dst).to_vec(),
                lp,
                halvings,
            };
            ws.pool.release(dst);
            Ok(out)
        }
        WalnutsStepOutcome::ReversibilityRejected => {
            ws.pool.release(dst);
            Ok(WalnutsProbeOutcome::ReversibilityRejected)
        }
        WalnutsStepOutcome::Divergent => {
            ws.pool.release(dst);
            Ok(WalnutsProbeOutcome::Divergent)
        }
    }
}

pub(crate) use numenomics_kernels::walnuts::{walnuts_cap_halvings, walnuts_dyadic_steps};

/// Log probability of continuing past a coarse level. Work in log odds to
/// retain tiny probabilities even when the acceptance rounds to one.
fn log_continue(error: f64, tolerance: f64) -> f64 {
    -log_add_exp(0.0, 6.0 * (tolerance.ln() - error.ln()))
}

/// Integrate one fixed level from the scratch state, in either time direction.
/// A failed trial has zero selection probability and leaves the input endpoint intact.
fn dyadic_trial<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    h: f64,
    k: u8,
    compute_vel: bool,
    ws: &mut NutsWorkspace,
) -> Result<Option<(f64, f64)>, OracleError> {
    let steps = walnuts_dyadic_steps(k);
    let dt = h / f64::from(steps);
    let mut last_lp = f64::NEG_INFINITY;
    for _ in 0..steps {
        let Some(lp) = leapfrog_step_in_place(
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
        )?
        else {
            return Ok(None);
        };
        last_lp = lp;
        core::mem::swap(&mut ws.walnuts_q, &mut ws.walnuts_q_next);
        core::mem::swap(&mut ws.walnuts_p, &mut ws.walnuts_p_next);
        core::mem::swap(&mut ws.walnuts_g, &mut ws.walnuts_g_next);
    }
    let ke = if compute_vel {
        metric.apply_inv_mass(&ws.walnuts_p, &mut ws.vel_new);
        0.5 * simd::dot(&ws.walnuts_p, &ws.vel_new)
    } else {
        metric.kinetic_energy(&ws.walnuts_p)
    };
    let energy = -last_lp + ke;
    if !energy.is_finite() {
        return Ok(None);
    }
    Ok(Some((last_lp, energy)))
}

/// Use the deterministic selector when no level RNG is supplied. The selected
/// level's acceptance cancels by leapfrog reversibility, including the fallback.
#[cfg(test)]
fn walnuts_leapfrog_step<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    h: f64,
    config: &NutsConfig,
    level_rng: Option<&mut Substream>,
    ws: &mut NutsWorkspace,
) -> Result<WalnutsStepOutcome, OracleError> {
    let dst = ws.pool.alloc();
    let out = walnuts_leapfrog_step_with_h(eval, metric, h, None, config, level_rng, dst, ws)?;
    ws.pool.release(dst);
    Ok(out)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn walnuts_leapfrog_step_with_h<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    h: f64,
    precomputed_start_h: Option<f64>,
    config: &NutsConfig,
    mut level_rng: Option<&mut Substream>,
    dst: OrbitId,
    ws: &mut NutsWorkspace,
) -> Result<WalnutsStepOutcome, OracleError> {
    let dim = ws.pool.dim;
    let store_vel = ws.pool.store_vel;
    // Fast path: WALNUTS disabled or k_max == 0 -> single configured symplectic macro-step
    // writing directly into the flat-slab `dst` slot with zero copies or swaps.
    if !config.enable_walnuts_microstep || config.walnuts_max_halvings == 0 {
        let (src_sl, dst_sl) = ws.pool.split_pair_mut(ws.start, dst);
        let (src_theta, src_rest) = src_sl.split_at(dim);
        let (src_p, src_rest) = src_rest.split_at(dim);
        let src_grad = &src_rest[..dim];
        let (dst_theta, dst_rest) = dst_sl.split_at_mut(dim);
        let (dst_p, dst_rest) = dst_rest.split_at_mut(dim);
        let dst_grad = &mut dst_rest[..dim];
        return Ok(
            match symplectic_step_in_place(
                eval,
                src_theta,
                src_p,
                src_grad,
                metric,
                h,
                config.integrator,
                &mut ws.p_half,
                &mut ws.vel,
                dst_theta,
                dst_grad,
                dst_p,
            )? {
                Some(lp1) => WalnutsStepOutcome::Accepted {
                    lp: lp1,
                    energy: None,
                    halvings: 0,
                    macro_alpha: None,
                    log_ratio: 0.0,
                },
                None => WalnutsStepOutcome::Divergent,
            },
        );
    }

    let tolerance = config.walnuts_delta_h;
    let k_max = walnuts_cap_halvings(config.walnuts_max_halvings);
    let h_start = precomputed_start_h.unwrap_or_else(|| {
        let m = ws.pool.meta(ws.start);
        -m.lp + metric.kinetic_energy(ws.pool.p(ws.start))
    });
    if !h_start.is_finite() {
        return Ok(WalnutsStepOutcome::Divergent);
    }
    let mut k0_alpha = 0.0;
    let mut log_forward = 0.0;
    for k in 0..=k_max {
        ws.subdivided |= k > 0;
        let u = if k < k_max {
            level_rng
                .as_deref_mut()
                .map(Substream::uniform_f64_half_open)
        } else {
            None
        };
        let (lp, h_end) = if k == 0 {
            // Zero-copy fast path for `k == 0` (1 step directly from `start` into flat-slab `dst`).
            let (src_sl, dst_sl) = ws.pool.split_pair_mut(ws.start, dst);
            let (src_theta, src_rest) = src_sl.split_at(dim);
            let (src_p, src_rest) = src_rest.split_at(dim);
            let src_grad = &src_rest[..dim];
            let (dst_theta, dst_rest) = dst_sl.split_at_mut(dim);
            let (dst_p, dst_rest) = dst_rest.split_at_mut(dim);
            let (dst_grad, dst_vel_rest) = dst_rest.split_at_mut(dim);
            let Some(lp0) = leapfrog_step_in_place(
                eval,
                src_theta,
                src_p,
                src_grad,
                metric,
                h,
                &mut ws.p_half,
                &mut ws.vel,
                dst_theta,
                dst_grad,
                dst_p,
            )?
            else {
                continue;
            };
            let ke = if store_vel {
                let dst_vel = &mut dst_vel_rest[..dim];
                metric.apply_inv_mass(dst_p, dst_vel);
                0.5 * simd::dot(dst_p, dst_vel)
            } else {
                metric.kinetic_energy(dst_p)
            };
            let e0 = -lp0 + ke;
            if !e0.is_finite() {
                continue;
            }
            (lp0, e0)
        } else {
            ws.ensure_walnuts_scratch(store_vel);
            ws.walnuts_q.copy_from_slice(ws.pool.theta(ws.start));
            ws.walnuts_p.copy_from_slice(ws.pool.p(ws.start));
            ws.walnuts_g.copy_from_slice(ws.pool.grad(ws.start));
            let Some(res) = dyadic_trial(eval, metric, h, k, store_vel, ws)? else {
                continue;
            };
            res
        };
        let error = (h_end - h_start).abs();
        if k == 0 {
            k0_alpha = (-error).exp();
        }
        if let Some(u) = u {
            if u >= 1.0 / (1.0 + (error / tolerance).powi(6)) {
                log_forward += log_continue(error, tolerance);
                continue;
            }
        } else if walnuts_should_continue_finer(
            usize::from(k),
            usize::from(k_max),
            error,
            tolerance,
        ) {
            continue;
        }
        if k > 0 {
            let (dst_theta, dst_p, dst_grad, dst_vel) = ws.pool.slot_mut(dst);
            dst_theta.copy_from_slice(&ws.walnuts_q);
            dst_p.copy_from_slice(&ws.walnuts_p);
            dst_grad.copy_from_slice(&ws.walnuts_g);
            if let Some(vel) = dst_vel {
                vel.copy_from_slice(&ws.vel_new);
            }
        }

        // Only coarser levels need a reverse trial. For k=0 the ratio is
        // exactly one and the entire step costs one gradient evaluation.
        let mut log_reverse = 0.0;
        for j in 0..k {
            ws.walnuts_q.copy_from_slice(ws.pool.theta(dst));
            ws.walnuts_p.copy_from_slice(ws.pool.p(dst));
            ws.walnuts_g.copy_from_slice(ws.pool.grad(dst));
            if let Some((_, energy)) = dyadic_trial(eval, metric, -h, j, false, ws)? {
                let reverse_error = (energy - h_end).abs();
                if level_rng.is_some() {
                    log_reverse += log_continue(reverse_error, tolerance);
                } else if walnuts_reverse_trial_rejects(reverse_error, tolerance) {
                    return Ok(WalnutsStepOutcome::ReversibilityRejected);
                }
            }
        }
        return Ok(WalnutsStepOutcome::Accepted {
            lp,
            energy: Some(h_end),
            halvings: k,
            macro_alpha: (k > 0).then_some(k0_alpha),
            log_ratio: log_reverse - log_forward,
        });
    }
    Ok(WalnutsStepOutcome::Divergent)
}

/// Recursively build a multinomial NUTS subtree into `ws.cur_sub` starting from `ws.start`.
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
    stage3_walnuts_da: bool,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<(), OracleError> {
    debug_assert_eq!(ws.pool.store_vel, !metric.is_diagonal());
    if depth == 0 {
        let start_meta = ws.pool.meta(ws.start);
        let dst = ws.pool.alloc();
        let level_rng = config.walnuts_randomized.then_some(&mut *rng);
        match walnuts_leapfrog_step_with_h(
            eval,
            metric,
            dir * eps,
            Some(start_meta.h),
            config,
            level_rng,
            dst,
            ws,
        )? {
            WalnutsStepOutcome::Accepted {
                lp: lp1,
                energy,
                halvings,
                macro_alpha,
                log_ratio,
            } => {
                let h1 = energy.unwrap_or_else(|| {
                    if ws.pool.store_vel {
                        let (dst_p, dst_vel) = ws.pool.p_and_vel_mut(dst);
                        metric.apply_inv_mass(dst_p, dst_vel);
                        -lp1 + 0.5 * simd::dot(dst_p, dst_vel)
                    } else {
                        -lp1 + metric.kinetic_energy(ws.pool.p(dst))
                    }
                });
                let delta_h = h1 - h0;
                // Strictly edge-symmetric divergence guard: |H(z_next) - H(z_prev)| <= max_delta_h,
                // paired with orbit-intrinsic dyadic subtree/merged-tree diameter guards
                // max_H - min_H <= max_delta_h so orbit validity is 100% invariant to starting state.
                let divergent = !walnuts_energy_guard_f64(start_meta.h, h1, config.max_delta_h);
                let next_log_path = start_meta.log_path + log_ratio;
                let log_w = if divergent {
                    f64::NEG_INFINITY
                } else {
                    -delta_h + next_log_path
                };
                let alpha = if divergent {
                    0.0
                } else if stage3_walnuts_da && halvings > 0 {
                    // Stage 3 runs the production WALNUTS micro-stepping kernel so chains traverse
                    // narrow necks cleanly, while dual averaging tracks macro-step acceptance so
                    // `eps` never inflates into halving-cap exhaustion.
                    macro_alpha.unwrap_or_else(|| (-delta_h).exp().min(1.0))
                } else if let Some(ma) = macro_alpha {
                    ma
                } else {
                    (-delta_h).exp().min(1.0)
                };
                ws.pool.set_meta(dst, lp1, h1, next_log_path);
                let NutsWorkspace {
                    pool, cur_sub: sub, ..
                } = ws;
                sub.p_sum.copy_from_slice(pool.p(dst));
                pool.set_triple(&mut sub.minus, &mut sub.plus, &mut sub.prop, dst);
                sub.min_h = h1;
                sub.max_h = h1;
                sub.log_sum_weight = log_w;
                sub.valid = !divergent;
                sub.divergent = divergent;
                sub.sum_alpha = alpha;
                sub.n_alpha = 1;
            }
            failure @ (WalnutsStepOutcome::ReversibilityRejected
            | WalnutsStepOutcome::Divergent) => {
                ws.pool.release(dst);
                let divergent = matches!(failure, WalnutsStepOutcome::Divergent);
                ws.n_walnuts_reversibility_rejects += u64::from(!divergent);
                let NutsWorkspace {
                    pool,
                    start,
                    cur_sub: sub,
                    ..
                } = ws;
                let start_id = *start;
                pool.assign(&mut sub.minus, start_id);
                pool.assign(&mut sub.plus, start_id);
                pool.assign(&mut sub.prop, start_id);
                sub.min_h = f64::INFINITY;
                sub.max_h = f64::NEG_INFINITY;
                sub.log_sum_weight = f64::NEG_INFINITY;
                sub.valid = false;
                sub.divergent = divergent;
                sub.sum_alpha = 0.0;
                sub.n_alpha = 1;
            }
        }
        return Ok(());
    }

    build_tree(
        eval,
        metric,
        dir,
        depth - 1,
        eps,
        h0,
        config,
        stage3_walnuts_da,
        rng,
        ws,
    )?;
    if !ws.cur_sub.valid {
        return Ok(());
    }

    // Save `first` subtree into `first_stack[depth - 1]` via O(1) swap.
    core::mem::swap(&mut ws.cur_sub, &mut ws.first_stack[depth - 1]);
    let first = &ws.first_stack[depth - 1];
    let edge = if dir < 0.0 { first.minus } else { first.plus };
    ws.pool.assign(&mut ws.start, edge);

    build_tree(
        eval,
        metric,
        dir,
        depth - 1,
        eps,
        h0,
        config,
        stage3_walnuts_da,
        rng,
        ws,
    )?;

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
        core::mem::swap(&mut second.prop, &mut first.prop);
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
            let (left, right) = if dir < 0.0 {
                (&*second, &*first)
            } else {
                (&*first, &*second)
            };
            second.valid =
                check_merged_no_u_turn(&ws.pool, metric, left.span(), right.span(), depth >= 2);
        }
    }

    for (dst, &src) in second.p_sum.iter_mut().zip(first.p_sum.iter()) {
        *dst += src;
    }
    if dir < 0.0 {
        core::mem::swap(&mut second.plus, &mut first.plus);
    } else {
        core::mem::swap(&mut second.minus, &mut first.minus);
    }

    second.log_sum_weight = combined_log_w;
    second.sum_alpha += first.sum_alpha;
    second.n_alpha += first.n_alpha;

    Ok(())
}

/// Execute a single multinomial NUTS transition from `(theta, lp, grad)` using reusable `ws`.
/// Returns `(accept_stat, divergent, new_energy)`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
fn nuts_transition<E: GradEvaluator>(
    eval: &mut E,
    theta: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    metric: &LowRankDiagMetric,
    eps: f64,
    config: &NutsConfig,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<(f64, bool, f64), OracleError> {
    nuts_transition_with_walnuts_da(eval, theta, lp, grad, metric, eps, config, false, rng, ws)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
fn nuts_transition_with_walnuts_da<E: GradEvaluator>(
    eval: &mut E,
    theta: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    metric: &LowRankDiagMetric,
    eps: f64,
    config: &NutsConfig,
    stage3_walnuts_da: bool,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<(f64, bool, f64), OracleError> {
    ws.ensure_pool_for_metric(metric);
    ws.ensure_tree_depth(config.max_tree_depth);
    ws.start_from(|st_theta, st_p, st_grad, st_vel| {
        metric.sample_momentum(rng, st_p);
        st_theta.copy_from_slice(theta);
        st_grad.copy_from_slice(grad);
        let ke = if let Some(vel) = st_vel {
            metric.apply_inv_mass(st_p, vel);
            0.5 * simd::dot(st_p, vel)
        } else {
            metric.kinetic_energy(st_p)
        };
        (*lp, -(*lp) + ke, 0.0)
    });
    let h0 = ws.pool.meta(ws.start).h;
    ws.pool.assign(&mut ws.minus, ws.start);
    ws.pool.assign(&mut ws.plus, ws.start);
    ws.p_sum.copy_from_slice(ws.pool.p(ws.start));

    let mut min_h = h0;
    let mut max_h = h0;
    let mut log_sum_w = 0.0_f64; // log(exp(H0 - H0)) = 0.0
    let mut current_energy = h0;
    let mut sum_alpha = 0.0_f64;
    let mut n_alpha = 0_usize;
    let mut any_divergent = false;
    ws.hit_max_treedepth = false;

    // OmelyanMn2 performs 2 gradient evaluations per macro-step (vs 1 for Leapfrog), so cap
    // its effective doubling depth to `max_tree_depth - 1` (at least 1) for exact gradient-budget
    // parity (`2 * (2^9 - 1) = 1,022` vs `2^10 - 1 = 1,023`) while preserving exact symmetry.
    let effective_max_depth = if matches!(config.integrator, SymplecticIntegrator::OmelyanMn2)
        && !(config.enable_walnuts_microstep && config.walnuts_max_halvings > 0)
    {
        config.max_tree_depth.saturating_sub(1).max(1)
    } else {
        config.max_tree_depth
    };

    for depth in 0..effective_max_depth {
        let dir = if rng.uniform_f64() < 0.5 { -1.0 } else { 1.0 };
        let edge = if dir < 0.0 { ws.minus } else { ws.plus };
        ws.pool.assign(&mut ws.start, edge);

        build_tree(
            eval,
            metric,
            dir,
            depth,
            eps,
            h0,
            config,
            stage3_walnuts_da,
            rng,
            ws,
        )?;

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
                let prop = ws.cur_sub.prop;
                let prop_meta = ws.pool.meta(prop);
                theta.copy_from_slice(ws.pool.theta(prop));
                grad.copy_from_slice(ws.pool.grad(prop));
                *lp = prop_meta.lp;
                current_energy = prop_meta.h;
            }
        }

        let turn_ok = ws.cur_sub.valid && {
            let main = OrbitSpan {
                minus: ws.minus,
                plus: ws.plus,
                p_sum: &ws.p_sum,
            };
            let new = ws.cur_sub.span();
            let (left, right) = if dir < 0.0 { (new, main) } else { (main, new) };
            check_merged_no_u_turn(&ws.pool, metric, left, right, depth >= 1)
        };

        for (dst, &src) in ws.p_sum.iter_mut().zip(ws.cur_sub.p_sum.iter()) {
            *dst += src;
        }
        if dir < 0.0 {
            core::mem::swap(&mut ws.minus, &mut ws.cur_sub.minus);
        } else {
            core::mem::swap(&mut ws.plus, &mut ws.cur_sub.plus);
        }

        min_h = merged_min_h;
        max_h = merged_max_h;
        log_sum_w = log_add_exp(log_sum_w, ws.cur_sub.log_sum_weight);

        if !turn_ok {
            break;
        }
        if depth + 1 == effective_max_depth {
            ws.hit_max_treedepth = true;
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
    validate_nuts_config(config)?;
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
        None => find_reasonable_step_size(
            eval,
            &theta,
            lp,
            &grad,
            &metric,
            config.integrator,
            &mut init_rng,
            &mut ws,
        )?,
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
                    let old_log_det = metric.log_det_inv_mass();
                    welford.write_regularized_variance(&mut inv_mass);
                    metric.update_diagonal(&inv_mass);
                    let raw_ratio = metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                    if (0.35..=3.0).contains(&raw_ratio) {
                        eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                        da.shift_scale(raw_ratio);
                    } else {
                        let refreshed_eps = find_reasonable_step_size(
                            eval,
                            &theta,
                            lp,
                            &grad,
                            &metric,
                            config.integrator,
                            &mut step_rng,
                            &mut ws,
                        )?;
                        da.soft_recenter(refreshed_eps);
                        eps = refreshed_eps;
                    }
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
                    adapter.push_with_lp(&theta, &grad, lp, divergent);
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
                                    config.integrator,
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
                                    config.integrator,
                                    &mut step_rng,
                                    &mut ws,
                                )?;
                                da.soft_recenter(refreshed_eps);
                                eps = refreshed_eps;
                            }
                        }
                    }
                    SlowWindowAction::InstallAndReset => {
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
                                config.integrator,
                                &mut step_rng,
                                &mut ws,
                            )?;
                            da.soft_recenter(refreshed_eps);
                            eps = refreshed_eps;
                        }
                    }
                }
                on_step(false, divergent);
            }
        }
        MetricAdaptation::LowRankFisher | MetricAdaptation::BlockDiagLowRankFisher => {
            // nutpie-style expanding slow adaptation schedule: early tree-depth cap (<= 5),
            // rapid early diagonal-only Fisher updates (15-25 draws, zero SVD cost) with smooth
            // `shift_scale`, then full O(k d) low-rank or block-diagonal + low-rank (`BdLr`)
            // Fisher updates in larger slow windows (>= 50 draws) including a long final slow
            // window (>= ~45% of n_warmup).
            let use_bdlr = config.metric_adaptation == MetricAdaptation::BlockDiagLowRankFisher;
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
                    adapter.push_with_lp(&theta, &grad, lp, divergent);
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
                                    config.integrator,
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
                            let old_blocks = metric.num_blocks();
                            adapter.write_fisher_inv_mass(&mut inv_mass);
                            metric = if use_bdlr {
                                LowRankDiagMetric::fit_block_diag_low_rank_from_history(
                                    adapter.pos_hist(),
                                    adapter.grad_hist(),
                                    &inv_mass,
                                )
                            } else {
                                LowRankDiagMetric::fit_from_history(
                                    adapter.pos_hist(),
                                    adapter.grad_hist(),
                                    &inv_mass,
                                )
                            };
                            let raw_ratio =
                                metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                            if metric.rank() == old_rank
                                && metric.num_blocks() == old_blocks
                                && (0.25..=4.0).contains(&raw_ratio)
                            {
                                eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                                da.shift_scale(raw_ratio);
                            } else {
                                let refreshed_eps = find_reasonable_step_size(
                                    eval,
                                    &theta,
                                    lp,
                                    &grad,
                                    &metric,
                                    config.integrator,
                                    &mut step_rng,
                                    &mut ws,
                                )?;
                                da.reset(refreshed_eps);
                                eps = refreshed_eps;
                            }
                        }
                    }
                    SlowWindowAction::InstallAndReset => {
                        let old_log_det = metric.log_det_inv_mass();
                        let old_rank = metric.rank();
                        let old_blocks = metric.num_blocks();
                        adapter.write_fisher_inv_mass(&mut inv_mass);
                        metric = if use_bdlr {
                            LowRankDiagMetric::fit_block_diag_low_rank_from_history(
                                adapter.pos_hist(),
                                adapter.grad_hist(),
                                &inv_mass,
                            )
                        } else {
                            LowRankDiagMetric::fit_from_history(
                                adapter.pos_hist(),
                                adapter.grad_hist(),
                                &inv_mass,
                            )
                        };
                        adapter.reset();
                        let raw_ratio =
                            metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                        let entered_non_diagonal = old_rank == 0
                            && old_blocks == 0
                            && (metric.rank() > 0 || metric.num_blocks() > 0);
                        if !entered_non_diagonal && (0.35..=3.0).contains(&raw_ratio) {
                            eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                            da.shift_scale(raw_ratio);
                        } else {
                            let refreshed_eps = find_reasonable_step_size(
                                eval,
                                &theta,
                                lp,
                                &grad,
                                &metric,
                                config.integrator,
                                &mut step_rng,
                                &mut ws,
                            )?;
                            da.soft_recenter(refreshed_eps);
                            eps = refreshed_eps;
                        }
                    }
                }
                on_step(false, divergent);
            }
        }
    }

    let prod_config = config.production_config(n_warmup, late_warmup_divergences);
    let mut final_eps = if n_warmup > 0 {
        da.final_step_size()
    } else {
        initial_eps
    };
    // Warmup ran with `warmup_config.integrator == config.integrator` (WALNUTS disabled).
    // If WALNUTS activates in production and reverts `OmelyanMn2` -> 1-stage `Leapfrog`,
    // rescale `final_eps` by `0.5x` so production does not launch at ~2x Leapfrog step size.
    if config.integrator == SymplecticIntegrator::OmelyanMn2
        && prod_config.integrator == SymplecticIntegrator::Leapfrog
    {
        final_eps *= 0.5;
    }

    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;
    let mut n_max_treedepth = 0_u64;
    ws.n_walnuts_reversibility_rejects = 0;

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
        if ws.hit_max_treedepth {
            n_max_treedepth = n_max_treedepth.saturating_add(1);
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
        n_max_treedepth,
        n_walnuts_reversibility_rejects: ws.n_walnuts_reversibility_rejects,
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
    run_nuts_chain_with_pretrained_metric_until(
        eval,
        initial_theta,
        pretrained_metric,
        initial_eps,
        n_retune_warmup,
        n_draws,
        config,
        seed,
        chain_id,
        || false,
        on_step,
    )
}

/// Last committed state and warmup evidence of a budgeted NUTS segment.
/// A segment with no retune is production-only and collects no metric history.
#[derive(Debug)]
pub struct NutsSegment {
    /// Saved draws and frozen step size.
    pub chain: NutsChainOutput,
    /// Position at the last completed transition (initial position if none).
    pub final_theta: Vec<f64>,
    /// Log density at `final_theta`.
    pub final_lp: f64,
    /// Score at `final_theta`.
    pub final_grad: Vec<f64>,
    /// Number of completed dual-averaging updates.
    pub completed_retune_steps: usize,
    /// Last completed transition with a divergence (one-based, zero if none).
    pub last_divergence: usize,
    /// Last completed transition requiring subdivision (one-based, zero if none).
    pub last_subdivision: usize,
    moments: Option<PairedMetricAdapter>,
}

impl NutsSegment {
    /// Completed transitions including fixed-step draws.
    #[must_use]
    pub fn steps(&self) -> usize {
        self.completed_retune_steps + self.chain.energies.len()
    }

    /// Per-coordinate (position, score) sample variances from the
    /// retained non-divergent warmup window. Empty below two observations.
    #[allow(clippy::cast_precision_loss)]
    pub fn warmup_variances(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.moments.iter().filter(|m| m.len() >= 2).flat_map(|m| {
            let denom = (m.len() - 1) as f64;
            m.pos
                .m2
                .iter()
                .zip(&m.score.m2)
                .map(move |(q, g)| (q / denom, g / denom))
        })
    }

    /// Fit a regularized Fisher diagonal and up to twelve residual directions.
    /// Pool in chain order, with bounded histories for the subspace fit. Short
    /// retunes still contribute paired observations even with no saved draws.
    #[must_use]
    pub fn pooled_metric<'a>(
        dim: usize,
        segments: impl IntoIterator<Item = &'a Self>,
    ) -> LowRankDiagMetric {
        let mut pos = WelfordDiag::new(dim);
        let mut score = WelfordDiag::new(dim);
        let mut positions = Vec::new();
        let mut grads = Vec::new();
        let mut distinct = 0;
        for m in segments.into_iter().filter_map(|s| s.moments.as_ref()) {
            if m.pos.mean.len() != dim {
                continue;
            }
            pos.merge_from(&m.pos);
            score.merge_from(&m.score);
            distinct += m.n_distinct;
            positions.extend_from_slice(m.pos_hist());
            grads.extend_from_slice(m.grad_hist());
        }
        let mut diag = vec![1.0; dim];
        // The standard adapter waits for ten distinct states before a window
        // update. At a hard cut there may never be another window.
        if distinct >= 2 {
            write_fisher_inv_mass_from_parts(&pos, &score, &positions, &grads, &mut diag);
        }
        // Require at least two retained states per coordinate before fitting
        // paired Fisher eigenvectors; Marchenko-Pastur scaling inside
        // `fit_low_rank_from_whitened` guards moderate `d / n` ratios against
        // finite-sample noise while remaining reachable under the 4x256
        // pooled history cap for medium-high dimensions (d <= 512).
        if distinct.min(positions.len()) < 24.max(dim.saturating_mul(2)) {
            return LowRankDiagMetric::diagonal(&diag);
        }
        LowRankDiagMetric::fit_ranked(&positions, &grads, &diag, 12)
    }
}

/// Run a budgeted segment, retaining the state and paired warmup moments.
/// Fixed-step draws following a retune also contribute to the metric pilot.
///
/// # Errors
/// As for [`run_nuts_chain_with_pretrained_metric_until`].
#[allow(clippy::too_many_arguments)]
pub fn run_nuts_segment_until<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    pretrained_metric: LowRankDiagMetric,
    initial_eps: f64,
    n_retune_warmup: usize,
    n_draws: usize,
    config: &NutsConfig,
    seed: u64,
    chain_id: u32,
    should_stop: impl FnMut() -> bool,
) -> Result<NutsSegment, OracleError> {
    run_nuts_chain_with_pretrained_metric_and_hook_until(
        eval,
        initial_theta,
        pretrained_metric,
        initial_eps,
        n_retune_warmup,
        n_draws,
        config,
        seed,
        chain_id,
        should_stop,
        |_, _, _, _, _, _| Ok(()),
        |_, _| {},
        true,
    )
}

/// Budget-aware variant of [`run_nuts_chain_with_pretrained_metric`]: checks `should_stop()`
/// before and after every NUTS transition during both step-size retune and production sampling.
///
/// Whenever `should_stop()` returns `true` (e.g., an evaluation budget or wall-clock guard was
/// exhausted mid-trajectory), the aborted transition is discarded cleanly without updating
/// dual averaging, divergence counts, or the output draw buffer.
///
/// # Errors
/// Returns [`OracleError`] on invalid `NutsConfig`, dimension mismatch, fatal evaluator failure,
/// or if `initial_theta` is non-finite / outside support.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_nuts_chain_with_pretrained_metric_until<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    pretrained_metric: LowRankDiagMetric,
    initial_eps: f64,
    n_retune_warmup: usize,
    n_draws: usize,
    config: &NutsConfig,
    seed: u64,
    chain_id: u32,
    should_stop: impl FnMut() -> bool,
    on_step: impl FnMut(bool, bool),
) -> Result<NutsChainOutput, OracleError> {
    run_nuts_chain_with_pretrained_metric_and_hook_until(
        eval,
        initial_theta,
        pretrained_metric,
        initial_eps,
        n_retune_warmup,
        n_draws,
        config,
        seed,
        chain_id,
        should_stop,
        |_, _, _, _, _, _| Ok(()),
        on_step,
        false,
    )
    .map(|segment| segment.chain)
}

/// Internal unified implementation for pretrained-metric NUTS with both an early-stop predicate
/// and an optional post-draw hook.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_nuts_chain_with_pretrained_metric_and_hook_until<E, S, H, F>(
    eval: &mut E,
    initial_theta: &[f64],
    pretrained_metric: LowRankDiagMetric,
    initial_eps: f64,
    n_retune_warmup: usize,
    n_draws: usize,
    config: &NutsConfig,
    seed: u64,
    chain_id: u32,
    mut should_stop: S,
    mut on_post_draw: H,
    mut on_step: F,
    collect_moments: bool,
) -> Result<NutsSegment, OracleError>
where
    E: GradEvaluator,
    S: FnMut() -> bool,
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
    validate_nuts_config(config)?;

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

    // A trajectory can consume the last evaluation after it has already
    // selected a candidate. Roll back the entire transition in that case.
    let mut saved_theta = vec![0.0; dim];
    let mut saved_grad = vec![0.0; dim];
    let mut moments =
        (collect_moments && n_retune_warmup > 0).then(|| PairedMetricAdapter::new(dim));
    let mut last_divergence = 0;
    let mut last_subdivision = 0;
    let metric = pretrained_metric;
    let mut ws = NutsWorkspace::new(dim, config.max_tree_depth);
    let mut stop_latched = false;
    let mut poll_stop = || {
        stop_latched = numenomics_kernels::cascade::poll_stop_step(
            stop_latched,
            !stop_latched && should_stop(),
        );
        stop_latched
    };

    let start_eps = if initial_eps.is_finite() && initial_eps > 0.0 {
        initial_eps.clamp(1e-7, 10.0)
    } else if let Some(cfg_eps) = config.initial_step_size {
        cfg_eps.clamp(1e-7, 10.0)
    } else if poll_stop() {
        0.1
    } else {
        let found = find_reasonable_step_size(
            eval,
            &theta,
            lp,
            &grad,
            &metric,
            config.integrator,
            &mut init_rng,
            &mut ws,
        )?;
        if poll_stop() { 0.1 } else { found }
    };

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

    // Step-size-only retune warmup with frozen metric (no slow mass-matrix windows).
    // Gate WALNUTS on late retune divergences (`step >= n_retune_warmup / 2`), matching
    // `run_nuts_chain_with_hook` and `PooledChainState`, so a single early-handoff transient
    // (e.g. a larger MAMS step size on step 0) does not force WALNUTS on smooth targets.
    let mut late_retune_divergences = 0_usize;
    let mut completed_retune_steps = 0_usize;
    let late_retune_start = n_retune_warmup / 2;
    let mut record =
        |index: usize, theta: &[f64], grad: &[f64], divergent: bool, subdivided: bool| {
            if divergent {
                last_divergence = index;
            }
            if subdivided {
                last_subdivision = index;
            }
            if let Some(stats) = &mut moments {
                // Keep short interrupted prefixes. Once enough observations exist,
                // retire the initial transient without depending on planned length.
                if index == 33 && stats.len() >= 24 {
                    let mut recent = PairedMetricAdapter::new(dim);
                    for (q, g) in stats
                        .pos_hist()
                        .iter()
                        .zip(stats.grad_hist())
                        .skip(stats.len() / 2)
                    {
                        recent.push(q, g, false);
                    }
                    if recent.has_enough_samples() {
                        *stats = recent;
                    }
                }
                stats.push(theta, grad, divergent);
            }
        };
    let retune_walnuts = config.enable_walnuts_microstep && config.walnuts_always_in_production;
    let retune_integrator = if retune_walnuts && config.walnuts_max_halvings > 0 {
        SymplecticIntegrator::Leapfrog
    } else {
        config.integrator
    };
    let start_eps = if config.integrator == SymplecticIntegrator::OmelyanMn2
        && retune_integrator == SymplecticIntegrator::Leapfrog
    {
        start_eps * 0.5
    } else {
        start_eps
    };
    let mut final_eps = if n_retune_warmup > 0 {
        let warmup_config = NutsConfig {
            enable_walnuts_microstep: retune_walnuts,
            integrator: retune_integrator,
            ..config.clone()
        };
        let mut da = DualAveraging::new(start_eps, config.target_accept);
        da.soft_recenter(start_eps);
        let mut eps = start_eps;

        for step in 0..n_retune_warmup {
            if poll_stop() {
                break;
            }
            let mut step_rng = Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
            saved_theta.copy_from_slice(&theta);
            saved_grad.copy_from_slice(&grad);
            let saved_lp = lp;
            ws.subdivided = false;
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
            if poll_stop() {
                theta.copy_from_slice(&saved_theta);
                grad.copy_from_slice(&saved_grad);
                lp = saved_lp;
                break;
            }
            if divergent && step >= late_retune_start {
                late_retune_divergences += 1;
            }
            eps = da.update(accept_stat);
            completed_retune_steps += 1;
            record(
                completed_retune_steps,
                &theta,
                &grad,
                divergent,
                ws.subdivided,
            );
            on_step(false, divergent);
        }
        if completed_retune_steps == 0 {
            start_eps
        } else {
            da.final_step_size()
        }
    } else {
        start_eps
    };

    let prod_config =
        config.production_config(completed_retune_steps, late_retune_divergences as u64);
    if retune_integrator == SymplecticIntegrator::OmelyanMn2
        && prod_config.integrator == SymplecticIntegrator::Leapfrog
    {
        final_eps *= 0.5;
    }

    // Production draws with WALNUTS enabled whenever retune observed divergences (or no retune ran).
    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;
    let mut n_max_treedepth = 0_u64;
    ws.n_walnuts_reversibility_rejects = 0;

    for step in 0..n_draws {
        if poll_stop() {
            break;
        }
        let mut step_rng = Substream::from_phase_key(prod_key, chain_id, step as u64);
        let prev_rejects = ws.n_walnuts_reversibility_rejects;
        saved_theta.copy_from_slice(&theta);
        saved_grad.copy_from_slice(&grad);
        let saved_lp = lp;
        ws.subdivided = false;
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
        if poll_stop() {
            theta.copy_from_slice(&saved_theta);
            grad.copy_from_slice(&saved_grad);
            lp = saved_lp;
            ws.n_walnuts_reversibility_rejects = prev_rejects;
            break;
        }
        if divergent {
            n_divergent += 1;
        }
        if ws.hit_max_treedepth {
            n_max_treedepth = n_max_treedepth.saturating_add(1);
        }
        let mut hook_rng =
            Substream::from_phase_key(prod_key, chain_id, (step as u64) | (1_u64 << 62));
        on_post_draw(step, eval, &mut theta, &mut lp, &mut grad, &mut hook_rng)?;
        draws.extend_from_slice(&theta);
        energies.push(energy);
        record(
            completed_retune_steps + step + 1,
            &theta,
            &grad,
            divergent,
            ws.subdivided,
        );
        on_step(true, divergent);
    }

    Ok(NutsSegment {
        final_theta: theta,
        final_lp: lp,
        final_grad: grad,
        completed_retune_steps,
        last_divergence,
        last_subdivision,
        moments,
        chain: NutsChainOutput {
            draws,
            energies,
            n_divergent,
            n_max_treedepth,
            n_walnuts_reversibility_rejects: ws.n_walnuts_reversibility_rejects,
            final_step_size: final_eps,
            inv_mass_diag: metric.inv_mass_diag,
        },
    })
}

// ============================================================================
// Synchronized Multi-Chain Pooled Warmup + Warmup-Only Outlier-Chain Rescue API
// ============================================================================

/// Per-chain mutable state for synchronized multi-chain pooled warmup and strictly
/// independent pi-invariant production sampling.
///
/// Designed so callers (such as `cascade.rs`) can execute evaluator-bound phases
/// (`init_pooled_chain`, `run_pooled_warmup_window`, `apply_chain_rescue`,
/// `adjust_step_size_after_metric_update`, `run_pooled_production`) either concurrently
/// via Rayon or sequentially in WASM with **100% bit-identical** deterministic results.
#[derive(Debug)]
pub struct PooledChainState {
    /// Zero-based deterministic chain identifier (used to key `Philox-4x32-10` substreams).
    pub chain_id: u32,
    /// Current parameter vector `theta`.
    pub theta: Vec<f64>,
    /// Current target log-density `log p(theta)`.
    pub lp: f64,
    /// Current target gradient `grad log p(theta)`.
    pub grad: Vec<f64>,
    /// Dual-averaging step-size adapter.
    da: DualAveraging,
    /// Current step size `eps`.
    pub eps: f64,
    /// Reusable zero-allocation NUTS scratch workspace.
    ws: NutsWorkspace,
    /// Per-chain paired `(theta, grad)` metric accumulator for the current warmup window.
    adapter: PairedMetricAdapter,
    /// Count of divergent transitions observed during late warmup.
    pub late_warmup_divergences: u64,
    /// Finite log-density values visited in the most recent warmup window (for barrier rescue).
    pub window_lps: Vec<f64>,
    /// Sum of squared per-step displacements in the most recent warmup window.
    pub window_disp_sq: f64,
    /// Count of transitions with strictly positive displacement in the most recent window.
    pub window_moves: usize,
    /// Total warmup steps executed so far on this chain.
    n_warmup_steps: usize,
    /// Effective symplectic integrator under which `eps` / `da` were most recently tuned.
    ///
    /// Updated on each completed warmup transition and metric step-size refresh so
    /// [`run_pooled_production_until`] rescales `final_eps` by `0.5x` iff warmup actually tuned
    /// under `OmelyanMn2` and production reverts to `Leapfrog` (WALNUTS micro-stepping).
    effective_integrator: SymplecticIntegrator,
}

impl PooledChainState {
    /// Frozen step size to use during production sampling (`da.final_step_size()` if any
    /// warmup steps ran, otherwise the initial `eps`).
    #[must_use]
    pub fn final_step_size(&self) -> f64 {
        if self.n_warmup_steps > 0 {
            self.da.final_step_size()
        } else {
            self.eps
        }
    }

    /// Effective symplectic integrator under which this chain's step size was most recently tuned.
    #[must_use]
    pub const fn effective_integrator(&self) -> SymplecticIntegrator {
        self.effective_integrator
    }

    /// Record the effective symplectic integrator after an explicit caller-side step-size
    /// rescaling between warmup stages (e.g., `OmelyanMn2` <-> `Leapfrog` promotion/reversion).
    pub fn set_effective_integrator(&mut self, integrator: SymplecticIntegrator) {
        self.effective_integrator = integrator;
    }

    /// Number of paired `(theta, grad)` samples currently buffered in this chain's metric adapter.
    #[must_use]
    pub fn adapter_sample_count(&self) -> usize {
        self.adapter.len()
    }

    /// Number of distinct positions observed in this chain's current metric adapter window.
    #[must_use]
    pub fn adapter_distinct_count(&self) -> usize {
        self.adapter.n_distinct
    }

    /// Clear accumulated late-warmup divergence count.
    pub fn clear_late_divergences(&mut self) {
        self.late_warmup_divergences = 0;
    }

    /// Replace `(theta, lp, grad)` after a warmup-only coordinate reparameterization and clear
    /// adapter and window diagnostics.
    pub fn set_state_after_reparam(&mut self, theta: Vec<f64>, lp: f64, grad: Vec<f64>) {
        self.theta = theta;
        self.lp = lp;
        self.grad = grad;
        self.reset_adapter_after_reparam();
    }

    /// Reset dual averaging with a fresh `target_accept` and initial step size `new_eps`,
    /// centering `mu = ln(eps)` smoothly so the next step does not suffer a 10x spike.
    pub fn reset_dual_averaging_for_target_accept(&mut self, new_eps: f64, target_accept: f64) {
        let clamped = new_eps.clamp(1e-7, 10.0);
        self.da = DualAveraging::new(clamped, target_accept);
        self.da.soft_recenter(clamped);
        self.eps = clamped;
    }

    /// Borrow this chain's buffered `(position, gradient)` histories from the current warmup window.
    #[must_use]
    pub fn adapter_histories(&self) -> (&[Vec<f64>], &[Vec<f64>]) {
        (self.adapter.pos_hist(), self.adapter.grad_hist())
    }

    /// Borrow this chain's buffered log-density history corresponding 1-to-1 with
    /// [`Self::adapter_histories`].
    #[must_use]
    pub fn adapter_lp_hist(&self) -> &[f64] {
        self.adapter.lp_hist()
    }

    /// Clear this chain's metric adapter and window diagnostics after a warmup-only coordinate
    /// reparameterization (e.g., Stage-1 warmup funnel refitting).
    pub fn reset_adapter_after_reparam(&mut self) {
        self.adapter.reset();
        self.window_lps.clear();
        self.window_disp_sq = 0.0;
        self.window_moves = 0;
    }

    /// Move the chain and what its adapter has seen by `map`, a signed permutation of the
    /// coordinates that preserves the target. Positions and gradients transform alike under such a map, and
    /// `lp` does not change. For use during warmup.
    pub fn map_coordinates(&mut self, map: impl Fn(&[f64]) -> Vec<f64>) {
        self.theta = map(&self.theta);
        self.grad = map(&self.grad);
        self.adapter.map_coordinates(map);
    }

    /// Softly recenter step size and dual-averaging state around `new_eps` with zero oracle
    /// evaluations (e.g., after a warmup-only coordinate reparameterization).
    pub fn soft_recenter_step_size(&mut self, new_eps: f64) {
        let clamped = new_eps.clamp(1e-7, 10.0);
        self.eps = clamped;
        self.da.soft_recenter(clamped);
    }

    /// Smoothly rescale both `eps` and the dual-averaging state by `scale_ratio` with zero
    /// oracle evaluations, preserving `h_bar` and `m` momentum.
    ///
    /// Leaves the state unchanged when `scale_ratio` is non-finite or non-positive.
    pub fn shift_step_size_scale(&mut self, scale_ratio: f64) {
        if !scale_ratio.is_finite() || scale_ratio <= 0.0 {
            return;
        }
        self.eps = (self.eps * scale_ratio).clamp(1e-7, 10.0);
        self.da.shift_scale(scale_ratio);
    }
}

/// Validate [`NutsConfig`] invariants shared across single-chain and pooled-chain entry points.
fn validate_nuts_config(config: &NutsConfig) -> Result<(), OracleError> {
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
    if let Some(eps) = config.initial_step_size
        && (!eps.is_finite() || eps <= 0.0)
    {
        return Err(OracleError::DomainError {
            message: format!("NutsConfig::initial_step_size must be finite and > 0, got {eps}"),
        });
    }
    // `validate_nuts_config` checks static config-level invariants (positive `max_delta_h`,
    // `max_tree_depth >= 1`, unit stage weights); callers such as `adaptive_walnuts.rs` supply
    // the empirical warmup-only `smooth_target` verdict via `check_omelyan_mn2_production_gate`.
    if config.integrator == SymplecticIntegrator::OmelyanMn2 {
        let stage_weights_sum_unity =
            ((LAMBDA_MN2 + (1.0 - 2.0 * LAMBDA_MN2) + LAMBDA_MN2) - 1.0).abs() <= 1e-12;
        if !check_omelyan_mn2_production_gate(
            true,
            true,
            config.max_delta_h.is_finite() && config.max_delta_h > 0.0,
            config.max_tree_depth,
            stage_weights_sum_unity,
            true,
        ) {
            return Err(OracleError::DomainError {
                message: "NutsConfig failed OmelyanMn2 production gate".to_owned(),
            });
        }
    }
    Ok(())
}

/// Return `(slow_start, slow_end, early_depth_end)` warmup bounds matching
/// [`build_pooled_warmup_windows`].
#[must_use]
pub fn pooled_warmup_bounds(n_warmup: usize, adapt_mass_matrix: bool) -> (usize, usize, usize) {
    let (slow_start, slow_end, early_depth_end, _) =
        build_warmup_schedule(n_warmup, adapt_mass_matrix);
    (slow_start, slow_end, early_depth_end)
}

/// Build synchronized multi-chain pooled warmup windows returning
/// `(start_step, end_step, action_at_end, allow_rescue)`.
///
/// The returned windows contiguously partition `0..n_warmup`:
/// - An initial fast buffer (`allow_rescue = false`, `SlowWindowAction::None`),
/// - Expanding slow windows with pooled metric barriers (`DiagInstallAndReset`, `RefreshKeep`,
///   `InstallAndReset`) and up to 2 early/mid warmup-only outlier-chain rescue barriers strictly
///   before the final slow window ends,
/// - A terminal step-size retune buffer (`SlowWindowAction::None`, `allow_rescue = false`)
///   during which the pooled metric is 100% frozen before production sampling starts.
#[must_use]
pub fn build_pooled_warmup_windows(
    n_warmup: usize,
    adapt_mass_matrix: bool,
) -> Vec<(usize, usize, SlowWindowAction, bool)> {
    if n_warmup == 0 {
        return Vec::new();
    }
    let (slow_start, slow_end, _early_depth_end, actions) =
        build_warmup_schedule(n_warmup, adapt_mass_matrix);
    if slow_end <= slow_start {
        if n_warmup >= 20 {
            let mid = n_warmup / 2;
            return vec![
                (0, mid, SlowWindowAction::None, true),
                (mid, n_warmup, SlowWindowAction::None, false),
            ];
        }
        return vec![(0, n_warmup, SlowWindowAction::None, false)];
    }

    let mut windows: Vec<(usize, usize, SlowWindowAction, bool)> = Vec::new();
    if slow_start > 0 {
        windows.push((0, slow_start, SlowWindowAction::None, false));
    }

    let mut cursor = slow_start;
    let mut rescue_barriers = 0_usize;
    for (step, &action) in actions.iter().enumerate().take(slow_end).skip(slow_start) {
        if action != SlowWindowAction::None {
            let end = step + 1;
            // Allow warmup-only outlier-chain rescue on up to 2 early/mid barriers strictly
            // before the final slow-window boundary (or at a mid barrier when enough terminal
            // retune steps remain so rescued chains always settle before production).
            let allow_rescue =
                rescue_barriers < 2 && end < slow_end && (end <= (n_warmup * 65) / 100);
            if allow_rescue {
                rescue_barriers += 1;
            }
            windows.push((cursor, end, action, allow_rescue));
            cursor = end;
        }
    }
    if cursor < slow_end {
        windows.push((cursor, slow_end, SlowWindowAction::InstallAndReset, false));
    }
    if slow_end < n_warmup {
        windows.push((slow_end, n_warmup, SlowWindowAction::None, false));
    }
    windows
}

/// Initialize a single chain state for synchronized multi-chain pooled warmup.
///
/// Evaluates `init_candidates` in order (falling back to `PhaseDomain::Pilot` random draws),
/// finds an initial reasonable step size via Hoffman–Gelman Algorithm 4 against the identity
/// metric, and returns a ready [`PooledChainState`].
///
/// # Errors
/// Returns [`OracleError`] on invalid `config`, `dim == 0`, fatal evaluator error, or if no
/// finite initial point can be found.
pub fn init_pooled_chain<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
) -> Result<PooledChainState, OracleError> {
    if dim == 0 {
        return Err(OracleError::DomainError {
            message: "NUTS requires dim >= 1".to_owned(),
        });
    }
    let identity_metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
    init_pooled_chain_with_metric(
        eval,
        dim,
        chain_id,
        seed,
        config,
        init_candidates,
        &identity_metric,
    )
}

/// Initialize a single chain state for synchronized multi-chain pooled warmup using an
/// explicit `initial_metric` during Hoffman–Gelman Algorithm 4 step-size search.
///
/// Evaluating `find_reasonable_step_size` directly under `initial_metric` prevents step-size
/// collapse on steep/anisotropic targets where the identity metric mismatches coordinate scales.
///
/// # Errors
/// Returns [`OracleError`] on invalid `config`, `dim == 0`, metric dimension mismatch, fatal
/// evaluator error, or if no finite initial point can be found.
pub fn init_pooled_chain_with_metric<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
    initial_metric: &LowRankDiagMetric,
) -> Result<PooledChainState, OracleError> {
    if dim == 0 {
        return Err(OracleError::DomainError {
            message: "NUTS requires dim >= 1".to_owned(),
        });
    }
    if initial_metric.dim() != dim {
        return Err(OracleError::DomainError {
            message: format!(
                "initial_metric dim ({}) does not match target dim ({dim})",
                initial_metric.dim()
            ),
        });
    }
    validate_nuts_config(config)?;

    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, 0);
    let mut found_init: Option<(Vec<f64>, f64, Vec<f64>)> = None;
    for &q0 in init_candidates {
        if q0.len() != dim || !all_finite(q0) {
            continue;
        }
        let mut g0 = vec![0.0; dim];
        match eval.log_density_grad(q0, &mut g0) {
            Ok(EvalOutcome::Finite(lp0)) if lp0.is_finite() && all_finite(&g0) => {
                found_init = Some((q0.to_vec(), lp0, g0));
                break;
            }
            Ok(_) | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {}
            Err(fatal) => return Err(fatal),
        }
    }
    let (theta, lp, grad) = match found_init {
        Some(init) => init,
        None => initialize_chain(eval, dim, &mut init_rng)?,
    };

    let mut ws = NutsWorkspace::new(dim, config.max_tree_depth);
    let initial_eps = match config.initial_step_size {
        Some(eps) => eps.clamp(1e-7, 10.0),
        None => find_reasonable_step_size(
            eval,
            &theta,
            lp,
            &grad,
            initial_metric,
            config.integrator,
            &mut init_rng,
            &mut ws,
        )?,
    };
    let da = DualAveraging::new(initial_eps, config.target_accept);

    Ok(PooledChainState {
        chain_id,
        theta,
        lp,
        grad,
        da,
        eps: initial_eps,
        ws,
        adapter: PairedMetricAdapter::new(dim),
        late_warmup_divergences: 0,
        window_lps: Vec::new(),
        window_disp_sq: 0.0,
        window_moves: 0,
        n_warmup_steps: 0,
        effective_integrator: config.integrator,
    })
}

/// Run warmup steps `start_step..end_step` on one chain against a shared frozen `metric`,
/// accumulating paired `(theta, grad)` samples inside `slow_start..slow_end` and recording
/// per-window movement and log-density diagnostics for synchronized barrier rescue.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
#[allow(clippy::too_many_arguments)]
pub fn run_pooled_warmup_window<E: GradEvaluator, F: FnMut(bool, bool)>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    start_step: usize,
    end_step: usize,
    slow_start: usize,
    slow_end: usize,
    early_depth_end: usize,
    seed: u64,
    config: &NutsConfig,
    on_step: F,
) -> Result<(), OracleError> {
    let _ = run_pooled_warmup_window_until(
        state,
        eval,
        metric,
        start_step,
        end_step,
        slow_start,
        slow_end,
        early_depth_end,
        seed,
        config,
        on_step,
        || false,
    )?;
    Ok(())
}

/// Exact transition and divergence accounting returned by [`run_pooled_warmup_window_stats_until`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PooledWarmupStats {
    /// Total warmup transitions completed during this window call.
    pub completed: usize,
    /// Exact count of completed transitions in the counted post-midpoint window
    /// (`step >= late_warmup_start`).
    pub eligible_transitions: u64,
    /// Exact count of divergent transitions in the counted post-midpoint window
    /// (`step >= late_warmup_start`).
    pub divergences: u64,
}

/// Budget-aware variant of [`run_pooled_warmup_window`] returning exact post-midpoint
/// divergence-window counts alongside the number of completed warmup steps.
///
/// Enables WALNUTS micro-stepping during Stage 3 (`config.enable_walnuts_microstep && step >= slow_end`)
/// so dual averaging tunes `eps` to the production kernel's bulk scale rather than collapsing
/// to plain leapfrog's worst-case neck scale.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_pooled_warmup_window_stats_until<
    E: GradEvaluator,
    F: FnMut(bool, bool),
    S: FnMut() -> bool,
>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    start_step: usize,
    end_step: usize,
    slow_start: usize,
    slow_end: usize,
    early_depth_end: usize,
    seed: u64,
    config: &NutsConfig,
    mut on_step: F,
    mut should_stop: S,
) -> Result<PooledWarmupStats, OracleError> {
    state.window_lps.clear();
    state.window_disp_sq = 0.0;
    state.window_moves = 0;

    if start_step >= end_step {
        return Ok(PooledWarmupStats::default());
    }

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let plain_warmup_config = NutsConfig {
        enable_walnuts_microstep: false,
        ..config.clone()
    };
    let walnuts_warmup_config =
        if config.enable_walnuts_microstep && config.walnuts_max_halvings > 0 {
            NutsConfig {
                integrator: SymplecticIntegrator::Leapfrog,
                ..config.clone()
            }
        } else {
            config.clone()
        };
    let early_warmup_config = NutsConfig {
        max_tree_depth: config.max_tree_depth.min(5),
        ..plain_warmup_config.clone()
    };
    let late_warmup_start = if slow_end > slow_start {
        usize::midpoint(slow_start, slow_end)
    } else {
        slow_start / 2
    };

    let mut prev_theta = state.theta.clone();
    let mut prev_grad = state.grad.clone();
    let mut completed = 0_usize;
    let mut eligible_transitions = 0_u64;
    let mut divergences = 0_u64;
    for step in start_step..end_step {
        if should_stop() {
            break;
        }
        let mut step_rng = Substream::from_phase_key(pilot_key, state.chain_id, (step + 1) as u64);
        let stage3_walnuts =
            config.enable_walnuts_microstep && step >= slow_end && step >= early_depth_end;
        let step_cfg = if step < early_depth_end {
            &early_warmup_config
        } else if stage3_walnuts {
            &walnuts_warmup_config
        } else {
            &plain_warmup_config
        };
        prev_theta.copy_from_slice(&state.theta);
        prev_grad.copy_from_slice(&state.grad);
        let prev_lp = state.lp;
        let (accept_stat, divergent, _energy) = nuts_transition_with_walnuts_da(
            eval,
            &mut state.theta,
            &mut state.lp,
            &mut state.grad,
            metric,
            state.eps,
            step_cfg,
            stage3_walnuts,
            &mut step_rng,
            &mut state.ws,
        )?;
        if should_stop() {
            state.theta.copy_from_slice(&prev_theta);
            state.lp = prev_lp;
            state.grad.copy_from_slice(&prev_grad);
            break;
        }

        let mut disp_sq = 0.0_f64;
        for (&a, &b) in state.theta.iter().zip(prev_theta.iter()) {
            let d = a - b;
            disp_sq += d * d;
        }
        if disp_sq > 0.0 && disp_sq.is_finite() {
            state.window_disp_sq += disp_sq;
            state.window_moves += 1;
        }
        if state.lp.is_finite() {
            state.window_lps.push(state.lp);
        }

        if step >= slow_start && step < slow_end {
            state
                .adapter
                .push_with_lp(&state.theta, &state.grad, state.lp, divergent);
        }
        if step >= late_warmup_start {
            eligible_transitions += 1;
            if divergent {
                divergences += 1;
                state.late_warmup_divergences += 1;
            }
        }

        state.eps = state.da.update(accept_stat);
        state.effective_integrator =
            if step_cfg.enable_walnuts_microstep && step_cfg.walnuts_max_halvings > 0 {
                SymplecticIntegrator::Leapfrog
            } else {
                step_cfg.integrator
            };
        state.n_warmup_steps += 1;
        completed += 1;
        on_step(false, divergent);
    }

    Ok(PooledWarmupStats {
        completed,
        eligible_transitions,
        divergences,
    })
}

/// Budget-aware variant of [`run_pooled_warmup_window`].
///
/// Checks `should_stop()` before and after each transition. If `should_stop()` fires after a
/// transition completes, that transition is cleanly discarded (rolling back `(theta, lp, grad)`
/// without updating adapter, window stats, dual averaging, or `n_warmup_steps`). Returns the
/// number of completed warmup steps.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
#[allow(clippy::too_many_arguments)]
pub fn run_pooled_warmup_window_until<
    E: GradEvaluator,
    F: FnMut(bool, bool),
    S: FnMut() -> bool,
>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    start_step: usize,
    end_step: usize,
    slow_start: usize,
    slow_end: usize,
    early_depth_end: usize,
    seed: u64,
    config: &NutsConfig,
    on_step: F,
    should_stop: S,
) -> Result<usize, OracleError> {
    run_pooled_warmup_window_stats_until(
        state,
        eval,
        metric,
        start_step,
        end_step,
        slow_start,
        slow_end,
        early_depth_end,
        seed,
        config,
        on_step,
        should_stop,
    )
    .map(|stats| stats.completed)
}

/// Compute the median of finite values in `xs`, returning `None` if empty.
fn median_finite(xs: &[f64]) -> Option<f64> {
    let finite = xs.iter().copied().filter(|v| v.is_finite());
    stats::median(&mut finite.collect::<Vec<f64>>())
}

/// Compute warmup-only outlier-chain rescue proposals at a synchronized warmup barrier.
///
/// Identifies chains that are either:
/// - completely stalled (`window_moves == 0` or `window_disp_sq <= 1e-12` or non-finite median `lp`), or
/// - stuck in a low-density tail (`median_lp < best_median_lp - max(25.0, 1.0 * dim)`) **with**
///   evidence of stalled/sluggish exploration (`window_moves <= max(window_len / 5, 2)` or
///   `window_disp_sq < 1e-4 * dim`),
///
/// ONLY when at least one healthy donor chain has `window_moves >= 3` and a finite median
/// log-density. Actively moving chains exploring a legitimate broad equal-mass mode (which can
/// naturally have lower `lp` in high dimensions by `d * ln(sigma_broad / sigma_narrow)`) are
/// never rescued.
///
/// Returns a `Vec` aligned with `states`: `None` for healthy chains and `Some((donor_idx, proposed_theta))`
/// for each rescued chain (never rescuing all chains). Pure CPU with zero evaluator calls so
/// callers can execute [`apply_chain_rescue`] in parallel across Rayon workers or sequentially in WASM.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn rescue_plan_for_barrier(
    states: &[PooledChainState],
    metric: &LowRankDiagMetric,
    seed: u64,
    barrier_idx: u64,
) -> Vec<Option<(usize, Vec<f64>)>> {
    let n_chains = states.len();
    let mut plan: Vec<Option<(usize, Vec<f64>)>> = vec![None; n_chains];
    if n_chains <= 1 {
        return plan;
    }

    let medians: Vec<Option<f64>> = states
        .iter()
        .map(|s| {
            median_finite(&s.window_lps)
                .or_else(|| if s.lp.is_finite() { Some(s.lp) } else { None })
        })
        .collect();

    let dim = metric.dim();
    let min_disp_sq = 1e-4 * (dim as f64);

    // Apply the stall/sluggish predicate BEFORE computing `best_median_lp` so a high-density
    // stalled chain (e.g. trapped after 3 tiny moves) can never set the density cutoff and
    // exclude genuinely moving donor chains.
    let mut completely_stalled_flags = Vec::with_capacity(n_chains);
    let mut sluggish_flags = Vec::with_capacity(n_chains);
    let mut best_median_lp = f64::NEG_INFINITY;
    for (s, med) in states.iter().zip(&medians) {
        let win_len = s.window_lps.len();
        let min_active_moves = (win_len / 5).max(2);
        let completely_stalled =
            s.window_moves == 0 || !s.window_disp_sq.is_finite() || s.window_disp_sq <= 1e-12;
        let sluggish = s.window_moves <= min_active_moves || s.window_disp_sq < min_disp_sq;
        completely_stalled_flags.push(completely_stalled);
        sluggish_flags.push(sluggish);
        if !completely_stalled
            && !sluggish
            && s.window_moves >= 3
            && let Some(m) = *med
            && m > best_median_lp
        {
            best_median_lp = m;
        }
    }
    if !best_median_lp.is_finite() {
        return plan;
    }

    let lp_gap_thresh = 25.0_f64.max(dim as f64);
    let min_healthy_lp = best_median_lp - lp_gap_thresh;

    let mut donors: Vec<usize> = Vec::with_capacity(n_chains);
    let mut need_rescue: Vec<usize> = Vec::new();
    for i in 0..n_chains {
        let s = &states[i];
        let med = medians[i];
        let completely_stalled = completely_stalled_flags[i];
        let sluggish = sluggish_flags[i];
        let is_outlier = completely_stalled
            || med.is_none()
            || (med.is_some_and(|m| m < min_healthy_lp) && sluggish);
        if is_outlier {
            need_rescue.push(i);
        } else if !sluggish && s.window_moves >= 3 && med.is_some_and(|m| m >= min_healthy_lp) {
            donors.push(i);
        }
    }
    if donors.is_empty() || need_rescue.is_empty() || need_rescue.len() >= n_chains {
        return plan;
    }

    let mut z = vec![0.0_f64; dim];
    let mut jitter = vec![0.0_f64; dim];
    for idx in need_rescue {
        let donor_idx = donors[(idx + (barrier_idx as usize)) % donors.len()];
        let donor_theta = &states[donor_idx].theta;
        let mut rng = Substream::new(
            seed ^ 0x5245_5343_5545_0001_u64,
            PhaseDomain::Pilot,
            states[idx].chain_id,
            barrier_idx,
        );
        rng.fill_normal_f64(&mut z);
        metric.apply_whiten_forward(&z, &mut jitter);
        let mut proposed = Vec::with_capacity(dim);
        for j in 0..dim {
            proposed.push(donor_theta[j] + 0.15 * jitter[j]);
        }
        if !all_finite(&proposed) {
            proposed.copy_from_slice(donor_theta);
        }
        plan[idx] = Some((donor_idx, proposed));
    }

    plan
}

/// Compute the geometric-mean step size across all healthy (non-rescued) chains in `states`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn healthy_geometric_mean_eps(
    states: &[PooledChainState],
    rescue_plan: &[Option<(usize, Vec<f64>)>],
) -> f64 {
    let mut log_sum = 0.0_f64;
    let mut count = 0_usize;
    for (s, plan) in states.iter().zip(rescue_plan.iter()) {
        if plan.is_none() && s.eps.is_finite() && s.eps > 0.0 {
            log_sum += s.eps.ln();
            count += 1;
        }
    }
    if count == 0 {
        0.1
    } else {
        (log_sum / (count as f64)).exp().clamp(1e-7, 10.0)
    }
}

/// Apply a warmup-only outlier-chain rescue proposal to one chain.
///
/// Evaluates `proposed_theta`; if outside support, non-finite, or worse than `donor_lp - 10.0`,
/// falls back directly to `(donor_theta, donor_lp, donor_grad)`. Resets dual averaging via
/// `soft_recenter(healthy_geo_eps)` and clears `state.adapter` so pre-rescue outlier draws do
/// not pollute the pooled metric.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
pub fn apply_chain_rescue<E: GradEvaluator>(
    state: &mut PooledChainState,
    donor_theta: &[f64],
    donor_lp: f64,
    donor_grad: &[f64],
    proposed_theta: &[f64],
    healthy_geo_eps: f64,
    eval: &mut E,
) -> Result<(), OracleError> {
    let accepted_prop = match eval.log_density_grad(proposed_theta, &mut state.grad) {
        Ok(EvalOutcome::Finite(lp_prop))
            if lp_prop.is_finite() && all_finite(&state.grad) && lp_prop >= donor_lp - 10.0 =>
        {
            state.theta.copy_from_slice(proposed_theta);
            state.lp = lp_prop;
            true
        }
        Ok(_) | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => false,
        Err(fatal) => return Err(fatal),
    };
    if !accepted_prop {
        state.theta.copy_from_slice(donor_theta);
        state.lp = donor_lp;
        state.grad.copy_from_slice(donor_grad);
    }

    let target_eps = if healthy_geo_eps.is_finite() && healthy_geo_eps > 0.0 {
        healthy_geo_eps.clamp(1e-7, 10.0)
    } else {
        state.eps.clamp(1e-7, 10.0)
    };
    state.da.soft_recenter(target_eps);
    state.eps = target_eps;
    state.adapter.reset();
    state.window_lps.clear();
    state.window_disp_sq = 0.0;
    state.window_moves = 0;
    Ok(())
}

/// Compute the Fisher geometric-mean diagonal inverse mass matrix directly from paired
/// `(positions, grads)` slices using [`WelfordDiag`] and [`write_fisher_inv_mass_from_parts`],
/// shrinking toward the `incumbent` inverse mass (`5` pseudo-observations).
#[must_use]
pub fn fit_fisher_diagonal_from_history(
    positions: &[Vec<f64>],
    grads: &[Vec<f64>],
    incumbent: &[f64],
) -> Vec<f64> {
    let mut inv_mass = incumbent.to_vec();
    let dim = inv_mass.len();
    if dim == 0 {
        return inv_mass;
    }
    let n = positions.len().min(grads.len());
    if n < 2 {
        return inv_mass;
    }
    let mut pos = WelfordDiag::new(dim);
    let mut score = WelfordDiag::new(dim);
    let mut any_invalid = false;
    for t in 0..n {
        let q = &positions[t];
        let g = &grads[t];
        if q.len() == dim && g.len() == dim && all_finite(q) && all_finite(g) {
            pos.push(q);
            score.push(g);
        } else {
            any_invalid = true;
        }
    }
    if pos.n < 2 {
        return inv_mass;
    }
    if any_invalid {
        let mut clean_pos = Vec::with_capacity(pos.n);
        let mut clean_grad = Vec::with_capacity(pos.n);
        for t in 0..n {
            let q = &positions[t];
            let g = &grads[t];
            if q.len() == dim && g.len() == dim && all_finite(q) && all_finite(g) {
                clean_pos.push(q.clone());
                clean_grad.push(g.clone());
            }
        }
        write_fisher_inv_mass_from_parts(&pos, &score, &clean_pos, &clean_grad, &mut inv_mass);
    } else {
        write_fisher_inv_mass_from_parts(&pos, &score, &positions[..n], &grads[..n], &mut inv_mass);
    }
    inv_mass
}

/// Pool paired `(pos, grad)` histories deterministically across `states` in `0..states.len()`
/// order, striding evenly per active chain when `total_hist > max_hist`.
fn collect_pooled_histories(
    states: &[PooledChainState],
    total_hist: usize,
    max_hist: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut pooled_pos_hist: Vec<Vec<f64>> = Vec::with_capacity(total_hist.min(max_hist));
    let mut pooled_grad_hist: Vec<Vec<f64>> = Vec::with_capacity(total_hist.min(max_hist));
    if total_hist <= max_hist {
        for state in states {
            if state.adapter.len() > 0 {
                pooled_pos_hist.extend(state.adapter.pos_hist().iter().cloned());
                pooled_grad_hist.extend(state.adapter.grad_hist().iter().cloned());
            }
        }
    } else {
        let active_chains = states
            .iter()
            .filter(|s| !s.adapter.pos_hist().is_empty())
            .count()
            .max(1);
        let per_chain_cap = (max_hist / active_chains).max(16);
        for state in states {
            let ph = state.adapter.pos_hist();
            let gh = state.adapter.grad_hist();
            if ph.is_empty() {
                continue;
            }
            if ph.len() <= per_chain_cap {
                pooled_pos_hist.extend(ph.iter().cloned());
                pooled_grad_hist.extend(gh.iter().cloned());
            } else {
                for k in 0..per_chain_cap {
                    let idx = (k * ph.len()) / per_chain_cap;
                    pooled_pos_hist.push(ph[idx].clone());
                    pooled_grad_hist.push(gh[idx].clone());
                }
            }
        }
    }
    (pooled_pos_hist, pooled_grad_hist)
}

/// Compute the pooled Fisher geometric-mean diagonal inverse mass matrix across `states`.
#[must_use]
pub fn pooled_fisher_diag(states: &[PooledChainState], dim: usize) -> Vec<f64> {
    pooled_fisher_diag_with_incumbent(states, dim, None)
}

/// Compute the pooled Fisher geometric-mean diagonal inverse mass matrix across `states`,
/// retaining `incumbent` (clamped to `[INV_MASS_MIN, INV_MASS_MAX]`) when fewer than 8
/// valid samples are available instead of reverting to `1.0`.
#[must_use]
pub fn pooled_fisher_diag_with_incumbent(
    states: &[PooledChainState],
    dim: usize,
    incumbent: Option<&[f64]>,
) -> Vec<f64> {
    const POOLED_MAX_HISTORY: usize = 1024;

    let mut inv_mass = match incumbent {
        Some(inc) if inc.len() == dim => inc
            .iter()
            .map(|&v| {
                if v.is_finite() && v > 0.0 {
                    v.clamp(INV_MASS_MIN, INV_MASS_MAX)
                } else {
                    1.0
                }
            })
            .collect(),
        _ => vec![1.0_f64; dim],
    };
    if dim == 0 || states.is_empty() {
        return inv_mass;
    }
    let mut pooled_pos = WelfordDiag::new(dim);
    let mut pooled_score = WelfordDiag::new(dim);
    let mut total_hist = 0_usize;
    for state in states {
        if state.adapter.len() > 0 && state.adapter.pos.mean.len() == dim {
            pooled_pos.merge_from(&state.adapter.pos);
            pooled_score.merge_from(&state.adapter.score);
            total_hist += state.adapter.pos_hist().len();
        }
    }
    let min_samples = if incumbent.is_some() { 8 } else { 2 };
    if pooled_pos.n < min_samples {
        return inv_mass;
    }
    let (pooled_pos_hist, pooled_grad_hist) =
        collect_pooled_histories(states, total_hist, POOLED_MAX_HISTORY);
    write_fisher_inv_mass_from_parts(
        &pooled_pos,
        &pooled_score,
        &pooled_pos_hist,
        &pooled_grad_hist,
        &mut inv_mass,
    );
    inv_mass
}

/// Compute a single chain's local Fisher scale vector `sqrt(inv_mass_diag)` from its current
/// adapter window (for entropy-adjusted basin ELBO `median_lp + sum_j log(hat_s_j)`).
///
/// Returns `None` if `dim == 0` or `state.adapter.len() < 4`.
#[must_use]
pub fn chain_local_fisher_scales(state: &PooledChainState, dim: usize) -> Option<Vec<f64>> {
    if dim == 0 || state.adapter.len() < 4 || state.adapter.pos.mean.len() != dim {
        return None;
    }
    let mut inv_mass = vec![1.0_f64; dim];
    write_fisher_inv_mass_from_parts(
        &state.adapter.pos,
        &state.adapter.score,
        state.adapter.pos_hist(),
        state.adapter.grad_hist(),
        &mut inv_mass,
    );
    let scales = inv_mass
        .into_iter()
        .map(|v| {
            if v.is_finite() && v > 0.0 {
                v.sqrt()
            } else {
                1.0
            }
        })
        .collect();
    Some(scales)
}

/// Pool paired `(theta, grad)` warmup histories deterministically in `0..states.len()` order
/// across all chains with `adapter_sample_count() > 0`, update `metric` according to `(action, config)`,
/// and reset chain adapters when `action` is a reset boundary.
///
/// Returns `(scale_ratio, structure_changed)` so each chain can independently invoke
/// [`adjust_step_size_after_metric_update`] (in parallel on Rayon workers or sequentially in WASM).
#[allow(clippy::too_many_lines)]
pub fn pool_metric_across_chains(
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    action: SlowWindowAction,
    config: &NutsConfig,
) -> (f64, bool) {
    const POOLED_MAX_HISTORY: usize = 1024;

    if action == SlowWindowAction::None || !config.adapt_mass_matrix || states.is_empty() {
        return (1.0, false);
    }
    let dim = metric.dim();

    let mut pooled_pos = WelfordDiag::new(dim);
    let mut pooled_score = WelfordDiag::new(dim);
    let mut total_distinct = 0_usize;
    let mut total_hist = 0_usize;
    for state in states.iter() {
        if state.adapter.len() > 0 {
            pooled_pos.merge_from(&state.adapter.pos);
            pooled_score.merge_from(&state.adapter.score);
            total_distinct += state.adapter.n_distinct;
            total_hist += state.adapter.pos_hist().len();
        }
    }

    let has_enough = total_distinct >= 10 && pooled_pos.n >= 10;
    if !has_enough {
        if action == SlowWindowAction::InstallAndReset {
            for state in states.iter_mut() {
                state.adapter.reset();
            }
        }
        return (1.0, false);
    }

    // Pool paired histories in deterministic 0..states.len() order, striding evenly if total > 1024.
    let (pooled_pos_hist, pooled_grad_hist) =
        collect_pooled_histories(states, total_hist, POOLED_MAX_HISTORY);

    let mut inv_mass = metric.inv_mass_diag().to_vec();
    match config.metric_adaptation {
        MetricAdaptation::WelfordPosition => {
            pooled_pos.write_regularized_variance(&mut inv_mass);
        }
        MetricAdaptation::FisherGeometricMean
        | MetricAdaptation::LowRankFisher
        | MetricAdaptation::BlockDiagLowRankFisher => {
            write_fisher_inv_mass_from_parts(
                &pooled_pos,
                &pooled_score,
                &pooled_pos_hist,
                &pooled_grad_hist,
                &mut inv_mass,
            );
        }
    }

    let old_log_det = metric.log_det_inv_mass();
    let old_has_dense = metric.has_dense();
    let old_rank = metric.rank();
    let old_block_indices: Vec<Vec<usize>> =
        metric.blocks().iter().map(|b| b.indices.clone()).collect();

    match action {
        SlowWindowAction::None => return (1.0, false),
        SlowWindowAction::DiagInstallAndReset => {
            *metric = LowRankDiagMetric::diagonal(&inv_mass);
            for state in states.iter_mut() {
                state.adapter.reset();
            }
        }
        SlowWindowAction::RefreshKeep | SlowWindowAction::InstallAndReset => {
            match config.metric_adaptation {
                MetricAdaptation::WelfordPosition | MetricAdaptation::FisherGeometricMean => {
                    metric.update_diagonal(&inv_mass);
                }
                MetricAdaptation::LowRankFisher => {
                    *metric = LowRankDiagMetric::fit_from_history(
                        &pooled_pos_hist,
                        &pooled_grad_hist,
                        &inv_mass,
                    );
                }
                MetricAdaptation::BlockDiagLowRankFisher => {
                    *metric = LowRankDiagMetric::fit_block_diag_low_rank_from_history(
                        &pooled_pos_hist,
                        &pooled_grad_hist,
                        &inv_mass,
                    );
                }
            }
            if action == SlowWindowAction::InstallAndReset {
                for state in states.iter_mut() {
                    state.adapter.reset();
                }
            }
        }
    }

    let scale_ratio = metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
    let blocks_changed = old_block_indices.len() != metric.blocks().len()
        || old_block_indices
            .iter()
            .zip(metric.blocks().iter())
            .any(|(a, b)| a.as_slice() != b.indices.as_slice());
    let rank_toggled = (old_rank == 0) != (metric.rank() == 0);
    let structure_changed = old_has_dense != metric.has_dense()
        || blocks_changed
        || rank_toggled
        || !(0.35..=3.0).contains(&scale_ratio);
    (scale_ratio, structure_changed)
}

/// Adjust a single chain's step size and dual-averaging state after [`pool_metric_across_chains`].
///
/// Applies smooth `shift_scale(scale_ratio)` whenever `!structure_changed && scale_ratio in [0.35, 3.0]`,
/// and otherwise re-runs Hoffman–Gelman Algorithm 4 (`find_reasonable_step_size`) against the
/// updated `metric` and softly recenters dual averaging.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
#[allow(clippy::too_many_arguments)]
pub fn adjust_step_size_after_metric_update<E: GradEvaluator>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    scale_ratio: f64,
    structure_changed: bool,
    seed: u64,
    barrier_idx: u64,
    config: &NutsConfig,
) -> Result<(), OracleError> {
    adjust_step_size_after_metric_update_until(
        state,
        eval,
        metric,
        scale_ratio,
        structure_changed,
        seed,
        barrier_idx,
        config,
        || false,
    )
}

/// Budget-aware variant of [`adjust_step_size_after_metric_update`].
///
/// Checks `should_stop()` before and after `find_reasonable_step_size`. If `should_stop()` is
/// already `true` beforehand, skips the search and applies smooth [`PooledChainState::shift_step_size_scale`].
/// If `should_stop()` trips during the search (e.g. a budget/deadline guard refused an evaluation
/// with `-inf`, biasing Algorithm 4 toward the `1e-5` floor), discards the aborted search result
/// and applies [`PooledChainState::shift_step_size_scale`] to the unmutated pre-search `(eps, da)`
/// state instead (`StepSizeRefreshGuard.lean`).
///
/// When `should_stop()` stays `false`, this is bit-identical to
/// [`adjust_step_size_after_metric_update`].
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
#[allow(clippy::too_many_arguments)]
pub fn adjust_step_size_after_metric_update_until<E: GradEvaluator, S: FnMut() -> bool>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    scale_ratio: f64,
    structure_changed: bool,
    seed: u64,
    barrier_idx: u64,
    config: &NutsConfig,
    mut should_stop: S,
) -> Result<(), OracleError> {
    if (!structure_changed && (0.35..=3.0).contains(&scale_ratio)) || should_stop() {
        state.shift_step_size_scale(scale_ratio);
    } else {
        let mut rng = Substream::new(
            seed ^ 0x4D45_5452_4943_0001_u64,
            PhaseDomain::Pilot,
            state.chain_id,
            barrier_idx,
        );
        let refreshed_eps = find_reasonable_step_size(
            eval,
            &state.theta,
            state.lp,
            &state.grad,
            metric,
            config.integrator,
            &mut rng,
            &mut state.ws,
        )?;
        if should_stop() {
            state.shift_step_size_scale(scale_ratio);
        } else {
            state.da.soft_recenter(refreshed_eps);
            state.eps = refreshed_eps;
            state.effective_integrator = config.integrator;
        }
    }
    Ok(())
}

/// Clamp outlier refreshed per-chain step sizes into `[0.35 * median_eps, 3.0 * median_eps]`
/// around the cross-chain geometric median after a structural metric refresh during warmup.
///
/// Strictly warmup-only (before parameter freeze), deterministic across local and parallel
/// execution, and prevents a single chain from getting trapped at a 10x tiny `eps` after
/// `find_reasonable_step_size`.
pub fn clamp_pooled_step_sizes_after_refresh(states: &mut [PooledChainState]) {
    if states.len() < 2 {
        return;
    }
    let effective_eps = |s: &PooledChainState| {
        if s.da.m > 0 {
            s.da.final_step_size()
        } else {
            s.eps
        }
    };
    let mut log_eps: Vec<f64> = states
        .iter()
        .filter_map(|s| {
            let e = effective_eps(s);
            if e.is_finite() && e > 0.0 {
                Some(e.ln())
            } else {
                None
            }
        })
        .collect();
    if log_eps.len() < 2 {
        return;
    }
    let median_eps = stats::median(&mut log_eps).map_or(f64::NAN, f64::exp);
    if !median_eps.is_finite() || median_eps <= 0.0 {
        return;
    }
    let lo = (0.35 * median_eps).clamp(1e-7, 10.0);
    let hi = (3.0 * median_eps).clamp(1e-7, 10.0);
    for state in states.iter_mut() {
        let eps_i = effective_eps(state);
        if !eps_i.is_finite() || eps_i < lo || eps_i > hi {
            let clamped = if eps_i.is_finite() {
                eps_i.clamp(lo, hi)
            } else {
                median_eps.clamp(1e-7, 10.0)
            };
            state.eps = clamped;
            state.da.soft_recenter(clamped);
        }
    }
}

/// Execute `n_draws` strictly independent, pi-invariant NUTS production transitions for one
/// chain using its frozen `final_eps = state.final_step_size()` and the frozen pooled `metric`.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval` or `hook`.
#[allow(clippy::too_many_arguments)]
pub fn run_pooled_production<E, H, F>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
    hook: H,
    on_step: F,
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
    run_pooled_production_until(
        state,
        eval,
        metric,
        n_draws,
        1,
        seed,
        config,
        hook,
        on_step,
        || false,
    )
}

/// Budget-aware, thinned variant of [`run_pooled_production`].
///
/// Executes up to `n_draws * thin.max(1)` NUTS transitions straight through with zero lockstep
/// barriers, retaining every `thin`-th transition (`(step + 1) % thin == 0`). Checks
/// `should_stop()` before and after each transition; if `should_stop()` fires, rolls back the
/// aborted transition cleanly and returns the draws collected so far.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval` or `hook`.
#[allow(clippy::too_many_arguments)]
pub fn run_pooled_production_until<E, H, F, S>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    n_draws: usize,
    thin: usize,
    seed: u64,
    config: &NutsConfig,
    mut hook: H,
    mut on_step: F,
    mut should_stop: S,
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
    S: FnMut() -> bool,
{
    let dim = state.theta.len();
    let thin = thin.max(1);
    let total_steps = n_draws.saturating_mul(thin);
    let mut final_eps = state.final_step_size();
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);
    let prod_config = config.production_config(state.n_warmup_steps, state.late_warmup_divergences);
    if state.effective_integrator == SymplecticIntegrator::OmelyanMn2
        && prod_config.integrator == SymplecticIntegrator::Leapfrog
    {
        final_eps *= 0.5;
    }

    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;
    let mut n_max_treedepth = 0_u64;
    state.ws.n_walnuts_reversibility_rejects = 0;

    let mut prev_theta = state.theta.clone();
    let mut prev_grad = state.grad.clone();
    for step in 0..total_steps {
        if should_stop() {
            break;
        }
        prev_theta.copy_from_slice(&state.theta);
        prev_grad.copy_from_slice(&state.grad);
        let prev_lp = state.lp;
        let mut step_rng = Substream::from_phase_key(prod_key, state.chain_id, step as u64);
        let (_accept_stat, divergent, energy) = nuts_transition(
            eval,
            &mut state.theta,
            &mut state.lp,
            &mut state.grad,
            metric,
            final_eps,
            &prod_config,
            &mut step_rng,
            &mut state.ws,
        )?;
        if should_stop() {
            state.theta.copy_from_slice(&prev_theta);
            state.lp = prev_lp;
            state.grad.copy_from_slice(&prev_grad);
            break;
        }
        if divergent {
            n_divergent += 1;
        }
        if state.ws.hit_max_treedepth {
            n_max_treedepth = n_max_treedepth.saturating_add(1);
        }
        let mut hook_rng = Substream::from_phase_key(
            prod_key,
            state.chain_id,
            (total_steps as u64).saturating_add(step as u64),
        );
        hook(
            step,
            eval,
            &mut state.theta,
            &mut state.lp,
            &mut state.grad,
            &mut hook_rng,
        )?;
        if (step + 1) % thin == 0 {
            draws.extend_from_slice(&state.theta);
            energies.push(energy);
        }
        on_step(true, divergent);
    }

    Ok(NutsChainOutput {
        draws,
        energies,
        n_divergent,
        n_max_treedepth,
        n_walnuts_reversibility_rejects: state.ws.n_walnuts_reversibility_rejects,
        final_step_size: final_eps,
        inv_mass_diag: metric.inv_mass_diag.clone(),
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

    // Compute per-parameter rank-split-Rhat, bulk/tail ESS, and MCSE (parallelized across params,
    // reusing one DiagnosticWorkspace per worker thread for zero steady-state allocations).
    let param_stride = n_draws * n_chains;
    #[cfg(feature = "parallel")]
    let param_diags: Vec<_> = (0..n_params)
        .into_par_iter()
        .map_init(
            || DiagnosticWorkspace::new(n_chains, n_draws),
            |ws, p| {
                let param_base = p * param_stride;
                ws.compute_contiguous(
                    &col_major[param_base..param_base + param_stride],
                    n_chains,
                    n_draws,
                )
            },
        )
        .collect();
    #[cfg(not(feature = "parallel"))]
    let param_diags: Vec<_> = {
        let mut ws = DiagnosticWorkspace::new(n_chains, n_draws);
        (0..n_params)
            .map(|p| {
                let param_base = p * param_stride;
                ws.compute_contiguous(
                    &col_major[param_base..param_base + param_stride],
                    n_chains,
                    n_draws,
                )
            })
            .collect()
    };

    let mut split_rank_rhat = Vec::with_capacity(n_params);
    let mut rhat_status = Vec::with_capacity(n_params);
    let mut ess_bulk = Vec::with_capacity(n_params);
    let mut ess_tail = Vec::with_capacity(n_params);
    let mut mcse = Vec::with_capacity(n_params);

    for diag in param_diags {
        split_rank_rhat.push(diag.rhat.value);
        rhat_status.push(diag.rhat.status);
        ess_bulk.push(diag.ess_bulk);
        ess_tail.push(diag.ess_tail);
        mcse.push(diag.mcse);
    }

    let e_bfmi: Vec<f64> = chains.iter().map(|c| compute_e_bfmi(&c.energies)).collect();
    let n_divergent: u64 = chains.iter().map(|c| c.n_divergent).sum();
    let n_walnuts_reversibility_rejects: u64 = chains
        .iter()
        .map(|c| c.n_walnuts_reversibility_rejects)
        .sum();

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
        format!("n_walnuts_reversibility_rejects={n_walnuts_reversibility_rejects}"),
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

    /// Start a one-dimensional workspace at `(theta, p, grad)`.
    fn set_start(ws: &mut NutsWorkspace, point: [f64; 3], lp: f64, h: f64, log_path: f64) {
        let [theta, p, grad] = point;
        ws.start_from(|st_theta, st_p, st_grad, _| {
            st_theta[0] = theta;
            st_p[0] = p;
            st_grad[0] = grad;
            (lp, h, log_path)
        });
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
        let expected_ke = 0.5 * simd::dot(&z, &z);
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
            let lhs = simd::dot(&tmp, &g);
            let rhs = simd::dot(&x, &back);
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
            assert!((simd::dot(&tmp, &g) - simd::dot(&x, &back)).abs() < 1e-12);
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
        assert!((simd::dot(&tmp, &g) - simd::dot(&x, &back)).abs() < 1e-11);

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
        assert!((d_fu - simd::dot(&back, &u)).abs() < 1e-10);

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

        // no_u_turn_rho agrees with explicit rho . (M^{-1} p)
        // and is strictly invariant under orbit reversal (rho, pm, pp) -> (-rho, -pp, -pm).
        let rho: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let pm: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let pp: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        metric.apply_inv_mass(&pm, &mut tmp);
        let ref_m = simd::dot(&rho, &tmp);
        metric.apply_inv_mass(&pp, &mut back);
        let ref_p = simd::dot(&rho, &back);
        let res_fwd = no_u_turn_rho(&rho, &pm, &pp, &metric);
        assert_eq!(res_fwd, ref_m >= 0.0 && ref_p >= 0.0);
        let rev_rho: Vec<f64> = rho.iter().map(|&v| -v).collect();
        let rev_left: Vec<f64> = pp.iter().map(|&v| -v).collect();
        let rev_right: Vec<f64> = pm.iter().map(|&v| -v).collect();
        assert_eq!(
            res_fwd,
            no_u_turn_rho(&rev_rho, &rev_left, &rev_right, &metric)
        );
    }

    #[test]
    fn walnuts_production_config_gating() {
        let base = NutsConfig {
            enable_walnuts_microstep: true,
            ..NutsConfig::default()
        };
        // Auto-gating (default): divergence-free warmup disables WALNUTS in production.
        assert!(!base.production_config(100, 0).enable_walnuts_microstep);
        assert!(base.production_config(100, 3).enable_walnuts_microstep);
        assert!(base.production_config(0, 0).enable_walnuts_microstep);
        // Opt-in: WALNUTS stays on regardless of warmup divergences.
        let always = NutsConfig {
            walnuts_always_in_production: true,
            ..base.clone()
        };
        assert!(always.production_config(100, 0).enable_walnuts_microstep);
        // Never turns WALNUTS on when the user disabled it.
        let off = NutsConfig {
            walnuts_always_in_production: true,
            ..NutsConfig::default()
        };
        assert!(!off.production_config(0, 5).enable_walnuts_microstep);
    }

    #[test]
    fn walnuts_stays_active_in_production_after_zero_divergence_warmup() {
        // Well-conditioned Gaussian: warmup (always plain leapfrog) sees zero divergences.
        // A tiny `walnuts_delta_h` forces dyadic micro-stepping on every step whenever WALNUTS
        // is active, so gradient counts reveal whether it ran in production.
        let run = |cfg: &NutsConfig| {
            let mut target = EquicorrelatedGaussian::new(4, 0.3);
            let out = run_nuts_chain_core(&mut target, 4, 0, 200, 100, 2026_1212, cfg, &[])
                .expect("nuts chain");
            (out, target.eval_count)
        };
        let plain = NutsConfig::default();
        let gated = NutsConfig {
            enable_walnuts_microstep: true,
            walnuts_delta_h: 1e-9,
            walnuts_max_halvings: 3,
            ..NutsConfig::default()
        };
        let always = NutsConfig {
            walnuts_always_in_production: true,
            ..gated.clone()
        };
        let (out_plain, evals_plain) = run(&plain);
        let (out_gated, evals_gated) = run(&gated);
        let (out_always, evals_always) = run(&always);

        // Default gating: zero late-warmup divergences -> production is plain NUTS bit-for-bit.
        assert_eq!(evals_gated, evals_plain);
        assert_eq!(out_gated.draws, out_plain.draws);
        // Opt-in: WALNUTS micro-stepping runs in production (>= 2x the plain gradient work).
        assert!(
            evals_always > 2 * evals_plain,
            "WALNUTS inactive in production: {evals_always} vs {evals_plain} gradient evals"
        );
        assert_ne!(out_always.draws, out_plain.draws);
        assert!(out_always.draws.iter().all(|x| x.is_finite()));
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
        set_start(&mut ws, [10.0, 0.0, -10.0], lp0, h0, 0.0);
        build_tree(
            &mut g1d,
            &metric,
            1.0,
            0,
            1.5,
            h0,
            &cfg_sym,
            false,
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
        set_start(&mut ws, [q1[0], p1[0], g1[0]], lp1, h1, 0.0);
        build_tree(
            &mut g1d,
            &metric,
            -1.0,
            0,
            1.5,
            h1,
            &cfg_sym,
            false,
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

    #[test]
    fn walnuts_level_zero_cost_and_zero_reverse_mass() {
        let mut eval = EquicorrelatedGaussian::new(1, 0.0);
        let metric = LowRankDiagMetric::diagonal(&[1.0]);
        let cfg = NutsConfig {
            enable_walnuts_microstep: true,
            walnuts_max_halvings: 1,
            walnuts_delta_h: 1e-4,
            ..NutsConfig::default()
        };
        let mut ws = NutsWorkspace::new(1, 1);
        let mut rng = Substream::new(42, PhaseDomain::Production, 0, 0);
        set_start(&mut ws, [0.0; 3], 0.0, 0.0, -2.0);
        build_tree(
            &mut eval, &metric, 1.0, 0, 0.1, 0.0, &cfg, false, &mut rng, &mut ws,
        )
        .unwrap();
        assert_eq!(eval.eval_count, 1);
        assert_eq!(ws.cur_sub.log_sum_weight.to_bits(), (-2.0_f64).to_bits());

        // At h=2 the coarse step has error 7.5. Two half steps give (-2,0),
        // whose reverse coarse step has exactly zero energy error.
        set_start(&mut ws, [1.0, -1.5, -1.0], -0.5, 1.625, -2.0);
        build_tree(
            &mut eval, &metric, 1.0, 0, 2.0, 1.625, &cfg, false, &mut rng, &mut ws,
        )
        .unwrap();
        assert_eq!(eval.eval_count, 1 + 1 + 2 + 1);
        assert_eq!(
            ws.cur_sub.log_sum_weight.to_bits(),
            f64::NEG_INFINITY.to_bits()
        );
        assert!(ws.cur_sub.valid && !ws.cur_sub.divergent);
        assert_eq!(ws.n_walnuts_reversibility_rejects, 0);
    }

    #[test]
    fn walnuts_refined_leaf_inherits_path_and_corrects_both_directions() {
        let metric = LowRankDiagMetric::diagonal(&[1.0]);
        let mut eval = DiagGaussian { prec: vec![1.0] };
        let cfg = NutsConfig {
            enable_walnuts_microstep: true,
            walnuts_max_halvings: 1,
            walnuts_delta_h: 0.25,
            ..NutsConfig::default()
        };
        // At h=2, (1,-1) advances to (-1.5,-0.25) via two half steps.
        // The rejected forward and reverse coarse trials have errors 4 and 7/8.
        let continuation = |e: f64| 1.0 - 1.0 / (1.0 + (e / cfg.walnuts_delta_h).powi(6));
        let ratio = (continuation(0.875) / continuation(4.0)).ln();
        for dir in [-1.0, 1.0] {
            let mut rng = Substream::new(1710, PhaseDomain::Production, 0, 0);
            let mut ws = NutsWorkspace::new(1, 1);
            set_start(&mut ws, [1.0, -dir, -1.0], -0.5, 1.0, -0.75);
            build_tree(
                &mut eval, &metric, dir, 0, 2.0, 1.0, &cfg, false, &mut rng, &mut ws,
            )
            .unwrap();
            let sub = &ws.cur_sub;
            assert!(sub.valid && !sub.divergent);
            let minus_lp = ws.pool.meta(sub.minus).log_path;
            let plus_lp = ws.pool.meta(sub.plus).log_path;
            assert!((minus_lp - (-0.75 + ratio)).abs() < 1e-12);
            assert_eq!(minus_lp.to_bits(), plus_lp.to_bits());
            assert!((sub.log_sum_weight - (-0.15625 - 0.75 + ratio)).abs() < 1e-12);
        }
    }

    /// 1D standard normal `U(q) = q² / 2` truncated to `q > -2.0` (`OutsideSupport` for `q <= -2.0`).
    struct TruncatedStandardNormal {
        eval_count: usize,
    }

    impl DensityEvaluator for TruncatedStandardNormal {
        fn dim(&self) -> usize {
            1
        }
        fn log_density(&mut self, x: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            if x[0] <= -2.0 {
                Ok(EvalOutcome::OutsideSupport)
            } else {
                Ok(EvalOutcome::Finite(-0.5 * x[0] * x[0]))
            }
        }
    }

    impl GradEvaluator for TruncatedStandardNormal {
        fn log_density_grad(
            &mut self,
            x: &[f64],
            g: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            self.eval_count += 1;
            if x[0] <= -2.0 {
                Ok(EvalOutcome::OutsideSupport)
            } else {
                g[0] = -x[0];
                Ok(EvalOutcome::Finite(-0.5 * x[0] * x[0]))
            }
        }
    }

    #[test]
    fn walnuts_asymmetric_nonfinite_skipping_cancels_forward_and_reverse() {
        // Regression test for #326: when the coarse k=0 trial lands OutsideSupport in one
        // direction (q = -3 <= -2, treated as infinite energy error: c(inf) = 1, ln c = 0)
        // while the reverse coarse trial is finite (q = +2, error = 7/8), the skipping rule
        // produces exact forward/reverse cancellation in log_path and log_sum_weight.
        let metric = LowRankDiagMetric::diagonal(&[1.0]);
        let cfg = NutsConfig {
            enable_walnuts_microstep: true,
            walnuts_randomized: true,
            walnuts_max_halvings: 1,
            walnuts_delta_h: 0.25,
            ..NutsConfig::default()
        };
        let eps = 2.0;
        let expected_fwd_log_path = -0.000_543_843_114_669_f64;
        let expected_fwd_log_w = -0.156_793_843_114_669_f64;
        assert!((log_continue(0.875, 0.25) - expected_fwd_log_path).abs() < 1e-12);

        // Call 1 (forward, dir = +1): k=0 hits q = -3 (OutsideSupport), skips to k=1 landing
        // at (-1.5, -0.25), reverse j=0 is finite at q = +2 with error 0.875.
        let mut eval = TruncatedStandardNormal { eval_count: 0 };
        let mut ws = NutsWorkspace::new(1, 1);
        let mut rng_fwd = Substream::new(1710, PhaseDomain::Production, 0, 0);
        set_start(&mut ws, [1.0, -1.0, -1.0], -0.5, 1.0, 0.0);
        build_tree(
            &mut eval,
            &metric,
            1.0,
            0,
            eps,
            1.0,
            &cfg,
            false,
            &mut rng_fwd,
            &mut ws,
        )
        .unwrap();
        let fwd_log_path = ws.pool.meta(ws.cur_sub.minus).log_path;
        let fwd_log_w = ws.cur_sub.log_sum_weight;
        assert!(ws.cur_sub.valid && !ws.cur_sub.divergent);
        assert_eq!(ws.n_walnuts_reversibility_rejects, 0);
        assert_eq!(eval.eval_count, 4);
        assert!((ws.pool.theta(ws.cur_sub.plus)[0] - (-1.5)).abs() < 1e-12);
        assert!((ws.pool.p(ws.cur_sub.plus)[0] - (-0.25)).abs() < 1e-12);
        assert!((ws.pool.grad(ws.cur_sub.plus)[0] - 1.5).abs() < 1e-12);
        assert!((ws.pool.meta(ws.cur_sub.plus).lp - (-1.125)).abs() < 1e-12);
        assert!((ws.pool.meta(ws.cur_sub.plus).h - 1.15625).abs() < 1e-12);
        assert_eq!(
            fwd_log_path.to_bits(),
            ws.pool.meta(ws.cur_sub.plus).log_path.to_bits()
        );
        assert!((fwd_log_path - expected_fwd_log_path).abs() < 1e-12);
        assert!((fwd_log_w - expected_fwd_log_w).abs() < 1e-12);

        // Call 2 (reverse, dir = -1): k=0 is finite at q = +2 with error 0.875 (accept prob
        // 64/117713 ~= 0.0005437). Seed 1710's first uniform >= 0.000544 rejects k=0 and
        // refines to k=1 returning to (1.0, -1.0), whose reverse j=0 hits OutsideSupport.
        let mut rng_probe = Substream::new(1710, PhaseDomain::Production, 0, 0);
        let first_u = rng_probe.uniform_f64_half_open();
        assert!(first_u >= 0.000_544);
        let mut eval = TruncatedStandardNormal { eval_count: 0 };
        let mut ws = NutsWorkspace::new(1, 1);
        let mut rng_rev = Substream::new(1710, PhaseDomain::Production, 0, 0);
        set_start(&mut ws, [-1.5, -0.25, 1.5], -1.125, 1.15625, 0.0);
        build_tree(
            &mut eval,
            &metric,
            -1.0,
            0,
            eps,
            1.15625,
            &cfg,
            false,
            &mut rng_rev,
            &mut ws,
        )
        .unwrap();
        let rev_log_path = ws.pool.meta(ws.cur_sub.minus).log_path;
        let rev_log_w = ws.cur_sub.log_sum_weight;
        assert!(ws.cur_sub.valid && !ws.cur_sub.divergent);
        assert_eq!(ws.n_walnuts_reversibility_rejects, 0);
        assert_eq!(eval.eval_count, 4);
        assert!((ws.pool.theta(ws.cur_sub.minus)[0] - 1.0).abs() < 1e-12);
        assert!((ws.pool.p(ws.cur_sub.minus)[0] - (-1.0)).abs() < 1e-12);
        assert!((ws.pool.grad(ws.cur_sub.minus)[0] - (-1.0)).abs() < 1e-12);
        assert!((ws.pool.meta(ws.cur_sub.minus).lp - (-0.5)).abs() < 1e-12);
        assert!((ws.pool.meta(ws.cur_sub.minus).h - 1.0).abs() < 1e-12);
        assert_eq!(
            rev_log_path.to_bits(),
            ws.pool.meta(ws.cur_sub.plus).log_path.to_bits()
        );
        assert!((rev_log_path - (-expected_fwd_log_path)).abs() < 1e-12);
        assert!((fwd_log_path + rev_log_path).abs() < 1e-12);
        assert!((fwd_log_w + rev_log_w).abs() < 1e-12);
    }

    #[test]
    fn validate_nuts_config_rejects_invalid_initial_step_size() {
        assert!(validate_nuts_config(&NutsConfig::default()).is_ok());
        let valid_cfg = NutsConfig {
            initial_step_size: Some(0.25),
            ..NutsConfig::default()
        };
        assert!(validate_nuts_config(&valid_cfg).is_ok());

        for bad_eps in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let cfg = NutsConfig {
                initial_step_size: Some(bad_eps),
                ..NutsConfig::default()
            };
            let err = validate_nuts_config(&cfg).expect_err("invalid initial_step_size must fail");
            assert!(
                matches!(err, OracleError::DomainError { ref message } if message.contains("initial_step_size")),
                "unexpected error for initial_step_size={bad_eps}: {err:?}"
            );

            let mut eval = DiagGaussian { prec: vec![1.0] };
            let pooled_err = init_pooled_chain(&mut eval, 1, 0, 42, &cfg, &[&[0.0]]).unwrap_err();
            assert!(matches!(pooled_err, OracleError::DomainError { .. }));

            let hook_err = run_nuts_chain_with_progress_and_hook(
                &mut eval,
                1,
                0,
                0,
                1,
                42,
                &cfg,
                &[&[0.0]],
                |_, _, _, _, _, _| Ok(()),
                |_, _| {},
            )
            .unwrap_err();
            assert!(matches!(hook_err, OracleError::DomainError { .. }));

            let pretrained_err = run_nuts_chain_with_pretrained_metric(
                &mut eval,
                &[0.0],
                LowRankDiagMetric::diagonal(&[1.0]),
                0.5,
                0,
                1,
                &cfg,
                42,
                0,
                |_, _| {},
            )
            .unwrap_err();
            assert!(matches!(pretrained_err, OracleError::DomainError { .. }));
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn randomized_walnuts_quartic_moments_at_large_step() {
        // For exp(-x^4/4), E[x²] = 2 Γ(3/4)/Γ(1/4) and E[x⁴] = 1.
        struct Quartic;
        impl DensityEvaluator for Quartic {
            fn dim(&self) -> usize {
                1
            }
            fn log_density(&mut self, x: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
                Ok(EvalOutcome::Finite(-0.25 * x[0].powi(4)))
            }
        }
        impl GradEvaluator for Quartic {
            fn log_density_grad(
                &mut self,
                x: &[f64],
                g: &mut [f64],
            ) -> Result<EvalOutcome<f64>, OracleError> {
                g[0] = -x[0].powi(3);
                self.log_density(x)
            }
        }

        let cfg = NutsConfig {
            enable_walnuts_microstep: true,
            walnuts_delta_h: 0.2,
            walnuts_max_halvings: 6,
            max_tree_depth: 5,
            ..NutsConfig::default()
        };
        let metric = LowRankDiagMetric::diagonal(&[1.0]);
        let eps = 1.15;
        let mut flags = 0_usize;
        let out = run_nuts_chain_with_pretrained_metric(
            &mut Quartic,
            &[0.0],
            metric,
            eps,
            0,
            100_000,
            &cfg,
            1710,
            0,
            |prod, div| flags += usize::from(prod && div),
        )
        .unwrap();
        assert_eq!(flags, 0);
        assert_eq!(out.n_divergent, 0);
        assert_eq!(out.n_walnuts_reversibility_rejects, 0);
        let xs = &out.draws[1000..];
        let moment = |p| xs.iter().map(|x| x.powi(p)).sum::<f64>() / xs.len() as f64;
        assert!(moment(1).abs() < 0.025);
        assert!((moment(2) - 0.675_978_24).abs() < 0.025);
        assert!((moment(4) - 1.0).abs() < 0.06);

        // Replay independent single steps from these draws to verify that this
        // test actually exercises the reverse probabilities at refined levels.
        let mut rng = Substream::new(1710, PhaseDomain::Pilot, 0, 0);
        let metric = LowRankDiagMetric::diagonal(&[1.0]);
        let mut ws = NutsWorkspace::new(1, 1);
        let mut refined = 0;
        for &x in &xs[..1000] {
            let p = rng.normal_f64();
            set_start(
                &mut ws,
                [x, p, -x.powi(3)],
                -0.25 * x.powi(4),
                f64::NAN,
                0.0,
            );
            let step =
                walnuts_leapfrog_step(&mut Quartic, &metric, eps, &cfg, Some(&mut rng), &mut ws)
                    .unwrap();
            if matches!(step, WalnutsStepOutcome::Accepted { halvings: 1.., .. }) {
                refined += 1;
            }
        }
        assert!(refined > 200, "only {refined} refined steps");
    }

    #[test]
    fn walnuts_reversibility_rejection_stops_subtree_without_divergence() {
        // Exact counterexample: 1D N(0, 1), q = 5.0, p = -1.0, eps = 3.75, walnuts_delta_h = 4.0.
        // Forward selects k = 2, backward accepts j = 0 -> ReversibilityRejected.
        let mut eval = DiagGaussian { prec: vec![1.0] };
        let metric = LowRankDiagMetric::diagonal(&[1.0]);
        let cfg = NutsConfig {
            max_tree_depth: 1,
            enable_walnuts_microstep: true,
            walnuts_randomized: false,
            walnuts_delta_h: 4.0,
            walnuts_max_halvings: 4,
            ..NutsConfig::default()
        };
        let probe = walnuts_step_probe(&mut eval, &[5.0], &[-1.0], &[1.0], 3.75, &cfg)
            .expect("walnuts_step_probe");
        assert_eq!(probe, WalnutsProbeOutcome::ReversibilityRejected);

        let mut ws = NutsWorkspace::new(1, 1);
        set_start(&mut ws, [5.0, -1.0, -5.0], -12.5, 13.0, 0.0);
        let mut rng = Substream::new(2026_0901, PhaseDomain::Production, 0, 0);
        build_tree(
            &mut eval, &metric, 1.0, 0, 3.75, 13.0, &cfg, false, &mut rng, &mut ws,
        )
        .unwrap();
        assert!(
            !ws.cur_sub.valid,
            "ReversibilityRejected must mark valid=false"
        );
        assert!(!ws.cur_sub.divergent);
        assert_eq!(ws.n_walnuts_reversibility_rejects, 1);

        let oracle = numenomics_core::golden::StandardNormal::new(1);
        let desc = numenomics_core::oracle::LocalOracle::descriptor(&oracle);
        let plan = InferencePlan::nuts(2, 10, 4, 7);
        let mk_chain = |rejects| NutsChainOutput {
            draws: vec![0.0, 0.2, -0.1, 0.3],
            energies: vec![0.5, 0.6, 0.4, 0.7],
            n_divergent: 0,
            n_max_treedepth: 0,
            n_walnuts_reversibility_rejects: rejects,
            final_step_size: 0.5,
            inv_mass_diag: vec![1.0],
        };
        let assembled = assemble_nuts_result(
            &desc,
            &ExecutionDevice::cpu(),
            &plan,
            &[mk_chain(2), mk_chain(3)],
        )
        .unwrap();
        assert!(
            assembled
                .provenance()
                .notes
                .iter()
                .any(|n| n == "n_walnuts_reversibility_rejects=5")
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn omelyan_mn2_exact_time_reversibility_and_gaussian_moments() {
        // 1. Exact time-reversibility (< 1e-12) across diagonal, low-rank, and BdLr metrics:
        //    step(+eps) -> flip momentum -> step(+eps) -> flip momentum == (q0, p0),
        //    and step(+eps) -> step(-eps) == (q0, p0).
        let dim = 6;
        let mut eval = EquicorrelatedGaussian::new(dim, 0.85);
        let mut rng = Substream::new(2026_0902, PhaseDomain::Pilot, 0, 0);

        let diag = vec![0.4, 1.2, 2.5, 0.7, 1.8, 0.9];
        let u0 = vec![1.0 / (dim as f64).sqrt(); dim];
        let blk = SpdBlock::from_lower_cholesky(
            vec![0, 2, 4],
            &[1.1, 0.0, 0.0, 0.45, 0.85, 0.0, -0.3, 0.25, 0.95],
        )
        .expect("valid 3x3 block");
        let metrics = [
            LowRankDiagMetric::diagonal(&diag),
            LowRankDiagMetric::from_parts(&diag, vec![u0.clone()], &[6.0]),
            LowRankDiagMetric::from_parts_with_blocks(&diag, vec![blk], vec![u0], &[4.0]),
        ];

        let mut p_half = vec![0.0; dim];
        let mut vel = vec![0.0; dim];
        let mut q1 = vec![0.0; dim];
        let mut g1 = vec![0.0; dim];
        let mut p1 = vec![0.0; dim];
        let mut q2 = vec![0.0; dim];
        let mut g2 = vec![0.0; dim];
        let mut p2 = vec![0.0; dim];

        for metric in &metrics {
            let q0: Vec<f64> = (0..dim).map(|_| rng.normal_f64() * 1.5).collect();
            let p0: Vec<f64> = (0..dim).map(|_| rng.normal_f64() * 1.2).collect();
            let mut g0 = vec![0.0; dim];
            let EvalOutcome::Finite(lp0) = eval.log_density_grad(&q0, &mut g0).unwrap() else {
                panic!("finite lp0");
            };
            let eps = 0.35;

            // Forward step(+eps)
            let lp1 = omelyan_mn2_step_in_place(
                &mut eval,
                &q0,
                &p0,
                &g0,
                metric,
                eps,
                &mut p_half,
                &mut vel,
                &mut q1,
                &mut g1,
                &mut p1,
            )
            .unwrap()
            .expect("finite fwd MN2 step");

            // Reversibility A: flip momentum, step(+eps), flip momentum back
            let p1_neg: Vec<f64> = p1.iter().map(|&v| -v).collect();
            let _ = omelyan_mn2_step_in_place(
                &mut eval,
                &q1,
                &p1_neg,
                &g1,
                metric,
                eps,
                &mut p_half,
                &mut vel,
                &mut q2,
                &mut g2,
                &mut p2,
            )
            .unwrap()
            .expect("finite flip MN2 step");
            for i in 0..dim {
                assert!(
                    (q2[i] - q0[i]).abs() < 1e-12,
                    "MN2 flip-reversibility q err at {i}: {}",
                    (q2[i] - q0[i]).abs()
                );
                assert!(
                    (-p2[i] - p0[i]).abs() < 1e-12,
                    "MN2 flip-reversibility p err at {i}: {}",
                    (-p2[i] - p0[i]).abs()
                );
            }

            // Reversibility B: step(-eps)
            let _ = omelyan_mn2_step_in_place(
                &mut eval,
                &q1,
                &p1,
                &g1,
                metric,
                -eps,
                &mut p_half,
                &mut vel,
                &mut q2,
                &mut g2,
                &mut p2,
            )
            .unwrap()
            .expect("finite neg-h MN2 step");
            for i in 0..dim {
                assert!((q2[i] - q0[i]).abs() < 1e-12);
                assert!((p2[i] - p0[i]).abs() < 1e-12);
            }

            // Verify MN2 has much smaller Hamiltonian energy error than 1-stage Leapfrog at same eps.
            let h0 = -lp0 + metric.kinetic_energy(&p0);
            let h1_mn2 = -lp1 + metric.kinetic_energy(&p1);
            let lp1_lf = leapfrog_step_in_place(
                &mut eval,
                &q0,
                &p0,
                &g0,
                metric,
                eps,
                &mut p_half,
                &mut vel,
                &mut q2,
                &mut g2,
                &mut p2,
            )
            .unwrap()
            .expect("finite lf step");
            let h1_lf = -lp1_lf + metric.kinetic_energy(&p2);
            assert!(
                (h1_mn2 - h0).abs() < (h1_lf - h0).abs() * 0.5,
                "MN2 |dH|={} should be well below Leapfrog |dH|={}",
                (h1_mn2 - h0).abs(),
                (h1_lf - h0).abs()
            );
        }

        // 2. Exact correlated-Gaussian posterior moments with NUTS + SymplecticIntegrator::OmelyanMn2.
        let corr_dim = 4;
        let rho = 0.80_f64;
        let cfg = NutsConfig {
            metric_adaptation: MetricAdaptation::FisherGeometricMean,
            integrator: SymplecticIntegrator::OmelyanMn2,
            ..NutsConfig::default()
        };
        let n_chains = 4_u32;
        let n_draws = 500_usize;
        let mut all_draws: Vec<Vec<f64>> = Vec::with_capacity(n_chains as usize * n_draws);
        for c in 0..n_chains {
            let mut g_eval = EquicorrelatedGaussian::new(corr_dim, rho);
            let out =
                run_nuts_chain_core(&mut g_eval, corr_dim, c, 250, n_draws, 2026_0903, &cfg, &[])
                    .expect("OmelyanMn2 NUTS must succeed");
            assert_eq!(out.n_divergent, 0);
            for t in 0..n_draws {
                all_draws.push(out.draws[t * corr_dim..(t + 1) * corr_dim].to_vec());
            }
        }
        let n_tot = all_draws.len() as f64;
        let mut means = vec![0.0; corr_dim];
        for row in &all_draws {
            for j in 0..corr_dim {
                means[j] += row[j];
            }
        }
        for m in &mut means {
            *m /= n_tot;
            assert!(
                m.abs() < 0.15,
                "OmelyanMn2 posterior mean {m} too far from 0"
            );
        }
        // Check diagonal variances (~1.0) and off-diagonal covariances (~rho = 0.80).
        for i in 0..corr_dim {
            for j in i..corr_dim {
                let cov_ij: f64 = all_draws
                    .iter()
                    .map(|row| (row[i] - means[i]) * (row[j] - means[j]))
                    .sum::<f64>()
                    / (n_tot - 1.0);
                let expected = if i == j { 1.0 } else { rho };
                assert!(
                    (cov_ij - expected).abs() < 0.18,
                    "OmelyanMn2 cov[{i},{j}] = {cov_ij:.3}, expected {expected:.3}"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn bdlr_metric_exact_identities_and_20_blocks_plus_global_coupling() {
        struct BlockCorrGaussian {
            n_blocks: usize,
            rho: f64,
        }
        impl DensityEvaluator for BlockCorrGaussian {
            fn dim(&self) -> usize {
                self.n_blocks * 3
            }
            fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
                let a = 1.0 / (1.0 - self.rho);
                let c = self.rho / ((1.0 - self.rho) * (1.0 + 2.0 * self.rho));
                let mut quad = 0.0;
                for b in 0..self.n_blocks {
                    let s = &theta[b * 3..b * 3 + 3];
                    let sum = s[0] + s[1] + s[2];
                    let sq = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                    quad += a * sq - c * sum * sum;
                }
                Ok(EvalOutcome::Finite(-0.5 * quad))
            }
        }
        impl GradEvaluator for BlockCorrGaussian {
            fn log_density_grad(
                &mut self,
                theta: &[f64],
                grad_out: &mut [f64],
            ) -> Result<EvalOutcome<f64>, OracleError> {
                let a = 1.0 / (1.0 - self.rho);
                let c = self.rho / ((1.0 - self.rho) * (1.0 + 2.0 * self.rho));
                let mut quad = 0.0;
                for b in 0..self.n_blocks {
                    let base = b * 3;
                    let s = &theta[base..base + 3];
                    let sum = s[0] + s[1] + s[2];
                    let sq = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                    quad += a * sq - c * sum * sum;
                    for r in 0..3 {
                        grad_out[base + r] = -(a * s[r] - c * sum);
                    }
                }
                Ok(EvalOutcome::Finite(-0.5 * quad))
            }
        }

        // Part 1: Exact algebraic identities on heterogeneous BdLr metric (D + disjoint blocks + global LR).
        let dim = 24_usize;
        let mut rng = Substream::new(2026_0904, PhaseDomain::Pilot, 0, 0);
        let diag: Vec<f64> = (0..dim).map(|i| 0.25 + 0.17 * (i as f64)).collect();
        let blocks = vec![
            SpdBlock::from_lower_cholesky(vec![0, 1], &[1.4, 0.0, -0.6, 0.8]).unwrap(),
            SpdBlock::from_lower_cholesky(
                vec![2, 5, 9],
                &[1.2, 0.0, 0.0, 0.5, 0.9, 0.0, -0.4, 0.35, 1.3],
            )
            .unwrap(),
            SpdBlock::from_lower_cholesky(
                vec![10, 11, 12, 13],
                &[
                    0.9, 0.0, 0.0, 0.0, //
                    0.3, 1.1, 0.0, 0.0, //
                    -0.25, 0.4, 0.85, 0.0, //
                    0.15, -0.2, 0.5, 1.25,
                ],
            )
            .unwrap(),
        ];
        let raw_basis: Vec<Vec<f64>> = (0..3)
            .map(|_| (0..dim).map(|_| rng.normal_f64()).collect())
            .collect();
        let deltas = [5.5, -0.7, 2.3];
        let metric = LowRankDiagMetric::from_parts_with_blocks(&diag, blocks, raw_basis, &deltas);
        assert!(!metric.is_diagonal());
        assert_eq!(metric.num_blocks(), 3);
        assert_eq!(metric.rank(), 3);

        // Build exact dense M^{-1} and M column-by-column to verify log_det and M^{-1} (M v) == v.
        let mut m_inv_dense = Mat::<f64>::zeros(dim, dim);
        let mut m_dense = Mat::<f64>::zeros(dim, dim);
        let mut basis_e = vec![0.0; dim];
        let mut tmp1 = vec![0.0; dim];
        let mut tmp2 = vec![0.0; dim];
        let mut out = vec![0.0; dim];
        for j in 0..dim {
            basis_e.fill(0.0);
            basis_e[j] = 1.0;
            metric.apply_inv_mass(&basis_e, &mut tmp1);
            for i in 0..dim {
                m_inv_dense[(i, j)] = tmp1[i];
            }
            // M e_j = M^{1/2} (M^{1/2})^T e_j
            metric.apply_sqrt_mass_transpose(&basis_e, &mut tmp1);
            metric.apply_sqrt_mass(&tmp1, &mut tmp2);
            for i in 0..dim {
                m_dense[(i, j)] = tmp2[i];
            }
            // Verify M^{-1} (M e_j) == e_j
            metric.apply_inv_mass(&tmp2, &mut out);
            for (i, &val) in out.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (val - expected).abs() < 1e-12,
                    "BdLr (M^-1 M)[{i},{j}] = {val}, expected {expected}"
                );
            }
            // Verify (M^{1/2})^T M^{-1} M^{1/2} e_j == e_j
            metric.apply_sqrt_mass(&basis_e, &mut tmp1);
            metric.apply_inv_mass(&tmp1, &mut tmp2);
            metric.apply_sqrt_mass_transpose(&tmp2, &mut out);
            for (i, &val) in out.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((val - expected).abs() < 1e-12);
            }
            // Verify S^{-1} S e_j == e_j
            metric.apply_whiten_forward(&basis_e, &mut tmp1);
            metric.apply_sqrt_mass_transpose(&tmp1, &mut out);
            for (i, &val) in out.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((val - expected).abs() < 1e-12);
            }
        }

        // Exact log_det_inv_mass via dense Cholesky of M^{-1}.
        let chol = m_inv_dense
            .as_ref()
            .llt(faer::Side::Lower)
            .expect("BdLr M^{-1} must be strictly SPD");
        let l_dense = chol.L();
        let dense_log_det: f64 = (0..dim).map(|i| 2.0 * l_dense[(i, i)].ln()).sum();
        assert!(
            (metric.log_det_inv_mass() - dense_log_det).abs() < 1e-11,
            "BdLr log_det_inv_mass={} vs dense={dense_log_det}",
            metric.log_det_inv_mass()
        );

        // Verify adjoint <S x, g> == <x, S^T g>, fused helpers, kinetic_energy, and no_u_turn_rho.
        let vec_x: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let vec_g: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let vec_u: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        metric.apply_whiten_forward(&vec_x, &mut tmp1);
        metric.apply_whiten_force(&vec_g, &mut tmp2);
        assert!((simd::dot(&tmp1, &vec_g) - simd::dot(&vec_x, &tmp2)).abs() < 1e-11);

        let mut f_buf = vec![0.0; dim];
        let (ok, f_sq, d_fu) = metric.whiten_force_with_stats(&vec_g, &vec_u, &mut f_buf);
        assert!(ok);
        assert!((f_sq - norm_sq_slice(&tmp2)).abs() < 1e-11);
        assert!((d_fu - simd::dot(&tmp2, &vec_u)).abs() < 1e-11);

        metric.apply_sqrt_mass(&vec_x, &mut tmp1);
        assert!((metric.kinetic_energy(&tmp1) - 0.5 * norm_sq_slice(&vec_x)).abs() < 1e-11);

        let rho: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let p_minus: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let p_plus: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        metric.apply_inv_mass(&p_minus, &mut tmp1);
        let ref_m = simd::dot(&rho, &tmp1);
        metric.apply_inv_mass(&p_plus, &mut tmp2);
        let ref_p = simd::dot(&rho, &tmp2);
        let res_fwd = no_u_turn_rho(&rho, &p_minus, &p_plus, &metric);
        assert_eq!(res_fwd, ref_m >= 0.0 && ref_p >= 0.0);
        let rev_rho: Vec<f64> = rho.iter().map(|&v| -v).collect();
        let rev_p_minus: Vec<f64> = p_plus.iter().map(|&v| -v).collect();
        let rev_p_plus: Vec<f64> = p_minus.iter().map(|&v| -v).collect();
        assert_eq!(
            res_fwd,
            no_u_turn_rho(&rev_rho, &rev_p_minus, &rev_p_plus, &metric)
        );

        // Verify empirical p ~ N(0, M) has exact E[p^T M^{-1} p] == d and Cov(p) == M.
        let n_mc = 16_000_usize;
        let mut p_buf = vec![0.0; dim];
        let mut quad_sum = 0.0_f64;
        let mut emp_cov_01 = 0.0_f64;
        let mut emp_var_0 = 0.0_f64;
        for _ in 0..n_mc {
            metric.sample_momentum(&mut rng, &mut p_buf);
            quad_sum += 2.0 * metric.kinetic_energy(&p_buf);
            emp_var_0 += p_buf[0] * p_buf[0];
            emp_cov_01 += p_buf[0] * p_buf[1];
        }
        let mean_quad = quad_sum / (n_mc as f64);
        assert!(
            (mean_quad - (dim as f64)).abs() < 0.25,
            "E[p^T M^-1 p] = {mean_quad:.3}, expected {dim}"
        );
        assert!(
            (emp_var_0 / (n_mc as f64) - m_dense[(0, 0)]).abs()
                < 0.08 * m_dense[(0, 0)].abs().max(1.0)
        );
        assert!(
            (emp_cov_01 / (n_mc as f64) - m_dense[(0, 1)]).abs()
                < 0.08 * m_dense[(0, 0)].abs().max(1.0)
        );

        // Part 2: Statistical recovery on 20 blocks of 3x3 correlated Gaussians + global coupling (60D).
        // Construct Sigma = B + alpha * u_g u_g^T where B is 20 blocks of 3x3 equicorrelated
        // covariance (rho_b = 0.85) and u_g = 1 / sqrt(60) has large global variance alpha = 12.0.
        let n_blocks = 20_usize;
        let b_dim = 3_usize;
        let d_tot = n_blocks * b_dim;
        let rho_b = 0.85_f64;
        let alpha_g = 12.0_f64;
        // Exact precision of each 3x3 block: a_b I - c_b 1 1^T
        let a_b = 1.0 / (1.0 - rho_b);
        let c_b = rho_b / ((1.0 - rho_b) * (1.0 + 2.0 * rho_b));
        // B^{-1} 1 = (a_b - 3 c_b) 1 = (1 / (1 + 2 rho_b)) 1
        let inv_block_row_sum = 1.0 / (1.0 + 2.0 * rho_b);
        // Sherman-Morrison for (B + alpha u_g u_g^T)^{-1}:
        // u_g^T B^{-1} u_g = inv_block_row_sum
        let sm_denom = 1.0 + alpha_g * inv_block_row_sum;
        let sm_coeff =
            (alpha_g * inv_block_row_sum * inv_block_row_sum) / (sm_denom * (d_tot as f64));

        let sqrt_rho_b = rho_b.sqrt();
        let sqrt_1m_rho_b = (1.0 - rho_b).sqrt();
        let sqrt_alpha = alpha_g.sqrt();
        let inv_sqrt_d = 1.0 / (d_tot as f64).sqrt();

        let n_samples = 256_usize;
        let mut pos_bdlr = Vec::with_capacity(n_samples);
        let mut grad_bdlr = Vec::with_capacity(n_samples);
        let mut adapter = PairedMetricAdapter::new(d_tot);
        for _ in 0..n_samples {
            let z_global = rng.normal_f64();
            let mut sample_q = vec![0.0; d_tot];
            for blk_idx in 0..n_blocks {
                let z_blk = rng.normal_f64();
                for r in 0..b_dim {
                    let idx = blk_idx * b_dim + r;
                    sample_q[idx] = sqrt_rho_b * z_blk
                        + sqrt_1m_rho_b * rng.normal_f64()
                        + sqrt_alpha * inv_sqrt_d * z_global;
                }
            }
            // Exact gradient g = -Sigma^{-1} q = -(B^{-1} q - sm_coeff * (1^T q) * 1)
            let q_sum: f64 = sample_q.iter().sum();
            let mut sample_g = vec![0.0; d_tot];
            for blk_idx in 0..n_blocks {
                let base = blk_idx * b_dim;
                let blk_sum = sample_q[base] + sample_q[base + 1] + sample_q[base + 2];
                for r in 0..b_dim {
                    let b_inv_q = a_b * sample_q[base + r] - c_b * blk_sum;
                    sample_g[base + r] = -(b_inv_q - sm_coeff * q_sum);
                }
            }
            adapter.push(&sample_q, &sample_g, false);
            pos_bdlr.push(sample_q);
            grad_bdlr.push(sample_g);
        }

        let mut inv_diag = vec![1.0; d_tot];
        adapter.write_fisher_inv_mass(&mut inv_diag);
        let fitted = LowRankDiagMetric::fit_block_diag_low_rank_from_history(
            &pos_bdlr, &grad_bdlr, &inv_diag,
        );
        assert_eq!(
            fitted.num_blocks(),
            n_blocks,
            "expected all {n_blocks} disjoint 3x3 blocks recovered, got {}",
            fitted.num_blocks()
        );
        for blk in fitted.blocks() {
            assert_eq!(blk.block_dim(), 3);
        }
        assert!(
            fitted.rank() >= 1,
            "expected global coupling direction recovered on block-whitened residual, got rank {}",
            fitted.rank()
        );

        // Part 3: Isotropic 64D Gaussian must yield zero blocks and zero low-rank directions.
        let iso_dim = 64_usize;
        let mut iso_pos = Vec::with_capacity(120);
        let mut iso_grad = Vec::with_capacity(120);
        for _ in 0..120 {
            let iso_q: Vec<f64> = (0..iso_dim).map(|_| rng.normal_f64()).collect();
            let iso_g: Vec<f64> = iso_q.iter().map(|&v| -v).collect();
            iso_pos.push(iso_q);
            iso_grad.push(iso_g);
        }
        let iso_bdlr = LowRankDiagMetric::fit_block_diag_low_rank_from_history(
            &iso_pos,
            &iso_grad,
            &vec![1.0; iso_dim],
        );
        assert_eq!(iso_bdlr.num_blocks(), 0);
        assert_eq!(iso_bdlr.rank(), 0);

        // Part 4: End-to-end BlockDiagLowRankFisher NUTS on a 12D block-correlated Gaussian.
        let mut b_eval = BlockCorrGaussian {
            n_blocks: 4,
            rho: 0.90,
        };
        let bdlr_cfg = NutsConfig {
            metric_adaptation: MetricAdaptation::BlockDiagLowRankFisher,
            ..NutsConfig::default()
        };
        let out = run_nuts_chain_core(&mut b_eval, 12, 0, 250, 300, 2026_0905, &bdlr_cfg, &[])
            .expect("BlockDiagLowRankFisher NUTS must succeed");
        assert_eq!(out.n_divergent, 0);
        let m0: f64 = (0..300).map(|t| out.draws[t * 12]).sum::<f64>() / 300.0;
        assert!(
            m0.abs() < 0.35,
            "BdLr NUTS coord 0 mean {m0} too far from 0"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn pooled_warmup_metric_pooling_and_outlier_chain_rescue() {
        struct TrappedPocketGaussian {
            prec: Vec<f64>,
        }
        impl DensityEvaluator for TrappedPocketGaussian {
            fn dim(&self) -> usize {
                self.prec.len()
            }
            fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
                let lp1: f64 = theta
                    .iter()
                    .zip(&self.prec)
                    .map(|(&x, &p)| -0.5 * p * x * x)
                    .sum();
                let lp2: f64 = -60.0
                    + theta
                        .iter()
                        .map(|&x| {
                            let d = x - 40.0;
                            -0.5 * 1e8 * d * d
                        })
                        .sum::<f64>();
                Ok(EvalOutcome::Finite(log_add_exp(lp1, lp2)))
            }
        }
        impl GradEvaluator for TrappedPocketGaussian {
            fn log_density_grad(
                &mut self,
                theta: &[f64],
                grad_out: &mut [f64],
            ) -> Result<EvalOutcome<f64>, OracleError> {
                let lp1: f64 = theta
                    .iter()
                    .zip(&self.prec)
                    .map(|(&x, &p)| -0.5 * p * x * x)
                    .sum();
                let lp2: f64 = -60.0
                    + theta
                        .iter()
                        .map(|&x| {
                            let d = x - 40.0;
                            -0.5 * 1e8 * d * d
                        })
                        .sum::<f64>();
                let lp = log_add_exp(lp1, lp2);
                let w1 = (lp1 - lp).exp();
                let w2 = (lp2 - lp).exp();
                for (i, (&x, &p)) in theta.iter().zip(&self.prec).enumerate() {
                    grad_out[i] = w1 * (-p * x) + w2 * (-1e8 * (x - 40.0));
                }
                Ok(EvalOutcome::Finite(lp))
            }
        }
        struct EqualMassBroadNarrow20D;
        impl DensityEvaluator for EqualMassBroadNarrow20D {
            fn dim(&self) -> usize {
                20
            }
            fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
                let d_f = 20.0_f64;
                let lp_narrow: f64 = theta.iter().map(|&x| -0.5 * x * x).sum();
                let lp_broad: f64 = -d_f * 4.0_f64.ln()
                    + theta
                        .iter()
                        .map(|&x| {
                            let dx = x - 50.0;
                            -0.5 * (dx * dx) / 16.0
                        })
                        .sum::<f64>();
                Ok(EvalOutcome::Finite(log_add_exp(lp_narrow, lp_broad)))
            }
        }
        impl GradEvaluator for EqualMassBroadNarrow20D {
            fn log_density_grad(
                &mut self,
                theta: &[f64],
                grad_out: &mut [f64],
            ) -> Result<EvalOutcome<f64>, OracleError> {
                let d_f = 20.0_f64;
                let lp_narrow: f64 = theta.iter().map(|&x| -0.5 * x * x).sum();
                let lp_broad: f64 = -d_f * 4.0_f64.ln()
                    + theta
                        .iter()
                        .map(|&x| {
                            let dx = x - 50.0;
                            -0.5 * (dx * dx) / 16.0
                        })
                        .sum::<f64>();
                let lp = log_add_exp(lp_narrow, lp_broad);
                let w_n = (lp_narrow - lp).exp();
                let w_b = (lp_broad - lp).exp();
                for (i, &x) in theta.iter().enumerate() {
                    grad_out[i] = w_n * (-x) + w_b * (-(x - 50.0) / 16.0);
                }
                Ok(EvalOutcome::Finite(lp))
            }
        }

        // 1. Verify build_pooled_warmup_windows invariants across warmup lengths.
        for &n_warmup in &[0_usize, 20, 50, 100, 250, 300, 500] {
            let windows = build_pooled_warmup_windows(n_warmup, true);
            if n_warmup == 0 {
                assert_eq!(windows, Vec::new());
                continue;
            }
            assert_eq!(windows.first().unwrap().0, 0);
            assert_eq!(windows.last().unwrap().1, n_warmup);
            for pair in windows.windows(2) {
                assert_eq!(
                    pair[0].1, pair[1].0,
                    "windows must contiguously partition 0..n_warmup"
                );
            }
            // Terminal window must have frozen metric (Action::None) and allow_rescue == false.
            let last = windows.last().unwrap();
            assert_eq!(last.2, SlowWindowAction::None);
            assert!(!last.3);
            if n_warmup >= 100 {
                assert!(
                    windows.iter().any(|w| w.3),
                    "n_warmup={n_warmup} must have at least one early/mid rescue barrier"
                );
            }
        }

        // 2. Synchronized 4-chain pooled warmup + outlier-chain rescue + frozen production.
        // Anisotropic Gaussian at origin plus a tiny trapped low-density pocket at `theta = 40.0`
        // (log-weight `-60.0`) so chain 3 initialized at `40.0` stays trapped until barrier rescue.
        let dim = 8_usize;
        let prec: Vec<f64> = (0..dim)
            .map(|j| if j % 2 == 0 { 0.25 } else { 9.0 })
            .collect();
        let n_chains = 4_usize;
        let n_warmup = 200_usize;
        let n_draws = 250_usize;
        let seed = 2026_0906_u64;
        let cfg = NutsConfig {
            metric_adaptation: MetricAdaptation::LowRankFisher,
            ..NutsConfig::default()
        };

        let run_pooled = || -> (Vec<NutsChainOutput>, LowRankDiagMetric, Vec<usize>) {
            let mut evals: Vec<TrappedPocketGaussian> = (0..n_chains)
                .map(|_| TrappedPocketGaussian { prec: prec.clone() })
                .collect();
            let healthy_init = vec![0.1; dim];
            let trapped_init = vec![40.0; dim];

            let mut states: Vec<PooledChainState> = (0..n_chains)
                .map(|c| {
                    let init_slice: &[f64] = if c == 3 { &trapped_init } else { &healthy_init };
                    init_pooled_chain(
                        &mut evals[c],
                        dim,
                        u32::try_from(c).unwrap(),
                        seed,
                        &cfg,
                        &[init_slice],
                    )
                    .expect("init_pooled_chain")
                })
                .collect();

            let mut metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
            let (slow_start, slow_end, early_depth_end) =
                pooled_warmup_bounds(n_warmup, cfg.adapt_mass_matrix);
            let windows = build_pooled_warmup_windows(n_warmup, cfg.adapt_mass_matrix);
            let mut rescued_chains = Vec::new();

            for (barrier_idx, &(start_step, end_step, action, allow_rescue)) in
                windows.iter().enumerate()
            {
                for c in 0..n_chains {
                    run_pooled_warmup_window(
                        &mut states[c],
                        &mut evals[c],
                        &metric,
                        start_step,
                        end_step,
                        slow_start,
                        slow_end,
                        early_depth_end,
                        seed,
                        &cfg,
                        |_is_draw, _div| {},
                    )
                    .expect("run_pooled_warmup_window");
                }

                if allow_rescue {
                    let plan = rescue_plan_for_barrier(&states, &metric, seed, barrier_idx as u64);
                    let geo_eps = healthy_geometric_mean_eps(&states, &plan);
                    let snapshots: Vec<(Vec<f64>, f64, Vec<f64>)> = states
                        .iter()
                        .map(|s| (s.theta.clone(), s.lp, s.grad.clone()))
                        .collect();
                    for c in 0..n_chains {
                        if let Some((donor_idx, ref proposed_theta)) = plan[c] {
                            rescued_chains.push(c);
                            let (ref d_th, d_lp, ref d_g) = snapshots[donor_idx];
                            apply_chain_rescue(
                                &mut states[c],
                                d_th,
                                d_lp,
                                d_g,
                                proposed_theta,
                                geo_eps,
                                &mut evals[c],
                            )
                            .expect("apply_chain_rescue");
                            assert_eq!(states[c].adapter_sample_count(), 0);
                        }
                    }
                }

                let (scale_ratio, structure_changed) =
                    pool_metric_across_chains(&mut states, &mut metric, action, &cfg);
                if action != SlowWindowAction::None {
                    for c in 0..n_chains {
                        adjust_step_size_after_metric_update(
                            &mut states[c],
                            &mut evals[c],
                            &metric,
                            scale_ratio,
                            structure_changed,
                            seed,
                            barrier_idx as u64,
                            &cfg,
                        )
                        .expect("adjust_step_size_after_metric_update");
                    }
                }
            }

            let outputs: Vec<NutsChainOutput> = (0..n_chains)
                .map(|c| {
                    run_pooled_production(
                        &mut states[c],
                        &mut evals[c],
                        &metric,
                        n_draws,
                        seed,
                        &cfg,
                        |_step, _eval, _th, _lp, _g, _rng| Ok(()),
                        |_is_draw, _div| {},
                    )
                    .expect("run_pooled_production")
                })
                .collect();

            (outputs, metric, rescued_chains)
        };

        let (out1, metric1, rescued1) = run_pooled();
        let (out2, metric2, rescued2) = run_pooled();

        // 100% bit-identical deterministic replay across repeated runs.
        assert_eq!(out1, out2);
        assert_eq!(metric1, metric2);
        assert_eq!(rescued1, rescued2);
        assert_eq!(
            rescued1,
            vec![3],
            "expected ONLY trapped outlier chain 3 to be rescued, got {rescued1:?}"
        );

        // Pooled metric accurately recovers diagonal inverse mass 1 / prec.
        for (j, (&p, &im)) in prec.iter().zip(metric1.inv_mass_diag()).enumerate() {
            let ratio = im * p;
            assert!(
                (0.4..=2.5).contains(&ratio),
                "pooled inv_mass[{j}]={im} vs true 1/prec={} (ratio={ratio})",
                1.0 / p
            );
        }

        // All 4 chains (including rescued chain 3!) have zero production divergences and accurate moments.
        for (c, ch) in out1.iter().enumerate() {
            assert_eq!(ch.n_divergent, 0, "chain {c} had divergences");
            let mean0: f64 =
                (0..n_draws).map(|t| ch.draws[t * dim]).sum::<f64>() / (n_draws as f64);
            assert!(
                mean0.abs() < 0.7,
                "chain {c} coord 0 mean {mean0} too far from 0 (rescue failed?)"
            );
        }

        // 3. Broad vs narrow equal-mass 20D bimodal Gaussian (sigma = 4.0 vs sigma = 1.0):
        //    The broad mode has lower log-density by 20 * ln(4) ~= 27.73 nats (> lp_gap_thresh=25),
        //    yet actively moving chains exploring the broad mode must NOT be erroneously rescued.
        let bm_dim = 20_usize;
        let bm_metric = LowRankDiagMetric::diagonal(&vec![1.0; bm_dim]);
        let narrow_init = vec![0.1; bm_dim];
        let broad_init = vec![50.0; bm_dim];
        let mut bm_evals: Vec<EqualMassBroadNarrow20D> =
            (0..4).map(|_| EqualMassBroadNarrow20D).collect();
        let mut bm_states: Vec<PooledChainState> = (0..4)
            .map(|c| {
                let init_slice: &[f64] = if c < 2 { &narrow_init } else { &broad_init };
                init_pooled_chain(
                    &mut bm_evals[c],
                    bm_dim,
                    u32::try_from(c).unwrap(),
                    2026_0907,
                    &cfg,
                    &[init_slice],
                )
                .expect("init bimodal chain")
            })
            .collect();
        for c in 0..4 {
            run_pooled_warmup_window(
                &mut bm_states[c],
                &mut bm_evals[c],
                &bm_metric,
                0,
                30,
                15,
                120,
                30,
                2026_0907,
                &cfg,
                |_is_draw, _div| {},
            )
            .expect("bimodal warmup window");
        }
        // Confirm the broad-mode chains really do have > 25 nat lower median lp AND active motion.
        let med_narrow = median_finite(&bm_states[0].window_lps).expect("narrow med");
        let med_broad = median_finite(&bm_states[2].window_lps).expect("broad med");
        assert!(
            med_narrow - med_broad > 25.0,
            "expected > 25 nat lp gap between narrow ({med_narrow}) and broad ({med_broad}) modes"
        );
        assert!(bm_states[2].window_moves >= 15);
        assert!(bm_states[3].window_moves >= 15);
        let bm_plan = rescue_plan_for_barrier(&bm_states, &bm_metric, 2026_0907, 1);
        assert!(
            bm_plan.iter().all(Option::is_none),
            "actively moving chains in broad 20D mode must NOT be rescued, got {bm_plan:?}"
        );
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::similar_names,
        clippy::many_single_char_names,
        clippy::too_many_lines
    )]
    fn dense_spd_factor_exact_identities_and_uturn_d24() {
        let d = 24_usize;
        let mut rng = Substream::new(0xD35E_0001, PhaseDomain::Pilot, 0, 0);

        // Build a correlated SPD matrix A = B B^T / d + 0.5 I and diagonal D.
        let mut b = Mat::zeros(d, d);
        for i in 0..d {
            for j in 0..d {
                b[(i, j)] = rng.normal_f64();
            }
        }
        let mut a = Mat::zeros(d, d);
        faer::linalg::matmul::matmul(
            a.as_mut(),
            faer::Accum::Replace,
            b.as_ref(),
            b.transpose(),
            1.0 / (d as f64),
            faer::Par::Seq,
        );
        for i in 0..d {
            a[(i, i)] += 0.5;
        }
        let llt = a.llt(Side::Lower).expect("SPD Cholesky");
        let l_ref = llt.L();
        let mut l_flat = vec![0.0_f64; d * d];
        let mut log_det_a = 0.0_f64;
        for i in 0..d {
            log_det_a += 2.0 * l_ref[(i, i)].ln();
            for j in 0..=i {
                l_flat[i * d + j] = l_ref[(i, j)];
            }
        }
        let inv_mass_diag: Vec<f64> = (0..d)
            .map(|i| 0.25 + 4.0 * ((i as f64) / ((d - 1) as f64)))
            .collect();
        let sqrt_d: Vec<f64> = inv_mass_diag.iter().map(|v| v.sqrt()).collect();

        // Explicit M^{-1} = D^{1/2} A D^{1/2}.
        let mut m_inv = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                m_inv[i * d + j] = sqrt_d[i] * a[(i, j)] * sqrt_d[j];
            }
        }
        let mat_vec = |mat: &[f64], v: &[f64]| -> Vec<f64> {
            (0..d)
                .map(|i| (0..d).map(|j| mat[i * d + j] * v[j]).sum())
                .collect()
        };

        let metric = LowRankDiagMetric::from_dense_cholesky(&inv_mass_diag, &l_flat);
        assert!(metric.has_dense());
        assert!(!metric.is_diagonal());

        // 1. log_det_inv_mass matches sum log(D) + log det(A).
        let expected_ld: f64 = inv_mass_diag.iter().map(|v| v.ln()).sum::<f64>() + log_det_a;
        assert!(
            (metric.log_det_inv_mass() - expected_ld).abs() < 1e-10,
            "log_det mismatch: {} vs {expected_ld}",
            metric.log_det_inv_mass()
        );

        // 2. Whitening identity (M^{1/2})^T M^{-1} M^{1/2} z == z and S S^{-1} v == v.
        let mut z = vec![0.0_f64; d];
        rng.fill_normal_f64(&mut z);
        let mut tmp1 = vec![0.0_f64; d];
        let mut tmp2 = vec![0.0_f64; d];
        let mut tmp3 = vec![0.0_f64; d];
        metric.apply_sqrt_mass(&z, &mut tmp1);
        metric.apply_inv_mass(&tmp1, &mut tmp2);
        metric.apply_sqrt_mass_transpose(&tmp2, &mut tmp3);
        for i in 0..d {
            assert!((tmp3[i] - z[i]).abs() < 1e-10, "whitening identity[{i}]");
        }
        metric.apply_sqrt_mass_transpose(&z, &mut tmp1);
        metric.apply_whiten_forward(&tmp1, &mut tmp2);
        for i in 0..d {
            assert!((tmp2[i] - z[i]).abs() < 1e-10, "S S^{{-1}}[{i}]");
        }

        // 3. apply_inv_mass vs explicit M^{-1} p and kinetic_energy vs 0.5 * p^T M^{-1} p.
        let mut p = vec![0.0_f64; d];
        rng.fill_normal_f64(&mut p);
        let ref_m_inv_p = mat_vec(&m_inv, &p);
        metric.apply_inv_mass(&p, &mut tmp1);
        for i in 0..d {
            assert!((tmp1[i] - ref_m_inv_p[i]).abs() < 1e-10, "inv_mass[{i}]");
        }
        let ke_ref = 0.5 * simd::dot(&p, &ref_m_inv_p);
        assert!((metric.kinetic_energy(&p) - ke_ref).abs() < 1e-10);

        // 4. Adjoint <S x, g> == <x, S^T g> and fused helpers.
        let mut x = vec![0.0_f64; d];
        let mut g = vec![0.0_f64; d];
        rng.fill_normal_f64(&mut x);
        rng.fill_normal_f64(&mut g);
        metric.apply_whiten_forward(&x, &mut tmp1);
        metric.apply_whiten_force(&g, &mut tmp2);
        assert!((simd::dot(&tmp1, &g) - simd::dot(&x, &tmp2)).abs() < 1e-10);

        let mut x_d = x.clone();
        let mut x_out = vec![0.0_f64; d];
        let mut th1 = vec![0.0_f64; d];
        let mut th2 = vec![0.0_f64; d];
        assert!(metric.drift_and_whiten_forward(&mut x_d, &p, 0.3, &mut th1));
        assert!(metric.init_drift_and_whiten_forward(&x, &p, 0.3, &mut x_out, &mut th2));
        for i in 0..d {
            assert!((x_d[i] - x_out[i]).abs() < 1e-14);
            assert!((th1[i] - th2[i]).abs() < 1e-14);
        }
        let (ok, fsq, dfu) = metric.whiten_force_with_stats(&g, &p, &mut tmp3);
        assert!(ok);
        assert!((fsq - norm_sq_slice(&tmp2)).abs() < 1e-10);
        assert!((dfu - simd::dot(&tmp2, &p)).abs() < 1e-10);

        // 5. no_u_turn_rho matches explicit r^T M^{-1} p and is reversal-invariant.
        for trial in 0..32_u64 {
            let mut trng = Substream::new(0xD35E_0002, PhaseDomain::Pilot, 0, trial);
            let mut rho = vec![0.0_f64; d];
            let mut pm = vec![0.0_f64; d];
            let mut pp = vec![0.0_f64; d];
            trng.fill_normal_f64(&mut rho);
            trng.fill_normal_f64(&mut pm);
            trng.fill_normal_f64(&mut pp);
            let dm = simd::dot(&rho, &mat_vec(&m_inv, &pm));
            let dp = simd::dot(&rho, &mat_vec(&m_inv, &pp));
            let expected = dm >= 0.0 && dp >= 0.0;
            let got = no_u_turn_rho(&rho, &pm, &pp, &metric);
            assert_eq!(got, expected, "trial {trial}: dm={dm}, dp={dp}");
            let rev_rho: Vec<f64> = rho.iter().map(|v| -v).collect();
            let rev_pm: Vec<f64> = pp.iter().map(|v| -v).collect();
            let rev_pp: Vec<f64> = pm.iter().map(|v| -v).collect();
            assert_eq!(got, no_u_turn_rho(&rev_rho, &rev_pm, &rev_pp, &metric));
        }

        // 6. sample_momentum empirical covariance satisfies Cov(S^T p) ~ I (since S^T M^{1/2} = I).
        let n_mc = 4000_usize;
        let mut s_rng = Substream::new(0xD35E_0003, PhaseDomain::Pilot, 1, 0);
        let mut cov_z = vec![0.0_f64; d * d];
        let mut sample = vec![0.0_f64; d];
        let mut wz = vec![0.0_f64; d];
        for _ in 0..n_mc {
            metric.sample_momentum(&mut s_rng, &mut sample);
            metric.apply_whiten_force(&sample, &mut wz);
            for i in 0..d {
                for j in 0..d {
                    cov_z[i * d + j] += wz[i] * wz[j];
                }
            }
        }
        let inv_mc = (n_mc as f64).recip();
        for i in 0..d {
            let diag = cov_z[i * d + i] * inv_mc;
            assert!((diag - 1.0).abs() < 0.12, "cov_z[{i},{i}] = {diag}");
            for j in (i + 1)..d {
                let off = (cov_z[i * d + j] * inv_mc).abs();
                assert!(off < 0.10, "cov_z[{i},{j}] = {off}");
            }
        }

        // 7. update_diagonal clears dense factor; invalid Cholesky falls back to diagonal.
        let mut m2 = metric.clone();
        m2.update_diagonal(&inv_mass_diag);
        assert!(!m2.has_dense());
        assert!(m2.is_diagonal());
        let bad = LowRankDiagMetric::from_dense_cholesky(&inv_mass_diag, &[1.0, 2.0]);
        assert!(!bad.has_dense());
        assert!(bad.is_diagonal());
    }

    #[test]
    fn fisher_diagonal_follows_the_units_of_the_parameters() {
        // One coordinate with an sd of 1e-3 (a well-identified coefficient) and one of 1e5.
        // Clamped or shrunk toward 1, the first used to come out 1000 times too large.
        let mut rng = Substream::new(11, PhaseDomain::Pilot, 0, 0);
        let base: Vec<[f64; 2]> = (0..40)
            .map(|_| [rng.normal_f64(), rng.normal_f64()])
            .collect();
        let fit = |unit: [f64; 2]| {
            let pos: Vec<Vec<f64>> = base
                .iter()
                .map(|z| vec![z[0] * unit[0], z[1] * unit[1]])
                .collect();
            let grad: Vec<Vec<f64>> = base
                .iter()
                .map(|z| vec![-z[0] / unit[0], -z[1] / unit[1]])
                .collect();
            let incumbent = [2.0 * unit[0].powi(2), 0.5 * unit[1].powi(2)];
            fit_fisher_diagonal_from_history(&pos, &grad, &incumbent)
        };
        let reference = fit([1.0, 1.0]);
        let scaled = fit([1e-3, 1e5]);
        for (j, unit) in [1e-3_f64, 1e5].into_iter().enumerate() {
            let ratio = scaled[j] / unit.powi(2) / reference[j];
            assert!((ratio - 1.0).abs() < 1e-9, "coordinate {j}: {ratio}");
            assert!((0.5..2.0).contains(&reference[j]));
        }
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::similar_names,
        clippy::many_single_char_names,
        clippy::too_many_lines
    )]
    fn fit_dense_fisher_recovers_correlated_d32_and_falls_back_on_isotropic() {
        let d = 32_usize;
        let n = 800_usize;
        let mut rng = Substream::new(0xF154_0032, PhaseDomain::Pilot, 0, 0);

        // Correlated AR(1) covariance Sigma_{ij} = rho^{|i-j|}, rho = 0.85.
        let rho = 0.85_f64;
        let mut sigma = Mat::zeros(d, d);
        for i in 0..d {
            for j in 0..d {
                sigma[(i, j)] = rho.powi(i32::try_from(i.abs_diff(j)).unwrap());
            }
        }
        let chol_sigma = sigma.llt(Side::Lower).expect("AR(1) SPD").L().to_owned();
        let inv_chol = {
            let mut m = Mat::zeros(d, d);
            for i in 0..d {
                let inv_d = chol_sigma[(i, i)].recip();
                m[(i, i)] = inv_d;
                for j in 0..i {
                    let mut sum = 0.0_f64;
                    for k in j..i {
                        sum += chol_sigma[(i, k)] * m[(k, j)];
                    }
                    m[(i, j)] = -sum * inv_d;
                }
            }
            m
        };
        let mut prec = Mat::zeros(d, d);
        faer::linalg::matmul::matmul(
            prec.as_mut(),
            faer::Accum::Replace,
            inv_chol.transpose(),
            inv_chol.as_ref(),
            1.0,
            faer::Par::Seq,
        );

        let mut positions = Vec::with_capacity(n);
        let mut grads = Vec::with_capacity(n);
        let mut z = vec![0.0_f64; d];
        for _ in 0..n {
            rng.fill_normal_f64(&mut z);
            let mut q = vec![0.0_f64; d];
            for i in 0..d {
                let mut acc = 0.0_f64;
                for j in 0..=i {
                    acc += chol_sigma[(i, j)] * z[j];
                }
                q[i] = acc;
            }
            let mut g = vec![0.0_f64; d];
            for i in 0..d {
                let mut acc = 0.0_f64;
                for j in 0..d {
                    acc += prec[(i, j)] * q[j];
                }
                g[i] = -acc;
            }
            positions.push(q);
            grads.push(g);
        }

        let diag_ones = vec![1.0_f64; d];
        let dense =
            LowRankDiagMetric::fit_dense_fisher_from_history(&positions, &grads, &diag_ones);
        assert!(dense.has_dense(), "expected dense SPD factor on AR(1) d=32");

        // Verify preconditioned precision M^{-1} * Prec is much closer to I than raw Prec.
        let mut off_raw = 0.0_f64;
        let mut off_pre = 0.0_f64;
        let mut col = vec![0.0_f64; d];
        let mut pre_col = vec![0.0_f64; d];
        for j in 0..d {
            for i in 0..d {
                col[i] = prec[(i, j)];
            }
            dense.apply_inv_mass(&col, &mut pre_col);
            for i in 0..d {
                let raw_err = if i == j {
                    prec[(i, j)] - 1.0
                } else {
                    prec[(i, j)]
                };
                let pre_err = if i == j { pre_col[i] - 1.0 } else { pre_col[i] };
                off_raw += raw_err * raw_err;
                off_pre += pre_err * pre_err;
            }
        }
        assert!(
            off_pre < 0.05 * off_raw,
            "expected >20x Frobenius reduction: off_pre={off_pre} vs off_raw={off_raw}"
        );

        // Isotropic Gaussian with plenty of samples should fall back to pure diagonal.
        let n_iso = 6000_usize;
        let mut iso_pos = Vec::with_capacity(n_iso);
        let mut iso_grad = Vec::with_capacity(n_iso);
        for _ in 0..n_iso {
            rng.fill_normal_f64(&mut z);
            let g: Vec<f64> = z.iter().map(|v| -v).collect();
            iso_pos.push(z.clone());
            iso_grad.push(g);
        }
        let iso_diag = fit_fisher_diagonal_from_history(&iso_pos, &iso_grad, &vec![1.0; d]);
        let iso_fit =
            LowRankDiagMetric::fit_dense_fisher_from_history(&iso_pos, &iso_grad, &iso_diag);
        assert!(
            !iso_fit.has_dense() && iso_fit.is_diagonal(),
            "isotropic d=32 should stay diagonal"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
    fn fit_block_diag_low_rank_with_budget_captures_pairs_d100() {
        let d = 100_usize;
        let n = 400_usize;
        let rho = 0.85_f64;
        let s = (1.0 - rho * rho).sqrt();
        let inv_det = (1.0 - rho * rho).recip();
        let mut rng = Substream::new(0xBD10_0100, PhaseDomain::Pilot, 0, 0);

        let mut positions = Vec::with_capacity(n);
        let mut grads = Vec::with_capacity(n);
        for _ in 0..n {
            let mut q = vec![0.0_f64; d];
            let mut g = vec![0.0_f64; d];
            for pair in 0..5 {
                let i = 2 * pair;
                let j = i + 1;
                let z0 = rng.normal_f64();
                let z1 = rng.normal_f64();
                q[i] = z0;
                q[j] = rho * z0 + s * z1;
                g[i] = -inv_det * (q[i] - rho * q[j]);
                g[j] = -inv_det * (q[j] - rho * q[i]);
            }
            for i in 10..d {
                let z = rng.normal_f64();
                q[i] = z;
                g[i] = -z;
            }
            positions.push(q);
            grads.push(g);
        }

        let inv_mass_diag = fit_fisher_diagonal_from_history(&positions, &grads, &vec![1.0; d]);
        let metric = LowRankDiagMetric::fit_block_diag_low_rank_with_budget(
            &positions,
            &grads,
            &inv_mass_diag,
            8,
            0.35,
        );
        assert_eq!(metric.num_blocks(), 5, "expected 5 paired 2x2 blocks");
        for pair in 0..5 {
            let expected = vec![2 * pair, 2 * pair + 1];
            assert!(
                metric.blocks().iter().any(|b| b.indices == expected),
                "missing 2x2 block {expected:?}"
            );
        }
        assert!(metric.rank() <= 8);

        // With max_rank = 0, v06_dplr_rank_budget returns 0 so no low-rank basis is attached.
        let blocks_only = LowRankDiagMetric::fit_block_diag_low_rank_with_budget(
            &positions,
            &grads,
            &inv_mass_diag,
            0,
            0.35,
        );
        assert_eq!(blocks_only.num_blocks(), 5);
        assert_eq!(blocks_only.rank(), 0);
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn pooled_v06_helpers_budget_rollback_and_thinning() {
        let dim = 4_usize;
        let prec = vec![0.5, 1.0, 2.0, 4.0];
        let mut eval = DiagGaussian { prec };
        let cfg = NutsConfig {
            metric_adaptation: MetricAdaptation::FisherGeometricMean,
            ..NutsConfig::default()
        };
        let mut state = init_pooled_chain(&mut eval, dim, 0, 2026_0910, &cfg, &[]).expect("init");
        let metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);

        // Warmup window stopping mid-step 3 discards the aborted step cleanly.
        let mut calls = 0_usize;
        let mut non_div = 0_usize;
        let completed = run_pooled_warmup_window_until(
            &mut state,
            &mut eval,
            &metric,
            0,
            10,
            0,
            10,
            0,
            2026_0910,
            &cfg,
            |_is_draw, div| {
                if !div {
                    non_div += 1;
                }
            },
            || {
                calls += 1;
                calls >= 6
            },
        )
        .expect("warmup_until");
        assert_eq!(completed, 2);
        assert_eq!(state.adapter_sample_count(), non_div);
        assert!(chain_local_fisher_scales(&state, dim).is_none());

        // Complete the remaining steps so adapter has >= 4 samples.
        let more = run_pooled_warmup_window_until(
            &mut state,
            &mut eval,
            &metric,
            2,
            15,
            0,
            15,
            0,
            2026_0910,
            &cfg,
            |_is_draw, _div| {},
            || false,
        )
        .expect("warmup finish");
        assert_eq!(more, 13);
        assert!(state.adapter_distinct_count() >= 4);
        let local_scales = chain_local_fisher_scales(&state, dim).expect("local scales");
        assert_eq!(local_scales.len(), dim);
        let pooled_d = pooled_fisher_diag(std::slice::from_ref(&state), dim);
        assert_eq!(pooled_d.len(), dim);
        assert!(pooled_d.iter().all(|v| v.is_finite() && *v > 0.0));

        // Thinned production run: 4 draws at thin=3 => 12 transitions, 4 retained draws.
        let mut prod_steps = 0_usize;
        let out = run_pooled_production_until(
            &mut state,
            &mut eval,
            &metric,
            4,
            3,
            2026_0910,
            &cfg,
            |_s, _e, _q, _lp, _g, _r| Ok(()),
            |_is_draw, _div| prod_steps += 1,
            || false,
        )
        .expect("prod_until");
        assert_eq!(prod_steps, 12);
        assert_eq!(out.draws.len(), 4 * dim);
        assert_eq!(out.energies.len(), 4);

        // Production run stopping mid-step discards the aborted transition cleanly.
        let mut pcalls = 0_usize;
        let mut psteps = 0_usize;
        let out_stop = run_pooled_production_until(
            &mut state,
            &mut eval,
            &metric,
            5,
            1,
            2026_0911,
            &cfg,
            |_s, _e, _q, _lp, _g, _r| Ok(()),
            |_is_draw, _div| psteps += 1,
            || {
                pcalls += 1;
                pcalls >= 4
            },
        )
        .expect("prod_until stop");
        assert_eq!(psteps, 1);
        assert_eq!(out_stop.draws.len(), dim);
        assert_eq!(out_stop.energies.len(), 1);
        assert_eq!(state.theta, out_stop.draws);

        // State reparam & DA reset helpers.
        let new_theta = vec![0.1; dim];
        let mut new_grad = vec![0.0; dim];
        let EvalOutcome::Finite(new_lp) = eval.log_density_grad(&new_theta, &mut new_grad).unwrap()
        else {
            panic!("expected finite lp");
        };
        state.set_state_after_reparam(new_theta.clone(), new_lp, new_grad);
        assert_eq!(state.theta, new_theta);
        assert_eq!(state.adapter_sample_count(), 0);
        assert_eq!(state.adapter_distinct_count(), 0);
        state.reset_dual_averaging_for_target_accept(0.25, 0.9);
        assert!((state.eps - 0.25).abs() < 1e-12);
        state.late_warmup_divergences = 5;
        state.clear_late_divergences();
        assert_eq!(state.late_warmup_divergences, 0);
    }

    #[test]
    fn from_diag_scales_uses_full_inv_mass_range() {
        let tiny = 1e-8_f64;
        let huge = 1e8_f64;
        let metric = LowRankDiagMetric::from_diag_scales(&[tiny, 1.0, huge]);
        assert!((metric.inv_mass_diag()[0] - tiny * tiny).abs() / (tiny * tiny) < 1e-12);
        assert!((metric.inv_mass_diag()[1] - 1.0).abs() < 1e-12);
        assert!((metric.inv_mass_diag()[2] - huge * huge).abs() / (huge * huge) < 1e-12);
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::similar_names
    )]
    fn plate_shared_block_metric_algebra_and_fit() {
        // K = 3 exchangeable blocks of size m = 4 (dim = 12).
        let dim = 12_usize;
        let blocks = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11]];
        let chol_b = vec![
            1.2, 0.0, 0.0, 0.0, //
            0.3, 0.9, 0.0, 0.0, //
            -0.2, 0.4, 1.1, 0.0, //
            0.1, -0.3, 0.2, 0.8, //
        ];
        let diag: Vec<f64> = (0..dim).map(|i| 0.5 + 0.1 * (i as f64)).collect();
        let metric = LowRankDiagMetric::from_plate_shared_blocks(&diag, blocks.clone(), &chol_b);
        assert!(metric.has_plate());
        assert!(!metric.is_diagonal());

        let p: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.37).sin()).collect();
        let mut v = vec![0.0_f64; dim];
        metric.apply_inv_mass(&p, &mut v);
        let ke = metric.kinetic_energy(&p);
        let ke_ref = 0.5 * simd::dot(&p, &v);
        assert!((ke - ke_ref).abs() < 1e-12, "ke={ke} vs {ke_ref}");

        // Exact inverse: apply_whiten_forward(apply_sqrt_mass_transpose(x)) == x.
        let mut w = vec![0.0_f64; dim];
        let mut back = vec![0.0_f64; dim];
        metric.apply_sqrt_mass_transpose(&p, &mut w);
        metric.apply_whiten_forward(&w, &mut back);
        for (a, b) in back.iter().zip(&p) {
            assert!((a - b).abs() < 1e-11, "roundtrip {a} vs {b}");
        }

        // Exact adjoint: <S x, g> == <x, S^T g>.
        let g: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.73).cos()).collect();
        let mut sx = vec![0.0_f64; dim];
        let mut stg = vec![0.0_f64; dim];
        metric.apply_whiten_forward(&p, &mut sx);
        metric.apply_whiten_force(&g, &mut stg);
        let lhs = simd::dot(&sx, &g);
        let rhs = simd::dot(&p, &stg);
        assert!((lhs - rhs).abs() < 1e-11, "adjoint {lhs} vs {rhs}");

        // Reversal invariance of U-turn check.
        let pm = p.clone();
        let pp: Vec<f64> = p.iter().map(|x| x * 0.5 + 0.2).collect();
        let rho: Vec<f64> = pm.iter().zip(&pp).map(|(a, b)| a + b).collect();
        let rev_rho: Vec<f64> = rho.iter().map(|x| -x).collect();
        let rev_pm: Vec<f64> = pp.iter().map(|x| -x).collect();
        let rev_pp: Vec<f64> = pm.iter().map(|x| -x).collect();
        assert_eq!(
            no_u_turn_rho(&rho, &pm, &pp, &metric),
            no_u_turn_rho(&rev_rho, &rev_pm, &rev_pp, &metric)
        );

        // Fit plate-shared Fisher block from correlated synthetic samples across all K units.
        let mut rng = Substream::new(2026_1222, PhaseDomain::Pilot, 0, 0);
        let n = 60_usize;
        let mut pos = Vec::with_capacity(n);
        let mut grd = Vec::with_capacity(n);
        let rho_corr = 0.85_f64;
        let s_orth = (1.0 - rho_corr * rho_corr).sqrt();
        for _ in 0..n {
            let mut q = vec![0.0_f64; dim];
            let mut g_vec = vec![0.0_f64; dim];
            for blk in &blocks {
                let z0 = rng.normal_f64();
                let z1 = rng.normal_f64();
                let z2 = rng.normal_f64();
                let z3 = rng.normal_f64();
                let x0 = z0;
                let x1 = rho_corr * z0 + s_orth * z1;
                q[blk[0]] = x0;
                q[blk[1]] = x1;
                q[blk[2]] = z2;
                q[blk[3]] = z3;
                // Exact negative-gradient of N(0, Sigma) with Sigma_{01} = rho_corr.
                let inv_det = (1.0 - rho_corr * rho_corr).recip();
                g_vec[blk[0]] = -(x0 - rho_corr * x1) * inv_det;
                g_vec[blk[1]] = -(x1 - rho_corr * x0) * inv_det;
                g_vec[blk[2]] = -z2;
                g_vec[blk[3]] = -z3;
            }
            pos.push(q);
            grd.push(g_vec);
        }
        let unit = vec![1.0_f64; dim];
        let fitted =
            LowRankDiagMetric::fit_plate_shared_fisher_from_history(&pos, &grd, &unit, &blocks);
        assert!(fitted.has_plate(), "expected fitted plate-shared SPD block");
        let mut e0 = vec![0.0_f64; dim];
        e0[0] = 1.0;
        let mut col0 = vec![0.0_f64; dim];
        fitted.apply_inv_mass(&e0, &mut col0);
        assert!(
            col0[1] > 0.5,
            "expected strong recovered correlation, got {}",
            col0[1]
        );
        assert!(
            col0[4].abs() < 1e-12,
            "blocks must remain strictly decoupled"
        );
    }

    #[test]
    fn pooled_fisher_diag_with_incumbent_retains_when_few_samples() {
        let dim = 3_usize;
        let mut eval = DiagGaussian {
            prec: vec![1.0, 2.0, 4.0],
        };
        let cfg = NutsConfig::default();
        let state = init_pooled_chain(&mut eval, dim, 0, 2026_1223, &cfg, &[]).expect("init");
        let incumbent = [2.5_f64, 0.25, 9.0];
        let got =
            pooled_fisher_diag_with_incumbent(std::slice::from_ref(&state), dim, Some(&incumbent));
        assert_eq!(got, incumbent);
    }

    #[test]
    fn clamp_pooled_step_sizes_uses_da_final_step_size_and_warmup_stats_exact() {
        let dim = 3_usize;
        let mut eval = DiagGaussian {
            prec: vec![1.0, 1.0, 1.0],
        };
        let cfg = NutsConfig {
            enable_walnuts_microstep: true,
            ..NutsConfig::default()
        };
        let mut s0 = init_pooled_chain(&mut eval, dim, 0, 2026_1224, &cfg, &[]).expect("init 0");
        let mut s1 = init_pooled_chain(&mut eval, dim, 1, 2026_1224, &cfg, &[]).expect("init 1");

        // Run Stage 3 (start=10 >= slow_end=10) so WALNUTS micro-stepping + exact stats run.
        let metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
        let stats = run_pooled_warmup_window_stats_until(
            &mut s0,
            &mut eval,
            &metric,
            0,
            20,
            0,
            10,
            0,
            2026_1224,
            &cfg,
            |_, _| {},
            || false,
        )
        .expect("stats");
        assert_eq!(stats.completed, 20);
        // late_warmup_start = midpoint(0, 10) = 5 -> steps 5..20 => 15 eligible transitions.
        assert_eq!(stats.eligible_transitions, 15);
        assert_eq!(stats.divergences, s0.late_warmup_divergences);

        // Give s0 a converged log_eps_bar around 0.5 with a noisy dip in instantaneous s0.eps = 0.01.
        s0.da.soft_recenter(0.5);
        s0.da.m = 100;
        s0.eps = 0.01;
        s1.da.soft_recenter(0.5);
        s1.da.m = 100;
        s1.eps = 0.5;
        let mut pair = [s0, s1];
        clamp_pooled_step_sizes_after_refresh(&mut pair);
        // Because da.m > 0, clamp inspects da.final_step_size() (= 0.5), NOT noisy eps (= 0.01).
        assert!((pair[0].da.final_step_size() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn stage3_walnuts_executes_subdivision_when_slow_end_is_stage3_start() {
        // Stiff target where a single leapfrog step at eps = 0.5 exceeds walnuts_delta_h = 0.05.
        let dim = 2_usize;
        let mut eval = DiagGaussian {
            prec: vec![1.0, 200.0],
        };
        let cfg = NutsConfig {
            enable_walnuts_microstep: true,
            walnuts_always_in_production: true,
            walnuts_randomized: false,
            walnuts_max_halvings: 3,
            walnuts_delta_h: 0.05,
            max_tree_depth: 4,
            ..NutsConfig::default()
        };
        let metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
        let mut state = init_pooled_chain(&mut eval, dim, 0, 2026_1225, &cfg, &[]).expect("init");
        state.eps = 0.5;
        state.da.soft_recenter(0.5);
        state.ws.subdivided = false;

        // Match adaptive_walnuts.rs Stage-3 call: slow_start = slow_end = stage3_start = 100.
        let win_stats = run_pooled_warmup_window_stats_until(
            &mut state,
            &mut eval,
            &metric,
            100,
            110,
            100,
            100,
            100,
            2026_1225,
            &cfg,
            |_, _| {},
            || false,
        )
        .expect("stage3 stats");
        assert_eq!(win_stats.completed, 10);
        assert_eq!(win_stats.eligible_transitions, 10);
        assert!(
            state.ws.subdivided,
            "Stage 3 with slow_start=slow_end=stage3_start must execute WALNUTS microsteps"
        );
    }

    struct CountingDiagGaussian {
        prec: Vec<f64>,
        evals: usize,
    }
    impl DensityEvaluator for CountingDiagGaussian {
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
    impl GradEvaluator for CountingDiagGaussian {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            self.evals += 1;
            let mut lp = 0.0;
            for ((&p, &x), g) in self.prec.iter().zip(theta).zip(grad_out) {
                let gi = -p * x;
                *g = gi;
                lp += 0.5 * gi * x;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn kinetic_energy_matches_half_dot_vel_all_variants_and_dense_64d_nuts() {
        let mut rng = Substream::new(2026_1226, PhaseDomain::Production, 0, 0);

        let check_metric = |metric: &LowRankDiagMetric, rng: &mut Substream| {
            let dim = metric.dim();
            let mut p = vec![0.0; dim];
            let mut vel = vec![0.0; dim];
            metric.sample_momentum(rng, &mut p);
            metric.apply_inv_mass(&p, &mut vel);
            let ke_dot = 0.5 * simd::dot(&p, &vel);
            let ke_ref = metric.kinetic_energy(&p);
            assert!(
                (ke_dot - ke_ref).abs() <= 1e-11 * (1.0 + ke_ref.abs()),
                "ke_dot={ke_dot} vs ke_ref={ke_ref} (dim={dim})"
            );
        };

        // 1. Diagonal
        let diag_m = LowRankDiagMetric::diagonal(&[0.5, 1.2, 2.3, 0.8, 3.1, 0.4]);
        check_metric(&diag_m, &mut rng);

        // 2. Dense 64D
        let d64 = 64_usize;
        let inv_diag64: Vec<f64> = (0..d64).map(|i| 0.5 + 0.03 * (i as f64)).collect();
        let mut chol64 = vec![0.0; d64 * d64];
        for i in 0..d64 {
            chol64[i * d64 + i] = 1.0 + 0.01 * (i as f64);
            for j in 0..i {
                chol64[i * d64 + j] = 0.02 / (1.0 + (i - j) as f64);
            }
        }
        let dense64 = LowRankDiagMetric::from_dense_cholesky(&inv_diag64, &chol64);
        assert!(dense64.has_dense());
        check_metric(&dense64, &mut rng);

        // 3. Low-rank only
        let u0: Vec<f64> = (0..d64)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 } / (d64 as f64).sqrt())
            .collect();
        let lr_m = LowRankDiagMetric::from_parts(&inv_diag64, vec![u0.clone()], &[4.5]);
        check_metric(&lr_m, &mut rng);

        // 4. Blocks only
        let blk = SpdBlock::from_lower_cholesky(
            vec![0, 1, 2, 3],
            &[
                1.0, 0.0, 0.0, 0.0, 0.3, 0.9, 0.0, 0.0, -0.2, 0.1, 1.1, 0.0, 0.15, -0.25, 0.2, 0.95,
            ],
        )
        .expect("block");
        let blk_m = LowRankDiagMetric::from_parts_with_blocks(
            &inv_diag64,
            vec![blk.clone()],
            Vec::new(),
            &[],
        );
        check_metric(&blk_m, &mut rng);

        // 5. Blocks + Low-rank (BdLr)
        let bdlr_m =
            LowRankDiagMetric::from_parts_with_blocks(&inv_diag64, vec![blk], vec![u0], &[3.2]);
        check_metric(&bdlr_m, &mut rng);

        // 6. Plate
        let plate_chol = vec![1.0, 0.0, 0.0, 0.25, 0.95, 0.0, -0.15, 0.2, 1.05];
        let plate_blocks = vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]];
        let plate_m = LowRankDiagMetric::from_plate_shared_blocks(
            &inv_diag64[..12],
            plate_blocks,
            &plate_chol,
        );
        check_metric(&plate_m, &mut rng);

        // 7. End-to-end 64D dense-metric NUTS & WALNUTS transitions verify exact cached velocity.
        verify_dense_64d_nuts_cached_velocity(&dense64, d64);
    }

    #[allow(clippy::cast_precision_loss)]
    fn verify_dense_64d_nuts_cached_velocity(dense64: &LowRankDiagMetric, d64: usize) {
        for enable_walnuts in [false, true] {
            let mut eval = CountingDiagGaussian {
                prec: vec![1.0; d64],
                evals: 0,
            };
            let cfg = NutsConfig {
                max_tree_depth: 6,
                enable_walnuts_microstep: enable_walnuts,
                walnuts_max_halvings: if enable_walnuts { 2 } else { 0 },
                ..NutsConfig::default()
            };
            let mut theta = vec![0.1; d64];
            let mut grad = vec![0.0; d64];
            let EvalOutcome::Finite(mut lp) = eval.log_density_grad(&theta, &mut grad).unwrap()
            else {
                panic!("finite");
            };
            eval.evals = 0;
            let mut ws = NutsWorkspace::new(d64, cfg.max_tree_depth);
            let mut tr_rng = Substream::new(2026_1227, PhaseDomain::Production, 0, 0);
            let t0 = std::time::Instant::now();
            for _ in 0..40 {
                let (_, div, _) = nuts_transition(
                    &mut eval,
                    &mut theta,
                    &mut lp,
                    &mut grad,
                    dense64,
                    0.25,
                    &cfg,
                    &mut tr_rng,
                    &mut ws,
                )
                .unwrap();
                assert!(!div, "unexpected divergence (walnuts={enable_walnuts})");
                let mut expected_vel = vec![0.0; d64];
                dense64.apply_inv_mass(ws.pool.p(ws.plus), &mut expected_vel);
                for (a, b) in ws.pool.vel(ws.plus).iter().zip(&expected_vel) {
                    assert!((a - b).abs() < 1e-12);
                }
            }
            let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
            let us_per_eval = elapsed_us / (eval.evals.max(1) as f64);
            eprintln!(
                "dense_64d (walnuts={enable_walnuts}): evals={} total={elapsed_us:.1}us us/eval={us_per_eval:.3}",
                eval.evals
            );
        }
    }

    #[test]
    fn faer_global_parallelism_is_seq() {
        assert_eq!(
            faer::get_global_parallelism(),
            Par::Seq,
            "faer/rayon must never be unified into workspace features"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn spd_fisher_geom_mean_riccati_and_bad_conditions() {
        // Verify M * C_g * M == C_q across d = 1, 2, 64, 65, 100.
        for &d in &[1_usize, 2, 64, 65, 100] {
            let mut rng = Substream::new(
                0xF15E_0001,
                PhaseDomain::Pilot,
                u32::try_from(d).unwrap_or(0),
                0,
            );
            let mut a = Mat::<f64>::zeros(d, d);
            let mut b = Mat::<f64>::zeros(d, d);
            for i in 0..d {
                for j in 0..d {
                    a[(i, j)] = rng.normal_f64() / (d as f64).sqrt();
                    b[(i, j)] = rng.normal_f64() / (d as f64).sqrt();
                }
            }
            let mut c_q = Mat::<f64>::zeros(d, d);
            let mut c_g = Mat::<f64>::zeros(d, d);
            faer::linalg::matmul::matmul(
                c_q.as_mut(),
                faer::Accum::Replace,
                a.transpose(),
                a.as_ref(),
                1.0,
                Par::Seq,
            );
            faer::linalg::matmul::matmul(
                c_g.as_mut(),
                faer::Accum::Replace,
                b.transpose(),
                b.as_ref(),
                1.0,
                Par::Seq,
            );
            for i in 0..d {
                c_q[(i, i)] += 0.5;
                c_g[(i, i)] += 0.5;
            }
            let m = spd_fisher_geom_mean(&c_q, &c_g).expect("geom mean");
            // M must be symmetric, SPD, and satisfy M * C_g * M == C_q.
            assert!(m.llt(Side::Lower).is_ok(), "d={d}: M must be SPD");
            let mut tmp = Mat::<f64>::zeros(d, d);
            let mut prod = Mat::<f64>::zeros(d, d);
            faer::linalg::matmul::matmul(
                tmp.as_mut(),
                faer::Accum::Replace,
                m.as_ref(),
                c_g.as_ref(),
                1.0,
                Par::Seq,
            );
            faer::linalg::matmul::matmul(
                prod.as_mut(),
                faer::Accum::Replace,
                tmp.as_ref(),
                m.as_ref(),
                1.0,
                Par::Seq,
            );
            let mut scale = 1.0_f64;
            let mut max_err = 0.0_f64;
            for i in 0..d {
                for j in 0..d {
                    assert_eq!(m[(i, j)].to_bits(), m[(j, i)].to_bits());
                    scale = scale.max(c_q[(i, j)].abs());
                    max_err = max_err.max((prod[(i, j)] - c_q[(i, j)]).abs());
                }
            }
            assert!(
                max_err / scale < 1e-10,
                "d={d}: Riccati residual {:.3e} >= 1e-10",
                max_err / scale
            );
        }

        // Ill-conditioned C_q and C_g (cond = 1e10, 1e12, 1e14 — exercises both Cholesky & EVD fallback).
        for exp in [10.0_f64, 12.0, 14.0] {
            let d = 8_usize;
            let mut c_q = Mat::<f64>::zeros(d, d);
            let mut c_g = Mat::<f64>::zeros(d, d);
            for i in 0..d {
                let frac = (i as f64) / ((d - 1) as f64);
                c_q[(i, i)] = 10.0_f64.powf(exp * (frac - 0.5));
                c_g[(i, i)] = 10.0_f64.powf(exp * (0.5 - frac));
            }
            let m = spd_fisher_geom_mean(&c_q, &c_g).expect("ill-conditioned geom mean");
            assert!(all_finite_mat(&m), "cond=1e{exp}: non-finite M");
            assert!(m.llt(Side::Lower).is_ok(), "cond=1e{exp}: M must be SPD");
            if exp <= 10.0 {
                // Exact geometric mean of diag(a_i) and diag(b_i^{-1}) is diag(sqrt(a_i / b_i)).
                for i in 0..d {
                    let want = (c_q[(i, i)] / c_g[(i, i)]).sqrt();
                    let rel = (m[(i, i)] - want).abs() / want.max(1.0);
                    assert!(
                        rel < 1e-7,
                        "cond=1e{exp} diag[{i}]: got {} want {want}",
                        m[(i, i)]
                    );
                }
            }
        }

        // Near-singular / rank-deficient C_q (zero eigenvalue -> LLT fails -> EVD fallback).
        let mut c_q_sing = Mat::<f64>::zeros(4, 4);
        c_q_sing[(0, 0)] = 2.0;
        c_q_sing[(1, 1)] = 1.0;
        // rows 2, 3 are zero -> singular
        let c_g_id = Mat::<f64>::identity(4, 4);
        let m_sing =
            spd_fisher_geom_mean(&c_q_sing, &c_g_id).expect("EVD fallback on singular C_q");
        assert!(all_finite_mat(&m_sing));
        assert!(m_sing.llt(Side::Lower).is_ok());

        // Extreme scales (1e-100, 1e100) do not panic and never return non-finite matrices.
        for scale in [1e-100_f64, 1e100_f64] {
            let mut cq = Mat::<f64>::zeros(3, 3);
            let mut cg = Mat::<f64>::zeros(3, 3);
            for i in 0..3 {
                cq[(i, i)] = scale;
                cg[(i, i)] = scale;
            }
            if let Some(m) = spd_fisher_geom_mean(&cq, &cg) {
                assert!(all_finite_mat(&m));
            }
        }

        // NaN / Inf inputs return None cleanly.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut cq = Mat::<f64>::identity(3, 3);
            let cg = Mat::<f64>::identity(3, 3);
            cq[(1, 1)] = bad;
            assert!(spd_fisher_geom_mean(&cq, &cg).is_none());
            assert!(spd_fisher_geom_mean(&cg, &cq).is_none());
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn fit_dense_and_plate_fisher_bad_conditions() {
        // 1. Rank-deficient / tiny-sample histories (n < d) for d = 65 and d = 100.
        for &d in &[65_usize, 100] {
            let diag = vec![1.0_f64; d];
            for n in [0_usize, 1, 5, d / 2, d - 1] {
                let pos: Vec<Vec<f64>> = (0..n)
                    .map(|t| (0..d).map(|j| ((t + j) as f64) * 0.01).collect())
                    .collect();
                let grad: Vec<Vec<f64>> =
                    pos.iter().map(|q| q.iter().map(|v| -v).collect()).collect();
                let m = LowRankDiagMetric::fit_dense_fisher_from_history(&pos, &grad, &diag);
                let p = vec![1.0_f64; d];
                let mut out = vec![0.0_f64; d];
                m.apply_inv_mass(&p, &mut out);
                assert!(all_finite(&out), "d={d} n={n}: non-finite apply_inv_mass");
                assert!(m.kinetic_energy(&p).is_finite() && m.kinetic_energy(&p) > 0.0);
            }
        }

        // 2. Extreme-scale (1e-100, 1e100) and NaN/Inf history rows degrade safely.
        let d = 8_usize;
        let diag = vec![1.0_f64; d];
        for bad_val in [
            1e-100_f64,
            1e100_f64,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let pos = vec![vec![bad_val; d]; 40];
            let grad = vec![vec![-bad_val; d]; 40];
            let m = LowRankDiagMetric::fit_dense_fisher_from_history(&pos, &grad, &diag);
            let p = vec![1.0_f64; d];
            assert!(m.kinetic_energy(&p).is_finite() && m.kinetic_energy(&p) > 0.0);

            let blocks = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]];
            let mp = LowRankDiagMetric::fit_plate_shared_fisher_from_history(
                &pos, &grad, &diag, &blocks,
            );
            assert!(mp.kinetic_energy(&p).is_finite() && mp.kinetic_energy(&p) > 0.0);
        }

        // 3. DenseSpdFactor::from_lower_cholesky & install_dense accuracy at d = 2, 64, 65, 100.
        for &d in &[2_usize, 64, 65, 100] {
            let mut rng = Substream::new(
                0xD35E_0001,
                PhaseDomain::Pilot,
                u32::try_from(d).unwrap_or(0),
                0,
            );
            let mut l = vec![0.0_f64; d * d];
            for i in 0..d {
                l[i * d + i] = 1.5 + 0.1 * ((i % 5) as f64);
                for j in 0..i {
                    l[i * d + j] = 0.05 * rng.normal_f64();
                }
            }
            let df = DenseSpdFactor::from_lower_cholesky(d, &l).expect("valid L");
            // Verify L * L^{-1} = I, where R = chol_mass = L^{-T} => (L^{-1})_{kj} = R_{jk}.
            for i in 0..d {
                for j in 0..d {
                    let mut acc = 0.0;
                    for k in 0..d {
                        acc += df.chol_inv_mass[i * d + k] * df.chol_mass[j * d + k];
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (acc - want).abs() < 1e-11,
                        "d={d} (L * L^-1)[({i},{j})] = {acc} want {want}"
                    );
                }
            }
            // Verify install_dense matches D^{1/2} L L^T D^{1/2}.
            let scales: Vec<f64> = (0..d).map(|i| 0.5 + 0.03 * (i as f64)).collect();
            let diag_m: Vec<f64> = scales.iter().map(|s| s * s).collect();
            let metric = LowRankDiagMetric::from_dense_cholesky(&diag_m, &l);
            let p: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            let mut got = vec![0.0_f64; d];
            metric.apply_inv_mass(&p, &mut got);
            // Reference: D^{1/2} L (L^T (D^{1/2} p))
            let sp: Vec<f64> = (0..d).map(|i| scales[i] * p[i]).collect();
            let mut lt_sp = vec![0.0_f64; d];
            for j in 0..d {
                for i in 0..=j {
                    lt_sp[i] += l[j * d + i] * sp[j];
                }
            }
            for i in 0..d {
                let mut acc = 0.0;
                for j in 0..=i {
                    acc += l[i * d + j] * lt_sp[j];
                }
                let want = scales[i] * acc;
                assert!(
                    (got[i] - want).abs() < 1e-11 * want.abs().max(1.0),
                    "d={d} install_dense[{i}]: got {} want {want}",
                    got[i]
                );
            }
        }

        // Singular / NaN / Inf Cholesky rejected cleanly.
        assert!(DenseSpdFactor::from_lower_cholesky(2, &[1.0, 0.0, 0.0, 0.0]).is_none());
        assert!(DenseSpdFactor::from_lower_cholesky(2, &[f64::NAN, 0.0, 0.0, 1.0]).is_none());
        assert!(DenseSpdFactor::from_lower_cholesky(2, &[1.0, 0.0, f64::INFINITY, 1.0]).is_none());
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn symmetric_jacobi_eigen_edge_cases_and_repeated_eigenvalues() {
        // Empty and 1x1.
        let (w0, v0) = symmetric_jacobi_eigen(Vec::new(), 0);
        assert_eq!((w0.len(), v0.len()), (0, 0));
        let (w1, v1) = symmetric_jacobi_eigen(vec![-4.5], 1);
        assert_eq!(w1, vec![-4.5]);
        assert_eq!(v1, vec![vec![1.0]]);

        // Random + repeated eigenvalues across r = 2, 8, 16, 31, 32, 48 (crossing r=32 boundary).
        for &r in &[2_usize, 8, 16, 31, 32, 48] {
            let mut rng = Substream::new(
                0xE16E_0001,
                PhaseDomain::Pilot,
                u32::try_from(r).unwrap_or(0),
                0,
            );
            // Build deterministic orthonormal Q via MGS.
            let mut q = vec![0.0_f64; r * r];
            for col in 0..r {
                let mut u: Vec<f64> = (0..r).map(|_| rng.normal_f64()).collect();
                for _ in 0..2 {
                    for prev in 0..col {
                        let mut proj = 0.0;
                        for i in 0..r {
                            proj += q[i * r + prev] * u[i];
                        }
                        for i in 0..r {
                            u[i] -= proj * q[i * r + prev];
                        }
                    }
                }
                let nrm = norm_sq_slice(&u).sqrt();
                for i in 0..r {
                    q[i * r + col] = u[i] / nrm;
                }
            }
            // Repeated eigenvalues including 0 and negative values.
            let mut eigs: Vec<f64> = (0..r)
                .map(|i| match i % 4 {
                    0 | 1 => 5.0,
                    2 => 0.0,
                    _ => -2.5,
                })
                .collect();
            let mut a = vec![0.0_f64; r * r];
            for i in 0..r {
                for j in 0..r {
                    let mut acc = 0.0;
                    for k in 0..r {
                        acc += q[i * r + k] * eigs[k] * q[j * r + k];
                    }
                    a[i * r + j] = acc;
                }
            }

            let (vals, vecs) = symmetric_jacobi_eigen(a.clone(), r);
            assert_eq!(vals.len(), r);
            assert_eq!(vecs.len(), r);
            // Must be sorted descending.
            for k in 1..r {
                assert!(vals[k - 1] >= vals[k], "r={r}: not descending at {k}");
            }
            eigs.sort_by(|x, y| y.total_cmp(x));
            for (k, (&got, &want)) in vals.iter().zip(&eigs).enumerate() {
                assert!(
                    (got - want).abs() < 1e-11,
                    "r={r} repeated eig[{k}]: got={got} want={want}"
                );
            }
            // Verify reconstruction V diag(vals) V^T == A and V^T V == I.
            for i in 0..r {
                for j in 0..r {
                    let mut recon = 0.0;
                    for k in 0..r {
                        recon += vecs[k][i] * vals[k] * vecs[k][j];
                    }
                    assert!(
                        (recon - a[i * r + j]).abs() < 1e-11,
                        "r={r} recon({i},{j}): {recon} vs {}",
                        a[i * r + j]
                    );
                    let ip = simd::dot(&vecs[i], &vecs[j]);
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((ip - want).abs() < 1e-11, "r={r} orth({i},{j})={ip}");
                }
            }
        }

        // Extreme scales (1e-100, 1e100) and NaN/Inf inputs do not panic.
        for scale in [1e-100_f64, 1e100_f64] {
            let mut a = vec![0.0_f64; 16];
            for i in 0..4 {
                a[i * 4 + i] = scale * ((i + 1) as f64);
            }
            let (vals, _) = symmetric_jacobi_eigen(a, 4);
            assert_eq!(vals.len(), 4);
            assert!((vals[0] - 4.0 * scale).abs() <= 1e-11 * scale);
        }
        let (wn, vn) = symmetric_jacobi_eigen(vec![1.0, f64::NAN, f64::NAN, 2.0], 2);
        assert_eq!((wn.len(), vn.len()), (2, 2));
        let (wi, vi) = symmetric_jacobi_eigen(vec![1.0, f64::INFINITY, f64::INFINITY, 2.0], 2);
        assert_eq!((wi.len(), vi.len()), (2, 2));
    }

    #[test]
    fn nuts_chain_tracks_real_max_treedepth_hits() {
        let target = numenomics_core::golden::StandardNormal::new(2);
        let plan = InferencePlan::nuts(1, 30, 40, 12345);
        let prepared = plan
            .prepare(&target, &ExecutionDevice::cpu())
            .expect("prepare");
        let token = prepared.try_nuts_token().expect("token");
        let mut eval = target.acquire_evaluator().expect("evaluator");

        let shallow_cfg = NutsConfig {
            max_tree_depth: 1,
            ..NutsConfig::default()
        };
        let shallow = run_nuts_chain(token, &mut eval, 2, 0, 30, 40, 12345, &shallow_cfg)
            .expect("shallow nuts chain");
        assert!(
            shallow.n_max_treedepth > 0 && shallow.n_max_treedepth <= 40,
            "expected max_tree_depth=1 to record treedepth hits in 1..=40, got {}",
            shallow.n_max_treedepth
        );

        let normal = run_nuts_chain(
            token,
            &mut eval,
            2,
            0,
            30,
            40,
            12345,
            &NutsConfig::default(),
        )
        .expect("default nuts chain");
        assert_eq!(
            normal.n_max_treedepth, 0,
            "expected StandardNormal(2) with max_tree_depth=10 to have 0 treedepth hits"
        );
    }

    #[test]
    fn orbit_meta_u32_refcount_preserves_size_and_handles_high_depth() {
        assert_eq!(
            core::mem::size_of::<OrbitMeta>(),
            32,
            "u32 refcount must fit in OrbitMeta's existing 32-byte layout"
        );
        let mut pool = OrbitPool::new(4, false, 4);
        let origin = OrbitId(0);
        // Verify u32 refcount handles > u16::MAX retains without wrap-around.
        let high_refs = u32::from(u16::MAX) + 1024;
        for _ in 0..high_refs {
            pool.retain(origin);
        }
        assert_eq!(pool.meta[origin.0 as usize].refcount, 1 + high_refs);
        for _ in 0..high_refs {
            pool.release(origin);
        }
        assert_eq!(pool.meta[origin.0 as usize].refcount, 1);
    }

    #[test]
    fn orbit_pool_recycles_slots_and_diag_uturn_matches_dense_vel() {
        let dim = 17_usize;
        let max_depth = 6_usize;
        let mut pool = OrbitPool::new(dim, false, max_depth);
        let origin = OrbitId(0);
        // Repeatedly allocate and release slots; slab capacity must stay bounded.
        for _ in 0..200 {
            let a = pool.alloc();
            let b = pool.alloc();
            let mut slot = origin;
            pool.retain(origin);
            pool.assign(&mut slot, a);
            pool.move_into(&mut slot, b);
            pool.release(slot);
            pool.release(a);
        }
        assert!(
            pool.meta.len() <= 8,
            "expected recycled slab slots, got {} total slots",
            pool.meta.len()
        );
        assert_eq!(pool.meta[origin.0 as usize].refcount, 1);

        // Verify diagonal vel-free `check_merged_no_u_turn` agrees with explicit `vel = D * p`
        // `dot2_sum` across 64 random configurations.
        let mut rng = Substream::new(777, PhaseDomain::Production, 0, 0);
        let diag: Vec<f64> = (0_u32..17).map(|i| 0.3 + 0.17 * f64::from(i)).collect();
        let m_diag = LowRankDiagMetric::diagonal(&diag);
        // Non-diagonal metric with identity dense factor has identical `M^{-1} = D`.
        let mut eye = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            eye[i * dim + i] = 1.0;
        }
        let m_dense = LowRankDiagMetric::from_dense_cholesky(&diag, &eye);
        assert!(m_diag.is_diagonal());
        assert!(!m_dense.is_diagonal());

        let mut pool_d = OrbitPool::new(dim, false, 4);
        let mut pool_v = OrbitPool::new(dim, true, 4);
        let ids_d = [
            pool_d.alloc(),
            pool_d.alloc(),
            pool_d.alloc(),
            pool_d.alloc(),
        ];
        let ids_v = [
            pool_v.alloc(),
            pool_v.alloc(),
            pool_v.alloc(),
            pool_v.alloc(),
        ];
        let mut p_sum_l = vec![0.0; dim];
        let mut p_sum_r = vec![0.0; dim];

        for _ in 0..64 {
            rng.fill_normal_f64(&mut p_sum_l);
            rng.fill_normal_f64(&mut p_sum_r);
            for k in 0..4 {
                let mut p_buf = vec![0.0; dim];
                rng.fill_normal_f64(&mut p_buf);
                {
                    let (_, p, _, _) = pool_d.slot_mut(ids_d[k]);
                    p.copy_from_slice(&p_buf);
                }
                {
                    let (_, p, _, vel) = pool_v.slot_mut(ids_v[k]);
                    p.copy_from_slice(&p_buf);
                    let vel = vel.expect("vel slot");
                    for i in 0..dim {
                        vel[i] = diag[i] * p_buf[i];
                    }
                }
            }
            let left_d = OrbitSpan {
                minus: ids_d[0],
                plus: ids_d[1],
                p_sum: &p_sum_l,
            };
            let right_d = OrbitSpan {
                minus: ids_d[2],
                plus: ids_d[3],
                p_sum: &p_sum_r,
            };
            let left_v = OrbitSpan {
                minus: ids_v[0],
                plus: ids_v[1],
                p_sum: &p_sum_l,
            };
            let right_v = OrbitSpan {
                minus: ids_v[2],
                plus: ids_v[3],
                p_sum: &p_sum_r,
            };
            for &cross in &[false, true] {
                assert_eq!(
                    check_merged_no_u_turn(&pool_d, &m_diag, left_d, right_d, cross),
                    check_merged_no_u_turn(&pool_v, &m_dense, left_v, right_v, cross),
                    "diag vs dense vel U-turn mismatch (cross={cross})"
                );
            }
        }
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::many_single_char_names
    )]
    fn fit_block_diag_low_rank_with_budget_has_no_d2048_cliff() {
        // Verify smooth local-band block discovery across the d = 2048 -> 2049 boundary with
        // paired adjacent correlations (0.85 within adjacent pairs) and zero OOM / cliff collapse.
        for &dim in &[2048_usize, 2049_usize] {
            let n = 64_usize;
            let mut rng = Substream::new(0x2048_0001, PhaseDomain::Pilot, dim as u32, 0);
            let mut positions = Vec::with_capacity(n);
            let mut grads = Vec::with_capacity(n);
            let rho = 0.85_f64;
            let s_perp = (1.0 - rho * rho).sqrt();
            let inv_omr2 = 1.0 / (1.0 - rho * rho);
            for _ in 0..n {
                let mut q = vec![0.0_f64; dim];
                let mut g = vec![0.0_f64; dim];
                let mut i = 0;
                while i + 1 < dim {
                    let z0 = rng.normal_f64();
                    let z1 = rng.normal_f64();
                    let x0 = z0;
                    let x1 = rho * z0 + s_perp * z1;
                    q[i] = x0;
                    q[i + 1] = x1;
                    g[i] = -inv_omr2 * (x0 - rho * x1);
                    g[i + 1] = -inv_omr2 * (x1 - rho * x0);
                    i += 2;
                }
                if dim % 2 == 1 {
                    let z = rng.normal_f64();
                    q[dim - 1] = z;
                    g[dim - 1] = -z;
                }
                positions.push(q);
                grads.push(g);
            }
            let diag = vec![1.0_f64; dim];
            let m = LowRankDiagMetric::fit_block_diag_low_rank_with_budget(
                &positions, &grads, &diag, 48, 0.30,
            );
            assert!(
                m.num_blocks() >= dim / 4,
                "dim={dim}: expected banded/tiled block discovery without cliff, got {} blocks",
                m.num_blocks()
            );
            assert!(m.log_det_inv_mass().is_finite());
        }
    }

    #[test]
    fn shared_walnuts_predicates_boundary_and_mutation_sensitivity() {
        // Exact boundary equality: reverse trial at `rev_err == tol` MUST reject (`<=`),
        // whereas `rev_err > tol` MUST accept. Mutating `<=` -> `<` flips this boundary
        // and breaks the Lean<->Rust differential corpus.
        assert!(walnuts_reverse_trial_rejects(5_u64, 5_u64));
        assert!(!walnuts_reverse_trial_rejects(6_u64, 5_u64));
        assert!(walnuts_reverse_trial_rejects(0.5_f64, 0.5_f64));
        assert!(!walnuts_reverse_trial_rejects(0.5 + 1e-12, 0.5_f64));
        assert_eq!(
            walnuts_deterministic_step(1, 4, 3_u64, 5_u64, &[Some(5_u64)]),
            WalnutsDeterministicVerdict::ReversibilityRejected
        );
        assert_eq!(
            walnuts_deterministic_step(1, 4, 3_u64, 5_u64, &[Some(6_u64)]),
            WalnutsDeterministicVerdict::Accepted
        );
        // Verify mutation contrast: a `<` mutant disagrees on the exact `rev_err == tol` witness.
        let strict_lt_mutant = |rev_err: u64, tol: u64| rev_err < tol;
        assert_ne!(
            walnuts_reverse_trial_rejects(5_u64, 5_u64),
            strict_lt_mutant(5_u64, 5_u64),
            "boundary witness (rev_err == tol) must distinguish `<=` from `<`"
        );

        // Exact boundary equality: forward error `fwd_err == tol` MUST NOT subdivide (`>`),
        // whereas `fwd_err > tol` with `k < k_max` MUST continue finer.
        assert!(!walnuts_should_continue_finer(0, 4, 5_u64, 5_u64));
        assert!(walnuts_should_continue_finer(0, 4, 6_u64, 5_u64));
        assert!(!walnuts_should_continue_finer(4, 4, 99_u64, 5_u64));
        assert_eq!(
            walnuts_deterministic_step(0, 4, 5_u64, 5_u64, &[]),
            WalnutsDeterministicVerdict::Accepted
        );
        assert_eq!(
            walnuts_deterministic_step(0, 4, 6_u64, 5_u64, &[]),
            WalnutsDeterministicVerdict::ContinueFiner
        );
        let ge_mutant =
            |k: usize, k_max: usize, fwd_err: u64, tol: u64| k < k_max && fwd_err >= tol;
        assert_ne!(
            walnuts_should_continue_finer(0, 4, 5_u64, 5_u64),
            ge_mutant(0, 4, 5_u64, 5_u64),
            "boundary witness (fwd_err == tol) must distinguish `>` from `>=`"
        );

        // Exact boundary equality: energy guard `|h_end - h_start| == max_dh` MUST pass (`<=`)
        // on both f64 hot path and integer-scaled diff path, and reject `max_dh - 1` & non-finite.
        assert!(walnuts_energy_guard_f64(-10.0, 10.0, 20.0));
        assert!(walnuts_energy_guard_f64(10.0, -10.0, 20.0));
        assert!(!walnuts_energy_guard_f64(-10.0, 10.0, 19.0));
        assert!(!walnuts_energy_guard_f64(0.0, f64::NAN, 10.0));
        assert!(!walnuts_energy_guard_f64(0.0, f64::INFINITY, 10.0));
        assert!(walnuts_energy_guard_int(-10, 10, 20));
        assert!(walnuts_energy_guard_int(10, -10, 20));
        assert!(!walnuts_energy_guard_int(-10, 10, 19));
        assert!(walnuts_energy_guard_int(i64::MIN, i64::MAX, u64::MAX));
        assert_ne!(
            walnuts_energy_guard_int(-10, 10, 20),
            strict_lt_mutant(10_i64.abs_diff(-10_i64), 20_u64),
            "boundary witness (|h_end - h_start| == max_dh) must distinguish `<=` from `<`"
        );

        // OmelyanMn2 production gate parity.
        assert!(check_omelyan_mn2_production_gate(
            true, true, true, 1, true, true
        ));
        assert!(!check_omelyan_mn2_production_gate(
            false, true, true, 1, true, true
        ));
        assert!(!check_omelyan_mn2_production_gate(
            true, true, true, 0, true, true
        ));
    }

    #[test]
    fn omelyan_mn2_with_walnuts_reverts_to_leapfrog_and_rescales_step_size() {
        let base_mn2_walnuts = NutsConfig {
            integrator: SymplecticIntegrator::OmelyanMn2,
            enable_walnuts_microstep: true,
            walnuts_always_in_production: true,
            walnuts_max_halvings: 4,
            ..NutsConfig::default()
        };
        let prod_active = base_mn2_walnuts.production_config(100, 0);
        assert!(prod_active.enable_walnuts_microstep);
        assert_eq!(prod_active.integrator, SymplecticIntegrator::Leapfrog);

        // When WALNUTS auto-disables after clean warmup, OmelyanMn2 stays intact.
        let clean_mn2 = NutsConfig {
            walnuts_always_in_production: false,
            ..base_mn2_walnuts.clone()
        };
        let prod_clean = clean_mn2.production_config(100, 0);
        assert!(!prod_clean.enable_walnuts_microstep);
        assert_eq!(prod_clean.integrator, SymplecticIntegrator::OmelyanMn2);

        // When `walnuts_max_halvings == 0`, the micro-stepper takes the fast path and keeps MN2.
        let zero_halvings = NutsConfig {
            walnuts_max_halvings: 0,
            ..base_mn2_walnuts.clone()
        };
        assert_eq!(
            zero_halvings.production_config(100, 0).integrator,
            SymplecticIntegrator::OmelyanMn2
        );

        // Warmup runs identical OmelyanMn2 trajectory (WALNUTS disabled in warmup); when
        // production enables WALNUTS, `final_step_size` MUST be rescaled by exactly 0.5x.
        let mut eval_a = EquicorrelatedGaussian::new(4, 0.0);
        let mut eval_b = EquicorrelatedGaussian::new(4, 0.0);
        let cfg_mn2_only = NutsConfig {
            integrator: SymplecticIntegrator::OmelyanMn2,
            enable_walnuts_microstep: false,
            ..NutsConfig::default()
        };
        let out_mn2 = run_nuts_chain_core(&mut eval_a, 4, 0, 80, 40, 123, &cfg_mn2_only, &[])
            .expect("OmelyanMn2 without WALNUTS must succeed");
        let out_walnuts =
            run_nuts_chain_core(&mut eval_b, 4, 0, 80, 40, 123, &base_mn2_walnuts, &[])
                .expect("OmelyanMn2 with WALNUTS must revert cleanly to Leapfrog");
        let ratio = out_walnuts.final_step_size / out_mn2.final_step_size;
        assert!(
            (ratio - 0.5).abs() < 1e-12,
            "expected exact 0.5x step-size rescale on OmelyanMn2 -> WALNUTS Leapfrog handoff, got ratio={ratio} (mn2={}, walnuts={})",
            out_mn2.final_step_size,
            out_walnuts.final_step_size
        );
        assert!(out_walnuts.draws.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn nuts_transition_grows_first_stack_when_max_tree_depth_increases() {
        let mut eval = EquicorrelatedGaussian::new(2, 0.0);
        let metric = LowRankDiagMetric::diagonal(&[1.0, 1.0]);
        let mut ws = NutsWorkspace::new(2, 2);
        assert_eq!(ws.first_stack.len(), 2);

        let mut theta = vec![0.25, -0.5];
        let mut grad = vec![0.0; 2];
        let EvalOutcome::Finite(mut lp) = eval.log_density_grad(&theta, &mut grad).expect("eval")
        else {
            panic!("expected finite lp");
        };
        let cfg = NutsConfig {
            max_tree_depth: 6,
            ..NutsConfig::default()
        };
        let mut rng = Substream::new(99, PhaseDomain::Production, 0, 0);
        let (accept, divergent, energy) = nuts_transition_with_walnuts_da(
            &mut eval, &mut theta, &mut lp, &mut grad, &metric, 0.15, &cfg, false, &mut rng,
            &mut ws,
        )
        .expect("growing first_stack must succeed without panicking");
        assert!(ws.first_stack.len() >= 6);
        assert!(accept.is_finite() && energy.is_finite() && !divergent);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn pooled_chain_tracks_effective_integrator_across_walnuts_and_non_walnuts_warmup() {
        let dim = 4;
        let metric = LowRankDiagMetric::diagonal(&[1.0; 4]);

        // Case 1: Public pooled API runs WALNUTS warmup (Stage 3: `slow_end = 0, early_depth_end = 0`)
        // with `integrator = OmelyanMn2` + `enable_walnuts_microstep = true`. Warmup actually
        // executes Leapfrog micro-steps and dual-averages `eps` against Leapfrog, so production
        // MUST keep `eps` identical to `Leapfrog` (NOT halve it to 0.5x!).
        let cfg_mn2_walnuts = NutsConfig {
            integrator: SymplecticIntegrator::OmelyanMn2,
            enable_walnuts_microstep: true,
            walnuts_always_in_production: true,
            walnuts_max_halvings: 4,
            initial_step_size: Some(0.5),
            ..NutsConfig::default()
        };
        let cfg_lf_walnuts = NutsConfig {
            integrator: SymplecticIntegrator::Leapfrog,
            ..cfg_mn2_walnuts.clone()
        };

        let mut eval_mn2_w = EquicorrelatedGaussian::new(dim, 0.0);
        let mut st_mn2_w = init_pooled_chain_with_metric(
            &mut eval_mn2_w,
            dim,
            0,
            77,
            &cfg_mn2_walnuts,
            &[],
            &metric,
        )
        .expect("init mn2 walnuts");
        run_pooled_warmup_window(
            &mut st_mn2_w,
            &mut eval_mn2_w,
            &metric,
            0,
            40,
            0,
            0,
            0,
            77,
            &cfg_mn2_walnuts,
            |_, _| {},
        )
        .expect("walnuts warmup mn2");
        assert_eq!(
            st_mn2_w.effective_integrator(),
            SymplecticIntegrator::Leapfrog,
            "WALNUTS warmup executes Leapfrog micro-steps and must record effective_integrator = Leapfrog"
        );
        let out_mn2_w = run_pooled_production(
            &mut st_mn2_w,
            &mut eval_mn2_w,
            &metric,
            20,
            77,
            &cfg_mn2_walnuts,
            |_, _, _, _, _, _| Ok(()),
            |_, _| {},
        )
        .expect("prod mn2 walnuts");

        let mut eval_lf_w = EquicorrelatedGaussian::new(dim, 0.0);
        let mut st_lf_w = init_pooled_chain_with_metric(
            &mut eval_lf_w,
            dim,
            0,
            77,
            &cfg_lf_walnuts,
            &[],
            &metric,
        )
        .expect("init lf walnuts");
        run_pooled_warmup_window(
            &mut st_lf_w,
            &mut eval_lf_w,
            &metric,
            0,
            40,
            0,
            0,
            0,
            77,
            &cfg_lf_walnuts,
            |_, _| {},
        )
        .expect("walnuts warmup lf");
        let out_lf_w = run_pooled_production(
            &mut st_lf_w,
            &mut eval_lf_w,
            &metric,
            20,
            77,
            &cfg_lf_walnuts,
            |_, _, _, _, _, _| Ok(()),
            |_, _| {},
        )
        .expect("prod lf walnuts");

        assert!(
            (out_mn2_w.final_step_size - out_lf_w.final_step_size).abs() < 1e-12,
            "OmelyanMn2 + WALNUTS warmup -> WALNUTS production must NOT halve Leapfrog-tuned eps (mn2_w={}, lf_w={})",
            out_mn2_w.final_step_size,
            out_lf_w.final_step_size
        );

        // Case 2: Public pooled API runs non-WALNUTS `OmelyanMn2` warmup (`slow_end = 40`, so
        // `stage3_walnuts` is false throughout 0..40), then hands off to WALNUTS production.
        // Warmup genuinely tuned `eps` under `OmelyanMn2`, so production MUST rescale by 0.5x!
        let mut eval_mn2_plain = EquicorrelatedGaussian::new(dim, 0.0);
        let mut st_mn2_plain = init_pooled_chain_with_metric(
            &mut eval_mn2_plain,
            dim,
            0,
            88,
            &cfg_mn2_walnuts,
            &[],
            &metric,
        )
        .expect("init mn2 plain");
        run_pooled_warmup_window(
            &mut st_mn2_plain,
            &mut eval_mn2_plain,
            &metric,
            0,
            40,
            0,
            40,
            0,
            88,
            &cfg_mn2_walnuts,
            |_, _| {},
        )
        .expect("non-walnuts warmup mn2");
        assert_eq!(
            st_mn2_plain.effective_integrator(),
            SymplecticIntegrator::OmelyanMn2,
            "non-WALNUTS OmelyanMn2 warmup must record effective_integrator = OmelyanMn2"
        );
        let tuned_mn2_eps = st_mn2_plain.final_step_size();
        let out_mn2_to_walnuts = run_pooled_production(
            &mut st_mn2_plain,
            &mut eval_mn2_plain,
            &metric,
            20,
            88,
            &cfg_mn2_walnuts,
            |_, _, _, _, _, _| Ok(()),
            |_, _| {},
        )
        .expect("prod mn2 -> walnuts");
        let ratio = out_mn2_to_walnuts.final_step_size / tuned_mn2_eps;
        assert!(
            (ratio - 0.5).abs() < 1e-12,
            "non-WALNUTS OmelyanMn2 warmup -> WALNUTS production must rescale eps by 0.5x, got ratio={ratio} (tuned={}, prod={})",
            tuned_mn2_eps,
            out_mn2_to_walnuts.final_step_size
        );
    }
}
