//! Multinomial No-U-Turn Sampler (NUTS) with dual-averaging step-size adaptation,
//! Welford diagonal mass-matrix adaptation, and `Philox-4x32-10` substreams.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use std::sync::Arc;

use faer::{Mat, Side};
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
    /// || late_warmup_divergences > 0 || n_warmup == 0)`; every other field is unchanged.
    #[must_use]
    pub fn production_config(&self, n_warmup: usize, late_warmup_divergences: u64) -> Self {
        let keep_walnuts = self.enable_walnuts_microstep
            && (self.walnuts_always_in_production || late_warmup_divergences > 0 || n_warmup == 0);
        Self {
            enable_walnuts_microstep: keep_walnuts,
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
        // Invert lower-triangular L -> L^{-1}, then transpose to upper-triangular R = L^{-T}.
        let mut l_inv = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            let inv_d = l_clean[i * dim + i].recip();
            l_inv[i * dim + i] = inv_d;
            for j in 0..i {
                let mut sum = 0.0_f64;
                for k in j..i {
                    sum += l_clean[i * dim + k] * l_inv[k * dim + j];
                }
                l_inv[i * dim + j] = -sum * inv_d;
            }
        }
        if !all_finite(&l_inv) {
            return None;
        }
        let mut chol_mass = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                chol_mass[j * dim + i] = l_inv[i * dim + j];
            }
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
        let mut inv_mass_block = vec![0.0_f64; m * m];
        for i in 0..m {
            let row_i = i * m;
            for j in 0..=i {
                let row_j = j * m;
                let aij = simd::dot(
                    &df.chol_inv_mass[row_i..=row_i + j],
                    &df.chol_inv_mass[row_j..=row_j + j],
                );
                inv_mass_block[row_i + j] = aij;
                inv_mass_block[row_j + i] = aij;
            }
        }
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
        let mut m_inv = vec![0.0_f64; d * d];
        for i in 0..d {
            let row_i = i * d;
            let si = s[i];
            for j in 0..=i {
                let row_j = j * d;
                // (L L^T)_{ij} = sum_{k=0..=j} L_{ik} L_{jk}
                let aij = simd::dot(
                    &df.chol_inv_mass[row_i..=row_i + j],
                    &df.chol_inv_mass[row_j..=row_j + j],
                );
                let val = si * aij * s[j];
                m_inv[row_i + j] = val;
                m_inv[row_j + i] = val;
            }
        }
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

        let Ok(evd_q) = c_q.self_adjoint_eigen(Side::Lower) else {
            return base;
        };
        let s_q = evd_q.S().column_vector();
        let w_q: Vec<f64> = (0..m).map(|k| s_q[k].max(1e-8).sqrt()).collect();
        let cq_half = reconstruct_sym_from_evd(evd_q.U(), &w_q);

        let t_mat = sym_sandwich_faer(&cq_half, &c_g);
        if !all_finite_mat(&t_mat) {
            return base;
        }
        let Ok(evd_t) = t_mat.self_adjoint_eigen(Side::Lower) else {
            return base;
        };
        let s_t = evd_t.S().column_vector();
        let w_t: Vec<f64> = (0..m).map(|k| s_t[k].max(1e-8).sqrt().recip()).collect();
        let t_inv_half = reconstruct_sym_from_evd(evd_t.U(), &w_t);

        let m_inv_raw = sym_sandwich_faer(&cq_half, &t_inv_half);
        if !all_finite_mat(&m_inv_raw) {
            return base;
        }
        let Ok(evd_m) = m_inv_raw.self_adjoint_eigen(Side::Lower) else {
            return base;
        };

        let w = n_eff / (n_eff + 2.0 * (m as f64));
        let s_m = evd_m.S().column_vector();
        let mut max_dev = 0.0_f64;
        let mut lam_shrunk = Vec::with_capacity(m);
        for k in 0..m {
            let raw_lam = s_m[k].max(1e-8);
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
        let b_mat = reconstruct_sym_from_evd(evd_m.U(), &lam_shrunk);
        if !all_finite_mat(&b_mat) {
            return base;
        }
        let Ok(llt) = b_mat.llt(Side::Lower) else {
            return base;
        };
        let l_ref = llt.L();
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
                proj[m] = dot_slice(&basis_flat[m * n..(m + 1) * n], z);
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
                proj[m] = dot_slice(&basis_flat[m * n..(m + 1) * n], out);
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
                proj[m] = dot_slice(&basis_flat[m * n..(m + 1) * n], x);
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
                proj[m] = dot_slice(&basis_flat[m * n..(m + 1) * n], out);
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

        if self.dense.is_some() || self.plate.is_some() || !self.blocks.is_empty() {
            if !all_finite(grads) {
                return (false, 0.0, 0.0);
            }
            self.apply_whiten_force(grads, force);
            let (force_sq, dot_fu) = norm_sq_and_dot_slice(force, vel);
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
            for i in 0..n {
                out[i] *= sqrt_mass[i];
            }
            return;
        }

        if let Some(pl) = &self.plate {
            rng.fill_normal_f64(out);
            pl.apply_block_r_in_place(out);
            for i in 0..n {
                out[i] *= sqrt_mass[i];
            }
            return;
        }

        if self.blocks.is_empty() && self.basis.is_empty() {
            for i in 0..n {
                out[i] = rng.normal_f64() * sqrt_mass[i];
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
                    proj[m] = dot_slice(&basis_flat[m * n..(m + 1) * n], out);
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
            for i in 0..n {
                out[i] *= sqrt_mass[i];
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

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn fit_ranked(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
        rank: usize,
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
            &w_flat, &g_flat, has_grads, tr_w, tr_g, n, dim, rank, false,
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
        symmetrize_mat_in_place(&mut c_q);
        symmetrize_mat_in_place(&mut c_g);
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

        // C_q_reg^{1/2}
        let Ok(evd_q) = c_q.self_adjoint_eigen(Side::Lower) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };
        let s_q = evd_q.S().column_vector();
        let w_q: Vec<f64> = (0..dim).map(|k| s_q[k].max(1e-8).sqrt()).collect();
        let cq_half = reconstruct_sym_from_evd(evd_q.U(), &w_q);

        // T = C_q_reg^{1/2} C_g_reg C_q_reg^{1/2}, then T^{-1/2}
        let t_mat = sym_sandwich_faer(&cq_half, &c_g);
        if !all_finite_mat(&t_mat) {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        }
        let Ok(evd_t) = t_mat.self_adjoint_eigen(Side::Lower) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };
        let s_t = evd_t.S().column_vector();
        let w_t: Vec<f64> = (0..dim).map(|k| s_t[k].max(1e-8).sqrt().recip()).collect();
        let t_inv_half = reconstruct_sym_from_evd(evd_t.U(), &w_t);

        // M^{-1} = C_q_reg^{1/2} T^{-1/2} C_q_reg^{1/2}
        let m_inv_raw = sym_sandwich_faer(&cq_half, &t_inv_half);
        if !all_finite_mat(&m_inv_raw) {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        }
        let Ok(evd_m) = m_inv_raw.self_adjoint_eigen(Side::Lower) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };

        let w = n_f / (n_f + 2.0 * (dim as f64));
        let s_m = evd_m.S().column_vector();
        let mut max_dev = 0.0_f64;
        let mut lam_shrunk = Vec::with_capacity(dim);
        for k in 0..dim {
            let raw_lam = s_m[k].max(1e-8);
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

        let a_mat = reconstruct_sym_from_evd(evd_m.U(), &lam_shrunk);
        if !all_finite_mat(&a_mat) {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        }
        let Ok(llt) = a_mat.llt(Side::Lower) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };
        let l_ref = llt.L();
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
        apply_v06_budget: bool,
    ) -> Self {
        const CORR_TILE: usize = 256;

        let dim = inv_mass_diag.len();
        let has_grads = grads.len() == positions.len();
        let fallback_rank = |n_valid: usize| {
            if apply_v06_budget {
                let dim_u32 = u32::try_from(dim).unwrap_or(u32::MAX);
                let n_u32 = u32::try_from(n_valid).unwrap_or(u32::MAX);
                let max_u32 = u32::try_from(max_rank).unwrap_or(u32::MAX);
                numenomics_kernels::v06_schedule::v06_dplr_rank_budget(dim_u32, n_u32, max_u32)
                    as usize
            } else {
                max_rank
            }
        };
        if !has_grads || !(4..=2048).contains(&dim) || positions.len() < 48 {
            return Self::fit_ranked(
                positions,
                grads,
                inv_mass_diag,
                fallback_rank(positions.len()),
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
            return Self::fit_ranked(positions, grads, inv_mass_diag, fallback_rank(n));
        }

        let denom = (n as f64) - 1.0;
        let (mut w_flat, mut g_flat, norm_u_sq, norm_v_sq) =
            prepare_whitened_history_with_norms(positions, grads, &valid_idx, &base);

        // Build unit-norm column matrices U_hat, V_hat (n x dim) for tiled SIMD correlation GEMM.
        let mut inv_norm_u = vec![0.0_f64; dim];
        let mut inv_norm_v = vec![0.0_f64; dim];
        let mut valid_col = vec![false; dim];
        for j in 0..dim {
            let nu = norm_u_sq[j].sqrt();
            let nv = norm_v_sq[j].sqrt();
            if nu.is_finite() && nu > 1e-12 && nv.is_finite() && nv > 1e-12 {
                inv_norm_u[j] = nu.recip();
                inv_norm_v[j] = nv.recip();
                valid_col[j] = true;
            }
        }

        let u_hat = Mat::from_fn(n, dim, |r, c| w_flat[r * dim + c] * inv_norm_u[c]);
        let v_hat = Mat::from_fn(n, dim, |r, c| g_flat[r * dim + c] * inv_norm_v[c]);

        let mut tile_u = Mat::zeros(CORR_TILE.min(dim), CORR_TILE.min(dim));
        let mut tile_v = Mat::zeros(CORR_TILE.min(dim), CORR_TILE.min(dim));
        let mut edges: Vec<(f64, usize, usize)> = Vec::new();

        let mut bi = 0;
        while bi < dim {
            let ni = (dim - bi).min(CORR_TILE);
            let u_bi = u_hat.submatrix(0, bi, n, ni);
            let v_bi = v_hat.submatrix(0, bi, n, ni);
            let mut bj = bi;
            while bj < dim {
                let nj = (dim - bj).min(CORR_TILE);
                let u_bj = u_hat.submatrix(0, bj, n, nj);
                let v_bj = v_hat.submatrix(0, bj, n, nj);

                let mut tu = tile_u.submatrix_mut(0, 0, ni, nj);
                let mut tv = tile_v.submatrix_mut(0, 0, ni, nj);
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
                        let ru = tu[(li, lj)];
                        let rv = tv[(li, lj)];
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

        let lr_cap = if apply_v06_budget {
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
                apply_v06_budget,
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

fn reconstruct_sym_from_evd(u_mat: faer::MatRef<'_, f64>, weights: &[f64]) -> Mat<f64> {
    let d = weights.len();
    let mut u_scaled = Mat::zeros(d, d);
    for (k, &wk) in weights.iter().enumerate() {
        for i in 0..d {
            u_scaled[(i, k)] = u_mat[(i, k)] * wk;
        }
    }
    let mut out = Mat::zeros(d, d);
    faer::linalg::matmul::matmul(
        out.as_mut(),
        faer::Accum::Replace,
        u_scaled.as_ref(),
        u_mat.transpose(),
        1.0,
        faer::Par::Seq,
    );
    symmetrize_mat_in_place(&mut out);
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
        faer::Par::Seq,
    );
    faer::linalg::matmul::matmul(
        out.as_mut(),
        faer::Accum::Replace,
        tmp.as_ref(),
        a.as_ref(),
        1.0,
        faer::Par::Seq,
    );
    symmetrize_mat_in_place(&mut out);
    out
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
    v06_balanced: bool,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    if max_directions == 0 || n < 2 || dim == 0 {
        return (Vec::new(), Vec::new());
    }
    let n_f = n as f64;
    let denom = n_f - 1.0;

    // Extract top whitened position directions (large variance) and whitened gradient
    // directions (stiff / high curvature) via O(n k d) block power iteration, keeping
    // the candidate subspace <= dim / 2 so the residual bulk scale stays well-estimated.
    let dim_frac_cap = if v06_balanced { dim / 4 } else { dim / 8 };
    let sample_cap = if v06_balanced { n / 10 } else { n / 15 };
    let min_floor = 4.min(max_directions);
    let max_cand = max_directions
        .min(dim_frac_cap.clamp(min_floor, max_directions))
        .min(sample_cap.max(min_floor))
        .min((dim / 2).max(1));
    let r_grad_cap = if has_grads && tr_g.is_finite() && tr_g > 1e-18 {
        let g_floor = 2.min(max_cand);
        if v06_balanced {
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
            if let Ok(evd_q) = c_sub.self_adjoint_eigen(Side::Lower) {
                let s_q = evd_q.S().column_vector();
                let w_q: Vec<f64> = (0..k_cand).map(|k| s_q[k].max(1e-8).sqrt()).collect();
                let cq_half = reconstruct_sym_from_evd(evd_q.U(), &w_q);
                let t_mat = sym_sandwich_faer(&cq_half, &g_sub);
                if all_finite_mat(&t_mat)
                    && let Ok(evd_t) = t_mat.self_adjoint_eigen(Side::Lower)
                {
                    let s_t = evd_t.S().column_vector();
                    let w_t: Vec<f64> = (0..k_cand)
                        .map(|k| s_t[k].max(1e-8).sqrt().recip())
                        .collect();
                    let t_inv_half = reconstruct_sym_from_evd(evd_t.U(), &w_t);
                    let a_mat = sym_sandwich_faer(&cq_half, &t_inv_half);
                    if all_finite_mat(&a_mat)
                        && let Ok(evd_a) = a_mat.self_adjoint_eigen(Side::Lower)
                    {
                        let s_a = evd_a.S().column_vector();
                        let v_a = evd_a.U();
                        let w_shrink = n_f / (n_f + (2.0 * (k_cand as f64)).max(10.0));
                        let high_rank_thresh = if v06_balanced && n >= 256 { 24 } else { 6 };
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
                            let base_coh = if v06_balanced && !high_rank {
                                1.35_f64
                            } else if high_rank {
                                2.0_f64
                            } else {
                                1.5_f64
                            };
                            let mp_factor = if v06_balanced { 0.65 } else { 0.85 };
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
                                && ((r_c > coh && r_g > coh)
                                    || (r_c < coh.recip() && r_g < coh.recip()));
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

/// Inner product of two equal-length slices (AVX2+FMA on `x86_64`, 4-way fallback elsewhere).
#[inline]
pub(crate) fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    simd::dot(a, b)
}

/// Squared L2 norm of a slice (AVX2+FMA on `x86_64`, 4-way fallback elsewhere).
#[inline]
pub(crate) fn norm_sq_slice(v: &[f64]) -> f64 {
    simd::norm_sq(v)
}

/// Fused `(||a||^2, <a, b>)` in a single SIMD pass.
#[inline]
fn norm_sq_and_dot_slice(a: &[f64], b: &[f64]) -> (f64, f64) {
    simd::norm_sq_and_dot(a, b)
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

/// Full merged + cross-boundary generalized U-turn check on `(left, right)` subtrees
/// using precomputed cached velocities `v = M^{-1} p` (`O(d)` SIMD dot products, zero GEMVs!).
#[inline]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn check_merged_no_u_turn(
    left: OrbitSpan,
    right: OrbitSpan,
    check_cross: bool,
    tmp: &mut [f64],
) -> bool {
    let mut straight = |a: &[f64], b: &[f64], from: &OrbitState, to: &OrbitState| {
        let n = tmp.len();
        let (a, b) = (&a[..n], &b[..n]);
        for i in 0..n {
            tmp[i] = a[i] + b[i];
        }
        let (dm, dp) = simd::dot2(tmp, &from.vel, &to.vel);
        !(dm < 0.0 || dp < 0.0)
    };
    straight(left.p_sum, right.p_sum, left.minus, right.plus)
        && (!check_cross
            || straight(left.p_sum, &right.minus.p, left.minus, right.minus)
                && straight(&left.plus.p, right.p_sum, left.plus, right.plus))
}

/// Edges and summed momentum of a stretch of orbit.
#[derive(Clone, Copy)]
struct OrbitSpan<'a> {
    minus: &'a OrbitState,
    plus: &'a OrbitState,
    p_sum: &'a [f64],
}

impl SubTree {
    fn span(&self) -> OrbitSpan<'_> {
        OrbitSpan {
            minus: &self.minus,
            plus: &self.plus,
            p_sum: &self.p_sum,
        }
    }
}

/// One point of a NUTS orbit. A finished point never changes, so the edges, the proposal and
/// the start of the next step share it instead of holding copies.
#[derive(Clone, Debug)]
struct OrbitState {
    theta: Vec<f64>,
    p: Vec<f64>,
    /// `M^{-1} p`, used by the U-turn checks.
    vel: Vec<f64>,
    grad: Vec<f64>,
    lp: f64,
    h: f64,
    /// Accumulated WALNUTS path correction from the start of the transition.
    log_path: f64,
}

impl OrbitState {
    fn new(dim: usize) -> Self {
        Self {
            theta: vec![0.0; dim],
            p: vec![0.0; dim],
            vel: vec![0.0; dim],
            grad: vec![0.0; dim],
            lp: f64::NEG_INFINITY,
            h: f64::INFINITY,
            log_path: 0.0,
        }
    }
}

/// Recycles the buffers of orbit points that nothing refers to any more.
#[derive(Debug)]
struct OrbitPool {
    dim: usize,
    free: Vec<Arc<OrbitState>>,
}

impl OrbitPool {
    /// Fill an unused point and share it.
    fn build(&mut self, fill: impl FnOnce(&mut OrbitState)) -> Arc<OrbitState> {
        let mut state = self
            .free
            .pop()
            .unwrap_or_else(|| Arc::new(OrbitState::new(self.dim)));
        fill(Arc::get_mut(&mut state).expect("pooled points have no other owner"));
        state
    }

    /// Point `slot` at `state`; the old point returns to the pool with its last reference.
    fn assign(&mut self, slot: &mut Arc<OrbitState>, state: &Arc<OrbitState>) {
        let mut old = core::mem::replace(slot, Arc::clone(state));
        if Arc::get_mut(&mut old).is_some() {
            self.free.push(old);
        }
    }
}

/// Subtree of the recursive multinomial NUTS construction (reused across steps).
#[derive(Debug)]
struct SubTree {
    minus: Arc<OrbitState>,
    plus: Arc<OrbitState>,
    prop: Arc<OrbitState>,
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
    fn new(dim: usize, origin: &Arc<OrbitState>) -> Self {
        Self {
            minus: Arc::clone(origin),
            plus: Arc::clone(origin),
            prop: Arc::clone(origin),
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
    p_sum_tmp: Vec<f64>,
    pool: OrbitPool,
    /// Point the next step starts from.
    start: Arc<OrbitState>,
    /// Edges of the main orbit.
    minus: Arc<OrbitState>,
    plus: Arc<OrbitState>,
    n_walnuts_reversibility_rejects: u64,
    subdivided: bool,
    cur_sub: SubTree,
    first_stack: Vec<SubTree>,
}

impl NutsWorkspace {
    fn new(dim: usize, max_tree_depth: usize) -> Self {
        let origin = Arc::new(OrbitState::new(dim));
        Self {
            p0: vec![0.0; dim],
            p_half: vec![0.0; dim],
            theta_new: vec![0.0; dim],
            grad_new: vec![0.0; dim],
            p_new: vec![0.0; dim],
            vel_new: vec![0.0; dim],
            walnuts_q: vec![0.0; dim],
            walnuts_p: vec![0.0; dim],
            walnuts_g: vec![0.0; dim],
            walnuts_q_next: vec![0.0; dim],
            walnuts_p_next: vec![0.0; dim],
            walnuts_g_next: vec![0.0; dim],
            vel: vec![0.0; dim],
            p_sum: vec![0.0; dim],
            p_sum_tmp: vec![0.0; dim],
            pool: OrbitPool {
                dim,
                free: Vec::new(),
            },
            start: Arc::clone(&origin),
            minus: Arc::clone(&origin),
            plus: Arc::clone(&origin),
            n_walnuts_reversibility_rejects: 0,
            subdivided: false,
            cur_sub: SubTree::new(dim, &origin),
            first_stack: (0..max_tree_depth)
                .map(|_| SubTree::new(dim, &origin))
                .collect(),
        }
    }

    /// Start the next step from a new point filled by `fill`.
    fn start_from(&mut self, fill: impl FnOnce(&mut OrbitState)) {
        let state = self.pool.build(fill);
        self.pool.assign(&mut self.start, &state);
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

    match eval.log_density_grad(theta_new, grad_new) {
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
    match eval.log_density_grad(theta_new, grad_new) {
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
    match eval.log_density_grad(theta_new, grad_new) {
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
    ws.start_from(|st| {
        st.theta.copy_from_slice(theta);
        st.p.copy_from_slice(p);
        st.grad = grad;
        st.lp = lp0;
        st.h = h_start;
    });
    match walnuts_leapfrog_step_with_h(eval, &metric, h, Some(h_start), config, None, &mut ws)? {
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

#[allow(clippy::too_many_lines)]
fn walnuts_leapfrog_step_with_h<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    h: f64,
    precomputed_start_h: Option<f64>,
    config: &NutsConfig,
    mut level_rng: Option<&mut Substream>,
    ws: &mut NutsWorkspace,
) -> Result<WalnutsStepOutcome, OracleError> {
    // Fast path: WALNUTS disabled or k_max == 0 -> single configured symplectic macro-step.
    if !config.enable_walnuts_microstep || config.walnuts_max_halvings == 0 {
        return Ok(
            match symplectic_step_in_place(
                eval,
                &ws.start.theta,
                &ws.start.p,
                &ws.start.grad,
                metric,
                h,
                config.integrator,
                &mut ws.p_half,
                &mut ws.vel,
                &mut ws.theta_new,
                &mut ws.grad_new,
                &mut ws.p_new,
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
    let h_start =
        precomputed_start_h.unwrap_or_else(|| -ws.start.lp + metric.kinetic_energy(&ws.start.p));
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
            // Zero-copy fast path for `k == 0` (1 step directly from `start_*` into `*_new`).
            let Some(lp0) = leapfrog_step_in_place(
                eval,
                &ws.start.theta,
                &ws.start.p,
                &ws.start.grad,
                metric,
                h,
                &mut ws.p_half,
                &mut ws.vel,
                &mut ws.theta_new,
                &mut ws.grad_new,
                &mut ws.p_new,
            )?
            else {
                continue;
            };
            metric.apply_inv_mass(&ws.p_new, &mut ws.vel_new);
            let e0 = -lp0 + 0.5 * simd::dot(&ws.p_new, &ws.vel_new);
            if !e0.is_finite() {
                continue;
            }
            (lp0, e0)
        } else {
            ws.walnuts_q.copy_from_slice(&ws.start.theta);
            ws.walnuts_p.copy_from_slice(&ws.start.p);
            ws.walnuts_g.copy_from_slice(&ws.start.grad);
            let Some(res) = dyadic_trial(eval, metric, h, k, true, ws)? else {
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
        } else if k < k_max && error > tolerance {
            continue;
        }
        if k > 0 {
            core::mem::swap(&mut ws.theta_new, &mut ws.walnuts_q);
            core::mem::swap(&mut ws.p_new, &mut ws.walnuts_p);
            core::mem::swap(&mut ws.grad_new, &mut ws.walnuts_g);
        }

        // Only coarser levels need a reverse trial. For k=0 the ratio is
        // exactly one and the entire step costs one gradient evaluation.
        let mut log_reverse = 0.0;
        for j in 0..k {
            ws.walnuts_q.copy_from_slice(&ws.theta_new);
            ws.walnuts_p.copy_from_slice(&ws.p_new);
            ws.walnuts_g.copy_from_slice(&ws.grad_new);
            if let Some((_, energy)) = dyadic_trial(eval, metric, -h, j, false, ws)? {
                let reverse_error = (energy - h_end).abs();
                if level_rng.is_some() {
                    log_reverse += log_continue(reverse_error, tolerance);
                } else if reverse_error <= tolerance {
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
    stage3_walnuts_da: bool,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<(), OracleError> {
    if depth == 0 {
        let level_rng = config.walnuts_randomized.then_some(&mut *rng);
        match walnuts_leapfrog_step_with_h(
            eval,
            metric,
            dir * eps,
            Some(ws.start.h),
            config,
            level_rng,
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
                    metric.apply_inv_mass(&ws.p_new, &mut ws.vel_new);
                    -lp1 + 0.5 * simd::dot(&ws.p_new, &ws.vel_new)
                });
                let delta_h = h1 - h0;
                // Strictly edge-symmetric divergence guard: |H(z_next) - H(z_prev)| <= max_delta_h,
                // paired with orbit-intrinsic dyadic subtree/merged-tree diameter guards
                // max_H - min_H <= max_delta_h so orbit validity is 100% invariant to starting state.
                let step_delta_h = h1 - ws.start.h;
                let divergent = !h1.is_finite()
                    || !step_delta_h.is_finite()
                    || step_delta_h.abs() > config.max_delta_h;
                let next_log_path = ws.start.log_path + log_ratio;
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
                let NutsWorkspace {
                    pool,
                    theta_new,
                    p_new,
                    grad_new,
                    vel_new,
                    cur_sub: sub,
                    ..
                } = ws;
                let state = pool.build(|st| {
                    core::mem::swap(&mut st.theta, theta_new);
                    core::mem::swap(&mut st.p, p_new);
                    core::mem::swap(&mut st.grad, grad_new);
                    core::mem::swap(&mut st.vel, vel_new);
                    st.lp = lp1;
                    st.h = h1;
                    st.log_path = next_log_path;
                });
                sub.p_sum.copy_from_slice(&state.p);
                pool.assign(&mut sub.minus, &state);
                pool.assign(&mut sub.plus, &state);
                pool.assign(&mut sub.prop, &state);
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
                let divergent = matches!(failure, WalnutsStepOutcome::Divergent);
                ws.n_walnuts_reversibility_rejects += u64::from(!divergent);
                let NutsWorkspace {
                    pool,
                    start,
                    cur_sub: sub,
                    ..
                } = ws;
                pool.assign(&mut sub.minus, start);
                pool.assign(&mut sub.plus, start);
                pool.assign(&mut sub.prop, start);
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

    // Save `first` subtree into `first_stack[depth - 1]` via O(1) pointer swap.
    core::mem::swap(&mut ws.cur_sub, &mut ws.first_stack[depth - 1]);
    let first = &ws.first_stack[depth - 1];
    let edge = if dir < 0.0 { &first.minus } else { &first.plus };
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
                check_merged_no_u_turn(left.span(), right.span(), depth >= 2, &mut ws.p_sum_tmp);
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
    ws.start_from(|st| {
        metric.sample_momentum(rng, &mut st.p);
        metric.apply_inv_mass(&st.p, &mut st.vel);
        st.theta.copy_from_slice(theta);
        st.grad.copy_from_slice(grad);
        st.lp = *lp;
        st.h = -(*lp) + 0.5 * simd::dot(&st.p, &st.vel);
        st.log_path = 0.0;
    });
    let h0 = ws.start.h;
    ws.pool.assign(&mut ws.minus, &ws.start);
    ws.pool.assign(&mut ws.plus, &ws.start);
    ws.p_sum.copy_from_slice(&ws.start.p);

    let mut min_h = h0;
    let mut max_h = h0;
    let mut log_sum_w = 0.0_f64; // log(exp(H0 - H0)) = 0.0
    let mut current_energy = h0;
    let mut sum_alpha = 0.0_f64;
    let mut n_alpha = 0_usize;
    let mut any_divergent = false;

    // OmelyanMn2 performs 2 gradient evaluations per macro-step (vs 1 for Leapfrog), so cap
    // its effective doubling depth to `max_tree_depth - 1` (at least 1) for exact gradient-budget
    // parity (`2 * (2^9 - 1) = 1,022` vs `2^10 - 1 = 1,023`) while preserving exact symmetry.
    let effective_max_depth = if matches!(config.integrator, SymplecticIntegrator::OmelyanMn2)
        && !config.enable_walnuts_microstep
    {
        config.max_tree_depth.saturating_sub(1).max(1)
    } else {
        config.max_tree_depth
    };

    for depth in 0..effective_max_depth {
        let dir = if rng.uniform_f64() < 0.5 { -1.0 } else { 1.0 };
        let edge = if dir < 0.0 { &ws.minus } else { &ws.plus };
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
                let prop = &ws.cur_sub.prop;
                theta.copy_from_slice(&prop.theta);
                grad.copy_from_slice(&prop.grad);
                *lp = prop.lp;
                current_energy = prop.h;
            }
        }

        let turn_ok = ws.cur_sub.valid && {
            let main = OrbitSpan {
                minus: &ws.minus,
                plus: &ws.plus,
                p_sum: &ws.p_sum,
            };
            let new = ws.cur_sub.span();
            let (left, right) = if dir < 0.0 { (new, main) } else { (main, new) };
            check_merged_no_u_turn(left, right, depth >= 1, &mut ws.p_sum_tmp)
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

    let final_eps = if n_warmup > 0 {
        da.final_step_size()
    } else {
        initial_eps
    };

    let prod_config = config.production_config(n_warmup, late_warmup_divergences);

    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;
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
    on_post_draw: H,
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
        || false,
        on_post_draw,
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
    let final_eps = if n_retune_warmup > 0 {
        let warmup_config = NutsConfig {
            enable_walnuts_microstep: config.enable_walnuts_microstep
                && config.walnuts_always_in_production,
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

    // Production draws with WALNUTS enabled whenever retune observed divergences (or no retune ran).
    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;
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

    /// Reset dual averaging with a fresh `target_accept` and initial step size `new_eps`.
    pub fn reset_dual_averaging_for_target_accept(&mut self, new_eps: f64, target_accept: f64) {
        let clamped = new_eps.clamp(1e-7, 10.0);
        self.da = DualAveraging::new(clamped, target_accept);
        self.eps = clamped;
    }

    /// Borrow this chain's buffered `(position, gradient)` histories from the current warmup window.
    #[must_use]
    pub fn adapter_histories(&self) -> (&[Vec<f64>], &[Vec<f64>]) {
        (self.adapter.pos_hist(), self.adapter.grad_hist())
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

    let identity_metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
    let mut ws = NutsWorkspace::new(dim, config.max_tree_depth);
    let initial_eps = match config.initial_step_size {
        Some(eps) => eps.clamp(1e-7, 10.0),
        None => find_reasonable_step_size(
            eval,
            &theta,
            lp,
            &grad,
            &identity_metric,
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
#[allow(clippy::too_many_arguments)]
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
            config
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
            state.adapter.push(&state.theta, &state.grad, divergent);
        }
        if step >= late_warmup_start {
            eligible_transitions += 1;
            if divergent {
                divergences += 1;
                state.late_warmup_divergences += 1;
            }
        }

        state.eps = state.da.update(accept_stat);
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
    let mut vals: Vec<f64> = xs.iter().copied().filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some(f64::midpoint(vals[mid - 1], vals[mid]))
    }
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
    if !structure_changed && (0.35..=3.0).contains(&scale_ratio) {
        state.eps = (state.eps * scale_ratio).clamp(1e-7, 10.0);
        state.da.shift_scale(scale_ratio);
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
        state.da.soft_recenter(refreshed_eps);
        state.eps = refreshed_eps;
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
    log_eps.sort_by(f64::total_cmp);
    let mid = log_eps.len() / 2;
    let med_log = if log_eps.len().is_multiple_of(2) {
        f64::midpoint(log_eps[mid - 1], log_eps[mid])
    } else {
        log_eps[mid]
    };
    let median_eps = med_log.exp();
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
    let final_eps = state.final_step_size();
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);
    let prod_config = config.production_config(state.n_warmup_steps, state.late_warmup_divergences);

    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;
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
