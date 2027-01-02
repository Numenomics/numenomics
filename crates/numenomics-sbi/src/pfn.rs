//! **Deprecated legacy PFN (`legacy-pfn` feature, scheduled for removal in v0.11).**
//! Prefer [`crate::pfn_v2`] (`RawPredictivePfn`, `FrozenPfnV2`, `BaggedMartingalePosterior`).
//!
//! A prior-fitted mixture for whole response blocks. Conditioning consumes only
//! visible data. Each query has its own emission given a common latent state.
//! Training differentiates the smooth law, deployment scores the released tickets.
//! [`JointPrediction::continuous_law`] also exposes an unquantized joint law
//! for continuous responses in analytic and learned modes. Its component
//! weights and latent variables are shared across the requested block.
//!
//! The analytic offsets assume an exogenous design. Precompute causal features
//! (including each candidate's query rows) before selecting a forecast block.
//!
//! ```
//! # #![allow(deprecated)]
//! use numenomics_core::rng::{PhaseDomain, Substream};
//! use numenomics_sbi::pfn::{DeFinettiEpistemicPFN, PfnConfig, synthetic};
//!
//! let mut rng = Substream::new(42, PhaseDomain::Pilot, 0, 0);
//! let mut model = DeFinettiEpistemicPFN::new(PfnConfig::default(), &mut rng)?;
//! let mut optimizer = model.training_state();
//! model.train_batch(&[synthetic::nig(1), synthetic::nig(2)], &mut optimizer)?;
//! let frozen = model.freeze()?;
//! let task = synthetic::nig(3);
//! let fitted = frozen.condition(&task.context, &task.spec)?;
//! let joint = fitted.predict(&task.queries)?;
//! let sum = joint.linear_moments(&[1.; 4])?;
//! assert!(sum.variance.is_some());
//! # Ok::<(), numenomics_sbi::SbiError>(())
//! ```

#![allow(
    deprecated,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use crate::{SbiError, nn, pfn_kernels};
use numenomics_core::rng::{PhaseDomain, Substream};
use serde::{Deserialize, Serialize};

mod bank;
mod continuous;
mod gp;
mod law;
mod model;
mod nonlinear;
mod numerics;
mod process;
pub mod synthetic;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_v2;

pub use crate::grid::{Grid, ResponseKind};
pub use bank::{AnalyticPrediction, BankPosterior};
pub use continuous::{ContinuousComponent, EllipticalMixture};
pub use law::{JointPrediction, LinearMoments, Marginal, PredictionTable};
pub use model::{BatchStats, Conditioned, DeFinettiEpistemicPFN, FrozenPfn, TrainingState};

/// Denominator for gates and conditional rows. Marginals use its square.
pub const DYADIC_M: u64 = 1 << 24;
pub const FROZEN_SCHEMA: &str = "numenomics.frozen_pfn.v1";
const M: f64 = DYADIC_M as f64;
const GATE_WIDTH: usize = 16;
const HEAD_WIDTH: usize = 32;
type Result<T> = std::result::Result<T, SbiError>;

fn invalid(detail: &str) -> SbiError {
    SbiError::InvalidConfig {
        detail: detail.into(),
    }
}

fn numerical() -> SbiError {
    SbiError::NumericalFailure {
        detail: "non-finite or ill-conditioned PFN computation".into(),
    }
}

fn finite(x: f64) -> Result<f64> {
    x.is_finite().then_some(x).ok_or_else(numerical)
}

fn check_values(xs: &[f64]) -> Result<()> {
    if xs.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(numerical())
    }
}

fn positive(x: f64) -> bool {
    x > 0.0 && x.is_finite()
}

fn dimension(expected: usize, actual: usize) -> Result<()> {
    if expected != actual {
        return Err(SbiError::DimensionMismatch { expected, actual });
    }
    Ok(())
}

// Keep dense allocations bounded on 32-bit hosts too.
fn size(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols)
        .filter(|&n| n <= 1 << 24)
        .ok_or_else(|| invalid("PFN dense array exceeds 2^24 elements"))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PfnMode {
    #[default]
    Learned,
    Diagonal,
    Balanced,
    Analytic,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PfnConfig {
    /// One for an undisplaced state per design, otherwise an even pilot
    /// budget. Large banks can expand the budget to retain shared directions.
    /// A fully specified media node needs no further coefficient directions.
    /// Balanced mode requires a power of two and rounds any expansion up.
    pub n_states: usize,
    pub n_interior_bars: usize,
    pub grid_lo: f64,
    pub grid_hi: f64,
    pub tail_lambda_left: f64,
    pub tail_lambda_right: f64,
    pub tail_nu_left: u32,
    pub tail_nu_right: u32,
    pub hidden_dim: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub max_grad_norm: f64,
    pub mode: PfnMode,
    /// Fixed transport strength. If absent, match the analytic variance
    /// between state means on the grid 0, 1/8, ..., 1.
    pub balanced_rho: Option<f64>,
    /// Include the unquantized process law in analytic and learned predictions.
    #[serde(default = "default_true")]
    pub emit_continuous_law: bool,
}

impl Default for PfnConfig {
    fn default() -> Self {
        Self {
            n_states: 8,
            n_interior_bars: 32,
            grid_lo: -4.,
            grid_hi: 4.,
            tail_lambda_left: 1.,
            tail_lambda_right: 1.,
            tail_nu_left: 3,
            tail_nu_right: 3,
            hidden_dim: 16,
            lr: 0.003,
            weight_decay: 0.0001,
            max_grad_norm: 1.,
            mode: PfnMode::Learned,
            balanced_rho: None,
            emit_continuous_law: true,
        }
    }
}

impl PfnConfig {
    fn validate(&self) -> Result<()> {
        if self.n_states == 0
            || self.n_states > 1 << 24
            || (self.n_states != 1 && !self.n_states.is_multiple_of(2))
            || (self.mode == PfnMode::Balanced && !self.n_states.is_power_of_two())
            || !(1..=(1 << 24) - 2).contains(&self.n_interior_bars)
            || self.hidden_dim == 0
            || !positive(self.grid_hi - self.grid_lo)
            || !positive(self.tail_lambda_left)
            || !positive(self.tail_lambda_right)
            || self.tail_nu_left < 2
            || self.tail_nu_right < 2
            || !positive(self.lr)
            || !positive(self.max_grad_norm)
            || self.weight_decay < 0.
            || !self.weight_decay.is_finite()
            || self.balanced_rho.is_some_and(|x| !(0.0..=1.0).contains(&x))
        {
            return Err(invalid(
                "invalid PFN dimensions, state count, grid, tails or optimizer",
            ));
        }
        size(self.hidden_dim, self.hidden_dim)?;
        size(self.hidden_dim, self.n_interior_bars + 2)?;
        size(self.n_states, HEAD_WIDTH)?;
        self.grid(ResponseKind::Continuous).validate()
    }
}

fn default_true() -> bool {
    true
}

fn one() -> f64 {
    1.
}

/// Candidate-specific designs are aligned with context and query rows, respectively.
/// Omitted candidate priors and precisions inherit the visible defaults.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BankCandidate {
    pub prior_weight: f64,
    pub prior_mean: Vec<f64>,
    pub prior_precision_diag: Vec<f64>,
    pub prior_precision_full: Option<Vec<Vec<f64>>>,
    pub nig_a0: Option<f64>,
    pub nig_b0: Option<f64>,
    pub known_noise_sd: Option<f64>,
    pub warp_params: Vec<f64>,
    pub context_features: Vec<Vec<f64>>,
    pub query_features: Vec<Vec<f64>>,
    pub context_rel_precision: Vec<f64>,
    pub query_rel_precision: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpKernelKind {
    Rbf,
    Matern32,
}

fn default_gp_noise() -> f64 {
    0.1
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpKernelSpec {
    pub kind: GpKernelKind,
    pub length_scale: f64,
    #[serde(default = "one")]
    pub amplitude: f64,
    #[serde(default = "default_gp_noise")]
    pub noise_sd: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisibleSpec {
    pub response_kind: ResponseKind,
    pub feature_dim: usize,
    pub prior_mean: Vec<f64>,
    pub prior_precision_diag: Vec<f64>,
    pub prior_precision_full: Option<Vec<Vec<f64>>>,
    pub nig_a0: f64,
    pub nig_b0: f64,
    pub known_noise_sd: Option<f64>,
    pub prior_center: f64,
    /// Reference unit for constant contexts. Explicit absence enables the
    /// one-unit fallback. Empty contexts require a proper positive scale.
    pub prior_scale: Option<f64>,
    /// Structural linear contrast without future observation noise.
    pub latent: bool,
    /// Student observation degrees of freedom, with scale 1/sqrt(relative precision).
    pub student_nu: Option<f64>,
    /// Use timestamps when supplied, otherwise use feature coordinates.
    pub gp_kernel: Option<GpKernelSpec>,
    /// Condition stationary AR(1) innovations on the final context residual.
    pub residual_ar1: bool,
    /// Supported constraints are `unconstrained`, `positive_media`, and `simplex_donors`.
    pub effect_constraint: Option<String>,
    /// Number of trailing random-effect columns in a grouped design.
    pub pooling_group_dim: Option<usize>,
    /// Average over linear, GP, robust and eligible time-series candidates.
    pub auto_discover: Option<bool>,
    pub bank_candidates: Vec<BankCandidate>,
}

impl Default for VisibleSpec {
    fn default() -> Self {
        Self {
            response_kind: ResponseKind::Continuous,
            feature_dim: 1,
            prior_mean: vec![],
            prior_precision_diag: vec![],
            prior_precision_full: None,
            nig_a0: 2.,
            nig_b0: 1.,
            known_noise_sd: None,
            prior_center: 0.,
            prior_scale: Some(1.),
            latent: false,
            student_nu: None,
            gp_kernel: None,
            residual_ar1: false,
            effect_constraint: None,
            pooling_group_dim: None,
            auto_discover: None,
            bank_candidates: vec![],
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Context {
    pub features: Vec<Vec<f64>>,
    pub outcomes: Vec<f64>,
    #[serde(default)]
    pub rel_precision: Vec<f64>,
    #[serde(default)]
    pub group_ids: Vec<u64>,
    #[serde(default)]
    pub timestamps: Vec<f64>,
    /// Row, lag (current first), then channel.
    #[serde(default)]
    pub lag_windows: Vec<Vec<Vec<f64>>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {
    pub features: Vec<f64>,
    #[serde(default = "one")]
    pub rel_precision: f64,
    #[serde(default)]
    pub group_id: u64,
    #[serde(default)]
    pub timestamp: f64,
    #[serde(default)]
    pub lag_windows: Vec<Vec<f64>>,
    #[serde(default)]
    pub policy_lag_windows: Vec<Vec<f64>>,
    /// Distinct named events receive order-independent substreams. Deduplicate
    /// repeated references before prediction. Anonymous rows are fresh replicates.
    #[serde(default)]
    pub event_id: Option<u64>,
}

impl Query {
    #[must_use]
    pub fn new(features: Vec<f64>) -> Self {
        Self {
            features,
            rel_precision: 1.,
            group_id: 0,
            timestamp: 0.,
            lag_windows: vec![],
            policy_lag_windows: vec![],
            event_id: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingTask {
    pub spec: VisibleSpec,
    pub context: Context,
    pub queries: Vec<Query>,
    pub outcomes: Vec<f64>,
}

/// Raw response = shift + scale * grid coordinate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResponseScale {
    pub shift: f64,
    pub scale: f64,
    pub unit_fallback: bool,
}

impl ResponseScale {
    /// Fit using just the observed labels. Sort for bitwise row invariance
    /// and rescale deviations before squaring to avoid overflow.
    ///
    /// # Errors
    /// Rejects nonfinite data and empty contexts without a proper prior scale.
    pub fn fit(outcomes: &[f64], spec: &VisibleSpec) -> Result<Self> {
        check_values(outcomes)?;
        if spec.response_kind == ResponseKind::Bernoulli {
            if outcomes.iter().any(|&v| !matches!(v, 0.0 | 1.0)) {
                return Err(invalid("binary outcomes must be 0 or 1"));
            }
            return Ok(Self {
                shift: 0.,
                scale: 1.,
                unit_fallback: false,
            });
        }
        if !spec.prior_center.is_finite() || spec.prior_scale.is_some_and(|s| !positive(s)) {
            return Err(invalid("invalid prior center or scale"));
        }
        if outcomes.is_empty() {
            return Ok(Self {
                shift: spec.prior_center,
                scale: spec
                    .prior_scale
                    .ok_or_else(|| invalid("empty context needs a prior scale"))?,
                unit_fallback: false,
            });
        }
        let mut y = outcomes.to_vec();
        y.sort_unstable_by(f64::total_cmp);
        let last = y[y.len() - 1];
        if y[0] >= last {
            return Ok(Self {
                shift: y[0],
                scale: spec.prior_scale.unwrap_or(1.),
                unit_fallback: spec.prior_scale.is_none(),
            });
        }
        let mid = y[0].midpoint(last);
        let radius = (last - mid).max(mid - y[0]);
        let n = y.len() as f64;
        let delta = y.iter().map(|v| (v - mid) / radius).sum::<f64>() / n;
        let shift = finite(delta.mul_add(radius, mid))?;
        let scale = radius
            * (y.iter()
                .map(|v| ((v - mid) / radius - delta).powi(2))
                .sum::<f64>()
                / n)
                .sqrt();
        if !positive(scale) {
            return Err(numerical());
        }
        Ok(Self {
            shift,
            scale,
            unit_fallback: false,
        })
    }

    fn standardize(self, y: f64) -> Result<f64> {
        finite((y - self.shift) / self.scale)
    }
    fn restore(self, u: f64) -> Result<f64> {
        finite(self.scale.mul_add(u, self.shift))
    }
}

// Only actual context rows participate in either signed or normalized attention.
fn attention_keys(query: usize, context: usize, queries: usize) -> impl Iterator<Item = usize> {
    let c = context as u64;
    (0..context).filter(move |&i| {
        pfn_kernels::context_key(c + query as u64, i as u64, c, c + queries as u64)
    })
}

fn anchor(prefix: &[u64]) -> Result<Vec<u64>> {
    let k = prefix.len().saturating_sub(1) as u64;
    if k == 0 || k > DYADIC_M {
        return Err(invalid("invalid dyadic CDF length"));
    }
    let mut lo = 0;
    prefix
        .windows(2)
        .enumerate()
        .map(|(i, pair)| {
            let i = i as u64;
            if !pfn_kernels::prefix_step(i, k, pair[0], pair[1]) {
                return Err(invalid("invalid dyadic CDF prefix"));
            }
            let hi = pfn_kernels::positive_endpoint(i + 1, k, pair[1]);
            let count = pfn_kernels::mass_delta(lo, hi);
            lo = hi;
            if count == 0 {
                Err(invalid("empty ticket range"))
            } else {
                Ok(count)
            }
        })
        .collect()
}

// Accumulate numerator and denominator in identical order. The last raw
// prefix is an explicit sentinel, even when some exponentials underflow.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn quantize(weights: &[f64]) -> Result<Vec<u64>> {
    let total: f64 = weights.iter().sum();
    if !positive(total) || weights.iter().any(|&x| x < 0.) {
        return Err(numerical());
    }
    let mut prefix = vec![0];
    let mut sum = 0.;
    for &w in weights.iter().take(weights.len() - 1) {
        sum += w;
        let scaled = (sum / total) * M;
        if !(0.0..=M).contains(&scaled) {
            return Err(numerical());
        }
        prefix.push(scaled.floor() as u64);
    }
    prefix.push(DYADIC_M);
    anchor(&prefix)
}

fn ticket(counts: &[u64], rng: &mut Substream) -> Result<usize> {
    let t = u64::from(rng.next_u32() >> 8);
    let mut lo = 0;
    for (i, &count) in counts.iter().enumerate() {
        let hi = lo + count;
        if pfn_kernels::owns_ticket(lo, hi, t) {
            return Ok(i);
        }
        lo = hi;
    }
    Err(invalid("unowned PFN ticket"))
}

/// Exact transportation of a dyadic marginal into equally likely state rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalancedCoupling {
    pub rho: f64,
}

impl BalancedCoupling {
    /// # Errors
    /// Requires a positive dyadic marginal and a power-of-two number of finite scores.
    pub fn table(self, counts: &[u64], scores: &[f64]) -> Result<Vec<Vec<u64>>> {
        balanced_coupling_table(counts, scores, self.rho)
    }
}

/// Return state rows in *original* state order. Equal scores break ties by ID.
///
/// # Errors
/// Rejects invalid counts, strengths, state counts or nonfinite scores.
pub fn balanced_coupling_table(counts: &[u64], scores: &[f64], rho: f64) -> Result<Vec<Vec<u64>>> {
    transport(counts, scores, rho, DYADIC_M)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn transport(counts: &[u64], scores: &[f64], rho: f64, denominator: u64) -> Result<Vec<Vec<u64>>> {
    let r = scores.len();
    let rows = r as u64;
    size(r, counts.len())?;
    if r == 0
        || !denominator.is_multiple_of(rows)
        || !(0.0..=1.0).contains(&rho)
        || counts.contains(&0)
        || checked_sum(counts) != Some(denominator)
    {
        return Err(invalid("invalid balanced transport inputs"));
    }
    check_values(scores)?;
    let mut order: Vec<_> = (0..r).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let weights: Vec<_> = counts
        .iter()
        .map(|&d| (rho * ((d - 1) as f64)).floor() as u64)
        .collect();
    let width: u64 = weights.iter().sum();
    let mut result = vec![vec![0; counts.len()]; r];
    for (s, &state) in order.iter().enumerate() {
        let start = s as u64 * width;
        let mut left = 0;
        for (i, &w) in weights.iter().enumerate() {
            let right = left + rows * w;
            let overlap = right.min(start + width).saturating_sub(left.max(start));
            result[state][i] = counts[i] - w + overlap;
            left = right;
        }
    }
    Ok(result)
}

fn checked_sum(masses: &[u64]) -> Option<u64> {
    masses.iter().try_fold(0u64, |sum, &v| sum.checked_add(v))
}

/// Threshold for one maximum interval violation per independent trajectory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrajectoryCalibrator {
    pub alpha_tickets: u64,
    pub rank: u64,
    pub threshold: f64,
}

impl TrajectoryCalibrator {
    /// # Errors
    /// Requires a valid miscoverage level and a nonempty finite calibration sample.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn fit(scores: &[f64], alpha: f64) -> Result<Self> {
        let n = scores.len() as u64;
        if !(0.0..1.0).contains(&alpha) || n == 0 || n >= 1 << 32 {
            return Err(invalid(
                "invalid trajectory calibration level or sample size",
            ));
        }
        check_values(scores)?;
        let a = (alpha * M).floor() as u64;
        let rank = if a == 0 {
            n + 1
        } else {
            pfn_kernels::conformal_rank(n, a)
        };
        if rank == 0 {
            return Err(invalid("invalid conformal rank"));
        }
        let threshold = if rank > n {
            f64::INFINITY
        } else {
            let mut sorted = scores.to_vec();
            sorted.sort_unstable_by(f64::total_cmp);
            sorted[rank as usize - 1]
        };
        Ok(Self {
            alpha_tickets: a,
            rank,
            threshold,
        })
    }

    /// Maximum signed distance outside the central marginal intervals.
    ///
    /// # Errors
    /// Requires an open level, valid responses and matching block dimensions.
    pub fn score(joint: &JointPrediction, y: &[f64], alpha: f64) -> Result<f64> {
        dimension(joint.table().n_queries, y.len())?;
        check_values(y)?;
        if !(alpha > 0. && alpha < 1.) {
            return Err(invalid("invalid interval level"));
        }
        let mut worst = f64::NEG_INFINITY;
        for (j, &value) in y.iter().enumerate() {
            let m = joint.marginal(j)?;
            worst = worst
                .max(m.quantile(alpha / 2.)? - value)
                .max(value - m.quantile(1. - alpha / 2.)?);
        }
        finite(worst)
    }

    #[must_use]
    pub fn accepts(self, score: f64) -> bool {
        score.is_finite() && score <= self.threshold
    }
}

/// The claim covers exactly the listed finite events, conditional on the
/// caller's independently established target masses and evidence bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PfnCertResult {
    VerifiedFiniteEvents,
    InvalidWitness,
    UnsupportedScale,
    InsufficientBound,
}

/// One entry per response bin in canonical order, bound to an external
/// context/model/partition identifier. Never trust a supplied residual sum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FiniteEventWitness<'a> {
    pub binding: &'a str,
    pub indices: &'a [usize],
    pub target: &'a [u64],
    pub released: &'a [u64],
    pub target_total: u64,
    pub released_total: u64,
}

/// Independently justified bounds on the retained and omitted evidence,
/// expressed in a common integer unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvidenceBounds {
    pub retained_lower: u64,
    pub omitted_upper: u64,
}

fn gcd(mut x: u64, mut y: u64) -> u64 {
    while y != 0 {
        (x, y) = (y, x % y);
    }
    x
}

/// Compare a witness to independently computed masses and an exact rational
/// tolerance. Reduction cancels only common factors, never rounds a marginal.
/// With omitted families compare (D L + 2 S Z U) / (2 S Z (L + U)).
#[must_use]
pub fn verify_finite_events(
    binding: &str,
    target: &[u64],
    released: &[u64],
    witness: &FiniteEventWitness<'_>,
    tolerance: (u64, u64),
    bounds: Option<EvidenceBounds>,
) -> PfnCertResult {
    use PfnCertResult::{
        InsufficientBound, InvalidWitness, UnsupportedScale, VerifiedFiniteEvents,
    };
    let (a, b) = tolerance;
    if binding.is_empty()
        || binding != witness.binding
        || target != witness.target
        || released != witness.released
        || target.len() != released.len()
        || !witness.indices.iter().copied().eq(0..target.len())
        || witness.target_total == 0
        || witness.released_total == 0
        || checked_sum(target) != Some(witness.target_total)
        || checked_sum(released) != Some(witness.released_total)
        || b == 0
        || a > b
        || bounds.is_some_and(|e| e.retained_lower == 0)
    {
        return InvalidWitness;
    }
    let g = target.iter().copied().fold(witness.target_total, gcd);
    let h = released.iter().copied().fold(witness.released_total, gcd);
    let z = witness.target_total / g;
    let s = witness.released_total / h;
    if z > DYADIC_M || s > DYADIC_M || b > 32767 {
        return UnsupportedScale;
    }
    let mut d = 0u64;
    let cap = 2 * s * z;
    for (&n, &q) in target.iter().zip(released) {
        let term = pfn_kernels::tv_term(n / g, q / h, z, s);
        if term > cap {
            return InvalidWitness;
        }
        let Some(next) = d.checked_add(term).filter(|&v| v <= cap) else {
            return InvalidWitness;
        };
        d = next;
    }
    if !pfn_kernels::tv_accept(d, z, s, a, b) {
        return InsufficientBound;
    }
    if let Some(e) = bounds {
        // Rearranged so both products are bounded by (2^49 * 32767) * u64::MAX.
        let slack = a * cap - b * d;
        if u128::from(slack) * u128::from(e.retained_lower)
            < u128::from((b - a) * cap) * u128::from(e.omitted_upper)
        {
            return InsufficientBound;
        }
    }
    VerifiedFiniteEvents
}
