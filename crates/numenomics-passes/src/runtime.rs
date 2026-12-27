//! Data-load sufficient statistics, fast reduced-space evaluator (`Posterior`/`Evaluator`),
//! and exact Gaussian conditional reconstruction kernel `K(q, seed)` for Gate 2.

use crate::plan::{CompiledPlan, resolve_dim_len};
use numenomics_cert::{CertWitness, ObsIndexSpec, ObsScaleSpec, classify_obs_scale};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::cholesky_in_place;
use numenomics_core::special::{
    HALF_LN_2PI, LN_PI, digamma, lgamma, log_sum_exp, sigmoid, softplus,
};
use numenomics_model::{
    Atom, BijectorKind, DimId, DistFamily, Draw, Evaluator, ExprId, ExprKind, FactorId, FactorKind,
    Facts, FaultKind, Layout, Literal, Outcome, Posterior, SourceSpan, Support, VarId, VarLayout,
};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{LN_2, PI};

/// Bound concrete data for executing a [`CompiledPlan`].
#[derive(Debug, Clone, Default)]
pub struct BoundData {
    /// Concrete sizes of dynamic dimensions.
    pub dim_sizes: BTreeMap<String, usize>,
    /// Real-valued data arrays keyed by variable name.
    pub reals: BTreeMap<String, Vec<f64>>,
    /// Integer / `IndexMap` data arrays keyed by variable name.
    pub ints: BTreeMap<String, Vec<i64>>,
}

impl BoundData {
    /// Creates an empty data bundle.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dim_sizes: BTreeMap::new(),
            reals: BTreeMap::new(),
            ints: BTreeMap::new(),
        }
    }

    /// Binds a dynamic dimension size.
    #[must_use]
    pub fn with_dim(mut self, name: impl Into<String>, size: usize) -> Self {
        self.dim_sizes.insert(name.into(), size);
        self
    }

    /// Binds real data values.
    #[must_use]
    pub fn with_reals(mut self, name: impl Into<String>, vals: Vec<f64>) -> Self {
        self.reals.insert(name.into(), vals);
        self
    }

    /// Binds `usize` `IndexMap` entries.
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn with_indices(mut self, name: impl Into<String>, indices: &[usize]) -> Self {
        self.ints
            .insert(name.into(), indices.iter().map(|&i| i as i64).collect());
        self
    }

    /// Binds integer data values (e.g., binary `0`/`1` or count observations).
    #[must_use]
    pub fn with_ints(mut self, name: impl Into<String>, vals: Vec<i64>) -> Self {
        self.ints.insert(name.into(), vals);
        self
    }
}

/// Centered weighted sufficient statistics of independent `y_i ~ normal(m, s_i)` with common `m`.
///
/// The mean is held as `anchor + offset`, where `anchor` is the first observation. All sums run
/// over `y_i - anchor`, so data with a large common level lose no digits to it.
#[derive(Debug, Clone, Copy, Default)]
struct CenteredStats {
    /// Observation count `n`.
    count: usize,
    /// Total precision `W = ∑ s_i^-2`.
    weight: f64,
    /// First observation, the origin of `offset`.
    anchor: f64,
    /// Weighted mean of `y_i - anchor`.
    offset: f64,
    /// Weighted scatter `S = ∑ s_i^-2 (y_i - ȳ)^2` about the weighted mean.
    scatter: f64,
    /// Log-scale sum `D = ∑ ln s_i`.
    log_scale: f64,
}

/// Marginal log-density of one group and its partials.
#[derive(Debug, Clone, Copy, Default)]
struct GroupMarginal {
    logp: f64,
    d_mu: f64,
    d_tau: f64,
    d_sigma: f64,
}

impl CenteredStats {
    /// Adds observation `y` with scale `sd` (West's update of the weighted mean and scatter).
    fn push(&mut self, y: f64, sd: f64) -> Result<(), String> {
        if !y.is_finite() {
            return Err(format!("non-finite observation {y}"));
        }
        let old_weight = self.weight;
        let w = 1.0 / (sd * sd);
        let weight = old_weight + w;
        if sd <= 0.0 || w <= 0.0 || !weight.is_finite() {
            return Err(format!(
                "observation scale {sd} must be positive with a finite, nonzero precision"
            ));
        }
        if self.count == 0 {
            self.anchor = y;
        }
        let delta = (y - self.anchor) - self.offset;
        let frac = w / weight;
        self.offset += delta * frac;
        // Order-invariant non-negative weighted scatter increment (avoids catastrophic
        // cancellation when `w >> old_weight` rounds `y - mean` to zero).
        self.scatter += old_weight * frac * delta * delta;
        self.weight = weight;
        self.log_scale += sd.ln();
        self.count += 1;
        Ok(())
    }

    /// `ȳ - mu`, or `0` without observations.
    fn mean_minus(&self, mu: f64) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            (self.anchor - mu) + self.offset
        }
    }

    #[allow(clippy::cast_precision_loss)]
    const fn n(&self) -> f64 {
        self.count as f64
    }

    /// `∑ ln normal(y_i | mu, sigma s_i)` and its partials in `mu` and `sigma`.
    fn log_density(&self, mu: f64, sigma: f64) -> GroupMarginal {
        self.marginal(mu, 0.0, sigma)
    }

    /// `ln ∫ normal(a | mu, tau) ∏ normal(y_i | a, sigma s_i) da` and its exact partials.
    ///
    /// With `W`, `S`, `D` taken at `sigma`, `v = 1 + tau² W` and `d = ȳ - mu`, the value is
    /// `-n/2 ln 2π - D - ½ ln v - ½ (S + W d² / v)`. An empty group contributes exactly `0`.
    fn marginal(&self, mu: f64, tau: f64, sigma: f64) -> GroupMarginal {
        if self.count == 0 {
            return GroupMarginal::default();
        }
        let inv_sig2 = 1.0 / (sigma * sigma);
        let weight = self.weight * inv_sig2;
        let scatter = self.scatter * inv_sig2;
        let spread = tau * tau * weight;
        // Precision of `ȳ` around `mu`: `1 / (tau² + 1/W)`.
        let precision = weight / (1.0 + spread);
        let d = self.mean_minus(mu);
        let quad = precision * d * d;
        GroupMarginal {
            logp: -self.n() * (HALF_LN_2PI + sigma.ln())
                - self.log_scale
                - 0.5 * (spread.ln_1p() + scatter + quad),
            d_mu: precision * d,
            d_tau: tau * precision * (quad - 1.0),
            d_sigma: (tau * tau * precision + scatter + quad / (1.0 + spread) - self.n()) / sigma,
        }
    }

    /// Mean and sd of the latent `a | y`; the prior `(mu, tau)` itself without observations.
    fn conditional(&self, mu: f64, tau: f64, sigma: f64) -> (f64, f64) {
        if self.count == 0 {
            return (mu, tau);
        }
        let inv_sig2 = 1.0 / (sigma * sigma);
        let weight = self.weight * inv_sig2;
        let spread = tau * tau * weight;
        if spread >= 1.0 {
            // Anchor at the observation mean `ȳ` when data precision dominates prior
            // precision so `mu + shrink * (ȳ - mu)` cannot cancel `ȳ` against `mu`.
            let y_bar = self.anchor + self.offset;
            let mean = y_bar + (mu - y_bar) / (1.0 + spread);
            let sd = 1.0 / (weight + 1.0 / (tau * tau)).sqrt();
            (mean, sd)
        } else {
            let shrink = spread / (1.0 + spread);
            (
                mu + shrink * self.mean_minus(mu),
                tau / (1.0 + spread).sqrt(),
            )
        }
    }
}

/// Data-bound eliminated `BlockDiag` Gaussian block.
#[derive(Debug, Clone)]
struct BlockSuffStats {
    eliminated_name: String,
    /// Per-group statistics. Known scales are folded in; a shared scale is not.
    groups: Vec<CenteredStats>,
    /// Prior mean binding (scalar var index in reduced layout, or constant).
    prior_mean: ScalarParamRef,
    /// Prior sd binding.
    prior_sd: ScalarParamRef,
    /// Shared observation sd multiplying the scales in `groups` (`1` if those are known).
    obs_sd: ScalarParamRef,
}

impl BlockSuffStats {
    /// Resolves `(mu, tau, sigma)`, or `None` if a scale is not strictly positive.
    fn hyperparameters(&self, theta: &[f64]) -> Option<(f64, f64, f64)> {
        let tau = self.prior_sd.eval(theta);
        let sigma = self.obs_sd.eval(theta);
        (tau > 0.0 && sigma > 0.0).then(|| (self.prior_mean.eval(theta), tau, sigma))
    }
}

/// Observation scale resolved at data load.
#[derive(Debug, Clone)]
enum ObsScale {
    /// One scalar for all observations.
    Shared(ScalarParamRef),
    /// Known strictly positive scale `s_i` of each observation.
    Known(Vec<f64>),
}

#[derive(Debug, Clone, Copy)]
enum ScalarParamRef {
    Const(f64),
    StateIdx(usize),
}

impl ScalarParamRef {
    fn eval(self, theta: &[f64]) -> f64 {
        match self {
            Self::Const(c) => c,
            Self::StateIdx(i) => theta[i],
        }
    }

    fn add_grad(self, grad: f64, g_theta: &mut [f64]) {
        if let Self::StateIdx(i) = self {
            g_theta[i] += grad;
        }
    }

    /// Partial with respect to this argument, computed only if it is a state variable.
    fn partial(self, f: impl FnOnce() -> f64) -> f64 {
        match self {
            Self::Const(_) => 0.0,
            Self::StateIdx(_) => f(),
        }
    }
}

/// Surviving prior factor on reduced state variables (scalar, broadcast, or vector).
#[derive(Debug, Clone)]
enum PriorKind {
    /// Scalar distribution applied elementwise over `[c_offset .. c_offset + c_len]`.
    Elementwise(Vec<ScalarParamRef>),
    /// `dirichlet(alpha)` on a `Simplex(K)` variable.
    Dirichlet(Vec<f64>),
    /// `lkj_corr_chol(eta)` kernel on a `CholCorr(K)` variable.
    LkjCorrChol { dim: usize, eta: f64 },
}

#[derive(Debug, Clone)]
struct PriorFactor {
    c_offset: usize,
    c_len: usize,
    family: DistFamily,
    kind: PriorKind,
    span: SourceSpan,
}

/// Typed Pass 6 bijector transform for a surviving state variable.
#[derive(Debug, Clone, Copy)]
enum VarBijector {
    Identity,
    LowerExp(f64),
    UpperNegExp(f64),
    IntervalLogit(f64, f64),
    OrderedExp { dim: usize },
    Simplex { rows: usize, dim: usize },
    ZeroSum { dim: usize },
    CholCorr { dim: usize },
}

impl VarBijector {
    const fn unconstrained_len(self, constrained_len: usize) -> usize {
        match self {
            Self::Identity
            | Self::OrderedExp { .. }
            | Self::LowerExp(_)
            | Self::UpperNegExp(_)
            | Self::IntervalLogit(_, _) => constrained_len,
            Self::Simplex { rows, dim } => rows * dim.saturating_sub(1),
            Self::ZeroSum { dim } => dim.saturating_sub(1),
            Self::CholCorr { dim } => dim * dim.saturating_sub(1) / 2,
        }
    }

    fn forward(self, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
        match self {
            Self::Identity => {
                x_out.copy_from_slice(u);
                Ok(0.0)
            }
            Self::LowerExp(lo) => {
                let mut log_jac = 0.0;
                for (&ui, xi) in u.iter().zip(x_out.iter_mut()) {
                    *xi = lo + ui.exp();
                    log_jac += ui;
                }
                Ok(log_jac)
            }
            Self::UpperNegExp(hi) => {
                let mut log_jac = 0.0;
                for (&ui, xi) in u.iter().zip(x_out.iter_mut()) {
                    *xi = hi - ui.exp();
                    log_jac += ui;
                }
                Ok(log_jac)
            }
            Self::IntervalLogit(lo, hi) => {
                let width = hi - lo;
                if width <= 0.0 || !width.is_finite() {
                    return Err("interval bijector requires hi > lo".into());
                }
                let ln_width = width.ln();
                let mut log_jac = 0.0;
                for (&val, xi) in u.iter().zip(x_out.iter_mut()) {
                    *xi = lo + width * sigmoid(val);
                    log_jac += ln_width - softplus(-val) - softplus(val);
                }
                Ok(log_jac)
            }
            Self::OrderedExp { dim } => ordered_forward(dim, u, x_out),
            Self::Simplex { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                let mut log_jac = 0.0;
                for row in 0..rows {
                    log_jac += simplex_forward(
                        dim,
                        &u[row * u_row..(row + 1) * u_row],
                        &mut x_out[row * dim..(row + 1) * dim],
                    )?;
                }
                Ok(log_jac)
            }
            Self::ZeroSum { dim } => {
                zero_sum_forward(dim, u, x_out);
                Ok(0.0)
            }
            Self::CholCorr { dim } => chol_corr_forward(dim, u, x_out),
        }
    }

    fn inverse(self, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
        match self {
            Self::Identity => {
                u_out.copy_from_slice(x);
                Ok(())
            }
            Self::LowerExp(lo) => {
                for (&xi, ui) in x.iter().zip(u_out.iter_mut()) {
                    let diff = xi - lo;
                    if diff <= 0.0 || !diff.is_finite() {
                        return Err(format!("LowerExp inverse: value {xi} <= {lo}"));
                    }
                    *ui = diff.ln();
                }
                Ok(())
            }
            Self::UpperNegExp(hi) => {
                for (&xi, ui) in x.iter().zip(u_out.iter_mut()) {
                    let diff = hi - xi;
                    if diff <= 0.0 || !diff.is_finite() {
                        return Err(format!("UpperNegExp inverse: value {xi} >= {hi}"));
                    }
                    *ui = diff.ln();
                }
                Ok(())
            }
            Self::IntervalLogit(lo, hi) => {
                let width = hi - lo;
                if width <= 0.0 {
                    return Err("interval bijector requires hi > lo".into());
                }
                for (&xi, ui) in x.iter().zip(u_out.iter_mut()) {
                    if xi <= lo || xi >= hi || !xi.is_finite() {
                        return Err(format!(
                            "IntervalLogit inverse: value {xi} outside ({lo}, {hi})"
                        ));
                    }
                    let prob = (xi - lo) / width;
                    *ui = (prob / (1.0 - prob)).ln();
                }
                Ok(())
            }
            Self::OrderedExp { dim } => ordered_inverse(dim, x, u_out),
            Self::Simplex { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                for row in 0..rows {
                    simplex_inverse(
                        dim,
                        &x[row * dim..(row + 1) * dim],
                        &mut u_out[row * u_row..(row + 1) * u_row],
                    )?;
                }
                Ok(())
            }
            Self::ZeroSum { dim } => zero_sum_inverse(dim, x, u_out),
            Self::CholCorr { dim } => chol_corr_inverse(dim, x, u_out),
        }
    }

    fn vjp(self, u: &[f64], x: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
        match self {
            Self::Identity => {
                grad_u_out.copy_from_slice(grad_x);
            }
            Self::LowerExp(_) => {
                for ((&ui, &gx), gu) in u.iter().zip(grad_x).zip(grad_u_out.iter_mut()) {
                    *gu = gx * ui.exp() + 1.0;
                }
            }
            Self::UpperNegExp(_) => {
                for ((&ui, &gx), gu) in u.iter().zip(grad_x).zip(grad_u_out.iter_mut()) {
                    *gu = -gx * ui.exp() + 1.0;
                }
            }
            Self::IntervalLogit(lo, hi) => {
                let width = hi - lo;
                for ((&ui, &gx), gu) in u.iter().zip(grad_x).zip(grad_u_out.iter_mut()) {
                    let sig = sigmoid(ui);
                    *gu = gx * width * sig * (1.0 - sig) + (1.0 - 2.0 * sig);
                }
            }
            Self::OrderedExp { dim } => ordered_vjp(dim, u, grad_x, grad_u_out),
            Self::Simplex { rows, dim } => {
                let u_row = dim.saturating_sub(1);
                for row in 0..rows {
                    simplex_vjp(
                        dim,
                        &u[row * u_row..(row + 1) * u_row],
                        &grad_x[row * dim..(row + 1) * dim],
                        &mut grad_u_out[row * u_row..(row + 1) * u_row],
                    );
                }
            }
            Self::ZeroSum { dim } => zero_sum_transpose(dim, grad_x, grad_u_out),
            Self::CholCorr { dim } => chol_corr_vjp(dim, u, x, grad_x, grad_u_out),
        }
    }
}

/// Mapping between unconstrained sampling coordinates `q` and constrained state `theta`.
#[derive(Debug, Clone)]
struct VarStorage {
    name: String,
    c_offset: usize,
    c_len: usize,
    u_offset: usize,
    u_len: usize,
    bijector: VarBijector,
}

/// Pass 5 non-centered hierarchical Gaussian block (`theta[g] = loc + scale * z[g]`).
#[derive(Debug, Clone)]
struct NonCenterBlock {
    centered_name: String,
    z_offset: usize,
    group_count: usize,
    loc: ScalarParamRef,
    scale: ScalarParamRef,
}

/// Observation likelihood term referencing a non-centered latent vector `theta`.
#[derive(Debug, Clone)]
struct NonCenterObsFactor {
    block_idx: usize,
    family: DistFamily,
    /// Per-observation group index into `block_idx`'s plate.
    group_idx: Vec<usize>,
    /// Per-observation response value (`f64`).
    y: Vec<f64>,
    /// Observation sd (present exactly for `DistFamily::Normal`).
    obs_sd: Option<ObsScale>,
    span: SourceSpan,
}

/// Emission scale source for a Pass 3 marginalized HMM block.
#[derive(Debug, Clone)]
enum HmmSigmaRef {
    /// Latent parameter in constrained state vector `theta`.
    State { offset: usize, per_state: bool },
    /// Observed/fixed data values.
    Data { values: Vec<f64>, per_state: bool },
}

impl HmmSigmaRef {
    fn eval(&self, theta: &[f64], state_idx: usize) -> f64 {
        match self {
            Self::State { offset, per_state } => {
                if *per_state {
                    theta[*offset + state_idx]
                } else {
                    theta[*offset]
                }
            }
            Self::Data { values, per_state } => {
                if *per_state {
                    values[state_idx]
                } else {
                    values[0]
                }
            }
        }
    }

    fn add_grad(&self, state_idx: usize, grad: f64, g_theta: &mut [f64]) {
        if let Self::State { offset, per_state } = self {
            let idx = if *per_state {
                *offset + state_idx
            } else {
                *offset
            };
            g_theta[idx] += grad;
        }
    }
}

/// Data-bound Pass 3 marginalized HMM block (`forward algorithm` + `FFBS`).
#[derive(Debug, Clone)]
struct HmmBlock {
    discrete_name: String,
    time_len: usize,
    state_count: usize,
    pi_offset: usize,
    trans_offset: usize,
    mu_offset: usize,
    sigma: HmmSigmaRef,
    y: Vec<f64>,
}

/// Data-bound iid scalar Normal observation block (`observe y[i] ~ normal(mu, sigma)`)
/// compressed to O(1) centered sufficient statistics.
#[derive(Debug, Clone)]
struct IidNormalObs {
    stats: CenteredStats,
    mu: ScalarParamRef,
    sigma: ScalarParamRef,
}

/// Precomputed data-load sufficient statistics for one eliminated multivariate
/// `BlockDiag(k)` varying-slopes Gaussian block.
#[derive(Debug, Clone)]
struct BlockDiagMvStats {
    eliminated_name: String,
    group_count: usize,
    feature_dim: usize,
    /// Per-group observation counts `n_g` (length `group_count`).
    n_g: Vec<usize>,
    /// Per-group symmetric `K × K` design Gram matrices `X_g^T X_g` (row-major,
    /// length `group_count * K * K`).
    gram_xx: Vec<f64>,
    /// Per-group `K`-vectors `X_g^T y_g` (length `group_count * K`).
    cross_xy: Vec<f64>,
    /// Per-group scalar sums of squares `y_g^T y_g` (length `group_count`).
    sum_sq_y: Vec<f64>,
    /// Offset of `mu: real[K]` in constrained state vector `theta`.
    mu_offset: usize,
    /// Optional offset of `tau: positive[K]` in constrained state vector `theta`.
    tau_offset: Option<usize>,
    /// Optional offset of `l_omega: chol_corr[K]` in constrained state vector `theta`.
    chol_corr_offset: Option<usize>,
    /// Offset of scalar `sigma: positive` in constrained state vector `theta`.
    sigma_offset: usize,
}

/// Data-bound reduced posterior produced by Gate 2 (`10,003 → 3 → 10,003`),
/// Gate 4 Pass 5 automatic non-centering, Gate 7 Pass 3 HMM marginalization,
/// and Gate 8 Pass 4 multivariate `BlockDiag(k)` varying-slopes elimination.
///
/// Implements [`Posterior`], evaluating the exact reduced marginal log-density
/// (or non-centered joint log-density) and exact analytic gradient, and
/// reconstructing all eliminated or non-centered coordinates via `K(q, seed)`.
#[derive(Debug, Clone)]
pub struct ReducedPosterior {
    plan: CompiledPlan,
    layout: Layout,
    constrained_dim: usize,
    facts: Facts,
    storage: Vec<VarStorage>,
    priors: Vec<PriorFactor>,
    iid_normal_obs: Vec<IidNormalObs>,
    hmm_blocks: Vec<HmmBlock>,
    blocks: Vec<BlockSuffStats>,
    mv_blocks: Vec<BlockDiagMvStats>,
    nc_blocks: Vec<NonCenterBlock>,
    nc_obs: Vec<NonCenterObsFactor>,
}

impl ReducedPosterior {
    /// Binds concrete data to `plan`, computing Pass 2 sufficient statistics once
    /// and validating all `IndexMap` bounds at data load (RFC §8 Rule 4).
    ///
    /// # Errors
    /// Returns an error string if required data bindings are missing, shapes mismatch,
    /// any bijector/support is unsupported, any `IndexMap` entry is out of bounds, or any
    /// surviving factor (or modifier on one) has no evaluator. No factor is ever skipped.
    #[allow(clippy::too_many_lines)]
    pub fn bind(plan: CompiledPlan, data: &BoundData) -> Result<Self, String> {
        let mut vars = Vec::new();
        let mut storage = Vec::new();
        let mut var_c_offset_map: BTreeMap<VarId, usize> = BTreeMap::new();
        let mut var_storage_map: BTreeMap<VarId, usize> = BTreeMap::new();
        let mut c_offset = 0usize;
        let mut u_offset = 0usize;

        let nc_z_ids: Vec<VarId> = plan
            .non_centerings
            .iter()
            .map(|nc| nc.non_centered_var)
            .collect();
        let nc_std_prior_ids: Vec<FactorId> = plan
            .non_centerings
            .iter()
            .map(|nc| nc.std_prior_factor_id)
            .collect();

        let unconstrained = plan.optimize >= 6;
        let bijector_map: BTreeMap<VarId, &BijectorKind> = plan
            .bijectors
            .iter()
            .map(|bt| (bt.var, &bt.bijector))
            .collect();

        for v in &plan.post_constrained.state_vars {
            let shape: Vec<usize> =
                v.ty.dims
                    .iter()
                    .map(|&d| resolve_dim_len(&plan.model, d, &data.dim_sizes))
                    .collect();
            let c_len: usize = shape
                .iter()
                .product::<usize>()
                .max(usize::from(shape.is_empty()));

            let bijector = if !unconstrained || nc_z_ids.contains(&v.id) {
                if c_len != 1 && !nc_z_ids.contains(&v.id) {
                    return Err(format!(
                        "ReducedPosterior does not support unconstrained vector parameter `{}` (len {c_len}) without a Pass 6 bijector",
                        v.name
                    ));
                }
                VarBijector::Identity
            } else if let Some(&bij_kind) = bijector_map.get(&v.id) {
                resolve_var_bijector(&plan, data, &v.name, c_len, bij_kind)?
            } else if matches!(v.ty.support, Support::Real | Support::Finite(_)) {
                if c_len != 1 && v.ty.support != Support::Real {
                    return Err(format!(
                        "ReducedPosterior currently supports scalar surviving params, unconstrained Real vectors, Pass 5 non-centered vectors, or Pass 6 vector bijectors; `{}` has len {c_len}",
                        v.name
                    ));
                }
                VarBijector::Identity
            } else {
                return Err(format!(
                    "ReducedPosterior does not yet support bijector for `{}` ({:?})",
                    v.name, v.ty.support
                ));
            };

            let u_len = bijector.unconstrained_len(c_len);
            var_c_offset_map.insert(v.id, c_offset);
            var_storage_map.insert(v.id, storage.len());
            storage.push(VarStorage {
                name: v.name.clone(),
                c_offset,
                c_len,
                u_offset,
                u_len,
                bijector,
            });
            vars.push(VarLayout {
                name: v.name.clone(),
                dims: v.ty.dims.clone(),
                shape,
                offset: u_offset,
                len: u_len,
            });
            c_offset += c_len;
            u_offset += u_len;
        }

        let constrained_dim = c_offset;
        let layout = Layout {
            vars,
            total_dim: u_offset,
            unconstrained,
        };

        // Build Pass 5 non-centered block descriptors
        let mut nc_blocks = Vec::with_capacity(plan.non_centerings.len());
        let mut nc_centered_to_idx: BTreeMap<VarId, usize> = BTreeMap::new();
        for (b_idx, nc) in plan.non_centerings.iter().enumerate() {
            let group_count = resolve_dim_len(&plan.model, nc.plate_dim, &data.dim_sizes);
            let z_offset = var_c_offset_map[&nc.non_centered_var];
            let loc = resolve_scalar_expr(&plan, nc.loc, &var_c_offset_map, data)?;
            let scale = resolve_scalar_expr(&plan, nc.scale, &var_c_offset_map, data)?;
            nc_centered_to_idx.insert(nc.centered_var, b_idx);
            nc_blocks.push(NonCenterBlock {
                centered_name: nc.centered_name.clone(),
                z_offset,
                group_count,
                loc,
                scale,
            });
        }

        // Resolve surviving priors and non-centered observation likelihoods
        let mut priors = Vec::new();
        let mut nc_obs = Vec::new();
        let mut iid_normal_obs = Vec::new();
        let marginal_kernels = certified_marginal_kernels(&plan)?;
        let mut seen_factor_ids = BTreeSet::new();
        let mut seen_marginals = BTreeSet::new();
        for f in &plan.post_constrained.factors {
            if !seen_factor_ids.insert(f.id) {
                return Err(format!(
                    "duplicate factor id {:?} in post_constrained.factors",
                    f.id
                ));
            }
            if let Some(modifier) = &f.modifier {
                return Err(format!(
                    "unsupported modifier on surviving factor {:?}: {modifier:?}",
                    f.id
                ));
            }
            // Certified rewrite factors must still match their expected structural shape.
            if let Some(&expected_kernel) = marginal_kernels.get(&f.id) {
                let FactorKind::Potential { expr, .. } = &f.kind else {
                    return Err(format!(
                        "certified marginal factor {:?} must be a Potential, got {}",
                        f.id,
                        factor_kind_name(&f.kind)
                    ));
                };
                if !f.plates.is_empty() {
                    return Err(format!(
                        "certified marginal factor {:?} must have empty plates",
                        f.id
                    ));
                }
                let matches_kernel = plan.post_constrained.exprs.get(*expr).is_some_and(|node| {
                    matches!(
                        &node.kind,
                        ExprKind::Call { kernel, .. } if kernel.0 == expected_kernel
                    )
                });
                if !matches_kernel {
                    return Err(format!(
                        "certified marginal factor {:?} does not match expected kernel `{expected_kernel}`",
                        f.id
                    ));
                }
                seen_marginals.insert(f.id);
                continue;
            }
            if nc_std_prior_ids.contains(&f.id) {
                let is_std_normal_prior = matches!(
                    &f.kind,
                    FactorKind::Dist {
                        family: DistFamily::Normal,
                        role: numenomics_model::FactorRole::Latent,
                        ..
                    }
                );
                if !is_std_normal_prior {
                    return Err(format!(
                        "certified non-centered prior {:?} must be an unmodified Normal prior",
                        f.id
                    ));
                }
                continue;
            }
            let FactorKind::Dist {
                family,
                value,
                args,
                role,
            } = &f.kind
            else {
                return Err(format!(
                    "unsupported surviving {} factor {:?}",
                    factor_kind_name(&f.kind),
                    f.id
                ));
            };
            if args.len() != family.arity() {
                return Err(format!(
                    "`{}` factor {:?} expects {} argument(s), got {}",
                    family.as_str(),
                    f.id,
                    family.arity(),
                    args.len()
                ));
            }
            if *role == numenomics_model::FactorRole::Observed {
                if let Some(obs_factor) = bind_nc_obs_factor(
                    &plan,
                    f,
                    *family,
                    *value,
                    args,
                    &nc_centered_to_idx,
                    &var_c_offset_map,
                    data,
                )? {
                    nc_obs.push(obs_factor);
                    continue;
                }
                if let Some(iid_obs) = bind_iid_normal_obs_factor(
                    &plan,
                    f,
                    *family,
                    *value,
                    args,
                    &var_c_offset_map,
                    data,
                )? {
                    iid_normal_obs.push(iid_obs);
                    continue;
                }
                return Err(format!(
                    "unsupported surviving Observed Dist factor {:?}",
                    f.id
                ));
            }
            let vid = match f.plates.as_slice() {
                [] => extract_var_ref(&plan, *value),
                [plate] => extract_plate_gather_var(&plan, *value, *plate),
                _ => None,
            }
            .ok_or_else(|| format!("unsupported non-var surviving Dist factor {:?}", f.id))?;
            let Some(&st_idx) = var_storage_map.get(&vid) else {
                return Err(format!(
                    "surviving factor references unknown state var {vid:?}"
                ));
            };
            let st = &storage[st_idx];
            let kind = match *family {
                DistFamily::Dirichlet => {
                    let alpha_len = match st.bijector {
                        VarBijector::Simplex { dim, .. } => dim,
                        _ => st.c_len,
                    };
                    let alpha = resolve_dirichlet_alpha(&plan, args[0], alpha_len)?;
                    PriorKind::Dirichlet(alpha)
                }
                DistFamily::LkjCorrChol => {
                    let VarBijector::CholCorr { dim } = st.bijector else {
                        return Err(format!(
                            "lkj_corr_chol factor {:?} requires CholCorr variable",
                            f.id
                        ));
                    };
                    let eta = const_f64(&plan, args[0])?;
                    if eta <= 0.0 || !eta.is_finite() {
                        return Err(format!(
                            "lkj_corr_chol concentration eta must be > 0, got {eta}"
                        ));
                    }
                    PriorKind::LkjCorrChol { dim, eta }
                }
                family if has_scalar_prior(family) => {
                    let mut resolved_args = Vec::with_capacity(args.len());
                    for &aid in args {
                        resolved_args.push(resolve_scalar_expr(
                            &plan,
                            aid,
                            &var_c_offset_map,
                            data,
                        )?);
                    }
                    PriorKind::Elementwise(resolved_args)
                }
                other => {
                    return Err(format!(
                        "unsupported surviving prior family `{}` in factor {:?}",
                        other.as_str(),
                        f.id
                    ));
                }
            };
            priors.push(PriorFactor {
                c_offset: st.c_offset,
                c_len: st.c_len,
                family: *family,
                kind,
                span: f.span,
            });
        }
        if seen_marginals.len() != marginal_kernels.len() {
            return Err(format!(
                "missing certified marginal factor(s) in post_constrained.factors (found {}, expected {})",
                seen_marginals.len(),
                marginal_kernels.len()
            ));
        }

        // Bind Pass 3 exact HMM marginalized blocks (forward algorithm + FFBS)
        let mut hmm_blocks = Vec::with_capacity(plan.hmm_marginals.len());
        for hmm in &plan.hmm_marginals {
            let time_len = resolve_dim_len(&plan.model, hmm.time_dim, &data.dim_sizes);
            let state_count = resolve_dim_len(&plan.model, hmm.state_dim, &data.dim_sizes);
            let y = data
                .reals
                .get(&hmm.obs_var_name)
                .ok_or_else(|| format!("missing HMM observed data `{}`", hmm.obs_var_name))?;
            if y.len() != time_len {
                return Err(format!(
                    "HMM observed `{}` len {} != seq dim `{}` len {time_len}",
                    hmm.obs_var_name,
                    y.len(),
                    hmm.time_dim_name
                ));
            }
            let pi_offset = *var_c_offset_map
                .get(&hmm.init_probs_var)
                .ok_or_else(|| format!("missing HMM init probs var `{}`", hmm.init_probs_name))?;
            let trans_offset = *var_c_offset_map
                .get(&hmm.trans_var)
                .ok_or_else(|| format!("missing HMM transition var `{}`", hmm.trans_name))?;
            let mu_offset = *var_c_offset_map
                .get(&hmm.emission_mu_var)
                .ok_or_else(|| format!("missing HMM emission mu var `{}`", hmm.emission_mu_name))?;
            let sigma = if let Some(&offset) = var_c_offset_map.get(&hmm.emission_sigma_var) {
                HmmSigmaRef::State {
                    offset,
                    per_state: hmm.emission_sigma_per_state,
                }
            } else {
                let sigma_vals = data.reals.get(&hmm.emission_sigma_name).ok_or_else(|| {
                    format!(
                        "missing HMM emission sigma binding `{}`",
                        hmm.emission_sigma_name
                    )
                })?;
                let expected = if hmm.emission_sigma_per_state {
                    state_count
                } else {
                    1
                };
                if sigma_vals.len() != expected {
                    return Err(format!(
                        "HMM sigma data `{}` len {} != expected {expected}",
                        hmm.emission_sigma_name,
                        sigma_vals.len()
                    ));
                }
                if sigma_vals.iter().any(|&v| v <= 0.0 || !v.is_finite()) {
                    return Err(format!(
                        "HMM sigma data `{}` must be strictly positive",
                        hmm.emission_sigma_name
                    ));
                }
                HmmSigmaRef::Data {
                    values: sigma_vals.clone(),
                    per_state: hmm.emission_sigma_per_state,
                }
            };
            hmm_blocks.push(HmmBlock {
                discrete_name: hmm.discrete_name.clone(),
                time_len,
                state_count,
                pi_offset,
                trans_offset,
                mu_offset,
                sigma,
                y: y.clone(),
            });
        }

        // Compute Pass 2 sufficient statistics ONCE for each eliminated BlockDiag block
        let mut blocks = Vec::with_capacity(plan.eliminations.len());
        for elim in &plan.eliminations {
            let group_count = resolve_dim_len(&plan.model, elim.plate_dim, &data.dim_sizes);
            let y = data
                .reals
                .get(&elim.obs_var_name)
                .ok_or_else(|| format!("missing observed data `{}`", elim.obs_var_name))?;

            let group_idx = match &elim.obs_index {
                ObsIndexSpec::DirectPlate => (0..group_count).collect(),
                ObsIndexSpec::IndexedMap { obs_dim, .. } => {
                    let obs_count = resolve_dim_len(&plan.model, *obs_dim, &data.dim_sizes);
                    let im_name = elim
                        .index_map_name
                        .as_deref()
                        .ok_or_else(|| "missing index map name".to_owned())?;
                    bind_index_map(data, im_name, obs_count, &elim.plate_dim_name, group_count)?
                }
            };
            if y.len() != group_idx.len() {
                return Err(format!(
                    "observed `{}` len {} != plate dim `{}` len {}",
                    elim.obs_var_name,
                    y.len(),
                    elim.obs_dim_name,
                    group_idx.len()
                ));
            }

            let scale = bind_obs_scale(
                &plan,
                elim.obs_sd,
                elim.plate_dim,
                &elim.obs_index,
                &group_idx,
                group_count,
                &var_c_offset_map,
                data,
            )?;
            let mut groups = vec![CenteredStats::default(); group_count];
            for (i, (&g, &yi)) in group_idx.iter().zip(y).enumerate() {
                let sd = match &scale {
                    ObsScale::Shared(_) => 1.0,
                    ObsScale::Known(sds) => sds[i],
                };
                groups[g]
                    .push(yi, sd)
                    .map_err(|e| format!("observed `{}` at {i}: {e}", elim.obs_var_name))?;
            }

            blocks.push(BlockSuffStats {
                eliminated_name: elim.eliminated_name.clone(),
                groups,
                prior_mean: resolve_scalar_expr(&plan, elim.prior_mean, &var_c_offset_map, data)?,
                prior_sd: resolve_scalar_expr(&plan, elim.prior_sd, &var_c_offset_map, data)?,
                obs_sd: match scale {
                    ObsScale::Shared(sd) => sd,
                    ObsScale::Known(_) => ScalarParamRef::Const(1.0),
                },
            });
        }

        // Compute Pass 2 k×k sufficient statistics ONCE for each eliminated mv BlockDiag block
        let mut mv_blocks = Vec::with_capacity(plan.mv_eliminations.len());
        for mv in &plan.mv_eliminations {
            mv_blocks.push(bind_mv_block(mv, &plan, &var_c_offset_map, data)?);
        }

        let facts = Facts {
            plate_count: plan.model.dims.len(),
            has_discrete_latents: false,
            notes: vec![plan.explain(&data.dim_sizes)],
        };

        Ok(Self {
            plan,
            layout,
            constrained_dim,
            facts,
            storage,
            priors,
            iid_normal_obs,
            hmm_blocks,
            blocks,
            mv_blocks,
            nc_blocks,
            nc_obs,
        })
    }

    /// Samples exact posterior discrete state sequences `z[0..T]` for all Pass 3
    /// marginalized HMM blocks via Forward-Filtering Backward-Sampling (FFBS).
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length or lies outside support.
    pub fn reconstruct_discrete(
        &self,
        q: &[f64],
        seed: u64,
    ) -> Result<BTreeMap<String, Vec<usize>>, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        self.hmm_blocks
            .iter()
            .enumerate()
            .map(|(idx, hmm)| {
                let mut rng = ReconstructedBlock::HmmPath.stream(seed, idx);
                Ok((
                    hmm.discrete_name.clone(),
                    ffbs_sample(hmm, &theta, &mut rng)?,
                ))
            })
            .collect()
    }

    /// Returns the total dimension in constrained parameter space.
    #[must_use]
    pub const fn constrained_dim(&self) -> usize {
        self.constrained_dim
    }

    /// Transforms an unconstrained coordinate vector `q` into `(constrained_theta, log_abs_det_jacobian)`.
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length or contains non-finite values.
    pub fn forward_transform(&self, q: &[f64]) -> Result<(Vec<f64>, f64), String> {
        self.unconstrain_to_constrained(q)
    }

    /// Transforms a constrained parameter vector `theta` back into unconstrained coordinates `q`.
    ///
    /// # Errors
    /// Returns an error string if `theta` has the wrong length or lies outside support.
    pub fn inverse_transform(&self, theta: &[f64]) -> Result<Vec<f64>, String> {
        if theta.len() != self.constrained_dim {
            return Err(format!(
                "expected theta of len {}, got {}",
                self.constrained_dim,
                theta.len()
            ));
        }
        let mut q = vec![0.0_f64; self.layout.total_dim];
        for st in &self.storage {
            let x_slice = &theta[st.c_offset..st.c_offset + st.c_len];
            let u_slice = &mut q[st.u_offset..st.u_offset + st.u_len];
            st.bijector.inverse(x_slice, u_slice)?;
        }
        Ok(q)
    }

    /// Computes the Pass 5 non-centering Jacobian term `∑ G_k * ln(scale_k)` at `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has wrong length or any scale is non-positive.
    pub fn non_center_jacobian(&self, q: &[f64]) -> Result<f64, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let mut jac = 0.0;
        for blk in &self.nc_blocks {
            let scale = blk.scale.eval(&theta);
            if scale <= 0.0 || !scale.is_finite() {
                return Err("non-centered scale must be strictly positive".into());
            }
            #[allow(clippy::cast_precision_loss)]
            let g_f = blk.group_count as f64;
            jac += g_f * scale.ln();
        }
        Ok(jac)
    }

    /// Returns the underlying [`CompiledPlan`].
    #[must_use]
    pub const fn plan(&self) -> &CompiledPlan {
        &self.plan
    }

    /// Computes exact analytical conditional Gaussian posterior `(mean_g, sd_g)`
    /// for each group in eliminated block `block_idx` given coordinate vector `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has wrong length or lies outside support.
    pub fn conditional_moments(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<Vec<(f64, f64)>, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let blk = self
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("block {block_idx} out of range"))?;
        let (mu, tau, sigma) = blk
            .hyperparameters(&theta)
            .filter(|(_, tau, sigma)| tau.is_finite() && sigma.is_finite())
            .ok_or_else(|| "prior and observation sd must be strictly positive".to_owned())?;
        Ok(blk
            .groups
            .iter()
            .map(|g| g.conditional(mu, tau, sigma))
            .collect())
    }

    /// Computes exact analytical conditional multivariate Gaussian posterior
    /// `(mean_g, precision_g)` for each group `g` in eliminated multivariate block
    /// `block_idx` given unconstrained coordinate vector `q`.
    ///
    /// # Errors
    /// Returns an error string if `q` has the wrong length, lies outside support,
    /// or `block_idx` is out of range.
    #[allow(clippy::type_complexity)]
    pub fn conditional_mv_moments(
        &self,
        q: &[f64],
        block_idx: usize,
    ) -> Result<Vec<(Vec<f64>, Vec<f64>)>, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let blk = self
            .mv_blocks
            .get(block_idx)
            .ok_or_else(|| format!("mv block {block_idx} out of range"))?;
        let dim = blk.feature_dim;
        let l0 = build_prior_chol(blk, &theta)
            .ok_or_else(|| "prior Cholesky factor outside positive support".to_owned())?;
        let inv_l0 = invert_lower(dim, &l0)
            .ok_or_else(|| "prior Cholesky factor not invertible".to_owned())?;
        let p0 = gram_lower_transpose(dim, &inv_l0);
        let mu = &theta[blk.mu_offset..blk.mu_offset + dim];
        let b0 = mat_vec(dim, &p0, mu);
        let sigma = theta[blk.sigma_offset];
        if sigma <= 0.0 || !sigma.is_finite() {
            return Err("sigma must be strictly positive".into());
        }
        let inv_sig2 = 1.0 / (sigma * sigma);

        let mat_len = dim * dim;
        let mut out = Vec::with_capacity(blk.group_count);
        for grp in 0..blk.group_count {
            let mat_off = grp * mat_len;
            let vec_off = grp * dim;
            let mut pg = vec![0.0_f64; mat_len];
            for ((dst, &p0_v), &g_v) in pg
                .iter_mut()
                .zip(&p0)
                .zip(&blk.gram_xx[mat_off..mat_off + mat_len])
            {
                *dst = p0_v + inv_sig2 * g_v;
            }
            let mut bg = vec![0.0_f64; dim];
            for ((dst, &b0_v), &c_v) in bg
                .iter_mut()
                .zip(&b0)
                .zip(&blk.cross_xy[vec_off..vec_off + dim])
            {
                *dst = b0_v + inv_sig2 * c_v;
            }
            let rg = lower_tri_factor(dim, &pg)
                .ok_or_else(|| "posterior precision matrix not positive definite".to_owned())?;
            let tmp = solve_lower(dim, &rg, &bg);
            let mean = solve_upper_from_lower_t(dim, &rg, &tmp);
            out.push((mean, pg));
        }
        Ok(out)
    }

    fn unconstrain_to_constrained(&self, q: &[f64]) -> Result<(Vec<f64>, f64), String> {
        if q.len() != self.layout.total_dim {
            return Err(format!(
                "expected q of len {}, got {}",
                self.layout.total_dim,
                q.len()
            ));
        }
        for &qi in q {
            if !qi.is_finite() {
                return Err("non-finite coordinate in q".into());
            }
        }
        let mut theta = vec![0.0; self.constrained_dim];
        let mut log_jac = 0.0;
        for st in &self.storage {
            let u_slice = &q[st.u_offset..st.u_offset + st.u_len];
            let x_slice = &mut theta[st.c_offset..st.c_offset + st.c_len];
            log_jac += st.bijector.forward(u_slice, x_slice)?;
        }
        Ok((theta, log_jac))
    }

    #[allow(clippy::too_many_lines)]
    fn eval_value_grad_impl(&self, q: &[f64], g_out: &mut [f64]) -> Outcome {
        let u_dim = self.layout.total_dim;
        let c_dim = self.constrained_dim;
        if q.len() != u_dim || g_out.len() != u_dim {
            return Outcome::Fault {
                site: self.plan.model.span,
                kind: FaultKind::DimensionMismatch,
                message: format!("expected len {u_dim}, got ({}, {})", q.len(), g_out.len()),
            };
        }
        for &qi in q {
            if !qi.is_finite() {
                return Outcome::Fault {
                    site: self.plan.model.span,
                    kind: if qi.is_nan() {
                        FaultKind::NaN
                    } else {
                        FaultKind::Infinity
                    },
                    message: "non-finite input coordinate".into(),
                };
            }
        }

        let mut theta = vec![0.0; c_dim];
        let mut logp = 0.0;

        for st in &self.storage {
            let u_slice = &q[st.u_offset..st.u_offset + st.u_len];
            let x_slice = &mut theta[st.c_offset..st.c_offset + st.c_len];
            match st.bijector.forward(u_slice, x_slice) {
                Ok(jac) => logp += jac,
                Err(msg) => {
                    return Outcome::Fault {
                        site: self.plan.model.span,
                        kind: FaultKind::DomainError,
                        message: msg,
                    };
                }
            }
        }

        let mut g_theta = vec![0.0; c_dim];

        // 1. Surviving priors (scalar, elementwise broadcast, Dirichlet, LKJ Cholesky)
        for pr in &self.priors {
            match &pr.kind {
                PriorKind::Elementwise(args) => {
                    for k in 0..pr.c_len {
                        let c_idx = pr.c_offset + k;
                        let x = theta[c_idx];
                        match scalar_prior_val_grad(pr.family, x, args, &theta, pr.span) {
                            Ok(prior) => {
                                logp += prior.logp;
                                g_theta[c_idx] += prior.d_x;
                                for (&arg, d_arg) in args.iter().zip(prior.d_args) {
                                    arg.add_grad(d_arg, &mut g_theta);
                                }
                            }
                            Err(outcome) => return outcome,
                        }
                    }
                }
                PriorKind::Dirichlet(alpha) => {
                    let dim = alpha.len();
                    if dim == 0 || !pr.c_len.is_multiple_of(dim) {
                        return Outcome::Fault {
                            site: pr.span,
                            kind: FaultKind::DimensionMismatch,
                            message: format!(
                                "Dirichlet storage len {} not divisible by alpha len {dim}",
                                pr.c_len
                            ),
                        };
                    }
                    let rows = pr.c_len / dim;
                    let sum_alpha: f64 = alpha.iter().sum();
                    let lgamma_sum_alpha = lgamma(sum_alpha);
                    let lgamma_alphas: Vec<f64> = alpha.iter().map(|&a| lgamma(a)).collect();
                    for row in 0..rows {
                        let row_off = pr.c_offset + row * dim;
                        let x_slice = &theta[row_off..row_off + dim];
                        let mut sum_x = 0.0;
                        for (&xi, &ai) in x_slice.iter().zip(alpha) {
                            if xi <= 0.0 || ai <= 0.0 {
                                return Outcome::OutsideSupport;
                            }
                            sum_x += xi;
                        }
                        if (sum_x - 1.0).abs() > 1e-6 {
                            return Outcome::OutsideSupport;
                        }
                        logp += lgamma_sum_alpha;
                        for (k, ((&xi, &ai), &lg_a)) in
                            x_slice.iter().zip(alpha).zip(&lgamma_alphas).enumerate()
                        {
                            logp += (ai - 1.0) * xi.ln() - lg_a;
                            g_theta[row_off + k] += (ai - 1.0) / xi;
                        }
                    }
                }
                PriorKind::LkjCorrChol { dim, eta } => {
                    // Exact normalized LKJ Cholesky log-density matching numenomics-ref.
                    let mut log_norm = 0.0_f64;
                    #[allow(clippy::cast_precision_loss)]
                    let half_km1_plus_eta = 0.5 * ((*dim - 1) as f64) + *eta;
                    for row in 1..*dim {
                        let diag_idx = pr.c_offset + row * *dim + row;
                        let diag = theta[diag_idx];
                        if diag <= 0.0 {
                            return Outcome::OutsideSupport;
                        }
                        #[allow(clippy::cast_precision_loss)]
                        let row_f = row as f64;
                        #[allow(clippy::cast_precision_loss)]
                        let k_minus_row = (*dim - 1 - row) as f64;
                        log_norm += 0.5 * row_f * LN_PI + lgamma(0.5 * k_minus_row + *eta)
                            - lgamma(half_km1_plus_eta);
                        let exponent = k_minus_row + 2.0 * *eta - 2.0;
                        logp += exponent * diag.ln();
                        g_theta[diag_idx] += exponent / diag;
                    }
                    logp -= log_norm;
                }
            }
        }

        // 2. Pass 5 non-centered standard-normal priors: z[g] ~ normal(0, 1)
        for blk in &self.nc_blocks {
            for g in 0..blk.group_count {
                let zg = theta[blk.z_offset + g];
                logp += -HALF_LN_2PI - 0.5 * zg * zg;
                g_theta[blk.z_offset + g] -= zg;
            }
        }

        // 2b. Surviving observed likelihoods referencing non-centered latents
        for obs in &self.nc_obs {
            let blk = &self.nc_blocks[obs.block_idx];
            let loc = blk.loc.eval(&theta);
            let scale = blk.scale.eval(&theta);
            if scale <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let mut d_loc = 0.0;
            let mut d_scale = 0.0;
            let mut d_sigma = 0.0;
            match obs.family {
                DistFamily::BernoulliLogit => {
                    for (&g, &yi) in obs.group_idx.iter().zip(&obs.y) {
                        let zg = theta[blk.z_offset + g];
                        let eta = loc + scale * zg;
                        logp += yi * (-softplus(-eta)) + (1.0 - yi) * (-softplus(eta));
                        let d_eta = yi - sigmoid(eta);
                        d_loc += d_eta;
                        d_scale += d_eta * zg;
                        g_theta[blk.z_offset + g] += d_eta * scale;
                    }
                }
                DistFamily::PoissonLog => {
                    for (&g, &yi) in obs.group_idx.iter().zip(&obs.y) {
                        let zg = theta[blk.z_offset + g];
                        let eta = loc + scale * zg;
                        let lam = eta.exp();
                        logp += yi * eta - lam - lgamma(yi + 1.0);
                        let d_eta = yi - lam;
                        d_loc += d_eta;
                        d_scale += d_eta * zg;
                        g_theta[blk.z_offset + g] += d_eta * scale;
                    }
                }
                DistFamily::Normal => {
                    let Some(scale_ref) = &obs.obs_sd else {
                        return Outcome::Fault {
                            site: obs.span,
                            kind: FaultKind::MissingBinding,
                            message: "missing observation scale for non-centered Normal".into(),
                        };
                    };
                    for (i, (&g, &yi)) in obs.group_idx.iter().zip(&obs.y).enumerate() {
                        let sd = match scale_ref {
                            ObsScale::Known(sds) => sds[i],
                            ObsScale::Shared(sr) => sr.eval(&theta),
                        };
                        if sd <= 0.0 {
                            return Outcome::OutsideSupport;
                        }
                        let zg = theta[blk.z_offset + g];
                        let eta = loc + scale * zg;
                        let diff = yi - eta;
                        let inv_sd2 = 1.0 / (sd * sd);
                        logp += -HALF_LN_2PI - sd.ln() - 0.5 * diff * diff * inv_sd2;
                        let d_eta = diff * inv_sd2;
                        d_loc += d_eta;
                        d_scale += d_eta * zg;
                        g_theta[blk.z_offset + g] += d_eta * scale;
                        d_sigma += (diff * diff * inv_sd2 - 1.0) / sd;
                    }
                    if let ObsScale::Shared(sr) = scale_ref {
                        sr.add_grad(d_sigma, &mut g_theta);
                    }
                }
                other => {
                    return Outcome::Fault {
                        site: obs.span,
                        kind: FaultKind::UnsupportedOperation,
                        message: format!(
                            "unsupported non-centered observation family `{}`",
                            other.as_str()
                        ),
                    };
                }
            }
            blk.loc.add_grad(d_loc, &mut g_theta);
            blk.scale.add_grad(d_scale, &mut g_theta);
        }

        // 2b2. Surviving iid scalar Normal observations (O(1) sufficient stats)
        for obs in &self.iid_normal_obs {
            let mu = obs.mu.eval(&theta);
            let sigma = obs.sigma.eval(&theta);
            if sigma <= 0.0 {
                return Outcome::OutsideSupport;
            }
            let lik = obs.stats.log_density(mu, sigma);
            logp += lik.logp;
            obs.mu.add_grad(lik.d_mu, &mut g_theta);
            obs.sigma.add_grad(lik.d_sigma, &mut g_theta);
        }

        // 2c. Pass 3 exact HMM forward algorithm marginal likelihood + reverse-mode analytic grad
        for hmm in &self.hmm_blocks {
            match hmm_forward_val_grad(hmm, &theta, &mut g_theta) {
                Ok(hmm_lp) => logp += hmm_lp,
                Err(outcome) => return outcome,
            }
        }

        // 3. Eliminated BlockDiag LogQuad marginal log-density + exact analytic gradient
        for blk in &self.blocks {
            let Some((mu, tau, sigma)) = blk.hyperparameters(&theta) else {
                return Outcome::OutsideSupport;
            };
            let mut total = GroupMarginal::default();
            for group in &blk.groups {
                let marg = group.marginal(mu, tau, sigma);
                total.logp += marg.logp;
                total.d_mu += marg.d_mu;
                total.d_tau += marg.d_tau;
                total.d_sigma += marg.d_sigma;
            }
            logp += total.logp;
            blk.prior_mean.add_grad(total.d_mu, &mut g_theta);
            blk.prior_sd.add_grad(total.d_tau, &mut g_theta);
            blk.obs_sd.add_grad(total.d_sigma, &mut g_theta);
        }

        // 3b. Eliminated multivariate BlockDiag(k) varying-slopes marginal log-density + grad
        for mv in &self.mv_blocks {
            match mv_block_val_grad(mv, &theta, &mut g_theta, self.plan.model.span) {
                Ok(mv_lp) => logp += mv_lp,
                Err(outcome) => return outcome,
            }
        }

        // Reverse-mode pullback from constrained theta to unconstrained q + Jacobian grad
        for st in &self.storage {
            let u_slice = &q[st.u_offset..st.u_offset + st.u_len];
            let x_slice = &theta[st.c_offset..st.c_offset + st.c_len];
            let grad_x = &g_theta[st.c_offset..st.c_offset + st.c_len];
            let grad_u = &mut g_out[st.u_offset..st.u_offset + st.u_len];
            st.bijector.vjp(u_slice, x_slice, grad_x, grad_u);
        }
        for (i, &gi) in g_out.iter().enumerate() {
            if !gi.is_finite() {
                return Outcome::Fault {
                    site: self.plan.model.span,
                    kind: FaultKind::NaN,
                    message: format!("non-finite gradient at coord {i}"),
                };
            }
        }

        if logp.is_finite() {
            Outcome::Finite(logp)
        } else {
            Outcome::Fault {
                site: self.plan.model.span,
                kind: if logp.is_nan() {
                    FaultKind::NaN
                } else {
                    FaultKind::Infinity
                },
                message: "non-finite marginal log-density".into(),
            }
        }
    }
}

/// Worker-local stateless evaluator for [`ReducedPosterior`].
#[derive(Debug, Clone)]
pub struct ReducedEvaluator {
    posterior: ReducedPosterior,
}

impl Evaluator for ReducedEvaluator {
    fn dim(&self) -> usize {
        self.posterior.layout.total_dim
    }

    fn value_grad(&mut self, q: &[f64], g: &mut [f64]) -> Outcome {
        self.posterior.eval_value_grad_impl(q, g)
    }
}

impl Posterior for ReducedPosterior {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn evaluator(&self) -> Box<dyn Evaluator> {
        Box::new(ReducedEvaluator {
            posterior: self.clone(),
        })
    }

    fn facts(&self) -> &Facts {
        &self.facts
    }

    fn reconstruct(&self, q: &[f64], seed: u64) -> Result<Draw, String> {
        let (theta, _) = self.unconstrain_to_constrained(q)?;
        let mut draw = Draw::default();

        // 1. Store surviving constrained state variables under original names
        for st in &self.storage {
            draw.values.insert(
                st.name.clone(),
                theta[st.c_offset..st.c_offset + st.c_len].to_vec(),
            );
        }

        // 1b. Exact deterministic reconstruction for Pass 5 non-centered blocks:
        //     theta[g] = loc + scale * z[g]
        for blk in &self.nc_blocks {
            let loc = blk.loc.eval(&theta);
            let scale = blk.scale.eval(&theta);
            let mut vals = Vec::with_capacity(blk.group_count);
            for g in 0..blk.group_count {
                vals.push(loc + scale * theta[blk.z_offset + g]);
            }
            draw.values.insert(blk.centered_name.clone(), vals);
        }

        // 2. Exact conditional Gaussian reconstruction K(q, seed) for every eliminated block
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            let mut rng = ReconstructedBlock::Gaussian.stream(seed, b_idx);
            let moments = self.conditional_moments(q, b_idx)?;
            let mut samples = Vec::with_capacity(moments.len());
            for (mean, sd) in moments {
                let z = rng.normal_f64();
                samples.push(mean + sd * z);
            }
            draw.values.insert(blk.eliminated_name.clone(), samples);
        }

        // 2a. Exact Cholesky conditional reconstruction for every multivariate BlockDiag(k) block
        for (b_idx, blk) in self.mv_blocks.iter().enumerate() {
            let mut rng = ReconstructedBlock::GaussianMv.stream(seed, b_idx);
            let samples = reconstruct_mv_block(blk, &theta, &mut rng)?;
            draw.values.insert(blk.eliminated_name.clone(), samples);
        }

        // 2b. Exact FFBS discrete state reconstruction for every Pass 3 HMM block
        for (name, z_path) in self.reconstruct_discrete(q, seed)? {
            #[allow(clippy::cast_precision_loss)]
            let z_f64: Vec<f64> = z_path.into_iter().map(|s| s as f64).collect();
            draw.values.insert(name, z_f64);
        }

        // 3. Populate `emit` quantities that directly alias a reconstructed variable
        for emit in &self.plan.model.emits {
            if let Some(ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            }) = self.plan.model.exprs.get(emit.expr).map(|n| &n.kind)
                && let Some(var) = self.plan.model.var(*vid)
                && let Some(vals) = draw.values.get(&var.name).cloned()
            {
                draw.values.insert(emit.name.clone(), vals);
            }
        }

        Ok(draw)
    }
}

/// Scalar prior log-density with partials in `x` and in each state-valued argument.
#[derive(Debug, Clone, Copy)]
struct ScalarPrior {
    logp: f64,
    d_x: f64,
    d_args: [f64; 3],
}

/// Families that [`scalar_prior_val_grad`] evaluates.
const fn has_scalar_prior(family: DistFamily) -> bool {
    matches!(
        family,
        DistFamily::Normal
            | DistFamily::HalfNormal
            | DistFamily::Cauchy
            | DistFamily::HalfCauchy
            | DistFamily::StudentT
            | DistFamily::HalfStudentT
            | DistFamily::Exponential
            | DistFamily::Gamma
            | DistFamily::InvGamma
            | DistFamily::Beta
            | DistFamily::LogNormal
            | DistFamily::Uniform
    )
}

/// Exact log-density of `x ~ family(args)` and its partials, including the partials in
/// hyperparameters that are themselves sampled.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn scalar_prior_val_grad(
    family: DistFamily,
    x: f64,
    args: &[ScalarParamRef],
    theta: &[f64],
    site: SourceSpan,
) -> Result<ScalarPrior, Outcome> {
    let arg = |i: usize| args[i].eval(theta);
    let supported = |ok: bool| {
        if ok {
            Ok(())
        } else {
            Err(Outcome::OutsideSupport)
        }
    };
    let (logp, d_x, d_args) = match family {
        DistFamily::Normal => {
            let (mu, s) = (arg(0), arg(1));
            supported(s > 0.0)?;
            let z = (x - mu) / s;
            (
                -HALF_LN_2PI - s.ln() - 0.5 * z * z,
                -z / s,
                [z / s, (z * z - 1.0) / s, 0.0],
            )
        }
        DistFamily::HalfNormal => {
            let s = arg(0);
            supported(x > 0.0 && s > 0.0)?;
            let z = x / s;
            (
                LN_2 - HALF_LN_2PI - s.ln() - 0.5 * z * z,
                -z / s,
                [(z * z - 1.0) / s, 0.0, 0.0],
            )
        }
        DistFamily::LogNormal => {
            let (mu, s) = (arg(0), arg(1));
            supported(x > 0.0 && s > 0.0)?;
            let lx = x.ln();
            let z = (lx - mu) / s;
            (
                -lx - HALF_LN_2PI - s.ln() - 0.5 * z * z,
                -(1.0 + z / s) / x,
                [z / s, (z * z - 1.0) / s, 0.0],
            )
        }
        DistFamily::Cauchy => {
            let (loc, s) = (arg(0), arg(1));
            supported(s > 0.0)?;
            let z = (x - loc) / s;
            let d_loc = 2.0 * z / (s * (1.0 + z * z));
            (
                -LN_PI - s.ln() - (z * z).ln_1p(),
                -d_loc,
                [d_loc, (z * z - 1.0) / (s * (1.0 + z * z)), 0.0],
            )
        }
        DistFamily::HalfCauchy => {
            let s = arg(0);
            supported(x > 0.0 && s > 0.0)?;
            let z = x / s;
            (
                LN_2 - LN_PI - s.ln() - (z * z).ln_1p(),
                -2.0 * z / (s * (1.0 + z * z)),
                [(z * z - 1.0) / (s * (1.0 + z * z)), 0.0, 0.0],
            )
        }
        DistFamily::StudentT | DistFamily::HalfStudentT => {
            let half = family == DistFamily::HalfStudentT;
            let nu = arg(0);
            let (mu, s) = if half {
                (0.0, arg(1))
            } else {
                (arg(1), arg(2))
            };
            supported(nu > 0.0 && s > 0.0 && (!half || x > 0.0))?;
            let z = (x - mu) / s;
            let z2 = z * z;
            let half_p1 = f64::midpoint(nu, 1.0);
            let log_kernel = (z2 / nu).ln_1p();
            let logp = lgamma(half_p1)
                - lgamma(0.5 * nu)
                - 0.5 * (nu * PI).ln()
                - s.ln()
                - half_p1 * log_kernel;
            let d_mu = (nu + 1.0) * z / (s * (nu + z2));
            let d_s = nu * (z2 - 1.0) / (s * (nu + z2));
            let d_dof = args[0].partial(|| {
                let d_norm = digamma(half_p1) - digamma(0.5 * nu);
                let d_kernel = (z2 - 1.0) / (nu + z2) - log_kernel;
                f64::midpoint(d_norm, d_kernel)
            });
            if half {
                (logp + LN_2, -d_mu, [d_dof, d_s, 0.0])
            } else {
                (logp, -d_mu, [d_dof, d_mu, d_s])
            }
        }
        DistFamily::Exponential => {
            let rate = arg(0);
            supported(x > 0.0 && rate > 0.0)?;
            (rate.ln() - rate * x, -rate, [1.0 / rate - x, 0.0, 0.0])
        }
        DistFamily::Beta => {
            let (a, b) = (arg(0), arg(1));
            supported(x > 0.0 && x < 1.0 && a > 0.0 && b > 0.0)?;
            let (lx, l1mx) = (x.ln(), (-x).ln_1p());
            (
                lgamma(a + b) - lgamma(a) - lgamma(b) + (a - 1.0) * lx + (b - 1.0) * l1mx,
                (a - 1.0) / x - (b - 1.0) / (1.0 - x),
                [
                    args[0].partial(|| lx + digamma(a + b) - digamma(a)),
                    args[1].partial(|| l1mx + digamma(a + b) - digamma(b)),
                    0.0,
                ],
            )
        }
        DistFamily::Gamma => {
            let (a, b) = (arg(0), arg(1));
            supported(x > 0.0 && a > 0.0 && b > 0.0)?;
            let (lx, lb) = (x.ln(), b.ln());
            (
                a * lb - lgamma(a) + (a - 1.0) * lx - b * x,
                (a - 1.0) / x - b,
                [args[0].partial(|| lb - digamma(a) + lx), a / b - x, 0.0],
            )
        }
        DistFamily::InvGamma => {
            let (a, b) = (arg(0), arg(1));
            supported(x > 0.0 && a > 0.0 && b > 0.0)?;
            let (lx, lb) = (x.ln(), b.ln());
            (
                a * lb - lgamma(a) - (a + 1.0) * lx - b / x,
                -(a + 1.0) / x + b / (x * x),
                [
                    args[0].partial(|| lb - digamma(a) - lx),
                    a / b - 1.0 / x,
                    0.0,
                ],
            )
        }
        DistFamily::Uniform => {
            let (lo, hi) = (arg(0), arg(1));
            supported(hi > lo && x >= lo && x <= hi)?;
            let width = hi - lo;
            (-width.ln(), 0.0, [1.0 / width, -1.0 / width, 0.0])
        }
        other => {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::UnsupportedOperation,
                message: format!("unsupported surviving scalar prior `{}`", other.as_str()),
            });
        }
    };
    Ok(ScalarPrior { logp, d_x, d_args })
}

/// IDs of the placeholder factors that certified eliminations left for their marginals.
fn certified_marginal_kernels(
    plan: &CompiledPlan,
) -> Result<BTreeMap<FactorId, &'static str>, String> {
    let mut out = BTreeMap::new();
    let certificates = plan
        .hmm_marginals
        .iter()
        .map(|e| &e.certificate)
        .chain(plan.eliminations.iter().map(|e| &e.certificate))
        .chain(plan.mv_eliminations.iter().map(|e| &e.certificate));
    for cert in certificates {
        let entry = match &cert.witness {
            CertWitness::LogQuadBlockDiag(w) => {
                Some((w.marginal_factor_id, "logquad.block_diag_marginal"))
            }
            CertWitness::LogQuadBlockDiagMv(w) => Some((
                w.marginal_factor,
                numenomics_cert::RULE_LOGQUAD_BLOCK_DIAG_MV,
            )),
            CertWitness::HmmMarginal(w) => {
                Some((w.marginal_factor, numenomics_cert::RULE_HMM_MARGINAL))
            }
            CertWitness::NonCenter(_) | CertWitness::FpStabilize(_) => None,
        };
        if let Some((fid, kernel)) = entry
            && out.insert(fid, kernel).is_some()
        {
            return Err(format!(
                "duplicate certified marginal factor id {fid:?} across rewrites"
            ));
        }
    }
    Ok(out)
}

const fn factor_kind_name(kind: &FactorKind) -> &'static str {
    match kind {
        FactorKind::Dist { .. } => "Dist",
        FactorKind::LogQuad { .. } => "LogQuad",
        FactorKind::Table { .. } => "Table",
        FactorKind::Potential { .. } => "Potential",
    }
}

/// Reads an `IndexMap` of length `obs_count` and checks every entry against `group_count`.
fn bind_index_map(
    data: &BoundData,
    name: &str,
    obs_count: usize,
    group_dim_name: &str,
    group_count: usize,
) -> Result<Vec<usize>, String> {
    let raw = data
        .ints
        .get(name)
        .ok_or_else(|| format!("missing index map data `{name}`"))?;
    if raw.len() != obs_count {
        return Err(format!(
            "index map `{name}` len {} != {obs_count}",
            raw.len()
        ));
    }
    raw.iter()
        .map(|&g| {
            usize::try_from(g)
                .ok()
                .filter(|&g| g < group_count)
                .ok_or_else(|| {
                    format!(
                        "IndexMap `{name}` entry {g} out of bounds for `{group_dim_name}` (size {group_count})"
                    )
                })
        })
        .collect()
}

/// Resolves the scale of every observation as [`classify_obs_scale`] certified it: a shared
/// scalar, `se[i]`, or `se[g[i]]`. Known scales must be strictly positive and finite.
#[allow(clippy::too_many_arguments)]
fn bind_obs_scale(
    plan: &CompiledPlan,
    obs_sd: ExprId,
    plate_dim: DimId,
    obs_index: &ObsIndexSpec,
    group_idx: &[usize],
    group_count: usize,
    var_idx_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<ObsScale, String> {
    let load = |vid: VarId, expected: usize| {
        let name = &plan
            .model
            .var(vid)
            .ok_or_else(|| format!("missing observation scale var {vid:?}"))?
            .name;
        let sds = data
            .reals
            .get(name)
            .ok_or_else(|| format!("missing data `{name}`"))?;
        if sds.len() != expected {
            return Err(format!("data `{name}` len {} != {expected}", sds.len()));
        }
        if let Some(bad) = sds.iter().find(|&&v| v <= 0.0 || !v.is_finite()) {
            return Err(format!(
                "data `{name}` must be strictly positive and finite, got {bad}"
            ));
        }
        Ok(sds)
    };
    match classify_obs_scale(&plan.post_constrained, obs_sd, plate_dim, obs_index) {
        Some(ObsScaleSpec::Scalar) => {
            let scale = resolve_scalar_expr(plan, obs_sd, var_idx_map, data)?;
            if let ScalarParamRef::Const(c) = scale
                && (c <= 0.0 || !c.is_finite())
            {
                return Err(format!(
                    "observation sd must be strictly positive and finite, got {c}"
                ));
            }
            Ok(ObsScale::Shared(scale))
        }
        Some(ObsScaleSpec::PerObservation(vid)) => {
            Ok(ObsScale::Known(load(vid, group_idx.len())?.clone()))
        }
        Some(ObsScaleSpec::PerGroup(vid)) => {
            let sds = load(vid, group_count)?;
            Ok(ObsScale::Known(group_idx.iter().map(|&g| sds[g]).collect()))
        }
        None => Err(format!(
            "unsupported indexing in observation scale expression {obs_sd:?}"
        )),
    }
}

fn resolve_var_bijector(
    plan: &CompiledPlan,
    data: &BoundData,
    var_name: &str,
    c_len: usize,
    bij_kind: &BijectorKind,
) -> Result<VarBijector, String> {
    match bij_kind {
        BijectorKind::Identity => Ok(VarBijector::Identity),
        BijectorKind::LowerExp { lower } => Ok(VarBijector::LowerExp(const_f64(plan, *lower)?)),
        BijectorKind::UpperNegExp { upper } => {
            Ok(VarBijector::UpperNegExp(const_f64(plan, *upper)?))
        }
        BijectorKind::IntervalLogit { lower, upper } => Ok(VarBijector::IntervalLogit(
            const_f64(plan, *lower)?,
            const_f64(plan, *upper)?,
        )),
        BijectorKind::OrderedExp { dim } => {
            let dim_len = resolve_dim_len(&plan.model, *dim, &data.dim_sizes);
            if c_len != dim_len {
                return Err(format!(
                    "OrderedExp `{var_name}` constrained len {c_len} != dim len {dim_len}"
                ));
            }
            Ok(VarBijector::OrderedExp { dim: dim_len })
        }
        BijectorKind::Simplex { dim } => {
            let dim_len = resolve_dim_len(&plan.model, *dim, &data.dim_sizes);
            if dim_len == 0 || c_len == 0 || !c_len.is_multiple_of(dim_len) {
                return Err(format!(
                    "Simplex `{var_name}` constrained len {c_len} is not a positive multiple of dim len {dim_len}"
                ));
            }
            Ok(VarBijector::Simplex {
                rows: c_len / dim_len,
                dim: dim_len,
            })
        }
        BijectorKind::ZeroSum { dim } => {
            let dim_len = resolve_dim_len(&plan.model, *dim, &data.dim_sizes);
            if dim_len == 0 || c_len != dim_len {
                return Err(format!(
                    "ZeroSum `{var_name}` constrained len {c_len} != dim len {dim_len} (must be >= 1)"
                ));
            }
            Ok(VarBijector::ZeroSum { dim: dim_len })
        }
        BijectorKind::CholCorr { dim } => {
            let dim_len = resolve_dim_len(&plan.model, *dim, &data.dim_sizes);
            if dim_len == 0 || c_len != dim_len * dim_len {
                return Err(format!(
                    "CholCorr `{var_name}` constrained len {c_len} != {dim_len}*{dim_len}"
                ));
            }
            Ok(VarBijector::CholCorr { dim: dim_len })
        }
        other => Err(format!(
            "ReducedPosterior does not yet support bijector {other:?} for `{var_name}`"
        )),
    }
}

fn resolve_dirichlet_alpha(
    plan: &CompiledPlan,
    expr: ExprId,
    expected_len: usize,
) -> Result<Vec<f64>, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom:
                Atom::Fill {
                    value: Literal::Real(val),
                }
                | Atom::Const(Literal::Real(val)),
            ..
        }) => Ok(vec![*val; expected_len]),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom:
                Atom::Fill {
                    value: Literal::Int(val),
                }
                | Atom::Const(Literal::Int(val)),
            ..
        }) => Ok(vec![*val as f64; expected_len]),
        _ => Err(format!(
            "unsupported dirichlet concentration expression at {expr:?}"
        )),
    }
}

// ============================================================================
// Pass 6 Multi-Dimensional Bijectors (forward, inverse, log|det J|, exact VJP)
// ============================================================================

fn ordered_forward(dim: usize, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Ok(0.0);
    }
    x_out[0] = u[0];
    let mut log_jac = 0.0;
    for idx in 1..dim {
        x_out[idx] = x_out[idx - 1] + u[idx].exp();
        log_jac += u[idx];
    }
    if x_out.iter().any(|v| !v.is_finite()) || !log_jac.is_finite() {
        return Err("OrderedExp forward overflowed".into());
    }
    Ok(log_jac)
}

fn ordered_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Ok(());
    }
    if !x[0].is_finite() {
        return Err("OrderedExp inverse: non-finite element".into());
    }
    u_out[0] = x[0];
    for idx in 1..dim {
        let diff = x[idx] - x[idx - 1];
        if diff <= 0.0 || !diff.is_finite() {
            return Err(format!(
                "OrderedExp inverse: vector not strictly increasing at index {idx}"
            ));
        }
        u_out[idx] = diff.ln();
    }
    Ok(())
}

fn ordered_vjp(dim: usize, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
    if dim == 0 {
        return;
    }
    let mut suffix = 0.0;
    for idx in (1..dim).rev() {
        suffix += grad_x[idx];
        grad_u_out[idx] = suffix * u[idx].exp() + 1.0;
    }
    suffix += grad_x[0];
    grad_u_out[0] = suffix;
}

fn simplex_forward(dim: usize, u: &[f64], x_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Err("Simplex requires dim >= 1".into());
    }
    if dim == 1 {
        x_out[0] = 1.0;
        return Ok(0.0);
    }
    let k_minus_1 = dim - 1;
    let mut rem = 1.0;
    let mut log_rem = 0.0;
    let mut log_jac = 0.0;
    for idx in 0..k_minus_1 {
        #[allow(clippy::cast_precision_loss)]
        let shift = ((k_minus_1 - idx) as f64).ln();
        let shifted = u[idx] - shift;
        let stick = sigmoid(shifted);
        x_out[idx] = rem * stick;
        log_jac += log_rem - softplus(-shifted) - softplus(shifted);
        log_rem -= softplus(shifted);
        rem *= 1.0 - stick;
    }
    x_out[k_minus_1] = rem;
    if x_out.iter().any(|v| !v.is_finite()) || !log_jac.is_finite() {
        return Err("Simplex forward produced non-finite value".into());
    }
    Ok(log_jac)
}

fn simplex_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Err("Simplex requires dim >= 1".into());
    }
    let mut sum = 0.0;
    for &xi in x {
        if xi <= 0.0 || !xi.is_finite() {
            return Err("Simplex inverse: entries must be strictly positive and finite".into());
        }
        sum += xi;
    }
    if (sum - 1.0).abs() > 1e-6 {
        return Err(format!("Simplex inverse: sum={sum} != 1.0"));
    }
    let k_minus_1 = dim - 1;
    let mut rem = 1.0;
    for idx in 0..k_minus_1 {
        let stick = x[idx] / rem;
        if stick <= 0.0 || stick >= 1.0 || !stick.is_finite() {
            return Err(format!(
                "Simplex inverse: invalid stick proportion {stick} at index {idx}"
            ));
        }
        #[allow(clippy::cast_precision_loss)]
        let shift = ((k_minus_1 - idx) as f64).ln();
        u_out[idx] = (stick / (1.0 - stick)).ln() + shift;
        rem *= 1.0 - stick;
    }
    Ok(())
}

fn simplex_vjp(dim: usize, u: &[f64], grad_x: &[f64], grad_u_out: &mut [f64]) {
    if dim <= 1 {
        return;
    }
    let k_minus_1 = dim - 1;
    let mut rems = Vec::with_capacity(k_minus_1);
    let mut sticks = Vec::with_capacity(k_minus_1);
    let mut rem = 1.0;
    for (idx, &u_val) in u.iter().enumerate().take(k_minus_1) {
        #[allow(clippy::cast_precision_loss)]
        let shift = ((k_minus_1 - idx) as f64).ln();
        let stick = sigmoid(u_val - shift);
        rems.push(rem);
        sticks.push(stick);
        rem *= 1.0 - stick;
    }
    let mut grad_rem = grad_x[k_minus_1];
    let mut grad_log_rem = 0.0;
    for idx in (0..k_minus_1).rev() {
        let stick = sticks[idx];
        let rem_k = rems[idx];
        let gx = grad_x[idx];
        let grad_stick = rem_k * (gx - grad_rem);
        grad_u_out[idx] =
            grad_stick * stick * (1.0 - stick) + (1.0 - 2.0 * stick) - grad_log_rem * stick;
        grad_rem = grad_rem * (1.0 - stick) + gx * stick;
        grad_log_rem += 1.0;
    }
}

fn zero_sum_forward(dim: usize, u: &[f64], x_out: &mut [f64]) {
    if dim == 0 {
        return;
    }
    let mut suffix = 0.0;
    for idx in (0..dim.saturating_sub(1)).rev() {
        #[allow(clippy::cast_precision_loss)]
        let mult = (idx + 1) as f64;
        let scaled = u[idx] / (mult * (mult + 1.0)).sqrt();
        x_out[idx + 1] = suffix - mult * scaled;
        suffix += scaled;
    }
    x_out[0] = suffix;
}

fn zero_sum_transpose(dim: usize, vec_x: &[f64], out_u: &mut [f64]) {
    if dim <= 1 {
        return;
    }
    let mut prefix = 0.0;
    for idx in 0..(dim - 1) {
        prefix += vec_x[idx];
        #[allow(clippy::cast_precision_loss)]
        let mult = (idx + 1) as f64;
        out_u[idx] = (prefix - mult * vec_x[idx + 1]) / (mult * (mult + 1.0)).sqrt();
    }
}

fn zero_sum_inverse(dim: usize, x: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Ok(());
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err("ZeroSum inverse: non-finite entry".into());
    }
    let sum: f64 = x.iter().sum();
    if sum.abs() > 1e-6 {
        return Err(format!("ZeroSum inverse: sum={sum} != 0.0"));
    }
    zero_sum_transpose(dim, x, u_out);
    Ok(())
}

fn log1m_tanh_sq(u: f64) -> f64 {
    let abs_u = u.abs();
    2.0 * (LN_2 - abs_u - (-2.0 * abs_u).exp().ln_1p())
}

fn chol_corr_forward(dim: usize, u: &[f64], mat_out: &mut [f64]) -> Result<f64, String> {
    if dim == 0 {
        return Err("CholCorr requires dim >= 1".into());
    }
    mat_out.fill(0.0);
    mat_out[0] = 1.0;
    let mut u_idx = 0usize;
    let mut log_jac = 0.0;
    for row in 1..dim {
        let mut rem_sq = 1.0_f64;
        for col in 0..row {
            let u_val = u[u_idx];
            let z_val = u_val.tanh();
            mat_out[row * dim + col] = z_val * rem_sq.sqrt();
            #[allow(clippy::cast_precision_loss)]
            let coeff = 1.0 + 0.5 * ((row - 1 - col) as f64);
            log_jac += coeff * log1m_tanh_sq(u_val);
            rem_sq *= 1.0 - z_val * z_val;
            u_idx += 1;
        }
        mat_out[row * dim + row] = rem_sq.sqrt();
    }
    if mat_out.iter().any(|v| !v.is_finite()) || !log_jac.is_finite() {
        return Err("CholCorr forward produced non-finite value".into());
    }
    Ok(log_jac)
}

fn chol_corr_inverse(dim: usize, mat: &[f64], u_out: &mut [f64]) -> Result<(), String> {
    if dim == 0 {
        return Err("CholCorr requires dim >= 1".into());
    }
    if (mat[0] - 1.0).abs() > 1e-6 {
        return Err(format!("CholCorr inverse: L[0,0]={} != 1.0", mat[0]));
    }
    for (col, &entry) in mat.iter().enumerate().take(dim).skip(1) {
        if entry.abs() > 1e-6 {
            return Err(format!(
                "CholCorr inverse: non-zero upper-triangular entry at (0, {col})"
            ));
        }
    }
    let mut u_idx = 0usize;
    for row in 1..dim {
        if mat[row * dim + row] <= 0.0 || !mat[row * dim + row].is_finite() {
            return Err(format!(
                "CholCorr inverse: non-positive diagonal at row {row}"
            ));
        }
        for col in (row + 1)..dim {
            if mat[row * dim + col].abs() > 1e-6 {
                return Err(format!(
                    "CholCorr inverse: non-zero upper-triangular entry at ({row}, {col})"
                ));
            }
        }
        let mut rem_sq = 1.0_f64;
        for col in 0..row {
            let z_val = mat[row * dim + col] / rem_sq.sqrt();
            if z_val.abs() >= 1.0 || !z_val.is_finite() {
                return Err(format!(
                    "CholCorr inverse: invalid partial correlation {z_val} at ({row}, {col})"
                ));
            }
            u_out[u_idx] = z_val.atanh();
            rem_sq *= 1.0 - z_val * z_val;
            u_idx += 1;
        }
    }
    Ok(())
}

fn chol_corr_vjp(dim: usize, u: &[f64], mat: &[f64], grad_mat: &[f64], grad_u_out: &mut [f64]) {
    let mut row_u_offset = 0usize;
    for row in 1..dim {
        let mut rem_sqs = Vec::with_capacity(row);
        let mut zs = Vec::with_capacity(row);
        let mut rem_sq = 1.0_f64;
        for col in 0..row {
            let z_val = u[row_u_offset + col].tanh();
            rem_sqs.push(rem_sq);
            zs.push(z_val);
            rem_sq *= 1.0 - z_val * z_val;
        }
        let diag = mat[row * dim + row];
        let mut grad_rem_sq = 0.5 * grad_mat[row * dim + row] / diag;
        for col in (0..row).rev() {
            let z_val = zs[col];
            let rem_k = rem_sqs[col];
            let sqrt_rem = rem_k.sqrt();
            let one_minus_z2 = 1.0 - z_val * z_val;
            let grad_entry = grad_mat[row * dim + col];
            let grad_z = grad_entry * sqrt_rem - 2.0 * z_val * rem_k * grad_rem_sq;
            #[allow(clippy::cast_precision_loss)]
            let coeff = 1.0 + 0.5 * ((row - 1 - col) as f64);
            grad_u_out[row_u_offset + col] = grad_z * one_minus_z2 - 2.0 * coeff * z_val;
            grad_rem_sq = grad_rem_sq * one_minus_z2 + 0.5 * grad_entry * z_val / sqrt_rem;
        }
        row_u_offset += row;
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn bind_iid_normal_obs_factor(
    plan: &CompiledPlan,
    f: &numenomics_model::Factor,
    family: DistFamily,
    value: ExprId,
    args: &[ExprId],
    var_idx_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<Option<IidNormalObs>, String> {
    if family != DistFamily::Normal || f.modifier.is_some() || args.len() != 2 || f.plates.len() > 1
    {
        return Ok(None);
    }
    let Ok(mu) = resolve_scalar_expr(plan, args[0], var_idx_map, data) else {
        return Ok(None);
    };
    let Ok(sigma) = resolve_scalar_expr(plan, args[1], var_idx_map, data) else {
        return Ok(None);
    };
    let (obs_vid, expected_len) = if f.plates.is_empty() {
        let Some(vid) = extract_var_ref(plan, value) else {
            return Ok(None);
        };
        (vid, 1usize)
    } else {
        let plate_dim = f.plates[0];
        let Some(vid) = extract_plate_gather_var(plan, value, plate_dim) else {
            return Ok(None);
        };
        (
            vid,
            resolve_dim_len(&plan.model, plate_dim, &data.dim_sizes),
        )
    };
    let obs_name = plan
        .model
        .var(obs_vid)
        .map_or("?", |v| v.name.as_str())
        .to_owned();
    let y = data
        .reals
        .get(&obs_name)
        .ok_or_else(|| format!("missing observed data `{obs_name}`"))?;
    if y.len() != expected_len {
        return Err(format!(
            "observed data `{obs_name}` length {} != expected {expected_len}",
            y.len()
        ));
    }
    let mut stats = CenteredStats::default();
    for (i, &yi) in y.iter().enumerate() {
        stats
            .push(yi, 1.0)
            .map_err(|e| format!("observed data `{obs_name}` at {i}: {e}"))?;
    }
    Ok(Some(IidNormalObs { stats, mu, sigma }))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn bind_nc_obs_factor(
    plan: &CompiledPlan,
    f: &numenomics_model::Factor,
    family: DistFamily,
    value: ExprId,
    args: &[ExprId],
    nc_centered_to_idx: &BTreeMap<VarId, usize>,
    var_idx_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<Option<NonCenterObsFactor>, String> {
    if nc_centered_to_idx.is_empty() || f.plates.len() != 1 || f.modifier.is_some() {
        return Ok(None);
    }
    if !matches!(
        family,
        DistFamily::BernoulliLogit | DistFamily::PoissonLog | DistFamily::Normal
    ) {
        return Ok(None);
    }
    let obs_plate = f.plates[0];
    let obs_count = resolve_dim_len(&plan.model, obs_plate, &data.dim_sizes);
    let Some(obs_var_id) = extract_plate_gather_var(plan, value, obs_plate) else {
        return Ok(None);
    };
    let obs_var_name = plan
        .post_constrained
        .data_vars
        .iter()
        .find(|v| v.id == obs_var_id)
        .ok_or_else(|| format!("missing observed data var {obs_var_id:?}"))?
        .name
        .clone();

    // Parse linear predictor expression `alpha[school[i]]` or `alpha[g]`.
    let lin_expr = args[0];
    let ExprKind::Gather {
        source,
        dim: target_dim,
        axis: 0,
        index,
    } = plan
        .post_constrained
        .exprs
        .get(lin_expr)
        .map(|n| &n.kind)
        .ok_or_else(|| format!("missing expr {lin_expr:?}"))?
    else {
        return Ok(None);
    };
    let Some(ExprKind::Atom {
        atom: Atom::Ref(alpha_vid),
        ..
    }) = plan.post_constrained.exprs.get(*source).map(|n| &n.kind)
    else {
        return Ok(None);
    };
    let Some(&block_idx) = nc_centered_to_idx.get(alpha_vid) else {
        return Ok(None);
    };
    let group_count = resolve_dim_len(&plan.model, *target_dim, &data.dim_sizes);

    let (group_idx, obs_index): (Vec<usize>, _) = if obs_plate == *target_dim
        && matches!(
            plan.post_constrained.exprs.get(*index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == obs_plate
        ) {
        ((0..obs_count).collect(), ObsIndexSpec::DirectPlate)
    } else if let Some(im_vid) = extract_plate_gather_var(plan, *index, obs_plate) {
        let im_name = &plan
            .post_constrained
            .data_vars
            .iter()
            .find(|v| v.id == im_vid)
            .ok_or_else(|| format!("missing index map var {im_vid:?}"))?
            .name;
        let dim_name = plan.model.dim(*target_dim).map_or("?", |d| d.name.as_str());
        (
            bind_index_map(data, im_name, obs_count, dim_name, group_count)?,
            ObsIndexSpec::IndexedMap {
                obs_dim: obs_plate,
                index_map_var: im_vid,
            },
        )
    } else {
        return Ok(None);
    };

    let y: Vec<f64> = if let Some(rv) = data.reals.get(&obs_var_name) {
        rv.clone()
    } else if let Some(iv) = data.ints.get(&obs_var_name) {
        #[allow(clippy::cast_precision_loss)]
        iv.iter().map(|&v| v as f64).collect()
    } else {
        return Err(format!("missing observed data `{obs_var_name}`"));
    };
    if y.len() != obs_count {
        return Err(format!(
            "observed `{obs_var_name}` len {} != {obs_count}",
            y.len()
        ));
    }
    if let Some(bad) = y.iter().find(|v| !v.is_finite()) {
        return Err(format!("non-finite entry {bad} in `{obs_var_name}`"));
    }
    match family {
        DistFamily::BernoulliLogit => {
            #[allow(clippy::float_cmp)]
            if let Some(&bad) = y.iter().find(|&&v| v != 0.0 && v != 1.0) {
                return Err(format!(
                    "bernoulli_logit observation `{obs_var_name}` must be 0 or 1, got {bad}"
                ));
            }
        }
        DistFamily::PoissonLog => {
            if let Some(&bad) = y.iter().find(|&&v| v < 0.0 || v.fract() != 0.0) {
                return Err(format!(
                    "poisson_log observation `{obs_var_name}` must be a non-negative integer, got {bad}"
                ));
            }
        }
        _ => {}
    }

    let obs_sd = if family == DistFamily::Normal {
        Some(bind_obs_scale(
            plan,
            args[1],
            *target_dim,
            &obs_index,
            &group_idx,
            group_count,
            var_idx_map,
            data,
        )?)
    } else {
        None
    };

    Ok(Some(NonCenterObsFactor {
        block_idx,
        family,
        group_idx,
        y,
        obs_sd,
        span: f.span,
    }))
}

fn extract_plate_gather_var(plan: &CompiledPlan, expr: ExprId, dim: DimId) -> Option<VarId> {
    let ExprKind::Gather {
        source,
        dim: gdim,
        axis: 0,
        index,
    } = plan.post_constrained.exprs.get(expr)?.kind
    else {
        return None;
    };
    if gdim != dim {
        return None;
    }
    let ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    } = plan.post_constrained.exprs.get(source)?.kind
    else {
        return None;
    };
    let ExprKind::Atom {
        atom: Atom::PlateIndex(p),
        ..
    } = plan.post_constrained.exprs.get(index)?.kind
    else {
        return None;
    };
    (p == dim).then_some(vid)
}

fn const_f64(plan: &CompiledPlan, expr: ExprId) -> Result<f64, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => Ok(*v),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => Ok(*v as f64),
        Some(ExprKind::Map {
            op: numenomics_model::MapOp::Neg,
            args,
        }) if args.len() == 1 => const_f64(plan, args[0]).map(|v| -v),
        _ => Err(format!("expected constant bound expression at {expr:?}")),
    }
}

fn extract_var_ref(plan: &CompiledPlan, expr: ExprId) -> Option<VarId> {
    match plan.post_constrained.exprs.get(expr)?.kind {
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => Some(vid),
        _ => None,
    }
}

/// Resolves a scalar constant, scalar data value, or scalar state variable. A reference to a
/// vector is an error: reading its first entry would silently drop the others.
fn resolve_scalar_expr(
    plan: &CompiledPlan,
    expr: ExprId,
    var_idx_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<ScalarParamRef, String> {
    match plan.post_constrained.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => Ok(ScalarParamRef::Const(*v)),
        #[allow(clippy::cast_precision_loss)]
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => Ok(ScalarParamRef::Const(*v as f64)),
        Some(ExprKind::Map {
            op: numenomics_model::MapOp::Neg,
            args,
        }) if args.len() == 1 => const_f64(plan, args[0]).map(|v| ScalarParamRef::Const(-v)),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => {
            let d = &plan.post_constrained;
            let var = d
                .state_vars
                .iter()
                .chain(&d.data_vars)
                .find(|v| v.id == *vid)
                .ok_or_else(|| format!("unresolved scalar variable {vid:?}"))?;
            if !var.ty.dims.is_empty() {
                return Err(format!(
                    "expected a scalar argument, got the array `{}`",
                    var.name
                ));
            }
            if let Some(&offset) = var_idx_map.get(vid) {
                return Ok(ScalarParamRef::StateIdx(offset));
            }
            #[allow(clippy::cast_precision_loss)]
            let value = match (data.reals.get(&var.name), data.ints.get(&var.name)) {
                (Some(v), _) if v.len() == 1 => v[0],
                (None, Some(v)) if v.len() == 1 => v[0] as f64,
                _ => return Err(format!("missing scalar data `{}`", var.name)),
            };
            if !value.is_finite() {
                return Err(format!("scalar data `{}` is not finite", var.name));
            }
            Ok(ScalarParamRef::Const(value))
        }
        _ => Err(format!(
            "unsupported scalar expression {expr:?} in Gate 2 evaluator"
        )),
    }
}

// ============================================================================
// Pass 3 Exact HMM Forward Algorithm, Reverse-Mode AD, and FFBS Sampling
// ============================================================================

fn validate_hmm_params(hmm: &HmmBlock, theta: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let states = hmm.state_count;
    let mut log_pi = Vec::with_capacity(states);
    for state_idx in 0..states {
        let prob = theta[hmm.pi_offset + state_idx];
        if prob <= 0.0 || !prob.is_finite() {
            return None;
        }
        log_pi.push(prob.ln());
    }
    let mut log_trans = Vec::with_capacity(states * states);
    for entry in 0..(states * states) {
        let prob = theta[hmm.trans_offset + entry];
        if prob <= 0.0 || !prob.is_finite() {
            return None;
        }
        log_trans.push(prob.ln());
    }
    for state_idx in 0..states {
        let sd = hmm.sigma.eval(theta, state_idx);
        if sd <= 0.0 || !sd.is_finite() {
            return None;
        }
    }
    Some((log_pi, log_trans))
}

#[allow(clippy::too_many_lines)]
fn hmm_forward_val_grad(
    hmm: &HmmBlock,
    theta: &[f64],
    g_theta: &mut [f64],
) -> Result<f64, Outcome> {
    let time_len = hmm.time_len;
    let states = hmm.state_count;
    if time_len == 0 {
        return Ok(0.0);
    }
    let Some((log_pi, log_trans)) = validate_hmm_params(hmm, theta) else {
        return Err(Outcome::OutsideSupport);
    };

    let mut emit_lp = vec![0.0_f64; time_len * states];
    let mut alpha_buf = vec![f64::NEG_INFINITY; time_len * states];
    let mut scratch = vec![0.0_f64; states];

    // Step 0: alpha[0, s] = log pi[s] + log N(y[0] | mu[s], sigma[s])
    for state_idx in 0..states {
        let mu = theta[hmm.mu_offset + state_idx];
        let sd = hmm.sigma.eval(theta, state_idx);
        let diff = hmm.y[0] - mu;
        let lp = -HALF_LN_2PI - sd.ln() - 0.5 * diff * diff / (sd * sd);
        emit_lp[state_idx] = lp;
        alpha_buf[state_idx] = log_pi[state_idx] + lp;
    }

    // Steps 1..T-1: forward DP recursion
    for step in 1..time_len {
        let prev_off = (step - 1) * states;
        let curr_off = step * states;
        let obs_val = hmm.y[step];
        for next_s in 0..states {
            for prev_s in 0..states {
                scratch[prev_s] =
                    alpha_buf[prev_off + prev_s] + log_trans[prev_s * states + next_s];
            }
            let lse = log_sum_exp(&scratch);
            let mu = theta[hmm.mu_offset + next_s];
            let sd = hmm.sigma.eval(theta, next_s);
            let diff = obs_val - mu;
            let lp = -HALF_LN_2PI - sd.ln() - 0.5 * diff * diff / (sd * sd);
            emit_lp[curr_off + next_s] = lp;
            alpha_buf[curr_off + next_s] = lse + lp;
        }
    }

    let last_off = (time_len - 1) * states;
    let log_z = log_sum_exp(&alpha_buf[last_off..last_off + states]);

    // Reverse-mode backpropagation through forward DP recursion
    let mut grad_alpha = vec![0.0_f64; time_len * states];
    let mut grad_log_trans = vec![0.0_f64; states * states];

    for state_idx in 0..states {
        grad_alpha[last_off + state_idx] = (alpha_buf[last_off + state_idx] - log_z).exp();
    }

    for step in (0..time_len).rev() {
        let curr_off = step * states;
        let obs_val = hmm.y[step];
        for state_idx in 0..states {
            let g_curr = grad_alpha[curr_off + state_idx];
            let mu = theta[hmm.mu_offset + state_idx];
            let sd = hmm.sigma.eval(theta, state_idx);
            let diff = obs_val - mu;
            let inv_sd2 = 1.0 / (sd * sd);
            g_theta[hmm.mu_offset + state_idx] += g_curr * diff * inv_sd2;
            hmm.sigma.add_grad(
                state_idx,
                g_curr * (diff * diff * inv_sd2 - 1.0) / sd,
                g_theta,
            );
        }
        if step > 0 {
            let prev_off = (step - 1) * states;
            for next_s in 0..states {
                let g_next = grad_alpha[curr_off + next_s];
                let lse = alpha_buf[curr_off + next_s] - emit_lp[curr_off + next_s];
                for prev_s in 0..states {
                    let tr_idx = prev_s * states + next_s;
                    let weight = (alpha_buf[prev_off + prev_s] + log_trans[tr_idx] - lse).exp();
                    let contrib = g_next * weight;
                    grad_alpha[prev_off + prev_s] += contrib;
                    grad_log_trans[tr_idx] += contrib;
                }
            }
        }
    }

    for state_idx in 0..states {
        let prob = theta[hmm.pi_offset + state_idx];
        g_theta[hmm.pi_offset + state_idx] += grad_alpha[state_idx] / prob;
    }
    for entry in 0..(states * states) {
        let prob = theta[hmm.trans_offset + entry];
        g_theta[hmm.trans_offset + entry] += grad_log_trans[entry] / prob;
    }

    Ok(log_z)
}

fn sample_categorical_log_probs(log_probs: &[f64], rng: &mut Substream) -> usize {
    let max_lp = log_probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = log_probs.iter().map(|&lp| (lp - max_lp).exp()).collect();
    let total: f64 = weights.iter().sum();
    let target = rng.uniform_f64() * total;
    let mut cdf = 0.0;
    for (idx, &wt) in weights.iter().enumerate() {
        cdf += wt;
        if target <= cdf {
            return idx;
        }
    }
    weights.len().saturating_sub(1)
}

fn ffbs_sample(hmm: &HmmBlock, theta: &[f64], rng: &mut Substream) -> Result<Vec<usize>, String> {
    let time_len = hmm.time_len;
    let states = hmm.state_count;
    if time_len == 0 {
        return Ok(Vec::new());
    }
    let (log_pi, log_trans) = validate_hmm_params(hmm, theta)
        .ok_or_else(|| "HMM parameters lie outside support during FFBS".to_owned())?;

    let mut alpha_buf = vec![f64::NEG_INFINITY; time_len * states];
    let mut scratch = vec![0.0_f64; states];

    for state_idx in 0..states {
        let mu = theta[hmm.mu_offset + state_idx];
        let sd = hmm.sigma.eval(theta, state_idx);
        let diff = hmm.y[0] - mu;
        alpha_buf[state_idx] =
            log_pi[state_idx] - HALF_LN_2PI - sd.ln() - 0.5 * diff * diff / (sd * sd);
    }

    for step in 1..time_len {
        let prev_off = (step - 1) * states;
        let curr_off = step * states;
        let obs_val = hmm.y[step];
        for next_s in 0..states {
            for prev_s in 0..states {
                scratch[prev_s] =
                    alpha_buf[prev_off + prev_s] + log_trans[prev_s * states + next_s];
            }
            let lse = log_sum_exp(&scratch);
            let mu = theta[hmm.mu_offset + next_s];
            let sd = hmm.sigma.eval(theta, next_s);
            let diff = obs_val - mu;
            alpha_buf[curr_off + next_s] =
                lse - HALF_LN_2PI - sd.ln() - 0.5 * diff * diff / (sd * sd);
        }
    }

    let mut path = vec![0usize; time_len];
    let last_off = (time_len - 1) * states;
    path[time_len - 1] = sample_categorical_log_probs(&alpha_buf[last_off..last_off + states], rng);

    for step in (0..time_len.saturating_sub(1)).rev() {
        let curr_off = step * states;
        let next_state = path[step + 1];
        for prev_s in 0..states {
            scratch[prev_s] =
                alpha_buf[curr_off + prev_s] + log_trans[prev_s * states + next_state];
        }
        path[step] = sample_categorical_log_probs(&scratch, rng);
    }

    Ok(path)
}

/// Kinds of eliminated blocks that [`Posterior::reconstruct`] samples back.
///
/// Within a single draw (`seed: u64`), every block draws from a strictly disjoint Philox
/// counter tuple `(seed, PhaseDomain::Reconstruction, chain_id = kind as u32, step_idx = block_idx as u64)`,
/// valid for up to `2^32` 4-word Philox blocks (~`8.5e9` scalar uniforms) per reconstructed block.
#[derive(Debug, Clone, Copy)]
#[repr(u32)]
enum ReconstructedBlock {
    Gaussian = 1,
    GaussianMv = 2,
    HmmPath = 3,
}

impl ReconstructedBlock {
    fn stream(self, seed: u64, block_idx: usize) -> Substream {
        Substream::new(
            seed,
            PhaseDomain::Reconstruction,
            self as u32,
            block_idx as u64,
        )
    }
}

/// Seed for [`Posterior::reconstruct`] at retained draw `draw` of chain `chain`.
///
/// Each `(root_seed, chain, draw)` draws a 64-bit collision-resistant seed from its own
/// disjoint Philox substream (`Posterior::reconstruct` accepts a `u64` seed). An arithmetic
/// progression of seeds would instead hand shifted copies of one stream to successive draws.
#[must_use]
pub fn reconstruction_seed(root_seed: u64, chain: u32, draw: u64) -> u64 {
    Substream::new(root_seed, PhaseDomain::Reconstruction, chain, draw).next_u64()
}

// ============================================================================
// Pass 4 Multivariate BlockDiag(k) Varying-Slopes Kernels (O(G * K^3))
// ============================================================================

#[allow(clippy::too_many_lines)]
fn bind_mv_block(
    mv: &crate::logquad_mv::BlockDiagMvElimination,
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<BlockDiagMvStats, String> {
    let group_count = resolve_dim_len(&plan.model, mv.group_dim, &data.dim_sizes);
    let feature_dim = resolve_dim_len(&plan.model, mv.feature_dim, &data.dim_sizes);
    let obs_count = resolve_dim_len(&plan.model, mv.obs_dim, &data.dim_sizes);

    let x_mat = data
        .reals
        .get(&mv.design_name)
        .ok_or_else(|| format!("missing mv BlockDiag design matrix `{}`", mv.design_name))?;
    if x_mat.len() != obs_count * feature_dim {
        return Err(format!(
            "design matrix `{}` len {} != {obs_count} * {feature_dim}",
            mv.design_name,
            x_mat.len()
        ));
    }
    let y_vec = data
        .reals
        .get(&mv.obs_y_name)
        .ok_or_else(|| format!("missing mv BlockDiag response `{}`", mv.obs_y_name))?;
    if y_vec.len() != obs_count {
        return Err(format!(
            "response `{}` len {} != {obs_count}",
            mv.obs_y_name,
            y_vec.len()
        ));
    }
    let group_map = data
        .ints
        .get(&mv.group_map_name)
        .ok_or_else(|| format!("missing mv BlockDiag group map `{}`", mv.group_map_name))?;
    if group_map.len() != obs_count {
        return Err(format!(
            "group map `{}` len {} != {obs_count}",
            mv.group_map_name,
            group_map.len()
        ));
    }

    let mu_offset = *var_c_offset_map
        .get(&mv.prior_mu_var)
        .ok_or_else(|| format!("missing prior mu var `{}`", mv.prior_mu_name))?;
    let tau_offset = match mv.prior_tau_var {
        Some(vid) => Some(
            *var_c_offset_map
                .get(&vid)
                .ok_or_else(|| format!("missing prior tau var {vid:?}"))?,
        ),
        None => None,
    };
    let chol_corr_offset = match mv.prior_chol_corr_var {
        Some(vid) => Some(
            *var_c_offset_map
                .get(&vid)
                .ok_or_else(|| format!("missing prior chol_corr var {vid:?}"))?,
        ),
        None => None,
    };
    let sigma_offset = *var_c_offset_map
        .get(&mv.obs_sigma_var)
        .ok_or_else(|| format!("missing obs sigma var {:?}", mv.obs_sigma_var))?;

    let mat_len = feature_dim * feature_dim;
    let mut n_g = vec![0usize; group_count];
    let mut gram_xx = vec![0.0_f64; group_count * mat_len];
    let mut cross_xy = vec![0.0_f64; group_count * feature_dim];
    let mut sum_sq_y = vec![0.0_f64; group_count];

    for (obs_idx, (&yi, &raw_g)) in y_vec.iter().zip(group_map).enumerate() {
        if !yi.is_finite() {
            return Err(format!(
                "non-finite entry in `{}` at {obs_idx}",
                mv.obs_y_name
            ));
        }
        #[allow(clippy::cast_possible_wrap)]
        if raw_g < 0 || raw_g >= group_count as i64 {
            return Err(format!(
                "IndexMap `{}` entry {raw_g} out of bounds for `{}` (size {group_count})",
                mv.group_map_name, mv.group_dim_name
            ));
        }
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        let grp = raw_g as usize;
        let x_row = &x_mat[obs_idx * feature_dim..(obs_idx + 1) * feature_dim];
        n_g[grp] += 1;
        sum_sq_y[grp] += yi * yi;
        let v_off = grp * feature_dim;
        let m_off = grp * mat_len;
        for (row, &xr) in x_row.iter().enumerate() {
            if !xr.is_finite() {
                return Err(format!(
                    "non-finite entry in `{}` at ({obs_idx}, {row})",
                    mv.design_name
                ));
            }
            cross_xy[v_off + row] += xr * yi;
            for (col, &xc) in x_row.iter().enumerate() {
                gram_xx[m_off + row * feature_dim + col] += xr * xc;
            }
        }
    }

    Ok(BlockDiagMvStats {
        eliminated_name: mv.eliminated_name.clone(),
        group_count,
        feature_dim,
        n_g,
        gram_xx,
        cross_xy,
        sum_sq_y,
        mu_offset,
        tau_offset,
        chol_corr_offset,
        sigma_offset,
    })
}

fn build_prior_chol(blk: &BlockDiagMvStats, theta: &[f64]) -> Option<Vec<f64>> {
    let dim = blk.feature_dim;
    let mut l0 = vec![0.0_f64; dim * dim];
    match (blk.tau_offset, blk.chol_corr_offset) {
        (Some(tau_off), Some(chol_off)) => {
            for row in 0..dim {
                let scale = theta[tau_off + row];
                if scale <= 0.0 || !scale.is_finite() {
                    return None;
                }
                for col in 0..=row {
                    l0[row * dim + col] = scale * theta[chol_off + row * dim + col];
                }
            }
        }
        (None, Some(chol_off)) => {
            for row in 0..dim {
                for col in 0..=row {
                    l0[row * dim + col] = theta[chol_off + row * dim + col];
                }
            }
        }
        (Some(tau_off), None) => {
            for row in 0..dim {
                let scale = theta[tau_off + row];
                if scale <= 0.0 || !scale.is_finite() {
                    return None;
                }
                l0[row * dim + row] = scale;
            }
        }
        (None, None) => return None,
    }
    for diag in 0..dim {
        let val = l0[diag * dim + diag];
        if val <= 0.0 || !val.is_finite() {
            return None;
        }
    }
    Some(l0)
}

fn lower_tri_factor(dim: usize, mat: &[f64]) -> Option<Vec<f64>> {
    let mut chol = mat.to_vec();
    cholesky_in_place(&mut chol, dim).ok()?;
    for row in 0..dim {
        for col in (row + 1)..dim {
            chol[row * dim + col] = 0.0;
        }
    }
    Some(chol)
}

fn solve_lower(dim: usize, lower: &[f64], rhs: &[f64]) -> Vec<f64> {
    let mut sol = vec![0.0_f64; dim];
    for row in 0..dim {
        let mut sum = rhs[row];
        for col in 0..row {
            sum -= lower[row * dim + col] * sol[col];
        }
        sol[row] = sum / lower[row * dim + row];
    }
    sol
}

fn solve_upper_from_lower_t(dim: usize, lower: &[f64], rhs: &[f64]) -> Vec<f64> {
    let mut sol = vec![0.0_f64; dim];
    for row in (0..dim).rev() {
        let mut sum = rhs[row];
        for col in (row + 1)..dim {
            sum -= lower[col * dim + row] * sol[col];
        }
        sol[row] = sum / lower[row * dim + row];
    }
    sol
}

fn invert_lower(dim: usize, lower: &[f64]) -> Option<Vec<f64>> {
    let mut inv = vec![0.0_f64; dim * dim];
    for row in 0..dim {
        let diag = lower[row * dim + row];
        if diag <= 0.0 || !diag.is_finite() {
            return None;
        }
        inv[row * dim + row] = 1.0 / diag;
        for col in (0..row).rev() {
            let mut sum = 0.0_f64;
            for mid in col..row {
                sum += lower[row * dim + mid] * inv[mid * dim + col];
            }
            inv[row * dim + col] = -sum / diag;
        }
    }
    Some(inv)
}

/// Computes `M^T * M` where `M` is lower-triangular (used for `P = R^{-T} R^{-1}`).
fn gram_lower_transpose(dim: usize, lower: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim * dim];
    for row in 0..dim {
        for col in 0..dim {
            let start = row.max(col);
            let mut sum = 0.0_f64;
            for mid in start..dim {
                sum += lower[mid * dim + row] * lower[mid * dim + col];
            }
            out[row * dim + col] = sum;
        }
    }
    out
}

/// Computes `L * L^T` where `L` is lower-triangular (used for `Sigma_0 = L_0 L_0^T`).
fn gram_lower(dim: usize, lower: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim * dim];
    for row in 0..dim {
        for col in 0..dim {
            let end = row.min(col);
            let mut sum = 0.0_f64;
            for mid in 0..=end {
                sum += lower[row * dim + mid] * lower[col * dim + mid];
            }
            out[row * dim + col] = sum;
        }
    }
    out
}

fn mat_vec(dim: usize, mat: &[f64], vec: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim];
    for row in 0..dim {
        let mut sum = 0.0_f64;
        for col in 0..dim {
            sum += mat[row * dim + col] * vec[col];
        }
        out[row] = sum;
    }
    out
}

fn mat_mul_sq(dim: usize, lhs: &[f64], rhs: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim * dim];
    for row in 0..dim {
        for col in 0..dim {
            let mut sum = 0.0_f64;
            for mid in 0..dim {
                sum += lhs[row * dim + mid] * rhs[mid * dim + col];
            }
            out[row * dim + col] = sum;
        }
    }
    out
}

#[allow(clippy::too_many_lines)]
fn mv_block_val_grad(
    blk: &BlockDiagMvStats,
    theta: &[f64],
    g_theta: &mut [f64],
    site: SourceSpan,
) -> Result<f64, Outcome> {
    let dim = blk.feature_dim;
    let mat_len = dim * dim;
    let Some(l0) = build_prior_chol(blk, theta) else {
        return Err(Outcome::OutsideSupport);
    };
    let Some(inv_l0) = invert_lower(dim, &l0) else {
        return Err(Outcome::OutsideSupport);
    };
    let sigma = theta[blk.sigma_offset];
    if sigma <= 0.0 || !sigma.is_finite() {
        return Err(Outcome::OutsideSupport);
    }

    let p0 = gram_lower_transpose(dim, &inv_l0);
    let sigma0 = gram_lower(dim, &l0);
    let mu = &theta[blk.mu_offset..blk.mu_offset + dim];
    let b0 = mat_vec(dim, &p0, mu);
    let mu_p0_mu: f64 = mu.iter().zip(&b0).map(|(&mi, &bi)| mi * bi).sum();
    let log_det_l0: f64 = (0..dim).map(|d| l0[d * dim + d].ln()).sum();

    let sig2 = sigma * sigma;
    let inv_sig2 = 1.0 / sig2;
    let inv_sig3 = inv_sig2 / sigma;
    let ln_sigma = sigma.ln();

    let mut logp = 0.0_f64;
    let mut g_mu = vec![0.0_f64; dim];
    let mut g_p0 = vec![0.0_f64; mat_len];
    let mut g_sigma = 0.0_f64;
    let mut pg = vec![0.0_f64; mat_len];
    let mut bg = vec![0.0_f64; dim];
    let mut diff = vec![0.0_f64; dim];

    for grp in 0..blk.group_count {
        let mat_off = grp * mat_len;
        let vec_off = grp * dim;
        for ((dst, &p0_v), &g_v) in pg
            .iter_mut()
            .zip(&p0)
            .zip(&blk.gram_xx[mat_off..mat_off + mat_len])
        {
            *dst = p0_v + inv_sig2 * g_v;
        }
        for ((dst, &b0_v), &c_v) in bg
            .iter_mut()
            .zip(&b0)
            .zip(&blk.cross_xy[vec_off..vec_off + dim])
        {
            *dst = b0_v + inv_sig2 * c_v;
        }
        let Some(rg) = lower_tri_factor(dim, &pg) else {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::NonPositiveDefinite,
                message: format!(
                    "posterior precision matrix not positive definite for group {grp}"
                ),
            });
        };
        let Some(inv_rg) = invert_lower(dim, &rg) else {
            return Err(Outcome::OutsideSupport);
        };
        let post_cov = gram_lower_transpose(dim, &inv_rg);
        let tmp = solve_lower(dim, &rg, &bg);
        let mg = solve_upper_from_lower_t(dim, &rg, &tmp);

        let log_det_rg: f64 = (0..dim).map(|d| rg[d * dim + d].ln()).sum();
        let bg_mg: f64 = bg.iter().zip(&mg).map(|(&bi, &mi)| bi * mi).sum();
        #[allow(clippy::cast_precision_loss)]
        let ng_f = blk.n_g[grp] as f64;

        logp += 0.5 * bg_mg
            - log_det_rg
            - 0.5 * mu_p0_mu
            - log_det_l0
            - 0.5 * inv_sig2 * blk.sum_sq_y[grp]
            - ng_f * (ln_sigma + HALF_LN_2PI);

        for ((dst, &m_val), &mu_val) in diff.iter_mut().zip(&mg).zip(mu) {
            *dst = m_val - mu_val;
        }
        let p0_diff = mat_vec(dim, &p0, &diff);
        for (gm, &pd) in g_mu.iter_mut().zip(&p0_diff) {
            *gm += pd;
        }
        let mut tr_inv_pg_xtx = 0.0_f64;
        let mut quad_m_xtx_m = 0.0_f64;
        for row in 0..dim {
            for col in 0..dim {
                let idx = row * dim + col;
                g_p0[idx] += 0.5 * ((sigma0[idx] - post_cov[idx]) - diff[row] * diff[col]);
                let xtx_rc = blk.gram_xx[mat_off + idx];
                tr_inv_pg_xtx += post_cov[idx] * xtx_rc;
                quad_m_xtx_m += mg[row] * xtx_rc * mg[col];
            }
        }
        let m_xty: f64 = mg
            .iter()
            .zip(&blk.cross_xy[vec_off..vec_off + dim])
            .map(|(&m_val, &c_val)| m_val * c_val)
            .sum();
        let rss_m = quad_m_xtx_m - 2.0 * m_xty + blk.sum_sq_y[grp];
        g_sigma += (tr_inv_pg_xtx + rss_m) * inv_sig3 - ng_f / sigma;
    }

    for (row, &gm) in g_mu.iter().enumerate() {
        g_theta[blk.mu_offset + row] += gm;
    }
    g_theta[blk.sigma_offset] += g_sigma;

    // Pull symmetric g_p0 back through P_0 = L_0^{-T} L_0^{-1}:
    //   g_L0 = -2 * P_0 * g_P0 * L_0^{-T}
    let p0_gp0 = mat_mul_sq(dim, &p0, &g_p0);
    for row in 0..dim {
        for col in 0..=row {
            let mut acc = 0.0_f64;
            for mid in 0..=col {
                acc += p0_gp0[row * dim + mid] * inv_l0[col * dim + mid];
            }
            let gl0_rc = -2.0 * acc;
            match (blk.tau_offset, blk.chol_corr_offset) {
                (Some(tau_off), Some(chol_off)) => {
                    g_theta[tau_off + row] += gl0_rc * theta[chol_off + row * dim + col];
                    g_theta[chol_off + row * dim + col] += theta[tau_off + row] * gl0_rc;
                }
                (None, Some(chol_off)) => {
                    g_theta[chol_off + row * dim + col] += gl0_rc;
                }
                (Some(tau_off), None) => {
                    if row == col {
                        g_theta[tau_off + row] += gl0_rc;
                    }
                }
                (None, None) => unreachable!(),
            }
        }
    }

    Ok(logp)
}

fn reconstruct_mv_block(
    blk: &BlockDiagMvStats,
    theta: &[f64],
    rng: &mut Substream,
) -> Result<Vec<f64>, String> {
    let dim = blk.feature_dim;
    let mat_len = dim * dim;
    let l0 = build_prior_chol(blk, theta)
        .ok_or_else(|| "prior Cholesky factor outside positive support".to_owned())?;
    let inv_l0 =
        invert_lower(dim, &l0).ok_or_else(|| "prior Cholesky factor not invertible".to_owned())?;
    let p0 = gram_lower_transpose(dim, &inv_l0);
    let mu = &theta[blk.mu_offset..blk.mu_offset + dim];
    let b0 = mat_vec(dim, &p0, mu);
    let sigma = theta[blk.sigma_offset];
    if sigma <= 0.0 || !sigma.is_finite() {
        return Err("sigma must be strictly positive".into());
    }
    let inv_sig2 = 1.0 / (sigma * sigma);

    let mut samples = Vec::with_capacity(blk.group_count * dim);
    let mut pg = vec![0.0_f64; mat_len];
    let mut bg = vec![0.0_f64; dim];
    let mut z_draw = vec![0.0_f64; dim];

    for grp in 0..blk.group_count {
        let mat_off = grp * mat_len;
        let vec_off = grp * dim;
        for ((dst, &p0_v), &g_v) in pg
            .iter_mut()
            .zip(&p0)
            .zip(&blk.gram_xx[mat_off..mat_off + mat_len])
        {
            *dst = p0_v + inv_sig2 * g_v;
        }
        for ((dst, &b0_v), &c_v) in bg
            .iter_mut()
            .zip(&b0)
            .zip(&blk.cross_xy[vec_off..vec_off + dim])
        {
            *dst = b0_v + inv_sig2 * c_v;
        }
        let rg = lower_tri_factor(dim, &pg)
            .ok_or_else(|| format!("posterior precision not SPD for group {grp}"))?;
        let tmp = solve_lower(dim, &rg, &bg);
        let mean = solve_upper_from_lower_t(dim, &rg, &tmp);
        for z_val in &mut z_draw {
            *z_val = rng.normal_f64();
        }
        let delta = solve_upper_from_lower_t(dim, &rg, &z_draw);
        for (&m_val, &d_val) in mean.iter().zip(&delta) {
            samples.push(m_val + d_val);
        }
    }
    Ok(samples)
}
