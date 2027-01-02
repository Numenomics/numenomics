//! Uncollapsed latent-Gaussian GP / GMRF specification and exact equivalence verification
//! for Layer-2 `ESS + ASIS`.

use std::collections::HashMap;

use numenomics_core::special::{HALF_LN_2PI, lgamma};
use serde::{Deserialize, Serialize};

use crate::compiled_density::{CompiledDensity, DensityScratch};
use crate::graph::expr::apply_un;
use crate::graph::{
    BinOp, CompiledSubDensity, FactorGraph, FactorKind, FactorNode, LocalTape, TNode,
};
use crate::linalg::cholesky_f64;
use crate::scalar::Real;

use super::scalar_expr::{CompiledScalarExpr, TapeScratch};

/// Prior parameterization for an uncollapsed latent Gaussian GP / GMRF block eligible for
/// `ESS + ASIS` (`NumenomicsPPL.V010EllipticalAsis`, `pudding#189`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EssAsisPriorParam {
    /// Centered covariance prior `f | φ ~ mv_normal(μ(φ), K(φ))` (`L(φ) = chol(K(φ))`).
    Covariance,
    /// Centered Cholesky prior `f | φ ~ mv_normal_chol(μ(φ), L(φ))` (`K(φ) = L(φ) L(φ)^T`).
    Cholesky,
}

/// Parametric covariance or Cholesky-factor kernel specification over hyperparameter
/// coordinates `φ` (`0..phi_coords.len()`) for [`EssAsisGpSpec`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum EssAsisKernelSpec {
    /// Squared-exponential (RBF) covariance:
    /// `K_{ij}(φ) = α(φ)² exp(-0.5 * sq_dist_{ij} / ℓ(φ)²) + diag_jitter_i δ_{ij}`.
    Rbf {
        /// Row-major `N × N` symmetric nonnegative squared-distance matrix (`diag == 0`).
        sq_dist: Vec<f64>,
        /// Additive diagonal jitter `diag_jitter_i >= 0` (length `N`).
        diag_jitter: Vec<f64>,
        /// Amplitude `α(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        amplitude_expr: CompiledScalarExpr,
        /// Length-scale `ℓ(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        length_scale_expr: CompiledScalarExpr,
    },
    /// Matérn-3/2 covariance:
    /// `K_{ij}(φ) = α(φ)² (1 + s) exp(-s) + diag_jitter_i δ_{ij}`, `s = √3 * dist_{ij} / ℓ(φ)`.
    Matern32 {
        /// Row-major `N × N` symmetric nonnegative Euclidean distance matrix (`diag == 0`).
        dist: Vec<f64>,
        /// Additive diagonal jitter `diag_jitter_i >= 0` (length `N`).
        diag_jitter: Vec<f64>,
        /// Amplitude `α(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        amplitude_expr: CompiledScalarExpr,
        /// Length-scale `ℓ(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        length_scale_expr: CompiledScalarExpr,
    },
    /// Matérn-5/2 covariance:
    /// `K_{ij}(φ) = α(φ)² (1 + s + s²/3) exp(-s) + diag_jitter_i δ_{ij}`, `s = √5 * dist_{ij} / ℓ(φ)`.
    Matern52 {
        /// Row-major `N × N` symmetric nonnegative Euclidean distance matrix (`diag == 0`).
        dist: Vec<f64>,
        /// Additive diagonal jitter `diag_jitter_i >= 0` (length `N`).
        diag_jitter: Vec<f64>,
        /// Amplitude `α(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        amplitude_expr: CompiledScalarExpr,
        /// Length-scale `ℓ(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        length_scale_expr: CompiledScalarExpr,
    },
    /// Scaled constant covariance or Cholesky factor:
    /// - When `is_cholesky == false`: `K(φ) = scale(φ) * base_matrix + diag_jitter * I`
    ///   (for `scale(φ) > 0`, e.g. `α(φ)² * R_0`).
    /// - When `is_cholesky == true`: `L(φ) = scale(φ) * base_matrix` (`scale(φ) > 0`,
    ///   lower-triangular `base_matrix` with positive diagonal).
    ScaledBaseMatrix {
        /// Row-major `N × N` constant base matrix (symmetric SPD or lower-triangular Cholesky).
        base_matrix: Vec<f64>,
        /// Additive diagonal jitter `diag_jitter_i >= 0` (length `N`; ignored when `is_cholesky`).
        diag_jitter: Vec<f64>,
        /// Positive scalar multiplier `scale(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        scale_expr: CompiledScalarExpr,
        /// `true` iff `base_matrix` is already a lower-triangular Cholesky factor `L_0`.
        is_cholesky: bool,
    },
}

/// Observation likelihood family `L(y | f, φ)` paired with an uncollapsed latent Gaussian
/// GP / GMRF block in [`EssAsisGpSpec`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum EssAsisLikelihoodSpec {
    /// Poisson log-rate likelihood:
    /// `y[i] ~ Poisson(exp(log_offset[i] + shift(φ) + f[i]))`.
    PoissonLog {
        /// Non-negative observed counts `y[0..N]`.
        counts: Vec<f64>,
        /// Finite constant log-exposure / offset `log_offset[0..N]`.
        log_offset: Vec<f64>,
        /// Optional scalar shift `shift(φ)` in `phi_coords` indexing (`0..d_phi`).
        linear_shift_expr: Option<CompiledScalarExpr>,
    },
    /// Bernoulli logit likelihood:
    /// `y[i] ~ BernoulliLogit(offset[i] + shift(φ) + f[i])`.
    BernoulliLogit {
        /// Observed binary outcomes `{0.0, 1.0}` of length `N`.
        y: Vec<f64>,
        /// Finite constant offsets `offset[0..N]`.
        offset: Vec<f64>,
        /// Optional scalar shift `shift(φ)` in `phi_coords` indexing (`0..d_phi`).
        linear_shift_expr: Option<CompiledScalarExpr>,
    },
    /// Binomial logit likelihood:
    /// `successes[i] ~ BinomialLogit(trials[i], offset[i] + shift(φ) + f[i])`.
    BinomialLogit {
        /// Observed successes `0 <= successes[i] <= trials[i]` (length `N`).
        successes: Vec<f64>,
        /// Trial counts `trials[i] >= 0` (length `N`).
        trials: Vec<f64>,
        /// Finite constant offsets `offset[0..N]`.
        offset: Vec<f64>,
        /// Optional scalar shift `shift(φ)` in `phi_coords` indexing (`0..d_phi`).
        linear_shift_expr: Option<CompiledScalarExpr>,
    },
    /// Student-`t` robust observation likelihood:
    /// `y[i] ~ StudentT(df(φ), offset[i] + shift(φ) + f[i], scale(φ))`.
    StudentT {
        /// Finite observed responses `y[0..N]`.
        y: Vec<f64>,
        /// Finite constant offsets `offset[0..N]`.
        offset: Vec<f64>,
        /// Degrees of freedom `df(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        df_expr: CompiledScalarExpr,
        /// Observation scale `scale(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        scale_expr: CompiledScalarExpr,
        /// Optional scalar shift `shift(φ)` in `phi_coords` indexing (`0..d_phi`).
        linear_shift_expr: Option<CompiledScalarExpr>,
    },
    /// Uncollapsed Gaussian observation likelihood (used ONLY when Gaussian GP collapse did
    /// NOT already marginalize `f`, e.g. centered GP lengthscale funnels):
    /// `y[i] ~ Normal(offset[i] + shift(φ) + f[i], scale(φ))`.
    Normal {
        /// Finite observed responses `y[0..N]`.
        y: Vec<f64>,
        /// Finite constant offsets `offset[0..N]`.
        offset: Vec<f64>,
        /// Observation scale `scale(φ) > 0` in `phi_coords` indexing (`0..d_phi`).
        scale_expr: CompiledScalarExpr,
        /// Optional scalar shift `shift(φ)` in `phi_coords` indexing (`0..d_phi`).
        linear_shift_expr: Option<CompiledScalarExpr>,
    },
}

impl EssAsisLikelihoodSpec {
    /// Returns `true` iff this likelihood is non-Gaussian (non-conjugate to the Gaussian prior).
    #[must_use]
    pub const fn is_non_gaussian(&self) -> bool {
        !matches!(self, Self::Normal { .. })
    }

    /// Returns `true` iff `log L(y | f, φ)` directly depends on `φ` (so centered `φ | f`
    /// must re-evaluate the likelihood).
    #[must_use]
    pub fn depends_on_phi(&self) -> bool {
        match self {
            Self::PoissonLog {
                linear_shift_expr, ..
            }
            | Self::BernoulliLogit {
                linear_shift_expr, ..
            }
            | Self::BinomialLogit {
                linear_shift_expr, ..
            } => linear_shift_expr
                .as_ref()
                .is_some_and(|e| !e.deps.is_empty()),
            Self::StudentT {
                df_expr,
                scale_expr,
                linear_shift_expr,
                ..
            } => {
                !df_expr.deps.is_empty()
                    || !scale_expr.deps.is_empty()
                    || linear_shift_expr
                        .as_ref()
                        .is_some_and(|e| !e.deps.is_empty())
            }
            Self::Normal {
                scale_expr,
                linear_shift_expr,
                ..
            } => {
                !scale_expr.deps.is_empty()
                    || linear_shift_expr
                        .as_ref()
                        .is_some_and(|e| !e.deps.is_empty())
            }
        }
    }
}

/// Structural provenance of an [`EssAsisGpSpec`], gating whether density replacement
/// (`EssAsisSpecModel`) is permitted during Cascade Layer-2 `ESS + ASIS`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EssAsisProvenance {
    /// Externally supplied, manually constructed, or deserialized without compiler structural
    /// verification. Local probe checks alone cannot rule out extra potentials outside probe
    /// support, so unverified specs are NEVER permitted to replace the outer target density.
    #[default]
    Unverified,
    /// Structurally extracted directly from the exact compiled model IR by a trusted compiler
    /// lift (e.g. `numenomics-passes::runtime::model_graph::build_model_graph`), proving
    /// complete factor coverage (unique Gaussian latent prior + unique observed likelihood +
    /// compiled non-opaque `phi_prior_graph` + zero modifiers).
    CompilerVerified,
}

/// Structural specification for an uncollapsed latent-Gaussian GP / GMRF block eligible for
/// Cascade Layer-2 `ESS + ASIS` (`C3-A3`: standard adaptive Elliptical Slice Sampling on
/// `f | φ, y` + centered/non-centered ASIS interweaving + warmup-only Vihola RAM on `φ`,
/// formally verified in `NumenomicsPPL.V010EllipticalAsis` (`pudding#189`) and
/// `NumenomicsPPL.V010OmelyanSymplectic` (`pudding#195`)).
///
/// All fields are private and exposed strictly via read-only getters so external crates
/// cannot mutate `likelihood`, `kernel`, `phi_prior_graph`, or `mean_exprs` after
/// structural verification:
///
/// ```compile_fail
/// use numenomics_ir::{EssAsisGpSpec, CompiledScalarExpr, graph::Expr};
/// fn mutate(spec: &mut EssAsisGpSpec) {
///     spec.mean_exprs[0] = CompiledScalarExpr::from_expr(&Expr::c(0.0));
/// }
/// ```
///
/// ```compile_fail
/// use numenomics_ir::{EssAsisGpSpec, EssAsisLikelihoodSpec};
/// fn mutate_lik(spec: &mut EssAsisGpSpec, lik: EssAsisLikelihoodSpec) {
///     spec.likelihood = lik;
/// }
/// ```
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EssAsisGpSpec {
    /// Dimension `N` of the latent Gaussian field `f` (`N == latent_coords.len()`).
    pub(super) n_latent: usize,
    /// Unconstrained coordinate indices of `f` (length `n_latent`).
    pub(super) latent_coords: Vec<usize>,
    /// Unconstrained coordinate indices of hyperparameters `φ` (length `d_phi`).
    pub(super) phi_coords: Vec<usize>,
    /// Prior parameterization (`mv_normal` covariance or `mv_normal_chol` Cholesky factor).
    pub(super) prior_param: EssAsisPriorParam,
    /// Prior mean `μ_i(φ)` expressions in `phi_coords` indexing (`0..d_phi`, length `n_latent`).
    pub(super) mean_exprs: Vec<CompiledScalarExpr>,
    /// Parametric covariance or Cholesky-factor kernel `K(φ)` / `L(φ)`.
    pub(super) kernel: EssAsisKernelSpec,
    /// Observation likelihood `L(y | f, φ)`.
    pub(super) likelihood: EssAsisLikelihoodSpec,
    /// Factor graph over `0..d_phi` encoding the exact unconstrained prior `log p(φ)`
    /// (including Pass-6 support bijector log-Jacobians).
    pub(super) phi_prior_graph: FactorGraph,
    /// Optional initial unconstrained hyperparameter center `φ_0` (length `d_phi`); defaults
    /// to zeros when `None`.
    #[serde(default)]
    pub(super) initial_phi: Option<Vec<f64>>,
    /// `true` iff any factor in the model carried an unsupported distribution modifier
    /// (truncation, censoring, missingness, power scaling) — causes fail-closed rejection.
    #[serde(default)]
    pub(super) has_unsupported_modifiers: bool,
    /// `true` iff coordinates and expressions are bound to the post-affine-peel frame.
    #[serde(default)]
    pub(super) requires_affine_peel: bool,
    /// Non-serialized structural provenance; deserialized specs always default to
    /// [`EssAsisProvenance::Unverified`].
    #[serde(skip)]
    pub(super) provenance: EssAsisProvenance,
    /// Structural fingerprint of the exact [`ModelGraph`] that verified this spec.
    /// Non-serialized so deserialized or cross-graph specs never inherit verification.
    #[serde(skip)]
    pub(super) graph_fingerprint: Option<u64>,
}

impl EssAsisGpSpec {
    /// Construct an externally supplied / unverified [`EssAsisGpSpec`].
    ///
    /// Carries [`EssAsisProvenance::Unverified`] and `graph_fingerprint = None`. Must pass
    /// [`ModelGraph::verify_and_attach_ess_asis_gp`] against a matching [`ModelGraph`]
    /// before density replacement is permitted.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new_unverified(
        n_latent: usize,
        latent_coords: Vec<usize>,
        phi_coords: Vec<usize>,
        prior_param: EssAsisPriorParam,
        mean_exprs: Vec<CompiledScalarExpr>,
        kernel: EssAsisKernelSpec,
        likelihood: EssAsisLikelihoodSpec,
        phi_prior_graph: FactorGraph,
        initial_phi: Option<Vec<f64>>,
        has_unsupported_modifiers: bool,
        requires_affine_peel: bool,
    ) -> Self {
        Self {
            n_latent,
            latent_coords,
            phi_coords,
            prior_param,
            mean_exprs,
            kernel,
            likelihood,
            phi_prior_graph,
            initial_phi,
            has_unsupported_modifiers,
            requires_affine_peel,
            provenance: EssAsisProvenance::Unverified,
            graph_fingerprint: None,
        }
    }

    /// Dimension `N` of the latent Gaussian field `f`.
    #[must_use]
    pub const fn n_latent(&self) -> usize {
        self.n_latent
    }

    /// Unconstrained coordinate indices of `f`.
    #[must_use]
    pub fn latent_coords(&self) -> &[usize] {
        &self.latent_coords
    }

    /// Unconstrained coordinate indices of hyperparameters `φ`.
    #[must_use]
    pub fn phi_coords(&self) -> &[usize] {
        &self.phi_coords
    }

    /// Prior parameterization (`mv_normal` covariance or `mv_normal_chol` Cholesky factor).
    #[must_use]
    pub const fn prior_param(&self) -> EssAsisPriorParam {
        self.prior_param
    }

    /// Prior mean `μ_i(φ)` scalar expression tapes in `0..d_phi` indexing.
    #[must_use]
    pub fn mean_exprs(&self) -> &[CompiledScalarExpr] {
        &self.mean_exprs
    }

    /// Parametric covariance or Cholesky-factor kernel `K(φ)` / `L(φ)`.
    #[must_use]
    pub const fn kernel(&self) -> &EssAsisKernelSpec {
        &self.kernel
    }

    /// Observation likelihood `L(y | f, φ)`.
    #[must_use]
    pub const fn likelihood(&self) -> &EssAsisLikelihoodSpec {
        &self.likelihood
    }

    /// Factor graph over `0..d_phi` encoding the exact unconstrained prior `log p(φ)`.
    #[must_use]
    pub const fn phi_prior_graph(&self) -> &FactorGraph {
        &self.phi_prior_graph
    }

    /// Optional initial unconstrained hyperparameter center `φ_0`.
    #[must_use]
    pub fn initial_phi(&self) -> Option<&[f64]> {
        self.initial_phi.as_deref()
    }

    /// `true` iff the model carried an unsupported distribution modifier.
    #[must_use]
    pub const fn has_unsupported_modifiers(&self) -> bool {
        self.has_unsupported_modifiers
    }

    /// `true` iff coordinates and expressions are bound to the post-affine-peel frame.
    #[must_use]
    pub const fn requires_affine_peel(&self) -> bool {
        self.requires_affine_peel
    }

    /// Structural provenance of this specification.
    #[must_use]
    pub const fn provenance(&self) -> EssAsisProvenance {
        self.provenance
    }

    /// Returns `true` iff this specification carries [`EssAsisProvenance::CompilerVerified`]
    /// bound to a [`ModelGraph`] structural fingerprint.
    #[must_use]
    pub const fn is_compiler_verified(&self) -> bool {
        matches!(self.provenance, EssAsisProvenance::CompilerVerified)
            && self.graph_fingerprint.is_some()
    }

    /// Structural fingerprint of the [`ModelGraph`] that verified this specification, if any.
    #[must_use]
    pub const fn graph_fingerprint(&self) -> Option<u64> {
        self.graph_fingerprint
    }

    /// Verify that `latent_coords` and `phi_coords` form a disjoint, complete partition of
    /// `0..total_dim` and that `mean_exprs.len() == n_latent`.
    #[must_use]
    pub fn is_valid_partition(&self, total_dim: usize) -> bool {
        if self.latent_coords.len() != self.n_latent
            || self.mean_exprs.len() != self.n_latent
            || self.n_latent.checked_add(self.phi_coords.len()) != Some(total_dim)
        {
            return false;
        }
        let mut seen = vec![false; total_dim];
        for &idx in self.latent_coords.iter().chain(self.phi_coords.iter()) {
            if idx >= total_dim || seen[idx] {
                return false;
            }
            seen[idx] = true;
        }
        seen.iter().all(|&s| s)
    }

    /// Validate EVERY scalar expression tape in `mean_exprs`, `kernel`, and `likelihood`
    /// against `d_phi = self.phi_coords.len()`, ensuring no out-of-bounds slot index,
    /// invalid tape root, malformed operand reference, or `Hole` node can panic during
    /// evaluation.
    #[must_use]
    pub fn validate_expr_tapes(&self) -> bool {
        let d_phi = self.phi_coords.len();
        if self.mean_exprs.len() != self.n_latent {
            return false;
        }
        if !self.mean_exprs.iter().all(|e| e.validate_slots(d_phi)) {
            return false;
        }
        let kernel_ok = match &self.kernel {
            EssAsisKernelSpec::Rbf {
                amplitude_expr,
                length_scale_expr,
                ..
            }
            | EssAsisKernelSpec::Matern32 {
                amplitude_expr,
                length_scale_expr,
                ..
            }
            | EssAsisKernelSpec::Matern52 {
                amplitude_expr,
                length_scale_expr,
                ..
            } => amplitude_expr.validate_slots(d_phi) && length_scale_expr.validate_slots(d_phi),
            EssAsisKernelSpec::ScaledBaseMatrix { scale_expr, .. } => {
                scale_expr.validate_slots(d_phi)
            }
        };
        if !kernel_ok {
            return false;
        }
        match &self.likelihood {
            EssAsisLikelihoodSpec::PoissonLog {
                linear_shift_expr, ..
            }
            | EssAsisLikelihoodSpec::BernoulliLogit {
                linear_shift_expr, ..
            }
            | EssAsisLikelihoodSpec::BinomialLogit {
                linear_shift_expr, ..
            } => linear_shift_expr
                .as_ref()
                .is_none_or(|e| e.validate_slots(d_phi)),
            EssAsisLikelihoodSpec::StudentT {
                df_expr,
                scale_expr,
                linear_shift_expr,
                ..
            } => {
                df_expr.validate_slots(d_phi)
                    && scale_expr.validate_slots(d_phi)
                    && linear_shift_expr
                        .as_ref()
                        .is_none_or(|e| e.validate_slots(d_phi))
            }
            EssAsisLikelihoodSpec::Normal {
                scale_expr,
                linear_shift_expr,
                ..
            } => {
                scale_expr.validate_slots(d_phi)
                    && linear_shift_expr
                        .as_ref()
                        .is_none_or(|e| e.validate_slots(d_phi))
            }
        }
    }
}

/// Evaluate a `LocalTape` at constrained slot values `con`, writing all node values into `vals`.
pub(super) fn eval_local_tape_vals(
    tape: &LocalTape,
    con: &[f64],
    vals: &mut Vec<f64>,
) -> Result<(), String> {
    let n = tape.nodes.len();
    vals.resize(n, 0.0);
    for (i, node) in tape.nodes.iter().enumerate() {
        vals[i] = match *node {
            TNode::Const(x) => x,
            TNode::Slot(s) => *con
                .get(s)
                .ok_or_else(|| format!("tape slot {s} out of bounds for len {}", con.len()))?,
            TNode::Hole => return Err("tape contains Hole node".into()),
            TNode::Un(op, a) => apply_un(op, &vals[a as usize]),
            TNode::Bin(op, a, b) => match op {
                BinOp::Add => vals[a as usize] + vals[b as usize],
                BinOp::Sub => vals[a as usize] - vals[b as usize],
                BinOp::Mul => vals[a as usize] * vals[b as usize],
                BinOp::Div => vals[a as usize] / vals[b as usize],
                BinOp::LogAddExp => f64::log_add_exp(&vals[a as usize], &vals[b as usize]),
                BinOp::LogDiffExp => f64::log_diff_exp(&vals[a as usize], &vals[b as usize]),
                BinOp::Max => f64::fmax(&vals[a as usize], &vals[b as usize]),
                BinOp::Min => f64::fmin(&vals[a as usize], &vals[b as usize]),
                BinOp::Log1pSqDiv => f64::log1p_sq_div(&vals[a as usize], &vals[b as usize]),
            },
        };
    }
    Ok(())
}

/// Evaluate `spec`'s exact joint log-density `log p(φ) + log N(f | μ(φ), L(φ) L(φ)ᵀ) + log L(y | f, φ)`
/// at unconstrained point `(phi, f)` for semantic verification against `FactorGraph`.
pub(super) fn eval_ess_asis_spec_joint(
    spec: &EssAsisGpSpec,
    compiled_phi: &CompiledDensity,
    phi: &[f64],
    f: &[f64],
    density_sc: &mut DensityScratch,
    tape_sc: &mut TapeScratch,
) -> f64 {
    let n = spec.n_latent;
    if !phi.iter().all(|v| v.is_finite()) || !f.iter().all(|v| v.is_finite()) {
        return f64::NEG_INFINITY;
    }
    let lp_phi = compiled_phi.log_density(phi, density_sc);
    if !lp_phi.is_finite() {
        return f64::NEG_INFINITY;
    }

    // Build prior Cholesky factor `L(φ)`.
    let mut l_mat = vec![0.0_f64; n * n];
    match &spec.kernel {
        EssAsisKernelSpec::Rbf {
            sq_dist,
            diag_jitter,
            amplitude_expr,
            length_scale_expr,
        } => {
            if sq_dist.len() != n * n || diag_jitter.len() != n {
                return f64::NEG_INFINITY;
            }
            let amp = amplitude_expr.eval_val(phi, tape_sc);
            let ell = length_scale_expr.eval_val(phi, tape_sc);
            if !(amp.is_finite() && amp > 0.0 && ell.is_finite() && ell > 0.0) {
                return f64::NEG_INFINITY;
            }
            let a2 = amp * amp;
            let inv_2l2 = 0.5 / (ell * ell);
            for i in 0..n {
                let d_ii = a2 + diag_jitter[i];
                if !(d_ii.is_finite() && d_ii > 0.0) {
                    return f64::NEG_INFINITY;
                }
                l_mat[i * n + i] = d_ii;
                for j in 0..i {
                    let v = a2 * (-sq_dist[i * n + j] * inv_2l2).exp();
                    l_mat[i * n + j] = v;
                    l_mat[j * n + i] = v;
                }
            }
            if cholesky_f64(&mut l_mat, n).is_err() {
                return f64::NEG_INFINITY;
            }
        }
        EssAsisKernelSpec::Matern32 {
            dist,
            diag_jitter,
            amplitude_expr,
            length_scale_expr,
        } => {
            if dist.len() != n * n || diag_jitter.len() != n {
                return f64::NEG_INFINITY;
            }
            let amp = amplitude_expr.eval_val(phi, tape_sc);
            let ell = length_scale_expr.eval_val(phi, tape_sc);
            if !(amp.is_finite() && amp > 0.0 && ell.is_finite() && ell > 0.0) {
                return f64::NEG_INFINITY;
            }
            let a2 = amp * amp;
            let s3 = 3.0_f64.sqrt() / ell;
            for i in 0..n {
                let d_ii = a2 + diag_jitter[i];
                if !(d_ii.is_finite() && d_ii > 0.0) {
                    return f64::NEG_INFINITY;
                }
                l_mat[i * n + i] = d_ii;
                for j in 0..i {
                    let s = dist[i * n + j] * s3;
                    let v = a2 * (1.0 + s) * (-s).exp();
                    l_mat[i * n + j] = v;
                    l_mat[j * n + i] = v;
                }
            }
            if cholesky_f64(&mut l_mat, n).is_err() {
                return f64::NEG_INFINITY;
            }
        }
        EssAsisKernelSpec::Matern52 {
            dist,
            diag_jitter,
            amplitude_expr,
            length_scale_expr,
        } => {
            if dist.len() != n * n || diag_jitter.len() != n {
                return f64::NEG_INFINITY;
            }
            let amp = amplitude_expr.eval_val(phi, tape_sc);
            let ell = length_scale_expr.eval_val(phi, tape_sc);
            if !(amp.is_finite() && amp > 0.0 && ell.is_finite() && ell > 0.0) {
                return f64::NEG_INFINITY;
            }
            let a2 = amp * amp;
            let s5 = 5.0_f64.sqrt() / ell;
            for i in 0..n {
                let d_ii = a2 + diag_jitter[i];
                if !(d_ii.is_finite() && d_ii > 0.0) {
                    return f64::NEG_INFINITY;
                }
                l_mat[i * n + i] = d_ii;
                for j in 0..i {
                    let s = dist[i * n + j] * s5;
                    let v = a2 * (1.0 + s + s * s / 3.0) * (-s).exp();
                    l_mat[i * n + j] = v;
                    l_mat[j * n + i] = v;
                }
            }
            if cholesky_f64(&mut l_mat, n).is_err() {
                return f64::NEG_INFINITY;
            }
        }
        EssAsisKernelSpec::ScaledBaseMatrix {
            base_matrix,
            diag_jitter,
            scale_expr,
            is_cholesky,
        } => {
            if base_matrix.len() != n * n || diag_jitter.len() != n {
                return f64::NEG_INFINITY;
            }
            let scale = scale_expr.eval_val(phi, tape_sc);
            if !(scale.is_finite() && scale > 0.0) {
                return f64::NEG_INFINITY;
            }
            if *is_cholesky {
                for i in 0..n {
                    for j in 0..=i {
                        l_mat[i * n + j] = scale * base_matrix[i * n + j];
                    }
                    if !(l_mat[i * n + i] > 0.0 && l_mat[i * n + i].is_finite()) {
                        return f64::NEG_INFINITY;
                    }
                }
            } else {
                for i in 0..n {
                    let d_ii = scale * base_matrix[i * n + i] + diag_jitter[i];
                    if !(d_ii.is_finite() && d_ii > 0.0) {
                        return f64::NEG_INFINITY;
                    }
                    l_mat[i * n + i] = d_ii;
                    for j in 0..i {
                        let v = scale * base_matrix[i * n + j];
                        l_mat[i * n + j] = v;
                        l_mat[j * n + i] = v;
                    }
                }
                if cholesky_f64(&mut l_mat, n).is_err() {
                    return f64::NEG_INFINITY;
                }
            }
        }
    }

    // Solve `L * work = f - mu(φ)` for `log N(f | mu, L L^T)`.
    let mut work = vec![0.0_f64; n];
    for i in 0..n {
        let mu_i = spec.mean_exprs[i].eval_val(phi, tape_sc);
        if !mu_i.is_finite() {
            return f64::NEG_INFINITY;
        }
        let diag = l_mat[i * n + i];
        if !(diag > 0.0 && diag.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let mut s = f[i] - mu_i;
        for j in 0..i {
            s -= l_mat[i * n + j] * work[j];
        }
        work[i] = s / diag;
    }
    let quad: f64 = work.iter().map(|v| v * v).sum();
    let log_det_l: f64 = (0..n).map(|i| l_mat[i * n + i].ln()).sum();
    let lp_f = -0.5 * quad - log_det_l - (n as f64) * HALF_LN_2PI;
    if !lp_f.is_finite() {
        return f64::NEG_INFINITY;
    }

    // Evaluate observation log-likelihood `log L(y | f, φ)`.
    let lp_lik = match &spec.likelihood {
        EssAsisLikelihoodSpec::PoissonLog {
            counts,
            log_offset,
            linear_shift_expr,
        } => {
            if counts.len() != n || log_offset.len() != n {
                return f64::NEG_INFINITY;
            }
            let shift = linear_shift_expr
                .as_ref()
                .map_or(0.0, |e| e.eval_val(phi, tape_sc));
            if !shift.is_finite() {
                return f64::NEG_INFINITY;
            }
            let mut s = 0.0_f64;
            for i in 0..n {
                let eta = log_offset[i] + shift + f[i];
                if !eta.is_finite() || eta > 500.0 || counts[i] < 0.0 || !counts[i].is_finite() {
                    return f64::NEG_INFINITY;
                }
                s += counts[i] * eta - eta.exp() - lgamma(counts[i] + 1.0);
            }
            s
        }
        EssAsisLikelihoodSpec::BernoulliLogit {
            y,
            offset,
            linear_shift_expr,
        } => {
            if y.len() != n || offset.len() != n {
                return f64::NEG_INFINITY;
            }
            let shift = linear_shift_expr
                .as_ref()
                .map_or(0.0, |e| e.eval_val(phi, tape_sc));
            if !shift.is_finite() {
                return f64::NEG_INFINITY;
            }
            let mut s = 0.0_f64;
            for i in 0..n {
                let e = offset[i] + shift + f[i];
                if !e.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let sp = if e >= 0.0 {
                    e + (-e).exp().ln_1p()
                } else {
                    e.exp().ln_1p()
                };
                s += y[i] * e - sp;
            }
            s
        }
        EssAsisLikelihoodSpec::BinomialLogit {
            successes,
            trials,
            offset,
            linear_shift_expr,
        } => {
            if successes.len() != n || trials.len() != n || offset.len() != n {
                return f64::NEG_INFINITY;
            }
            let shift = linear_shift_expr
                .as_ref()
                .map_or(0.0, |e| e.eval_val(phi, tape_sc));
            if !shift.is_finite() {
                return f64::NEG_INFINITY;
            }
            let mut s = 0.0_f64;
            for i in 0..n {
                let e = offset[i] + shift + f[i];
                if !e.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let sp = if e >= 0.0 {
                    e + (-e).exp().ln_1p()
                } else {
                    e.exp().ln_1p()
                };
                let c = lgamma(trials[i] + 1.0)
                    - lgamma(successes[i] + 1.0)
                    - lgamma(trials[i] - successes[i] + 1.0);
                s += c + successes[i] * e - trials[i] * sp;
            }
            s
        }
        EssAsisLikelihoodSpec::StudentT {
            y,
            offset,
            df_expr,
            scale_expr,
            linear_shift_expr,
        } => {
            if y.len() != n || offset.len() != n {
                return f64::NEG_INFINITY;
            }
            let nu = df_expr.eval_val(phi, tape_sc);
            let scale = scale_expr.eval_val(phi, tape_sc);
            let shift = linear_shift_expr
                .as_ref()
                .map_or(0.0, |e| e.eval_val(phi, tape_sc));
            if !(nu.is_finite()
                && nu > 0.0
                && scale.is_finite()
                && scale > 0.0
                && shift.is_finite())
            {
                return f64::NEG_INFINITY;
            }
            let half_nup1 = f64::midpoint(nu, 1.0);
            let c0 = lgamma(half_nup1)
                - lgamma(0.5 * nu)
                - 0.5 * (nu * core::f64::consts::PI).ln()
                - scale.ln();
            let inv_nu_s2 = 1.0 / (nu * scale * scale);
            let mut s = (n as f64) * c0;
            for i in 0..n {
                let r = y[i] - (offset[i] + shift + f[i]);
                s -= half_nup1 * (r * r * inv_nu_s2).ln_1p();
            }
            s
        }
        EssAsisLikelihoodSpec::Normal {
            y,
            offset,
            scale_expr,
            linear_shift_expr,
        } => {
            if y.len() != n || offset.len() != n {
                return f64::NEG_INFINITY;
            }
            let scale = scale_expr.eval_val(phi, tape_sc);
            let shift = linear_shift_expr
                .as_ref()
                .map_or(0.0, |e| e.eval_val(phi, tape_sc));
            if !(scale.is_finite() && scale > 0.0 && shift.is_finite()) {
                return f64::NEG_INFINITY;
            }
            let inv_s2 = 1.0 / (scale * scale);
            let mut rss = 0.0_f64;
            for i in 0..n {
                let r = y[i] - (offset[i] + shift + f[i]);
                rss += r * r;
            }
            -0.5 * rss * inv_s2 - (n as f64) * (scale.ln() + HALF_LN_2PI)
        }
    };
    let tot = lp_phi + lp_f + lp_lik;
    if tot.is_finite() {
        tot
    } else {
        f64::NEG_INFINITY
    }
}

/// Verify multi-scale numerical equivalence between `spec` and `graph` (compiled non-opaque
/// factors + pure immutable `CompiledOpaque` evaluators + block bijector Jacobians) across small
/// (`|f| <= 0.45`), medium (`|f| ~ 2.5`), wide (`|f| ~ 12.0`), and per-coordinate probes.
///
/// Unconditionally rejects any external [`FactorKind::OpaqueLeaf`] factor.
pub(super) fn verify_ess_asis_spec_matches_factor_graph(
    graph: &FactorGraph,
    spec: &EssAsisGpSpec,
    compiled_phi: &CompiledDensity,
) -> Result<(), String> {
    const SEMANTIC_REL_TOL: f64 = 1e-9;

    let total_dim = graph.dim();
    let d_phi = spec.phi_coords.len();
    let n = spec.n_latent;
    let total_con: usize = graph.blocks().iter().map(|b| b.con_dim).sum();

    // Build compiled evaluator for all non-opaque factors (preserving all `VarBlock` bijectors).
    let mut non_opaque_fg = FactorGraph::new();
    for b in graph.blocks() {
        non_opaque_fg
            .add_block(&b.name, b.ty.clone(), &b.shape, b.replicated)
            .map_err(|e| format!("clone block `{}`: {e}", b.name))?;
    }
    let mut compiled_opaque_factors: Vec<(&FactorNode, &CompiledSubDensity)> = Vec::new();
    for gf in graph.factors() {
        match &gf.kind {
            FactorKind::OpaqueLeaf(op) => {
                return Err(format!(
                    "external OpaqueLeaf `{}` (`{}`) is forbidden in verified ESS+ASIS graphs",
                    gf.label, op.name
                ));
            }
            FactorKind::CompiledOpaque(op) => {
                let ev = op.eval().ok_or_else(|| {
                    format!(
                        "compiled-opaque factor `{}` (`{}`) lacks immutable evaluator",
                        gf.label, op.name
                    )
                })?;
                compiled_opaque_factors.push((gf, ev));
            }
            _ => {
                non_opaque_fg
                    .add_compiled_factor(gf.clone())
                    .map_err(|e| format!("clone factor `{}`: {e}", gf.label))?;
            }
        }
    }
    let compiled_non_opaque = if non_opaque_fg.factors().is_empty() {
        None
    } else {
        Some(
            CompiledDensity::compile(&non_opaque_fg)
                .map_err(|e| format!("compile non-opaque graph factors: {e}"))?,
        )
    };

    let mut graph_sc = DensityScratch::default();
    let mut sub_sc = DensityScratch::default();
    let mut phi_sc = DensityScratch::default();
    let mut tape_sc = TapeScratch::default();
    let mut con_buf = vec![0.0_f64; total_con];
    let mut tape_vals = Vec::new();
    let mut arg_vals = Vec::new();

    let mut eval_graph = |u: &[f64]| -> Result<f64, String> {
        let mut bijector_jac = 0.0_f64;
        for b in graph.blocks() {
            if b.ty.is_discrete() {
                return Err(format!("discrete block `{}` unsupported", b.name));
            }
            let jac = b.ty.constrain(
                &u[b.unc_offset..b.unc_offset + b.unc_dim],
                &mut con_buf[b.con_offset..b.con_offset + b.con_dim],
            );
            bijector_jac += jac;
        }
        let mut lp = match &compiled_non_opaque {
            Some(cd) => cd.log_density(u, &mut graph_sc),
            None => bijector_jac,
        };
        if !lp.is_finite() {
            return Ok(f64::NEG_INFINITY);
        }
        for &(gf, ev) in &compiled_opaque_factors {
            eval_local_tape_vals(&gf.tape, &con_buf, &mut tape_vals)?;
            arg_vals.clear();
            for &a in &gf.args {
                let v = *tape_vals.get(a as usize).ok_or_else(|| {
                    format!(
                        "compiled-opaque factor `{}` arg root out of bounds",
                        gf.label
                    )
                })?;
                arg_vals.push(v);
            }
            let op_lp = ev.log_density_with_scratch(&arg_vals, &mut sub_sc);
            if !op_lp.is_finite() {
                return Ok(f64::NEG_INFINITY);
            }
            lp += op_lp;
        }
        Ok(if lp.is_finite() {
            lp
        } else {
            f64::NEG_INFINITY
        })
    };

    let base_phi = match &spec.initial_phi {
        Some(init) if init.len() == d_phi && init.iter().all(|v| v.is_finite()) => init.clone(),
        _ => vec![0.0_f64; d_phi],
    };
    let phi_a: Vec<f64> = (0..d_phi)
        .map(|j| base_phi[j] + 0.13 * (((j % 5) as f64) - 2.0) + 0.05)
        .collect();
    let phi_b: Vec<f64> = (0..d_phi)
        .map(|j| base_phi[j] - 0.14 * (((j % 7) as f64) - 3.0) - 0.07)
        .collect();

    // Multi-scale probe suite: (phi, f, required_finite).
    let mut probes: Vec<(Vec<f64>, Vec<f64>, bool)> = Vec::new();
    let f_small: [Vec<f64>; 4] = [
        (0..n)
            .map(|i| 0.35 * ((i as f64) * 1.13 + 0.37).sin() + 0.11)
            .collect(),
        (0..n)
            .map(|i| -0.41 * ((i as f64) * 0.89 + 1.11).cos() - 0.09)
            .collect(),
        (0..n)
            .map(|i| 0.29 * ((i as f64) * 0.73 - 0.51).cos() + 0.07)
            .collect(),
        (0..n)
            .map(|i| -0.33 * ((i as f64) * 1.27 + 0.19).sin() - 0.13)
            .collect(),
    ];
    for (k, fv) in f_small.iter().enumerate() {
        probes.push((
            if k < 2 { phi_a.clone() } else { phi_b.clone() },
            fv.clone(),
            true,
        ));
    }
    // Medium amplitude (`|f| ~ 2.5`) probes.
    probes.push((
        phi_a.clone(),
        (0..n)
            .map(|i| 2.4 * ((i as f64) * 0.97 + 0.41).cos() + 0.25)
            .collect(),
        false,
    ));
    probes.push((
        phi_b.clone(),
        (0..n)
            .map(|i| -2.6 * ((i as f64) * 1.23 - 0.33).sin() - 0.2)
            .collect(),
        false,
    ));
    // Wide amplitude (`|f| ~ 12.0`) probes (both positive and negative tails).
    probes.push((
        phi_a.clone(),
        (0..n)
            .map(|i| 12.0 * ((i as f64) * 0.83 + 0.29).cos())
            .collect(),
        false,
    ));
    probes.push((
        phi_b.clone(),
        (0..n)
            .map(|i| -12.0 * ((i as f64) * 1.07 + 0.17).sin())
            .collect(),
        false,
    ));
    // Per-coordinate perturbations on representative latent coords (`0`, `n/2`, `n-1`) and all `phi`.
    for &idx in &[0_usize, n / 2, n - 1] {
        for sign in [3.0_f64, -3.0_f64] {
            let mut fv = f_small[0].clone();
            fv[idx] = sign;
            probes.push((phi_a.clone(), fv, false));
        }
    }
    for j in 0..d_phi {
        for delta in [0.35_f64, -0.35_f64] {
            let mut pv = base_phi.clone();
            pv[j] += delta;
            probes.push((pv, f_small[1].clone(), false));
        }
    }

    let mut u = vec![0.0_f64; total_dim];
    let mut anchor: Option<(f64, f64)> = None;
    let mut non_small_finite_checked = 0_usize;

    for (p_idx, (phi, f, required_finite)) in probes.iter().enumerate() {
        for (&idx, &val) in spec.phi_coords.iter().zip(phi.iter()) {
            u[idx] = val;
        }
        for (&idx, &val) in spec.latent_coords.iter().zip(f.iter()) {
            u[idx] = val;
        }
        let lp_graph = eval_graph(&u)?;
        let lp_spec =
            eval_ess_asis_spec_joint(spec, compiled_phi, phi, f, &mut phi_sc, &mut tape_sc);
        match (lp_graph.is_finite(), lp_spec.is_finite()) {
            (false, false) => {
                if *required_finite {
                    return Err(format!(
                        "semantic probe {p_idx} produced non-finite density on both graph and spec"
                    ));
                }
                continue;
            }
            (true, false) | (false, true) => {
                return Err(format!(
                    "semantic probe {p_idx} finiteness mismatch: graph={lp_graph}, spec={lp_spec}"
                ));
            }
            (true, true) => {}
        }
        if let Some((g0, s0)) = anchor {
            let d_graph = lp_graph - g0;
            let d_spec = lp_spec - s0;
            let err = (d_spec - d_graph).abs();
            let scale = 1.0_f64.max(d_spec.abs()).max(d_graph.abs());
            if !err.is_finite() || err > SEMANTIC_REL_TOL * scale {
                return Err(format!(
                    "semantic probe {p_idx} density mismatch: d_spec={d_spec}, d_graph={d_graph}, err={err}"
                ));
            }
        } else {
            anchor = Some((lp_graph, lp_spec));
        }
        if !*required_finite {
            non_small_finite_checked += 1;
        }
    }

    if anchor.is_none() || non_small_finite_checked == 0 {
        return Err(
            "semantic verification failed: insufficient finite multi-scale probes agreed".into(),
        );
    }
    Ok(())
}

/// Verify two tape sub-DAGs are structurally identical up to `phi_pos` slot remapping.
pub(super) fn tape_nodes_match_remapped(
    g_tape: &LocalTape,
    g_root: u32,
    p_tape: &LocalTape,
    p_root: u32,
    phi_pos: &HashMap<usize, usize>,
) -> bool {
    let mut stack = vec![(g_root, p_root)];
    let mut steps = 0_usize;
    while let Some((gi, pi)) = stack.pop() {
        steps += 1;
        if steps > 100_000 {
            return false;
        }
        let (Some(gn), Some(pn)) = (g_tape.nodes.get(gi as usize), p_tape.nodes.get(pi as usize))
        else {
            return false;
        };
        match (*gn, *pn) {
            (TNode::Const(a), TNode::Const(b)) => {
                if a.to_bits() != b.to_bits() {
                    return false;
                }
            }
            (TNode::Slot(gs), TNode::Slot(ps)) => {
                if phi_pos.get(&gs) != Some(&ps) {
                    return false;
                }
            }
            (TNode::Un(go, ga), TNode::Un(po, pa)) => {
                if go != po {
                    return false;
                }
                stack.push((ga, pa));
            }
            (TNode::Bin(go, ga, gb), TNode::Bin(po, pa, pb)) => {
                if go != po {
                    return false;
                }
                stack.push((ga, pa));
                stack.push((gb, pb));
            }
            _ => return false,
        }
    }
    true
}
