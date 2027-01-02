//! Structural IR specifications for Schur, Woodbury, GP, SV, BYM2, and audit provenance.

use serde::{Deserialize, Serialize};

use crate::graph::FactorGraph;

use super::scalar_expr::CompiledScalarExpr;

/// One symbolic positive-semidefinite rank-1 quadratic factor contributing
/// `weight(u_core) * (sum_k coeff_k(u_core) * w_k)^2` to the conditional precision `H_WW(u_core)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolicQuadFactor {
    /// Strictly positive scalar weight expression `p(u_core)` indexed over `0..core_coords.len()`.
    pub weight: CompiledScalarExpr,
    /// Linear terms `(local_w_idx, coeff(u_core))` with `local_w_idx in 0..elim_coords.len()`.
    pub terms: Vec<(usize, CompiledScalarExpr)>,
}

/// Exact symbolic sparse precision `H_WW(u_core) = H_base(u) + sum_f p_f(u) c_f(u) c_f(u)^T`
/// for a non-diagonal certified Schur block. Keeping rank-1 factors unmerged enables
/// cancellation-free Lagrange Schur complement elimination across extreme funnel scales.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolicSparsePrec {
    /// Upper-triangular base entries `(i, j, H_{ij}(u))` (`i <= j`) not decomposed into
    /// rank-1 factors (e.g. hoisted `LinearGaussian` `X^T X / sigma^2` terms).
    pub base_entries: Vec<(usize, usize, CompiledScalarExpr)>,
    /// Positive-semidefinite rank-1 quadratic factors `weight(u) * (sum_k coeff_k(u) w_k)^2`.
    pub rank1_factors: Vec<SymbolicQuadFactor>,
}

/// Astra §2.1 certified Schur elimination block over unconstrained coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CertifiedSchurBlock {
    /// Eliminated unconstrained coordinate indices `W`.
    pub elim_coords: Vec<usize>,
    /// Remaining core unconstrained coordinate indices `C`.
    pub core_coords: Vec<usize>,
    /// Sorted, deduplicated structural support superset `S_WW` (local indices `a <= b`).
    pub support_pairs: Vec<(usize, usize)>,
    /// Distance-2 CPR color per local coordinate in `0..elim_coords.len()`.
    pub cpr_colors: Vec<usize>,
    /// Number of CPR colors used.
    pub n_colors: usize,
    /// Sorted, deduplicated indices into `core_coords` on which `W`'s precision depends.
    pub prec_parent_core_indices: Vec<usize>,
    /// `true` iff `S_WW` is strictly diagonal (`a == b` for all pairs).
    pub is_diagonal: bool,
    /// Optional exact symbolic diagonal precision expressions `H_{kk}(u_core)` indexed over
    /// `0..core_coords.len()` (populated for L2-certified diagonal blocks so Schur collapse
    /// computes `log det H_WW` and its exact reverse-mode gradient in `O(b)` without FD-HVPs).
    #[serde(default)]
    pub diag_prec_exprs: Option<Vec<CompiledScalarExpr>>,
    /// Optional exact symbolic sparse precision for non-diagonal blocks (populated for
    /// L2-certified sparse/arrowhead/small-dense blocks so Schur collapse computes `H_WW(u)`,
    /// `log det H_WW(u)`, and its exact reverse-mode gradient in strictly 2 target evaluations
    /// per core step with zero HVP/FD loops and zero catastrophic cancellation).
    #[serde(default)]
    pub sparse_prec_exprs: Option<SymbolicSparsePrec>,
    /// `true` iff this block's coordinates and symbolic expressions are bound to the
    /// post-affine-peel frame `u` rather than raw target coordinates `z`.
    #[serde(default)]
    pub requires_affine_peel: bool,
    /// `true` iff strict positive definiteness of `H_WW` was structurally certified
    /// (not merely positive diagonal terms).
    #[serde(default)]
    pub precision_spd_certified: bool,
}

/// Certified Woodbury low-rank conditionally Gaussian regression block:
/// `P(u_core) = D(u_core)^{-1} + X^T Sigma(u_core)^{-1} X` with `X` of shape `N x P`
/// (`N < P <= 256`). Enables `O(N^2 P + N^3)` exact marginal evaluation, gradient, moments,
/// and Matheron sampling instead of `O(P^3)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WoodburyLinearBlock {
    /// Eliminated unconstrained coordinate indices `w` (`len == p`).
    pub elim_coords: Vec<usize>,
    /// Remaining core unconstrained coordinate indices `u_core`.
    pub core_coords: Vec<usize>,
    /// Number of observations `N` (`N < P`).
    pub n_obs: usize,
    /// Number of eliminated regression coefficients `P` (`P <= 256`).
    pub p_dim: usize,
    /// Row-major `N x P` data design matrix `X`.
    pub design_x: Vec<f64>,
    /// Prior diagonal variance expressions `d_j(u_core)` (`len == p_dim`).
    pub prior_var_exprs: Vec<CompiledScalarExpr>,
    /// Observation diagonal variance expressions `sigma_i^2(u_core)` (`len == 1` for
    /// shared scalar variance or `len == n_obs` for heteroscedastic diagonal noise).
    pub obs_var_exprs: Vec<CompiledScalarExpr>,
    /// `true` iff this block's coordinates and expressions are bound to the post-affine-peel frame.
    #[serde(default)]
    pub requires_affine_peel: bool,
}

/// Candidate specification for exact uncollapsed-GP marginal collapse:
/// `z_gp ~ N(0, I_N)`, `f = alpha(u) * (cholesky_decompose(R(u)) * z_gp)`,
/// `y | z_gp, u ~ N(mu(u) + f, sigma(u)^2 I_N)` where
/// `R_{ij}(u) = r_scale(u) * exp(r_rate(u) * sq_dist_{ij}) + diag_jitter_i * delta_{ij}`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UncollapsedGpSpec {
    /// Number of GP observations `N` (`N == elim_coords.len()`).
    pub n_obs: usize,
    /// Eliminated unconstrained coordinates `z_gp` (len `N`).
    pub elim_coords: Vec<usize>,
    /// Retained core unconstrained coordinates `u` (len `dim - N`).
    pub core_coords: Vec<usize>,
    /// Row-major `N x N` symmetric nonnegative squared-distance matrix (`diag == 0`).
    pub sq_dist: Vec<f64>,
    /// Per-diagonal additive nugget/jitter `diag_jitter_i >= 0` (len `N`).
    pub diag_jitter: Vec<f64>,
    /// Base kernel multiplier `r_scale(u_core)`.
    pub r_scale_expr: CompiledScalarExpr,
    /// Kernel rate `r_rate(u_core)`.
    pub r_rate_expr: CompiledScalarExpr,
    /// Outer GP amplitude multiplier `alpha(u_core)` in `A(u) = alpha(u) * chol(R(u))`.
    pub alpha_expr: CompiledScalarExpr,
    /// Residual offset expressions `r_0(u_core) = y - mu(u_core)` (len `N`).
    pub residual_offset_exprs: Vec<CompiledScalarExpr>,
    /// Observation noise variance `sigma(u_core)^2` (strictly positive).
    pub sigma2_expr: CompiledScalarExpr,
    /// `true` iff the GP likelihood was a full `normal_lpdf` (so `-N * (log sigma + half_ln_2pi)`
    /// is NOT inside `core_prior_graph`); `false` iff it was quadratic-only (`dot_self`).
    pub includes_normal_norm: bool,
    /// Non-GP core prior factor graph over unconstrained `core_coords` (`0..core_coords.len()`).
    pub core_prior_graph: FactorGraph,
    /// `true` iff this spec's coordinates and expressions are bound to the post-affine-peel frame.
    #[serde(default)]
    pub requires_affine_peel: bool,
}

/// Parameterization of an AR(1) stochastic-volatility latent chain in unconstrained coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SvLatentParam {
    /// Non-centered innovation coordinates `h_std[0..T] ~ N(0, I_T)` where
    /// `h = mu * 1 + sigma * B_phi^{-1} h_std`.
    ///
    /// Transport map: `h_std(theta, u) = B_phi * L(theta)^{-T} (v(theta) + u)` with exact
    /// log-Jacobian `0.5 * ln(1 - phi^2) - sum_i ln(L_{ii}(theta))`.
    NonCenteredInnovations,
    /// Centered log-volatility coordinates `h[0..T]` where
    /// `h[0] ~ N(mu, sigma / sqrt(1 - phi^2))`, `h[t] ~ N(mu + phi * (h[t-1] - mu), sigma)`.
    ///
    /// Transport map: `h(theta, u) = mu * 1 + sigma * L(theta)^{-T} (v(theta) + u)` with exact
    /// log-Jacobian `T * ln(sigma) - sum_i ln(L_{ii}(theta))`.
    CenteredVolatility,
}

/// Structural specification for Stage-0 / Layer-2 tridiagonal sparse-Gaussian transport of
/// an AR(1) stochastic-volatility latent chain (`Cascade.Transforms.SparseGaussian`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SvTridiagTransportSpec {
    /// Sequence length `T >= 4` (`latent_coords.len() == n_steps`).
    pub n_steps: usize,
    /// Unconstrained coordinate indices of the latent chain (`h_std[0..T]` or `h[0..T]`).
    pub latent_coords: Vec<usize>,
    /// Smooth expression for AR(1) mean `mu(theta)` (must be independent of `latent_coords`).
    pub mu_expr: CompiledScalarExpr,
    /// Smooth expression for stationary persistence `phi(theta) in (-1, 1)` (independent of
    /// `latent_coords`).
    pub phi_expr: CompiledScalarExpr,
    /// Smooth expression for innovation scale `sigma(theta)` (independent of `latent_coords`).
    /// May take any finite real value for [`SvLatentParam::NonCenteredInnovations`]; must be
    /// structurally proved strictly positive for [`SvLatentParam::CenteredVolatility`].
    pub sigma_expr: CompiledScalarExpr,
    /// Frozen non-negative observation precision diagonal `D[0..T]` (`D_t >= 0`).
    pub obs_prec: Vec<f64>,
    /// Frozen observation linear term `b[0..T]` (quadratic approx `b_t h_t - 0.5 D_t h_t^2`).
    pub obs_linear: Vec<f64>,
    /// Whether `latent_coords` represent `h_std` (non-centered) or `h` (centered).
    pub parameterization: SvLatentParam,
    /// `true` iff coordinates and expressions are bound to the post-affine-peel frame.
    #[serde(default)]
    pub requires_affine_peel: bool,
}

/// Observation likelihood family recognized for Lean-backed `guarded` semi-BYM2 transport.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Bym2LikelihoodSpec {
    /// Poisson log-rate likelihood:
    /// `y[i] ~ poisson_log(offset[i] + beta0 + sigma * (sqrt(1 - rho) * theta[i] + sqrt(rho / c) * phi[i]))`.
    PoissonLog {
        /// Non-negative observed counts `y[0..N]`.
        y: Vec<f64>,
        /// Finite log-exposure / constant offsets `offset[0..N]`.
        offset: Vec<f64>,
    },
    /// Gaussian likelihood with constant per-node precision:
    /// `y[i] ~ normal(offset[i] + beta0 + sigma * (sqrt(1 - rho) * theta[i] + sqrt(rho / c) * phi[i]), 1 / sqrt(obs_prec[i]))`.
    Gaussian {
        /// Finite observed responses `y[0..N]`.
        y: Vec<f64>,
        /// Finite constant offsets `offset[0..N]`.
        offset: Vec<f64>,
        /// Strictly positive observation precisions `obs_prec[0..N]`.
        obs_prec: Vec<f64>,
    },
}

/// Structural specification for Stage-0 / Layer-2 Lean-backed `guarded` semi-BYM2 spatial
/// transport (`Cascade.Transforms.GuardedRoot`, `GuardedTransport`, `PriorWarps`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bym2GuardedTransportSpec {
    /// Number of spatial regions `N >= 4`.
    pub n_nodes: usize,
    /// Unconstrained coordinate indices of the spatial ICAR field `phi[0..N]`.
    pub phi_coords: Vec<usize>,
    /// Unconstrained coordinate indices of the IID unstructured field `theta[0..N]`.
    pub theta_coords: Vec<usize>,
    /// Deduplicated undirected positive-weight edges `(u, v, weight)` (`u < v < n_nodes`, `weight > 0`).
    pub edges: Vec<(usize, usize, f64)>,
    /// Positive soft sum-to-zero precision `kappa > 0` (`-0.5 * kappa * (sum phi)^2`).
    pub soft_sum_prec: f64,
    /// Positive BYM2 spatial variance scaling factor `c > 0` (`b = sigma * sqrt(rho / c)`).
    pub scaling_factor: f64,
    /// Smooth intercept expression `beta0(g)` (independent of `phi`, `theta`, and `rho_logit_coord`).
    pub beta0_expr: CompiledScalarExpr,
    /// Direct unconstrained coordinate when `beta0_expr == Slot(k)`.
    pub beta0_coord: Option<usize>,
    /// Smooth scale expression `sigma(g)` (structurally proved `> 0`, independent of `phi`,
    /// `theta`, and `rho_logit_coord`).
    pub sigma_expr: CompiledScalarExpr,
    /// Direct unconstrained log-scale coordinate when `sigma_expr == Exp(Slot(k))`.
    pub sigma_log_coord: Option<usize>,
    /// Smooth mixing weight expression `rho(g)` (structurally proved in `(0, 1)`, independent of
    /// `phi` and `theta`).
    pub rho_expr: CompiledScalarExpr,
    /// Direct unconstrained logit coordinate when `rho_expr == Sigmoid(Slot(k))` (enables exact
    /// `Beta(1/2, 1/2)` warp `rho = sin^2(pi/2 * Phi(u))`).
    pub rho_logit_coord: Option<usize>,
    /// Recognized observation likelihood (`PoissonLog` or `Gaussian`).
    pub likelihood: Bym2LikelihoodSpec,
    /// `true` iff coordinates and expressions are bound to the post-affine-peel frame.
    #[serde(default)]
    pub requires_affine_peel: bool,
}

/// Provenance of the compiled density available to audit a [`ModelGraph`] against an oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DensityAuditProvenance {
    /// Compiled directly from [`ModelGraph::graph`]: certifying/auditing it genuinely
    /// cross-checks the lifted `FactorGraph` (and its extracted structural certificates)
    /// against the oracle.
    DirectFromGraph,
    /// Compiled from an independent source-level lift distinct from [`ModelGraph::graph`]
    /// (e.g., Stan MIR -> `CompiledDensity` audited against `BridgeStan` C++, or a peeled
    /// `u`-space lowering audited against a `z`-space oracle). Certifies the compiled density
    /// (and [`ModelGraph::affine_peel`] when peeled), but does NOT directly verify
    /// [`ModelGraph::graph`]'s structural certificates.
    IndependentSourceLift,
    /// No independent compiled density is available for audit (e.g., [`ModelGraph::graph`]
    /// contains opaque leaves or fails direct compilation, or `graph` is in peeled coordinates
    /// without an independent unpeeled source density). Audit is explicitly unverified rather
    /// than tautologically self-checking a clone of the oracle's own density.
    Unverified,
}
