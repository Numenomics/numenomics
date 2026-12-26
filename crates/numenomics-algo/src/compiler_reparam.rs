//! Paper 07: White-Box Compiler-Pass Reparameterization and Local Flattening for HMC/NUTS.
//!
//! Synthesizes a strictly frozen, smooth, invertible triangular diffeomorphism
//!
//! ```text
//! theta = T(z) = (T_nc o T_flat o T_aff)(z),   T : R^d -> R^d
//! ```
//!
//! prior to production MCMC sampling so detailed balance and exact target invariance hold
//! via change of variables:
//!
//! 1. **Pass 1 (`T_nc`)**: White-box [`ModelDag`] static analysis (`analyze_dag`) detects
//!    hierarchical scale-location funnel couplings `x_i ~ Normal(mu(parent), exp(alpha * s + beta))`
//!    and computes order-invariant scale anchors and optimal partial non-centering exponents
//!    `lambda_i* = alpha_i * A_i * exp(-2 alpha_i c_k) / (A_i * exp(-2 alpha_i c_k) + B_i)`.
//! 2. **Pass 2a (`T_flat`)**: Unit-Jacobian (`log |det J| = 0`) triangular quadratic ridge
//!    straightening `u_child = w_child + q * u_parent^2 + offset`.
//! 3. **Pass 2b (`T_aff`)**: Geometry-assisted local mode + central finite-difference Hessian
//!    permutation-equivariant symmetric affine whitening `w = loc + P^{-1/2} * z` via `faer`
//!    self-adjoint eigendecomposition.
//! 4. **Pass 3 (Do-No-Harm Gate)**: 3-gradient score-discrepancy probe `rho_aff` at
//!    `z in {0, +1/sqrt(d), -1/sqrt(d)}` disables `T_aff` whenever `rho_aff > rho_aff_max`,
//!    preventing MAP-inflation regressions.
//! 5. **Optional Audited IMH Check/Interleave**: When the flattened density is close to `N(0, I)`
//!    (`rho_aff <= imh_rho_threshold`), applies an exact target-invariant `N(0, I)` Independence
//!    Metropolis-Hastings kernel in flattened coordinates and records the audited acceptance rate.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use std::sync::Arc;

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::{Accum, Mat, MatMut, MatRef, Par, Spec};
use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, PreparedParallelRun, PreparedRun};
use numenomics_core::result::{
    ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResultPayload,
};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::dot;
use numenomics_core::special::{HALF_LN_2PI, log_add_exp};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::make_provenance;
use crate::nuts::{NutsChainOutput, NutsConfig, run_nuts_chain};

// ---------------------------------------------------------------------------
// 1. White-Box Hierarchical DAG IR (`ModelDag`, `DagNode`, `DistNode`)
// ---------------------------------------------------------------------------

/// Distribution / factor node inside a white-box [`ModelDag`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DistNode {
    /// Fixed normal prior `x ~ Normal(loc, scale)`.
    NormalFixed {
        /// Prior mean.
        loc: f64,
        /// Strictly positive prior standard deviation.
        scale: f64,
    },
    /// Hierarchical scale-location normal coupling:
    /// `x ~ Normal(loc_offset + loc_weight * theta[loc_parent], exp(alpha * theta[scale_parent] + beta))`.
    NormalScaleLocation {
        /// Optional `(parent_index, weight)` linear location dependency.
        loc_parent: Option<(usize, f64)>,
        /// Constant additive location offset.
        loc_offset: f64,
        /// Parameter index of the log-scale parent `s`.
        scale_parent: usize,
        /// Exponent multiplier `alpha` in `exp(alpha * s + beta)`.
        alpha: f64,
        /// Constant log-scale shift `beta` in `exp(alpha * s + beta)`.
        beta: f64,
    },
    /// Nonlinear quadratic ridge coupling:
    /// `x ~ Normal(quad_coeff * theta[parent]^2 + offset, scale)`.
    NormalQuadraticRidge {
        /// Parameter index of the ridge parent.
        parent: usize,
        /// Quadratic shift coefficient `q`.
        quad_coeff: f64,
        /// Constant additive offset.
        offset: f64,
        /// Strictly positive conditional standard deviation.
        scale: f64,
    },
    /// Direct Gaussian observation likelihood `obs_value ~ Normal(theta[target_node], obs_scale)`.
    NormalObservation {
        /// Parameter index observed by this datum.
        target_node: usize,
        /// Observed scalar value `y`.
        obs_value: f64,
        /// Strictly positive observation standard deviation `sigma_y`.
        obs_scale: f64,
    },
    /// Linear Gaussian regression likelihood:
    /// `obs_value ~ Normal(offset + sum_{(j, w)} w * theta[j], obs_scale)`.
    LinearGaussianLikelihood {
        /// `(param_index, covariate_weight)` terms.
        weights: Vec<(usize, f64)>,
        /// Constant intercept offset.
        offset: f64,
        /// Observed scalar value `y`.
        obs_value: f64,
        /// Strictly positive observation standard deviation.
        obs_scale: f64,
    },
}

/// Single node in a white-box probabilistic [`ModelDag`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DagNode {
    /// Human-readable node name.
    pub name: String,
    /// Parameter index in `0..dim` for latent variables, or `None` for observed likelihood factors.
    pub param_index: Option<usize>,
    /// Distribution or likelihood factor specification.
    pub dist: DistNode,
}

/// White-box hierarchical probabilistic model represented as an explicit DAG IR.
///
/// Implements [`LocalOracle`], [`DensityOracle`], and [`SyncOracle`] advertising
/// `CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD | CapabilitySet::WHITEBOX_DAG`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelDag {
    name: String,
    dim: usize,
    param_names: Vec<String>,
    nodes: Vec<DagNode>,
}

impl ModelDag {
    /// Construct and validate a white-box [`ModelDag`].
    ///
    /// # Errors
    /// Returns [`OracleError::DomainError`] if `dim == 0`, parameter names mismatch `dim`,
    /// any referenced parameter index is out of bounds, or any scale parameter is non-positive
    /// or non-finite.
    #[allow(clippy::too_many_lines)]
    pub fn new(
        name: impl Into<String>,
        dim: usize,
        param_names: Vec<String>,
        nodes: Vec<DagNode>,
    ) -> Result<Self, OracleError> {
        if dim == 0 {
            return Err(OracleError::DomainError {
                message: "ModelDag dimension must be >= 1".to_owned(),
            });
        }
        if !param_names.is_empty() && param_names.len() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: param_names.len(),
            });
        }
        for node in &nodes {
            if let Some(idx) = node.param_index
                && idx >= dim
            {
                return Err(OracleError::DomainError {
                    message: format!("node '{}' param_index {idx} >= dim {dim}", node.name),
                });
            }
            match &node.dist {
                DistNode::NormalFixed { loc, scale } => {
                    if node.param_index.is_none() {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "NormalFixed node '{}' requires param_index",
                                node.name
                            ),
                        });
                    }
                    if !loc.is_finite() || !scale.is_finite() || *scale <= 0.0 {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "NormalFixed node '{}' has invalid loc/scale",
                                node.name
                            ),
                        });
                    }
                }
                DistNode::NormalScaleLocation {
                    loc_parent,
                    loc_offset,
                    scale_parent,
                    alpha,
                    beta,
                } => {
                    let Some(idx) = node.param_index else {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "NormalScaleLocation node '{}' requires param_index",
                                node.name
                            ),
                        });
                    };
                    if *scale_parent >= dim || *scale_parent == idx {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "NormalScaleLocation node '{}' has invalid scale_parent {scale_parent}",
                                node.name
                            ),
                        });
                    }
                    if let Some((lp, lw)) = *loc_parent
                        && (lp >= dim || lp == idx || !lw.is_finite())
                    {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "NormalScaleLocation node '{}' has invalid loc_parent",
                                node.name
                            ),
                        });
                    }
                    if !loc_offset.is_finite() || !alpha.is_finite() || !beta.is_finite() {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "NormalScaleLocation node '{}' has non-finite coefficients",
                                node.name
                            ),
                        });
                    }
                }
                DistNode::NormalQuadraticRidge {
                    parent,
                    quad_coeff,
                    offset,
                    scale,
                } => {
                    let Some(idx) = node.param_index else {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "NormalQuadraticRidge node '{}' requires param_index",
                                node.name
                            ),
                        });
                    };
                    if *parent >= dim || *parent == idx {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "NormalQuadraticRidge node '{}' has invalid parent {parent}",
                                node.name
                            ),
                        });
                    }
                    if !quad_coeff.is_finite()
                        || !offset.is_finite()
                        || !scale.is_finite()
                        || *scale <= 0.0
                    {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "NormalQuadraticRidge node '{}' has invalid parameters",
                                node.name
                            ),
                        });
                    }
                }
                DistNode::NormalObservation {
                    target_node,
                    obs_value,
                    obs_scale,
                } => {
                    if *target_node >= dim
                        || !obs_value.is_finite()
                        || !obs_scale.is_finite()
                        || *obs_scale <= 0.0
                    {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "NormalObservation node '{}' has invalid parameters",
                                node.name
                            ),
                        });
                    }
                }
                DistNode::LinearGaussianLikelihood {
                    weights,
                    offset,
                    obs_value,
                    obs_scale,
                } => {
                    if !offset.is_finite()
                        || !obs_value.is_finite()
                        || !obs_scale.is_finite()
                        || *obs_scale <= 0.0
                    {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "LinearGaussianLikelihood node '{}' has invalid parameters",
                                node.name
                            ),
                        });
                    }
                    for &(idx, w) in weights {
                        if idx >= dim || !w.is_finite() {
                            return Err(OracleError::DomainError {
                                message: format!(
                                    "LinearGaussianLikelihood node '{}' has invalid weight ({idx}, {w})",
                                    node.name
                                ),
                            });
                        }
                    }
                }
            }
        }
        Ok(Self {
            name: name.into(),
            dim,
            param_names,
            nodes,
        })
    }

    /// Canonical `dim`-dimensional centered Neal's Funnel (`dim >= 2`):
    /// `v = theta[0] ~ Normal(0, 3)`, `x_i = theta[i] ~ Normal(0, exp(0.5 * v))` for `i = 1..dim`.
    ///
    /// # Panics
    /// Panics if `dim < 2`.
    #[must_use]
    pub fn neals_funnel(dim: usize) -> Self {
        assert!(dim >= 2, "Neal's funnel requires dim >= 2, got {dim}");
        let mut param_names = Vec::with_capacity(dim);
        let mut nodes = Vec::with_capacity(dim);
        param_names.push("v".to_owned());
        nodes.push(DagNode {
            name: "v".to_owned(),
            param_index: Some(0),
            dist: DistNode::NormalFixed {
                loc: 0.0,
                scale: 3.0,
            },
        });
        for i in 1..dim {
            let pname = format!("x_{i}");
            param_names.push(pname.clone());
            nodes.push(DagNode {
                name: pname,
                param_index: Some(i),
                dist: DistNode::NormalScaleLocation {
                    loc_parent: None,
                    loc_offset: 0.0,
                    scale_parent: 0,
                    alpha: 0.5,
                    beta: 0.0,
                },
            });
        }
        Self {
            name: format!("neals_funnel_{dim}d"),
            dim,
            param_names,
            nodes,
        }
    }

    /// Canonical centered Eight Schools hierarchical model (Rubin 1981; `dim = 10`):
    /// `mu = theta[0] ~ Normal(0, 5)`, `log_tau = theta[1] ~ Normal(0, 1.5)`,
    /// `theta_j = theta[2 + j] ~ Normal(mu, exp(log_tau))`, `y_j ~ Normal(theta_j, sigma_j)`.
    #[must_use]
    pub fn eight_schools() -> Self {
        const Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
        const SIGMA: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];

        let dim = 10;
        let mut param_names = Vec::with_capacity(dim);
        let mut nodes = Vec::with_capacity(dim + 8);

        param_names.push("mu".to_owned());
        nodes.push(DagNode {
            name: "mu".to_owned(),
            param_index: Some(0),
            dist: DistNode::NormalFixed {
                loc: 0.0,
                scale: 5.0,
            },
        });

        param_names.push("log_tau".to_owned());
        nodes.push(DagNode {
            name: "log_tau".to_owned(),
            param_index: Some(1),
            dist: DistNode::NormalFixed {
                loc: 0.0,
                scale: 1.5,
            },
        });

        for j in 0..8 {
            let idx = 2 + j;
            let pname = format!("theta_{}", j + 1);
            param_names.push(pname.clone());
            nodes.push(DagNode {
                name: pname,
                param_index: Some(idx),
                dist: DistNode::NormalScaleLocation {
                    loc_parent: Some((0, 1.0)),
                    loc_offset: 0.0,
                    scale_parent: 1,
                    alpha: 1.0,
                    beta: 0.0,
                },
            });
            nodes.push(DagNode {
                name: format!("y_{}", j + 1),
                param_index: None,
                dist: DistNode::NormalObservation {
                    target_node: idx,
                    obs_value: Y[j],
                    obs_scale: SIGMA[j],
                },
            });
        }

        Self {
            name: "eight_schools_centered".to_owned(),
            dim,
            param_names,
            nodes,
        }
    }

    /// Canonical 2D Rosenbrock / curved quadratic ridge model (`b = 50.0`):
    /// `x_0 ~ Normal(1, 1)`, `x_1 | x_0 ~ Normal(x_0^2, 1 / sqrt(2 * b))`.
    #[must_use]
    pub fn rosenbrock_2d() -> Self {
        Self::rosenbrock(2, 50.0)
    }

    /// Block Rosenbrock model with `dim / 2` independent 2D quadratic ridge pairs (`dim` even, `b > 0`).
    ///
    /// # Panics
    /// Panics if `dim < 2`, `dim` is odd, or `b <= 0.0` or non-finite.
    #[must_use]
    pub fn rosenbrock(dim: usize, b: f64) -> Self {
        assert!(
            dim >= 2 && dim.is_multiple_of(2),
            "Block Rosenbrock requires even dim >= 2, got {dim}"
        );
        assert!(b.is_finite() && b > 0.0, "Rosenbrock b must be finite > 0");
        let ridge_scale = (2.0 * b).recip().sqrt();
        let mut param_names = Vec::with_capacity(dim);
        let mut nodes = Vec::with_capacity(dim);

        for pair in 0..(dim / 2) {
            let p_idx = 2 * pair;
            let c_idx = 2 * pair + 1;
            let p_name = format!("x_{p_idx}");
            let c_name = format!("x_{c_idx}");
            param_names.push(p_name.clone());
            param_names.push(c_name.clone());
            nodes.push(DagNode {
                name: p_name,
                param_index: Some(p_idx),
                dist: DistNode::NormalFixed {
                    loc: 1.0,
                    scale: 1.0,
                },
            });
            nodes.push(DagNode {
                name: c_name,
                param_index: Some(c_idx),
                dist: DistNode::NormalQuadraticRidge {
                    parent: p_idx,
                    quad_coeff: 1.0,
                    offset: 0.0,
                    scale: ridge_scale,
                },
            });
        }

        Self {
            name: format!("rosenbrock_{dim}d"),
            dim,
            param_names,
            nodes,
        }
    }

    /// Unconstrained parameter dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Human-readable model name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Nodes and likelihood factors in this white-box DAG.
    #[must_use]
    pub fn nodes(&self) -> &[DagNode] {
        &self.nodes
    }

    /// Optional parameter names.
    #[must_use]
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    #[allow(clippy::too_many_lines)]
    fn evaluate_impl(
        &self,
        theta: &[f64],
        mut grad_out: Option<&mut [f64]>,
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if theta.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: theta.len(),
            });
        }
        if let Some(g) = grad_out.as_deref_mut() {
            if g.len() != self.dim {
                return Err(OracleError::DimensionMismatch {
                    expected: self.dim,
                    actual: g.len(),
                });
            }
            g.fill(0.0);
        }
        if theta.iter().any(|x| !x.is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }

        let mut lp = 0.0_f64;
        for node in &self.nodes {
            match &node.dist {
                DistNode::NormalFixed { loc, scale } => {
                    let i = node.param_index.unwrap_or(0);
                    let r = (theta[i] - *loc) / *scale;
                    lp += -HALF_LN_2PI - scale.ln() - 0.5 * r * r;
                    if let Some(g) = grad_out.as_deref_mut() {
                        g[i] += -r / *scale;
                    }
                }
                DistNode::NormalScaleLocation {
                    loc_parent,
                    loc_offset,
                    scale_parent,
                    alpha,
                    beta,
                } => {
                    let i = node.param_index.unwrap_or(0);
                    let mu = *loc_offset + loc_parent.map_or(0.0, |(m, w)| w * theta[m]);
                    let log_s = *alpha * theta[*scale_parent] + *beta;
                    if !log_s.is_finite() {
                        return Ok(EvalOutcome::OutsideSupport);
                    }
                    let diff = theta[i] - mu;
                    if !diff.is_finite() {
                        return Ok(EvalOutcome::OutsideSupport);
                    }
                    if diff == 0.0 {
                        lp += -HALF_LN_2PI - log_s;
                        if let Some(g) = grad_out.as_deref_mut() {
                            g[*scale_parent] += -*alpha;
                        }
                        continue;
                    }
                    // Fast path when inv_s = exp(-log_s) is a well-conditioned normal f64;
                    // extreme scales (including subnormal scales like log_s = -745) compute
                    // the signed residual and derivative from log magnitudes without subnormal
                    // quantization error.
                    let inv_s = (-log_s).exp();
                    let (r2, d_lp_dx_opt) = if (1e-300..=1e300).contains(&inv_s) {
                        let r = diff * inv_s;
                        let r2 = r * r;
                        if !r.is_finite() || !r2.is_finite() {
                            return Ok(EvalOutcome::OutsideSupport);
                        }
                        let d_lp_dx_opt = if grad_out.is_some() {
                            let d = -r * inv_s;
                            if !d.is_finite() {
                                return Ok(EvalOutcome::OutsideSupport);
                            }
                            Some(d)
                        } else {
                            None
                        };
                        (r2, d_lp_dx_opt)
                    } else {
                        let log_abs_r = diff.abs().ln() - log_s;
                        if log_abs_r.is_nan() {
                            return Ok(EvalOutcome::OutsideSupport);
                        }
                        let abs_r = log_abs_r.exp();
                        let r2 = abs_r * abs_r;
                        if !abs_r.is_finite() || !r2.is_finite() {
                            return Ok(EvalOutcome::OutsideSupport);
                        }
                        let d_lp_dx_opt = if grad_out.is_some() {
                            // `log_abs_d` may round to `-inf` for huge positive `log_s` (e.g.
                            // `log_s = 1e308`), which exponentiates cleanly to the exact 0.0
                            // floating-point derivative. Reject only `NaN` or overflowing `exp`.
                            let log_abs_d = log_abs_r - log_s;
                            if log_abs_d.is_nan() {
                                return Ok(EvalOutcome::OutsideSupport);
                            }
                            let abs_d = log_abs_d.exp();
                            if !abs_d.is_finite() {
                                return Ok(EvalOutcome::OutsideSupport);
                            }
                            Some(-diff.signum() * abs_d)
                        } else {
                            None
                        };
                        (r2, d_lp_dx_opt)
                    };
                    lp += -HALF_LN_2PI - log_s - 0.5 * r2;
                    if let (Some(g), Some(d_lp_dx)) = (grad_out.as_deref_mut(), d_lp_dx_opt) {
                        g[i] += d_lp_dx;
                        if let Some((m, w)) = *loc_parent {
                            let dg_m = -d_lp_dx * w;
                            if !dg_m.is_finite() {
                                return Ok(EvalOutcome::OutsideSupport);
                            }
                            g[m] += dg_m;
                        }
                        let dg_s = *alpha * (r2 - 1.0);
                        if !dg_s.is_finite() {
                            return Ok(EvalOutcome::OutsideSupport);
                        }
                        g[*scale_parent] += dg_s;
                    }
                }
                DistNode::NormalQuadraticRidge {
                    parent,
                    quad_coeff,
                    offset,
                    scale,
                } => {
                    let i = node.param_index.unwrap_or(0);
                    let xp = theta[*parent];
                    let mu = *quad_coeff * xp * xp + *offset;
                    let r = (theta[i] - mu) / *scale;
                    lp += -HALF_LN_2PI - scale.ln() - 0.5 * r * r;
                    if let Some(g) = grad_out.as_deref_mut() {
                        let d_lp_dx = -r / *scale;
                        g[i] += d_lp_dx;
                        g[*parent] += -d_lp_dx * (2.0 * *quad_coeff * xp);
                    }
                }
                DistNode::NormalObservation {
                    target_node,
                    obs_value,
                    obs_scale,
                } => {
                    let r = (*obs_value - theta[*target_node]) / *obs_scale;
                    lp += -HALF_LN_2PI - obs_scale.ln() - 0.5 * r * r;
                    if let Some(g) = grad_out.as_deref_mut() {
                        g[*target_node] += r / *obs_scale;
                    }
                }
                DistNode::LinearGaussianLikelihood {
                    weights,
                    offset,
                    obs_value,
                    obs_scale,
                } => {
                    let mut mu = *offset;
                    for &(j, w) in weights {
                        mu += w * theta[j];
                    }
                    let r = (*obs_value - mu) / *obs_scale;
                    lp += -HALF_LN_2PI - obs_scale.ln() - 0.5 * r * r;
                    if let Some(g) = grad_out.as_deref_mut() {
                        let factor = r / *obs_scale;
                        for &(j, w) in weights {
                            g[j] += factor * w;
                        }
                    }
                }
            }
        }

        if !lp.is_finite() {
            return Ok(EvalOutcome::OutsideSupport);
        }
        if let Some(g) = grad_out.as_deref()
            && g.iter().any(|x| !x.is_finite())
        {
            return Ok(EvalOutcome::OutsideSupport);
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

/// Analytical density and gradient evaluator for [`ModelDag`].
#[derive(Clone, Debug)]
pub struct ModelDagEvaluator {
    dag: ModelDag,
}

impl DensityEvaluator for ModelDagEvaluator {
    fn dim(&self) -> usize {
        self.dag.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        self.dag.evaluate_impl(theta, None)
    }
}

impl GradEvaluator for ModelDagEvaluator {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.dag.evaluate_impl(theta, Some(grad_out))
    }
}

impl LocalOracle for ModelDag {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: self.name.clone(),
            dim: self.dim,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY
                | CapabilitySet::GRAD
                | CapabilitySet::WHITEBOX_DAG,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: self.param_names.clone(),
        }
    }
}

impl DensityOracle for ModelDag {
    type Evaluator<'a>
        = ModelDagEvaluator
    where
        Self: 'a;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(ModelDagEvaluator { dag: self.clone() })
    }
}

impl SyncOracle for ModelDag {
    type WorkerEvaluator = ModelDagEvaluator;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(ModelDagEvaluator { dag: self.clone() })
    }
}

// ---------------------------------------------------------------------------
// 2. Static White-Box Compiler Analysis Pass (`analyze_dag` / `ReparamPlan`)
// ---------------------------------------------------------------------------

/// Analytical partial/full non-centering rule:
/// `theta[child] = loc_offset + loc_weight * u[loc_parent] + exp(lambda * u[scale_parent] + beta_shift) * u[child]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NonCenterRule {
    /// Index of the reparameterized child variable.
    pub child: usize,
    /// Index of the log-scale parent variable.
    pub scale_parent: usize,
    /// Partial or full non-centering exponent `lambda` (`0 < lambda <= alpha`).
    pub lambda: f64,
    /// Constant shift inside the exponent (`beta_shift`).
    pub beta_shift: f64,
    /// Optional index of the linear location parent.
    pub loc_parent: Option<usize>,
    /// Linear weight on `u[loc_parent]`.
    pub loc_weight: f64,
    /// Constant additive location offset.
    pub loc_offset: f64,
}

/// Unit-Jacobian triangular quadratic ridge straightening edge:
/// `u[child] = w[child] + quad_coeff * u[parent]^2 + offset`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RidgeEdge {
    /// Index of the ridge parent variable.
    pub parent: usize,
    /// Index of the ridge child variable.
    pub child: usize,
    /// Quadratic shift coefficient `q`.
    pub quad_coeff: f64,
    /// Constant additive shift offset.
    pub offset: f64,
}

/// Order-invariant scale anchor metadata detected for a hierarchical scale parent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScaleAnchor {
    /// Parameter index of the scale parent.
    pub parent_index: usize,
    /// Reference center `c_k` (prior mean if available, otherwise `0.0`).
    pub anchor_center: f64,
    /// Number of hierarchical children anchored to this scale parent.
    pub child_count: usize,
}

/// Static compiler analysis plan extracted from a white-box [`ModelDag`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReparamPlan {
    /// Model parameter dimension.
    pub dim: usize,
    /// Detected hierarchical non-centering rules (sorted canonically for permutation equivariance).
    pub non_center_rules: Vec<NonCenterRule>,
    /// Detected nonlinear quadratic ridge straightening edges (in topological order).
    pub ridge_edges: Vec<RidgeEdge>,
    /// Order-invariant scale anchors for detected hierarchical scale parents.
    pub scale_anchors: Vec<ScaleAnchor>,
    /// `true` if any analytical reparameterization structure was detected.
    pub has_whitebox_structure: bool,
}

impl ReparamPlan {
    /// Construct an empty (no-op) reparameterization plan for dimension `dim`.
    #[must_use]
    pub const fn empty(dim: usize) -> Self {
        Self {
            dim,
            non_center_rules: Vec::new(),
            ridge_edges: Vec::new(),
            scale_anchors: Vec::new(),
            has_whitebox_structure: false,
        }
    }

    /// Construct and validate the pure analytical [`FlatteningBijection`] (`T_nc o T_flat` with identity affine layer).
    ///
    /// # Errors
    /// Returns [`OracleError`] if the plan contains invalid, duplicate, cyclic, or non-finite rules.
    pub fn to_analytical_bijection(&self) -> Result<FlatteningBijection, OracleError> {
        let mut eye = Mat::zeros(self.dim, self.dim);
        for i in 0..self.dim {
            eye[(i, i)] = 1.0;
        }
        FlatteningBijection::new(
            self.dim,
            self.non_center_rules.clone(),
            self.ridge_edges.clone(),
            vec![0.0; self.dim],
            eye,
            false,
        )
    }
}

/// Static white-box compiler analysis pass over a [`ModelDag`].
///
/// Detects:
/// 1. Scale-location hierarchical funnel couplings (`NormalScaleLocation`) and computes
///    Paper 07 optimal partial non-centering exponents `lambda_i*` balancing prior vs.
///    observation likelihood precision.
/// 2. Permutation-equivariant / order-invariant scale anchors (`ScaleAnchor`).
/// 3. Nonlinear quadratic ridge couplings (`NormalQuadraticRidge`) capped at depth 1.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn analyze_dag(dag: &ModelDag) -> ReparamPlan {
    let dim = dag.dim;

    // Collect fixed prior centers (order-invariant scale anchors) and direct observation
    // log-precisions in log space so extreme observation scales never underflow/overflow.
    let mut prior_centers = vec![0.0_f64; dim];
    let mut prior_scales = vec![None::<f64>; dim];
    let mut log_lik_prec = vec![f64::NEG_INFINITY; dim];

    for node in &dag.nodes {
        match &node.dist {
            DistNode::NormalFixed { loc, scale } => {
                if let Some(i) = node.param_index {
                    prior_centers[i] = *loc;
                    prior_scales[i] = Some(*scale);
                }
            }
            DistNode::NormalObservation {
                target_node,
                obs_scale,
                ..
            } => {
                let log_inv_var = -2.0 * obs_scale.ln();
                log_lik_prec[*target_node] = log_add_exp(log_lik_prec[*target_node], log_inv_var);
            }
            DistNode::LinearGaussianLikelihood {
                weights, obs_scale, ..
            } => {
                let log_inv_var = -2.0 * obs_scale.ln();
                for &(j, w) in weights {
                    if w != 0.0 {
                        let log_term = 2.0 * w.abs().ln() + log_inv_var;
                        log_lik_prec[j] = log_add_exp(log_lik_prec[j], log_term);
                    }
                }
            }
            DistNode::NormalScaleLocation { .. } | DistNode::NormalQuadraticRidge { .. } => {}
        }
    }

    let log_eps_prec = (1e-15_f64).ln();

    // Pass 1: Detect scale-location hierarchical funnel couplings.
    let mut raw_nc: Vec<NonCenterRule> = Vec::new();
    let mut is_parent = vec![false; dim];
    for node in &dag.nodes {
        if let (
            Some(child),
            DistNode::NormalScaleLocation {
                loc_parent,
                loc_offset,
                scale_parent,
                alpha,
                beta,
            },
        ) = (node.param_index, &node.dist)
        {
            if alpha.abs() < 1e-6 {
                continue;
            }
            let c_k = prior_centers[*scale_parent];
            // Gate out tightly-identified scale parents whose prior std induces negligible funnel.
            if let Some(s_k) = prior_scales[*scale_parent]
                && alpha.abs() * s_k < 0.20
            {
                continue;
            }
            // Compute prior_prec / (prior_prec + lik_prec + 1e-15) purely in log space
            // via the logistic sigmoid so extreme beta/alpha/obs_scale never overflow.
            let log_prior_prec = -2.0 * (*beta + *alpha * c_k);
            let log_other_prec = log_add_exp(log_lik_prec[child], log_eps_prec);
            let log_ratio = log_other_prec - log_prior_prec;
            let frac_prior = if !log_ratio.is_finite() {
                if log_ratio.is_sign_negative() {
                    1.0
                } else {
                    0.0
                }
            } else if log_ratio >= 0.0 {
                let e = (-log_ratio).exp();
                e / (1.0 + e)
            } else {
                let e = log_ratio.exp();
                1.0 / (1.0 + e)
            };

            // Data-rich child stays centered (Paper 07 threshold 0.08).
            if frac_prior < 0.08 {
                continue;
            }
            // Snap high prior fraction to exact full non-centering (eliminates residual neck).
            let (lambda, beta_shift) = if frac_prior > 0.80 {
                (*alpha, *beta)
            } else {
                let lam = *alpha * frac_prior;
                (lam, *beta + (*alpha - lam) * c_k)
            };

            is_parent[*scale_parent] = true;
            if let Some((lp, _)) = *loc_parent {
                is_parent[lp] = true;
            }

            raw_nc.push(NonCenterRule {
                child,
                scale_parent: *scale_parent,
                lambda,
                beta_shift,
                loc_parent: loc_parent.map(|(lp, _)| lp),
                loc_weight: loc_parent.map_or(0.0, |(_, lw)| lw),
                loc_offset: *loc_offset,
            });
        }
    }

    // Enforce acyclicity: no parent may also be a child; deduplicate by child, sorted canonically.
    raw_nc.retain(|r| !is_parent[r.child]);
    raw_nc.sort_by_key(|r| (r.scale_parent, r.child));
    let mut seen_child = vec![false; dim];
    let mut non_center_rules = Vec::with_capacity(raw_nc.len());
    for rule in raw_nc {
        if !seen_child[rule.child] {
            seen_child[rule.child] = true;
            non_center_rules.push(rule);
        }
    }

    // Order-invariant scale anchors sorted by parent_index.
    let mut anchor_counts = vec![0_usize; dim];
    for rule in &non_center_rules {
        anchor_counts[rule.scale_parent] += 1;
    }
    let mut scale_anchors = Vec::new();
    for (parent_index, &child_count) in anchor_counts.iter().enumerate() {
        if child_count > 0 {
            scale_anchors.push(ScaleAnchor {
                parent_index,
                anchor_center: prior_centers[parent_index],
                child_count,
            });
        }
    }

    // Pass 2a: Detect nonlinear quadratic ridge couplings (depth-1 acyclic DAG).
    let mut raw_ridges: Vec<RidgeEdge> = Vec::new();
    for node in &dag.nodes {
        if let (
            Some(child),
            DistNode::NormalQuadraticRidge {
                parent,
                quad_coeff,
                offset,
                ..
            },
        ) = (node.param_index, &node.dist)
            && quad_coeff.abs() > 1e-8
            && *parent != child
        {
            raw_ridges.push(RidgeEdge {
                parent: *parent,
                child,
                quad_coeff: *quad_coeff,
                offset: *offset,
            });
        }
    }
    raw_ridges.sort_by_key(|e| (e.parent, e.child));
    let mut ridge_is_child = vec![false; dim];
    let mut ridge_is_parent = vec![false; dim];
    let mut ridge_edges = Vec::new();
    for edge in raw_ridges {
        // Depth-1 cap: parent cannot already be a child, child cannot already be a parent/child.
        if !ridge_is_child[edge.parent]
            && !ridge_is_parent[edge.child]
            && !ridge_is_child[edge.child]
        {
            ridge_is_parent[edge.parent] = true;
            ridge_is_child[edge.child] = true;
            ridge_edges.push(edge);
        }
    }

    let has_whitebox_structure = !non_center_rules.is_empty() || !ridge_edges.is_empty();
    ReparamPlan {
        dim,
        non_center_rules,
        ridge_edges,
        scale_anchors,
        has_whitebox_structure,
    }
}

// ---------------------------------------------------------------------------
// 3. Explicit Invertible Triangular Flattening Bijection (`FlatteningBijection`)
// ---------------------------------------------------------------------------

/// Validate the analytical reparameterization rule graph (`non_center_rules` and `ridge_edges`).
///
/// Enforces:
/// - In-bounds indices and no self-loops.
/// - Finite rule parameters (`lambda`, `beta_shift`, `loc_offset`, `loc_weight`, `quad_coeff`, `offset`).
/// - Unique `child` indices within `non_center_rules` and within `ridge_edges`.
/// - Depth-1 acyclicity: no `non_center_rules` child may be used as a `scale_parent` or `loc_parent`,
///   and no `ridge_edges` child may be used as a `parent`.
fn validate_reparam_rules(
    dim: usize,
    non_center_rules: &[NonCenterRule],
    ridge_edges: &[RidgeEdge],
) -> Result<(), OracleError> {
    let mut nc_is_child = vec![false; dim];
    for rule in non_center_rules {
        if rule.child >= dim || rule.scale_parent >= dim || rule.child == rule.scale_parent {
            return Err(OracleError::DomainError {
                message: "invalid NonCenterRule indices".to_owned(),
            });
        }
        if let Some(lp) = rule.loc_parent
            && (lp >= dim || lp == rule.child)
        {
            return Err(OracleError::DomainError {
                message: "invalid NonCenterRule loc_parent index".to_owned(),
            });
        }
        if !rule.lambda.is_finite()
            || !rule.beta_shift.is_finite()
            || !rule.loc_offset.is_finite()
            || !rule.loc_weight.is_finite()
        {
            return Err(OracleError::DomainError {
                message: "NonCenterRule parameters must be finite".to_owned(),
            });
        }
        if nc_is_child[rule.child] {
            return Err(OracleError::DomainError {
                message: format!("duplicate NonCenterRule child index {}", rule.child),
            });
        }
        nc_is_child[rule.child] = true;
    }
    for rule in non_center_rules {
        if nc_is_child[rule.scale_parent] {
            return Err(OracleError::DomainError {
                message: format!(
                    "NonCenterRule scale_parent {} is also a non-centering child",
                    rule.scale_parent
                ),
            });
        }
        if let Some(lp) = rule.loc_parent
            && nc_is_child[lp]
        {
            return Err(OracleError::DomainError {
                message: format!("NonCenterRule loc_parent {lp} is also a non-centering child"),
            });
        }
    }

    let mut ridge_is_child = vec![false; dim];
    for edge in ridge_edges {
        if edge.parent >= dim || edge.child >= dim || edge.parent == edge.child {
            return Err(OracleError::DomainError {
                message: "invalid RidgeEdge indices".to_owned(),
            });
        }
        if !edge.quad_coeff.is_finite() || !edge.offset.is_finite() {
            return Err(OracleError::DomainError {
                message: "RidgeEdge parameters must be finite".to_owned(),
            });
        }
        if ridge_is_child[edge.child] {
            return Err(OracleError::DomainError {
                message: format!("duplicate RidgeEdge child index {}", edge.child),
            });
        }
        ridge_is_child[edge.child] = true;
    }
    for edge in ridge_edges {
        if ridge_is_child[edge.parent] {
            return Err(OracleError::DomainError {
                message: format!("RidgeEdge parent {} is also a ridge child", edge.parent),
            });
        }
    }
    Ok(())
}

/// Frozen, smooth, invertible diffeomorphism `theta = (T_nc o T_flat o T_aff)(z)`.
///
/// Supports exact `O(d)` / `O(d^2)` `forward`, `inverse`, `log_abs_det_jacobian`, and
/// reverse-mode gradient pullback `grad_z log p_z(z) = J_T(z)^T grad_theta log p(T(z)) + grad_z log |det J_T(z)|`.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatteningBijection {
    dim: usize,
    non_center_rules: Vec<NonCenterRule>,
    ridge_edges: Vec<RidgeEdge>,
    loc: Vec<f64>,
    aff_mat: Mat<f64>,
    aff_inv: Mat<f64>,
    aff_active: bool,
    aff_log_abs_det: f64,
}

impl FlatteningBijection {
    /// Construct the exact identity bijection on `R^dim`.
    #[must_use]
    pub fn identity(dim: usize) -> Self {
        let mut eye = Mat::zeros(dim, dim);
        for i in 0..dim {
            eye[(i, i)] = 1.0;
        }
        Self {
            dim,
            non_center_rules: Vec::new(),
            ridge_edges: Vec::new(),
            loc: vec![0.0; dim],
            aff_mat: eye.clone(),
            aff_inv: eye,
            aff_active: false,
            aff_log_abs_det: 0.0,
        }
    }

    /// Construct and validate a [`FlatteningBijection`] from its three composed layers,
    /// using a lower-triangular affine factor `chol_l` when `aff_active` is `true`.
    ///
    /// # Errors
    /// Returns [`OracleError`] if dimensions mismatch, `chol_l` has non-positive or non-finite
    /// entries, `loc` is non-finite, or the reparameterization rule graph is invalid.
    #[allow(clippy::too_many_lines)]
    pub fn new(
        dim: usize,
        non_center_rules: Vec<NonCenterRule>,
        ridge_edges: Vec<RidgeEdge>,
        loc: Vec<f64>,
        chol_l: Mat<f64>,
        aff_active: bool,
    ) -> Result<Self, OracleError> {
        if loc.len() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: loc.len(),
            });
        }
        if loc.iter().any(|x| !x.is_finite()) {
            return Err(OracleError::DomainError {
                message: "loc entries must be finite".to_owned(),
            });
        }
        if chol_l.nrows() != dim || chol_l.ncols() != dim {
            return Err(OracleError::DomainError {
                message: format!(
                    "chol_l must be {dim}x{dim}, got {}x{}",
                    chol_l.nrows(),
                    chol_l.ncols()
                ),
            });
        }
        let mut aff_mat = chol_l;
        let mut aff_inv = Mat::zeros(dim, dim);
        let mut aff_log_abs_det = 0.0_f64;
        if aff_active {
            for i in 0..dim {
                let d = aff_mat[(i, i)];
                if !d.is_finite() || d <= 0.0 {
                    return Err(OracleError::DomainError {
                        message: format!("chol_l diagonal ({i},{i}) must be finite > 0, got {d}"),
                    });
                }
                aff_log_abs_det += d.ln();
                for j in 0..=i {
                    let v = aff_mat[(i, j)];
                    if !v.is_finite() {
                        return Err(OracleError::DomainError {
                            message: format!("chol_l entry ({i},{j}) must be finite, got {v}"),
                        });
                    }
                }
                for j in (i + 1)..dim {
                    aff_mat[(i, j)] = 0.0;
                }
            }
            for i in 0..dim {
                aff_inv[(i, i)] = 1.0;
            }
            solve_lower_triangular_in_place(aff_mat.as_ref(), aff_inv.as_mut(), Par::Seq);
            for j in 0..dim {
                for i in 0..dim {
                    if !aff_inv[(i, j)].is_finite() {
                        return Err(OracleError::DomainError {
                            message: format!("chol_l inverse entry ({i},{j}) is not finite"),
                        });
                    }
                }
            }
        } else {
            for i in 0..dim {
                for j in 0..dim {
                    aff_mat[(i, j)] = if i == j { 1.0 } else { 0.0 };
                }
                aff_inv[(i, i)] = 1.0;
            }
        }
        validate_reparam_rules(dim, &non_center_rules, &ridge_edges)?;
        Ok(Self {
            dim,
            non_center_rules,
            ridge_edges,
            loc,
            aff_mat,
            aff_inv,
            aff_active,
            aff_log_abs_det,
        })
    }

    /// Construct and validate a [`FlatteningBijection`] using a symmetric affine whitening matrix
    /// `aff_mat` (`P^{-1/2}`), its inverse `aff_inv` (`P^{1/2}`), and `aff_log_abs_det = log |det aff_mat|`.
    ///
    /// Kept crate-private to the validated eigendecomposition path so external callers cannot supply
    /// inconsistent or singular `(aff_mat, aff_inv, aff_log_abs_det)` triples.
    #[allow(clippy::too_many_arguments)]
    fn from_symmetric_whitening(
        dim: usize,
        non_center_rules: Vec<NonCenterRule>,
        ridge_edges: Vec<RidgeEdge>,
        loc: Vec<f64>,
        aff_mat: Mat<f64>,
        aff_inv: Mat<f64>,
        aff_log_abs_det: f64,
        aff_active: bool,
    ) -> Result<Self, OracleError> {
        if loc.len() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: loc.len(),
            });
        }
        if loc.iter().any(|x| !x.is_finite()) {
            return Err(OracleError::DomainError {
                message: "loc entries must be finite".to_owned(),
            });
        }
        if aff_mat.nrows() != dim || aff_mat.ncols() != dim {
            return Err(OracleError::DomainError {
                message: format!(
                    "aff_mat must be {dim}x{dim}, got {}x{}",
                    aff_mat.nrows(),
                    aff_mat.ncols()
                ),
            });
        }
        if aff_inv.nrows() != dim || aff_inv.ncols() != dim {
            return Err(OracleError::DomainError {
                message: format!(
                    "aff_inv must be {dim}x{dim}, got {}x{}",
                    aff_inv.nrows(),
                    aff_inv.ncols()
                ),
            });
        }
        if !aff_log_abs_det.is_finite() {
            return Err(OracleError::DomainError {
                message: format!("aff_log_abs_det must be finite, got {aff_log_abs_det}"),
            });
        }
        if aff_active {
            for i in 0..dim {
                for j in 0..dim {
                    if !aff_mat[(i, j)].is_finite() || !aff_inv[(i, j)].is_finite() {
                        return Err(OracleError::DomainError {
                            message: format!(
                                "affine whitening matrices must be finite at ({i},{j})"
                            ),
                        });
                    }
                }
            }
        }
        validate_reparam_rules(dim, &non_center_rules, &ridge_edges)?;
        Ok(Self {
            dim,
            non_center_rules,
            ridge_edges,
            loc,
            aff_mat,
            aff_inv,
            aff_active,
            aff_log_abs_det: if aff_active { aff_log_abs_det } else { 0.0 },
        })
    }

    /// Parameter dimension `d`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Active Pass-1 non-centering rules.
    #[must_use]
    pub fn non_center_rules(&self) -> &[NonCenterRule] {
        &self.non_center_rules
    }

    /// Active Pass-2a quadratic ridge straightening edges.
    #[must_use]
    pub fn ridge_edges(&self) -> &[RidgeEdge] {
        &self.ridge_edges
    }

    /// Pass-2b affine location vector `loc`.
    #[must_use]
    pub fn loc(&self) -> &[f64] {
        &self.loc
    }

    /// Pass-2b affine forward whitening matrix `A` (`w = loc + A * z`).
    ///
    /// When fitted via [`fit_flattening_bijection`], `A = P^{-1/2}` is the permutation-equivariant
    /// symmetric inverse square root of the local precision matrix.
    #[must_use]
    pub const fn aff_mat(&self) -> &Mat<f64> {
        &self.aff_mat
    }

    /// Pass-2b affine inverse whitening matrix `A^{-1}` (`z = A^{-1} * (w - loc)`).
    #[must_use]
    pub const fn aff_inv(&self) -> &Mat<f64> {
        &self.aff_inv
    }

    /// Alias for [`Self::aff_mat`] returning the Pass-2b affine forward matrix.
    #[must_use]
    pub const fn chol_l(&self) -> &Mat<f64> {
        &self.aff_mat
    }

    /// Whether Pass-2b affine whitening is active.
    #[must_use]
    pub const fn is_affine_active(&self) -> bool {
        self.aff_active
    }

    /// Returns `true` when all three layers are inactive (exact identity map).
    #[must_use]
    pub const fn is_identity(&self) -> bool {
        self.non_center_rules.is_empty() && self.ridge_edges.is_empty() && !self.aff_active
    }

    /// Zero-allocation forward pass computing `w`, `u`, `theta_out`, and returning `log |det J_T(z)|`.
    fn forward_with_scratch(
        &self,
        z: &[f64],
        w_buf: &mut [f64],
        u_buf: &mut [f64],
        theta_out: &mut [f64],
    ) -> Result<f64, OracleError> {
        if z.len() != self.dim || theta_out.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: if z.len() == self.dim {
                    theta_out.len()
                } else {
                    z.len()
                },
            });
        }

        // Layer 1: T_aff (z -> w = loc + A * z) via zero-copy faer GEMV (`Par::Seq`)
        if self.aff_active {
            w_buf[..self.dim].copy_from_slice(&self.loc);
            let z_col = MatRef::from_column_major_slice(z, self.dim, 1);
            let w_col = MatMut::from_column_major_slice_mut(&mut w_buf[..self.dim], self.dim, 1);
            matmul(
                w_col,
                Accum::Add,
                self.aff_mat.as_ref(),
                z_col,
                1.0,
                Par::Seq,
            );
        } else {
            w_buf.copy_from_slice(z);
        }

        // Layer 2: T_flat (w -> u, unit triangular quadratic ridge map)
        u_buf.copy_from_slice(w_buf);
        for edge in &self.ridge_edges {
            let up = u_buf[edge.parent];
            u_buf[edge.child] += edge.quad_coeff * up * up + edge.offset;
        }

        // Layer 3: T_nc (u -> theta, analytical exponential non-centering)
        theta_out.copy_from_slice(u_buf);
        let mut nc_log_det = 0.0_f64;
        for rule in &self.non_center_rules {
            let exponent = rule.lambda * u_buf[rule.scale_parent] + rule.beta_shift;
            if !exponent.is_finite() {
                return Ok(f64::NAN);
            }
            let scale = exponent.exp();
            if !scale.is_finite() || scale <= 0.0 {
                return Ok(f64::NAN);
            }
            let loc_shift = rule.loc_offset
                + rule
                    .loc_parent
                    .map_or(0.0, |lp| rule.loc_weight * u_buf[lp]);
            let mapped = loc_shift + scale * u_buf[rule.child];
            if !mapped.is_finite() {
                return Ok(f64::NAN);
            }
            theta_out[rule.child] = mapped;
            nc_log_det += exponent;
        }

        let total_log_det = self.aff_log_abs_det + nc_log_det;
        if !total_log_det.is_finite() {
            return Ok(f64::NAN);
        }
        Ok(total_log_det)
    }

    /// Zero-allocation reverse-mode gradient pullback given precomputed `u_buf` and `grad_theta`.
    ///
    /// Writes `grad_z = J_T(z)^T grad_theta + grad_z log |det J_T(z)|` into `grad_z_out`,
    /// using `g_work` as scratch of length `self.dim`.
    fn pullback_from_u_with_scratch(
        &self,
        u_buf: &[f64],
        grad_theta: &[f64],
        g_work: &mut [f64],
        grad_z_out: &mut [f64],
    ) {
        // Reverse through Layer 3: T_nc (plus grad_u log |det J_{T_nc}|)
        g_work.copy_from_slice(grad_theta);
        for rule in &self.non_center_rules {
            let g_i = grad_theta[rule.child];
            let exponent = rule.lambda * u_buf[rule.scale_parent] + rule.beta_shift;
            let scale = exponent.exp();
            let g_scaled = g_i * scale;
            g_work[rule.child] = g_scaled;
            g_work[rule.scale_parent] += g_scaled * rule.lambda * u_buf[rule.child] + rule.lambda;
            if let Some(lp) = rule.loc_parent {
                g_work[lp] += g_i * rule.loc_weight;
            }
        }

        // Reverse through Layer 2: T_flat (unit-Jacobian, so no log-det gradient)
        for edge in self.ridge_edges.iter().rev() {
            let g_c = g_work[edge.child];
            g_work[edge.parent] += 2.0 * edge.quad_coeff * u_buf[edge.parent] * g_c;
        }

        // Reverse through Layer 1: T_aff (grad_z = A^T * g_w) via zero-copy faer GEMV (`Par::Seq`)
        if self.aff_active {
            let work_col = MatRef::from_column_major_slice(&g_work[..self.dim], self.dim, 1);
            let out_col =
                MatMut::from_column_major_slice_mut(&mut grad_z_out[..self.dim], self.dim, 1);
            matmul(
                out_col,
                Accum::Replace,
                self.aff_mat.transpose(),
                work_col,
                1.0,
                Par::Seq,
            );
        } else {
            grad_z_out.copy_from_slice(g_work);
        }
    }

    /// Map flattened coordinates `z` to original target coordinates `theta = T(z)` in-place.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if slice lengths do not match `self.dim()`.
    pub fn forward_into(&self, z: &[f64], theta_out: &mut [f64]) -> Result<(), OracleError> {
        if z.len() != self.dim || theta_out.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: if z.len() == self.dim {
                    theta_out.len()
                } else {
                    z.len()
                },
            });
        }
        // Layer 1: T_aff directly into theta_out via zero-copy faer GEMV (`Par::Seq`)
        if self.aff_active {
            theta_out.copy_from_slice(&self.loc);
            let z_col = MatRef::from_column_major_slice(z, self.dim, 1);
            let out_col = MatMut::from_column_major_slice_mut(theta_out, self.dim, 1);
            matmul(
                out_col,
                Accum::Add,
                self.aff_mat.as_ref(),
                z_col,
                1.0,
                Par::Seq,
            );
        } else {
            theta_out.copy_from_slice(z);
        }
        // Layer 2: T_flat in-place (acyclic topo order: parent is never a child)
        for edge in &self.ridge_edges {
            let up = theta_out[edge.parent];
            theta_out[edge.child] += edge.quad_coeff * up * up + edge.offset;
        }
        // Layer 3: T_nc in-place (acyclic: scale_parent and loc_parent are never children)
        for rule in &self.non_center_rules {
            let exponent = rule.lambda * theta_out[rule.scale_parent] + rule.beta_shift;
            let scale = exponent.exp();
            let loc_shift = rule.loc_offset
                + rule
                    .loc_parent
                    .map_or(0.0, |lp| rule.loc_weight * theta_out[lp]);
            theta_out[rule.child] = loc_shift + scale * theta_out[rule.child];
        }
        Ok(())
    }

    /// Map flattened coordinates `z` to original target coordinates `theta = T(z)`.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if `z.len() != self.dim()`.
    pub fn forward(&self, z: &[f64]) -> Result<Vec<f64>, OracleError> {
        let mut theta = vec![0.0; self.dim];
        self.forward_into(z, &mut theta)?;
        Ok(theta)
    }

    /// Exact closed-form inverse map `z = T^{-1}(theta)` written into `z_out`.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if slice lengths do not match `self.dim()`,
    /// or [`OracleError::DomainError`] if an inverse non-centering scale or coordinate is not representable.
    pub fn inverse_into(&self, theta: &[f64], z_out: &mut [f64]) -> Result<(), OracleError> {
        if theta.len() != self.dim || z_out.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: if theta.len() == self.dim {
                    z_out.len()
                } else {
                    theta.len()
                },
            });
        }
        // Inverse Layer 3: T_nc^{-1} (theta -> u)
        z_out.copy_from_slice(theta);
        for rule in &self.non_center_rules {
            let exponent = rule.lambda * theta[rule.scale_parent] + rule.beta_shift;
            if !exponent.is_finite() {
                return Err(OracleError::DomainError {
                    message: "non-finite exponent in inverse non-centering".to_owned(),
                });
            }
            let loc_shift = rule.loc_offset
                + rule
                    .loc_parent
                    .map_or(0.0, |lp| rule.loc_weight * theta[lp]);
            let diff = theta[rule.child] - loc_shift;
            let inv_scale = (-exponent).exp();
            let u_val = if inv_scale.is_finite() && inv_scale > 0.0 {
                diff * inv_scale
            } else {
                let scale = exponent.exp();
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(OracleError::DomainError {
                        message: "unrepresentable scale in inverse non-centering".to_owned(),
                    });
                }
                diff / scale
            };
            if !u_val.is_finite() {
                return Err(OracleError::DomainError {
                    message: "non-finite coordinate in inverse non-centering".to_owned(),
                });
            }
            z_out[rule.child] = u_val;
        }
        // Inverse Layer 2: T_flat^{-1} (u -> w)
        for edge in self.ridge_edges.iter().rev() {
            let up = z_out[edge.parent];
            z_out[edge.child] -= edge.quad_coeff * up * up + edge.offset;
        }
        // Inverse Layer 1: T_aff^{-1} (w -> z = A^{-1} (w - loc)) via zero-copy faer GEMV (`Par::Seq`)
        if self.aff_active {
            const STACK_CAP: usize = 512;
            let mut stack_buf = [0.0_f64; STACK_CAP];
            let mut heap_buf: Vec<f64>;
            let w_shifted: &mut [f64] = if self.dim <= STACK_CAP {
                &mut stack_buf[..self.dim]
            } else {
                heap_buf = vec![0.0_f64; self.dim];
                &mut heap_buf[..self.dim]
            };
            for i in 0..self.dim {
                w_shifted[i] = z_out[i] - self.loc[i];
            }
            let ws_col = MatRef::from_column_major_slice(w_shifted, self.dim, 1);
            let z_col = MatMut::from_column_major_slice_mut(z_out, self.dim, 1);
            matmul(
                z_col,
                Accum::Replace,
                self.aff_inv.as_ref(),
                ws_col,
                1.0,
                Par::Seq,
            );
        }
        Ok(())
    }

    /// Exact closed-form inverse map `z = T^{-1}(theta)`.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if `theta.len() != self.dim()`.
    pub fn inverse(&self, theta: &[f64]) -> Result<Vec<f64>, OracleError> {
        let mut z = vec![0.0; self.dim];
        self.inverse_into(theta, &mut z)?;
        Ok(z)
    }

    /// Exact log absolute determinant of the Jacobian `log |det J_T(z)|`.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if `z.len() != self.dim()`.
    pub fn log_abs_det_jacobian(&self, z: &[f64]) -> Result<f64, OracleError> {
        if z.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: z.len(),
            });
        }
        if self.non_center_rules.is_empty() {
            return Ok(self.aff_log_abs_det);
        }
        let mut w_buf = vec![0.0; self.dim];
        let mut u_buf = vec![0.0; self.dim];
        let mut theta_buf = vec![0.0; self.dim];
        self.forward_with_scratch(z, &mut w_buf, &mut u_buf, &mut theta_buf)
    }

    /// Compute exact reverse-mode pullback gradient `grad_z log p_z(z)` into `grad_z_out`,
    /// returning `log |det J_T(z)|`.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if slice lengths do not match `self.dim()`.
    pub fn pullback_grad_into(
        &self,
        z: &[f64],
        grad_theta: &[f64],
        grad_z_out: &mut [f64],
    ) -> Result<f64, OracleError> {
        if z.len() != self.dim || grad_theta.len() != self.dim || grad_z_out.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: if z.len() != self.dim {
                    z.len()
                } else if grad_theta.len() != self.dim {
                    grad_theta.len()
                } else {
                    grad_z_out.len()
                },
            });
        }
        let mut w_buf = vec![0.0; self.dim];
        let mut u_buf = vec![0.0; self.dim];
        let mut theta_buf = vec![0.0; self.dim];
        let mut g_work = vec![0.0; self.dim];
        let log_det = self.forward_with_scratch(z, &mut w_buf, &mut u_buf, &mut theta_buf)?;
        self.pullback_from_u_with_scratch(&u_buf, grad_theta, &mut g_work, grad_z_out);
        Ok(log_det)
    }
}

// ---------------------------------------------------------------------------
// 4. Frozen `FlattenedOracle<'a, O>` and Zero-Alloc `FlattenedEvaluator<E>`
// ---------------------------------------------------------------------------

/// Evaluator wrapping an underlying [`DensityEvaluator`] / [`GradEvaluator`] through a
/// strictly frozen [`FlatteningBijection`] with pre-allocated scratch buffers.
#[derive(Debug)]
pub struct FlattenedEvaluator<E> {
    inner: E,
    bijection: Arc<FlatteningBijection>,
    w_buf: Vec<f64>,
    u_buf: Vec<f64>,
    theta_buf: Vec<f64>,
    grad_theta_buf: Vec<f64>,
    g_work_buf: Vec<f64>,
}

impl<E> FlattenedEvaluator<E> {
    /// Construct a zero-allocation flattened evaluator around `inner` and frozen `bijection`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn new(inner: E, bijection: Arc<FlatteningBijection>) -> Self {
        let dim = bijection.dim();
        Self {
            inner,
            bijection,
            w_buf: vec![0.0; dim],
            u_buf: vec![0.0; dim],
            theta_buf: vec![0.0; dim],
            grad_theta_buf: vec![0.0; dim],
            g_work_buf: vec![0.0; dim],
        }
    }
}

impl<E: DensityEvaluator> DensityEvaluator for FlattenedEvaluator<E> {
    fn dim(&self) -> usize {
        self.bijection.dim()
    }

    fn log_density(&mut self, z: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let log_det = self.bijection.forward_with_scratch(
            z,
            &mut self.w_buf,
            &mut self.u_buf,
            &mut self.theta_buf,
        )?;
        if !log_det.is_finite() || self.theta_buf.iter().any(|x| !x.is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        match self.inner.log_density(&self.theta_buf)? {
            EvalOutcome::Finite(lp_theta) => {
                let total = lp_theta + log_det;
                if total.is_finite() {
                    Ok(EvalOutcome::Finite(total))
                } else {
                    Ok(EvalOutcome::OutsideSupport)
                }
            }
            EvalOutcome::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
        }
    }
}

impl<E: GradEvaluator> GradEvaluator for FlattenedEvaluator<E> {
    fn log_density_grad(
        &mut self,
        z: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if grad_out.len() != self.bijection.dim() {
            return Err(OracleError::DimensionMismatch {
                expected: self.bijection.dim(),
                actual: grad_out.len(),
            });
        }
        let log_det = self.bijection.forward_with_scratch(
            z,
            &mut self.w_buf,
            &mut self.u_buf,
            &mut self.theta_buf,
        )?;
        if !log_det.is_finite() || self.theta_buf.iter().any(|x| !x.is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        match self
            .inner
            .log_density_grad(&self.theta_buf, &mut self.grad_theta_buf)?
        {
            EvalOutcome::Finite(lp_theta) => {
                let total = lp_theta + log_det;
                if !total.is_finite() {
                    return Ok(EvalOutcome::OutsideSupport);
                }
                self.bijection.pullback_from_u_with_scratch(
                    &self.u_buf,
                    &self.grad_theta_buf,
                    &mut self.g_work_buf,
                    grad_out,
                );
                if grad_out.iter().any(|g| !g.is_finite()) {
                    return Ok(EvalOutcome::OutsideSupport);
                }
                Ok(EvalOutcome::Finite(total))
            }
            EvalOutcome::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
        }
    }
}

/// Strictly frozen change-of-variables Oracle wrapper `log p_z(z) = log p(T(z)) + log |det J_T(z)|`.
#[derive(Clone, Debug)]
pub struct FlattenedOracle<'a, O> {
    inner: &'a O,
    bijection: Arc<FlatteningBijection>,
}

impl<'a, O: LocalOracle> FlattenedOracle<'a, O> {
    /// Wrap `inner` with a strictly frozen [`FlatteningBijection`].
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if `inner.descriptor().dim != bijection.dim()`.
    #[allow(clippy::too_many_lines)]
    pub fn new(inner: &'a O, bijection: Arc<FlatteningBijection>) -> Result<Self, OracleError> {
        let inner_dim = inner.descriptor().dim;
        if inner_dim != bijection.dim() {
            return Err(OracleError::DimensionMismatch {
                expected: inner_dim,
                actual: bijection.dim(),
            });
        }
        Ok(Self { inner, bijection })
    }

    /// Reference to the underlying target Oracle.
    #[must_use]
    pub const fn inner(&self) -> &'a O {
        self.inner
    }

    /// Reference to the frozen [`FlatteningBijection`].
    #[must_use]
    pub fn bijection(&self) -> &FlatteningBijection {
        &self.bijection
    }
}

impl<O: LocalOracle> LocalOracle for FlattenedOracle<'_, O> {
    fn descriptor(&self) -> OracleDescriptor {
        let mut desc = self.inner.descriptor();
        desc.name = format!("flattened({})", desc.name);
        // Preserve UnconstrainedEuclidean + includes_jacobian because exact log|det J_T(z)| is added.
        desc.capabilities = desc
            .capabilities
            .intersection(CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD);
        desc.hessian_source = None;
        desc
    }
}

impl<O: DensityOracle> DensityOracle for FlattenedOracle<'_, O> {
    type Evaluator<'b>
        = FlattenedEvaluator<O::Evaluator<'b>>
    where
        Self: 'b;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        let inner_eval = self.inner.acquire_evaluator()?;
        Ok(FlattenedEvaluator::new(
            inner_eval,
            Arc::clone(&self.bijection),
        ))
    }
}

impl<O: SyncOracle> SyncOracle for FlattenedOracle<'_, O> {
    type WorkerEvaluator = FlattenedEvaluator<O::WorkerEvaluator>;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        let inner_eval = self.inner.spawn_worker_evaluator()?;
        Ok(FlattenedEvaluator::new(
            inner_eval,
            Arc::clone(&self.bijection),
        ))
    }
}

// ---------------------------------------------------------------------------
// 5. Geometry-Assisted Hybrid Compiler Pass (`fit_flattening_bijection`)
// ---------------------------------------------------------------------------

/// Configuration for Paper 07 compiler-pass reparameterization and reparameterized NUTS.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompilerReparamConfig {
    /// Inner NUTS sampler configuration executed in flattened `z` coordinates.
    pub nuts: NutsConfig,
    /// Enable Pass 1 analytical exponential non-centering from [`ReparamPlan`] (default `true`).
    pub enable_non_centering: bool,
    /// Enable Pass 2a quadratic ridge straightening from [`ReparamPlan`] (default `true`).
    pub enable_ridge_flattening: bool,
    /// Enable Pass 2b local mode + Hessian Cholesky affine whitening (default `true`).
    pub enable_affine_whitening: bool,
    /// Enable Pass 3 Do-No-Harm score-discrepancy gate on affine whitening (default `true`).
    pub enable_affine_gate: bool,
    /// Maximum acceptable score-discrepancy `rho_aff` before disabling affine whitening (default `0.40`).
    pub rho_aff_max: f64,
    /// Minimum precision condition number below which mild-conditioning whitening is skipped (default `2.0`).
    pub kappa_min: f64,
    /// Maximum L-BFGS iterations for Phase-1 local mode finding (default `60`).
    pub max_opt_iters: usize,
    /// Central finite-difference step size for Phase-1 Hessian probing (default `1e-4`).
    pub fd_step: f64,
    /// Enable audited `N(0, I)` Independence MH polish/interleave when flattened density is close to `N(0, I)` (default `false`).
    pub enable_imh_interleave: bool,
    /// Maximum `rho_aff` threshold to activate audited IMH interleave (default `0.15`).
    pub imh_rho_threshold: f64,
}

impl Default for CompilerReparamConfig {
    fn default() -> Self {
        Self {
            nuts: NutsConfig::default(),
            enable_non_centering: true,
            enable_ridge_flattening: true,
            enable_affine_whitening: true,
            enable_affine_gate: true,
            rho_aff_max: 0.40,
            kappa_min: 2.0,
            max_opt_iters: 60,
            fd_step: 1e-4,
            enable_imh_interleave: false,
            imh_rho_threshold: 0.15,
        }
    }
}

/// Diagnostic metadata emitted by Phase-1 compilation and optional audited IMH.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompilerDiagnostics {
    /// Number of active Pass-1 non-centering rules.
    pub n_non_center_rules: usize,
    /// Number of active Pass-2a quadratic ridge straightening edges.
    pub n_ridge_edges: usize,
    /// Whether Pass-2b affine whitening was accepted and frozen.
    pub affine_active: bool,
    /// Pass-3 empirical gate decision reason.
    pub affine_gate_reason: String,
    /// Pass-3 permutation-equivariant score-discrepancy probe `rho_aff`.
    pub rho_aff: f64,
    /// Estimated precision condition number before Pass-2b whitening.
    pub kappa_before: f64,
    /// Estimated precision condition number after Pass-2b whitening (`1.0` when accepted).
    pub kappa_after: f64,
    /// Honestly metered Phase-1 gradient evaluations.
    pub compile_grad_evals: usize,
    /// Total audited IMH proposals across all chains (`0` if inactive).
    pub imh_proposals: u64,
    /// Total audited IMH accepts across all chains (`0` if inactive).
    pub imh_accepts: u64,
}

/// Deterministic limited-memory BFGS (m = 8) ascent for Phase-1 mode finding.
#[allow(clippy::too_many_lines)]
fn lbfgs_mode_find<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    max_iters: usize,
    grad_evals: &mut usize,
) -> Result<Vec<f64>, OracleError> {
    const HISTORY: usize = 8;

    let mut x = vec![0.0_f64; dim];
    let mut grad = vec![0.0_f64; dim];
    let mut lp = match eval.log_density_grad(&x, &mut grad)? {
        EvalOutcome::Finite(v) => {
            *grad_evals += 1;
            v
        }
        EvalOutcome::OutsideSupport => {
            *grad_evals += 1;
            return Ok(x);
        }
    };

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(HISTORY);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(HISTORY);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(HISTORY);

    let mut dir = vec![0.0_f64; dim];
    let mut x_cand = vec![0.0_f64; dim];
    let mut g_cand = vec![0.0_f64; dim];

    for _ in 0..max_iters {
        let g_norm = dot(&grad, &grad).sqrt();
        let x_norm = dot(&x, &x).sqrt();
        if !g_norm.is_finite() || g_norm <= 1e-8 * (1.0 + x_norm) {
            break;
        }

        // Two-loop L-BFGS recursion for minimizing f = -log_p (so q = -grad, dir = -H * (-grad) = H * grad).
        dir.copy_from_slice(&grad);
        let m = s_hist.len();
        let mut alphas = [0.0_f64; HISTORY];
        for i in (0..m).rev() {
            let a = rho_hist[i] * dot(&s_hist[i], &dir);
            alphas[i] = a;
            for (d_k, &y_k) in dir.iter_mut().zip(y_hist[i].iter()) {
                *d_k -= a * y_k;
            }
        }
        if m > 0 {
            let sy = dot(&s_hist[m - 1], &y_hist[m - 1]);
            let yy = dot(&y_hist[m - 1], &y_hist[m - 1]);
            if sy > 1e-12 && yy > 1e-12 {
                let gamma = (sy / yy).clamp(1e-6, 1e6);
                for d_k in &mut dir {
                    *d_k *= gamma;
                }
            }
        }
        for i in 0..m {
            let beta = rho_hist[i] * dot(&y_hist[i], &dir);
            let coeff = alphas[i] - beta;
            for (d_k, &s_k) in dir.iter_mut().zip(s_hist[i].iter()) {
                *d_k += coeff * s_k;
            }
        }

        // Ensure ascent direction; fall back to steepest ascent if needed.
        let mut slope = dot(&grad, &dir);
        if !slope.is_finite() || slope <= 1e-14 {
            dir.copy_from_slice(&grad);
            slope = dot(&grad, &dir);
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
        }
        let dir_norm = dot(&dir, &dir).sqrt();
        if dir_norm > 50.0 {
            let scale = 50.0 / dir_norm;
            for d_k in &mut dir {
                *d_k *= scale;
            }
            slope *= scale;
        }

        // Backtracking Armijo line search.
        let mut step = 1.0_f64;
        let mut accepted = false;
        let mut lp_new = lp;
        for _ in 0..14 {
            for i in 0..dim {
                x_cand[i] = x[i] + step * dir[i];
            }
            *grad_evals += 1;
            if let EvalOutcome::Finite(v) = eval.log_density_grad(&x_cand, &mut g_cand)?
                && v.is_finite()
                && g_cand.iter().all(|g| g.is_finite())
                && v >= lp + 1e-4 * step * slope
            {
                lp_new = v;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }

        // Curvature pair for minimizing -log_p: s = x_new - x, y = (-g_new) - (-g) = g - g_new.
        let mut s_vec = vec![0.0; dim];
        let mut y_vec = vec![0.0; dim];
        for i in 0..dim {
            s_vec[i] = x_cand[i] - x[i];
            y_vec[i] = grad[i] - g_cand[i];
        }
        let sy = dot(&s_vec, &y_vec);
        if sy > 1e-12 && sy.is_finite() {
            if s_hist.len() == HISTORY {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }

        x.copy_from_slice(&x_cand);
        grad.copy_from_slice(&g_cand);
        lp = lp_new;
    }

    Ok(x)
}

/// Fit a frozen [`FlatteningBijection`] via white-box analytical passes (`ReparamPlan`)
/// composed with geometry-assisted local mode + Hessian `faer` symmetric inverse-square-root
/// affine whitening (`P^{-1/2}`) and Paper 07's Pass-3 Do-No-Harm empirical gate.
///
/// # Errors
/// Returns [`OracleError`] if evaluator acquisition or evaluation fails fatally.
pub fn fit_flattening_bijection<'o, O>(
    oracle: &'o O,
    plan: Option<&ReparamPlan>,
    config: &CompilerReparamConfig,
) -> Result<(FlatteningBijection, CompilerDiagnostics), OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let dim = oracle.descriptor().dim;
    let inner_eval = oracle.acquire_evaluator()?;
    fit_flattening_bijection_with_eval(inner_eval, dim, plan, config)
}

/// Internal evaluator-generic implementation of [`fit_flattening_bijection`] shared by local and parallel paths.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn fit_flattening_bijection_with_eval<E: GradEvaluator>(
    inner_eval: E,
    dim: usize,
    plan: Option<&ReparamPlan>,
    config: &CompilerReparamConfig,
) -> Result<(FlatteningBijection, CompilerDiagnostics), OracleError> {
    let nc_rules = match (config.enable_non_centering, plan) {
        (true, Some(p)) => p.non_center_rules.clone(),
        _ => Vec::new(),
    };
    let ridge_edges = match (config.enable_ridge_flattening, plan) {
        (true, Some(p)) => p.ridge_edges.clone(),
        _ => Vec::new(),
    };

    let n_nc = nc_rules.len();
    let n_ridge = ridge_edges.len();

    let mut eye = Mat::zeros(dim, dim);
    for i in 0..dim {
        eye[(i, i)] = 1.0;
    }

    let base_bijection = Arc::new(FlatteningBijection::new(
        dim,
        nc_rules.clone(),
        ridge_edges.clone(),
        vec![0.0; dim],
        eye.clone(),
        false,
    )?);

    if !config.enable_affine_whitening {
        let diag = CompilerDiagnostics {
            n_non_center_rules: n_nc,
            n_ridge_edges: n_ridge,
            affine_active: false,
            affine_gate_reason: "disabled".to_owned(),
            rho_aff: 0.0,
            kappa_before: 1.0,
            kappa_after: 1.0,
            compile_grad_evals: 0,
            imh_proposals: 0,
            imh_accepts: 0,
        };
        return Ok(((*base_bijection).clone(), diag));
    }

    let mut w_eval = FlattenedEvaluator::new(inner_eval, Arc::clone(&base_bijection));
    let mut grad_evals = 0_usize;

    // Step 1: Local mode w* in (T_nc o T_flat)-pullback coordinates.
    let w_star = lbfgs_mode_find(&mut w_eval, dim, config.max_opt_iters, &mut grad_evals)?;

    // Step 2: Central finite-difference Hessian probe H(w*) (2 * d gradient evaluations).
    let eps = config.fd_step.clamp(1e-7, 1e-2);
    let mut w_probe = w_star.clone();
    let mut g_plus = vec![0.0_f64; dim];
    let mut g_minus = vec![0.0_f64; dim];
    let mut prec = Mat::zeros(dim, dim);
    let mut hess_ok = true;

    for j in 0..dim {
        let base_j = w_star[j];
        w_probe[j] = base_j + eps;
        let ok_p = matches!(
            w_eval.log_density_grad(&w_probe, &mut g_plus)?,
            EvalOutcome::Finite(_)
        );
        w_probe[j] = base_j - eps;
        let ok_m = matches!(
            w_eval.log_density_grad(&w_probe, &mut g_minus)?,
            EvalOutcome::Finite(_)
        );
        w_probe[j] = base_j;
        grad_evals += 2;

        if !ok_p || !ok_m {
            hess_ok = false;
            break;
        }
        for i in 0..dim {
            let h_ij = (g_plus[i] - g_minus[i]) / (2.0 * eps);
            if !h_ij.is_finite() {
                hess_ok = false;
                break;
            }
            prec[(i, j)] = -h_ij;
        }
        if !hess_ok {
            break;
        }
    }

    if !hess_ok {
        let diag = CompilerDiagnostics {
            n_non_center_rules: n_nc,
            n_ridge_edges: n_ridge,
            affine_active: false,
            affine_gate_reason: "hessian_non_finite".to_owned(),
            rho_aff: f64::INFINITY,
            kappa_before: 1.0,
            kappa_after: 1.0,
            compile_grad_evals: grad_evals,
            imh_proposals: 0,
            imh_accepts: 0,
        };
        return Ok(((*base_bijection).clone(), diag));
    }

    // Symmetrize precision P = -0.5 * (H + H^T) and ensure diagonal floor.
    let mut max_diag = 1.0_f64;
    for i in 0..dim {
        max_diag = max_diag.max(prec[(i, i)].abs());
        for j in (i + 1)..dim {
            let avg = f64::midpoint(prec[(i, j)], prec[(j, i)]);
            prec[(i, j)] = avg;
            prec[(j, i)] = avg;
        }
    }
    let diag_floor = (1e-4_f64).max(1e-6 * max_diag);
    for i in 0..dim {
        if prec[(i, i)] < diag_floor {
            prec[(i, i)] = diag_floor;
        }
    }

    // Factorize P via explicit `Par::Seq` self-adjoint eigendecomposition to form the
    // permutation-equivariant symmetric inverse square root A = P^{-1/2} = U Lambda^{-1/2} U^T
    // and inverse A^{-1} = P^{1/2} via 2 BLAS-3 GEMMs (`Par::Seq`).
    let mut s_diag = Diag::<f64>::zeros(dim);
    let mut u = Mat::<f64>::zeros(dim, dim);
    let mut evd_mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        dim,
        ComputeEigenvectors::Yes,
        Par::Seq,
        Spec::default(),
    ));
    if self_adjoint_evd(
        prec.as_ref(),
        s_diag.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut evd_mem),
        Spec::default(),
    )
    .is_err()
    {
        let diag = CompilerDiagnostics {
            n_non_center_rules: n_nc,
            n_ridge_edges: n_ridge,
            affine_active: false,
            affine_gate_reason: "eigen_failed".to_owned(),
            rho_aff: f64::INFINITY,
            kappa_before: 1.0,
            kappa_after: 1.0,
            compile_grad_evals: grad_evals,
            imh_proposals: 0,
            imh_accepts: 0,
        };
        return Ok(((*base_bijection).clone(), diag));
    }
    let s = s_diag.column_vector();
    let mut lam_max = f64::NEG_INFINITY;
    let mut eig_finite = true;
    for k in 0..dim {
        let sk = s[k];
        if !sk.is_finite() {
            eig_finite = false;
            break;
        }
        lam_max = lam_max.max(sk);
    }
    if !eig_finite || !lam_max.is_finite() || lam_max <= 0.0 {
        let diag = CompilerDiagnostics {
            n_non_center_rules: n_nc,
            n_ridge_edges: n_ridge,
            affine_active: false,
            affine_gate_reason: "precision_non_positive".to_owned(),
            rho_aff: f64::INFINITY,
            kappa_before: 1.0,
            kappa_after: 1.0,
            compile_grad_evals: grad_evals,
            imh_proposals: 0,
            imh_accepts: 0,
        };
        return Ok(((*base_bijection).clone(), diag));
    }

    let eig_floor = (1e-8_f64).max(1e-10 * lam_max);
    let mut u_scaled_inv_sqrt = Mat::zeros(dim, dim);
    let mut u_scaled_sqrt = Mat::zeros(dim, dim);
    let mut aff_log_abs_det = 0.0_f64;
    let mut lam_min = f64::INFINITY;
    for k in 0..dim {
        let lam = s[k].max(eig_floor);
        lam_min = lam_min.min(lam);
        let sqrt_lam = lam.sqrt();
        let inv_sqrt_lam = 1.0 / sqrt_lam;
        aff_log_abs_det -= 0.5 * lam.ln();
        for i in 0..dim {
            let u_ik = u[(i, k)];
            u_scaled_inv_sqrt[(i, k)] = u_ik * inv_sqrt_lam;
            u_scaled_sqrt[(i, k)] = u_ik * sqrt_lam;
        }
    }
    let mut aff_mat = Mat::zeros(dim, dim);
    let mut aff_inv = Mat::zeros(dim, dim);
    matmul(
        aff_mat.as_mut(),
        Accum::Replace,
        u_scaled_inv_sqrt.as_ref(),
        u.transpose(),
        1.0,
        Par::Seq,
    );
    matmul(
        aff_inv.as_mut(),
        Accum::Replace,
        u_scaled_sqrt.as_ref(),
        u.transpose(),
        1.0,
        Par::Seq,
    );
    for i in 0..dim {
        for j in (i + 1)..dim {
            let s_ij = f64::midpoint(aff_mat[(i, j)], aff_mat[(j, i)]);
            aff_mat[(i, j)] = s_ij;
            aff_mat[(j, i)] = s_ij;
            let inv_ij = f64::midpoint(aff_inv[(i, j)], aff_inv[(j, i)]);
            aff_inv[(i, j)] = inv_ij;
            aff_inv[(j, i)] = inv_ij;
        }
    }
    let kappa_before = (lam_max / lam_min).max(1.0);

    let cand_bijection = Arc::new(FlatteningBijection::from_symmetric_whitening(
        dim,
        nc_rules,
        ridge_edges,
        w_star.clone(),
        aff_mat,
        aff_inv,
        aff_log_abs_det,
        true,
    )?);

    // Pass 3: Permutation-equivariant 3-gradient Do-No-Harm score-discrepancy gate.
    let mut rho_aff = 0.0_f64;
    let (final_bijection, aff_active, gate_reason, kappa_after) = if config.enable_affine_gate {
        let mut z_eval = FlattenedEvaluator::new(w_eval.inner, Arc::clone(&cand_bijection));
        let u_val = 1.0 / (dim as f64).sqrt();
        let z_zero = vec![0.0_f64; dim];
        let z_plus = vec![u_val; dim];
        let z_minus = vec![-u_val; dim];
        let mut g0 = vec![0.0_f64; dim];
        let mut gp = vec![0.0_f64; dim];
        let mut gm = vec![0.0_f64; dim];

        let ok0 = matches!(
            z_eval.log_density_grad(&z_zero, &mut g0)?,
            EvalOutcome::Finite(_)
        );
        let okp = matches!(
            z_eval.log_density_grad(&z_plus, &mut gp)?,
            EvalOutcome::Finite(_)
        );
        let okm = matches!(
            z_eval.log_density_grad(&z_minus, &mut gm)?,
            EvalOutcome::Finite(_)
        );
        grad_evals += 3;

        if ok0 && okp && okm {
            let mut sum_sq = 0.0_f64;
            for i in 0..dim {
                let rp = (gp[i] - g0[i]) + u_val;
                let rm = (gm[i] - g0[i]) - u_val;
                sum_sq += rp * rp + rm * rm;
            }
            rho_aff = (0.5 * sum_sq).sqrt();
        } else {
            rho_aff = f64::INFINITY;
        }

        let loc_rms = (dot(&w_star, &w_star) / (dim as f64)).sqrt();
        if !rho_aff.is_finite() || rho_aff > config.rho_aff_max {
            (
                (*base_bijection).clone(),
                false,
                format!(
                    "gated_curvature_mismatch(rho={rho_aff:.3}>{:.2})",
                    config.rho_aff_max
                ),
                kappa_before,
            )
        } else if kappa_before < config.kappa_min && loc_rms < 0.5 {
            (
                (*base_bijection).clone(),
                false,
                format!(
                    "gated_mild_cond(kappa={kappa_before:.2}<{:.1})",
                    config.kappa_min
                ),
                kappa_before,
            )
        } else {
            (
                (*cand_bijection).clone(),
                true,
                format!("accepted(rho={rho_aff:.3},kappa={kappa_before:.1})"),
                1.0,
            )
        }
    } else {
        ((*cand_bijection).clone(), true, "ungated".to_owned(), 1.0)
    };

    let diag = CompilerDiagnostics {
        n_non_center_rules: n_nc,
        n_ridge_edges: n_ridge,
        affine_active: aff_active,
        affine_gate_reason: gate_reason,
        rho_aff,
        kappa_before,
        kappa_after,
        compile_grad_evals: grad_evals,
        imh_proposals: 0,
        imh_accepts: 0,
    };
    Ok((final_bijection, diag))
}

// ---------------------------------------------------------------------------
// 6. Reparameterized NUTS Execution (Local + Parallel, Bit-Identical)
// ---------------------------------------------------------------------------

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

/// Apply an exact target-invariant audited `N(0, I_d)` Independence MH step to each draw in `z`-space,
/// then transform every draw back into original `theta = T(z)` coordinates.
fn postprocess_chain_draws<E: DensityEvaluator>(
    eval: &mut FlattenedEvaluator<E>,
    bijection: &FlatteningBijection,
    chain: &mut NutsChainOutput,
    chain_id: u32,
    n_draws: usize,
    seed: u64,
    run_imh: bool,
) -> Result<(u64, u64), OracleError> {
    let dim = bijection.dim();
    let mut imh_proposals = 0_u64;
    let mut imh_accepts = 0_u64;

    if run_imh {
        let mut z_prop = vec![0.0_f64; dim];
        for step in 0..n_draws {
            let start = step * dim;
            let z_cur = &mut chain.draws[start..start + dim];
            let mut rng = Substream::new(
                seed,
                PhaseDomain::Production,
                chain_id,
                (n_draws + step) as u64,
            );
            for slot in &mut z_prop {
                *slot = rng.normal_f64();
            }
            let lp_cur = match eval.log_density(z_cur)? {
                EvalOutcome::Finite(v) => v,
                EvalOutcome::OutsideSupport => continue,
            };
            let lp_prop = match eval.log_density(&z_prop)? {
                EvalOutcome::Finite(v) => v,
                EvalOutcome::OutsideSupport => {
                    imh_proposals += 1;
                    continue;
                }
            };
            let log_q_cur = -0.5 * dot(z_cur, z_cur);
            let log_q_prop = -0.5 * dot(&z_prop, &z_prop);
            let log_alpha = (lp_prop - log_q_prop) - (lp_cur - log_q_cur);
            imh_proposals += 1;
            if log_alpha.is_finite() && (log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha) {
                z_cur.copy_from_slice(&z_prop);
                imh_accepts += 1;
            }
        }
    }

    // Transform z-space draws back to original theta coordinates via frozen bijection.
    let mut theta_buf = vec![0.0_f64; dim];
    for step in 0..n_draws {
        let start = step * dim;
        let slice = &mut chain.draws[start..start + dim];
        bijection.forward_into(slice, &mut theta_buf)?;
        slice.copy_from_slice(&theta_buf);
    }

    Ok((imh_proposals, imh_accepts))
}

/// Assemble reparameterized NUTS chains into a canonical [`InferenceResult`] stamped with
/// Paper 07 compiler provenance notes.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn assemble_reparam_result(
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    chains: &[NutsChainOutput],
    diag: &CompilerDiagnostics,
) -> Result<InferenceResult, OracleError> {
    let n_chains = chains.len();
    let n_draws = plan.n_draws;
    let n_params = desc.dim;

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

    let mut notes = vec![
        format!("n_warmup={}", plan.n_warmup),
        format!("n_chains={n_chains}"),
        format!("n_walnuts_reversibility_rejects={n_walnuts_reversibility_rejects}"),
        format!("reparam_nc_rules={}", diag.n_non_center_rules),
        format!("reparam_ridge_edges={}", diag.n_ridge_edges),
        format!("reparam_aff_active={}", diag.affine_active),
        format!("reparam_aff_gate={}", diag.affine_gate_reason),
        format!("reparam_rho_aff={:.4}", diag.rho_aff),
        format!(
            "reparam_kappa_before={:.2},reparam_kappa_after={:.2}",
            diag.kappa_before, diag.kappa_after
        ),
        format!("reparam_compile_grad_evals={}", diag.compile_grad_evals),
    ];
    if diag.imh_proposals > 0 {
        let rate = (diag.imh_accepts as f64) / (diag.imh_proposals as f64);
        notes.push(format!(
            "reparam_imh_accept_rate={rate:.4}({}/{})",
            diag.imh_accepts, diag.imh_proposals
        ));
    }

    let provenance = make_provenance("CompilerReparam-NUTS", desc, &device, plan, notes);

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

/// Run Paper 07 compiler-reparameterized NUTS locally on the caller thread.
///
/// Phase 1 freezes a [`FlatteningBijection`] via [`fit_flattening_bijection`]; Phase 2 runs
/// NUTS in flattened `z` coordinates and transforms draws back to original `theta` coordinates.
///
/// # Errors
/// Returns [`OracleError`] if plan token validation, Phase-1 compilation, or NUTS execution fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_compiler_reparam_nuts_local<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    reparam_plan: Option<&ReparamPlan>,
    config: &CompilerReparamConfig,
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

    let (bijection, mut diag) = fit_flattening_bijection(oracle, reparam_plan, config)?;
    let bijection_arc = Arc::new(bijection);
    let run_imh = config.enable_imh_interleave
        && diag.rho_aff.is_finite()
        && diag.rho_aff <= config.imh_rho_threshold;

    let inner_eval = oracle.acquire_evaluator()?;
    let mut flat_eval = FlattenedEvaluator::new(inner_eval, Arc::clone(&bijection_arc));

    let mut chains = Vec::with_capacity(plan.n_chains);
    for c in 0..plan.n_chains {
        let mut out = run_nuts_chain(
            token,
            &mut flat_eval,
            desc.dim,
            c as u32,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
            &config.nuts,
        )?;
        let (props, accs) = postprocess_chain_draws(
            &mut flat_eval,
            &bijection_arc,
            &mut out,
            c as u32,
            plan.n_draws,
            plan.seed,
            run_imh,
        )?;
        diag.imh_proposals += props;
        diag.imh_accepts += accs;
        chains.push(out);
    }

    assemble_reparam_result(&desc, *run.device(), plan, &chains, &diag)
}

/// Run Paper 07 compiler-reparameterized NUTS concurrently via `rayon` (with deterministic
/// single-threaded fallback when `parallel` is disabled).
///
/// Produces **bit-identical** draws and diagnostics compared to [`run_compiler_reparam_nuts_local`]
/// on the same seed.
///
/// # Errors
/// Returns [`OracleError`] if plan token validation, Phase-1 compilation, worker spawning,
/// or NUTS execution fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_compiler_reparam_nuts_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    reparam_plan: Option<&ReparamPlan>,
    config: &CompilerReparamConfig,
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

    // Phase 1 runs deterministically once before spawning parallel chains.
    let phase1_eval = oracle.spawn_worker_evaluator()?;
    let (bijection, mut diag) =
        fit_flattening_bijection_with_eval(phase1_eval, dim, reparam_plan, config)?;
    let bijection_arc = Arc::new(bijection);
    let run_imh = config.enable_imh_interleave
        && diag.rho_aff.is_finite()
        && diag.rho_aff <= config.imh_rho_threshold;

    #[cfg(feature = "parallel")]
    let chain_results: Vec<(NutsChainOutput, u64, u64)> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let inner_eval = oracle.spawn_worker_evaluator()?;
            let mut flat_eval = FlattenedEvaluator::new(inner_eval, Arc::clone(&bijection_arc));
            let mut out = run_nuts_chain(
                token,
                &mut flat_eval,
                dim,
                c as u32,
                n_warmup,
                n_draws,
                seed,
                &config.nuts,
            )?;
            let (props, accs) = postprocess_chain_draws(
                &mut flat_eval,
                &bijection_arc,
                &mut out,
                c as u32,
                n_draws,
                seed,
                run_imh,
            )?;
            Ok((out, props, accs))
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let chain_results: Vec<(NutsChainOutput, u64, u64)> = {
        let inner_eval = oracle.spawn_worker_evaluator()?;
        let mut flat_eval = FlattenedEvaluator::new(inner_eval, Arc::clone(&bijection_arc));
        let mut out_vec = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            let mut out = run_nuts_chain(
                token,
                &mut flat_eval,
                dim,
                c as u32,
                n_warmup,
                n_draws,
                seed,
                &config.nuts,
            )?;
            let (props, accs) = postprocess_chain_draws(
                &mut flat_eval,
                &bijection_arc,
                &mut out,
                c as u32,
                n_draws,
                seed,
                run_imh,
            )?;
            out_vec.push((out, props, accs));
        }
        out_vec
    };

    let mut chains = Vec::with_capacity(n_chains);
    for (ch, props, accs) in chain_results {
        diag.imh_proposals += props;
        diag.imh_accepts += accs;
        chains.push(ch);
    }

    assemble_reparam_result(&desc, *run.device(), plan, &chains, &diag)
}
