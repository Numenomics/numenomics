//! Certified Pass 5 exact 1D & 2D circulant-embedding spectral whitening discovery & rewrite.
//!
//! Matches centered Gaussian-process priors `f: real[D] ~ mv_normal(mu, K(X; alpha, rho) + j * I)`
//! on strictly uniform 1D grids (`[D]` / `[D, 1]`) or strictly uniform 2D row-major tensor grids
//! (`[N1*N2, 2]`), probe-verifies an exact strictly PSD Wood–Chan / Dietrich–Newsam circulant
//! embedding (`M >= D`, power-of-two per axis), and rewrites the prior into:
//! - fresh standard-normal latent vector `w: real[M] ~ normal(0, 1)`
//! - deterministic GP field `f = mu + circulant_gp.whiten_forward(w, X, alpha, rho, j, ...)`
//!   (or bare `circulant_gp.whiten_forward(...)` for zero-mean priors).
//!
//! Runs in Pass 5 **after** Pass 4 `DenseGp` and `KroneckerGp` marginalizations, so conjugate
//! Gaussian GPs still receive exact closed-form marginalization while non-Gaussian GPs
//! (Poisson LGCP, Bernoulli logit GP, Student-t GP, hierarchical GLMs, etc.) automatically
//! receive `O(M log M)` zero-allocation spectral whitening with exact reverse-mode AD.
//!
//! Lean 4 contract: `Numenomics/pudding@c77722fa`
//! (`NumenomicsPPL.V011CirculantSkewT.circulantWhitening_posterior_soundRewrite` &
//! `circulantWhitening2D_cov_parity`).

#![forbid(unsafe_code)]

use crate::logquad::{expr_uses_var, support_bounds_use_var};
use crate::plan::PassError;
use crate::runtime::BoundData;
use numenomics_cert::{
    CertWitness, CirculantGpWitness, KERNEL_CIRCULANT_GP_WHITEN, RULE_CIRCULANT_GP_WHITEN,
    RewriteCertificate, THEOREM_CIRCULANT_GP_WHITEN, is_circulant_nonneg_data_expr,
    is_circulant_positive_data_expr, is_circulant_positive_expr, verify_certificate,
};
use numenomics_core::circulant_gp::{
    CirculantConfig, CirculantEmbedding1D, CirculantEmbedding2D, CirculantError, StationaryKernel,
    detect_uniform_grid_2d_row_major, validate_uniform_grid_1d,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, Dim, DimId, DimKind, DistFamily, Dtype,
    Evidence, ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, GpKernel, Kernel,
    KernelId, KernelKind, LinOp, Literal, MapOp, Rewrite, RuleId, Size, SourceSpan, Stage, Support,
    Ty, VarDecl, VarId, VarKind, expr_uses_plate_index,
};
use std::collections::BTreeSet;
use std::fmt;

/// Default minimum physical GP grid dimension `D` for Pass 5 circulant whitening.
pub const DEFAULT_CIRCULANT_GP_MIN_DIM: usize = 32;

/// Configuration for Pass 5 circulant-embedding spectral whitening.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CirculantGpConfig {
    /// Minimum physical GP dimension `D` required to activate Pass 5 circulant whitening.
    pub min_dim: usize,
    /// Maximum 1D embedding size `M` allowed during compile-time PSD probing.
    pub max_embed_dim_1d: usize,
    /// Maximum per-axis 2D embedding size `M1, M2` allowed during compile-time PSD probing.
    pub max_embed_dim_2d: usize,
    /// Relative spacing tolerance for uniform-grid validation.
    pub grid_rtol: f64,
    /// Absolute spacing tolerance for uniform-grid validation.
    pub grid_atol: f64,
    /// Strict positivity floor for circulant eigenvalues (`lambda[k] > min_eig_tol`).
    pub min_eig_tol: f64,
}

impl Default for CirculantGpConfig {
    fn default() -> Self {
        Self {
            min_dim: DEFAULT_CIRCULANT_GP_MIN_DIM,
            max_embed_dim_1d: 1 << 16,
            max_embed_dim_2d: 1 << 10,
            grid_rtol: 1e-7,
            grid_atol: 1e-10,
            min_eig_tol: 0.0,
        }
    }
}

/// Explicit decline diagnostic explaining why a candidate centered GP prior was not
/// rewritten by Pass 5 circulant-embedding spectral whitening.
#[derive(Debug, Clone, PartialEq)]
pub enum CirculantGpDeclineReason {
    /// GP latent variable was already eliminated or reparameterized by an earlier pass.
    AlreadyEliminated,
    /// Physical GP grid dimension `D` is strictly below `circulant_gp_min_dim`.
    BelowMinDim {
        /// Physical GP dimension `D`.
        dim: usize,
        /// Configured minimum threshold.
        min_dim: usize,
    },
    /// GP covariance kernel is not a supported stationary circulant kernel (or `Periodic` in 2D).
    UnsupportedKernel {
        /// Encountered kernel family.
        kernel: GpKernel,
    },
    /// Input coordinates `X` failed strict uniform 1D or 2D row-major tensor grid validation.
    NonUniformGrid {
        /// Human-readable grid validation failure detail.
        detail: String,
    },
    /// Compile-time PSD probe failed to find a strictly PSD circulant embedding within `max_embed_dim`.
    NonPsdEmbedding {
        /// Final embedding size tested.
        embed_size: usize,
        /// Minimum observed circulant eigenvalue.
        min_eig: f64,
    },
    /// Prior mean, inputs, jitter, period, or dimension could not be statically/data-bound.
    NonBindableExpression {
        /// Human-readable explanation.
        detail: String,
    },
    /// Hyperparameter could not be algebraically proved strictly positive.
    UnprovedPositiveHyperparam {
        /// Offending parameter label (`alpha`, `rho`, or `period`).
        param: &'static str,
    },
    /// Cyclic or leaked variable reference (e.g., support bound or hyperparameter depends on `f`).
    CyclicOrLeakedReference {
        /// Human-readable explanation.
        detail: String,
    },
}

impl fmt::Display for CirculantGpDeclineReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyEliminated => write!(f, "already eliminated or reparameterized"),
            Self::BelowMinDim { dim, min_dim } => {
                write!(f, "grid dimension D={dim} < circulant_gp_min_dim={min_dim}")
            }
            Self::UnsupportedKernel { kernel } => {
                write!(f, "unsupported kernel {kernel:?} for circulant whitening")
            }
            Self::NonUniformGrid { detail } => write!(f, "non-uniform grid: {detail}"),
            Self::NonPsdEmbedding {
                embed_size,
                min_eig,
            } => write!(
                f,
                "non-PSD circulant embedding at M={embed_size} (min_eig={min_eig:.6e})"
            ),
            Self::NonBindableExpression { detail } => {
                write!(f, "non-bindable expression: {detail}")
            }
            Self::UnprovedPositiveHyperparam { param } => {
                write!(f, "hyperparameter `{param}` not algebraically positive")
            }
            Self::CyclicOrLeakedReference { detail } => {
                write!(f, "cyclic or leaked reference: {detail}")
            }
        }
    }
}

/// Recorded decline diagnostic for one candidate GP latent variable in Pass 5.
#[derive(Debug, Clone, PartialEq)]
pub struct CirculantGpDecline {
    /// Candidate GP latent variable ID.
    pub gp_var: VarId,
    /// Candidate GP variable name.
    pub gp_name: String,
    /// Structured decline reason.
    pub reason: CirculantGpDeclineReason,
    /// Source span of the GP prior factor.
    pub span: SourceSpan,
}

/// Result of one certified Pass 5 circulant-embedding spectral whitening rewrite.
#[derive(Debug, Clone)]
pub struct CirculantGpRewrite {
    /// Original centered GP latent variable ID (`f`).
    pub gp_var: VarId,
    /// Original centered GP latent variable name (`f`).
    pub gp_name: String,
    /// Fresh whitened standard-normal latent variable ID (`w`).
    pub whitened_var: VarId,
    /// Fresh whitened standard-normal latent variable name (`w`).
    pub whitened_name: String,
    /// Physical GP grid dimension `D`.
    pub latent_dim: DimId,
    /// Name of `latent_dim`.
    pub latent_dim_name: String,
    /// Fresh static embedding dimension `M >= D`.
    pub embed_dim: DimId,
    /// Name of `embed_dim`.
    pub embed_dim_name: String,
    /// Concrete physical grid extent along axis 1 (`D` for 1D, `N1` for 2D).
    pub grid_n1: usize,
    /// Concrete physical grid extent along axis 2 (`None` for 1D, `Some(N2)` for 2D).
    pub grid_n2: Option<usize>,
    /// Power-of-two embedding dimension along axis 1 (`M` for 1D, `M1` for 2D).
    pub embed_m1: usize,
    /// Power-of-two embedding dimension along axis 2 (`0` for 1D, `M2 >= 2` for 2D).
    pub embed_m2: usize,
    /// Stationary covariance kernel.
    pub kernel: GpKernel,
    /// Original centered prior factor ID in `pre`.
    pub prior_factor_id: FactorId,
    /// Fresh standard-normal prior factor ID in `post`.
    pub std_prior_factor_id: FactorId,
    /// Certified Level-2 constrained rewrite object.
    pub rewrite: Rewrite<Constrained, Constrained>,
    /// Verified proof-carrying rewrite certificate (`CertWitness::CirculantGp`).
    pub certificate: RewriteCertificate,
}

struct MatchedPriorCov {
    kernel: GpKernel,
    inputs_expr: ExprId,
    amplitude_expr: ExprId,
    lengthscale_expr: ExprId,
    period_expr: Option<ExprId>,
    jitter_expr: Option<ExprId>,
}

/// Attempts to discover, probe, rewrite, and TCB-verify one centered GP prior in `pre`
/// using concrete grid data from `data`.
///
/// Records structured [`CirculantGpDecline`] entries and [`Decision`] logs for every declined
/// candidate GP prior, adding every examined candidate to `attempted` so repeated invocations
/// terminate cleanly.
///
/// # Errors
/// Returns [`PassError::Cert`] if an emitted rewrite certificate fails trusted TCB replay.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::if_not_else
)]
pub fn circulant_gp_one_with_data(
    pre: &Density<Constrained>,
    data: &BoundData,
    already_done: &[VarId],
    reserved_names: &[&str],
    attempted: &mut BTreeSet<VarId>,
    config: CirculantGpConfig,
    declines: &mut Vec<CirculantGpDecline>,
    decisions: &mut Vec<Decision>,
) -> Result<Option<CirculantGpRewrite>, PassError> {
    let record_decline = |gp_var: VarId,
                          gp_name: &str,
                          span: SourceSpan,
                          reason: CirculantGpDeclineReason,
                          declines: &mut Vec<CirculantGpDecline>,
                          decisions: &mut Vec<Decision>| {
        decisions.push(Decision {
            pass: 5,
            rule: RuleId::new(RULE_CIRCULANT_GP_WHITEN),
            status: DecisionStatus::Refused,
            reason: format!("declined circulant GP whitening on `{gp_name}`: {reason}"),
            spans: vec![span],
            predicted_cost: None,
        });
        declines.push(CirculantGpDecline {
            gp_var,
            gp_name: gp_name.to_owned(),
            reason,
            span,
        });
    };

    for v in &pre.state_vars {
        if attempted.contains(&v.id) {
            continue;
        }
        if v.kind != VarKind::Param
            || v.ty.dtype != Dtype::Real
            || v.ty.support != Support::Real
            || v.ty.dims.len() != 1
        {
            continue;
        }
        let latent_dim = v.ty.dims[0];

        // Find unmodified unplated `f ~ mv_normal(prior_mean, prior_cov)` prior factor.
        let Some((prior_factor, prior_mean, prior_cov)) = find_centered_mvn_prior(pre, v.id) else {
            continue;
        };
        let Some(matched_cov) = match_gp_cov_expr(pre, prior_cov, latent_dim) else {
            continue;
        };

        attempted.insert(v.id);

        if already_done.contains(&v.id) {
            record_decline(
                v.id,
                &v.name,
                prior_factor.span,
                CirculantGpDeclineReason::AlreadyEliminated,
                declines,
                decisions,
            );
            continue;
        }

        // 1. Kernel support check.
        if !matches!(
            matched_cov.kernel,
            GpKernel::Rbf
                | GpKernel::Matern32
                | GpKernel::Matern52
                | GpKernel::OrnsteinUhlenbeck
                | GpKernel::Periodic
        ) {
            record_decline(
                v.id,
                &v.name,
                prior_factor.span,
                CirculantGpDeclineReason::UnsupportedKernel {
                    kernel: matched_cov.kernel,
                },
                declines,
                decisions,
            );
            continue;
        }

        // 2. Acyclicity & leak checks.
        if support_bounds_use_var(pre, v.id) {
            record_decline(
                v.id,
                &v.name,
                prior_factor.span,
                CirculantGpDeclineReason::CyclicOrLeakedReference {
                    detail: "another variable's support bound references this GP latent".into(),
                },
                declines,
                decisions,
            );
            continue;
        }
        if expr_uses_var(pre, prior_mean, v.id) || expr_uses_var(pre, prior_cov, v.id) {
            record_decline(
                v.id,
                &v.name,
                prior_factor.span,
                CirculantGpDeclineReason::CyclicOrLeakedReference {
                    detail: "prior mean or covariance references the GP latent".into(),
                },
                declines,
                decisions,
            );
            continue;
        }
        if expr_uses_plate_index(&pre.exprs, prior_mean) {
            record_decline(
                v.id,
                &v.name,
                prior_factor.span,
                CirculantGpDeclineReason::NonBindableExpression {
                    detail: "prior_mean contains free plate indices".into(),
                },
                declines,
                decisions,
            );
            continue;
        }
        if !expr_is_scalar_or_1d_dim(pre, prior_mean, latent_dim) {
            record_decline(
                v.id,
                &v.name,
                prior_factor.span,
                CirculantGpDeclineReason::NonBindableExpression {
                    detail: "prior_mean must be scalar or 1D over [latent_dim]".into(),
                },
                declines,
                decisions,
            );
            continue;
        }

        // 3. Algebraic positivity and scalarity of alpha, rho, and optional period.
        let mut hp_failed = false;
        for &(label, expr) in &[
            ("alpha", matched_cov.amplitude_expr),
            ("rho", matched_cov.lengthscale_expr),
        ] {
            if expr_uses_var(pre, expr, v.id) {
                record_decline(
                    v.id,
                    &v.name,
                    prior_factor.span,
                    CirculantGpDeclineReason::CyclicOrLeakedReference {
                        detail: format!("`{label}` references GP latent"),
                    },
                    declines,
                    decisions,
                );
                hp_failed = true;
                break;
            }
            if expr_uses_plate_index(&pre.exprs, expr) || !expr_is_scalar(pre, expr) {
                record_decline(
                    v.id,
                    &v.name,
                    prior_factor.span,
                    CirculantGpDeclineReason::NonBindableExpression {
                        detail: format!("`{label}` must be a plate-free scalar"),
                    },
                    declines,
                    decisions,
                );
                hp_failed = true;
                break;
            }
            if !is_circulant_positive_expr(pre, expr) {
                record_decline(
                    v.id,
                    &v.name,
                    prior_factor.span,
                    CirculantGpDeclineReason::UnprovedPositiveHyperparam { param: label },
                    declines,
                    decisions,
                );
                hp_failed = true;
                break;
            }
        }
        if hp_failed {
            continue;
        }
        if let Some(period_expr) = matched_cov.period_expr {
            if expr_uses_var(pre, period_expr, v.id) {
                record_decline(
                    v.id,
                    &v.name,
                    prior_factor.span,
                    CirculantGpDeclineReason::CyclicOrLeakedReference {
                        detail: "`period` references GP latent".into(),
                    },
                    declines,
                    decisions,
                );
                continue;
            }
            if expr_uses_plate_index(&pre.exprs, period_expr) || !expr_is_scalar(pre, period_expr) {
                record_decline(
                    v.id,
                    &v.name,
                    prior_factor.span,
                    CirculantGpDeclineReason::NonBindableExpression {
                        detail: "`period` must be a plate-free scalar".into(),
                    },
                    declines,
                    decisions,
                );
                continue;
            }
            if !is_circulant_positive_data_expr(pre, period_expr) {
                record_decline(
                    v.id,
                    &v.name,
                    prior_factor.span,
                    CirculantGpDeclineReason::NonBindableExpression {
                        detail: "`period` for Periodic kernel must be a strictly positive Stage::Data / constant scalar"
                            .into(),
                    },
                    declines,
                    decisions,
                );
                continue;
            }
        }

        // 4. Resolve concrete grid dimension D and check min_dim.
        let Some((latent_dim_name, d_len)) = resolve_density_dim(pre, latent_dim, data) else {
            record_decline(
                v.id,
                &v.name,
                prior_factor.span,
                CirculantGpDeclineReason::NonBindableExpression {
                    detail: format!("unbound grid dimension {latent_dim:?}"),
                },
                declines,
                decisions,
            );
            continue;
        };
        if d_len < config.min_dim || d_len < 2 {
            record_decline(
                v.id,
                &v.name,
                prior_factor.span,
                CirculantGpDeclineReason::BelowMinDim {
                    dim: d_len,
                    min_dim: config.min_dim,
                },
                declines,
                decisions,
            );
            continue;
        }

        // 5. Resolve Stage::Data inputs X and determine 1D vs 2D grid geometry.
        let Some((x_coords, n_cols)) =
            resolve_data_inputs(pre, matched_cov.inputs_expr, latent_dim, d_len, data)
        else {
            record_decline(
                v.id,
                &v.name,
                prior_factor.span,
                CirculantGpDeclineReason::NonBindableExpression {
                    detail: "inputs X must be bound Stage::Data Real[D], Real[D, 1], or Real[D, 2]"
                        .into(),
                },
                declines,
                decisions,
            );
            continue;
        };
        let is_2d = n_cols == 2;
        if is_2d && matched_cov.kernel == GpKernel::Periodic {
            record_decline(
                v.id,
                &v.name,
                prior_factor.span,
                CirculantGpDeclineReason::UnsupportedKernel {
                    kernel: matched_cov.kernel,
                },
                declines,
                decisions,
            );
            continue;
        }

        // 6. Resolve Stage::Data jitter >= 0 (default 0.0) and optional Stage::Data period > 0.
        let jitter_val = match matched_cov.jitter_expr {
            None => 0.0,
            Some(j_expr) => {
                if !is_circulant_nonneg_data_expr(pre, j_expr) {
                    record_decline(
                        v.id,
                        &v.name,
                        prior_factor.span,
                        CirculantGpDeclineReason::NonBindableExpression {
                            detail: "jitter must be a non-negative finite literal or declared non-negative Stage::Data Real scalar"
                                .into(),
                        },
                        declines,
                        decisions,
                    );
                    continue;
                }
                if let Some(jv) = eval_nonneg_scalar_data_expr(pre, j_expr, data) {
                    jv
                } else {
                    record_decline(
                        v.id,
                        &v.name,
                        prior_factor.span,
                        CirculantGpDeclineReason::NonBindableExpression {
                            detail: "jitter must be a non-negative finite Stage::Data scalar"
                                .into(),
                        },
                        declines,
                        decisions,
                    );
                    continue;
                }
            }
        };
        let stat_kernel = match matched_cov.kernel {
            GpKernel::Rbf => StationaryKernel::Rbf,
            GpKernel::Matern32 => StationaryKernel::Matern32,
            GpKernel::Matern52 => StationaryKernel::Matern52,
            GpKernel::OrnsteinUhlenbeck => StationaryKernel::OrnsteinUhlenbeck,
            GpKernel::Periodic => {
                let Some(p_expr) = matched_cov.period_expr else {
                    continue;
                };
                let Some(p_val) = eval_pos_scalar_data_expr(pre, p_expr, data) else {
                    record_decline(
                        v.id,
                        &v.name,
                        prior_factor.span,
                        CirculantGpDeclineReason::NonBindableExpression {
                            detail: "Periodic kernel period must be a strictly positive Stage::Data scalar"
                                .into(),
                        },
                        declines,
                        decisions,
                    );
                    continue;
                };
                StationaryKernel::Periodic { period: p_val }
            }
            GpKernel::Linear | GpKernel::WhiteNoise => continue,
        };

        // 7. Validate uniform 1D or 2D grid and probe-construct strictly PSD circulant embedding.
        let alpha_static = eval_pos_scalar_data_expr(pre, matched_cov.amplitude_expr, data);
        let rho_static = eval_pos_scalar_data_expr(pre, matched_cov.lengthscale_expr, data);
        let alpha_probe = alpha_static.unwrap_or(1.0);

        let (grid_n1, grid_n2, embed_m1, embed_m2) = if !is_2d {
            let spacing =
                match validate_uniform_grid_1d(x_coords, config.grid_rtol, config.grid_atol) {
                    Ok(h) => h,
                    Err(e) => {
                        record_decline(
                            v.id,
                            &v.name,
                            prior_factor.span,
                            CirculantGpDeclineReason::NonUniformGrid {
                                detail: e.to_string(),
                            },
                            declines,
                            decisions,
                        );
                        continue;
                    }
                };
            let circ_cfg = CirculantConfig::non_periodic()
                .with_max_embed_dim(config.max_embed_dim_1d)
                .with_min_eig_tol(config.min_eig_tol)
                .with_grid_tol(config.grid_rtol, config.grid_atol);
            let probe_res = if let Some(rho_val) = rho_static {
                CirculantEmbedding1D::from_uniform(
                    d_len,
                    spacing,
                    stat_kernel,
                    alpha_probe,
                    rho_val,
                    jitter_val,
                    circ_cfg,
                )
            } else {
                let extent = ((d_len - 1) as f64) * spacing;
                let mut probe = Err(CirculantError::EmbeddingNotPsd {
                    embed_size: 0,
                    min_eig: f64::NAN,
                });
                for &scale in &[2.0_f64, 1.0, 0.5, 0.2] {
                    let rho_try = (scale * extent).max(spacing);
                    match CirculantEmbedding1D::from_uniform(
                        d_len,
                        spacing,
                        stat_kernel,
                        alpha_probe,
                        rho_try,
                        jitter_val,
                        circ_cfg,
                    ) {
                        Ok(emb) => {
                            probe = Ok(emb);
                            break;
                        }
                        Err(e) => probe = Err(e),
                    }
                }
                probe
            };
            match probe_res {
                Ok(emb) => (d_len, None, emb.embed_size(), 0usize),
                Err(CirculantError::EmbeddingNotPsd {
                    embed_size,
                    min_eig,
                }) => {
                    record_decline(
                        v.id,
                        &v.name,
                        prior_factor.span,
                        CirculantGpDeclineReason::NonPsdEmbedding {
                            embed_size,
                            min_eig,
                        },
                        declines,
                        decisions,
                    );
                    continue;
                }
                Err(e) => {
                    record_decline(
                        v.id,
                        &v.name,
                        prior_factor.span,
                        CirculantGpDeclineReason::NonBindableExpression {
                            detail: e.to_string(),
                        },
                        declines,
                        decisions,
                    );
                    continue;
                }
            }
        } else {
            let (n1, n2, hx, hy) = match detect_uniform_grid_2d_row_major(
                x_coords,
                config.grid_rtol,
                config.grid_atol,
            ) {
                Ok(g) if g.0 * g.1 == d_len => g,
                Ok((n1, n2, _, _)) => {
                    record_decline(
                        v.id,
                        &v.name,
                        prior_factor.span,
                        CirculantGpDeclineReason::NonUniformGrid {
                            detail: format!("2D grid shape ({n1}x{n2}) != D={d_len}"),
                        },
                        declines,
                        decisions,
                    );
                    continue;
                }
                Err(e) => {
                    record_decline(
                        v.id,
                        &v.name,
                        prior_factor.span,
                        CirculantGpDeclineReason::NonUniformGrid {
                            detail: e.to_string(),
                        },
                        declines,
                        decisions,
                    );
                    continue;
                }
            };
            let circ_cfg = CirculantConfig::non_periodic()
                .with_max_embed_dim(config.max_embed_dim_2d)
                .with_min_eig_tol(config.min_eig_tol)
                .with_grid_tol(config.grid_rtol, config.grid_atol);
            let probe_res = if let Some(rho_val) = rho_static {
                CirculantEmbedding2D::from_uniform(
                    n1,
                    n2,
                    hx,
                    hy,
                    stat_kernel,
                    alpha_probe,
                    rho_val,
                    jitter_val,
                    circ_cfg,
                )
            } else {
                let extent = (((n1 - 1) as f64) * hx).hypot(((n2 - 1) as f64) * hy);
                let mut probe = Err(CirculantError::EmbeddingNotPsd {
                    embed_size: 0,
                    min_eig: f64::NAN,
                });
                for &scale in &[1.0_f64, 0.5, 0.25] {
                    let rho_try = (scale * extent).max(hx.max(hy));
                    match CirculantEmbedding2D::from_uniform(
                        n1,
                        n2,
                        hx,
                        hy,
                        stat_kernel,
                        alpha_probe,
                        rho_try,
                        jitter_val,
                        circ_cfg,
                    ) {
                        Ok(emb) => {
                            probe = Ok(emb);
                            break;
                        }
                        Err(e) => probe = Err(e),
                    }
                }
                probe
            };
            match probe_res {
                Ok(emb) => (n1, Some(n2), emb.m1(), emb.m2()),
                Err(CirculantError::EmbeddingNotPsd {
                    embed_size,
                    min_eig,
                }) => {
                    record_decline(
                        v.id,
                        &v.name,
                        prior_factor.span,
                        CirculantGpDeclineReason::NonPsdEmbedding {
                            embed_size,
                            min_eig,
                        },
                        declines,
                        decisions,
                    );
                    continue;
                }
                Err(e) => {
                    record_decline(
                        v.id,
                        &v.name,
                        prior_factor.span,
                        CirculantGpDeclineReason::NonBindableExpression {
                            detail: e.to_string(),
                        },
                        declines,
                        decisions,
                    );
                    continue;
                }
            }
        };

        let total_m = if embed_m2 == 0 {
            embed_m1
        } else {
            embed_m1 * embed_m2
        };

        // 8. Synthesize post density with fresh embed_dim, fresh whitened_var, deterministic gp_var,
        //    and replacement standard-normal prior factor.
        let embed_dim = DimId(pre.dims.iter().map(|d| d.id.0 + 1).max().unwrap_or(0));
        let embed_dim_name = fresh_dim_name(pre, &format!("{}_circ_m", v.name));
        let whitened_var = VarId(
            pre.state_vars
                .iter()
                .chain(&pre.data_vars)
                .chain(&pre.deterministic_vars)
                .map(|vd| vd.id.0 + 1)
                .max()
                .unwrap_or(0),
        );
        let whitened_name = fresh_var_name(pre, reserved_names, &format!("{}_circ_w", v.name));
        let std_prior_factor_id =
            FactorId(pre.factors.iter().map(|f| f.id.0 + 1).max().unwrap_or(0));
        let sp = prior_factor.span;

        let mut post = pre.clone();
        post.dims.push(Dim {
            id: embed_dim,
            name: embed_dim_name.clone(),
            kind: DimKind::Set,
            size: Size::Static(total_m),
            span: sp,
        });

        let w_decl = VarDecl {
            id: whitened_var,
            name: whitened_name.clone(),
            kind: VarKind::Param,
            ty: Ty {
                dtype: Dtype::Real,
                dims: vec![embed_dim],
                support: Support::Real,
                stage: Stage::Param,
            },
            init: None,
            internal: false,
            span: v.span,
        };
        for sv in &mut post.state_vars {
            if sv.id == v.id {
                *sv = w_decl.clone();
                break;
            }
        }

        let w_ref = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(whitened_var),
                dims: Vec::new(),
            },
            sp,
        );
        let jitter_arg = match matched_cov.jitter_expr {
            Some(j) => j,
            None => post.exprs.push(
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(0.0)),
                    dims: Vec::new(),
                },
                sp,
            ),
        };
        let k_tag_e = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(i64::from(matched_cov.kernel.tag()))),
                dims: Vec::new(),
            },
            sp,
        );
        #[allow(clippy::cast_possible_wrap)]
        let m1_e = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(embed_m1 as i64)),
                dims: Vec::new(),
            },
            sp,
        );
        #[allow(clippy::cast_possible_wrap)]
        let m2_e = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(embed_m2 as i64)),
                dims: Vec::new(),
            },
            sp,
        );
        #[allow(clippy::cast_possible_wrap)]
        let n1_e = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(grid_n1 as i64)),
                dims: Vec::new(),
            },
            sp,
        );
        #[allow(clippy::cast_possible_wrap)]
        let n2_e = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(grid_n2.unwrap_or(0) as i64)),
                dims: Vec::new(),
            },
            sp,
        );
        let mut call_args = vec![
            w_ref,
            matched_cov.inputs_expr,
            matched_cov.amplitude_expr,
            matched_cov.lengthscale_expr,
            jitter_arg,
            k_tag_e,
            m1_e,
            m2_e,
            n1_e,
            n2_e,
        ];
        if let Some(p_expr) = matched_cov.period_expr {
            call_args.push(p_expr);
        }
        let call_expr = post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_CIRCULANT_GP_WHITEN),
                args: call_args,
            },
            sp,
        );
        let init_expr = if is_zero_mean_expr(pre, prior_mean) {
            call_expr
        } else {
            post.exprs.push(
                ExprKind::Map {
                    op: MapOp::Add,
                    args: vec![prior_mean, call_expr],
                },
                sp,
            )
        };

        let insert_pos = pre
            .deterministic_vars
            .iter()
            .position(|dv| dv.init.is_some_and(|e| expr_uses_var(pre, e, v.id)))
            .unwrap_or(pre.deterministic_vars.len());
        post.deterministic_vars.insert(
            insert_pos,
            VarDecl {
                id: v.id,
                name: v.name.clone(),
                kind: VarKind::Deterministic,
                ty: v.ty.clone(),
                init: Some(init_expr),
                internal: false,
                span: v.span,
            },
        );

        let plate_m = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(embed_dim),
                dims: Vec::new(),
            },
            sp,
        );
        let w_k = post.exprs.push(
            ExprKind::Gather {
                source: w_ref,
                dim: embed_dim,
                axis: 0,
                index: plate_m,
            },
            sp,
        );
        let zero_e = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(0.0)),
                dims: Vec::new(),
            },
            sp,
        );
        let one_e = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            sp,
        );
        for f in &mut post.factors {
            if f.id == prior_factor.id {
                *f = Factor {
                    id: std_prior_factor_id,
                    plates: vec![embed_dim],
                    kind: FactorKind::Dist {
                        family: DistFamily::Normal,
                        value: w_k,
                        args: vec![zero_e, one_e],
                        role: FactorRole::Latent,
                    },
                    modifier: None,
                    span: sp,
                };
                break;
            }
        }

        #[allow(clippy::cast_possible_truncation)]
        let witness = CirculantGpWitness {
            gp_var: v.id,
            whitened_var,
            latent_dim,
            embed_dim,
            grid_n1: grid_n1 as u32,
            grid_n2: grid_n2.map(|n| n as u32),
            embed_m1: embed_m1 as u32,
            embed_m2: embed_m2 as u32,
            prior_factor_id: prior_factor.id,
            std_prior_factor_id,
            prior_mean,
            prior_covariance: prior_cov,
            kernel: matched_cov.kernel,
            inputs_expr: matched_cov.inputs_expr,
            amplitude_expr: matched_cov.amplitude_expr,
            lengthscale_expr: matched_cov.lengthscale_expr,
            period_expr: matched_cov.period_expr,
            jitter_expr: matched_cov.jitter_expr,
        };
        let certificate = RewriteCertificate::seal(
            RULE_CIRCULANT_GP_WHITEN,
            THEOREM_CIRCULANT_GP_WHITEN,
            pre.model_hash,
            pre.content_hash(),
            post.content_hash(),
            CertWitness::CirculantGp(witness),
        );
        verify_certificate(pre, &post, &certificate)?;

        let dim_desc = if embed_m2 == 0 {
            format!("1D D={d_len} -> M={embed_m1}")
        } else {
            format!("2D D={d_len} -> ({embed_m1}x{embed_m2}, M={total_m})")
        };
        let explain = Decision {
            pass: 5,
            rule: RuleId::new(RULE_CIRCULANT_GP_WHITEN),
            status: DecisionStatus::Fired,
            reason: format!(
                "circulant spectral whitening on `{}` ({:?}, {dim_desc}; whitened latent `{whitened_name}`)",
                v.name, matched_cov.kernel
            ),
            spans: vec![sp],
            predicted_cost: None,
        };
        let rewrite = Rewrite {
            rule: RuleId::new(RULE_CIRCULANT_GP_WHITEN),
            post,
            reconstruct: Kernel::new(KernelKind::Deterministic {
                bindings: vec![(v.id, init_expr)],
            }),
            evidence: Evidence::Proved {
                theorem: THEOREM_CIRCULANT_GP_WHITEN.to_owned(),
                witness_hash: certificate.digest,
            },
            explain,
        };

        return Ok(Some(CirculantGpRewrite {
            gp_var: v.id,
            gp_name: v.name.clone(),
            whitened_var,
            whitened_name,
            latent_dim,
            latent_dim_name,
            embed_dim,
            embed_dim_name,
            grid_n1,
            grid_n2,
            embed_m1,
            embed_m2,
            kernel: matched_cov.kernel,
            prior_factor_id: prior_factor.id,
            std_prior_factor_id,
            rewrite,
            certificate,
        }));
    }

    Ok(None)
}

fn find_centered_mvn_prior(
    d: &Density<Constrained>,
    var_id: VarId,
) -> Option<(&Factor, ExprId, ExprId)> {
    for f in &d.factors {
        if f.modifier.is_some() || !f.plates.is_empty() {
            continue;
        }
        if let FactorKind::Dist {
            family: DistFamily::MvNormal,
            value,
            args,
            role: FactorRole::Latent,
        } = &f.kind
            && args.len() == 2
            && matches!(
                d.exprs.get(*value).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::Ref(id),
                    dims,
                }) if *id == var_id && dims.is_empty()
            )
        {
            return Some((f, args[0], args[1]));
        }
    }
    None
}

fn resolve_det_expr_acyclic(d: &Density<Constrained>, mut expr: ExprId) -> Option<ExprId> {
    let mut visited = Vec::new();
    for _ in 0..32 {
        let node = d.exprs.get(expr)?;
        let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = &node.kind
        else {
            return Some(expr);
        };
        let Some(init) = d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
        else {
            return Some(expr);
        };
        if visited.contains(vid) {
            return None;
        }
        visited.push(*vid);
        expr = init;
    }
    None
}

#[allow(clippy::too_many_lines)]
fn match_gp_cov_expr(
    d: &Density<Constrained>,
    cov_expr: ExprId,
    latent_dim: DimId,
) -> Option<MatchedPriorCov> {
    let resolved = resolve_det_expr_acyclic(d, cov_expr)?;
    let node = d.exprs.get(resolved)?;
    let extract_kernel =
        |op: &LinOp| -> Option<(GpKernel, ExprId, ExprId, ExprId, Option<ExprId>)> {
            let LinOp::Kernel {
                dim,
                kernel,
                inputs,
                params,
            } = op
            else {
                return None;
            };
            if *dim != latent_dim {
                return None;
            }
            match kernel {
                GpKernel::Periodic => {
                    if params.len() == 3 {
                        Some((*kernel, *inputs, params[0], params[1], Some(params[2])))
                    } else {
                        None
                    }
                }
                GpKernel::Rbf
                | GpKernel::Matern32
                | GpKernel::Matern52
                | GpKernel::OrnsteinUhlenbeck => {
                    if params.len() == 2 {
                        Some((*kernel, *inputs, params[0], params[1], None))
                    } else {
                        None
                    }
                }
                GpKernel::Linear | GpKernel::WhiteNoise => {
                    if params.is_empty() {
                        None
                    } else {
                        Some((*kernel, *inputs, params[0], params[0], None))
                    }
                }
            }
        };

    match &node.kind {
        ExprKind::LinOp(op @ LinOp::Kernel { .. }) => {
            let (kernel, inputs_expr, amplitude_expr, lengthscale_expr, period_expr) =
                extract_kernel(op)?;
            Some(MatchedPriorCov {
                kernel,
                inputs_expr,
                amplitude_expr,
                lengthscale_expr,
                period_expr,
                jitter_expr: None,
            })
        }
        ExprKind::LinOp(LinOp::Sum(terms)) if terms.len() == 2 => {
            let pair = |a: &LinOp, b: &LinOp| {
                let (kernel, inputs_expr, amplitude_expr, lengthscale_expr, period_expr) =
                    extract_kernel(a)?;
                let LinOp::Diag { dim: dd, diag } = b else {
                    return None;
                };
                (*dd == latent_dim).then_some(MatchedPriorCov {
                    kernel,
                    inputs_expr,
                    amplitude_expr,
                    lengthscale_expr,
                    period_expr,
                    jitter_expr: Some(*diag),
                })
            };
            pair(&terms[0], &terms[1]).or_else(|| pair(&terms[1], &terms[0]))
        }
        ExprKind::Map {
            op: MapOp::Add,
            args,
        } if args.len() == 2 => {
            let a = resolve_det_expr_acyclic(d, args[0])?;
            let b = resolve_det_expr_acyclic(d, args[1])?;
            let (na, nb) = (d.exprs.get(a)?, d.exprs.get(b)?);
            let pair = |kn: &ExprKind, dn: &ExprKind| {
                let (ExprKind::LinOp(kop), ExprKind::LinOp(LinOp::Diag { dim: dd, diag })) =
                    (kn, dn)
                else {
                    return None;
                };
                if *dd != latent_dim {
                    return None;
                }
                let (kernel, inputs_expr, amplitude_expr, lengthscale_expr, period_expr) =
                    extract_kernel(kop)?;
                Some(MatchedPriorCov {
                    kernel,
                    inputs_expr,
                    amplitude_expr,
                    lengthscale_expr,
                    period_expr,
                    jitter_expr: Some(*diag),
                })
            };
            pair(&na.kind, &nb.kind).or_else(|| pair(&nb.kind, &na.kind))
        }
        _ => None,
    }
}

fn resolve_density_dim(
    d: &Density<Constrained>,
    dim_id: DimId,
    data: &BoundData,
) -> Option<(String, usize)> {
    let decl = d.dims.iter().find(|dd| dd.id == dim_id)?;
    let size = match &decl.size {
        Size::Static(n) => *n,
        Size::Dynamic(name) => *data
            .dim_sizes
            .get(name)
            .or_else(|| data.dim_sizes.get(&decl.name))?,
    };
    Some((decl.name.clone(), size))
}

fn resolve_data_inputs<'a>(
    d: &Density<Constrained>,
    expr: ExprId,
    latent_dim: DimId,
    d_len: usize,
    data: &'a BoundData,
) -> Option<(&'a [f64], usize)> {
    let mut cur = expr;
    let mut visited = Vec::new();
    for _ in 0..32 {
        let node = d.exprs.get(cur)?;
        let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = &node.kind
        else {
            return None;
        };
        if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
            if dv.ty.dtype != Dtype::Real || !matches!(dv.ty.stage, Stage::Static | Stage::Data) {
                return None;
            }
            let n_cols = match dv.ty.dims.as_slice() {
                [d0] if *d0 == latent_dim => 1usize,
                [d0, d1] if *d0 == latent_dim => {
                    let col_decl = d.dims.iter().find(|decl| decl.id == *d1)?;
                    match col_decl.size {
                        Size::Static(cols) if cols == 1 || cols == 2 => cols,
                        _ => return None,
                    }
                }
                _ => return None,
            };
            let vals = data.reals.get(&dv.name)?;
            if vals.len() != d_len.checked_mul(n_cols)? {
                return None;
            }
            return Some((vals.as_slice(), n_cols));
        }
        if visited.contains(vid) {
            return None;
        }
        visited.push(*vid);
        let det = d.deterministic_vars.iter().find(|v| v.id == *vid)?;
        if !matches!(det.ty.stage, Stage::Static | Stage::Data) {
            return None;
        }
        cur = det.init?;
    }
    None
}

fn eval_scalar_data_expr(d: &Density<Constrained>, expr: ExprId, data: &BoundData) -> Option<f64> {
    let mut cur = expr;
    let mut visited = Vec::new();
    for _ in 0..32 {
        let node = d.exprs.get(cur)?;
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            } if dims.is_empty() => return Some(*v),
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(v)),
                dims,
            } if dims.is_empty() => {
                #[allow(clippy::cast_precision_loss)]
                return Some(*v as f64);
            }
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                dims,
            } if dims.is_empty() => {
                if let Some(dv) = d.data_vars.iter().find(|v| v.id == *vid) {
                    if !dv.ty.dims.is_empty() || !matches!(dv.ty.stage, Stage::Static | Stage::Data)
                    {
                        return None;
                    }
                    return match dv.ty.dtype {
                        Dtype::Real => data
                            .reals
                            .get(&dv.name)
                            .and_then(|v| (v.len() == 1).then_some(v[0])),
                        Dtype::Int => data.ints.get(&dv.name).and_then(|v| {
                            #[allow(clippy::cast_precision_loss)]
                            (v.len() == 1).then_some(v[0] as f64)
                        }),
                        Dtype::Index(_) | Dtype::Bool => None,
                    };
                }
                if visited.contains(vid) {
                    return None;
                }
                visited.push(*vid);
                let det = d.deterministic_vars.iter().find(|v| v.id == *vid)?;
                if !det.ty.dims.is_empty() || !matches!(det.ty.stage, Stage::Static | Stage::Data) {
                    return None;
                }
                cur = det.init?;
            }
            _ => return None,
        }
    }
    None
}

fn eval_nonneg_scalar_data_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    data: &BoundData,
) -> Option<f64> {
    let v = eval_scalar_data_expr(d, expr, data)?;
    (v >= 0.0 && v.is_finite()).then_some(v)
}

fn eval_pos_scalar_data_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    data: &BoundData,
) -> Option<f64> {
    let v = eval_scalar_data_expr(d, expr, data)?;
    (v > 0.0 && v.is_finite()).then_some(v)
}

fn expr_is_scalar(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(_),
            dims,
        } => dims.is_empty(),
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        } => {
            dims.is_empty()
                && d.state_vars
                    .iter()
                    .chain(&d.data_vars)
                    .chain(&d.deterministic_vars)
                    .find(|v| v.id == *vid)
                    .is_some_and(|v| v.ty.dims.is_empty())
        }
        ExprKind::Map { args, .. } => args.iter().all(|&a| expr_is_scalar(d, a)),
        _ => false,
    }
}

fn expr_is_scalar_or_1d_dim(d: &Density<Constrained>, expr: ExprId, target_dim: DimId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(_),
            dims,
        } => dims.is_empty(),
        ExprKind::Atom {
            atom: Atom::Fill { .. },
            dims,
        } => dims.is_empty() || dims.as_slice() == [target_dim],
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        } => {
            dims.is_empty()
                && d.state_vars
                    .iter()
                    .chain(&d.data_vars)
                    .chain(&d.deterministic_vars)
                    .find(|v| v.id == *vid)
                    .is_some_and(|v| v.ty.dims.is_empty() || v.ty.dims.as_slice() == [target_dim])
        }
        ExprKind::Map { args, .. } => args
            .iter()
            .all(|&a| expr_is_scalar_or_1d_dim(d, a, target_dim)),
        _ => false,
    }
}

fn is_zero_mean_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Real(v))
                | Atom::Fill {
                    value: Literal::Real(v),
                },
            ..
        } => *v == 0.0,
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(0))
                | Atom::Fill {
                    value: Literal::Int(0),
                },
            ..
        } => true,
        _ => false,
    }
}

fn fresh_dim_name(d: &Density<Constrained>, base: &str) -> String {
    if d.dims.iter().all(|dim| dim.name != base) {
        return base.to_owned();
    }
    for idx in 1usize.. {
        let cand = format!("{base}_{idx}");
        if d.dims.iter().all(|dim| dim.name != cand) {
            return cand;
        }
    }
    unreachable!()
}

fn fresh_var_name(d: &Density<Constrained>, reserved: &[&str], base: &str) -> String {
    let in_use = |name: &str| {
        reserved.contains(&name)
            || d.state_vars
                .iter()
                .chain(&d.data_vars)
                .chain(&d.deterministic_vars)
                .any(|v| v.name == name)
    };
    if !in_use(base) {
        return base.to_owned();
    }
    for idx in 1usize.. {
        let cand = format!("{base}_{idx}");
        if !in_use(&cand) {
            return cand;
        }
    }
    unreachable!()
}
