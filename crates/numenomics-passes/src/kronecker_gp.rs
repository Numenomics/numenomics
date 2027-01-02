//! Pass 4 separable Kronecker 2D GP (`K = K_1 ⊗ K_2`, `C = K_1 ⊗ K_2 + sigma^2 I`)
//! structural matcher, certified elimination, and decline diagnostics (`pudding@8c71b251`).
//!
//! Matches `NumenomicsPPL.KroneckerGpV010` 1-for-1:
//! - Section 1: `kron_diag_add_noise`, `kron_add_noise_posDef`, `kron_add_noise_logDet`,
//!   `kron_add_noise_quadForm`, `kron_mulVec_eq_matrix_sandwich` (`O(n_1^3 + n_2^3)` spectral
//!   factorization instead of `O((n_1 n_2)^3)` dense Cholesky!).
//! - Section 2: Lean-verified PSD kernel family: `Rbf`, `OrnsteinUhlenbeck` (Matérn-1/2),
//!   `Matern32`, `Matern52` (arbitrary feature dim `d`), and 1D `Periodic` (strictly 1D inputs).

#![forbid(unsafe_code)]

use crate::logquad::{
    collect_expr_vars, expr_uses_var, factor_uses_var, is_positive_expr, support_bounds_use_var,
};
use numenomics_cert::{
    CertError, CertWitness, KERNEL_KRONECKER_GP_MARGINAL, KERNEL_KRONECKER_GP_RECONSTRUCT,
    KroneckerGpWitness, RULE_KRONECKER_GP_MARGINAL, RewriteCertificate,
    THEOREM_KRONECKER_GP_MARGINAL, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, Dtype, Evidence,
    ExprId, ExprKind, Factor, FactorId, FactorKind, FactorRole, GpKernel, Kernel, KernelId,
    KernelKind, LinOp, Literal, MapOp, PotentialRole, Rewrite, RuleId, SourceSpan, Stage, Support,
    VarId, VarKind,
};
use std::fmt;

/// Explicit soundness reason why a 2D GP block declined Kronecker spectral factorization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KroneckerGpDeclineReason {
    /// Covariance is not a separable Kronecker product `LinOp::Kron(K1, K2)`.
    NonSeparableKernel,
    /// One of the factor kernels is outside the Lean-proved PSD family.
    UnsupportedKernelFamily {
        /// Unsupported kernel family.
        kernel: GpKernel,
    },
    /// Periodic kernel used with multi-dimensional inputs (`KroneckerGpV010` proves 1D only;
    /// 2D+ Euclidean periodic kernels are indefinite).
    Non1DPeriodicInputs,
    /// Factor inputs are not `Stage::Data` on the axis dimension.
    NonDataStageInputs,
    /// Kernel hyperparameter or observation noise is not algebraically positive and plate-free.
    NonPositiveHyperparameter,
    /// Optional factor jitter is not a strictly positive finite `Stage::Data` scalar.
    InvalidJitter,
    /// Observation factor is not unmodified conjugate Gaussian on `[dim1, dim2]`.
    NonConjugateObservation,
    /// Latent 2D GP variable leaks into an uncaptured factor or support bound.
    LeakedLatentReference,
    /// Prior mean, observation scale, or kernel hyperparameter is a compound expression not
    /// directly bindable by the specialized Kronecker GP runtime.
    NonBindableExpression,
}

impl fmt::Display for KroneckerGpDeclineReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonSeparableKernel => {
                write!(
                    f,
                    "covariance is not a separable Kronecker product `kron(K1, K2)`"
                )
            }
            Self::UnsupportedKernelFamily { kernel } => {
                write!(
                    f,
                    "kernel {kernel:?} is outside the Lean-proved Kronecker PSD family"
                )
            }
            Self::Non1DPeriodicInputs => {
                write!(
                    f,
                    "Periodic kernel requires strictly 1D Stage::Data inputs (2D+ periodic is indefinite)"
                )
            }
            Self::NonDataStageInputs => {
                write!(f, "Kronecker GP factor inputs must be Stage::Data")
            }
            Self::NonPositiveHyperparameter => {
                write!(
                    f,
                    "Kronecker GP hyperparameters and observation noise must be algebraically positive and plate-free"
                )
            }
            Self::InvalidJitter => {
                write!(
                    f,
                    "Kronecker GP factor jitter must be a strictly positive finite Stage::Data scalar"
                )
            }
            Self::NonConjugateObservation => {
                write!(
                    f,
                    "observation must be unmodified conjugate Gaussian on the 2D grid"
                )
            }
            Self::LeakedLatentReference => {
                write!(
                    f,
                    "latent 2D GP variable leaks into another factor or support bound"
                )
            }
            Self::NonBindableExpression => {
                write!(
                    f,
                    "Kronecker GP prior mean or hyperparameter is a compound expression not directly bindable"
                )
            }
        }
    }
}

/// Diagnostic record for a 2D GP candidate declined by Kronecker detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KroneckerGpDecline {
    /// Target variable name (`f` or `y`).
    pub target_name: String,
    /// Explicit decline reason.
    pub reason: KroneckerGpDeclineReason,
    /// Source span.
    pub span: SourceSpan,
}

/// Certified Pass 4 separable Kronecker 2D GP elimination / spectral lowering.
#[derive(Debug, Clone)]
pub struct KroneckerGpElimination {
    /// Eliminated latent 2D GP variable name (`None` for direct marginalized `observe y ~ mv_normal(...)`).
    pub eliminated_name: Option<String>,
    /// Eliminated latent 2D GP variable ID (`None` for direct marginalized `y`).
    pub eliminated_var: Option<VarId>,
    /// First grid axis dimension name (`N1`).
    pub dim1_name: String,
    /// First grid axis dimension ID.
    pub dim1: DimId,
    /// Second grid axis dimension name (`N2`).
    pub dim2_name: String,
    /// Second grid axis dimension ID.
    pub dim2: DimId,
    /// Prior factor ID (`Some` for latent form, `None` for direct marginalized form).
    pub prior_factor_id: Option<FactorId>,
    /// Observation factor ID.
    pub obs_factor_id: FactorId,
    /// Prior mean expression `m` (scalar or `[dim1, dim2]`).
    pub prior_mean: ExprId,
    /// Axis-1 PSD kernel family.
    pub kernel1: GpKernel,
    /// Axis-1 `Stage::Data` inputs expression.
    pub inputs1: ExprId,
    /// Axis-1 `Stage::Data` inputs variable name.
    pub inputs1_name: String,
    /// Axis-1 hyperparameter expressions (`[alpha1, ell1]` or `[alpha1, ell1, period1]`).
    pub params1: Vec<ExprId>,
    /// Optional axis-1 positive `Stage::Data` scalar jitter.
    pub jitter1: Option<ExprId>,
    /// Axis-2 PSD kernel family.
    pub kernel2: GpKernel,
    /// Axis-2 `Stage::Data` inputs expression.
    pub inputs2: ExprId,
    /// Axis-2 `Stage::Data` inputs variable name.
    pub inputs2_name: String,
    /// Axis-2 hyperparameter expressions (`[alpha2, ell2]` or `[alpha2, ell2, period2]`).
    pub params2: Vec<ExprId>,
    /// Optional axis-2 positive `Stage::Data` scalar jitter.
    pub jitter2: Option<ExprId>,
    /// Observed response variable `y: real[dim1, dim2]`.
    pub obs_var: VarId,
    /// Observed response variable name.
    pub obs_var_name: String,
    /// Observation noise standard deviation expression `sigma`.
    pub obs_sd: ExprId,
    /// Replacement marginal potential factor ID in `post.factors`.
    pub marginal_factor_id: FactorId,
    /// Optional reconstruction call expression (`Some` iff `eliminated_var.is_some()`).
    pub reconstruct_expr: Option<ExprId>,
    /// Verified rewrite certificate (`NumenomicsPPL.kron_add_noise_quadForm`).
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

struct FactorKernelSpec {
    dim: DimId,
    kernel: GpKernel,
    inputs: ExprId,
    inputs_name: String,
    params: Vec<ExprId>,
    jitter: Option<ExprId>,
}

/// Maps a supported Kronecker GP [`GpKernel`] to its wire [`numenomics_cert::GpKernelKind`].
#[must_use]
pub(crate) const fn map_gp_kernel_to_cert(
    kernel: GpKernel,
) -> Option<numenomics_cert::GpKernelKind> {
    match kernel {
        GpKernel::Rbf => Some(numenomics_cert::GpKernelKind::Rbf),
        GpKernel::Periodic => Some(numenomics_cert::GpKernelKind::Periodic),
        GpKernel::OrnsteinUhlenbeck => Some(numenomics_cert::GpKernelKind::Matern12),
        GpKernel::Matern32 => Some(numenomics_cert::GpKernelKind::Matern32),
        GpKernel::Matern52 => Some(numenomics_cert::GpKernelKind::Matern52),
        GpKernel::Linear | GpKernel::WhiteNoise => None,
    }
}

/// Shared zero-overhead production admission gate for Pass 4 separable Kronecker 2D GP
/// factorization (`NumenomicsPlan.DiffRef.checkKroneckerGp`, `pudding@8c71b251`).
///
/// Called directly by [`eliminate_kronecker_gp`], runtime `bind_kronecker_gp`, and the offline
/// Lean↔Rust differential checker (`check-structural`).
#[inline]
#[must_use]
pub const fn check_kronecker_gp_production_gate(input: &numenomics_cert::KroneckerGpInput) -> bool {
    let grid_matches = match input.n1.checked_mul(input.n2) {
        Some(prod) => prod == input.total_obs,
        None => false,
    };
    input.n1 >= 1
        && input.n2 >= 1
        && grid_matches
        && input.hyperparams_positive
        && input.noise_positive
        && (!matches!(input.kernel1, numenomics_cert::GpKernelKind::Periodic)
            || input.period_positive1)
        && (!matches!(input.kernel2, numenomics_cert::GpKernelKind::Periodic)
            || input.period_positive2)
}

/// Attempts one certified Pass 4 separable Kronecker 2D GP elimination / spectral lowering
/// under [`THEOREM_KRONECKER_GP_MARGINAL`] (`KroneckerGpV010.lean`), immediately replaying
/// the emitted [`RewriteCertificate`] through [`verify_certificate`].
///
/// Handles both:
/// 1. Latent 2D grid GP: `f: real[N1, N2] ~ mv_normal(m, kron(K1, K2))` +
///    `plate i in N1 { plate j in N2 { observe y[i, j] ~ normal(f[i, j], sigma) } }`
/// 2. Direct marginalized 2D grid GP:
///    `observe y ~ mv_normal(m, kron(K1, K2) + diag(sigma * sigma, N1, N2))`
///
/// Declines non-separable 2D kernels and 2D+ Periodic kernels with explicit diagnostics in
/// `declines_out`.
///
/// # Errors
/// Returns [`CertError`] only if an emitted certificate fails trusted replay verification.
#[allow(clippy::too_many_lines)]
pub fn eliminate_kronecker_gp(
    pre: &Density<Constrained>,
    declines_out: &mut Vec<KroneckerGpDecline>,
) -> Result<Option<KroneckerGpElimination>, CertError> {
    // Pass A: Latent 2D grid GP `f: real[N1, N2] ~ mv_normal(m, kron(K1, K2))`.
    for f_decl in &pre.state_vars {
        if f_decl.kind != VarKind::Param
            || f_decl.ty.dtype != Dtype::Real
            || f_decl.ty.support != Support::Real
            || f_decl.ty.dims.len() != 2
        {
            continue;
        }
        let dim1 = f_decl.ty.dims[0];
        let dim2 = f_decl.ty.dims[1];
        let Some((prior_f, prior_mean, cov_expr)) = find_latent_mv_normal_prior(pre, f_decl.id)
        else {
            continue;
        };

        let cov_resolved = resolve_det_expr(pre, cov_expr);
        let Some(ExprKind::LinOp(linop)) = pre.exprs.get(cov_resolved).map(|n| &n.kind) else {
            declines_out.push(KroneckerGpDecline {
                target_name: f_decl.name.clone(),
                reason: KroneckerGpDeclineReason::NonSeparableKernel,
                span: prior_f.span,
            });
            continue;
        };
        let LinOp::Kron(op1, op2) = linop else {
            declines_out.push(KroneckerGpDecline {
                target_name: f_decl.name.clone(),
                reason: KroneckerGpDeclineReason::NonSeparableKernel,
                span: prior_f.span,
            });
            continue;
        };

        let (k1, k1_hyper_pos, k1_period_pos) =
            match extract_factor_kernel(pre, op1, dim1, Some(f_decl.id)) {
                Ok(k) => k,
                Err(reason) => {
                    declines_out.push(KroneckerGpDecline {
                        target_name: f_decl.name.clone(),
                        reason,
                        span: prior_f.span,
                    });
                    continue;
                }
            };
        let (k2, k2_hyper_pos, k2_period_pos) =
            match extract_factor_kernel(pre, op2, dim2, Some(f_decl.id)) {
                Ok(k) => k,
                Err(reason) => {
                    declines_out.push(KroneckerGpDecline {
                        target_name: f_decl.name.clone(),
                        reason,
                        span: prior_f.span,
                    });
                    continue;
                }
            };

        if expr_uses_var(pre, prior_mean, f_decl.id)
            || expr_has_any_plate_index(pre, prior_mean)
            || support_bounds_use_var(pre, f_decl.id)
        {
            declines_out.push(KroneckerGpDecline {
                target_name: f_decl.name.clone(),
                reason: KroneckerGpDeclineReason::LeakedLatentReference,
                span: prior_f.span,
            });
            continue;
        }
        if !is_bindable_kron_mean(pre, prior_mean, dim1, dim2) {
            declines_out.push(KroneckerGpDecline {
                target_name: f_decl.name.clone(),
                reason: KroneckerGpDeclineReason::NonBindableExpression,
                span: prior_f.span,
            });
            continue;
        }

        // Find unique 2D plated Gaussian observation `observe y[i, j] ~ normal(f[i, j], sigma)`.
        let Some((obs_f, obs_var, obs_var_name, obs_sd)) =
            find_2d_plate_normal_obs(pre, f_decl.id, dim1, dim2)
        else {
            declines_out.push(KroneckerGpDecline {
                target_name: f_decl.name.clone(),
                reason: KroneckerGpDeclineReason::NonConjugateObservation,
                span: prior_f.span,
            });
            continue;
        };

        let noise_positive = !expr_uses_var(pre, obs_sd, f_decl.id)
            && !expr_has_any_plate_index(pre, obs_sd)
            && is_positive_expr(pre, obs_sd);
        let n1 = static_dim_or_one(pre, dim1);
        let n2 = static_dim_or_one(pre, dim2);
        let Some(kernel1) = map_gp_kernel_to_cert(k1.kernel) else {
            continue;
        };
        let Some(kernel2) = map_gp_kernel_to_cert(k2.kernel) else {
            continue;
        };
        if !check_kronecker_gp_production_gate(&numenomics_cert::KroneckerGpInput {
            n1,
            n2,
            total_obs: n1.saturating_mul(n2),
            kernel1,
            kernel2,
            hyperparams_positive: k1_hyper_pos && k2_hyper_pos,
            noise_positive,
            period_positive1: k1_period_pos,
            period_positive2: k2_period_pos,
        }) {
            declines_out.push(KroneckerGpDecline {
                target_name: f_decl.name.clone(),
                reason: KroneckerGpDeclineReason::NonPositiveHyperparameter,
                span: obs_f.span,
            });
            continue;
        }
        if !is_bindable_kron_scalar(pre, obs_sd) {
            declines_out.push(KroneckerGpDecline {
                target_name: f_decl.name.clone(),
                reason: KroneckerGpDeclineReason::NonBindableExpression,
                span: obs_f.span,
            });
            continue;
        }

        // Ensure `f` does not leak into any other factor or deterministic var.
        let leaked =
            pre.factors.iter().any(|f| {
                f.id != prior_f.id && f.id != obs_f.id && factor_uses_var(pre, f, f_decl.id)
            }) || pre
                .deterministic_vars
                .iter()
                .any(|dv| dv.init.is_some_and(|e| expr_uses_var(pre, e, f_decl.id)));
        if leaked {
            declines_out.push(KroneckerGpDecline {
                target_name: f_decl.name.clone(),
                reason: KroneckerGpDeclineReason::LeakedLatentReference,
                span: prior_f.span,
            });
            continue;
        }

        let elim = build_certified_kronecker_gp(
            pre,
            Some((f_decl.id, f_decl.name.clone(), prior_f.id)),
            obs_f.id,
            prior_mean,
            k1,
            k2,
            obs_var,
            obs_var_name,
            obs_sd,
            obs_f.span,
        )?;
        return Ok(Some(elim));
    }

    // Pass B: Direct marginalized 2D grid GP:
    // `observe y ~ mv_normal(m, kron(K1, K2) + kron(diag(sigma^2, N1), diag(1.0, N2)))`.
    for obs_f in &pre.factors {
        if !obs_f.plates.is_empty() || obs_f.modifier.is_some() {
            continue;
        }
        let FactorKind::Dist {
            family: DistFamily::MvNormal,
            value,
            args,
            role: FactorRole::Observed,
        } = &obs_f.kind
        else {
            continue;
        };
        if args.len() != 2 {
            continue;
        }
        let Some(obs_var) = extract_var_ref(pre, *value) else {
            continue;
        };
        let Some(obs_decl) = pre.data_vars.iter().find(|v| v.id == obs_var) else {
            continue;
        };
        if obs_decl.ty.dtype != Dtype::Real
            || !matches!(obs_decl.ty.stage, Stage::Static | Stage::Data)
            || obs_decl.ty.dims.len() != 2
        {
            continue;
        }
        let dim1 = obs_decl.ty.dims[0];
        let dim2 = obs_decl.ty.dims[1];
        let prior_mean = args[0];
        let cov_resolved = resolve_det_expr(pre, args[1]);
        let Some(ExprKind::LinOp(LinOp::Sum(terms))) = pre.exprs.get(cov_resolved).map(|n| &n.kind)
        else {
            declines_out.push(KroneckerGpDecline {
                target_name: obs_decl.name.clone(),
                reason: KroneckerGpDeclineReason::NonSeparableKernel,
                span: obs_f.span,
            });
            continue;
        };
        if terms.len() != 2 {
            declines_out.push(KroneckerGpDecline {
                target_name: obs_decl.name.clone(),
                reason: KroneckerGpDeclineReason::NonSeparableKernel,
                span: obs_f.span,
            });
            continue;
        }
        let Some((kron_op, obs_sd)) =
            match_direct_kron_plus_noise(pre, &terms[0], &terms[1], dim1, dim2)
                .or_else(|| match_direct_kron_plus_noise(pre, &terms[1], &terms[0], dim1, dim2))
        else {
            declines_out.push(KroneckerGpDecline {
                target_name: obs_decl.name.clone(),
                reason: KroneckerGpDeclineReason::NonSeparableKernel,
                span: obs_f.span,
            });
            continue;
        };
        let LinOp::Kron(op1, op2) = kron_op else {
            unreachable!();
        };
        let (k1, k1_hyper_pos, k1_period_pos) = match extract_factor_kernel(pre, op1, dim1, None) {
            Ok(k) => k,
            Err(reason) => {
                declines_out.push(KroneckerGpDecline {
                    target_name: obs_decl.name.clone(),
                    reason,
                    span: obs_f.span,
                });
                continue;
            }
        };
        let (k2, k2_hyper_pos, k2_period_pos) = match extract_factor_kernel(pre, op2, dim2, None) {
            Ok(k) => k,
            Err(reason) => {
                declines_out.push(KroneckerGpDecline {
                    target_name: obs_decl.name.clone(),
                    reason,
                    span: obs_f.span,
                });
                continue;
            }
        };
        let noise_positive =
            !expr_has_any_plate_index(pre, obs_sd) && is_positive_expr(pre, obs_sd);
        let n1 = static_dim_or_one(pre, dim1);
        let n2 = static_dim_or_one(pre, dim2);
        let Some(kernel1) = map_gp_kernel_to_cert(k1.kernel) else {
            continue;
        };
        let Some(kernel2) = map_gp_kernel_to_cert(k2.kernel) else {
            continue;
        };
        if expr_has_any_plate_index(pre, prior_mean)
            || !check_kronecker_gp_production_gate(&numenomics_cert::KroneckerGpInput {
                n1,
                n2,
                total_obs: n1.saturating_mul(n2),
                kernel1,
                kernel2,
                hyperparams_positive: k1_hyper_pos && k2_hyper_pos,
                noise_positive,
                period_positive1: k1_period_pos,
                period_positive2: k2_period_pos,
            })
        {
            declines_out.push(KroneckerGpDecline {
                target_name: obs_decl.name.clone(),
                reason: KroneckerGpDeclineReason::NonPositiveHyperparameter,
                span: obs_f.span,
            });
            continue;
        }
        if !is_bindable_kron_mean(pre, prior_mean, dim1, dim2)
            || !is_bindable_kron_scalar(pre, obs_sd)
        {
            declines_out.push(KroneckerGpDecline {
                target_name: obs_decl.name.clone(),
                reason: KroneckerGpDeclineReason::NonBindableExpression,
                span: obs_f.span,
            });
            continue;
        }

        let elim = build_certified_kronecker_gp(
            pre,
            None,
            obs_f.id,
            prior_mean,
            k1,
            k2,
            obs_var,
            obs_decl.name.clone(),
            obs_sd,
            obs_f.span,
        )?;
        return Ok(Some(elim));
    }

    // Also record explicit NonSeparableKernel decline for any 1D `mv_normal` with 2D inputs
    // using Matérn/OU/Periodic (for clear user diagnostics!).
    for f_decl in &pre.state_vars {
        if f_decl.ty.dims.len() == 1
            && let Some((prior_f, _, cov_expr)) = find_latent_mv_normal_prior(pre, f_decl.id)
        {
            let cov_resolved = resolve_det_expr(pre, cov_expr);
            if let Some(ExprKind::LinOp(linop)) = pre.exprs.get(cov_resolved).map(|n| &n.kind)
                && is_non_separable_2d_input_kernel(pre, linop)
            {
                declines_out.push(KroneckerGpDecline {
                    target_name: f_decl.name.clone(),
                    reason: KroneckerGpDeclineReason::NonSeparableKernel,
                    span: prior_f.span,
                });
            }
        }
    }

    Ok(None)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_certified_kronecker_gp(
    pre: &Density<Constrained>,
    latent: Option<(VarId, String, FactorId)>,
    obs_factor_id: FactorId,
    prior_mean: ExprId,
    k1: FactorKernelSpec,
    k2: FactorKernelSpec,
    obs_var: VarId,
    obs_var_name: String,
    obs_sd: ExprId,
    span: SourceSpan,
) -> Result<KroneckerGpElimination, CertError> {
    let (eliminated_var, eliminated_name, prior_factor_id) = match latent {
        Some((vid, name, pf)) => (Some(vid), Some(name), Some(pf)),
        None => (None, None, None),
    };

    let mut post = pre.clone();
    if let Some(elim_var) = eliminated_var {
        post.state_vars.retain(|v| v.id != elim_var);
    }
    post.factors
        .retain(|f| Some(f.id) != prior_factor_id && f.id != obs_factor_id);

    let next_factor_id = FactorId(
        pre.factors
            .iter()
            .map(|f| f.id.0)
            .max()
            .map_or(0, |m| m + 1),
    );
    let obs_var_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(obs_var),
            dims: Vec::new(),
        },
        span,
    );
    let mut call_args = vec![prior_mean, k1.inputs, k2.inputs, obs_var_ref, obs_sd];
    call_args.extend_from_slice(&k1.params);
    call_args.extend_from_slice(&k2.params);
    if let Some(j1) = k1.jitter {
        call_args.push(j1);
    }
    if let Some(j2) = k2.jitter {
        call_args.push(j2);
    }

    let marg_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(KERNEL_KRONECKER_GP_MARGINAL),
            args: call_args.clone(),
        },
        span,
    );
    let reconstruct_expr = eliminated_var.map(|_| {
        post.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(KERNEL_KRONECKER_GP_RECONSTRUCT),
                args: call_args,
            },
            span,
        )
    });

    let mut scope = Vec::new();
    collect_expr_vars(pre, prior_mean, &mut scope);
    collect_expr_vars(pre, k1.inputs, &mut scope);
    collect_expr_vars(pre, k2.inputs, &mut scope);
    for &p in k1.params.iter().chain(&k2.params) {
        collect_expr_vars(pre, p, &mut scope);
    }
    if let Some(j1) = k1.jitter {
        collect_expr_vars(pre, j1, &mut scope);
    }
    if let Some(j2) = k2.jitter {
        collect_expr_vars(pre, j2, &mut scope);
    }
    collect_expr_vars(pre, obs_sd, &mut scope);
    scope.push(obs_var);
    if let Some(elim_var) = eliminated_var {
        scope.retain(|&v| v != elim_var);
    }
    scope.sort_unstable();
    scope.dedup();

    post.factors.push(Factor {
        id: next_factor_id,
        plates: Vec::new(),
        kind: FactorKind::Potential {
            expr: marg_expr,
            scope,
            role: PotentialRole::Raw,
        },
        modifier: None,
        span,
    });

    let witness = KroneckerGpWitness {
        eliminated_var,
        dim1: k1.dim,
        dim2: k2.dim,
        prior_factor_id,
        obs_factor_id,
        prior_mean,
        kernel1: k1.kernel,
        inputs1: k1.inputs,
        params1: k1.params.clone(),
        jitter1: k1.jitter,
        kernel2: k2.kernel,
        inputs2: k2.inputs,
        params2: k2.params.clone(),
        jitter2: k2.jitter,
        obs_var,
        obs_sd,
        marginal_factor_id: next_factor_id,
        reconstruct_expr,
    };

    let cert = RewriteCertificate::seal(
        RULE_KRONECKER_GP_MARGINAL,
        THEOREM_KRONECKER_GP_MARGINAL,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::KroneckerGp(witness),
    );
    verify_certificate(pre, &post, &cert)?;

    let dim1_name = pre
        .dims
        .iter()
        .find(|d| d.id == k1.dim)
        .map_or_else(|| format!("dim_{}", k1.dim.0), |d| d.name.clone());
    let dim2_name = pre
        .dims
        .iter()
        .find(|d| d.id == k2.dim)
        .map_or_else(|| format!("dim_{}", k2.dim.0), |d| d.name.clone());

    let reconstruct = match (eliminated_var, reconstruct_expr) {
        (Some(elim_var), Some(spec)) => Kernel::new(KernelKind::KroneckerGpConditional {
            dim1: k1.dim,
            dim2: k2.dim,
            eliminated: elim_var,
            spec,
        }),
        _ => Kernel::identity(),
    };

    let short_hash = &cert.digest.to_hex()[..6];
    let target_desc = eliminated_name.as_deref().unwrap_or(obs_var_name.as_str());
    let decision = Decision {
        pass: 4,
        rule: RuleId::new(RULE_KRONECKER_GP_MARGINAL),
        status: DecisionStatus::Fired,
        reason: format!(
            "{target_desc}[{dim1_name}, {dim2_name}], kernels={:?}⊗{:?}, solver=KroneckerEigen O(n1^3+n2^3), cert=Proved@{short_hash}",
            k1.kernel, k2.kernel
        ),
        spans: vec![span],
        predicted_cost: Some(1.0),
    };
    let rewrite = Rewrite {
        post,
        reconstruct,
        rule: RuleId::new(RULE_KRONECKER_GP_MARGINAL),
        evidence: Evidence::Proved {
            theorem: THEOREM_KRONECKER_GP_MARGINAL.to_owned(),
            witness_hash: cert.digest,
        },
        explain: decision,
    };

    Ok(KroneckerGpElimination {
        eliminated_name,
        eliminated_var,
        dim1_name,
        dim1: k1.dim,
        dim2_name,
        dim2: k2.dim,
        prior_factor_id,
        obs_factor_id,
        prior_mean,
        kernel1: k1.kernel,
        inputs1: k1.inputs,
        inputs1_name: k1.inputs_name,
        params1: k1.params,
        jitter1: k1.jitter,
        kernel2: k2.kernel,
        inputs2: k2.inputs,
        inputs2_name: k2.inputs_name,
        params2: k2.params,
        jitter2: k2.jitter,
        obs_var,
        obs_var_name,
        obs_sd,
        marginal_factor_id: next_factor_id,
        reconstruct_expr,
        certificate: cert,
        rewrite,
    })
}

fn static_dim_or_one(d: &Density<Constrained>, dim: DimId) -> usize {
    d.dims
        .iter()
        .find(|entry| entry.id == dim)
        .map_or(1, |entry| match entry.size {
            numenomics_model::Size::Static(n) => n,
            numenomics_model::Size::Dynamic(_) => 1,
        })
}

fn extract_factor_kernel(
    d: &Density<Constrained>,
    op: &LinOp,
    expected_dim: DimId,
    eliminated_var: Option<VarId>,
) -> Result<(FactorKernelSpec, bool, bool), KroneckerGpDeclineReason> {
    let (kernel, inputs, params, jitter) = match op {
        LinOp::Kernel {
            dim,
            kernel,
            inputs,
            params,
        } if *dim == expected_dim => (*kernel, *inputs, params.clone(), None),
        LinOp::Sum(terms) if terms.len() == 2 => match (&terms[0], &terms[1]) {
            (
                LinOp::Kernel {
                    dim,
                    kernel,
                    inputs,
                    params,
                },
                LinOp::Diag { dim: d_dim, diag },
            )
            | (
                LinOp::Diag { dim: d_dim, diag },
                LinOp::Kernel {
                    dim,
                    kernel,
                    inputs,
                    params,
                },
            ) if *dim == expected_dim && *d_dim == expected_dim => {
                (*kernel, *inputs, params.clone(), Some(*diag))
            }
            _ => return Err(KroneckerGpDeclineReason::NonSeparableKernel),
        },
        _ => return Err(KroneckerGpDeclineReason::NonSeparableKernel),
    };

    if map_gp_kernel_to_cert(kernel).is_none() {
        return Err(KroneckerGpDeclineReason::UnsupportedKernelFamily { kernel });
    }
    if params.len() != kernel.param_count() {
        return Err(KroneckerGpDeclineReason::NonPositiveHyperparameter);
    }

    let (inputs_name, is_1d) = extract_data_inputs_info(d, inputs, expected_dim)
        .ok_or(KroneckerGpDeclineReason::NonDataStageInputs)?;
    if kernel == GpKernel::Periodic && !is_1d {
        return Err(KroneckerGpDeclineReason::Non1DPeriodicInputs);
    }

    let param_positive = |p: ExprId| -> bool {
        !expr_has_any_plate_index(d, p)
            && is_positive_expr(d, p)
            && !eliminated_var.is_some_and(|e| expr_uses_var(d, p, e))
    };
    let mut hyperparams_positive = true;
    let mut period_positive = kernel != GpKernel::Periodic;
    for (idx, &p) in params.iter().enumerate() {
        if !is_bindable_kron_scalar(d, p) {
            return Err(KroneckerGpDeclineReason::NonBindableExpression);
        }
        if kernel == GpKernel::Periodic && idx == 2 {
            period_positive = param_positive(p);
        } else if !param_positive(p) {
            hyperparams_positive = false;
        }
    }
    if let Some(j) = jitter
        && !is_positive_scalar_data_jitter(d, j)
    {
        return Err(KroneckerGpDeclineReason::InvalidJitter);
    }

    Ok((
        FactorKernelSpec {
            dim: expected_dim,
            kernel,
            inputs,
            inputs_name,
            params,
            jitter,
        },
        hyperparams_positive,
        period_positive,
    ))
}

fn match_direct_kron_plus_noise<'a>(
    d: &Density<Constrained>,
    kron_term: &'a LinOp,
    noise_term: &LinOp,
    dim1: DimId,
    dim2: DimId,
) -> Option<(&'a LinOp, ExprId)> {
    if !matches!(kron_term, LinOp::Kron(_, _)) {
        return None;
    }
    let LinOp::Kron(n1, n2) = noise_term else {
        return None;
    };
    let (LinOp::Diag { dim: d1, diag: s2 }, LinOp::Diag { dim: d2, diag: one }) =
        (n1.as_ref(), n2.as_ref())
    else {
        return None;
    };
    if *d1 != dim1 || *d2 != dim2 || !is_const_real(d, *one, 1.0) {
        return None;
    }
    let sigma = extract_squared_base(d, *s2)?;
    Some((kron_term, sigma))
}

fn extract_squared_base(d: &Density<Constrained>, e: ExprId) -> Option<ExprId> {
    match &d.exprs.get(e)?.kind {
        ExprKind::Map {
            op: MapOp::Square,
            args,
        } if args.len() == 1 => Some(args[0]),
        ExprKind::Map {
            op: MapOp::Mul,
            args,
        } if args.len() == 2 && expr_structurally_eq(d, args[0], args[1]) => Some(args[0]),
        _ => None,
    }
}

fn expr_structurally_eq(d: &Density<Constrained>, a: ExprId, b: ExprId) -> bool {
    if a == b {
        return true;
    }
    match (
        d.exprs.get(a).map(|n| &n.kind),
        d.exprs.get(b).map(|n| &n.kind),
    ) {
        (
            Some(ExprKind::Atom { atom: a1, dims: d1 }),
            Some(ExprKind::Atom { atom: a2, dims: d2 }),
        ) => a1 == a2 && d1 == d2,
        (Some(ExprKind::Map { op: o1, args: a1 }), Some(ExprKind::Map { op: o2, args: a2 })) => {
            o1 == o2
                && a1.len() == a2.len()
                && a1
                    .iter()
                    .zip(a2.iter())
                    .all(|(&x, &y)| expr_structurally_eq(d, x, y))
        }
        _ => false,
    }
}

fn is_const_real(d: &Density<Constrained>, e: ExprId, expected: f64) -> bool {
    matches!(
        d.exprs.get(e).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        }) if dims.is_empty() && v.to_bits() == expected.to_bits()
    )
}

fn find_latent_mv_normal_prior(
    d: &Density<Constrained>,
    var: VarId,
) -> Option<(&Factor, ExprId, ExprId)> {
    for f in &d.factors {
        if !f.plates.is_empty() || f.modifier.is_some() {
            continue;
        }
        if let FactorKind::Dist {
            family: DistFamily::MvNormal,
            value,
            args,
            role: FactorRole::Latent,
        } = &f.kind
            && args.len() == 2
            && extract_var_ref(d, *value) == Some(var)
        {
            return Some((f, args[0], args[1]));
        }
    }
    None
}

fn find_2d_plate_normal_obs(
    d: &Density<Constrained>,
    latent_var: VarId,
    dim1: DimId,
    dim2: DimId,
) -> Option<(&Factor, VarId, String, ExprId)> {
    for f in &d.factors {
        if f.modifier.is_some()
            || (f.plates.as_slice() != [dim1, dim2] && f.plates.as_slice() != [dim2, dim1])
        {
            continue;
        }
        if let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } = &f.kind
            && args.len() == 2
            && is_2d_plate_gather(d, args[0], latent_var, dim1, dim2)
            && let Some(obs_var) = extract_2d_plate_gather_var(d, *value, dim1, dim2)
            && let Some(obs_decl) = d.data_vars.iter().find(|v| v.id == obs_var)
            && obs_decl.ty.dtype == Dtype::Real
            && matches!(obs_decl.ty.stage, Stage::Static | Stage::Data)
            && obs_decl.ty.dims.as_slice() == [dim1, dim2]
        {
            return Some((f, obs_var, obs_decl.name.clone(), args[1]));
        }
    }
    None
}

fn extract_var_ref(d: &Density<Constrained>, e: ExprId) -> Option<VarId> {
    match d.exprs.get(e).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        }) if dims.is_empty() => Some(*vid),
        _ => None,
    }
}

fn is_2d_plate_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    dim1: DimId,
    dim2: DimId,
) -> bool {
    extract_2d_plate_gather_var(d, expr, dim1, dim2) == Some(var)
}

fn extract_2d_plate_gather_var(
    d: &Density<Constrained>,
    expr: ExprId,
    dim1: DimId,
    dim2: DimId,
) -> Option<VarId> {
    let ExprKind::Gather {
        source: inner,
        dim: d2,
        axis: 0,
        index: i2,
    } = &d.exprs.get(expr)?.kind
    else {
        return None;
    };
    if *d2 != dim2
        || !matches!(
            d.exprs.get(*i2).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == dim2
        )
    {
        return None;
    }
    let ExprKind::Gather {
        source: outer,
        dim: d1,
        axis: 0,
        index: i1,
    } = &d.exprs.get(*inner)?.kind
    else {
        return None;
    };
    if *d1 != dim1
        || !matches!(
            d.exprs.get(*i1).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == dim1
        )
    {
        return None;
    }
    extract_var_ref(d, *outer)
}

fn resolve_det_expr(d: &Density<Constrained>, mut e: ExprId) -> ExprId {
    for _ in 0..32 {
        if let Some(vid) = extract_var_ref(d, e)
            && let Some(det) = d.deterministic_vars.iter().find(|v| v.id == vid)
            && let Some(init) = det.init
        {
            e = init;
            continue;
        }
        break;
    }
    e
}

fn extract_data_inputs_info(
    d: &Density<Constrained>,
    expr: ExprId,
    dim: DimId,
) -> Option<(String, bool)> {
    let cur = resolve_det_expr(d, expr);
    let vid = extract_var_ref(d, cur)?;
    let dv = d.data_vars.iter().find(|v| v.id == vid)?;
    if dv.ty.dtype != Dtype::Real || !matches!(dv.ty.stage, Stage::Static | Stage::Data) {
        return None;
    }
    match dv.ty.dims.as_slice() {
        [d0] if *d0 == dim => Some((dv.name.clone(), true)),
        [d0, _] if *d0 == dim => Some((dv.name.clone(), false)),
        _ => None,
    }
}

fn is_positive_scalar_data_jitter(d: &Density<Constrained>, expr: ExprId) -> bool {
    let cur = resolve_det_expr(d, expr);
    match d.exprs.get(cur).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        }) => dims.is_empty() && *v > 0.0 && v.is_finite(),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        }) => dims.is_empty() && *v > 0,
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        }) if dims.is_empty() => d.data_vars.iter().any(|v| {
            v.id == *vid
                && v.ty.dtype == Dtype::Real
                && v.ty.dims.is_empty()
                && matches!(v.ty.stage, Stage::Static | Stage::Data)
                && matches!(v.ty.support, Support::Lower(_))
        }),
        _ => false,
    }
}

fn is_non_separable_2d_input_kernel(d: &Density<Constrained>, op: &LinOp) -> bool {
    match op {
        LinOp::Kernel {
            kernel:
                GpKernel::Matern32
                | GpKernel::Matern52
                | GpKernel::OrnsteinUhlenbeck
                | GpKernel::Periodic,
            inputs,
            ..
        } => {
            if let Some(vid) = extract_var_ref(d, resolve_det_expr(d, *inputs))
                && let Some(dv) = d.data_vars.iter().find(|v| v.id == vid)
            {
                return dv.ty.dims.len() == 2;
            }
            false
        }
        LinOp::Sum(terms) => terms.iter().any(|t| is_non_separable_2d_input_kernel(d, t)),
        _ => false,
    }
}

fn expr_has_any_plate_index(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::PlateIndex(_),
            ..
        } => true,
        ExprKind::Atom { .. } => false,
        ExprKind::Map { args, .. } => args.iter().any(|&a| expr_has_any_plate_index(d, a)),
        ExprKind::Call { kernel, args } => {
            args.iter().any(|&a| expr_has_any_plate_index(d, a))
                || numenomics_model::parse_user_ode_kernel(&kernel.0)
                    .and_then(|(_, ode_id)| d.user_ode(ode_id))
                    .is_some_and(|ode| expr_has_any_plate_index(d, ode.rhs))
                || numenomics_model::parse_user_algebra_kernel(&kernel.0)
                    .and_then(|alg_id| d.user_algebra(alg_id))
                    .is_some_and(|alg| expr_has_any_plate_index(d, alg.residual))
        }
        ExprKind::Reduce { arg, .. } => expr_has_any_plate_index(d, *arg),
        ExprKind::Gather { source, index, .. } => {
            expr_has_any_plate_index(d, *source) || expr_has_any_plate_index(d, *index)
        }
        ExprKind::Contract { inputs, .. } => {
            inputs.iter().any(|&(e, _)| expr_has_any_plate_index(d, e))
        }
        ExprKind::Scan { init, body, .. } => {
            expr_has_any_plate_index(d, *init) || expr_has_any_plate_index(d, *body)
        }
        ExprKind::LinOp(lo) => {
            let mut ch = Vec::new();
            lo.collect_exprs(&mut ch);
            ch.into_iter().any(|e| expr_has_any_plate_index(d, e))
        }
    }
}

/// Post-Pass-5 compile-time invariant check: returns `true` iff every expression referenced by
/// `kgp` remains directly bindable in `final_density` (`ReducedPosterior::bind` will succeed).
#[must_use]
pub(crate) fn kronecker_gp_bindable_in_density(
    final_density: &Density<Constrained>,
    kgp: &KroneckerGpElimination,
) -> bool {
    is_bindable_kron_mean(final_density, kgp.prior_mean, kgp.dim1, kgp.dim2)
        && is_bindable_kron_scalar(final_density, kgp.obs_sd)
        && kgp
            .params1
            .iter()
            .chain(&kgp.params2)
            .all(|&p| is_bindable_kron_scalar(final_density, p))
}

fn is_bindable_kron_scalar(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        }) => dims.is_empty() && v.is_finite(),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(_)),
            dims,
        }) => dims.is_empty(),
        Some(ExprKind::Map {
            op: MapOp::Neg,
            args,
        }) if args.len() == 1 => is_const_kron_num(d, args[0]),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        }) if dims.is_empty() => {
            d.state_vars.iter().any(|v| {
                v.id == *vid
                    && v.kind == VarKind::Param
                    && v.ty.dtype == Dtype::Real
                    && v.ty.dims.is_empty()
            }) || d.data_vars.iter().any(|v| {
                v.id == *vid
                    && matches!(v.ty.dtype, Dtype::Real | Dtype::Int)
                    && v.ty.dims.is_empty()
            })
        }
        _ => false,
    }
}

fn is_const_kron_num(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        }) => dims.is_empty() && v.is_finite(),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(_)),
            dims,
        }) => dims.is_empty(),
        Some(ExprKind::Map {
            op: MapOp::Neg,
            args,
        }) if args.len() == 1 => is_const_kron_num(d, args[0]),
        _ => false,
    }
}

fn is_bindable_kron_mean(d: &Density<Constrained>, expr: ExprId, dim1: DimId, dim2: DimId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => v.is_finite(),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(_)),
            ..
        }) => true,
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            dims,
        }) if dims.is_empty() => {
            d.state_vars.iter().any(|v| {
                v.id == *vid
                    && v.kind == VarKind::Param
                    && v.ty.dtype == Dtype::Real
                    && (v.ty.dims.is_empty() || v.ty.dims.as_slice() == [dim1, dim2])
            }) || d.data_vars.iter().any(|v| {
                v.id == *vid
                    && v.ty.dtype == Dtype::Real
                    && (v.ty.dims.is_empty() || v.ty.dims.as_slice() == [dim1, dim2])
            })
        }
        _ => false,
    }
}

/// Collects all variable IDs referenced by a [`KroneckerGpElimination`] (so Pass 5 preserves them).
pub(crate) fn collect_kronecker_gp_referenced_vars(
    d: &Density<Constrained>,
    elim: &KroneckerGpElimination,
    out: &mut Vec<VarId>,
) {
    collect_expr_vars(d, elim.prior_mean, out);
    for &p in elim.params1.iter().chain(&elim.params2) {
        collect_expr_vars(d, p, out);
    }
    collect_expr_vars(d, elim.obs_sd, out);
}
