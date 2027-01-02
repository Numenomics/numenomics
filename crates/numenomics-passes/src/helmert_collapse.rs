//! Pass 5 Helmert Intercept-Mean Collapse (`mu + u[g] = mu_eff + (H v)[g]`).
//!
//! Matches `NumenomicsPPL.V010StructuralPasses` Section 3.1 (`pudding@8c71b251`) 1-for-1:
//! - `helmertAug_transpose_mul_self` & `helmert_isoGaussian_factorization`:
//!   `u ~ N(0, sigma^2 I_{G+1})` decomposes orthogonally via the augmented Helmert matrix into
//!   independent `m ~ N(0, sigma^2 / (G + 1))` and `v ~ N(0, sigma^2 I_G)` (`u_zs = H v` via
//!   `BijectorKind::ZeroSum`).
//! - `helmert_interceptMean_marginal` & `helmert_interceptMean_collapse_fiberwise`:
//!   collapsing `m` into `mu_eff = mu + m ~ N(mu_0, tau_0^2 + sigma^2 / (G + 1))` eliminates
//!   the intercept–group-mean ridge while preserving exact joint posterior via fiberwise Gaussian
//!   conditional redraw `m | mu_eff ~ N(w (mu_eff - mu_0), v_post)`.

#![forbid(unsafe_code)]

use crate::logquad::{expr_uses_var, is_positive_expr, support_bounds_use_var};
use numenomics_cert::{
    CertError, CertWitness, HelmertCollapseWitness, RULE_HELMERT_COLLAPSE, RewriteCertificate,
    THEOREM_HELMERT_COLLAPSE, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, DistModifier, Dtype,
    Evidence, ExprId, ExprKind, ExprStore, Factor, FactorId, FactorKind, FactorRole,
    HELMERT_COLLAPSED_PRIOR_KERNEL, Kernel, KernelId, KernelKind, Literal, MapOp, PotentialRole,
    Rewrite, RuleId, Size, Support, VarDecl, VarId, VarKind,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Explicit soundness reason why a Helmert intercept-mean collapse candidate was declined.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HelmertCollapseDeclineReason {
    /// Intercept `mu` does not have an unmodified Gaussian prior `mu ~ normal(mu_0, tau_0)`.
    NonGaussianInterceptPrior {
        /// Prior family found on `mu` (if any).
        family: Option<DistFamily>,
    },
    /// Group vector `u` does not have an unmodified zero-mean Gaussian prior `u[g] ~ normal(0, sigma)`.
    NonGaussianOrNonZeroMeanGroupPrior,
    /// Group dimension has static size `< 2` (`K = G + 1` requires `G >= 1`).
    GroupDimTooSmall {
        /// Static dimension size.
        size: usize,
    },
    /// `mu` or `u` is used outside combined `mu + u[...]` expressions.
    StandaloneVariableUse,
    /// `mu` or `u` appears in another variable's support bounds.
    SupportBoundDependency,
    /// Prior scales `tau_0` or `sigma` could not be proved strictly positive or plate-free.
    UnprovedPositiveScale,
}

impl fmt::Display for HelmertCollapseDeclineReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonGaussianInterceptPrior { family: Some(fam) } => {
                write!(
                    f,
                    "intercept prior is `{}` (Helmert collapse requires Gaussian prior on mu)",
                    fam.as_str()
                )
            }
            Self::NonGaussianInterceptPrior { family: None } => {
                write!(f, "intercept lacks an unmodified Gaussian prior")
            }
            Self::NonGaussianOrNonZeroMeanGroupPrior => {
                write!(f, "group vector lacks an unmodified normal(0, sigma) prior")
            }
            Self::GroupDimTooSmall { size } => {
                write!(f, "group dimension size {size} < 2")
            }
            Self::StandaloneVariableUse => {
                write!(f, "mu or u appears outside combined `mu + u[...]` sums")
            }
            Self::SupportBoundDependency => {
                write!(f, "mu or u is referenced in support bounds")
            }
            Self::UnprovedPositiveScale => {
                write!(
                    f,
                    "tau_0 or sigma is not algebraically positive and plate-free"
                )
            }
        }
    }
}

/// Certified Pass 5 Helmert intercept-mean collapse rewrite.
#[derive(Debug, Clone)]
pub struct HelmertCollapseRewrite {
    /// Original global intercept name (`mu`).
    pub intercept_name: String,
    /// Original global intercept variable ID.
    pub intercept_var: VarId,
    /// Original group vector name (`u`).
    pub group_name: String,
    /// Original group vector variable ID.
    pub group_var: VarId,
    /// Group plate dimension name.
    pub plate_dim_name: String,
    /// Group plate dimension ID (`K = G + 1 >= 2`).
    pub plate_dim: DimId,
    /// Fresh effective intercept name (`mu_eff`).
    pub mu_eff_name: String,
    /// Fresh effective intercept variable ID.
    pub mu_eff_var: VarId,
    /// Fresh zero-sum Helmert variable name (`u_zs`).
    pub u_zs_name: String,
    /// Fresh zero-sum Helmert variable ID (`Support::ZeroSum(plate_dim)`).
    pub u_zs_var: VarId,
    /// Original intercept prior factor ID.
    pub intercept_prior_factor: FactorId,
    /// Original group prior factor ID.
    pub group_prior_factor: FactorId,
    /// Intercept prior mean expression `mu_0`.
    pub mu_0: ExprId,
    /// Intercept prior scale expression `tau_0`.
    pub tau_0: ExprId,
    /// Group prior scale expression `sigma`.
    pub sigma: ExprId,
    /// Fresh collapsed joint prior potential factor ID in `post.factors`.
    pub collapsed_prior_factor: FactorId,
    /// If `true`, `u_zs` is non-centered (`u_zs_scaled = sigma * u_zs`, `u_zs ~ N_G(0, I)`),
    /// eliminating Neal's funnel when `sigma` is a random hierarchical scale parameter.
    pub non_centered_zs: bool,
    /// Verified rewrite certificate (`NumenomicsPPL.helmert_interceptMean_collapse_fiberwise`).
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Exact Gaussian conditional redraw moments `(mean_m, sd_m)` for `m | mu_eff` matching
/// Shared zero-overhead production admission gate for Pass 5 Helmert intercept-mean collapse
/// (`NumenomicsPlan.DiffRef.checkHelmertCollapse`, `pudding@8c71b251`).
///
/// Called directly by [`helmert_collapse_one_with_data_and_centering`] and the offline
/// Lean↔Rust differential checker (`check-structural`), requiring `n_groups >= 2`.
#[inline]
#[must_use]
pub const fn check_helmert_collapse_production_gate(
    input: &numenomics_cert::HelmertCollapseInput,
) -> numenomics_cert::HelmertCollapseVerdict {
    let admitted = input.n_groups >= 2
        && input.gaussian_intercept_prior
        && input.gaussian_group_prior
        && input.additive_with_intercept
        && input.isolated_from_other_factors
        && !input.support_bounds_ref_group;
    let reduced_dim = if admitted {
        input.n_groups - 1
    } else {
        input.n_groups
    };
    numenomics_cert::HelmertCollapseVerdict {
        admitted,
        reduced_dim,
    }
}

/// `NumenomicsPPL.helmert_interceptMean_collapse_fiberwise` (`pudding@8c71b251`):
/// - `v_mu = tau_0^2`, `v_m = sigma^2 / K` (`K = G + 1 >= 2`)
/// - `w = v_m / (v_mu + v_m)`
/// - `mean_m = w * (mu_eff - mu_0)`
/// - `sd_m = sqrt(v_mu * v_m / (v_mu + v_m))`
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn helmert_conditional_redraw_moments(
    mu_eff: f64,
    mu_0: f64,
    tau_0: f64,
    sigma: f64,
    k: usize,
) -> (f64, f64) {
    let v_mu = tau_0 * tau_0;
    let v_m = (sigma * sigma) / (k as f64);
    let v_tot = v_mu + v_m;
    let w = v_m / v_tot;
    let mean_m = w * (mu_eff - mu_0);
    let v_post = (v_mu * v_m) / v_tot;
    (mean_m, v_post.sqrt())
}

/// Attempts Pass 5 Helmert intercept-mean collapse on one `(mu, u)` pair in `pre`.
///
/// Emits a [`RewriteCertificate`] and immediately replays it through [`verify_certificate`].
/// When `data` is supplied (`compile_plan_with_data`), uses empirical group Fisher information
/// to choose centered (`non_centered_zs = false`) vs non-centered (`non_centered_zs = true`)
/// zero-sum coordinates; otherwise non-centers `u_zs` whenever `sigma` depends on a `Param`
/// so sparse hierarchical models never suffer Neal's funnel regressions.
///
/// # Errors
/// Returns [`CertError`] only if an emitted certificate fails trusted replay verification.
pub fn helmert_collapse_one_with_reserved(
    pre: &Density<Constrained>,
    already_done: &[VarId],
    reserved_names: &[&str],
    decisions_out: &mut Vec<Decision>,
) -> Result<Option<HelmertCollapseRewrite>, CertError> {
    helmert_collapse_one_with_options(pre, already_done, reserved_names, None, decisions_out)
}

/// Data-informed variant of [`helmert_collapse_one_with_reserved`] used by
/// [`crate::compile_plan_with_data`].
///
/// # Errors
/// Returns [`CertError`] only if an emitted certificate fails trusted replay verification.
pub fn helmert_collapse_one_with_options(
    pre: &Density<Constrained>,
    already_done: &[VarId],
    reserved_names: &[&str],
    data: Option<&crate::runtime::BoundData>,
    decisions_out: &mut Vec<Decision>,
) -> Result<Option<HelmertCollapseRewrite>, CertError> {
    helmert_collapse_one_with_data_and_centering(
        pre,
        already_done,
        reserved_names,
        data,
        true,
        decisions_out,
    )
}

/// Like [`helmert_collapse_one_with_options`], separating `data` (used to enforce `n_groups >= 2`
/// via [`check_helmert_collapse_production_gate`]) from `use_data_for_centering` (whether to
/// estimate empirical Fisher centering when `PartialCenter` is enabled).
///
/// # Errors
/// Returns [`CertError`] only if an emitted certificate fails trusted replay verification.
#[allow(clippy::too_many_lines)]
pub fn helmert_collapse_one_with_data_and_centering(
    pre: &Density<Constrained>,
    already_done: &[VarId],
    reserved_names: &[&str],
    data: Option<&crate::runtime::BoundData>,
    use_data_for_centering: bool,
    decisions_out: &mut Vec<Decision>,
) -> Result<Option<HelmertCollapseRewrite>, CertError> {
    // Scan candidate group vectors `u: real[D]` with `u[g] ~ normal(0, sigma)`.
    for u_decl in &pre.state_vars {
        if already_done.contains(&u_decl.id) {
            continue;
        }
        if u_decl.kind != VarKind::Param
            || u_decl.ty.dtype != Dtype::Real
            || u_decl.ty.support != Support::Real
            || u_decl.ty.dims.len() != 1
        {
            continue;
        }
        let plate_dim = u_decl.ty.dims[0];
        let Some((u_prior, sigma)) = find_zero_mean_group_normal_prior(pre, u_decl.id, plate_dim)
        else {
            continue;
        };

        // Resolve known group count from static dimension size or bound data (`n_groups >= 2`,
        // matching `NumenomicsPlan.DiffRef.checkHelmertCollapse` in `pudding@8c71b251`).
        let known_n_groups = pre
            .dims
            .iter()
            .find(|d| d.id == plate_dim)
            .and_then(|dim| match &dim.size {
                Size::Static(k) => Some(*k),
                Size::Dynamic(name) => data.and_then(|bound| {
                    bound
                        .dim_sizes
                        .get(name)
                        .or_else(|| bound.dim_sizes.get(&dim.name))
                        .copied()
                }),
            });
        let n_groups = known_n_groups.unwrap_or(2);
        if let Some(k) = known_n_groups
            && !check_helmert_collapse_production_gate(&numenomics_cert::HelmertCollapseInput {
                n_groups: k,
                gaussian_intercept_prior: true,
                gaussian_group_prior: true,
                additive_with_intercept: true,
                isolated_from_other_factors: true,
                support_bounds_ref_group: false,
            })
            .admitted
        {
            decisions_out.push(Decision {
                pass: 5,
                rule: RuleId::new(RULE_HELMERT_COLLAPSE),
                status: DecisionStatus::Refused,
                reason: format!(
                    "{}: {}",
                    u_decl.name,
                    HelmertCollapseDeclineReason::GroupDimTooSmall { size: k }
                ),
                spans: vec![u_decl.span],
                predicted_cost: None,
            });
            continue;
        }

        // Find scalar intercept `mu` paired additively with `u` (`mu + u[...]`).
        for mu_decl in &pre.state_vars {
            if mu_decl.id == u_decl.id || already_done.contains(&mu_decl.id) {
                continue;
            }
            if mu_decl.kind != VarKind::Param
                || mu_decl.ty.dtype != Dtype::Real
                || mu_decl.ty.support != Support::Real
                || !mu_decl.ty.dims.is_empty()
            {
                continue;
            }

            // Check if `mu + u[...]` actually occurs in remaining factors/deterministics first
            // so we only emit decline diagnostics for genuinely paired `(mu, u)` candidates.
            let additive_with_intercept = has_combined_sum_use(pre, mu_decl.id, u_decl.id);
            if !additive_with_intercept {
                continue;
            }

            // Verify `mu` has an unmodified Gaussian prior `mu ~ normal(mu_0, tau_0)`.
            let scalar_prior = find_scalar_prior(pre, mu_decl.id);
            let gaussian_intercept_prior = matches!(scalar_prior, ScalarPriorMatch::Gaussian(..));
            let support_bounds_ref_group =
                support_bounds_use_var(pre, mu_decl.id) || support_bounds_use_var(pre, u_decl.id);
            let isolated_from_other_factors = match scalar_prior {
                ScalarPriorMatch::Gaussian(mu_prior_id, _, _) => {
                    all_uses_are_combined_sum(pre, mu_decl.id, u_decl.id, mu_prior_id, u_prior.id)
                }
                ScalarPriorMatch::NonGaussian(_) | ScalarPriorMatch::Missing => false,
            };

            let gate =
                check_helmert_collapse_production_gate(&numenomics_cert::HelmertCollapseInput {
                    n_groups,
                    gaussian_intercept_prior,
                    gaussian_group_prior: true,
                    additive_with_intercept,
                    isolated_from_other_factors,
                    support_bounds_ref_group,
                });
            if !gate.admitted {
                let reason = match scalar_prior {
                    ScalarPriorMatch::NonGaussian(fam) => {
                        HelmertCollapseDeclineReason::NonGaussianInterceptPrior {
                            family: Some(fam),
                        }
                    }
                    ScalarPriorMatch::Missing => {
                        HelmertCollapseDeclineReason::NonGaussianInterceptPrior { family: None }
                    }
                    ScalarPriorMatch::Gaussian(..) if n_groups < 2 => {
                        HelmertCollapseDeclineReason::GroupDimTooSmall { size: n_groups }
                    }
                    ScalarPriorMatch::Gaussian(..) if support_bounds_ref_group => {
                        HelmertCollapseDeclineReason::SupportBoundDependency
                    }
                    ScalarPriorMatch::Gaussian(..) => {
                        HelmertCollapseDeclineReason::StandaloneVariableUse
                    }
                };
                decisions_out.push(Decision {
                    pass: 5,
                    rule: RuleId::new(RULE_HELMERT_COLLAPSE),
                    status: DecisionStatus::Refused,
                    reason: format!("({}, {}): {reason}", mu_decl.name, u_decl.name),
                    spans: vec![mu_decl.span, u_decl.span],
                    predicted_cost: None,
                });
                continue;
            }
            let ScalarPriorMatch::Gaussian(mu_prior_id, mu_0, tau_0) = scalar_prior else {
                unreachable!("gate.admitted guarantees Gaussian intercept prior");
            };

            // Hyperparameters `(mu_0, tau_0, sigma)` must be plate-free, independent of `(mu, u)`,
            // directly bindable by `runtime::resolve_scalar_expr`, and `tau_0, sigma` must be
            // algebraically positive.
            let hyper_ok = ![mu_0, tau_0, sigma].iter().any(|&e| {
                expr_uses_var(pre, e, mu_decl.id)
                    || expr_uses_var(pre, e, u_decl.id)
                    || expr_has_any_plate_index(pre, e)
                    || !is_bindable_scalar_expr(pre, e)
            }) && is_positive_expr(pre, tau_0)
                && is_positive_expr(pre, sigma);
            if !hyper_ok {
                decisions_out.push(Decision {
                    pass: 5,
                    rule: RuleId::new(RULE_HELMERT_COLLAPSE),
                    status: DecisionStatus::Refused,
                    reason: format!(
                        "({}, {}): {}",
                        mu_decl.name,
                        u_decl.name,
                        HelmertCollapseDeclineReason::UnprovedPositiveScale
                    ),
                    spans: vec![mu_decl.span, u_decl.span],
                    predicted_cost: None,
                });
                continue;
            }

            let non_centered_zs = sigma_depends_on_param(pre, sigma)
                && if use_data_for_centering
                    && let Some(bound) = data
                    && let Some(alphas) = crate::non_center::estimate_partial_centering_alphas(
                        pre, u_decl.id, plate_dim, bound,
                    )
                    && !alphas.is_empty()
                {
                    #[allow(clippy::cast_precision_loss)]
                    let mean_alpha = alphas.iter().sum::<f64>() / (alphas.len() as f64);
                    mean_alpha >= 0.5
                } else {
                    true
                };

            let rewrite = build_certified_helmert_collapse(
                pre,
                mu_decl,
                u_decl,
                plate_dim,
                mu_prior_id,
                u_prior.id,
                mu_0,
                tau_0,
                sigma,
                non_centered_zs,
                reserved_names,
            )?;
            return Ok(Some(rewrite));
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_certified_helmert_collapse(
    pre: &Density<Constrained>,
    mu_decl: &VarDecl,
    u_decl: &VarDecl,
    plate_dim: DimId,
    intercept_prior_factor: FactorId,
    group_prior_factor: FactorId,
    mu_0: ExprId,
    tau_0: ExprId,
    sigma: ExprId,
    non_centered_zs: bool,
    reserved_names: &[&str],
) -> Result<HelmertCollapseRewrite, CertError> {
    let max_vid = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .map(|v| v.id.0)
        .max()
        .map_or(0, |m| m + 1);
    let mu_eff_var = VarId(max_vid);
    let u_zs_var = VarId(max_vid + 1);
    let next_factor_id = FactorId(
        pre.factors
            .iter()
            .map(|f| f.id.0)
            .max()
            .map_or(0, |m| m + 1),
    );

    let mu_eff_name = allocate_fresh_name(pre, &format!("{}_eff", mu_decl.name), reserved_names);
    let mut reserved_plus = reserved_names.to_vec();
    reserved_plus.push(mu_eff_name.as_str());
    let u_zs_name = allocate_fresh_name(pre, &format!("{}_zs", u_decl.name), &reserved_plus);

    let mu_eff_decl = VarDecl {
        id: mu_eff_var,
        name: mu_eff_name.clone(),
        kind: VarKind::Param,
        ty: mu_decl.ty.clone(),
        init: None,
        internal: false,
        span: mu_decl.span,
    };
    let mut u_zs_ty = u_decl.ty.clone();
    u_zs_ty.support = Support::ZeroSum(plate_dim);
    let u_zs_decl = VarDecl {
        id: u_zs_var,
        name: u_zs_name.clone(),
        kind: VarKind::Param,
        ty: u_zs_ty,
        init: None,
        internal: false,
        span: u_decl.span,
    };

    let mut post = pre.clone();
    for slot in &mut post.state_vars {
        if slot.id == mu_decl.id {
            *slot = mu_eff_decl.clone();
        } else if slot.id == u_decl.id {
            *slot = u_zs_decl.clone();
        }
    }

    let span = u_decl.span;
    let mu_eff_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(mu_eff_var),
            dims: Vec::new(),
        },
        mu_decl.span,
    );
    let u_zs_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(u_zs_var),
            dims: Vec::new(),
        },
        u_decl.span,
    );

    let scale_opt = non_centered_zs.then_some(sigma);

    let mut memo = BTreeMap::new();
    for dv in &mut post.deterministic_vars {
        if let Some(init) = dv.init {
            dv.init = Some(rewrite_helmert_expr(
                &mut post.exprs,
                pre,
                init,
                mu_decl.id,
                u_decl.id,
                mu_eff_ref,
                u_zs_ref,
                scale_opt,
                &mut memo,
            ));
        }
    }

    post.factors
        .retain(|f| f.id != intercept_prior_factor && f.id != group_prior_factor);
    for f in &mut post.factors {
        rewrite_helmert_factor(
            &mut post.exprs,
            pre,
            f,
            mu_decl.id,
            u_decl.id,
            mu_eff_ref,
            u_zs_ref,
            scale_opt,
            &mut memo,
        );
    }
    // Recompute canonical `Potential.scope` for every surviving `Potential` factor whose
    // expression or pre-rewrite scope touched `mu` or `u`, removing deleted `VarId`s and adding
    // `mu_eff`, `u_zs`, and (when non-centered) `sigma`.
    let mut updated_scopes: Vec<(FactorId, Vec<VarId>)> = Vec::new();
    for f in &post.factors {
        if let FactorKind::Potential { expr, scope, .. } = &f.kind {
            let pre_expr =
                pre.factors
                    .iter()
                    .find(|pf| pf.id == f.id)
                    .and_then(|pf| match &pf.kind {
                        FactorKind::Potential { expr: pe, .. } => Some(*pe),
                        _ => None,
                    });
            let touches_collapsed = pre_expr.is_some_and(|pe| {
                expr_uses_var(pre, pe, mu_decl.id) || expr_uses_var(pre, pe, u_decl.id)
            }) || scope.contains(&mu_decl.id)
                || scope.contains(&u_decl.id);
            if touches_collapsed {
                let mut new_scope = Vec::new();
                crate::logquad::collect_expr_vars(&post, *expr, &mut new_scope);
                new_scope.sort_unstable();
                new_scope.dedup();
                updated_scopes.push((f.id, new_scope));
            }
        }
    }
    for (fid, new_scope) in updated_scopes {
        if let Some(Factor {
            kind: FactorKind::Potential { scope, .. },
            ..
        }) = post.factors.iter_mut().find(|f| f.id == fid)
        {
            *scope = new_scope;
        }
    }

    let mut prior_args = vec![mu_eff_ref, u_zs_ref, mu_0, tau_0, sigma];
    if non_centered_zs {
        let one_e = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            span,
        );
        prior_args.push(one_e);
    }
    let collapsed_prior_expr = post.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(HELMERT_COLLAPSED_PRIOR_KERNEL),
            args: prior_args,
        },
        span,
    );
    let mut scope = vec![mu_eff_var, u_zs_var];
    crate::logquad::collect_expr_vars(pre, mu_0, &mut scope);
    crate::logquad::collect_expr_vars(pre, tau_0, &mut scope);
    crate::logquad::collect_expr_vars(pre, sigma, &mut scope);
    scope.sort_unstable();
    scope.dedup();

    post.factors.push(Factor {
        id: next_factor_id,
        plates: Vec::new(),
        kind: FactorKind::Potential {
            expr: collapsed_prior_expr,
            scope,
            role: PotentialRole::Raw,
        },
        modifier: None,
        span,
    });

    let witness = HelmertCollapseWitness {
        intercept_var: mu_decl.id,
        group_var: u_decl.id,
        plate_dim,
        mu_eff_var,
        u_zs_var,
        intercept_prior_factor,
        group_prior_factor,
        mu_0,
        tau_0,
        sigma,
        collapsed_prior_factor: next_factor_id,
        non_centered_zs,
    };

    let cert = RewriteCertificate::seal(
        RULE_HELMERT_COLLAPSE,
        THEOREM_HELMERT_COLLAPSE,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::HelmertCollapse(witness),
    );
    verify_certificate(pre, &post, &cert)?;

    let plate_dim_name = pre
        .dims
        .iter()
        .find(|d| d.id == plate_dim)
        .map_or_else(|| format!("dim_{}", plate_dim.0), |d| d.name.clone());

    let reconstruct = Kernel::new(KernelKind::HelmertConditional {
        intercept: mu_decl.id,
        group_var: u_decl.id,
        plate_dim,
        mu_eff_var,
        u_zs_var,
    });
    let short_hash = &cert.digest.to_hex()[..6];
    let mode = if non_centered_zs {
        "non-centered u_zs"
    } else {
        "centered u_zs"
    };
    let decision = Decision {
        pass: 5,
        rule: RuleId::new(RULE_HELMERT_COLLAPSE),
        status: DecisionStatus::Fired,
        reason: format!(
            "{} + {}[{plate_dim_name}] -> {mu_eff_name} + {u_zs_name} ({mode}, exact m | {mu_eff_name} redraw), cert=Proved@{short_hash}",
            mu_decl.name, u_decl.name
        ),
        spans: vec![mu_decl.span, u_decl.span],
        predicted_cost: Some(0.0),
    };
    let rewrite = Rewrite {
        post,
        reconstruct,
        rule: RuleId::new(RULE_HELMERT_COLLAPSE),
        evidence: Evidence::Proved {
            theorem: THEOREM_HELMERT_COLLAPSE.to_owned(),
            witness_hash: cert.digest,
        },
        explain: decision,
    };

    Ok(HelmertCollapseRewrite {
        intercept_name: mu_decl.name.clone(),
        intercept_var: mu_decl.id,
        group_name: u_decl.name.clone(),
        group_var: u_decl.id,
        plate_dim_name,
        plate_dim,
        mu_eff_name,
        mu_eff_var,
        u_zs_name,
        u_zs_var,
        intercept_prior_factor,
        group_prior_factor,
        mu_0,
        tau_0,
        sigma,
        collapsed_prior_factor: next_factor_id,
        non_centered_zs,
        certificate: cert,
        rewrite,
    })
}

fn sigma_depends_on_param(d: &Density<Constrained>, sigma: ExprId) -> bool {
    d.state_vars
        .iter()
        .any(|v| v.kind == VarKind::Param && expr_uses_var(d, sigma, v.id))
}

enum ScalarPriorMatch {
    Gaussian(FactorId, ExprId, ExprId),
    NonGaussian(DistFamily),
    Missing,
}

fn find_scalar_prior(d: &Density<Constrained>, var: VarId) -> ScalarPriorMatch {
    let mut found: Option<&Factor> = None;
    for f in &d.factors {
        if let FactorKind::Dist {
            value,
            role: FactorRole::Latent,
            ..
        } = &f.kind
            && is_ref(d, *value, var)
        {
            if found.is_some() {
                return ScalarPriorMatch::Missing;
            }
            found = Some(f);
        }
    }
    let Some(f) = found else {
        return ScalarPriorMatch::Missing;
    };
    if !f.plates.is_empty() || f.modifier.is_some() {
        return ScalarPriorMatch::Missing;
    }
    match &f.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            args,
            ..
        } if args.len() == 2 => ScalarPriorMatch::Gaussian(f.id, args[0], args[1]),
        FactorKind::Dist { family, .. } => ScalarPriorMatch::NonGaussian(*family),
        _ => ScalarPriorMatch::Missing,
    }
}

fn find_zero_mean_group_normal_prior(
    d: &Density<Constrained>,
    var: VarId,
    plate_dim: DimId,
) -> Option<(&Factor, ExprId)> {
    for f in &d.factors {
        if f.plates.as_slice() != [plate_dim] || f.modifier.is_some() {
            continue;
        }
        if let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } = &f.kind
            && args.len() == 2
            && is_zero_const(d, args[0])
            && is_plate_gather(d, *value, var, plate_dim)
        {
            return Some((f, args[1]));
        }
    }
    None
}

fn is_ref(d: &Density<Constrained>, e: ExprId, var: VarId) -> bool {
    matches!(
        d.exprs.get(e).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(v),
            dims,
        }) if *v == var && dims.is_empty()
    )
}

fn is_zero_const(d: &Density<Constrained>, e: ExprId) -> bool {
    matches!(
        d.exprs.get(e).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        }) if dims.is_empty() && *v == 0.0
    ) || matches!(
        d.exprs.get(e).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(0)),
            dims,
        }) if dims.is_empty()
    )
}

fn is_plate_gather(d: &Density<Constrained>, expr: ExprId, var: VarId, dim: DimId) -> bool {
    let Some(ExprKind::Gather {
        source,
        dim: gdim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    *gdim == dim
        && is_ref(d, *source, var)
        && matches!(
            d.exprs.get(*index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == dim
        )
}

#[allow(clippy::option_option)]
fn is_u_use(d: &Density<Constrained>, e: ExprId, u: VarId) -> Option<Option<(DimId, ExprId)>> {
    if is_ref(d, e, u) {
        return Some(None);
    }
    if let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    }) = d.exprs.get(e).map(|n| &n.kind)
        && is_ref(d, *source, u)
    {
        return Some(Some((*dim, *index)));
    }
    None
}

fn is_combined_sum_node(d: &Density<Constrained>, e: ExprId, mu: VarId, u: VarId) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Add,
        args,
    }) = d.exprs.get(e).map(|n| &n.kind)
    else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    (is_ref(d, args[0], mu) && is_u_use(d, args[1], u).is_some())
        || (is_ref(d, args[1], mu) && is_u_use(d, args[0], u).is_some())
}

fn has_combined_sum_use(d: &Density<Constrained>, mu: VarId, u: VarId) -> bool {
    for idx in 0..d.exprs.nodes().len() {
        #[allow(clippy::cast_possible_truncation)]
        if is_combined_sum_node(d, ExprId(idx as u32), mu, u) {
            return true;
        }
    }
    false
}

fn expr_uses_only_combined_sum(d: &Density<Constrained>, e: ExprId, mu: VarId, u: VarId) -> bool {
    if is_combined_sum_node(d, e, mu, u) {
        // Still check any index expression inside `u[idx]` doesn't reference `mu` or `u`.
        if let Some(ExprKind::Map { args, .. }) = d.exprs.get(e).map(|n| &n.kind) {
            for &a in args {
                if let Some(Some((_, idx))) = is_u_use(d, a, u)
                    && !expr_uses_only_combined_sum(d, idx, mu, u)
                {
                    return false;
                }
            }
        }
        return true;
    }
    if is_ref(d, e, mu) || is_ref(d, e, u) {
        return false;
    }
    let Some(node) = d.exprs.get(e) else {
        return true;
    };
    match &node.kind {
        ExprKind::Atom { .. } => true,
        ExprKind::Map { args, .. } => args
            .iter()
            .all(|&a| expr_uses_only_combined_sum(d, a, mu, u)),
        ExprKind::Call { kernel, args } => {
            // `HelmertCollapse` preserves `user_odes` verbatim without rewriting `ode.rhs`, so
            // any reference to `mu` or `u` inside a called user ODE RHS would leave a dangling
            // variable reference (or leak standalone `mu`/`u`).
            if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                && let Some(ode) = d.user_ode(ode_id)
                && (expr_uses_var(d, ode.rhs, mu) || expr_uses_var(d, ode.rhs, u))
            {
                return false;
            }
            if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                && let Some(alg) = d.user_algebra(alg_id)
                && (expr_uses_var(d, alg.residual, mu) || expr_uses_var(d, alg.residual, u))
            {
                return false;
            }
            args.iter()
                .all(|&a| expr_uses_only_combined_sum(d, a, mu, u))
        }
        ExprKind::Reduce { arg, .. } => expr_uses_only_combined_sum(d, *arg, mu, u),
        ExprKind::Gather { source, index, .. } => {
            expr_uses_only_combined_sum(d, *source, mu, u)
                && expr_uses_only_combined_sum(d, *index, mu, u)
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .all(|&(inp, _)| expr_uses_only_combined_sum(d, inp, mu, u)),
        ExprKind::Scan { init, body, .. } => {
            expr_uses_only_combined_sum(d, *init, mu, u)
                && expr_uses_only_combined_sum(d, *body, mu, u)
        }
        ExprKind::LinOp(lo) => {
            // `rewrite_helmert_expr` leaves `LinOp` intact, so decline cleanly whenever any
            // subexpression inside a `LinOp` references `mu` or `u`.
            let mut ch = Vec::new();
            lo.collect_exprs(&mut ch);
            !ch.into_iter()
                .any(|c| expr_uses_var(d, c, mu) || expr_uses_var(d, c, u))
        }
    }
}

/// Returns `true` iff `expr` can be bound directly by `runtime::priors::resolve_scalar_expr`
/// (constant real/int, negated constant, or direct `Atom::Ref` to a scalar `Real` state or data
/// variable). Compound expressions such as `2.0 * m0` cleanly decline instead of failing at bind.
fn is_bindable_scalar_expr(d: &Density<Constrained>, expr: ExprId) -> bool {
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
        }) if args.len() == 1 => is_const_scalar_num(d, args[0]),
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

fn is_const_scalar_num(d: &Density<Constrained>, expr: ExprId) -> bool {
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
        }) if args.len() == 1 => is_const_scalar_num(d, args[0]),
        _ => false,
    }
}

fn all_uses_are_combined_sum(
    d: &Density<Constrained>,
    mu: VarId,
    u: VarId,
    mu_prior_id: FactorId,
    u_prior_id: FactorId,
) -> bool {
    for ode in &d.user_odes {
        if expr_uses_var(d, ode.rhs, mu) || expr_uses_var(d, ode.rhs, u) {
            return false;
        }
    }
    for alg in &d.user_algebras {
        if expr_uses_var(d, alg.residual, mu) || expr_uses_var(d, alg.residual, u) {
            return false;
        }
    }
    for dv in &d.deterministic_vars {
        if let Some(init) = dv.init
            && !expr_uses_only_combined_sum(d, init, mu, u)
        {
            return false;
        }
    }
    let mut saw_combined = false;
    for f in &d.factors {
        if f.id == mu_prior_id || f.id == u_prior_id {
            continue;
        }
        let mut check = |e: ExprId| {
            if expr_uses_var(d, e, mu) || expr_uses_var(d, e, u) {
                saw_combined = true;
            }
            expr_uses_only_combined_sum(d, e, mu, u)
        };
        let ok = match &f.kind {
            FactorKind::Dist { value, args, .. } => check(*value) && args.iter().all(|&a| check(a)),
            FactorKind::Potential { expr, role, .. } => {
                let role_leaks = match role {
                    PotentialRole::FlatPrior { target } | PotentialRole::Prior { target, .. } => {
                        *target == mu || *target == u
                    }
                    PotentialRole::Observed { is_missing, value } => {
                        is_missing
                            .is_some_and(|m| expr_uses_var(d, m, mu) || expr_uses_var(d, m, u))
                            || value
                                .is_some_and(|v| expr_uses_var(d, v, mu) || expr_uses_var(d, v, u))
                    }
                    PotentialRole::Raw => false,
                };
                !role_leaks && check(*expr)
            }
            _ => !expr_uses_var_in_factor(d, f, mu) && !expr_uses_var_in_factor(d, f, u),
        };
        if !ok {
            return false;
        }
        if let Some(m) = &f.modifier
            && !modifier_uses_only_combined_sum(d, m, mu, u, &mut saw_combined)
        {
            return false;
        }
    }
    saw_combined
}

fn modifier_uses_only_combined_sum(
    d: &Density<Constrained>,
    m: &DistModifier,
    mu: VarId,
    u: VarId,
    saw_combined: &mut bool,
) -> bool {
    let mut check = |e: ExprId| {
        if expr_uses_var(d, e, mu) || expr_uses_var(d, e, u) {
            *saw_combined = true;
        }
        expr_uses_only_combined_sum(d, e, mu, u)
    };
    match m {
        DistModifier::Trunc(b) | DistModifier::Cens(b) => {
            b.lo.is_none_or(&mut check) && b.hi.is_none_or(&mut check)
        }
        DistModifier::Weight(e) | DistModifier::Mi { is_missing: e } => check(*e),
        DistModifier::Chain(v) => v
            .iter()
            .all(|item| modifier_uses_only_combined_sum(d, item, mu, u, saw_combined)),
    }
}

fn expr_uses_var_in_factor(d: &Density<Constrained>, f: &Factor, v: VarId) -> bool {
    match &f.kind {
        FactorKind::Dist { value, args, .. } => {
            expr_uses_var(d, *value, v) || args.iter().any(|&a| expr_uses_var(d, a, v))
        }
        FactorKind::Potential { expr, .. } => expr_uses_var(d, *expr, v),
        _ => true,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn rewrite_helmert_expr(
    exprs: &mut ExprStore,
    pre: &Density<Constrained>,
    e: ExprId,
    mu: VarId,
    u: VarId,
    mu_eff_ref: ExprId,
    u_zs_ref: ExprId,
    scale_opt: Option<ExprId>,
    memo: &mut BTreeMap<ExprId, ExprId>,
) -> ExprId {
    if let Some(&mapped) = memo.get(&e) {
        return mapped;
    }
    let Some(node) = pre.exprs.get(e) else {
        return e;
    };
    let span = node.span;
    if let ExprKind::Map {
        op: MapOp::Add,
        args,
    } = &node.kind
        && args.len() == 2
    {
        let map_u = |exprs: &mut ExprStore, u_expr: ExprId, memo: &mut BTreeMap<ExprId, ExprId>| {
            let base = match is_u_use(pre, u_expr, u)? {
                None => u_zs_ref,
                Some((dim, idx)) => {
                    let nidx = rewrite_helmert_expr(
                        exprs, pre, idx, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
                    );
                    exprs.push(
                        ExprKind::Gather {
                            source: u_zs_ref,
                            dim,
                            axis: 0,
                            index: nidx,
                        },
                        span,
                    )
                }
            };
            Some(match scale_opt {
                None => base,
                Some(sig) => exprs.push(
                    ExprKind::Map {
                        op: MapOp::Mul,
                        args: vec![sig, base],
                    },
                    span,
                ),
            })
        };
        if is_ref(pre, args[0], mu)
            && let Some(new_u) = map_u(exprs, args[1], memo)
        {
            let id = exprs.push(
                ExprKind::Map {
                    op: MapOp::Add,
                    args: vec![mu_eff_ref, new_u],
                },
                span,
            );
            memo.insert(e, id);
            return id;
        }
        if is_ref(pre, args[1], mu)
            && let Some(new_u) = map_u(exprs, args[0], memo)
        {
            let id = exprs.push(
                ExprKind::Map {
                    op: MapOp::Add,
                    args: vec![new_u, mu_eff_ref],
                },
                span,
            );
            memo.insert(e, id);
            return id;
        }
    }

    let new_kind = match &node.kind {
        ExprKind::Atom { .. } | ExprKind::LinOp(_) => {
            memo.insert(e, e);
            return e;
        }
        ExprKind::Map { op, args } => {
            let new_args: Vec<ExprId> = args
                .iter()
                .map(|&a| {
                    rewrite_helmert_expr(
                        exprs, pre, a, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
                    )
                })
                .collect();
            if new_args == *args {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Map {
                op: *op,
                args: new_args,
            }
        }
        ExprKind::Call { kernel, args } => {
            let new_args: Vec<ExprId> = args
                .iter()
                .map(|&a| {
                    rewrite_helmert_expr(
                        exprs, pre, a, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
                    )
                })
                .collect();
            if new_args == *args {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Call {
                kernel: kernel.clone(),
                args: new_args,
            }
        }
        ExprKind::Reduce { op, dims, arg } => {
            let na = rewrite_helmert_expr(
                exprs, pre, *arg, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
            );
            if na == *arg {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Reduce {
                op: *op,
                dims: dims.clone(),
                arg: na,
            }
        }
        ExprKind::Gather {
            source,
            dim,
            axis,
            index,
        } => {
            let ns = rewrite_helmert_expr(
                exprs, pre, *source, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
            );
            let ni = rewrite_helmert_expr(
                exprs, pre, *index, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
            );
            if ns == *source && ni == *index {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Gather {
                source: ns,
                dim: *dim,
                axis: *axis,
                index: ni,
            }
        }
        ExprKind::Contract { inputs, output } => {
            let new_inputs: Vec<(ExprId, Vec<u8>)> = inputs
                .iter()
                .map(|(inp, lbls)| {
                    (
                        rewrite_helmert_expr(
                            exprs, pre, *inp, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
                        ),
                        lbls.clone(),
                    )
                })
                .collect();
            if new_inputs == *inputs {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Contract {
                inputs: new_inputs,
                output: output.clone(),
            }
        }
        ExprKind::Scan {
            seq_dim,
            init,
            carry_var,
            body,
            output,
        } => {
            let ni = rewrite_helmert_expr(
                exprs, pre, *init, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
            );
            let nb = rewrite_helmert_expr(
                exprs, pre, *body, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
            );
            if ni == *init && nb == *body {
                memo.insert(e, e);
                return e;
            }
            ExprKind::Scan {
                seq_dim: *seq_dim,
                init: ni,
                carry_var: *carry_var,
                body: nb,
                output: *output,
            }
        }
    };
    let id = exprs.push(new_kind, span);
    memo.insert(e, id);
    id
}

#[allow(clippy::too_many_arguments)]
fn rewrite_helmert_factor(
    exprs: &mut ExprStore,
    pre: &Density<Constrained>,
    f: &mut Factor,
    mu: VarId,
    u: VarId,
    mu_eff_ref: ExprId,
    u_zs_ref: ExprId,
    scale_opt: Option<ExprId>,
    memo: &mut BTreeMap<ExprId, ExprId>,
) {
    match &mut f.kind {
        FactorKind::Dist { value, args, .. } => {
            *value = rewrite_helmert_expr(
                exprs, pre, *value, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
            );
            for a in args {
                *a = rewrite_helmert_expr(
                    exprs, pre, *a, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
                );
            }
        }
        FactorKind::Potential { expr, .. } => {
            *expr = rewrite_helmert_expr(
                exprs, pre, *expr, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
            );
        }
        _ => {}
    }
    if let Some(m) = &mut f.modifier {
        rewrite_helmert_modifier(exprs, pre, m, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo);
    }
}

#[allow(clippy::too_many_arguments)]
fn rewrite_helmert_modifier(
    exprs: &mut ExprStore,
    pre: &Density<Constrained>,
    m: &mut DistModifier,
    mu: VarId,
    u: VarId,
    mu_eff_ref: ExprId,
    u_zs_ref: ExprId,
    scale_opt: Option<ExprId>,
    memo: &mut BTreeMap<ExprId, ExprId>,
) {
    match m {
        DistModifier::Trunc(b) | DistModifier::Cens(b) => {
            if let Some(l) = &mut b.lo {
                *l = rewrite_helmert_expr(
                    exprs, pre, *l, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
                );
            }
            if let Some(u_e) = &mut b.hi {
                *u_e = rewrite_helmert_expr(
                    exprs, pre, *u_e, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
                );
            }
        }
        DistModifier::Weight(e) | DistModifier::Mi { is_missing: e } => {
            *e = rewrite_helmert_expr(exprs, pre, *e, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo);
        }
        DistModifier::Chain(v) => {
            for item in v {
                rewrite_helmert_modifier(
                    exprs, pre, item, mu, u, mu_eff_ref, u_zs_ref, scale_opt, memo,
                );
            }
        }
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

fn allocate_fresh_name(
    pre: &Density<Constrained>,
    primary: &str,
    reserved_names: &[&str],
) -> String {
    let mut taken: BTreeSet<&str> = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .map(|v| v.name.as_str())
        .collect();
    taken.extend(reserved_names.iter().copied());
    if !taken.contains(primary) {
        return primary.to_owned();
    }
    for suffix in 1usize.. {
        let candidate = format!("{primary}_{suffix}");
        if !taken.contains(candidate.as_str()) {
            return candidate;
        }
    }
    unreachable!("unbounded suffix iterator")
}
