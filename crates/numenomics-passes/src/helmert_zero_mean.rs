//! Pass 5 Standalone Helmert `u - mean(u)` Dead-Mean Elimination.
//!
//! Eliminates unidentifiable zero-mean ridge directions on isotropic zero-mean Gaussian vector
//! parameters `u: real[K] ~ normal(0, sigma)` (`K >= 2`) whose every downstream reference enters
//! strictly through the centered difference `u - mean(u)` (or `u[i] - mean(u)` / `u - sum(u)/K`),
//! citing the comparator-pinned Lean 4 theorem `NumenomicsPPL.helmert_isoGaussian_factorization`
//! (`pudding@8c71b251`, `V010StructuralPasses.lean:1358`):
//!
//! Under the orthogonal Helmert matrix `Q_H = [1_K / sqrt(K), H]` (`H^T H = I_{K-1}`,
//! `H^T 1_K = 0`), writing `u = m * 1_K + H v`:
//! - `u - mean(u) * 1_K = H v` depends strictly on `v` (independent of `m`),
//! - `v ~ N(0, sigma^2 I_{K-1})` (`u_zs = H v` via `Support::ZeroSum(K)`, `|det Q_H| = 1`),
//! - `m | (sigma, v) ~ N(0, sigma^2 / K)` independently per draw, reconstructing `u = m * 1_K + H v`.

#![forbid(unsafe_code)]

use crate::logquad::{expr_uses_var, is_positive_expr, support_bounds_use_var};
use numenomics_cert::{
    CertError, CertWitness, HelmertZeroMeanWitness, RULE_HELMERT_ZERO_MEAN, RewriteCertificate,
    THEOREM_HELMERT_ZERO_MEAN, verify_certificate,
};
use numenomics_model::{
    Atom, Constrained, Decision, DecisionStatus, Density, DimId, DistFamily, DistModifier, Dtype,
    Evidence, ExprId, ExprKind, ExprStore, Factor, FactorId, FactorKind, FactorRole,
    HELMERT_ZERO_MEAN_PRIOR_KERNEL, Kernel, KernelId, KernelKind, Literal, MapOp, PotentialRole,
    ReduceOp, Rewrite, RuleId, Size, Support, VarDecl, VarId, VarKind,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Production admission input for Pass 5 standalone Helmert `u - mean(u)` dead-mean elimination
/// (`NumenomicsPPL.helmert_isoGaussian_factorization`).
///
/// Kept strictly separate from `numenomics_cert::HelmertCollapseInput` /
/// `check_helmert_collapse_production_gate` so `DiffRef.checkHelmertCollapse` remains 1-for-1 with
/// `pudding@8c71b251`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct HelmertZeroMeanInput {
    /// Cardinality `K` of the group vector `u: real[K]` (`K >= 2`).
    pub n_groups: usize,
    /// `true` iff `u` has an unmodified plated isotropic `normal(0, sigma)` latent prior.
    pub isotropic_zero_mean_gaussian_prior: bool,
    /// `true` iff `u` appears in at least one centered `u - mean(u)` expression.
    pub has_centered_diff_use: bool,
    /// `true` iff every downstream reference to `u` enters strictly through `u - mean(u)`.
    pub all_uses_centered_diff: bool,
    /// `true` iff any variable's support bounds reference `u`.
    pub support_bounds_ref_group: bool,
    /// `true` iff `sigma` is a scalar, plate-free, algebraically positive expression free of `u`.
    pub positive_scalar_scale: bool,
}

/// Production admission verdict for Pass 5 standalone Helmert dead-mean elimination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HelmertZeroMeanVerdict {
    /// `true` iff all soundness conditions hold.
    pub admitted: bool,
    /// Sampling dimension of `u` after elimination (`K - 1` when admitted, else `K`).
    pub reduced_dim: usize,
}

/// Dedicated zero-overhead production admission gate for Pass 5 standalone Helmert `u - mean(u)`
/// dead-mean elimination (`NumenomicsPPL.helmert_isoGaussian_factorization`).
#[inline]
#[must_use]
pub const fn check_helmert_zero_mean_production_gate(
    input: &HelmertZeroMeanInput,
) -> HelmertZeroMeanVerdict {
    let admitted = input.n_groups >= 2
        && input.isotropic_zero_mean_gaussian_prior
        && input.has_centered_diff_use
        && input.all_uses_centered_diff
        && !input.support_bounds_ref_group
        && input.positive_scalar_scale;
    let reduced_dim = if admitted {
        input.n_groups - 1
    } else {
        input.n_groups
    };
    HelmertZeroMeanVerdict {
        admitted,
        reduced_dim,
    }
}

/// Explicit soundness reason why a standalone Helmert `u - mean(u)` candidate was declined.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HelmertZeroMeanDeclineReason {
    /// Group vector `u` does not have an unmodified zero-mean Gaussian prior `u[g] ~ normal(0, sigma)`.
    NonGaussianOrNonZeroMeanGroupPrior,
    /// Group dimension has static/known size `< 2` (`K = G + 1` requires `G >= 1`).
    GroupDimTooSmall {
        /// Known dimension size.
        size: usize,
    },
    /// `u` is referenced outside centered `u - mean(u)` expressions.
    UncenteredVariableUse,
    /// `u` appears in another variable's support bounds.
    SupportBoundDependency,
    /// Prior scale `sigma` is not a scalar, plate-free, bindable, algebraically positive expression.
    UnprovedPositiveScale,
}

impl fmt::Display for HelmertZeroMeanDeclineReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonGaussianOrNonZeroMeanGroupPrior => {
                write!(f, "group vector lacks an unmodified normal(0, sigma) prior")
            }
            Self::GroupDimTooSmall { size } => {
                write!(f, "group dimension size {size} < 2")
            }
            Self::UncenteredVariableUse => {
                write!(f, "variable appears outside centered `u - mean(u)` uses")
            }
            Self::SupportBoundDependency => {
                write!(f, "variable is referenced in support bounds")
            }
            Self::UnprovedPositiveScale => {
                write!(
                    f,
                    "sigma is not a scalar, plate-free, algebraically positive expression"
                )
            }
        }
    }
}

/// Certified Pass 5 standalone Helmert `u - mean(u)` dead-mean elimination rewrite.
#[derive(Debug, Clone)]
pub struct HelmertZeroMeanRewrite {
    /// Original group vector name (`u`).
    pub group_name: String,
    /// Original group vector variable ID.
    pub group_var: VarId,
    /// Group plate dimension name.
    pub plate_dim_name: String,
    /// Group plate dimension ID (`K = G + 1 >= 2`).
    pub plate_dim: DimId,
    /// Fresh zero-sum Helmert variable name (`u_zs`).
    pub u_zs_name: String,
    /// Fresh zero-sum Helmert variable ID (`Support::ZeroSum(plate_dim)`).
    pub u_zs_var: VarId,
    /// Original group prior factor ID.
    pub group_prior_factor: FactorId,
    /// Group prior scale expression `sigma`.
    pub sigma: ExprId,
    /// Fresh replacement zero-mean Helmert prior factor ID in `post.factors`.
    pub collapsed_prior_factor: FactorId,
    /// If `true`, `u_zs` is non-centered (`u - mean(u) -> sigma * u_zs`, `u_zs ~ N_G(0, I)`),
    /// eliminating Neal's funnel in sparse hierarchical regimes.
    pub non_centered_zs: bool,
    /// Verified rewrite certificate (`NumenomicsPPL.helmert_isoGaussian_factorization`).
    pub certificate: RewriteCertificate,
    /// Exact proof-carrying rewrite (`Density<Constrained> -> Density<Constrained>`).
    pub rewrite: Rewrite<Constrained, Constrained>,
}

/// Exact marginal prior standard deviation `sigma / sqrt(K)` of `m = mean(u)` matching
/// `NumenomicsPPL.helmert_isoGaussian_factorization` (`pudding@8c71b251`).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn helmert_zero_mean_prior_sd(sigma: f64, k: usize) -> f64 {
    sigma / (k as f64).sqrt()
}

/// Attempts Pass 5 standalone Helmert `u - mean(u)` dead-mean elimination on one vector parameter
/// `u` in `pre`.
///
/// Emits a [`RewriteCertificate`] citing `NumenomicsPPL.helmert_isoGaussian_factorization` and
/// immediately replays it through [`verify_certificate`].
///
/// # Errors
/// Returns [`CertError`] only if an emitted certificate fails trusted replay verification.
pub fn helmert_zero_mean_one_with_reserved(
    pre: &Density<Constrained>,
    already_done: &[VarId],
    reserved_names: &[&str],
    decisions_out: &mut Vec<Decision>,
) -> Result<Option<HelmertZeroMeanRewrite>, CertError> {
    helmert_zero_mean_one_with_data_and_centering(
        pre,
        already_done,
        reserved_names,
        None,
        true,
        decisions_out,
    )
}

/// Data-informed variant of [`helmert_zero_mean_one_with_reserved`], separating `data` (used to
/// enforce `n_groups >= 2` via [`check_helmert_zero_mean_production_gate`]) from
/// `use_data_for_centering` (whether empirical group Fisher information selects centered vs
/// non-centered zero-sum coordinates).
///
/// # Errors
/// Returns [`CertError`] only if an emitted certificate fails trusted replay verification.
#[allow(clippy::too_many_lines)]
pub fn helmert_zero_mean_one_with_data_and_centering(
    pre: &Density<Constrained>,
    already_done: &[VarId],
    reserved_names: &[&str],
    data: Option<&crate::runtime::BoundData>,
    use_data_for_centering: bool,
    decisions_out: &mut Vec<Decision>,
) -> Result<Option<HelmertZeroMeanRewrite>, CertError> {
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

        // Only consider vectors that actually participate in a `u - mean(u)` expression so
        // ordinary vector parameters never emit spurious refusal noise.
        if !has_centered_diff_use(pre, u_decl.id, plate_dim) {
            continue;
        }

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

        let prior_match = find_zero_mean_group_normal_prior(pre, u_decl.id, plate_dim);
        let isotropic_zero_mean_gaussian_prior = prior_match.is_some();
        let support_bounds_ref_group = support_bounds_use_var(pre, u_decl.id);
        let all_uses_centered_diff = prior_match.is_some_and(|(u_prior, _)| {
            all_uses_are_centered_diff(pre, u_decl.id, plate_dim, u_prior.id)
        });
        let positive_scalar_scale = prior_match.is_some_and(|(_, sigma)| {
            !expr_uses_var(pre, sigma, u_decl.id)
                && !expr_has_any_plate_index(pre, sigma)
                && is_bindable_scalar_expr(pre, sigma)
                && is_positive_expr(pre, sigma)
        });

        let gate = check_helmert_zero_mean_production_gate(&HelmertZeroMeanInput {
            n_groups,
            isotropic_zero_mean_gaussian_prior,
            has_centered_diff_use: true,
            all_uses_centered_diff,
            support_bounds_ref_group,
            positive_scalar_scale,
        });
        if !gate.admitted {
            let reason = if !isotropic_zero_mean_gaussian_prior {
                HelmertZeroMeanDeclineReason::NonGaussianOrNonZeroMeanGroupPrior
            } else if n_groups < 2 {
                HelmertZeroMeanDeclineReason::GroupDimTooSmall { size: n_groups }
            } else if support_bounds_ref_group {
                HelmertZeroMeanDeclineReason::SupportBoundDependency
            } else if !all_uses_centered_diff {
                HelmertZeroMeanDeclineReason::UncenteredVariableUse
            } else {
                HelmertZeroMeanDeclineReason::UnprovedPositiveScale
            };
            decisions_out.push(Decision {
                pass: 5,
                rule: RuleId::new(RULE_HELMERT_ZERO_MEAN),
                status: DecisionStatus::Refused,
                reason: format!("{}: {reason}", u_decl.name),
                spans: vec![u_decl.span],
                predicted_cost: None,
            });
            continue;
        }
        let Some((u_prior, sigma)) = prior_match else {
            unreachable!("gate.admitted guarantees isotropic zero-mean Gaussian prior");
        };

        let non_centered_zs = choose_non_centered_zs(
            pre,
            u_decl.id,
            plate_dim,
            sigma,
            data,
            use_data_for_centering,
        );

        let rewrite = build_certified_helmert_zero_mean(
            pre,
            u_decl,
            plate_dim,
            u_prior.id,
            sigma,
            non_centered_zs,
            reserved_names,
        )?;
        return Ok(Some(rewrite));
    }
    Ok(None)
}

fn choose_non_centered_zs(
    pre: &Density<Constrained>,
    u_var: VarId,
    plate_dim: DimId,
    sigma: ExprId,
    data: Option<&crate::runtime::BoundData>,
    use_data_for_centering: bool,
) -> bool {
    if !sigma_depends_on_param(pre, sigma) {
        return false;
    }
    if use_data_for_centering && let Some(bound) = data {
        let alphas_opt =
            crate::non_center::estimate_partial_centering_alphas(pre, u_var, plate_dim, bound)
                .filter(|a| !a.is_empty())
                .or_else(|| {
                    // When `u` enters likelihood via a centered deterministic alias such as
                    // `atts = atts_star - mean(atts_star)`, inspect Fisher information on that
                    // deterministic alias so strong-data models choose centered `u_zs` instead of
                    // suffering an inverse funnel on `sigma`.
                    for dv in &pre.deterministic_vars {
                        if dv.ty.dims.as_slice() == [plate_dim]
                            && let Some(init) = dv.init
                            && matches!(
                                extract_centered_diff_node(pre, init, u_var, plate_dim),
                                Some((None, false))
                            )
                            && let Some(alphas) =
                                crate::non_center::estimate_partial_centering_alphas(
                                    pre, dv.id, plate_dim, bound,
                                )
                            && !alphas.is_empty()
                        {
                            return Some(alphas);
                        }
                    }
                    None
                });
        if let Some(alphas) = alphas_opt {
            #[allow(clippy::cast_precision_loss)]
            let mean_alpha = alphas.iter().sum::<f64>() / (alphas.len() as f64);
            return mean_alpha >= 0.5;
        }
    }
    true
}

#[allow(clippy::too_many_lines)]
fn build_certified_helmert_zero_mean(
    pre: &Density<Constrained>,
    u_decl: &VarDecl,
    plate_dim: DimId,
    group_prior_factor: FactorId,
    sigma: ExprId,
    non_centered_zs: bool,
    reserved_names: &[&str],
) -> Result<HelmertZeroMeanRewrite, CertError> {
    let max_vid = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .map(|v| v.id.0)
        .max()
        .map_or(0, |m| m + 1);
    let u_zs_var = VarId(max_vid);
    let next_factor_id = FactorId(
        pre.factors
            .iter()
            .map(|f| f.id.0)
            .max()
            .map_or(0, |m| m + 1),
    );

    let u_zs_name = allocate_fresh_name(pre, &format!("{}_zs", u_decl.name), reserved_names);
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
        if slot.id == u_decl.id {
            *slot = u_zs_decl.clone();
        }
    }

    let span = u_decl.span;
    let u_zs_ref = post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(u_zs_var),
            dims: Vec::new(),
        },
        span,
    );
    let scale_opt = non_centered_zs.then_some(sigma);

    let mut memo = BTreeMap::new();
    for dv in &mut post.deterministic_vars {
        if let Some(init) = dv.init {
            dv.init = Some(rewrite_centered_diff_expr(
                &mut post.exprs,
                pre,
                init,
                u_decl.id,
                plate_dim,
                u_zs_ref,
                scale_opt,
                &mut memo,
            ));
        }
    }

    post.factors.retain(|f| f.id != group_prior_factor);
    for f in &mut post.factors {
        rewrite_centered_diff_factor(
            &mut post.exprs,
            pre,
            f,
            u_decl.id,
            plate_dim,
            u_zs_ref,
            scale_opt,
            &mut memo,
        );
    }

    // Recompute canonical `Potential.scope` for every surviving `Potential` factor whose
    // expression or pre-rewrite scope touched `u`, removing deleted `u` and adding `u_zs`
    // (and `sigma` when non-centered).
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
            let touches_collapsed = pre_expr.is_some_and(|pe| expr_uses_var(pre, pe, u_decl.id))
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

    let mut prior_args = vec![u_zs_ref, sigma];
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
            kernel: KernelId::new(HELMERT_ZERO_MEAN_PRIOR_KERNEL),
            args: prior_args,
        },
        span,
    );
    let mut scope = vec![u_zs_var];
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

    let witness = HelmertZeroMeanWitness {
        group_var: u_decl.id,
        plate_dim,
        u_zs_var,
        group_prior_factor,
        sigma,
        collapsed_prior_factor: next_factor_id,
        non_centered_zs,
    };

    let cert = RewriteCertificate::seal(
        RULE_HELMERT_ZERO_MEAN,
        THEOREM_HELMERT_ZERO_MEAN,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::HelmertZeroMean(witness),
    );
    verify_certificate(pre, &post, &cert)?;

    let plate_dim_name = pre
        .dims
        .iter()
        .find(|d| d.id == plate_dim)
        .map_or_else(|| format!("dim_{}", plate_dim.0), |d| d.name.clone());

    let reconstruct = Kernel::new(KernelKind::HelmertZeroMeanPriorDraw {
        group_var: u_decl.id,
        plate_dim,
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
        rule: RuleId::new(RULE_HELMERT_ZERO_MEAN),
        status: DecisionStatus::Fired,
        reason: format!(
            "{}[{plate_dim_name}] - mean({}) -> {u_zs_name} ({mode}, exact m ~ N(0, sigma^2/K) redraw), cert=Proved@{short_hash}",
            u_decl.name, u_decl.name
        ),
        spans: vec![u_decl.span],
        predicted_cost: Some(0.0),
    };
    let rewrite = Rewrite {
        post,
        reconstruct,
        rule: RuleId::new(RULE_HELMERT_ZERO_MEAN),
        evidence: Evidence::Proved {
            theorem: THEOREM_HELMERT_ZERO_MEAN.to_owned(),
            witness_hash: cert.digest,
        },
        explain: decision,
    };

    Ok(HelmertZeroMeanRewrite {
        group_name: u_decl.name.clone(),
        group_var: u_decl.id,
        plate_dim_name,
        plate_dim,
        u_zs_name,
        u_zs_var,
        group_prior_factor,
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

fn find_zero_mean_group_normal_prior(
    d: &Density<Constrained>,
    var: VarId,
    plate_dim: DimId,
) -> Option<(&Factor, ExprId)> {
    let mut matched: Option<(&Factor, ExprId)> = None;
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
            if matched.is_some() {
                return None;
            }
            matched = Some((f, args[1]));
        }
    }
    matched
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

/// Matches ANY `Atom::Ref(var)` regardless of `dims` metadata so adversarial uncentered
/// references with nonempty `dims` can never slip past fail-closed rejection.
fn is_any_var_ref(d: &Density<Constrained>, e: ExprId, var: VarId) -> bool {
    matches!(
        d.exprs.get(e).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Ref(v),
            ..
        }) if *v == var
    )
}

fn is_const_real_val(d: &Density<Constrained>, e: ExprId, expected: f64) -> bool {
    d.exprs.get(e).is_some_and(|node| match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        } => dims.is_empty() && v.to_bits() == expected.to_bits(),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        } => {
            dims.is_empty()
                && i32::try_from(*v).is_ok_and(|iv| f64::from(iv).to_bits() == expected.to_bits())
        }
        _ => false,
    })
}

fn is_zero_const(d: &Density<Constrained>, e: ExprId) -> bool {
    is_const_real_val(d, e, 0.0)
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

fn is_sum_of_var_over_dim(d: &Density<Constrained>, e: ExprId, u: VarId, plate_dim: DimId) -> bool {
    matches!(
        d.exprs.get(e).map(|n| &n.kind),
        Some(ExprKind::Reduce {
            op: ReduceOp::Sum,
            arg,
            dims,
        }) if dims.as_slice() == [plate_dim] && is_ref(d, *arg, u)
    )
}

fn is_plate_dim_len_expr(d: &Density<Constrained>, e: ExprId, plate_dim: DimId) -> bool {
    let Some(dim_decl) = d.dims.iter().find(|dim| dim.id == plate_dim) else {
        return false;
    };
    if let Size::Static(k) = dim_decl.size
        && k >= 2
    {
        #[allow(clippy::cast_precision_loss)]
        let kf = k as f64;
        if is_const_real_val(d, e, kf) {
            return true;
        }
    }
    if let Some(ExprKind::Reduce {
        op: ReduceOp::Sum,
        arg,
        dims,
    }) = d.exprs.get(e).map(|n| &n.kind)
        && dims.as_slice() == [plate_dim]
    {
        let is_ones_fill = matches!(
            d.exprs.get(*arg).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Real(v),
                },
                dims: fdims,
            }) if fdims.as_slice() == [plate_dim] && v.to_bits() == 1.0_f64.to_bits()
        ) || matches!(
            d.exprs.get(*arg).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Int(1),
                },
                dims: fdims,
            }) if fdims.as_slice() == [plate_dim]
        );
        if is_ones_fill {
            return true;
        }
    }
    false
}

fn is_mean_of_var_over_dim(
    d: &Density<Constrained>,
    e: ExprId,
    u: VarId,
    plate_dim: DimId,
) -> bool {
    let Some(node) = d.exprs.get(e) else {
        return false;
    };
    match &node.kind {
        ExprKind::Reduce {
            op: ReduceOp::Mean,
            arg,
            dims,
        } => dims.as_slice() == [plate_dim] && is_ref(d, *arg, u),
        ExprKind::Map {
            op: MapOp::Div,
            args,
        } if args.len() == 2 => {
            is_sum_of_var_over_dim(d, args[0], u, plate_dim)
                && is_plate_dim_len_expr(d, args[1], plate_dim)
        }
        ExprKind::Map {
            op: MapOp::Mul,
            args,
        } if args.len() == 2 => {
            let is_inv_k = |expr: ExprId| -> bool {
                matches!(
                    d.exprs.get(expr).map(|n| &n.kind),
                    Some(ExprKind::Map {
                        op: MapOp::Div,
                        args: da,
                    }) if da.len() == 2
                        && is_const_real_val(d, da[0], 1.0)
                        && is_plate_dim_len_expr(d, da[1], plate_dim)
                )
            };
            (is_sum_of_var_over_dim(d, args[0], u, plate_dim) && is_inv_k(args[1]))
                || (is_sum_of_var_over_dim(d, args[1], u, plate_dim) && is_inv_k(args[0]))
        }
        _ => false,
    }
}

/// Extracts `(opt_gather_index, is_negated)` if `e` is `u - mean(u)`, `u[idx] - mean(u)`,
/// `u + (-mean(u))`, `(-mean(u)) + u`, or negated `mean(u) - u[idx]`.
#[allow(clippy::option_option)]
fn extract_centered_diff_node(
    d: &Density<Constrained>,
    e: ExprId,
    u: VarId,
    plate_dim: DimId,
) -> Option<(Option<ExprId>, bool)> {
    let is_u_or_gather = |expr: ExprId| -> Option<Option<ExprId>> {
        if is_ref(d, expr, u) {
            return Some(None);
        }
        if let Some(ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        }) = d.exprs.get(expr).map(|n| &n.kind)
            && *dim == plate_dim
            && is_ref(d, *source, u)
        {
            return Some(Some(*index));
        }
        None
    };
    let is_neg_mean = |expr: ExprId| -> bool {
        matches!(
            d.exprs.get(expr).map(|n| &n.kind),
            Some(ExprKind::Map {
                op: MapOp::Neg,
                args,
            }) if args.len() == 1 && is_mean_of_var_over_dim(d, args[0], u, plate_dim)
        )
    };
    match &d.exprs.get(e)?.kind {
        ExprKind::Map {
            op: MapOp::Sub,
            args,
        } if args.len() == 2 => {
            if let Some(idx_opt) = is_u_or_gather(args[0])
                && is_mean_of_var_over_dim(d, args[1], u, plate_dim)
            {
                return Some((idx_opt, false));
            }
            if is_mean_of_var_over_dim(d, args[0], u, plate_dim)
                && let Some(idx_opt) = is_u_or_gather(args[1])
            {
                return Some((idx_opt, true));
            }
            None
        }
        ExprKind::Map {
            op: MapOp::Add,
            args,
        } if args.len() == 2 => {
            if let Some(idx_opt) = is_u_or_gather(args[0])
                && is_neg_mean(args[1])
            {
                return Some((idx_opt, false));
            }
            if is_neg_mean(args[0])
                && let Some(idx_opt) = is_u_or_gather(args[1])
            {
                return Some((idx_opt, false));
            }
            None
        }
        _ => None,
    }
}

fn has_centered_diff_use(d: &Density<Constrained>, u: VarId, plate_dim: DimId) -> bool {
    for idx in 0..d.exprs.nodes().len() {
        #[allow(clippy::cast_possible_truncation)]
        if extract_centered_diff_node(d, ExprId(idx as u32), u, plate_dim).is_some() {
            return true;
        }
    }
    false
}

fn expr_uses_only_centered_diff(
    d: &Density<Constrained>,
    e: ExprId,
    u: VarId,
    plate_dim: DimId,
    saw_centered: &mut bool,
) -> bool {
    if let Some((idx_opt, _)) = extract_centered_diff_node(d, e, u, plate_dim) {
        *saw_centered = true;
        return match idx_opt {
            None => true,
            Some(idx) => expr_uses_only_centered_diff(d, idx, u, plate_dim, saw_centered),
        };
    }
    if is_any_var_ref(d, e, u) {
        return false;
    }
    let Some(node) = d.exprs.get(e) else {
        return true;
    };
    match &node.kind {
        ExprKind::Atom { .. } => true,
        ExprKind::Map { args, .. } => args
            .iter()
            .all(|&a| expr_uses_only_centered_diff(d, a, u, plate_dim, saw_centered)),
        ExprKind::Call { kernel, args } => {
            if let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
                && let Some(ode) = d.user_ode(ode_id)
                && expr_uses_var(d, ode.rhs, u)
            {
                return false;
            }
            if let Some(alg_id) = numenomics_model::parse_user_algebra_kernel(&kernel.0)
                && let Some(alg) = d.user_algebra(alg_id)
                && expr_uses_var(d, alg.residual, u)
            {
                return false;
            }
            args.iter()
                .all(|&a| expr_uses_only_centered_diff(d, a, u, plate_dim, saw_centered))
        }
        ExprKind::Reduce { arg, .. } => {
            expr_uses_only_centered_diff(d, *arg, u, plate_dim, saw_centered)
        }
        ExprKind::Gather { source, index, .. } => {
            expr_uses_only_centered_diff(d, *source, u, plate_dim, saw_centered)
                && expr_uses_only_centered_diff(d, *index, u, plate_dim, saw_centered)
        }
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .all(|&(inp, _)| expr_uses_only_centered_diff(d, inp, u, plate_dim, saw_centered)),
        ExprKind::Scan { init, body, .. } => {
            expr_uses_only_centered_diff(d, *init, u, plate_dim, saw_centered)
                && expr_uses_only_centered_diff(d, *body, u, plate_dim, saw_centered)
        }
        ExprKind::LinOp(lo) => {
            let mut ch = Vec::new();
            lo.collect_exprs(&mut ch);
            !ch.into_iter().any(|c| expr_uses_var(d, c, u))
        }
    }
}

fn all_uses_are_centered_diff(
    d: &Density<Constrained>,
    u: VarId,
    plate_dim: DimId,
    u_prior_id: FactorId,
) -> bool {
    for ode in &d.user_odes {
        if expr_uses_var(d, ode.rhs, u) {
            return false;
        }
    }
    for alg in &d.user_algebras {
        if expr_uses_var(d, alg.residual, u) {
            return false;
        }
    }
    let mut saw_centered = false;
    for dv in &d.deterministic_vars {
        if let Some(init) = dv.init
            && !expr_uses_only_centered_diff(d, init, u, plate_dim, &mut saw_centered)
        {
            return false;
        }
    }
    for f in &d.factors {
        if f.id == u_prior_id {
            continue;
        }
        let mut check =
            |e: ExprId| expr_uses_only_centered_diff(d, e, u, plate_dim, &mut saw_centered);
        let ok = match &f.kind {
            FactorKind::Dist { value, args, .. } => check(*value) && args.iter().all(|&a| check(a)),
            FactorKind::Potential { expr, role, .. } => {
                let role_leaks = match role {
                    PotentialRole::FlatPrior { target } | PotentialRole::Prior { target, .. } => {
                        *target == u
                    }
                    PotentialRole::Observed { is_missing, value } => {
                        is_missing.is_some_and(|m| expr_uses_var(d, m, u))
                            || value.is_some_and(|v| expr_uses_var(d, v, u))
                    }
                    PotentialRole::Raw => false,
                };
                !role_leaks && check(*expr)
            }
            _ => !expr_uses_var_in_factor(d, f, u),
        };
        if !ok {
            return false;
        }
        if let Some(m) = &f.modifier
            && !modifier_uses_only_centered_diff(d, m, u, plate_dim, &mut saw_centered)
        {
            return false;
        }
    }
    saw_centered
}

fn modifier_uses_only_centered_diff(
    d: &Density<Constrained>,
    m: &DistModifier,
    u: VarId,
    plate_dim: DimId,
    saw_centered: &mut bool,
) -> bool {
    let mut check = |e: ExprId| expr_uses_only_centered_diff(d, e, u, plate_dim, saw_centered);
    match m {
        DistModifier::Trunc(b) | DistModifier::Cens(b) => {
            b.lo.is_none_or(&mut check) && b.hi.is_none_or(&mut check)
        }
        DistModifier::Weight(e) | DistModifier::Mi { is_missing: e } => check(*e),
        DistModifier::Chain(v) => v
            .iter()
            .all(|item| modifier_uses_only_centered_diff(d, item, u, plate_dim, saw_centered)),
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

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn rewrite_centered_diff_expr(
    exprs: &mut ExprStore,
    pre: &Density<Constrained>,
    e: ExprId,
    u: VarId,
    plate_dim: DimId,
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
    if let Some((idx_opt, is_negated)) = extract_centered_diff_node(pre, e, u, plate_dim) {
        let base = match idx_opt {
            None => u_zs_ref,
            Some(idx) => {
                let nidx = rewrite_centered_diff_expr(
                    exprs, pre, idx, u, plate_dim, u_zs_ref, scale_opt, memo,
                );
                exprs.push(
                    ExprKind::Gather {
                        source: u_zs_ref,
                        dim: plate_dim,
                        axis: 0,
                        index: nidx,
                    },
                    span,
                )
            }
        };
        let scaled = match scale_opt {
            None => base,
            Some(sig) => exprs.push(
                ExprKind::Map {
                    op: MapOp::Mul,
                    args: vec![sig, base],
                },
                span,
            ),
        };
        let out = if is_negated {
            exprs.push(
                ExprKind::Map {
                    op: MapOp::Neg,
                    args: vec![scaled],
                },
                span,
            )
        } else {
            scaled
        };
        memo.insert(e, out);
        return out;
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
                    rewrite_centered_diff_expr(
                        exprs, pre, a, u, plate_dim, u_zs_ref, scale_opt, memo,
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
                    rewrite_centered_diff_expr(
                        exprs, pre, a, u, plate_dim, u_zs_ref, scale_opt, memo,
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
            let na = rewrite_centered_diff_expr(
                exprs, pre, *arg, u, plate_dim, u_zs_ref, scale_opt, memo,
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
            let ns = rewrite_centered_diff_expr(
                exprs, pre, *source, u, plate_dim, u_zs_ref, scale_opt, memo,
            );
            let ni = rewrite_centered_diff_expr(
                exprs, pre, *index, u, plate_dim, u_zs_ref, scale_opt, memo,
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
                        rewrite_centered_diff_expr(
                            exprs, pre, *inp, u, plate_dim, u_zs_ref, scale_opt, memo,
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
            let ni = rewrite_centered_diff_expr(
                exprs, pre, *init, u, plate_dim, u_zs_ref, scale_opt, memo,
            );
            let nb = rewrite_centered_diff_expr(
                exprs, pre, *body, u, plate_dim, u_zs_ref, scale_opt, memo,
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
fn rewrite_centered_diff_factor(
    exprs: &mut ExprStore,
    pre: &Density<Constrained>,
    f: &mut Factor,
    u: VarId,
    plate_dim: DimId,
    u_zs_ref: ExprId,
    scale_opt: Option<ExprId>,
    memo: &mut BTreeMap<ExprId, ExprId>,
) {
    match &mut f.kind {
        FactorKind::Dist { value, args, .. } => {
            *value = rewrite_centered_diff_expr(
                exprs, pre, *value, u, plate_dim, u_zs_ref, scale_opt, memo,
            );
            for a in args {
                *a = rewrite_centered_diff_expr(
                    exprs, pre, *a, u, plate_dim, u_zs_ref, scale_opt, memo,
                );
            }
        }
        FactorKind::Potential { expr, .. } => {
            *expr = rewrite_centered_diff_expr(
                exprs, pre, *expr, u, plate_dim, u_zs_ref, scale_opt, memo,
            );
        }
        _ => {}
    }
    if let Some(m) = &mut f.modifier {
        rewrite_centered_diff_modifier(exprs, pre, m, u, plate_dim, u_zs_ref, scale_opt, memo);
    }
}

#[allow(clippy::too_many_arguments)]
fn rewrite_centered_diff_modifier(
    exprs: &mut ExprStore,
    pre: &Density<Constrained>,
    m: &mut DistModifier,
    u: VarId,
    plate_dim: DimId,
    u_zs_ref: ExprId,
    scale_opt: Option<ExprId>,
    memo: &mut BTreeMap<ExprId, ExprId>,
) {
    match m {
        DistModifier::Trunc(b) | DistModifier::Cens(b) => {
            if let Some(l) = &mut b.lo {
                *l = rewrite_centered_diff_expr(
                    exprs, pre, *l, u, plate_dim, u_zs_ref, scale_opt, memo,
                );
            }
            if let Some(hi) = &mut b.hi {
                *hi = rewrite_centered_diff_expr(
                    exprs, pre, *hi, u, plate_dim, u_zs_ref, scale_opt, memo,
                );
            }
        }
        DistModifier::Weight(e) | DistModifier::Mi { is_missing: e } => {
            *e =
                rewrite_centered_diff_expr(exprs, pre, *e, u, plate_dim, u_zs_ref, scale_opt, memo);
        }
        DistModifier::Chain(v) => {
            for item in v {
                rewrite_centered_diff_modifier(
                    exprs, pre, item, u, plate_dim, u_zs_ref, scale_opt, memo,
                );
            }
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
