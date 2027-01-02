//! Pass 5 Helmert orthogonal-contrast elimination verifiers: intercept-mean collapse
//! (`HelmertCollapse`) and standalone zero-mean dead-mode elimination (`HelmertZeroMean`).

use super::expr_walk::{
    collect_expr_vars, expr_has_free_plate_index, expr_refs_var, factor_refs_var,
    is_algebraically_positive, is_const_real_val, is_direct_var_ref, is_plate_gather,
    modifiers_match_with_fn, support_bounds_ref_var,
};
use super::frame::{
    CertError, FrameDetVars, ensure_frame_preserved, ensure_fresh_factor_id,
    extract_raw_marginal_potential, find_factor,
};
use crate::cert::{HelmertCollapseWitness, HelmertZeroMeanWitness};
use crate::fp::zip_expr_children;
use numenomics_model::{
    Atom, Constrained, Density, DimId, DistFamily, DistModifier, Dtype, ExprId, ExprKind, Factor,
    FactorKind, FactorRole, HELMERT_COLLAPSED_PRIOR_KERNEL, HELMERT_ZERO_MEAN_PRIOR_KERNEL,
    Literal, MapOp, PotentialRole, ReduceOp, Stage, Support, VarId, VarKind,
};
use std::collections::BTreeSet;

/// Verifies [`THEOREM_HELMERT_COLLAPSE`] (`NumenomicsPPL.helmert_interceptMean_collapse_fiberwise`).
#[allow(clippy::too_many_lines)]
pub(super) fn verify_helmert_collapse(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &HelmertCollapseWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidHelmertCollapse(msg);

    if w.intercept_var == w.group_var || w.mu_eff_var == w.u_zs_var {
        return Err(invalid(
            "intercept/group and mu_eff/u_zs IDs must be distinct".into(),
        ));
    }
    if w.intercept_prior_factor == w.group_prior_factor {
        return Err(invalid("prior factor IDs must be distinct".into()));
    }

    // 1. Validate `mu: real` and `u: real[plate_dim]` in `pre.state_vars`.
    let mu_decl = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.intercept_var)
        .ok_or_else(|| invalid("intercept_var not found in pre.state_vars".into()))?;
    if mu_decl.kind != VarKind::Param
        || mu_decl.ty.dtype != Dtype::Real
        || mu_decl.ty.support != Support::Real
        || !mu_decl.ty.dims.is_empty()
    {
        return Err(invalid(
            "intercept_var must be unconstrained scalar Param Real".into(),
        ));
    }
    let u_decl = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.group_var)
        .ok_or_else(|| invalid("group_var not found in pre.state_vars".into()))?;
    if u_decl.kind != VarKind::Param
        || u_decl.ty.dtype != Dtype::Real
        || u_decl.ty.support != Support::Real
        || u_decl.ty.dims.as_slice() != [w.plate_dim]
    {
        return Err(invalid(
            "group_var must be unconstrained Param Real[plate_dim]".into(),
        ));
    }
    if support_bounds_ref_var(pre, w.intercept_var) || support_bounds_ref_var(pre, w.group_var) {
        return Err(invalid(
            "intercept_var or group_var is referenced in support bounds".into(),
        ));
    }

    // 2. Verify fresh IDs for `mu_eff_var` and `u_zs_var`.
    for &(label, vid) in &[("mu_eff_var", w.mu_eff_var), ("u_zs_var", w.u_zs_var)] {
        if pre
            .state_vars
            .iter()
            .chain(&pre.data_vars)
            .chain(&pre.deterministic_vars)
            .any(|v| v.id == vid)
        {
            return Err(invalid(format!("{label} ID collides with pre variable")));
        }
    }

    // 3. Verify Gaussian priors `mu ~ normal(mu_0, tau_0)` and `u[g] ~ normal(0, sigma)`.
    let mu_prior = find_factor(&pre.factors, w.intercept_prior_factor)
        .ok_or_else(|| CertError::InvalidPriorFactor("intercept prior factor not found".into()))?;
    match &mu_prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if mu_prior.modifier.is_none()
            && mu_prior.plates.is_empty()
            && args.as_slice() == [w.mu_0, w.tau_0]
            && is_direct_var_ref(pre, *value, w.intercept_var) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "intercept prior must be unmodified plate-free Latent Normal(mu_0, tau_0)".into(),
            ));
        }
    }
    let u_prior = find_factor(&pre.factors, w.group_prior_factor)
        .ok_or_else(|| CertError::InvalidPriorFactor("group prior factor not found".into()))?;
    match &u_prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if u_prior.modifier.is_none()
            && u_prior.plates.as_slice() == [w.plate_dim]
            && args.len() == 2
            && is_const_real_val(pre, args[0], 0.0)
            && args[1] == w.sigma
            && is_plate_gather(pre, *value, w.group_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "group prior must be unmodified plated Latent Normal(0, sigma) on group_var".into(),
            ));
        }
    }

    // 4. Acyclicity, plate-freeness, and algebraic positivity of `tau_0` and `sigma`.
    for &e in &[w.mu_0, w.tau_0, w.sigma] {
        if expr_refs_var(pre, e, w.intercept_var)
            || expr_refs_var(pre, e, w.group_var)
            || expr_has_free_plate_index(pre, e)
        {
            return Err(invalid(
                "prior hyperparameters (mu_0, tau_0, sigma) must be plate-free and independent of mu, u"
                    .into(),
            ));
        }
    }
    if !is_algebraically_positive(pre, w.tau_0) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.tau_0));
    }
    if !is_algebraically_positive(pre, w.sigma) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.sigma));
    }

    // 5. Frame preservation & `post.state_vars` replacement.
    ensure_frame_preserved(pre, post, FrameDetVars::VerifiedByPass, invalid)?;
    if post.state_vars.len() != pre.state_vars.len() {
        return Err(CertError::SurvivingStateMismatch);
    }
    let mut mu_eff_name: Option<&str> = None;
    let mut u_zs_name: Option<&str> = None;
    let pre_names: BTreeSet<&str> = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .map(|v| v.name.as_str())
        .collect();
    for (pre_v, post_v) in pre.state_vars.iter().zip(&post.state_vars) {
        if pre_v.id == w.intercept_var {
            if post_v.id != w.mu_eff_var
                || post_v.kind != VarKind::Param
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::Real
                || post_v.ty.stage != Stage::Param
                || !post_v.ty.dims.is_empty()
                || post_v.init.is_some()
                || post_v.name.trim().is_empty()
                || pre_names.contains(post_v.name.as_str())
            {
                return Err(invalid("invalid mu_eff replacement state variable".into()));
            }
            mu_eff_name = Some(post_v.name.as_str());
        } else if pre_v.id == w.group_var {
            if post_v.id != w.u_zs_var
                || post_v.kind != VarKind::Param
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::ZeroSum(w.plate_dim)
                || post_v.ty.stage != Stage::Param
                || post_v.ty.dims.as_slice() != [w.plate_dim]
                || post_v.init.is_some()
                || post_v.name.trim().is_empty()
                || pre_names.contains(post_v.name.as_str())
            {
                return Err(invalid(
                    "invalid u_zs replacement state variable (must have Support::ZeroSum(plate_dim))"
                        .into(),
                ));
            }
            u_zs_name = Some(post_v.name.as_str());
        } else if pre_v != post_v {
            return Err(CertError::SurvivingStateMismatch);
        }
    }
    let (Some(mu_eff_name), Some(u_zs_name)) = (mu_eff_name, u_zs_name) else {
        return Err(CertError::SurvivingStateMismatch);
    };
    if mu_eff_name == u_zs_name {
        return Err(invalid(format!(
            "mu_eff and u_zs must have distinct names, got duplicate `{mu_eff_name}`"
        )));
    }

    // 6. Verify user ODEs, deterministic variables, and surviving factors never leak deleted
    //    `mu` or `u`, and only use them via combined `mu + u[...]`.
    for ode in &pre.user_odes {
        if expr_refs_var(pre, ode.rhs, w.intercept_var) || expr_refs_var(pre, ode.rhs, w.group_var)
        {
            return Err(invalid(
                "user ODE RHS references collapsed intercept or group variable".into(),
            ));
        }
    }
    for ode in &post.user_odes {
        if expr_refs_var(post, ode.rhs, w.intercept_var)
            || expr_refs_var(post, ode.rhs, w.group_var)
        {
            return Err(invalid(
                "post user ODE RHS references deleted intercept or group variable".into(),
            ));
        }
    }
    for alg in &pre.user_algebras {
        if expr_refs_var(pre, alg.residual, w.intercept_var)
            || expr_refs_var(pre, alg.residual, w.group_var)
        {
            return Err(invalid(
                "user algebra residual references collapsed intercept or group variable".into(),
            ));
        }
    }
    for alg in &post.user_algebras {
        if expr_refs_var(post, alg.residual, w.intercept_var)
            || expr_refs_var(post, alg.residual, w.group_var)
        {
            return Err(invalid(
                "post user algebra residual references deleted intercept or group variable".into(),
            ));
        }
    }
    if post.deterministic_vars.len() != pre.deterministic_vars.len() {
        return Err(invalid(
            "deterministic_vars count must be preserved by Helmert collapse".into(),
        ));
    }
    let scale_opt = w.non_centered_zs.then_some(w.sigma);
    for (pre_d, post_d) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        if pre_d.id != post_d.id
            || pre_d.name != post_d.name
            || pre_d.kind != post_d.kind
            || pre_d.ty != post_d.ty
        {
            return Err(invalid(
                "deterministic variable metadata altered during Helmert collapse".into(),
            ));
        }
        match (pre_d.init, post_d.init) {
            (None, None) => {}
            (Some(a), Some(b))
                if exprs_match_helmert_sum(
                    pre,
                    post,
                    a,
                    b,
                    w.intercept_var,
                    w.group_var,
                    w.mu_eff_var,
                    w.u_zs_var,
                    scale_opt,
                ) => {}
            _ => {
                return Err(invalid(
                    "deterministic variable uses mu or u outside combined mu + u[...] sum".into(),
                ));
            }
        }
    }

    ensure_fresh_factor_id(pre, w.collapsed_prior_factor, "collapsed_prior_factor")?;
    if post.factors.len() != pre.factors.len() - 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for Helmert collapse".into(),
        ));
    }
    for pre_f in &pre.factors {
        if pre_f.id == w.intercept_prior_factor || pre_f.id == w.group_prior_factor {
            continue;
        }
        let Some(post_f) = find_factor(&post.factors, pre_f.id) else {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing in post",
                pre_f.id
            )));
        };
        if !factors_match_helmert_sum(
            pre,
            post,
            pre_f,
            post_f,
            w.intercept_var,
            w.group_var,
            w.mu_eff_var,
            w.u_zs_var,
            scale_opt,
        ) {
            return Err(invalid(format!(
                "factor {:?} uses mu or u outside combined mu + u[...] sum",
                pre_f.id
            )));
        }
    }

    let collapsed_f = find_factor(&post.factors, w.collapsed_prior_factor).ok_or_else(|| {
        CertError::InvalidPostFactors("collapsed_prior_factor not found in post.factors".into())
    })?;
    let mut expected_scope = vec![w.mu_eff_var, w.u_zs_var];
    collect_expr_vars(pre, w.mu_0, &mut expected_scope);
    collect_expr_vars(pre, w.tau_0, &mut expected_scope);
    collect_expr_vars(pre, w.sigma, &mut expected_scope);
    let expr = extract_raw_marginal_potential(collapsed_f, expected_scope, "Helmert collapse")?;
    let valid_call = matches!(
        post.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Call { kernel, args })
            if kernel.0 == HELMERT_COLLAPSED_PRIOR_KERNEL
                && ((w.non_centered_zs && args.len() == 6 && is_const_real_val(post, args[5], 1.0))
                    || (!w.non_centered_zs && args.len() == 5))
                && is_direct_var_ref(post, args[0], w.mu_eff_var)
                && is_direct_var_ref(post, args[1], w.u_zs_var)
                && args[2] == w.mu_0
                && args[3] == w.tau_0
                && args[4] == w.sigma
    );
    if !valid_call {
        return Err(invalid(
            "collapsed_prior_factor must call helmert.intercept_mean_prior(mu_eff, u_zs, mu_0, tau_0, sigma)"
                .into(),
        ));
    }

    Ok(())
}

/// Checks that `post_e` equals `pre_e` with every additive combination `mu + u[idx]` / `u[idx] + mu`
/// (or `mu + u` / `u + mu`) replaced by `mu_eff + u_zs[idx]` / `u_zs[idx] + mu_eff`, and that
/// neither `mu` nor `u` appears standalone anywhere.
#[allow(clippy::too_many_arguments)]
fn exprs_match_helmert_sum(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_e: ExprId,
    post_e: ExprId,
    mu: VarId,
    u: VarId,
    mu_eff: VarId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
) -> bool {
    let mut visited_odes = Vec::new();
    exprs_match_helmert_sum_inner(
        pre,
        post,
        pre_e,
        post_e,
        mu,
        u,
        mu_eff,
        u_zs,
        scale_opt,
        &mut visited_odes,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn exprs_match_helmert_sum_inner(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_e: ExprId,
    post_e: ExprId,
    mu: VarId,
    u: VarId,
    mu_eff: VarId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
    visited_odes: &mut Vec<u32>,
) -> bool {
    let is_u_use =
        |d: &Density<Constrained>, e: ExprId, target: VarId| -> Option<Option<(DimId, ExprId)>> {
            if is_direct_var_ref(d, e, target) {
                return Some(None);
            }
            if let Some(ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            }) = d.exprs.get(e).map(|n| &n.kind)
                && is_direct_var_ref(d, *source, target)
            {
                return Some(Some((*dim, *index)));
            }
            None
        };
    let unwrap_scaled_u_zs = |e: ExprId| -> Option<ExprId> {
        match scale_opt {
            None => Some(e),
            Some(sig) => {
                let ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                } = &post.exprs.get(e)?.kind
                else {
                    return None;
                };
                if args.len() != 2 {
                    return None;
                }
                if args[0] == sig {
                    Some(args[1])
                } else if args[1] == sig {
                    Some(args[0])
                } else {
                    None
                }
            }
        }
    };

    if let (
        Some(ExprKind::Map {
            op: MapOp::Add,
            args: a1,
        }),
        Some(ExprKind::Map {
            op: MapOp::Add,
            args: a2,
        }),
    ) = (
        pre.exprs.get(pre_e).map(|n| &n.kind),
        post.exprs.get(post_e).map(|n| &n.kind),
    ) && a1.len() == 2
        && a2.len() == 2
    {
        // Check `mu + u[idx] -> mu_eff + [sigma *] u_zs[idx]` (and commuted operand orders).
        let mut check_pair = |m1: ExprId, u1: ExprId, m2: ExprId, u2: ExprId| -> bool {
            if !is_direct_var_ref(pre, m1, mu) || !is_direct_var_ref(post, m2, mu_eff) {
                return false;
            }
            let Some(u2_inner) = unwrap_scaled_u_zs(u2) else {
                return false;
            };
            match (is_u_use(pre, u1, u), is_u_use(post, u2_inner, u_zs)) {
                (Some(None), Some(None)) => true,
                (Some(Some((d1, i1))), Some(Some((d2, i2)))) => {
                    d1 == d2
                        && exprs_match_helmert_sum_inner(
                            pre,
                            post,
                            i1,
                            i2,
                            mu,
                            u,
                            mu_eff,
                            u_zs,
                            scale_opt,
                            visited_odes,
                        )
                }
                _ => false,
            }
        };
        if check_pair(a1[0], a1[1], a2[0], a2[1])
            || check_pair(a1[1], a1[0], a2[1], a2[0])
            || check_pair(a1[0], a1[1], a2[1], a2[0])
            || check_pair(a1[1], a1[0], a2[0], a2[1])
        {
            return true;
        }
    }

    // Standalone reference to `mu` or `u` outside `mu + u[...]` is FORBIDDEN!
    if is_direct_var_ref(pre, pre_e, mu) || is_direct_var_ref(pre, pre_e, u) {
        return false;
    }
    if pre_e == post_e && !expr_refs_var(pre, pre_e, mu) && !expr_refs_var(pre, pre_e, u) {
        return true;
    }
    let (Some(pre_n), Some(post_n)) = (pre.exprs.get(pre_e), post.exprs.get(post_e)) else {
        return false;
    };
    let Some(pairs) = zip_expr_children(&pre_n.kind, &post_n.kind) else {
        return false;
    };
    if let ExprKind::Call { kernel, .. } = &pre_n.kind
        && let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
    {
        let (Some(pre_ode), Some(post_ode)) = (pre.user_ode(ode_id), post.user_ode(ode_id)) else {
            return false;
        };
        if !visited_odes.contains(&ode_id) {
            visited_odes.push(ode_id);
            let rhs_ok = exprs_match_helmert_sum_inner(
                pre,
                post,
                pre_ode.rhs,
                post_ode.rhs,
                mu,
                u,
                mu_eff,
                u_zs,
                scale_opt,
                visited_odes,
            );
            visited_odes.pop();
            if !rhs_ok {
                return false;
            }
        }
    }
    pairs.into_iter().all(|(a, b)| {
        exprs_match_helmert_sum_inner(
            pre,
            post,
            a,
            b,
            mu,
            u,
            mu_eff,
            u_zs,
            scale_opt,
            visited_odes,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn factors_match_helmert_sum(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_f: &Factor,
    post_f: &Factor,
    mu: VarId,
    u: VarId,
    mu_eff: VarId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
) -> bool {
    if pre_f.id != post_f.id || pre_f.plates != post_f.plates {
        return false;
    }
    let check = |a, b| exprs_match_helmert_sum(pre, post, a, b, mu, u, mu_eff, u_zs, scale_opt);
    if !modifiers_match_with_fn(pre_f.modifier.as_ref(), post_f.modifier.as_ref(), &check) {
        return false;
    }
    match (&pre_f.kind, &post_f.kind) {
        (
            FactorKind::Dist {
                family: f1,
                value: v1,
                args: a1,
                role: r1,
            },
            FactorKind::Dist {
                family: f2,
                value: v2,
                args: a2,
                role: r2,
            },
        ) => {
            f1 == f2
                && r1 == r2
                && a1.len() == a2.len()
                && check(*v1, *v2)
                && a1.iter().zip(a2).all(|(&x, &y)| check(x, y))
        }
        (
            FactorKind::Potential {
                expr: e1,
                scope: s1,
                role: r1,
            },
            FactorKind::Potential {
                expr: e2,
                scope: s2,
                role: r2,
            },
        ) => {
            let role_leaks = matches!(
                r1,
                PotentialRole::FlatPrior { target } | PotentialRole::Prior { target, .. }
                    if *target == mu || *target == u
            ) || matches!(
                r1,
                PotentialRole::Observed { is_missing, value }
                    if is_missing.is_some_and(|m| expr_refs_var(pre, m, mu) || expr_refs_var(pre, m, u))
                        || value.is_some_and(|v| expr_refs_var(pre, v, mu) || expr_refs_var(pre, v, u))
            );
            if role_leaks || r1 != r2 || !check(*e1, *e2) {
                return false;
            }
            let touches_collapsed = expr_refs_var(pre, *e1, mu)
                || expr_refs_var(pre, *e1, u)
                || s1.contains(&mu)
                || s1.contains(&u);
            if touches_collapsed {
                let mut expected_scope = Vec::new();
                collect_expr_vars(post, *e2, &mut expected_scope);
                expected_scope.sort_unstable();
                expected_scope.dedup();
                *s2 == expected_scope
            } else {
                s1 == s2
            }
        }
        _ => pre_f == post_f && !factor_refs_var(pre, pre_f, mu) && !factor_refs_var(pre, pre_f, u),
    }
}

/// Verifies [`THEOREM_HELMERT_ZERO_MEAN`] (`NumenomicsPPL.helmert_isoGaussian_factorization`).
#[allow(clippy::too_many_lines)]
pub(super) fn verify_helmert_zero_mean(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &HelmertZeroMeanWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidHelmertZeroMean(msg);

    // 1. Validate `u: real[plate_dim]` in `pre.state_vars` and `plate_dim` cardinality.
    let u_decl = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.group_var)
        .ok_or_else(|| invalid("group_var not found in pre.state_vars".into()))?;
    if u_decl.kind != VarKind::Param
        || u_decl.ty.dtype != Dtype::Real
        || u_decl.ty.support != Support::Real
        || u_decl.ty.dims.as_slice() != [w.plate_dim]
    {
        return Err(invalid(
            "group_var must be unconstrained Param Real[plate_dim]".into(),
        ));
    }
    let plate_decl = pre
        .dims
        .iter()
        .find(|d| d.id == w.plate_dim)
        .ok_or_else(|| invalid("plate_dim not found in pre.dims".into()))?;
    if let numenomics_model::Size::Static(k) = plate_decl.size
        && k < 2
    {
        return Err(invalid(format!(
            "plate_dim `{}` static size {k} < 2 (Helmert zero-mean elimination requires K >= 2)",
            plate_decl.name
        )));
    }
    if support_bounds_ref_var(pre, w.group_var) {
        return Err(invalid("group_var is referenced in support bounds".into()));
    }

    // 2. Verify fresh ID for `u_zs_var`.
    if pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .any(|v| v.id == w.u_zs_var)
    {
        return Err(invalid("u_zs_var ID collides with pre variable".into()));
    }

    // 3. Verify isotropic zero-mean Gaussian prior `u[g] ~ normal(0, sigma)`.
    let u_prior = find_factor(&pre.factors, w.group_prior_factor)
        .ok_or_else(|| CertError::InvalidPriorFactor("group prior factor not found".into()))?;
    match &u_prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if u_prior.modifier.is_none()
            && u_prior.plates.as_slice() == [w.plate_dim]
            && args.len() == 2
            && is_const_real_val(pre, args[0], 0.0)
            && args[1] == w.sigma
            && is_plate_gather(pre, *value, w.group_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "group prior must be unmodified plated Latent Normal(0, sigma) on group_var".into(),
            ));
        }
    }

    // 4. Scalar, plate-free, acyclic, and algebraically positive `sigma`.
    if expr_refs_var(pre, w.sigma, w.group_var)
        || expr_has_free_plate_index(pre, w.sigma)
        || !is_scalar_expr_in_density(pre, w.sigma)
    {
        return Err(invalid(
            "prior scale sigma must be scalar, plate-free, and independent of group_var".into(),
        ));
    }
    if !is_algebraically_positive(pre, w.sigma) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.sigma));
    }

    // 5. Frame preservation & `post.state_vars` replacement.
    ensure_frame_preserved(pre, post, FrameDetVars::VerifiedByPass, invalid)?;
    if post.state_vars.len() != pre.state_vars.len() {
        return Err(CertError::SurvivingStateMismatch);
    }
    let pre_names: BTreeSet<&str> = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .chain(&pre.deterministic_vars)
        .map(|v| v.name.as_str())
        .collect();
    let mut found_u_zs = false;
    for (pre_v, post_v) in pre.state_vars.iter().zip(&post.state_vars) {
        if pre_v.id == w.group_var {
            if post_v.id != w.u_zs_var
                || post_v.kind != VarKind::Param
                || post_v.ty.dtype != Dtype::Real
                || post_v.ty.support != Support::ZeroSum(w.plate_dim)
                || post_v.ty.stage != Stage::Param
                || post_v.ty.dims.as_slice() != [w.plate_dim]
                || post_v.init.is_some()
                || post_v.name.trim().is_empty()
                || pre_names.contains(post_v.name.as_str())
            {
                return Err(invalid(
                    "invalid u_zs replacement state variable (must have Support::ZeroSum(plate_dim))"
                        .into(),
                ));
            }
            found_u_zs = true;
        } else if pre_v != post_v {
            return Err(CertError::SurvivingStateMismatch);
        }
    }
    if !found_u_zs {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 6. Verify user ODEs, deterministic variables, and surviving factors never leak deleted `u`
    //    and only reference `u` strictly through centered `u - mean(u)`.
    for ode in &pre.user_odes {
        if expr_refs_var(pre, ode.rhs, w.group_var) {
            return Err(invalid(
                "user ODE RHS references collapsed zero-mean group variable".into(),
            ));
        }
    }
    for ode in &post.user_odes {
        if expr_refs_var(post, ode.rhs, w.group_var) {
            return Err(invalid(
                "post user ODE RHS references deleted zero-mean group variable".into(),
            ));
        }
    }
    for alg in &pre.user_algebras {
        if expr_refs_var(pre, alg.residual, w.group_var) {
            return Err(invalid(
                "user algebra residual references collapsed zero-mean group variable".into(),
            ));
        }
    }
    for alg in &post.user_algebras {
        if expr_refs_var(post, alg.residual, w.group_var) {
            return Err(invalid(
                "post user algebra residual references deleted zero-mean group variable".into(),
            ));
        }
    }
    if post.deterministic_vars.len() != pre.deterministic_vars.len() {
        return Err(invalid(
            "deterministic_vars count must be preserved by Helmert zero-mean elimination".into(),
        ));
    }
    let scale_opt = w.non_centered_zs.then_some(w.sigma);
    let mut saw_centered = false;
    for (pre_d, post_d) in pre.deterministic_vars.iter().zip(&post.deterministic_vars) {
        if pre_d.id != post_d.id
            || pre_d.name != post_d.name
            || pre_d.kind != post_d.kind
            || pre_d.ty != post_d.ty
        {
            return Err(invalid(
                "deterministic variable metadata altered during Helmert zero-mean elimination"
                    .into(),
            ));
        }
        match (pre_d.init, post_d.init) {
            (None, None) => {}
            (Some(a), Some(b))
                if exprs_match_helmert_zero_mean(
                    pre,
                    post,
                    a,
                    b,
                    w.group_var,
                    w.plate_dim,
                    w.u_zs_var,
                    scale_opt,
                    &mut saw_centered,
                ) => {}
            _ => {
                return Err(invalid(
                    "deterministic variable uses group_var outside centered `u - mean(u)`".into(),
                ));
            }
        }
    }

    ensure_fresh_factor_id(pre, w.collapsed_prior_factor, "collapsed_prior_factor")?;
    if post.factors.len() != pre.factors.len() {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for Helmert zero-mean elimination".into(),
        ));
    }
    for pre_f in &pre.factors {
        if pre_f.id == w.group_prior_factor {
            continue;
        }
        let Some(post_f) = find_factor(&post.factors, pre_f.id) else {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing in post",
                pre_f.id
            )));
        };
        if !factors_match_helmert_zero_mean(
            pre,
            post,
            pre_f,
            post_f,
            w.group_var,
            w.plate_dim,
            w.u_zs_var,
            scale_opt,
            &mut saw_centered,
        ) {
            return Err(invalid(format!(
                "factor {:?} uses group_var outside centered `u - mean(u)`",
                pre_f.id
            )));
        }
    }
    if !saw_centered {
        return Err(invalid(
            "group_var has no centered `u - mean(u)` uses in deterministics or factors".into(),
        ));
    }

    let collapsed_f = find_factor(&post.factors, w.collapsed_prior_factor).ok_or_else(|| {
        CertError::InvalidPostFactors("collapsed_prior_factor not found in post.factors".into())
    })?;
    let mut expected_scope = vec![w.u_zs_var];
    collect_expr_vars(pre, w.sigma, &mut expected_scope);
    let expr =
        extract_raw_marginal_potential(collapsed_f, expected_scope, "Helmert zero-mean prior")?;
    let valid_call = matches!(
        post.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Call { kernel, args })
            if kernel.0 == HELMERT_ZERO_MEAN_PRIOR_KERNEL
                && ((w.non_centered_zs && args.len() == 3 && is_const_real_val(post, args[2], 1.0))
                    || (!w.non_centered_zs && args.len() == 2))
                && is_direct_var_ref(post, args[0], w.u_zs_var)
                && args[1] == w.sigma
    );
    if !valid_call {
        return Err(invalid(
            "collapsed_prior_factor must call helmert.zero_mean_prior(u_zs, sigma[, 1.0])".into(),
        ));
    }

    Ok(())
}

fn is_scalar_expr_in_density(d: &Density<Constrained>, expr: ExprId) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom { atom, dims } => {
            if !dims.is_empty() {
                return false;
            }
            match atom {
                Atom::Const(_) | Atom::PlateIndex(_) => true,
                Atom::Ref(vid) => d
                    .state_vars
                    .iter()
                    .chain(&d.data_vars)
                    .chain(&d.deterministic_vars)
                    .find(|v| v.id == *vid)
                    .is_some_and(|v| v.ty.dims.is_empty()),
                Atom::Fill { .. } => false,
            }
        }
        ExprKind::Map { args, .. } => args.iter().all(|&a| is_scalar_expr_in_density(d, a)),
        _ => false,
    }
}

fn is_sum_of_var_over_dim(
    d: &Density<Constrained>,
    expr: ExprId,
    u: VarId,
    plate_dim: DimId,
) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Reduce {
            op: ReduceOp::Sum,
            arg,
            dims,
        }) if dims.as_slice() == [plate_dim] && is_direct_var_ref(d, *arg, u)
    )
}

fn is_plate_dim_len_expr(d: &Density<Constrained>, expr: ExprId, plate_dim: DimId) -> bool {
    let Some(dim_decl) = d.dims.iter().find(|dim| dim.id == plate_dim) else {
        return false;
    };
    if let numenomics_model::Size::Static(k) = dim_decl.size
        && k >= 2
    {
        #[allow(clippy::cast_precision_loss)]
        let kf = k as f64;
        if is_const_real_val(d, expr, kf) {
            return true;
        }
    }
    if let Some(ExprKind::Reduce {
        op: ReduceOp::Sum,
        arg,
        dims,
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && dims.as_slice() == [plate_dim]
        && matches!(
            d.exprs.get(*arg).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Real(v),
                },
                dims: fdims,
            }) if fdims.as_slice() == [plate_dim] && v.to_bits() == 1.0_f64.to_bits()
        )
    {
        return true;
    }
    if let Some(ExprKind::Reduce {
        op: ReduceOp::Sum,
        arg,
        dims,
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && dims.as_slice() == [plate_dim]
        && matches!(
            d.exprs.get(*arg).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Int(1),
                },
                dims: fdims,
            }) if fdims.as_slice() == [plate_dim]
        )
    {
        return true;
    }
    false
}

fn is_mean_of_var_over_dim(
    d: &Density<Constrained>,
    expr: ExprId,
    u: VarId,
    plate_dim: DimId,
) -> bool {
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Reduce {
            op: ReduceOp::Mean,
            arg,
            dims,
        } => dims.as_slice() == [plate_dim] && is_direct_var_ref(d, *arg, u),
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
            let is_inv_k = |e: ExprId| -> bool {
                matches!(
                    d.exprs.get(e).map(|n| &n.kind),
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

/// Extracts `(opt_gather_index, is_negated)` if `expr` is `u - mean(u)`, `u[idx] - mean(u)`,
/// `u + (-mean(u))`, `(-mean(u)) + u`, or negated `mean(u) - u[idx]`.
#[allow(clippy::option_option)]
fn extract_centered_diff_node(
    d: &Density<Constrained>,
    expr: ExprId,
    u: VarId,
    plate_dim: DimId,
) -> Option<(Option<ExprId>, bool)> {
    let is_u_or_gather = |e: ExprId| -> Option<Option<ExprId>> {
        if is_direct_var_ref(d, e, u) {
            return Some(None);
        }
        if let Some(ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        }) = d.exprs.get(e).map(|n| &n.kind)
            && *dim == plate_dim
            && is_direct_var_ref(d, *source, u)
        {
            return Some(Some(*index));
        }
        None
    };
    let is_neg_mean = |e: ExprId| -> bool {
        matches!(
            d.exprs.get(e).map(|n| &n.kind),
            Some(ExprKind::Map {
                op: MapOp::Neg,
                args,
            }) if args.len() == 1 && is_mean_of_var_over_dim(d, args[0], u, plate_dim)
        )
    };
    match &d.exprs.get(expr)?.kind {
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

#[allow(clippy::too_many_arguments)]
fn exprs_match_helmert_zero_mean(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_e: ExprId,
    post_e: ExprId,
    u: VarId,
    plate_dim: DimId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
    saw_centered: &mut bool,
) -> bool {
    let mut visited_odes = Vec::new();
    exprs_match_helmert_zero_mean_inner(
        pre,
        post,
        pre_e,
        post_e,
        u,
        plate_dim,
        u_zs,
        scale_opt,
        saw_centered,
        &mut visited_odes,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn exprs_match_helmert_zero_mean_inner(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_e: ExprId,
    post_e: ExprId,
    u: VarId,
    plate_dim: DimId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
    saw_centered: &mut bool,
    visited_odes: &mut Vec<u32>,
) -> bool {
    let unwrap_scaled_u_zs = |e: ExprId| -> Option<ExprId> {
        match scale_opt {
            None => Some(e),
            Some(sig) => {
                let ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                } = &post.exprs.get(e)?.kind
                else {
                    return None;
                };
                if args.len() != 2 {
                    return None;
                }
                if args[0] == sig {
                    Some(args[1])
                } else if args[1] == sig {
                    Some(args[0])
                } else {
                    None
                }
            }
        }
    };

    if let Some((idx_opt, is_negated)) = extract_centered_diff_node(pre, pre_e, u, plate_dim) {
        let target_post = if is_negated {
            let Some(ExprKind::Map {
                op: MapOp::Neg,
                args,
            }) = post.exprs.get(post_e).map(|n| &n.kind)
            else {
                return false;
            };
            if args.len() != 1 {
                return false;
            }
            args[0]
        } else {
            post_e
        };
        let Some(u2_inner) = unwrap_scaled_u_zs(target_post) else {
            return false;
        };
        let matched = match idx_opt {
            None => is_direct_var_ref(post, u2_inner, u_zs),
            Some(i1) => match post.exprs.get(u2_inner).map(|n| &n.kind) {
                Some(ExprKind::Gather {
                    source,
                    dim,
                    axis: 0,
                    index: i2,
                }) if *dim == plate_dim && is_direct_var_ref(post, *source, u_zs) => {
                    exprs_match_helmert_zero_mean_inner(
                        pre,
                        post,
                        i1,
                        *i2,
                        u,
                        plate_dim,
                        u_zs,
                        scale_opt,
                        saw_centered,
                        visited_odes,
                    )
                }
                _ => false,
            },
        };
        if matched {
            *saw_centered = true;
        }
        return matched;
    }

    // Standalone reference to `u` (or stray `u_zs`) outside `u - mean(u)` is FORBIDDEN,
    // strictly by `VarId` regardless of `dims` metadata!
    let is_any_var_ref = |d: &Density<Constrained>, e: ExprId, target: VarId| -> bool {
        matches!(
            d.exprs.get(e).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::Ref(v),
                ..
            }) if *v == target
        )
    };
    if is_any_var_ref(pre, pre_e, u)
        || is_any_var_ref(post, post_e, u)
        || is_any_var_ref(post, post_e, u_zs)
    {
        return false;
    }
    let (Some(pre_n), Some(post_n)) = (pre.exprs.get(pre_e), post.exprs.get(post_e)) else {
        return false;
    };
    let Some(pairs) = zip_expr_children(&pre_n.kind, &post_n.kind) else {
        return false;
    };
    if let ExprKind::Call { kernel, .. } = &pre_n.kind
        && let Some((_, ode_id)) = numenomics_model::parse_user_ode_kernel(&kernel.0)
    {
        let (Some(pre_ode), Some(post_ode)) = (pre.user_ode(ode_id), post.user_ode(ode_id)) else {
            return false;
        };
        if !visited_odes.contains(&ode_id) {
            visited_odes.push(ode_id);
            let rhs_ok = exprs_match_helmert_zero_mean_inner(
                pre,
                post,
                pre_ode.rhs,
                post_ode.rhs,
                u,
                plate_dim,
                u_zs,
                scale_opt,
                saw_centered,
                visited_odes,
            );
            visited_odes.pop();
            if !rhs_ok {
                return false;
            }
        }
    }
    pairs.into_iter().all(|(a, b)| {
        exprs_match_helmert_zero_mean_inner(
            pre,
            post,
            a,
            b,
            u,
            plate_dim,
            u_zs,
            scale_opt,
            saw_centered,
            visited_odes,
        )
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn factors_match_helmert_zero_mean(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    pre_f: &Factor,
    post_f: &Factor,
    u: VarId,
    plate_dim: DimId,
    u_zs: VarId,
    scale_opt: Option<ExprId>,
    saw_centered: &mut bool,
) -> bool {
    if pre_f.id != post_f.id || pre_f.plates != post_f.plates {
        return false;
    }
    let mut check_mod = |a, b| {
        exprs_match_helmert_zero_mean(pre, post, a, b, u, plate_dim, u_zs, scale_opt, saw_centered)
    };
    if !modifiers_match_with_fn_mut(
        pre_f.modifier.as_ref(),
        post_f.modifier.as_ref(),
        &mut check_mod,
    ) {
        return false;
    }
    match (&pre_f.kind, &post_f.kind) {
        (
            FactorKind::Dist {
                family: f1,
                value: v1,
                args: a1,
                role: r1,
            },
            FactorKind::Dist {
                family: f2,
                value: v2,
                args: a2,
                role: r2,
            },
        ) => {
            f1 == f2
                && r1 == r2
                && a1.len() == a2.len()
                && exprs_match_helmert_zero_mean(
                    pre,
                    post,
                    *v1,
                    *v2,
                    u,
                    plate_dim,
                    u_zs,
                    scale_opt,
                    saw_centered,
                )
                && a1.iter().zip(a2).all(|(&x, &y)| {
                    exprs_match_helmert_zero_mean(
                        pre,
                        post,
                        x,
                        y,
                        u,
                        plate_dim,
                        u_zs,
                        scale_opt,
                        saw_centered,
                    )
                })
        }
        (
            FactorKind::Potential {
                expr: e1,
                scope: s1,
                role: r1,
            },
            FactorKind::Potential {
                expr: e2,
                scope: s2,
                role: r2,
            },
        ) => {
            let role_leaks = matches!(
                r1,
                PotentialRole::FlatPrior { target } | PotentialRole::Prior { target, .. }
                    if *target == u
            ) || matches!(
                r1,
                PotentialRole::Observed { is_missing, value }
                    if is_missing.is_some_and(|m| expr_refs_var(pre, m, u))
                        || value.is_some_and(|v| expr_refs_var(pre, v, u))
            );
            if role_leaks
                || r1 != r2
                || !exprs_match_helmert_zero_mean(
                    pre,
                    post,
                    *e1,
                    *e2,
                    u,
                    plate_dim,
                    u_zs,
                    scale_opt,
                    saw_centered,
                )
            {
                return false;
            }
            let touches_collapsed = expr_refs_var(pre, *e1, u) || s1.contains(&u);
            if touches_collapsed {
                let mut expected_scope = Vec::new();
                collect_expr_vars(post, *e2, &mut expected_scope);
                expected_scope.sort_unstable();
                expected_scope.dedup();
                *s2 == expected_scope
            } else {
                s1 == s2
            }
        }
        _ => pre_f == post_f && !factor_refs_var(pre, pre_f, u),
    }
}

fn modifiers_match_with_fn_mut(
    pre_m: Option<&DistModifier>,
    post_m: Option<&DistModifier>,
    check: &mut impl FnMut(ExprId, ExprId) -> bool,
) -> bool {
    match (pre_m, post_m) {
        (None, None) => true,
        (Some(DistModifier::Trunc(a)), Some(DistModifier::Trunc(b)))
        | (Some(DistModifier::Cens(a)), Some(DistModifier::Cens(b))) => {
            let lo_ok = match (a.lo, b.lo) {
                (None, None) => true,
                (Some(x), Some(y)) => check(x, y),
                _ => false,
            };
            let hi_ok = match (a.hi, b.hi) {
                (None, None) => true,
                (Some(x), Some(y)) => check(x, y),
                _ => false,
            };
            lo_ok && hi_ok
        }
        (Some(DistModifier::Weight(a)), Some(DistModifier::Weight(b)))
        | (Some(DistModifier::Mi { is_missing: a }), Some(DistModifier::Mi { is_missing: b })) => {
            check(*a, *b)
        }
        (Some(DistModifier::Chain(a)), Some(DistModifier::Chain(b))) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(x, y)| modifiers_match_with_fn_mut(Some(x), Some(y), check))
        }
        _ => false,
    }
}
