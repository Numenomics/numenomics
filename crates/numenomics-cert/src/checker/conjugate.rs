//! Pass 4 non-Gaussian conjugate marginalization (`NonGaussianConjugate`) verifier
//! covering Beta-Binomial, Gamma-Poisson, and Dirichlet-Multinomial families.

use super::expr_walk::{
    collect_expr_vars, const_real_value, dynamic_expr_is_scalar_in_plate,
    dynamic_expr_plate_indices_subset, expr_refs_var, factor_refs_var, is_const_real_val,
    is_direct_var_ref, is_finite_expr_cert, is_plate_gather, is_strictly_data_mask_opt,
    matches_indexed_ref, support_bounds_ref_var,
};
use super::frame::{
    CertError, ExpectedDynamicCallArg, FrameDetVars, ensure_frame_preserved,
    ensure_fresh_factor_id, extract_raw_marginal_potential, find_factor,
    verify_pruned_det_vars_no_leaks,
};
use crate::cert::{ConjugateFamily, ConjugateObsAccess, NonGaussianConjugateWitness, ObsIndexSpec};
use numenomics_model::{
    Atom, Constrained, Density, DimId, DistFamily, DistModifier, Dtype, ExprId, ExprKind, FactorId,
    FactorKind, FactorRole, Literal, MapOp, ReduceOp, Size, Stage, Support, VarId, VarKind,
};
use std::collections::BTreeSet;

#[allow(clippy::too_many_lines)]
pub(super) fn verify_non_gaussian_conjugate(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &NonGaussianConjugateWitness,
) -> Result<(), CertError> {
    let invalid = |msg: String| CertError::InvalidConjugate(msg);
    ensure_frame_preserved(pre, post, FrameDetVars::Pruned(&w.pruned_det_vars), invalid)?;
    if w.obs_factors.is_empty() {
        return Err(invalid(
            "non-Gaussian conjugate witness requires at least one observation factor".into(),
        ));
    }

    // 1. Validate eliminated latent variable shape and exact natural support.
    let var = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not found in pre.state_vars".into())
        })?;
    if var.ty.dtype != Dtype::Real {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "conjugate latent variable must have Dtype::Real".into(),
        ));
    }
    if let Some(pdim) = w.plate_dim
        && !pre.dims.iter().any(|d| d.id == pdim)
    {
        return Err(invalid("plate_dim not found in pre.dims".into()));
    }
    match w.family {
        ConjugateFamily::BetaBinomial => {
            if w.event_dim.is_some() {
                return Err(invalid("BetaBinomial must have event_dim = None".into()));
            }
            let expected_dims: Vec<DimId> = w.plate_dim.into_iter().collect();
            if var.ty.dims != expected_dims {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Beta latent dims do not match plate_dim".into(),
                ));
            }
            let valid_unit = matches!(
                var.ty.support,
                Support::Interval(lo, hi)
                    if is_const_real_val(pre, lo, 0.0) && is_const_real_val(pre, hi, 1.0)
            );
            if !valid_unit {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Beta latent must have exact natural support Interval(0, 1)".into(),
                ));
            }
        }
        ConjugateFamily::GammaPoisson => {
            if w.event_dim.is_some() {
                return Err(invalid("GammaPoisson must have event_dim = None".into()));
            }
            let expected_dims: Vec<DimId> = w.plate_dim.into_iter().collect();
            if var.ty.dims != expected_dims {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Gamma latent dims do not match plate_dim".into(),
                ));
            }
            let valid_pos =
                matches!(var.ty.support, Support::Lower(lo) if is_const_real_val(pre, lo, 0.0));
            if !valid_pos {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Gamma latent must have exact natural support Lower(0)".into(),
                ));
            }
        }
        ConjugateFamily::DirichletMultinomial => {
            let Some(k_dim) = w.event_dim else {
                return Err(invalid(
                    "DirichletMultinomial requires event_dim = Some(K)".into(),
                ));
            };
            if !pre
                .dims
                .iter()
                .any(|d| d.id == k_dim && !matches!(d.size, numenomics_model::Size::Static(0)))
            {
                return Err(invalid(
                    "DirichletMultinomial event_dim missing or zero-sized".into(),
                ));
            }
            let mut expected_dims: Vec<DimId> = w.plate_dim.into_iter().collect();
            expected_dims.push(k_dim);
            if var.ty.dims != expected_dims {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Dirichlet latent dims do not match [plate_dim..., event_dim]".into(),
                ));
            }
            if var.ty.support != Support::Simplex(k_dim) {
                return Err(CertError::InvalidEliminatedVar(
                    w.eliminated_var,
                    "Dirichlet latent must have exact natural support Simplex(K)".into(),
                ));
            }
        }
    }

    // 2. Verify no support bounds leak `eliminated_var`, and every deterministic initializer
    //    referencing `eliminated_var` is explicitly listed in `w.pruned_det_vars` (and every
    //    pruned deterministic variable genuinely references `eliminated_var`).
    if support_bounds_ref_var(pre, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    let pruned_set: BTreeSet<VarId> = w.pruned_det_vars.iter().copied().collect();
    for dv in &pre.deterministic_vars {
        let refs_elim = dv
            .init
            .is_some_and(|init| expr_refs_var(pre, init, w.eliminated_var));
        if refs_elim && !pruned_set.contains(&dv.id) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
        if !refs_elim && pruned_set.contains(&dv.id) {
            return Err(invalid(format!(
                "pruned deterministic var {:?} does not reference eliminated var {:?}",
                dv.id, w.eliminated_var
            )));
        }
    }

    // 3. Validate conjugate prior factor and strict positivity of hyperparameters.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("conjugate prior factor not found".into()))?;
    let expected_prior_plates: Vec<DimId> = w.plate_dim.into_iter().collect();
    if prior.modifier.is_some() || prior.plates != expected_prior_plates {
        return Err(CertError::InvalidPriorFactor(
            "conjugate prior must be unmodified and match plate_dim".into(),
        ));
    }
    let matches_latent_access = |expr: ExprId| match w.plate_dim {
        None => is_direct_var_ref(pre, expr, w.eliminated_var),
        Some(pdim) => is_plate_gather(pre, expr, w.eliminated_var, pdim),
    };
    match (w.family, &prior.kind) {
        (
            ConjugateFamily::BetaBinomial,
            FactorKind::Dist {
                family: DistFamily::Beta,
                value,
                args,
                role: FactorRole::Latent,
            },
        ) if args.len() == 2
            && matches_latent_access(*value)
            && args[0] == w.prior_param1
            && w.prior_param2 == Some(args[1]) => {}
        (
            ConjugateFamily::GammaPoisson,
            FactorKind::Dist {
                family: DistFamily::Gamma,
                value,
                args,
                role: FactorRole::Latent,
            },
        ) if args.len() == 2
            && matches_latent_access(*value)
            && args[0] == w.prior_param1
            && w.prior_param2 == Some(args[1]) => {}
        (
            ConjugateFamily::DirichletMultinomial,
            FactorKind::Dist {
                family: DistFamily::Dirichlet,
                value,
                args,
                role: FactorRole::Latent,
            },
        ) if args.len() == 1
            && matches_latent_access(*value)
            && args[0] == w.prior_param1
            && w.prior_param2.is_none() => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "prior factor does not match conjugate family and witness params".into(),
            ));
        }
    }
    if expr_refs_var(pre, w.prior_param1, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    if !is_strictly_positive_conjugate(pre, w.prior_param1, 0) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.prior_param1));
    }
    if !dynamic_expr_plate_indices_subset(pre, w.prior_param1, w.plate_dim, 0) {
        return Err(CertError::InvalidPriorFactor(
            "conjugate prior_param1 references foreign plate index".into(),
        ));
    }
    if let Some(p2) = w.prior_param2 {
        if expr_refs_var(pre, p2, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
        if !is_strictly_positive_conjugate(pre, p2, 0) {
            return Err(CertError::UnprovedPositiveDefiniteness(p2));
        }
        if !dynamic_expr_plate_indices_subset(pre, p2, w.plate_dim, 0) {
            return Err(CertError::InvalidPriorFactor(
                "conjugate prior_param2 references foreign plate index".into(),
            ));
        }
    }

    // 4. Validate every absorbed conjugate observation factor.
    let mut elim_factor_set: BTreeSet<FactorId> = BTreeSet::new();
    elim_factor_set.insert(w.prior_factor_id);

    for obs in &w.obs_factors {
        if !elim_factor_set.insert(obs.factor_id) {
            return Err(invalid(
                "duplicate or colliding obs factor_id in NonGaussianConjugateWitness".into(),
            ));
        }
        let factor = find_factor(&pre.factors, obs.factor_id).ok_or_else(|| {
            CertError::InvalidObsFactor("conjugate observation factor not found".into())
        })?;
        let obs_plate: Option<DimId> = match obs.access {
            ConjugateObsAccess::Shared { obs_dim } => {
                if w.plate_dim.is_some() {
                    return Err(CertError::InvalidObsFactor(
                        "Shared access requires unplated conjugate latent".into(),
                    ));
                }
                if let Some(od) = obs_dim
                    && !pre.dims.iter().any(|d| d.id == od)
                {
                    return Err(CertError::InvalidObsFactor(
                        "obs_dim not found in pre.dims".into(),
                    ));
                }
                obs_dim
            }
            ConjugateObsAccess::DirectPlate => {
                let Some(pdim) = w.plate_dim else {
                    return Err(CertError::InvalidObsFactor(
                        "DirectPlate access requires plated conjugate latent".into(),
                    ));
                };
                Some(pdim)
            }
            ConjugateObsAccess::IndexedMap {
                obs_dim,
                index_map_var,
            } => {
                let Some(pdim) = w.plate_dim else {
                    return Err(CertError::InvalidObsFactor(
                        "IndexedMap access requires plated conjugate latent".into(),
                    ));
                };
                if !pre.data_vars.iter().any(|v| {
                    v.id == index_map_var
                        && v.ty.dtype == Dtype::Index(pdim)
                        && v.ty.dims.as_slice() == [obs_dim]
                        && matches!(v.ty.stage, Stage::Static | Stage::Data)
                }) {
                    return Err(CertError::InvalidObsFactor(
                        "conjugate IndexedMap requires validated Stage::Data Index(plate_dim)[obs_dim]"
                            .into(),
                    ));
                }
                Some(obs_dim)
            }
            ConjugateObsAccess::UnitDesignCol {
                obs_dim,
                design_var,
                transposed,
            } => {
                if !matches!(
                    w.family,
                    ConjugateFamily::BetaBinomial | ConjugateFamily::GammaPoisson
                ) {
                    return Err(CertError::InvalidObsFactor(
                        "UnitDesignCol access is only valid for BetaBinomial and GammaPoisson"
                            .into(),
                    ));
                }
                let Some(pdim) = w.plate_dim else {
                    return Err(CertError::InvalidObsFactor(
                        "UnitDesignCol access requires plated conjugate latent".into(),
                    ));
                };
                if pre
                    .dims
                    .iter()
                    .find(|d| d.id == pdim)
                    .is_some_and(|d| matches!(d.size, Size::Static(k) if k != 1))
                {
                    return Err(CertError::InvalidObsFactor(
                        "UnitDesignCol requires plate_dim size 1".into(),
                    ));
                }
                if !pre.dims.iter().any(|d| d.id == obs_dim) {
                    return Err(CertError::InvalidObsFactor(
                        "UnitDesignCol obs_dim not found in pre.dims".into(),
                    ));
                }
                let expected_dims = if transposed {
                    [pdim, obs_dim]
                } else {
                    [obs_dim, pdim]
                };
                if !is_strictly_data_2d_design(pre, design_var, expected_dims) {
                    return Err(CertError::InvalidObsFactor(
                        "UnitDesignCol requires Stage::Data Real 2D design matrix matching dims"
                            .into(),
                    ));
                }
                Some(obs_dim)
            }
        };
        match (obs.missing_mask, &factor.modifier) {
            (None, None) => {}
            (Some(mask_expr), Some(DistModifier::Mi { is_missing }))
                if *is_missing == mask_expr =>
            {
                if expr_refs_var(pre, mask_expr, w.eliminated_var) {
                    return Err(CertError::LeakedVariableReference(w.eliminated_var));
                }
                if !is_strictly_data_mask_opt(pre, mask_expr, obs_plate)
                    || !dynamic_expr_is_scalar_in_plate(pre, mask_expr, obs_plate, 0)
                {
                    return Err(CertError::InvalidObsFactor(
                        "conjugate missing_mask must be a scalar Stage::Data Bool/Int expression (no state_vars, no foreign plate indices)"
                            .into(),
                    ));
                }
            }
            _ => {
                return Err(CertError::InvalidObsFactor(
                    "conjugate observation modifier does not match witness missing_mask".into(),
                ));
            }
        }
        let expected_obs_plates: Vec<DimId> = obs_plate.into_iter().collect();
        if factor.plates != expected_obs_plates {
            return Err(CertError::InvalidObsFactor(
                "conjugate observation factor plates do not match access".into(),
            ));
        }

        let mut expected_obs_dims = expected_obs_plates.clone();
        if let Some(k_dim) = w.event_dim {
            expected_obs_dims.push(k_dim);
        }
        if !pre.data_vars.iter().any(|v| {
            v.id == obs.obs_var
                && matches!(v.ty.dtype, Dtype::Int | Dtype::Real)
                && v.ty.dims == expected_obs_dims
                && matches!(v.ty.stage, Stage::Static | Stage::Data)
        }) {
            return Err(CertError::InvalidObsFactor(
                "conjugate obs_var must be Stage::Data count array matching observation dims"
                    .into(),
            ));
        }

        let matches_obs_value = |expr: ExprId| match obs_plate {
            None => is_direct_var_ref(pre, expr, obs.obs_var),
            Some(od) => is_plate_gather(pre, expr, obs.obs_var, od),
        };
        let matches_latent_obs = |expr: ExprId| match obs.access {
            ConjugateObsAccess::Shared { .. } => is_direct_var_ref(pre, expr, w.eliminated_var),
            ConjugateObsAccess::DirectPlate => w
                .plate_dim
                .is_some_and(|pdim| is_plate_gather(pre, expr, w.eliminated_var, pdim)),
            ConjugateObsAccess::IndexedMap {
                obs_dim,
                index_map_var,
            } => w.plate_dim.is_some_and(|pdim| {
                matches_indexed_ref(
                    pre,
                    expr,
                    w.eliminated_var,
                    pdim,
                    &ObsIndexSpec::IndexedMap {
                        obs_dim,
                        index_map_var,
                    },
                )
            }),
            ConjugateObsAccess::UnitDesignCol {
                obs_dim,
                design_var,
                transposed,
            } => w.plate_dim.is_some_and(|pdim| {
                matches_unit_design_col_obs(
                    pre,
                    expr,
                    w.eliminated_var,
                    pdim,
                    obs_dim,
                    design_var,
                    transposed,
                    &pruned_set,
                )
            }),
        };

        match (w.family, &factor.kind) {
            (
                ConjugateFamily::BetaBinomial,
                FactorKind::Dist {
                    family: DistFamily::Binomial,
                    value,
                    args,
                    role: FactorRole::Observed,
                },
            ) if args.len() == 2 && matches_obs_value(*value) => {
                let Some(n_expr) = obs.aux_expr else {
                    return Err(CertError::InvalidObsFactor(
                        "BetaBinomial observation requires aux_expr = Some(n)".into(),
                    ));
                };
                if args[0] != n_expr || !matches_latent_obs(args[1]) {
                    return Err(CertError::InvalidObsFactor(
                        "BetaBinomial observation must be binomial(n, p)".into(),
                    ));
                }
                if !is_strictly_data_expr_in_plate(pre, n_expr, obs_plate) {
                    return Err(CertError::InvalidObsFactor(
                        "BetaBinomial trial count n must be Stage::Data/Static scalar in obs plate"
                            .into(),
                    ));
                }
            }
            (
                ConjugateFamily::GammaPoisson,
                FactorKind::Dist {
                    family: DistFamily::Poisson,
                    value,
                    args,
                    role: FactorRole::Observed,
                },
            ) if args.len() == 1 && matches_obs_value(*value) => {
                let rate_expr = args[0];
                match obs.aux_expr {
                    None => {
                        if !matches_latent_obs(rate_expr) {
                            return Err(CertError::InvalidObsFactor(
                                "GammaPoisson observation without exposure must be poisson(lam)"
                                    .into(),
                            ));
                        }
                    }
                    Some(exp_expr) => {
                        let mul_ok = matches!(
                            pre.exprs.get(rate_expr).map(|n| &n.kind),
                            Some(ExprKind::Map {
                                op: MapOp::Mul,
                                args: margs,
                            }) if margs.len() == 2
                                && ((margs[0] == exp_expr && matches_latent_obs(margs[1]))
                                    || (margs[1] == exp_expr && matches_latent_obs(margs[0])))
                        );
                        if !mul_ok {
                            return Err(CertError::InvalidObsFactor(
                                "GammaPoisson observation with exposure must be poisson(e * lam)"
                                    .into(),
                            ));
                        }
                        if !is_strictly_data_expr_in_plate(pre, exp_expr, obs_plate)
                            || expr_is_negative_const(pre, exp_expr)
                        {
                            return Err(CertError::InvalidObsFactor(
                                "GammaPoisson exposure must be non-negative Stage::Data/Static scalar"
                                    .into(),
                            ));
                        }
                    }
                }
            }
            (
                ConjugateFamily::DirichletMultinomial,
                FactorKind::Dist {
                    family: DistFamily::Multinomial,
                    value,
                    args,
                    role: FactorRole::Observed,
                },
            ) if args.len() == 1
                && obs.aux_expr.is_none()
                && matches_obs_value(*value)
                && matches_latent_obs(args[0]) => {}
            _ => {
                return Err(CertError::InvalidObsFactor(
                    "observation factor does not match conjugate family and witness".into(),
                ));
            }
        }
    }

    // 5. Verify no other factor in `pre.factors` references `eliminated_var`.
    for factor in &pre.factors {
        if !elim_factor_set.contains(&factor.id) && factor_refs_var(pre, factor, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }

    // 6. Verify `post.state_vars` and `post.factors` + marginal & reconstruct calls.
    let expected_post_state: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_state {
        return Err(CertError::SurvivingStateMismatch);
    }

    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| !elim_factor_set.contains(&f.id))
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for non-Gaussian conjugate elimination".into(),
        ));
    }
    for f in surviving_pre {
        if !post.factors.iter().any(|pf| pf == f) {
            return Err(CertError::InvalidPostFactors(format!(
                "surviving factor {:?} missing or altered in post",
                f.id
            )));
        }
    }
    let marginal = find_factor(&post.factors, w.marginal_factor_id).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor_id not found in post.factors".into())
    })?;

    let mut expected_scope = Vec::new();
    let mut expected_args = Vec::new();
    collect_expr_vars(pre, w.prior_param1, &mut expected_scope);
    expected_args.push(ExpectedDynamicCallArg::ExactExpr(w.prior_param1));
    if let Some(p2) = w.prior_param2 {
        collect_expr_vars(pre, p2, &mut expected_scope);
        expected_args.push(ExpectedDynamicCallArg::ExactExpr(p2));
    }
    for obs in &w.obs_factors {
        expected_args.push(ExpectedDynamicCallArg::ObsVarRef(obs.obs_var));
        if let Some(aux) = obs.aux_expr {
            collect_expr_vars(pre, aux, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(aux));
        }
        if let ConjugateObsAccess::IndexedMap { index_map_var, .. } = obs.access {
            expected_args.push(ExpectedDynamicCallArg::ObsVarRef(index_map_var));
        }
        if let ConjugateObsAccess::UnitDesignCol { design_var, .. } = obs.access {
            expected_args.push(ExpectedDynamicCallArg::ObsVarRef(design_var));
        }
        if let Some(mask) = obs.missing_mask {
            collect_expr_vars(pre, mask, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(mask));
        }
    }
    expected_scope.retain(|&vid| vid != w.eliminated_var && !pruned_set.contains(&vid));
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "conjugate")?;

    let check_call = |expr_id: ExprId, expected_kernel: &str| {
        post.exprs.get(expr_id).is_some_and(|node| {
            let ExprKind::Call { kernel, args } = &node.kind else {
                return false;
            };
            if kernel.0 != expected_kernel || args.len() != expected_args.len() {
                return false;
            }
            args.iter()
                .zip(&expected_args)
                .all(|(&arg, exp)| match *exp {
                    ExpectedDynamicCallArg::ExactExpr(eid) => arg == eid,
                    ExpectedDynamicCallArg::ObsVarRef(vid) => is_direct_var_ref(post, arg, vid),
                })
        })
    };
    if !check_call(marg_expr, w.family.marginal_kernel()) {
        return Err(CertError::InvalidPostFactors(format!(
            "marginal potential must call `{}` with canonical witness args",
            w.family.marginal_kernel()
        )));
    }
    if !check_call(w.reconstruct_expr, w.family.reconstruct_kernel()) {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_expr must call `{}` with canonical witness args",
            w.family.reconstruct_kernel()
        )));
    }
    if factor_refs_var(post, marginal, w.eliminated_var)
        || expr_refs_var(post, w.reconstruct_expr, w.eliminated_var)
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    verify_pruned_det_vars_no_leaks(post, &[w.eliminated_var], &w.pruned_det_vars)?;
    Ok(())
}

fn is_strictly_data_2d_design(
    d: &Density<Constrained>,
    vid: VarId,
    expected_dims: [DimId; 2],
) -> bool {
    if let Some(dv) = d.data_vars.iter().find(|v| v.id == vid) {
        return dv.kind == VarKind::Data
            && dv.ty.dtype == Dtype::Real
            && dv.ty.dims.as_slice() == expected_dims
            && matches!(dv.ty.stage, Stage::Static | Stage::Data);
    }
    let Some(det) = d.deterministic_vars.iter().find(|v| v.id == vid) else {
        return false;
    };
    det.kind == VarKind::Deterministic
        && det.ty.dtype == Dtype::Real
        && det.ty.dims.as_slice() == expected_dims
        && matches!(det.ty.stage, Stage::Static | Stage::Data)
        && det
            .init
            .is_some_and(|init| is_strictly_data_design_expr(d, init, &mut BTreeSet::new(), 0))
}

fn is_strictly_data_design_expr(
    d: &Density<Constrained>,
    expr: ExprId,
    visiting: &mut BTreeSet<VarId>,
    depth: usize,
) -> bool {
    if depth > 64 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(_) | Atom::Fill { .. },
            ..
        } => true,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if d.state_vars.iter().any(|v| v.id == *vid) {
                return false;
            }
            if d.data_vars
                .iter()
                .any(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
            {
                return true;
            }
            if !visiting.insert(*vid) {
                return false;
            }
            let ok = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                .and_then(|v| v.init)
                .is_some_and(|init| is_strictly_data_design_expr(d, init, visiting, depth + 1));
            visiting.remove(vid);
            ok
        }
        ExprKind::Map { args, .. } => args
            .iter()
            .all(|&a| is_strictly_data_design_expr(d, a, visiting, depth + 1)),
        ExprKind::Gather { source, index, .. } => {
            is_strictly_data_design_expr(d, *source, visiting, depth + 1)
                && is_strictly_data_design_expr(d, *index, visiting, depth + 1)
        }
        ExprKind::Reduce { arg, .. } => is_strictly_data_design_expr(d, *arg, visiting, depth + 1),
        ExprKind::Contract { inputs, .. } => inputs
            .iter()
            .all(|&(e, _)| is_strictly_data_design_expr(d, e, visiting, depth + 1)),
        _ => false,
    }
}

fn is_zero_expr_cert(d: &Density<Constrained>, expr: ExprId, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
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
                Atom::Const(Literal::Int(v))
                | Atom::Fill {
                    value: Literal::Int(v),
                },
            ..
        } => *v == 0,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
            .is_some_and(|init| is_zero_expr_cert(d, init, depth + 1)),
        ExprKind::Gather { source, .. } => is_zero_expr_cert(d, *source, depth + 1),
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => is_zero_expr_cert(d, args[0], depth + 1),
        ExprKind::Map {
            op: MapOp::Add | MapOp::Sub,
            args,
        } if args.len() == 2 => {
            is_zero_expr_cert(d, args[0], depth + 1) && is_zero_expr_cert(d, args[1], depth + 1)
        }
        _ => false,
    }
}

fn strip_zero_and_pruned_aliases(
    d: &Density<Constrained>,
    mut expr: ExprId,
    pruned_set: &BTreeSet<VarId>,
) -> ExprId {
    for _ in 0..32 {
        let Some(node) = d.exprs.get(expr) else {
            break;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                dims,
            } if dims.is_empty() && pruned_set.contains(vid) => {
                if let Some(init) = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid)
                    .and_then(|v| v.init)
                {
                    expr = init;
                    continue;
                }
                break;
            }
            ExprKind::Map {
                op: MapOp::Add,
                args,
            } if args.len() == 2 => {
                if is_zero_expr_cert(d, args[0], 0) {
                    expr = args[1];
                    continue;
                }
                if is_zero_expr_cert(d, args[1], 0) {
                    expr = args[0];
                    continue;
                }
                break;
            }
            ExprKind::Map {
                op: MapOp::Sub,
                args,
            } if args.len() == 2 && is_zero_expr_cert(d, args[1], 0) => {
                expr = args[0];
            }
            _ => break,
        }
    }
    expr
}

fn is_transpose_of_var(d: &Density<Constrained>, expr: ExprId, vid: VarId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Contract { inputs, output })
            if inputs.len() == 1
                && inputs[0].1.len() == 2
                && output.len() == 2
                && inputs[0].1[0] != inputs[0].1[1]
                && output[0] == inputs[0].1[1]
                && output[1] == inputs[0].1[0]
                && is_direct_var_ref(d, inputs[0].0, vid)
    )
}

#[allow(clippy::too_many_arguments)]
fn matches_unit_design_col_vec(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    pdim: DimId,
    design_var: VarId,
    transposed: bool,
    pruned_set: &BTreeSet<VarId>,
) -> bool {
    let inner = strip_zero_and_pruned_aliases(d, expr, pruned_set);
    let Some(node) = d.exprs.get(inner) else {
        return false;
    };
    let is_x_std = |e: ExprId| {
        if transposed {
            is_transpose_of_var(d, e, design_var)
        } else {
            is_direct_var_ref(d, e, design_var)
        }
    };
    let is_x_tr = |e: ExprId| transposed && is_direct_var_ref(d, e, design_var);
    match &node.kind {
        ExprKind::Contract { inputs, output } if inputs.len() == 2 && output.len() == 1 => {
            let out_lbl = output[0];
            let check = |(m_e, m_lbls): &(ExprId, Vec<u8>), (v_e, v_lbls): &(ExprId, Vec<u8>)| {
                if !is_direct_var_ref(d, *v_e, var_id)
                    || m_lbls.len() != 2
                    || v_lbls.len() != 1
                    || m_lbls[0] == m_lbls[1]
                {
                    return false;
                }
                if m_lbls[0] == out_lbl && m_lbls[1] == v_lbls[0] {
                    return is_x_std(*m_e);
                }
                if m_lbls[0] == v_lbls[0] && m_lbls[1] == out_lbl {
                    return is_x_tr(*m_e);
                }
                false
            };
            check(&inputs[0], &inputs[1]) || check(&inputs[1], &inputs[0])
        }
        ExprKind::Reduce {
            op: ReduceOp::Sum,
            dims,
            arg,
        } if dims.as_slice() == [pdim] => {
            let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = d.exprs.get(*arg).map(|n| &n.kind)
            else {
                return false;
            };
            if args.len() != 2 {
                return false;
            }
            let check = |x_e: ExprId, v_e: ExprId| {
                is_direct_var_ref(d, v_e, var_id) && (is_x_std(x_e) || is_x_tr(x_e))
            };
            check(args[0], args[1]) || check(args[1], args[0])
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn matches_unit_design_col_obs(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    pdim: DimId,
    obs_dim: DimId,
    design_var: VarId,
    transposed: bool,
    pruned_set: &BTreeSet<VarId>,
) -> bool {
    let inner = strip_zero_and_pruned_aliases(d, expr, pruned_set);
    let Some(node) = d.exprs.get(inner) else {
        return false;
    };
    let is_obs_idx = |idx: ExprId| {
        matches!(
            d.exprs.get(idx).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == obs_dim
        )
    };
    // Case A: `vec[i]` where `vec` is `(zeros +) X @ b`.
    if let ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    } = &node.kind
        && *dim == obs_dim
        && is_obs_idx(*index)
        && matches_unit_design_col_vec(d, *source, var_id, pdim, design_var, transposed, pruned_set)
    {
        return true;
    }
    let is_design_row = |row_e: ExprId| -> bool {
        let Some(ExprKind::Gather {
            source,
            dim,
            axis,
            index,
        }) = d.exprs.get(row_e).map(|n| &n.kind)
        else {
            return false;
        };
        if *dim != obs_dim || !is_obs_idx(*index) {
            return false;
        }
        if transposed {
            (*axis == 0 && is_transpose_of_var(d, *source, design_var))
                || (*axis == usize::from(pdim == obs_dim)
                    && is_direct_var_ref(d, *source, design_var))
        } else {
            *axis == 0 && is_direct_var_ref(d, *source, design_var)
        }
    };
    // Case B: `X[i] @ b` or `b @ X[i]` or `sum(X[i] * b, pdim)`.
    match &node.kind {
        ExprKind::Contract { inputs, output } if inputs.len() == 2 && output.is_empty() => {
            let check = |(r_e, r_lbls): &(ExprId, Vec<u8>), (v_e, v_lbls): &(ExprId, Vec<u8>)| {
                r_lbls.len() == 1
                    && v_lbls.len() == 1
                    && r_lbls[0] == v_lbls[0]
                    && is_direct_var_ref(d, *v_e, var_id)
                    && is_design_row(*r_e)
            };
            check(&inputs[0], &inputs[1]) || check(&inputs[1], &inputs[0])
        }
        ExprKind::Reduce {
            op: ReduceOp::Sum,
            dims,
            arg,
        } if dims.as_slice() == [pdim] => {
            let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = d.exprs.get(*arg).map(|n| &n.kind)
            else {
                return false;
            };
            if args.len() != 2 {
                return false;
            }
            let check =
                |r_e: ExprId, v_e: ExprId| is_direct_var_ref(d, v_e, var_id) && is_design_row(r_e);
            check(args[0], args[1]) || check(args[1], args[0])
        }
        _ => false,
    }
}

fn expr_const_f64_cert(d: &Density<Constrained>, expr: ExprId) -> Option<f64> {
    const_real_value(d, expr)
}

fn expr_is_negative_const(d: &Density<Constrained>, expr: ExprId) -> bool {
    expr_const_f64_cert(d, expr).is_some_and(|v| v < 0.0)
}

#[derive(Debug, Clone, Copy, Default)]
struct CertSupportBounds {
    lo: Option<f64>,
    hi: Option<f64>,
    /// `true` iff `lo` is enforced as a strict open lower bound by a Pass-6 bijector on a `state_var`.
    lo_open_state: bool,
    /// `true` iff `hi` is enforced as a strict open upper bound by a Pass-6 bijector on a `state_var`.
    hi_open_state: bool,
}

#[allow(clippy::too_many_lines)]
fn expr_support_bounds_cert(
    d: &Density<Constrained>,
    expr: ExprId,
    visited: &mut Vec<VarId>,
    depth: usize,
) -> CertSupportBounds {
    if depth > 32 {
        return CertSupportBounds::default();
    }
    if let Some(c) = expr_const_f64_cert(d, expr) {
        return CertSupportBounds {
            lo: Some(c),
            hi: Some(c),
            lo_open_state: false,
            hi_open_state: false,
        };
    }
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => {
            if let Some(v) = d.state_vars.iter().find(|v| v.id == *vid) {
                return match v.ty.support {
                    Support::Lower(lo) => {
                        let lo_v = expr_const_f64_cert(d, lo);
                        CertSupportBounds {
                            lo: lo_v,
                            hi: None,
                            lo_open_state: lo_v.is_some(),
                            hi_open_state: false,
                        }
                    }
                    Support::Upper(hi) => {
                        let hi_v = expr_const_f64_cert(d, hi);
                        CertSupportBounds {
                            lo: None,
                            hi: hi_v,
                            lo_open_state: false,
                            hi_open_state: hi_v.is_some(),
                        }
                    }
                    Support::Interval(lo, hi) => {
                        if let (Some(a), Some(b)) =
                            (expr_const_f64_cert(d, lo), expr_const_f64_cert(d, hi))
                            && b > a
                        {
                            CertSupportBounds {
                                lo: Some(a),
                                hi: Some(b),
                                lo_open_state: true,
                                hi_open_state: true,
                            }
                        } else {
                            CertSupportBounds::default()
                        }
                    }
                    Support::Simplex(_) => CertSupportBounds {
                        lo: Some(0.0),
                        hi: Some(1.0),
                        lo_open_state: true,
                        hi_open_state: false,
                    },
                    _ => CertSupportBounds::default(),
                };
            }
            if let Some(v) = d.data_vars.iter().find(|v| v.id == *vid) {
                return match v.ty.support {
                    Support::Lower(lo) => CertSupportBounds {
                        lo: expr_const_f64_cert(d, lo),
                        hi: None,
                        lo_open_state: false,
                        hi_open_state: false,
                    },
                    Support::Upper(hi) => CertSupportBounds {
                        lo: None,
                        hi: expr_const_f64_cert(d, hi),
                        lo_open_state: false,
                        hi_open_state: false,
                    },
                    Support::Interval(lo, hi) => {
                        if let (Some(a), Some(b)) =
                            (expr_const_f64_cert(d, lo), expr_const_f64_cert(d, hi))
                            && b > a
                        {
                            CertSupportBounds {
                                lo: Some(a),
                                hi: Some(b),
                                lo_open_state: false,
                                hi_open_state: false,
                            }
                        } else {
                            CertSupportBounds::default()
                        }
                    }
                    _ => CertSupportBounds::default(),
                };
            }
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                if visited.contains(vid) {
                    return CertSupportBounds::default();
                }
                visited.push(*vid);
                let res = expr_support_bounds_cert(d, init, visited, depth + 1);
                visited.pop();
                return res;
            }
            CertSupportBounds::default()
        }
        Some(ExprKind::Gather { source, index, .. }) => {
            if !is_finite_expr_cert(d, *index, visited, depth + 1, false) {
                return CertSupportBounds::default();
            }
            expr_support_bounds_cert(d, *source, visited, depth + 1)
        }
        _ => CertSupportBounds::default(),
    }
}

/// Conservative algebraic strict-positivity checker for conjugate hyperparameters (`α > 0`, `β > 0`).
///
/// Extends `is_algebraically_positive` with bounded-interval difference rules such as
/// `1.0 - m > 0` for bijector-enforced open-interval `state_var` `m: unit` (`Interval(0, 1)`),
/// `Simplex` support, and `Fill`/`vec_like`.
fn is_strictly_positive_conjugate(d: &Density<Constrained>, expr: ExprId, depth: usize) -> bool {
    let mut visited = Vec::new();
    is_strictly_positive_conjugate_inner(d, expr, &mut visited, depth)
}

#[allow(clippy::too_many_lines)]
fn is_strictly_positive_conjugate_inner(
    d: &Density<Constrained>,
    expr: ExprId,
    visited: &mut Vec<VarId>,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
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
        } => *v > 0.0 && v.is_finite(),
        ExprKind::Atom {
            atom:
                Atom::Const(Literal::Int(v))
                | Atom::Fill {
                    value: Literal::Int(v),
                },
            ..
        } => *v > 0,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if let Some(v) = d.state_vars.iter().find(|v| v.id == *vid) {
                return match v.ty.support {
                    Support::Lower(lo) => expr_const_f64_cert(d, lo).is_some_and(|c| c >= 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (expr_const_f64_cert(d, lo), expr_const_f64_cert(d, hi)),
                        (Some(a), Some(b)) if a >= 0.0 && b > a
                    ),
                    Support::Simplex(_) | Support::PositiveOrdered(_) => true,
                    _ => false,
                };
            }
            if let Some(v) = d.data_vars.iter().find(|v| v.id == *vid) {
                // Require strict `lo > 0.0` on data_vars (no Pass-6 bijector enforces `x > 0`
                // on `lower(0)` data).
                return match v.ty.support {
                    Support::Lower(lo) => expr_const_f64_cert(d, lo).is_some_and(|c| c > 0.0),
                    Support::Interval(lo, hi) => matches!(
                        (expr_const_f64_cert(d, lo), expr_const_f64_cert(d, hi)),
                        (Some(a), Some(b)) if a > 0.0 && b > a
                    ),
                    _ => false,
                };
            }
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let ok = is_strictly_positive_conjugate_inner(d, init, visited, depth + 1);
                visited.pop();
                return ok;
            }
            false
        }
        ExprKind::Gather { source, index, .. } => {
            is_finite_expr_cert(d, *index, visited, depth + 1, false)
                && is_strictly_positive_conjugate_inner(d, *source, visited, depth + 1)
        }
        ExprKind::Map {
            op: MapOp::Exp | MapOp::Softplus | MapOp::Log1pExp | MapOp::Sigmoid,
            args,
        } => args.len() == 1 && is_finite_expr_cert(d, args[0], visited, depth + 1, false),
        ExprKind::Map {
            op: MapOp::Sqrt | MapOp::Inv | MapOp::Expand(_),
            args,
        } => {
            args.len() == 1 && is_strictly_positive_conjugate_inner(d, args[0], visited, depth + 1)
        }
        ExprKind::Map {
            op: MapOp::Mul | MapOp::Div | MapOp::Add,
            args,
        } => {
            args.len() == 2
                && is_strictly_positive_conjugate_inner(d, args[0], visited, depth + 1)
                && is_strictly_positive_conjugate_inner(d, args[1], visited, depth + 1)
        }
        ExprKind::Map {
            op: MapOp::Sub,
            args,
        } if args.len() == 2 => {
            let a_const = expr_const_f64_cert(d, args[0]);
            let b_const = expr_const_f64_cert(d, args[1]);
            if let (Some(a_c), Some(b_c)) = (a_const, b_const) {
                return a_c > b_c;
            }
            if let Some(a_c) = a_const {
                let b_bounds = expr_support_bounds_cert(d, args[1], visited, depth + 1);
                if let Some(b_hi) = b_bounds.hi {
                    return a_c > b_hi || (b_bounds.hi_open_state && a_c >= b_hi);
                }
            }
            if let Some(b_c) = b_const {
                let a_bounds = expr_support_bounds_cert(d, args[0], visited, depth + 1);
                if let Some(a_lo) = a_bounds.lo {
                    return a_lo > b_c || (a_bounds.lo_open_state && a_lo >= b_c);
                }
            }
            false
        }
        ExprKind::Map {
            op: MapOp::Pow,
            args,
        } => {
            args.len() == 2
                && is_strictly_positive_conjugate_inner(d, args[0], visited, depth + 1)
                && expr_const_f64_cert(d, args[1]).is_some()
        }
        ExprKind::Map {
            op: MapOp::Select,
            args,
        } => {
            args.len() == 3
                && is_finite_expr_cert(d, args[0], visited, depth + 1, true)
                && is_strictly_positive_conjugate_inner(d, args[1], visited, depth + 1)
                && is_strictly_positive_conjugate_inner(d, args[2], visited, depth + 1)
        }
        ExprKind::Call { kernel, args }
            if kernel.0 == numenomics_model::VEC_LIKE_KERNEL && args.len() >= 2 =>
        {
            args[1..]
                .iter()
                .all(|&a| is_strictly_positive_conjugate_inner(d, a, visited, depth + 1))
        }
        _ => false,
    }
}

fn is_strictly_data_expr_in_plate(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_plate: Option<DimId>,
) -> bool {
    fn walk(
        d: &Density<Constrained>,
        expr: ExprId,
        obs_plate: Option<DimId>,
        visited: &mut Vec<VarId>,
    ) -> bool {
        let Some(node) = d.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Atom {
                atom: Atom::Const(_) | Atom::Fill { .. },
                ..
            } => true,
            ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            } => obs_plate == Some(*p),
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                ..
            } => {
                if d.state_vars.iter().any(|v| v.id == *vid) {
                    return false;
                }
                if d.data_vars
                    .iter()
                    .any(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                {
                    return true;
                }
                if visited.contains(vid) {
                    return false;
                }
                visited.push(*vid);
                let ok = d
                    .deterministic_vars
                    .iter()
                    .find(|v| v.id == *vid && matches!(v.ty.stage, Stage::Static | Stage::Data))
                    .and_then(|v| v.init)
                    .is_some_and(|init| walk(d, init, obs_plate, visited));
                visited.pop();
                ok
            }
            ExprKind::Gather { source, index, .. } => {
                *source < expr
                    && *index < expr
                    && walk(d, *source, obs_plate, visited)
                    && walk(d, *index, obs_plate, visited)
            }
            ExprKind::Map { args, .. } => args
                .iter()
                .all(|&a| a < expr && walk(d, a, obs_plate, visited)),
            _ => false,
        }
    }
    let mut visited = Vec::new();
    walk(d, expr, obs_plate, &mut visited) && dynamic_expr_is_scalar_in_plate(d, expr, obs_plate, 0)
}
