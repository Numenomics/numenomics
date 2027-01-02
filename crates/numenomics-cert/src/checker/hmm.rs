//! Pass 3 hidden Markov model (`HmmMarginal`) forward marginalization verifier.

use super::expr_walk::{
    collect_expr_vars, dynamic_expr_is_scalar_in_plate, expr_refs_var, factor_refs_var,
    is_algebraically_positive, is_direct_var_ref, is_plate_gather, is_plate_index,
    is_strictly_data_mask, is_var_ref, support_bounds_ref_var,
};
use super::frame::{
    CertError, FrameDetVars, ensure_frame_preserved, ensure_fresh_factor_id,
    extract_raw_marginal_potential, find_factor,
};
use crate::cert::{HmmEmissionArg, HmmMarginalWitness, RULE_HMM_MARGINAL};
use numenomics_model::{
    Atom, Constrained, Density, DimId, DimKind, DistFamily, DistModifier, Dtype, ExprId, ExprKind,
    FactorKind, FactorRole, Literal, MapOp, Stage, Support, VarId,
};

#[allow(clippy::too_many_lines)]
pub(super) fn verify_hmm_marginal(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &HmmMarginalWitness,
) -> Result<(), CertError> {
    // 1. `time_dim` must be an ordered Seq dimension and `state_dim` must exist.
    let time_dim_decl = pre
        .dims
        .iter()
        .find(|d| d.id == w.time_dim)
        .ok_or_else(|| CertError::InvalidHmmMarginal("time_dim not found".into()))?;
    if time_dim_decl.kind != DimKind::Seq {
        return Err(CertError::InvalidHmmMarginal(
            "time_dim must have DimKind::Seq".into(),
        ));
    }
    if !pre.dims.iter().any(|d| d.id == w.state_dim) {
        return Err(CertError::InvalidHmmMarginal("state_dim not found".into()));
    }

    // 2. `discrete_var` must be a 1D Finite(state_dim) latent variable over [time_dim].
    let z_decl = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.discrete_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.discrete_var, "not in pre.state_vars".into())
        })?;
    if z_decl.ty.dtype != Dtype::Int
        || z_decl.ty.support != Support::Finite(w.state_dim)
        || z_decl.ty.dims != [w.time_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.discrete_var,
            "must be Int[time_dim] with Support::Finite(state_dim)".into(),
        ));
    }

    // 3. `post.state_vars` must equal `pre.state_vars \ {discrete_var}` and frame must be preserved.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.discrete_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Unchanged,
        CertError::InvalidHmmMarginal,
    )?;

    // 4. Verify `init_probs_var`, `trans_var`, `emission_family`, and `obs_var`.
    if !is_supported_hmm_emission_family(w.emission_family) {
        return Err(CertError::InvalidHmmMarginal(format!(
            "unsupported HMM emission family `{}`",
            w.emission_family.as_str()
        )));
    }
    if w.emission_args.len() != w.emission_family.arity() {
        return Err(CertError::InvalidHmmMarginal(format!(
            "HMM emission `{}` expects {} arg(s), witness supplied {}",
            w.emission_family.as_str(),
            w.emission_family.arity(),
            w.emission_args.len()
        )));
    }

    let init_v = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.init_probs_var)
        .ok_or_else(|| CertError::InvalidHmmMarginal("init_probs_var not in state_vars".into()))?;
    if init_v.ty.dtype != Dtype::Real
        || init_v.ty.support != Support::Simplex(w.state_dim)
        || init_v.ty.dims != [w.state_dim]
    {
        return Err(CertError::InvalidHmmMarginal(
            "init_probs_var must be Real[state_dim] with Support::Simplex(state_dim)".into(),
        ));
    }
    let trans_v = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.trans_var)
        .ok_or_else(|| CertError::InvalidHmmMarginal("trans_var not in state_vars".into()))?;
    if trans_v.ty.dtype != Dtype::Real
        || trans_v.ty.support != Support::Simplex(w.state_dim)
        || trans_v.ty.dims != [w.state_dim, w.state_dim]
    {
        return Err(CertError::InvalidHmmMarginal(
            "trans_var must be Real[state_dim, state_dim] with Support::Simplex(state_dim)".into(),
        ));
    }
    let obs_decl = pre
        .data_vars
        .iter()
        .find(|v| v.id == w.obs_var)
        .ok_or_else(|| CertError::InvalidHmmMarginal("obs_var not found in data_vars".into()))?;
    if !matches!(obs_decl.ty.stage, Stage::Static | Stage::Data)
        || obs_decl.ty.dims != [w.time_dim]
        || !hmm_obs_dtype_compatible(w.emission_family, obs_decl.ty.dtype)
    {
        return Err(CertError::InvalidHmmMarginal(format!(
            "obs_var must be Stage::Data over [time_dim] with dtype compatible with `{}`",
            w.emission_family.as_str()
        )));
    }

    // 5. Verify transition factor: unmodified Latent Categorical over [time_dim].
    let trans_factor = find_factor(&pre.factors, w.transition_factor)
        .ok_or_else(|| CertError::InvalidHmmMarginal("transition_factor not found".into()))?;
    match &trans_factor.kind {
        FactorKind::Dist {
            family: DistFamily::Categorical,
            value,
            args,
            role: FactorRole::Latent,
        } if trans_factor.modifier.is_none()
            && trans_factor.plates == [w.time_dim]
            && args.len() == 1
            && is_plate_gather(pre, *value, w.discrete_var, w.time_dim)
            && matches_hmm_select(pre, args[0], w) => {}
        _ => {
            return Err(CertError::InvalidHmmMarginal(
                "transition_factor must be unmodified Latent Categorical over select(t == 0, pi, trans[z[t - 1]])"
                    .into(),
            ));
        }
    }

    // 6. Verify emission factor: Observed supported family over [time_dim] with optional Stage::Data `| mi(mask)`.
    let emit_factor = find_factor(&pre.factors, w.emission_factor)
        .ok_or_else(|| CertError::InvalidHmmMarginal("emission_factor not found".into()))?;
    if emit_factor.plates != [w.time_dim] {
        return Err(CertError::InvalidHmmMarginal(
            "emission_factor must be plated strictly over [time_dim]".into(),
        ));
    }
    match (w.missing_mask, &emit_factor.modifier) {
        (None, None) => {}
        (Some(mask_expr), Some(DistModifier::Mi { is_missing })) if *is_missing == mask_expr => {
            if expr_refs_var(pre, mask_expr, w.discrete_var) {
                return Err(CertError::LeakedVariableReference(w.discrete_var));
            }
            if !is_strictly_data_mask(pre, mask_expr, w.time_dim)
                || !dynamic_expr_is_scalar_in_plate(pre, mask_expr, Some(w.time_dim), 0)
            {
                return Err(CertError::InvalidHmmMarginal(
                    "HMM missing_mask must be a scalar Stage::Data Bool/Int expression (no state_vars, no foreign plate indices)"
                        .into(),
                ));
            }
        }
        _ => {
            return Err(CertError::InvalidHmmMarginal(
                "emission_factor may carry at most a single Stage::Data `| mi(mask)` modifier matching witness.missing_mask"
                    .into(),
            ));
        }
    }
    match &emit_factor.kind {
        FactorKind::Dist {
            family,
            value,
            args,
            role: FactorRole::Observed,
        } if *family == w.emission_family
            && args.len() == w.emission_args.len()
            && is_plate_gather(pre, *value, w.obs_var, w.time_dim) =>
        {
            let mut has_state_dep = false;
            for (arg_idx, (&arg_expr, arg_spec)) in args.iter().zip(&w.emission_args).enumerate() {
                if verify_hmm_emission_arg(
                    pre,
                    w,
                    &obs_decl.ty.support,
                    arg_idx,
                    arg_expr,
                    arg_spec,
                )? {
                    has_state_dep = true;
                }
            }
            if !has_state_dep {
                return Err(CertError::InvalidHmmMarginal(
                    "emission_factor must depend on discrete_var via at least one per-state argument"
                        .into(),
                ));
            }
        }
        _ => {
            return Err(CertError::InvalidHmmMarginal(format!(
                "emission_factor must be Observed `{}` over [time_dim] on obs_var[t] with matching args",
                w.emission_family.as_str()
            )));
        }
    }

    // 7. Exhaustiveness: discrete_var must not leak into support bounds, deterministics,
    //    other pre factors, or any post factor.
    if support_bounds_ref_var(pre, w.discrete_var) {
        return Err(CertError::LeakedVariableReference(w.discrete_var));
    }
    for dv in &pre.deterministic_vars {
        if dv
            .init
            .is_some_and(|e| expr_refs_var(pre, e, w.discrete_var))
        {
            return Err(CertError::LeakedVariableReference(w.discrete_var));
        }
    }
    for factor in &pre.factors {
        if factor.id != w.transition_factor
            && factor.id != w.emission_factor
            && factor_refs_var(pre, factor, w.discrete_var)
        {
            return Err(CertError::LeakedVariableReference(w.discrete_var));
        }
    }
    for factor in &post.factors {
        if factor_refs_var(post, factor, w.discrete_var) {
            return Err(CertError::LeakedVariableReference(w.discrete_var));
        }
    }

    // 8. Post factors must equal surviving pre factors plus the certified fresh marginal factor.
    ensure_fresh_factor_id(pre, w.marginal_factor, "marginal_factor")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.transition_factor && f.id != w.emission_factor)
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for HMM marginalization".into(),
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
    let marginal = find_factor(&post.factors, w.marginal_factor).ok_or_else(|| {
        CertError::InvalidPostFactors("marginal_factor not found in post.factors".into())
    })?;
    let mut expected_scope = vec![w.init_probs_var, w.trans_var];
    let mut expected_call_args = vec![
        ExpectedHmmCallArg::VarRef(w.init_probs_var),
        ExpectedHmmCallArg::VarRef(w.trans_var),
    ];
    for arg_spec in &w.emission_args {
        match *arg_spec {
            HmmEmissionArg::Const(eid) => {
                expected_call_args.push(ExpectedHmmCallArg::ExactExpr(eid));
            }
            HmmEmissionArg::Scalar { var }
            | HmmEmissionArg::PerState { var }
            | HmmEmissionArg::PerStateVec { var, .. }
            | HmmEmissionArg::PerTimeData { var } => {
                expected_scope.push(var);
                expected_call_args.push(ExpectedHmmCallArg::VarRef(var));
            }
        }
    }
    expected_scope.push(w.obs_var);
    expected_call_args.push(ExpectedHmmCallArg::VarRef(w.obs_var));
    if let Some(mask) = w.missing_mask {
        collect_expr_vars(pre, mask, &mut expected_scope);
        expected_call_args.push(ExpectedHmmCallArg::ExactExpr(mask));
    }
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "HMM")?;
    let valid_marginal_call = post.exprs.get(marg_expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == RULE_HMM_MARGINAL
                    && args.len() == expected_call_args.len()
                    && args
                        .iter()
                        .zip(&expected_call_args)
                        .all(|(&arg, &exp)| match exp {
                            ExpectedHmmCallArg::VarRef(vid) => is_direct_var_ref(post, arg, vid),
                            ExpectedHmmCallArg::ExactExpr(eid) => arg == eid,
                        })
        )
    });
    if !valid_marginal_call {
        return Err(CertError::InvalidPostFactors(format!(
            "HMM marginal potential must call `{RULE_HMM_MARGINAL}` with certified [init_probs, trans, emission_args..., obs_var, missing_mask?] args"
        )));
    }

    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum ExpectedHmmCallArg {
    VarRef(VarId),
    ExactExpr(ExprId),
}

#[allow(clippy::too_many_lines)]
fn verify_hmm_emission_arg(
    pre: &Density<Constrained>,
    w: &HmmMarginalWitness,
    obs_support: &Support,
    arg_idx: usize,
    arg_expr: ExprId,
    arg_spec: &HmmEmissionArg,
) -> Result<bool, CertError> {
    let is_categorical = matches!(
        w.emission_family,
        DistFamily::Categorical | DistFamily::CategoricalLogit
    );
    let is_binomial_trials = matches!(
        w.emission_family,
        DistFamily::Binomial | DistFamily::BinomialLogit
    ) && arg_idx == 0;

    if let Some(vid) = arg_spec.var()
        && vid == w.discrete_var
    {
        return Err(CertError::LeakedVariableReference(w.discrete_var));
    }

    let depends_on_state = match *arg_spec {
        HmmEmissionArg::Const(eid) => {
            if is_categorical {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical HMM emission parameter cannot be a scalar constant".into(),
                ));
            }
            if eid != arg_expr || !is_finite_numeric_const(pre, arg_expr) {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} constant expression mismatch or non-finite"
                )));
            }
            false
        }
        HmmEmissionArg::Scalar { var } => {
            if is_categorical {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical HMM emission parameter cannot be scalar".into(),
                ));
            }
            if !is_var_ref(pre, arg_expr, var) {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} does not match scalar ref {var:?}"
                )));
            }
            if is_binomial_trials {
                let data_v = pre.data_vars.iter().find(|v| v.id == var).ok_or_else(|| {
                    CertError::InvalidHmmMarginal(
                        "binomial HMM trial count `n` must be a data variable".into(),
                    )
                })?;
                if !matches!(data_v.ty.stage, Stage::Static | Stage::Data)
                    || !matches!(data_v.ty.dtype, Dtype::Int | Dtype::Real)
                    || !data_v.ty.dims.is_empty()
                {
                    return Err(CertError::InvalidHmmMarginal(
                        "binomial HMM scalar trial count `n` must be Stage::Data scalar Int/Real"
                            .into(),
                    ));
                }
            } else {
                let v = pre
                    .state_vars
                    .iter()
                    .chain(&pre.data_vars)
                    .find(|v| v.id == var)
                    .ok_or_else(|| {
                        CertError::InvalidHmmMarginal(format!(
                            "emission arg {arg_idx} scalar var {var:?} not in state/data vars"
                        ))
                    })?;
                if pre.data_vars.iter().any(|dv| dv.id == var)
                    && !matches!(v.ty.stage, Stage::Static | Stage::Data)
                {
                    return Err(CertError::InvalidHmmMarginal(format!(
                        "emission arg {arg_idx} data var {var:?} must be Stage::Data/Static"
                    )));
                }
                if v.ty.dtype != Dtype::Real || !v.ty.dims.is_empty() {
                    return Err(CertError::InvalidHmmMarginal(format!(
                        "emission arg {arg_idx} scalar var {var:?} must be scalar Real"
                    )));
                }
            }
            false
        }
        HmmEmissionArg::PerState { var } => {
            if is_categorical || is_binomial_trials {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} of `{}` cannot be 1D PerState",
                    w.emission_family.as_str()
                )));
            }
            if !is_state_indexed_by_z(pre, arg_expr, var, w) {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} must be indexed by discrete_var as var[z[t]]"
                )));
            }
            let v = pre
                .state_vars
                .iter()
                .chain(&pre.data_vars)
                .find(|v| v.id == var)
                .ok_or_else(|| {
                    CertError::InvalidHmmMarginal(format!(
                        "emission arg {arg_idx} per-state var {var:?} not in state/data vars"
                    ))
                })?;
            if pre.data_vars.iter().any(|dv| dv.id == var)
                && !matches!(v.ty.stage, Stage::Static | Stage::Data)
            {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} data var {var:?} must be Stage::Data/Static"
                )));
            }
            if v.ty.dtype != Dtype::Real || v.ty.dims != [w.state_dim] {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "emission arg {arg_idx} per-state var {var:?} must be Real[state_dim]"
                )));
            }
            true
        }
        HmmEmissionArg::PerStateVec { var, event_dim } => {
            if !is_categorical || arg_idx != 0 {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "PerStateVec emission arg is only valid for Categorical/CategoricalLogit, not `{}`",
                    w.emission_family.as_str()
                )));
            }
            if !pre.dims.iter().any(|d| d.id == event_dim) {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical emission event_dim not found".into(),
                ));
            }
            if let Support::Finite(fin_dim) = *obs_support
                && fin_dim != event_dim
            {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical emission event_dim does not match Finite obs_var support".into(),
                ));
            }
            if !is_state_indexed_by_z(pre, arg_expr, var, w) {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical emission arg must be indexed by discrete_var as var[z[t]]".into(),
                ));
            }
            let is_state_var = pre.state_vars.iter().any(|v| v.id == var);
            let v = pre
                .state_vars
                .iter()
                .chain(&pre.data_vars)
                .find(|v| v.id == var)
                .ok_or_else(|| {
                    CertError::InvalidHmmMarginal(format!(
                        "categorical emission var {var:?} not in state/data vars"
                    ))
                })?;
            if !is_state_var && !matches!(v.ty.stage, Stage::Static | Stage::Data) {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical emission data var must be Stage::Data/Static".into(),
                ));
            }
            if v.ty.dtype != Dtype::Real || v.ty.dims != [w.state_dim, event_dim] {
                return Err(CertError::InvalidHmmMarginal(
                    "categorical emission var must be Real[state_dim, event_dim]".into(),
                ));
            }
            if w.emission_family == DistFamily::Categorical
                && is_state_var
                && v.ty.support != Support::Simplex(event_dim)
            {
                return Err(CertError::InvalidHmmMarginal(
                    "latent Categorical HMM emission probs must have Support::Simplex(event_dim)"
                        .into(),
                ));
            }
            true
        }
        HmmEmissionArg::PerTimeData { var } => {
            if !is_binomial_trials {
                return Err(CertError::InvalidHmmMarginal(format!(
                    "PerTimeData emission arg is only valid for Binomial/BinomialLogit trials, not `{}` arg {arg_idx}",
                    w.emission_family.as_str()
                )));
            }
            if !is_plate_gather(pre, arg_expr, var, w.time_dim) {
                return Err(CertError::InvalidHmmMarginal(
                    "binomial HMM per-time trial count must be indexed as n[t]".into(),
                ));
            }
            let data_v = pre.data_vars.iter().find(|v| v.id == var).ok_or_else(|| {
                CertError::InvalidHmmMarginal(
                    "binomial HMM per-time trial count must be in data_vars".into(),
                )
            })?;
            if !matches!(data_v.ty.stage, Stage::Static | Stage::Data)
                || !matches!(data_v.ty.dtype, Dtype::Int | Dtype::Real)
                || data_v.ty.dims != [w.time_dim]
            {
                return Err(CertError::InvalidHmmMarginal(
                    "binomial HMM per-time trial count must be Stage::Data Int/Real[time_dim]"
                        .into(),
                ));
            }
            false
        }
    };

    if hmm_arg_requires_positivity(w.emission_family, arg_idx)
        && !is_algebraically_positive(pre, arg_expr)
    {
        return Err(CertError::UnprovedPositiveDefiniteness(arg_expr));
    }

    Ok(depends_on_state)
}

/// Returns `true` iff `family` is a supported Pass 3 HMM emission distribution family.
const fn is_supported_hmm_emission_family(family: DistFamily) -> bool {
    matches!(
        family,
        DistFamily::Normal
            | DistFamily::LogNormal
            | DistFamily::Exponential
            | DistFamily::Gamma
            | DistFamily::StudentT
            | DistFamily::Poisson
            | DistFamily::PoissonLog
            | DistFamily::Bernoulli
            | DistFamily::BernoulliLogit
            | DistFamily::Binomial
            | DistFamily::BinomialLogit
            | DistFamily::NegBinomial2
            | DistFamily::NegBinomial2Log
            | DistFamily::Categorical
            | DistFamily::CategoricalLogit
    )
}

/// Returns `true` iff `obs_dtype` is valid for observed data under `family`.
const fn hmm_obs_dtype_compatible(family: DistFamily, obs_dtype: Dtype) -> bool {
    match family {
        DistFamily::Normal
        | DistFamily::LogNormal
        | DistFamily::Exponential
        | DistFamily::Gamma
        | DistFamily::StudentT => matches!(obs_dtype, Dtype::Real),
        DistFamily::Poisson
        | DistFamily::PoissonLog
        | DistFamily::Bernoulli
        | DistFamily::BernoulliLogit
        | DistFamily::Binomial
        | DistFamily::BinomialLogit
        | DistFamily::NegBinomial2
        | DistFamily::NegBinomial2Log => matches!(obs_dtype, Dtype::Int | Dtype::Real),
        DistFamily::Categorical | DistFamily::CategoricalLogit => matches!(obs_dtype, Dtype::Int),
        _ => false,
    }
}

/// Returns `true` iff argument `arg_idx` of `family` must be algebraically strictly positive.
const fn hmm_arg_requires_positivity(family: DistFamily, arg_idx: usize) -> bool {
    matches!(
        (family, arg_idx),
        (
            DistFamily::Normal | DistFamily::LogNormal | DistFamily::NegBinomial2Log,
            1
        ) | (DistFamily::Exponential | DistFamily::Poisson, 0)
            | (DistFamily::Gamma | DistFamily::NegBinomial2, 0 | 1)
            | (DistFamily::StudentT, 0 | 2)
    )
}

fn is_finite_numeric_const(d: &Density<Constrained>, expr: ExprId) -> bool {
    d.exprs.get(expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            } if dims.is_empty() && v.is_finite()
        ) || matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(_)),
                dims,
            } if dims.is_empty()
        )
    })
}

fn is_int_const(d: &Density<Constrained>, expr: ExprId, target: i64) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) if *v == target
    )
}

fn is_time_eq_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Eq,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    args.len() == 2
        && ((is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 0))
            || (is_int_const(d, args[0], 0) && is_plate_index(d, args[1], time_dim)))
}

fn is_time_gt_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map { op, args }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    match op {
        MapOp::Gt => is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 0),
        MapOp::Lt => is_int_const(d, args[0], 0) && is_plate_index(d, args[1], time_dim),
        MapOp::Ne => {
            (is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 0))
                || (is_int_const(d, args[0], 0) && is_plate_index(d, args[1], time_dim))
        }
        _ => false,
    }
}

fn is_time_minus_one(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Sub,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    args.len() == 2 && is_plate_index(d, args[0], time_dim) && is_int_const(d, args[1], 1)
}

fn is_trans_prev_gather(d: &Density<Constrained>, expr: ExprId, w: &HmmMarginalWitness) -> bool {
    let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if *dim != w.state_dim || !is_var_ref(d, *source, w.trans_var) {
        return false;
    }
    let Some(ExprKind::Gather {
        source: z_src,
        dim: z_dim,
        axis: 0,
        index: z_idx,
    }) = d.exprs.get(*index).map(|n| &n.kind)
    else {
        return false;
    };
    *z_dim == w.time_dim
        && is_var_ref(d, *z_src, w.discrete_var)
        && is_time_minus_one(d, *z_idx, w.time_dim)
}

fn matches_hmm_select(d: &Density<Constrained>, expr: ExprId, w: &HmmMarginalWitness) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Select,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if args.len() != 3 {
        return false;
    }
    let (cond, then_e, else_e) = (args[0], args[1], args[2]);
    (is_time_eq_zero(d, cond, w.time_dim)
        && is_var_ref(d, then_e, w.init_probs_var)
        && is_trans_prev_gather(d, else_e, w))
        || (is_time_gt_zero(d, cond, w.time_dim)
            && is_trans_prev_gather(d, then_e, w)
            && is_var_ref(d, else_e, w.init_probs_var))
}

fn is_state_indexed_by_z(
    d: &Density<Constrained>,
    expr: ExprId,
    var: VarId,
    w: &HmmMarginalWitness,
) -> bool {
    let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        index,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    *dim == w.state_dim
        && is_var_ref(d, *source, var)
        && is_plate_gather(d, *index, w.discrete_var, w.time_dim)
}
