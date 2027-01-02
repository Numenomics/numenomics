//! Pass 4 centered log-quadratic (`LogQuadBlockDiag`, `LogQuadMultiObsBlockDiag`,
//! and multivariate `LogQuadBlockDiagMv`) Gaussian elimination verifiers.

use super::expr_walk::{
    classify_obs_scale, collect_expr_vars, expr_plate_indices_subset, expr_refs_var,
    factor_refs_var, is_algebraically_positive, is_direct_var_ref, is_plate_gather,
    is_strictly_data_mask, is_var_ref, matches_indexed_ref, matches_opt_expr_or_const,
    support_bounds_ref_var, var_has_nonneg_lower_support,
};
use super::frame::{
    CertError, FrameDetVars, ensure_frame_preserved, ensure_fresh_factor_id,
    extract_raw_marginal_potential, find_factor,
};
use crate::cert::{
    KERNEL_LOGQUAD_COND_LINEAR, KERNEL_LOGQUAD_COND_PREC, KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR,
    KERNEL_LOGQUAD_MULTI_OBS_COND_PREC, KERNEL_LOGQUAD_MULTI_OBS_MARGINAL,
    KERNEL_LOGQUAD_MV_COND_LINEAR, KERNEL_LOGQUAD_MV_COND_PREC, LogQuadBlockDiagMvWitness,
    LogQuadBlockDiagWitness, LogQuadMultiObsBlockDiagWitness, MultiObsFactorWitness, ObsIndexSpec,
    RULE_LOGQUAD_BLOCK_DIAG_MV,
};
use crate::tono::{block_diag_precision_obligation, replay_tono_cert};
use numenomics_model::{
    Atom, Constrained, Density, DimId, DistFamily, DistModifier, Dtype, ExprId, ExprKind,
    FactorKind, FactorRole, LinOp, Literal, MapOp, Support, VarId,
};
use std::collections::BTreeSet;

#[allow(clippy::too_many_lines)]
pub(super) fn verify_logquad_block_diag(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadBlockDiagWitness,
) -> Result<(), CertError> {
    // 1. Eliminated variable is an unconstrained real vector over `[plate_dim]`.
    let elim = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not in pre.state_vars".into())
        })?;
    if elim.ty.dtype != Dtype::Real
        || elim.ty.support != Support::Real
        || elim.ty.dims != [w.plate_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "must be Real[plate_dim] with unconstrained Support::Real".into(),
        ));
    }

    // 2. Post state variables must equal `pre.state_vars \ {eliminated_var}`.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Prior factor matches `plate g in plate_dim { alpha[g] ~ normal(prior_mean, prior_sd) }`.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates == [w.plate_dim]
            && args.as_slice() == [w.prior_mean, w.prior_sd]
            && is_plate_gather(pre, *value, w.eliminated_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "must be unmodified Latent Normal over Gather(eliminated_var, plate_dim, PlateIndex)"
                    .into(),
            ));
        }
    }

    // 4. Observation factor matches `observe y[...] ~ normal(alpha[...], obs_sd)`.
    let obs = find_factor(&pre.factors, w.obs_factor_id)
        .ok_or_else(|| CertError::InvalidObsFactor("obs factor not found".into()))?;
    let obs_plate = match w.obs_index {
        ObsIndexSpec::DirectPlate => w.plate_dim,
        ObsIndexSpec::IndexedMap { obs_dim, .. } => obs_dim,
    };
    if !pre
        .data_vars
        .iter()
        .any(|v| v.id == w.obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
    {
        return Err(CertError::InvalidObsFactor(
            "obs_var must be Real[obs_plate] in data_vars".into(),
        ));
    }
    if let ObsIndexSpec::IndexedMap {
        obs_dim,
        index_map_var,
    } = w.obs_index
        && !pre.data_vars.iter().any(|v| {
            v.id == index_map_var
                && v.ty.dtype == Dtype::Index(w.plate_dim)
                && v.ty.dims == [obs_dim]
        })
    {
        return Err(CertError::InvalidObsFactor(
            "index_map_var must be Index(plate_dim)[obs_dim] in data_vars".into(),
        ));
    }
    match &obs.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } if obs.modifier.is_none()
            && obs.plates == [obs_plate]
            && args.len() == 2
            && args[1] == w.obs_sd
            && is_plate_gather(pre, *value, w.obs_var, obs_plate)
            && matches_obs_mean(pre, args[0], w) => {}
        _ => {
            return Err(CertError::InvalidObsFactor(
                "must be unmodified Observed Normal referencing eliminated_var via DirectPlate or IndexedMap"
                    .into(),
            ));
        }
    }

    // 5. Exhaustiveness: eliminated_var may not appear in any other factor, deterministic var, support bound, or scale/mean args.
    if expr_refs_var(pre, w.prior_mean, w.eliminated_var)
        || expr_refs_var(pre, w.prior_sd, w.eliminated_var)
        || expr_refs_var(pre, w.obs_sd, w.eliminated_var)
        || support_bounds_ref_var(pre, w.eliminated_var)
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for dv in &pre.deterministic_vars {
        if dv
            .init
            .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    for factor in &pre.factors {
        if factor.id != w.prior_factor_id
            && factor.id != w.obs_factor_id
            && factor_refs_var(pre, factor, w.eliminated_var)
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }

    // 6. Algebraic strict positivity of `prior_sd` and `obs_sd` (`P_post(g) > 0` side-condition).
    if !is_algebraically_positive(pre, w.prior_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.prior_sd));
    }
    if !is_algebraically_positive(pre, w.obs_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.obs_sd));
    }

    // 6a. `obs_sd` is constant within an observation: a scalar, `se[i]`, or `se[g[i]]` through the
    //     same index map as the mean. Any other indexing would pair `y[i]` with a foreign scale.
    if classify_obs_scale(pre, w.obs_sd, w.plate_dim, &w.obs_index).is_none() {
        return Err(CertError::InvalidObsFactor(
            "obs_sd must be a scalar, data `se[i]` over the observation plate, or data `se[g[i]]` through the certified index map"
                .into(),
        ));
    }

    // 6b. Replay flat word-array Tono precision certificate (`1/tau^2 + n_g/sigma^2 > 0`).
    replay_tono_cert(&w.precision_tono_cert, &block_diag_precision_obligation())
        .map_err(|e| CertError::TonoReplayFailed(e.to_string()))?;

    // 7. Post frame & expressions preserve pre, and post factors equal
    //    surviving pre factors plus the certified fresh marginal factor.
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Unchanged,
        CertError::InvalidPostFactors,
    )?;
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id)
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch".into(),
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
    collect_expr_vars(pre, w.prior_mean, &mut expected_scope);
    collect_expr_vars(pre, w.prior_sd, &mut expected_scope);
    collect_expr_vars(pre, w.obs_sd, &mut expected_scope);
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "centered 1D")?;
    let valid_marginal_call = post.exprs.get(marg_expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == "logquad.block_diag_marginal"
                    && args.as_slice() == [w.prior_mean, w.prior_sd, w.obs_sd]
        )
    });
    if !valid_marginal_call {
        return Err(CertError::InvalidPostFactors(
            "marginal potential must call `logquad.block_diag_marginal(prior_mean, prior_sd, obs_sd)`"
                .into(),
        ));
    }
    if factor_refs_var(post, marginal, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }

    // 8. Verify certified centered conditional reconstruction expressions in `post.exprs`.
    verify_centered_1d_reconstruct_exprs(post, w)?;

    Ok(())
}

/// Verifies that `w.reconstruct_precision` and `w.reconstruct_linear` encode the exact
/// centered 1D conditional posterior `P_g = 1/tau^2 + sum_{i: idx[i]=g} obs_sd_i^{-2}`
/// and `b_g = mu/tau^2 + sum_{i: idx[i]=g} y_i / obs_sd_i^2`.
fn verify_centered_1d_reconstruct_exprs(
    post: &Density<Constrained>,
    w: &LogQuadBlockDiagWitness,
) -> Result<(), CertError> {
    let index_map_var = match w.obs_index {
        ObsIndexSpec::DirectPlate => None,
        ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(index_map_var),
    };

    let expected_prec_len = 2 + usize::from(index_map_var.is_some());
    let valid_prec = post.exprs.get(w.reconstruct_precision).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == KERNEL_LOGQUAD_COND_PREC
                    && args.len() == expected_prec_len
                    && args[0] == w.prior_sd
                    && args[1] == w.obs_sd
                    && index_map_var.is_none_or(|idx| is_direct_var_ref(post, args[2], idx))
        )
    });
    if !valid_prec {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_precision must call `{KERNEL_LOGQUAD_COND_PREC}` with certified [prior_sd, obs_sd, index_map?] args"
        )));
    }

    let expected_lin_len = 4 + usize::from(index_map_var.is_some());
    let valid_lin = post.exprs.get(w.reconstruct_linear).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == KERNEL_LOGQUAD_COND_LINEAR
                    && args.len() == expected_lin_len
                    && is_direct_var_ref(post, args[0], w.obs_var)
                    && args[1] == w.prior_mean
                    && args[2] == w.prior_sd
                    && args[3] == w.obs_sd
                    && index_map_var.is_none_or(|idx| is_direct_var_ref(post, args[4], idx))
        )
    });
    if !valid_lin {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_linear must call `{KERNEL_LOGQUAD_COND_LINEAR}` with certified [obs_var, prior_mean, prior_sd, obs_sd, index_map?] args"
        )));
    }

    for &expr in &[w.reconstruct_precision, w.reconstruct_linear] {
        if expr_refs_var(post, expr, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    Ok(())
}

fn matches_obs_mean(
    d: &Density<Constrained>,
    mean_expr: ExprId,
    w: &LogQuadBlockDiagWitness,
) -> bool {
    matches_indexed_ref(d, mean_expr, w.eliminated_var, w.plate_dim, &w.obs_index)
}

/// Verifies Pass 4 1D multi-observation affine-Gaussian + `Stage::Data` `| mi(mask)`
/// block-diagonal elimination (`NumenomicsPPL.logQuad_multiObsMasked_blockDiag_sound`).
#[allow(clippy::too_many_lines)]
pub(super) fn verify_logquad_multi_obs_block_diag(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadMultiObsBlockDiagWitness,
) -> Result<(), CertError> {
    // 1. Eliminated variable is an unconstrained real vector over `[plate_dim]`.
    let elim = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not in pre.state_vars".into())
        })?;
    if elim.ty.dtype != Dtype::Real
        || elim.ty.support != Support::Real
        || elim.ty.dims != [w.plate_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "must be Real[plate_dim] with unconstrained Support::Real".into(),
        ));
    }

    // 2. Post state variables equal `pre.state_vars \ {eliminated_var}`, and frame fields are unchanged.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Unchanged,
        CertError::InvalidPostFactors,
    )?;

    // 3. Prior factor matches `plate g in plate_dim { alpha[g] ~ normal(prior_mean, prior_sd) }`
    //    with optional `Stage::Data` `| mi(prior_missing_mask)`.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    match (w.prior_missing_mask, &prior.modifier) {
        (None, None) => {}
        (Some(mask_expr), Some(DistModifier::Mi { is_missing })) if *is_missing == mask_expr => {
            if expr_refs_var(pre, mask_expr, w.eliminated_var) {
                return Err(CertError::LeakedVariableReference(w.eliminated_var));
            }
            if !is_strictly_data_mask(pre, mask_expr, w.plate_dim) {
                return Err(CertError::InvalidPriorFactor(
                    "prior_missing_mask must be strictly Stage::Data (Bool/Int, no state_vars, no foreign plate indices)"
                        .into(),
                ));
            }
        }
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "prior factor may carry at most a single Stage::Data `| mi(mask)` modifier".into(),
            ));
        }
    }
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.plates == [w.plate_dim]
            && args.as_slice() == [w.prior_mean, w.prior_sd]
            && is_plate_gather(pre, *value, w.eliminated_var, w.plate_dim) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "must be Latent Normal over Gather(eliminated_var, plate_dim, PlateIndex)".into(),
            ));
        }
    }

    if expr_refs_var(pre, w.prior_mean, w.eliminated_var)
        || expr_refs_var(pre, w.prior_sd, w.eliminated_var)
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    if !expr_plate_indices_subset(pre, w.prior_mean, w.plate_dim)
        || !expr_plate_indices_subset(pre, w.prior_sd, w.plate_dim)
    {
        return Err(CertError::InvalidPriorFactor(
            "prior mean/sd references a plate index outside plate_dim".into(),
        ));
    }
    if !is_algebraically_positive(pre, w.prior_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.prior_sd));
    }
    if w.prior_missing_mask.is_some() {
        let has_guaranteed_obs = w.obs_factors.iter().any(|o| {
            o.obs_index == ObsIndexSpec::DirectPlate
                && o.missing_mask.is_none()
                && o.slope.is_none()
        });
        if !has_guaranteed_obs {
            return Err(CertError::InvalidPriorFactor(
                "masked prior requires at least one unmasked unit-slope DirectPlate observation factor guaranteeing P_g > 0"
                    .into(),
            ));
        }
    }

    // 4. Verify M >= 1 distinct affine-Gaussian observation factors with optional Stage::Data `| mi(mask)`.
    if w.obs_factors.is_empty() {
        return Err(CertError::InvalidObsFactor(
            "multi-obs elimination requires at least one observation factor".into(),
        ));
    }
    let mut claimed_factor_ids = BTreeSet::new();
    claimed_factor_ids.insert(w.prior_factor_id);
    for obs_w in &w.obs_factors {
        if !claimed_factor_ids.insert(obs_w.factor_id) {
            return Err(CertError::InvalidObsFactor(format!(
                "duplicate or colliding factor id {:?} in obs_factors",
                obs_w.factor_id
            )));
        }
        let obs = find_factor(&pre.factors, obs_w.factor_id)
            .ok_or_else(|| CertError::InvalidObsFactor("obs factor not found".into()))?;
        let obs_plate = match obs_w.obs_index {
            ObsIndexSpec::DirectPlate => w.plate_dim,
            ObsIndexSpec::IndexedMap { obs_dim, .. } => obs_dim,
        };
        if !pre
            .data_vars
            .iter()
            .any(|v| v.id == obs_w.obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
        {
            return Err(CertError::InvalidObsFactor(
                "obs_var must be Real[obs_plate] in data_vars (not a parameter)".into(),
            ));
        }
        if let ObsIndexSpec::IndexedMap {
            obs_dim,
            index_map_var,
        } = obs_w.obs_index
            && !pre.data_vars.iter().any(|v| {
                v.id == index_map_var
                    && v.ty.dtype == Dtype::Index(w.plate_dim)
                    && v.ty.dims == [obs_dim]
            })
        {
            return Err(CertError::InvalidObsFactor(
                "index_map_var must be Index(plate_dim)[obs_dim] in data_vars".into(),
            ));
        }

        // Modifier check: strictly None or single `DistModifier::Mi { is_missing }` with Stage::Data mask.
        match (obs_w.missing_mask, &obs.modifier) {
            (None, None) => {}
            (Some(mask_expr), Some(DistModifier::Mi { is_missing }))
                if *is_missing == mask_expr =>
            {
                if expr_refs_var(pre, mask_expr, w.eliminated_var) {
                    return Err(CertError::LeakedVariableReference(w.eliminated_var));
                }
                if !is_strictly_data_mask(pre, mask_expr, obs_plate) {
                    return Err(CertError::InvalidObsFactor(
                        "missing_mask must be strictly Stage::Data (Bool/Int, no state_vars, no foreign plate indices)"
                            .into(),
                    ));
                }
            }
            _ => {
                return Err(CertError::InvalidObsFactor(
                    "observation factor may carry at most a single Stage::Data `| mi(mask)` modifier (no trunc/cens/weight/chain)"
                        .into(),
                ));
            }
        }

        if obs.plates != [obs_plate] {
            return Err(CertError::InvalidObsFactor(
                "observation factor plates must match [obs_plate]".into(),
            ));
        }
        let FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } = &obs.kind
        else {
            return Err(CertError::InvalidObsFactor(
                "observation factor must be Observed Normal".into(),
            ));
        };
        if args.len() != 2
            || args[1] != obs_w.obs_sd
            || !is_plate_gather(pre, *value, obs_w.obs_var, obs_plate)
        {
            return Err(CertError::InvalidObsFactor(
                "observation factor must target Gather(obs_var, obs_plate, PlateIndex) with certified obs_sd"
                    .into(),
            ));
        }
        if !matches_multi_obs_affine_mean(pre, post, args[0], w, obs_w) {
            return Err(CertError::InvalidObsFactor(
                "observation mean does not match certified affine form `offset ± slope * var[idx]`"
                    .into(),
            ));
        }
        if obs_w
            .offset
            .is_some_and(|e| expr_refs_var(post, e, w.eliminated_var))
            || obs_w
                .slope
                .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
            || expr_refs_var(pre, obs_w.obs_sd, w.eliminated_var)
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
        if obs_w
            .offset
            .is_some_and(|e| !expr_plate_indices_subset(post, e, obs_plate))
            || obs_w
                .slope
                .is_some_and(|e| !expr_plate_indices_subset(pre, e, obs_plate))
            || !expr_plate_indices_subset(pre, obs_w.obs_sd, obs_plate)
        {
            return Err(CertError::InvalidObsFactor(
                "offset/slope/obs_sd references a plate index outside obs_plate".into(),
            ));
        }
        if !is_algebraically_positive(pre, obs_w.obs_sd) {
            return Err(CertError::UnprovedPositiveDefiniteness(obs_w.obs_sd));
        }
    }

    // 6. Exhaustiveness: eliminated_var may not appear in support bounds, deterministics, or any other factor.
    if support_bounds_ref_var(pre, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for dv in &pre.deterministic_vars {
        if dv
            .init
            .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    for factor in &pre.factors {
        if !claimed_factor_ids.contains(&factor.id)
            && factor_refs_var(pre, factor, w.eliminated_var)
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }

    // 7. Post factors equal surviving pre factors plus the certified fresh marginal factor.
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| !claimed_factor_ids.contains(&f.id))
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch".into(),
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
    collect_expr_vars(pre, w.prior_mean, &mut expected_scope);
    collect_expr_vars(pre, w.prior_sd, &mut expected_scope);
    if let Some(pmask) = w.prior_missing_mask {
        collect_expr_vars(pre, pmask, &mut expected_scope);
    }
    for obs_w in &w.obs_factors {
        if let Some(off) = obs_w.offset {
            collect_expr_vars(post, off, &mut expected_scope);
        }
        if let Some(s) = obs_w.slope {
            collect_expr_vars(pre, s, &mut expected_scope);
        }
        collect_expr_vars(pre, obs_w.obs_sd, &mut expected_scope);
        if let Some(mask) = obs_w.missing_mask {
            collect_expr_vars(pre, mask, &mut expected_scope);
        }
    }
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "multi-obs")?;

    verify_multi_obs_marginal_and_reconstruct_exprs(post, marg_expr, w)?;
    if factor_refs_var(post, marginal, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }

    Ok(())
}

fn is_const_bool(d: &Density<Constrained>, expr: ExprId, expected: bool) -> bool {
    d.exprs.get(expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Bool(b)),
                dims,
            } if *b == expected && dims.is_empty()
        )
    })
}

#[allow(clippy::too_many_lines)]
fn verify_multi_obs_marginal_and_reconstruct_exprs(
    post: &Density<Constrained>,
    marg_expr: ExprId,
    w: &LogQuadMultiObsBlockDiagWitness,
) -> Result<(), CertError> {
    let check_obs_tuple = |args: &[ExprId], cursor: &mut usize, obs_w: &MultiObsFactorWitness| {
        let idx_var = match obs_w.obs_index {
            ObsIndexSpec::DirectPlate => None,
            ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(index_map_var),
        };
        let need = 6 + usize::from(idx_var.is_some());
        if *cursor + need > args.len() {
            return false;
        }
        let ok = is_direct_var_ref(post, args[*cursor], obs_w.obs_var)
            && matches_opt_expr_or_const(post, args[*cursor + 1], obs_w.offset, 0.0)
            && matches_opt_expr_or_const(post, args[*cursor + 2], obs_w.slope, 1.0)
            && is_const_bool(post, args[*cursor + 3], obs_w.negate_slope)
            && args[*cursor + 4] == obs_w.obs_sd
            && match obs_w.missing_mask {
                Some(mask) => args[*cursor + 5] == mask,
                None => is_const_bool(post, args[*cursor + 5], false),
            }
            && idx_var.is_none_or(|iv| is_direct_var_ref(post, args[*cursor + 6], iv));
        *cursor += need;
        ok
    };

    let valid_marg = post.exprs.get(marg_expr).is_some_and(|node| {
        let ExprKind::Call { kernel, args } = &node.kind else {
            return false;
        };
        if kernel.0 != KERNEL_LOGQUAD_MULTI_OBS_MARGINAL
            || args.len() < 2
            || args[0] != w.prior_mean
            || args[1] != w.prior_sd
        {
            return false;
        }
        let mut cur = 2;
        for obs_w in &w.obs_factors {
            if !check_obs_tuple(args, &mut cur, obs_w) {
                return false;
            }
        }
        if let Some(pmask) = w.prior_missing_mask {
            if cur >= args.len() || args[cur] != pmask {
                return false;
            }
            cur += 1;
        }
        cur == args.len()
    });
    if !valid_marg {
        return Err(CertError::InvalidPostFactors(format!(
            "marginal potential must call `{KERNEL_LOGQUAD_MULTI_OBS_MARGINAL}` with canonical witness args"
        )));
    }

    let valid_prec = post.exprs.get(w.reconstruct_precision).is_some_and(|node| {
        let ExprKind::Call { kernel, args } = &node.kind else {
            return false;
        };
        if kernel.0 != KERNEL_LOGQUAD_MULTI_OBS_COND_PREC
            || args.is_empty()
            || args[0] != w.prior_sd
        {
            return false;
        }
        let mut cur = 1;
        for obs_w in &w.obs_factors {
            let idx_var = match obs_w.obs_index {
                ObsIndexSpec::DirectPlate => None,
                ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(index_map_var),
            };
            let need = 3 + usize::from(idx_var.is_some());
            if cur + need > args.len() {
                return false;
            }
            let ok = matches_opt_expr_or_const(post, args[cur], obs_w.slope, 1.0)
                && args[cur + 1] == obs_w.obs_sd
                && match obs_w.missing_mask {
                    Some(mask) => args[cur + 2] == mask,
                    None => is_const_bool(post, args[cur + 2], false),
                }
                && idx_var.is_none_or(|iv| is_direct_var_ref(post, args[cur + 3], iv));
            if !ok {
                return false;
            }
            cur += need;
        }
        if let Some(pmask) = w.prior_missing_mask {
            if cur >= args.len() || args[cur] != pmask {
                return false;
            }
            cur += 1;
        }
        cur == args.len()
    });
    if !valid_prec {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_precision must call `{KERNEL_LOGQUAD_MULTI_OBS_COND_PREC}` with canonical witness args"
        )));
    }

    let valid_lin = post.exprs.get(w.reconstruct_linear).is_some_and(|node| {
        let ExprKind::Call { kernel, args } = &node.kind else {
            return false;
        };
        if kernel.0 != KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR
            || args.len() < 2
            || args[0] != w.prior_mean
            || args[1] != w.prior_sd
        {
            return false;
        }
        let mut cur = 2;
        for obs_w in &w.obs_factors {
            if !check_obs_tuple(args, &mut cur, obs_w) {
                return false;
            }
        }
        if let Some(pmask) = w.prior_missing_mask {
            if cur >= args.len() || args[cur] != pmask {
                return false;
            }
            cur += 1;
        }
        cur == args.len()
    });
    if !valid_lin {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_linear must call `{KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR}` with canonical witness args"
        )));
    }

    for &expr in &[w.reconstruct_precision, w.reconstruct_linear] {
        if expr_refs_var(post, expr, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    Ok(())
}

/// Verifies that `mean_expr` in `pre` is algebraically equal to `offset ± slope * var[idx]`
/// as certified by `obs_w`.
#[allow(clippy::too_many_lines)]
fn matches_multi_obs_affine_mean(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    mean_expr: ExprId,
    w: &LogQuadMultiObsBlockDiagWitness,
    obs_w: &MultiObsFactorWitness,
) -> bool {
    fn decompose_pre(
        pre: &Density<Constrained>,
        expr: ExprId,
        target: VarId,
        neg: bool,
        offsets: &mut Vec<(bool, ExprId)>,
        var_terms: &mut Vec<(bool, ExprId)>,
    ) {
        if !expr_refs_var(pre, expr, target) {
            offsets.push((neg, expr));
            return;
        }
        let Some(node) = pre.exprs.get(expr) else {
            var_terms.push((neg, expr));
            return;
        };
        match &node.kind {
            ExprKind::Map {
                op: MapOp::Add,
                args,
            } if args.len() == 2 => {
                decompose_pre(pre, args[0], target, neg, offsets, var_terms);
                decompose_pre(pre, args[1], target, neg, offsets, var_terms);
            }
            ExprKind::Map {
                op: MapOp::Sub,
                args,
            } if args.len() == 2 => {
                decompose_pre(pre, args[0], target, neg, offsets, var_terms);
                decompose_pre(pre, args[1], target, !neg, offsets, var_terms);
            }
            ExprKind::Map {
                op: MapOp::Neg,
                args,
            } if args.len() == 1 => {
                decompose_pre(pre, args[0], target, !neg, offsets, var_terms);
            }
            _ => var_terms.push((neg, expr)),
        }
    }

    fn decompose_post_offset(
        post: &Density<Constrained>,
        pre_len: usize,
        expr: ExprId,
        neg: bool,
        out: &mut Vec<(bool, ExprId)>,
    ) -> bool {
        if (expr.0 as usize) < pre_len {
            out.push((neg, expr));
            return true;
        }
        let Some(node) = post.exprs.get(expr) else {
            return false;
        };
        match &node.kind {
            ExprKind::Map {
                op: MapOp::Add,
                args,
            } if args.len() == 2 => {
                decompose_post_offset(post, pre_len, args[0], neg, out)
                    && decompose_post_offset(post, pre_len, args[1], neg, out)
            }
            ExprKind::Map {
                op: MapOp::Sub,
                args,
            } if args.len() == 2 => {
                decompose_post_offset(post, pre_len, args[0], neg, out)
                    && decompose_post_offset(post, pre_len, args[1], !neg, out)
            }
            ExprKind::Map {
                op: MapOp::Neg,
                args,
            } if args.len() == 1 => decompose_post_offset(post, pre_len, args[0], !neg, out),
            _ => false,
        }
    }

    let mut offsets = Vec::new();
    let mut var_terms = Vec::new();
    decompose_pre(
        pre,
        mean_expr,
        w.eliminated_var,
        false,
        &mut offsets,
        &mut var_terms,
    );
    if var_terms.len() != 1 {
        return false;
    }
    let (var_neg, var_expr) = var_terms[0];

    let slope_ok = match obs_w.slope {
        None => {
            var_neg == obs_w.negate_slope
                && matches_indexed_ref(
                    pre,
                    var_expr,
                    w.eliminated_var,
                    w.plate_dim,
                    &obs_w.obs_index,
                )
        }
        Some(s) => {
            if (s.0 as usize) >= pre.exprs.len() {
                return false;
            }
            let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = pre.exprs.get(var_expr).map(|n| &n.kind)
            else {
                return false;
            };
            if args.len() != 2 {
                return false;
            }
            let other = if matches_indexed_ref(
                pre,
                args[0],
                w.eliminated_var,
                w.plate_dim,
                &obs_w.obs_index,
            ) {
                args[1]
            } else if matches_indexed_ref(
                pre,
                args[1],
                w.eliminated_var,
                w.plate_dim,
                &obs_w.obs_index,
            ) {
                args[0]
            } else {
                return false;
            };
            if var_neg == obs_w.negate_slope {
                other == s
            } else {
                matches!(
                    pre.exprs.get(other).map(|n| &n.kind),
                    Some(ExprKind::Map {
                        op: MapOp::Neg,
                        args: neg_args,
                    }) if neg_args.as_slice() == [s]
                )
            }
        }
    };
    if !slope_ok {
        return false;
    }

    match (offsets.as_slice(), obs_w.offset) {
        ([], None) => true,
        ([(false, single)], Some(off)) if *single == off => true,
        (_, Some(off)) if !offsets.is_empty() => {
            let mut post_offsets = Vec::new();
            decompose_post_offset(post, pre.exprs.len(), off, false, &mut post_offsets)
                && post_offsets == offsets
        }
        _ => false,
    }
}

#[allow(clippy::too_many_lines)]
pub(super) fn verify_logquad_block_diag_mv(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadBlockDiagMvWitness,
) -> Result<(), CertError> {
    // 1. Validate dimensions and eliminated 2D unconstrained Real[group_dim, feature_dim] variable.
    if w.group_dim == w.feature_dim
        || !pre.dims.iter().any(|d| d.id == w.group_dim)
        || !pre.dims.iter().any(|d| d.id == w.feature_dim)
    {
        return Err(CertError::InvalidBlockDiagMv(
            "group_dim and feature_dim must exist and be distinct".into(),
        ));
    }
    let elim = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not in pre.state_vars".into())
        })?;
    if elim.ty.dtype != Dtype::Real
        || elim.ty.support != Support::Real
        || elim.ty.dims != [w.group_dim, w.feature_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "must be Real[group_dim, feature_dim] with unconstrained Support::Real".into(),
        ));
    }

    // 2. Post state vars must equal pre state vars minus eliminated_var.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Validate prior parameters (mu, tau?, l_omega?) and observation scale (sigma).
    let obs_dim = verify_mv_vars(pre, w)?;

    // 4. Verify unmodified Latent MvNormalChol prior over [group_dim].
    let prior = find_factor(&pre.factors, w.prior_factor)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior_factor not found".into()))?;
    match &prior.kind {
        FactorKind::Dist {
            family: DistFamily::MvNormalChol,
            value,
            args,
            role: FactorRole::Latent,
        } if prior.modifier.is_none()
            && prior.plates == [w.group_dim]
            && args.len() == 2
            && is_plate_gather(pre, *value, w.eliminated_var, w.group_dim)
            && is_var_ref(pre, args[0], w.prior_mu_var)
            && matches_mv_chol_scale(pre, args[1], w) => {}
        _ => {
            return Err(CertError::InvalidPriorFactor(
                "must be unmodified Latent MvNormalChol over beta[g] with mu and certified Cholesky scale"
                    .into(),
            ));
        }
    }

    // 5. Verify unmodified Observed Normal over [obs_dim] with dot(X[i], beta[group[i]]).
    let obs = find_factor(&pre.factors, w.obs_factor)
        .ok_or_else(|| CertError::InvalidObsFactor("obs_factor not found".into()))?;
    match &obs.kind {
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Observed,
        } if obs.modifier.is_none()
            && obs.plates == [obs_dim]
            && args.len() == 2
            && is_plate_gather(pre, *value, w.obs_y_var, obs_dim)
            && matches_mv_dot_mean(pre, args[0], w, obs_dim)
            && is_var_ref(pre, args[1], w.obs_sigma_var) =>
        {
            if !is_algebraically_positive(pre, args[1]) {
                return Err(CertError::UnprovedPositiveDefiniteness(args[1]));
            }
        }
        _ => {
            return Err(CertError::InvalidObsFactor(
                "must be unmodified Observed Normal over y[i] with dot(X[i], beta[group[i]]) and positive sigma"
                    .into(),
            ));
        }
    }

    // 6. Exhaustiveness: eliminated_var must not leak into any other pre/post factor, deterministic var, or support bound.
    if support_bounds_ref_var(pre, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for dv in &pre.deterministic_vars {
        if dv
            .init
            .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    for factor in &pre.factors {
        if factor.id != w.prior_factor
            && factor.id != w.obs_factor
            && factor_refs_var(pre, factor, w.eliminated_var)
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    for factor in &post.factors {
        if factor_refs_var(post, factor, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }

    // 7. Post frame & expressions preserve pre, and post factors must equal surviving
    //    pre factors plus the certified fresh unmodified Potential marginal.
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Unchanged,
        CertError::InvalidBlockDiagMv,
    )?;
    ensure_fresh_factor_id(pre, w.marginal_factor, "marginal_factor")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.prior_factor && f.id != w.obs_factor)
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for multivariate BlockDiag elimination".into(),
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
    let mut expected_marg_vars = vec![w.prior_mu_var, w.obs_sigma_var];
    if let Some(tau_id) = w.prior_tau_var {
        expected_marg_vars.push(tau_id);
    }
    if let Some(chol_id) = w.prior_chol_corr_var {
        expected_marg_vars.push(chol_id);
    }
    let marg_expr = extract_raw_marginal_potential(
        marginal,
        expected_marg_vars.clone(),
        "multivariate BlockDiag",
    )?;
    let valid_marginal_call = post.exprs.get(marg_expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == RULE_LOGQUAD_BLOCK_DIAG_MV
                    && args.len() == expected_marg_vars.len()
                    && args
                        .iter()
                        .zip(&expected_marg_vars)
                        .all(|(&arg, &vid)| is_direct_var_ref(post, arg, vid))
        )
    });
    if !valid_marginal_call {
        return Err(CertError::InvalidPostFactors(format!(
            "multivariate BlockDiag marginal potential must call `{RULE_LOGQUAD_BLOCK_DIAG_MV}` with certified [prior_mu, obs_sigma, prior_tau?, prior_chol_corr?] args"
        )));
    }

    // 8. Verify certified centered MV conditional reconstruction expressions in `post.exprs`.
    verify_centered_mv_reconstruct_exprs(post, w)?;

    Ok(())
}

/// Verifies that `w.reconstruct_precision` and `w.reconstruct_linear` encode the exact
/// centered MV conditional posterior `P_g = Sigma_0^{-1} + (X_g^T X_g) / sigma^2` and
/// `b_g = Sigma_0^{-1} mu + (X_g^T y_g) / sigma^2`.
fn verify_centered_mv_reconstruct_exprs(
    post: &Density<Constrained>,
    w: &LogQuadBlockDiagMvWitness,
) -> Result<(), CertError> {
    let mut expected_prec_vars = vec![w.obs_sigma_var, w.design_var, w.group_map_var];
    if let Some(tau_id) = w.prior_tau_var {
        expected_prec_vars.push(tau_id);
    }
    if let Some(chol_id) = w.prior_chol_corr_var {
        expected_prec_vars.push(chol_id);
    }

    let valid_prec = post.exprs.get(w.reconstruct_precision).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == KERNEL_LOGQUAD_MV_COND_PREC
                    && args.len() == expected_prec_vars.len()
                    && args
                        .iter()
                        .zip(&expected_prec_vars)
                        .all(|(&arg, &var_id)| is_direct_var_ref(post, arg, var_id))
        )
    });
    if !valid_prec {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_precision must call `{KERNEL_LOGQUAD_MV_COND_PREC}` with certified [obs_sigma, design, group_map, prior_tau?, prior_chol_corr?] args"
        )));
    }

    let mut expected_lin_vars = vec![
        w.obs_y_var,
        w.obs_sigma_var,
        w.design_var,
        w.group_map_var,
        w.prior_mu_var,
    ];
    if let Some(tau_id) = w.prior_tau_var {
        expected_lin_vars.push(tau_id);
    }
    if let Some(chol_id) = w.prior_chol_corr_var {
        expected_lin_vars.push(chol_id);
    }

    let valid_lin = post.exprs.get(w.reconstruct_linear).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == KERNEL_LOGQUAD_MV_COND_LINEAR
                    && args.len() == expected_lin_vars.len()
                    && args
                        .iter()
                        .zip(&expected_lin_vars)
                        .all(|(&arg, &var_id)| is_direct_var_ref(post, arg, var_id))
        )
    });
    if !valid_lin {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_linear must call `{KERNEL_LOGQUAD_MV_COND_LINEAR}` with certified [obs_y, obs_sigma, design, group_map, prior_mu, prior_tau?, prior_chol_corr?] args"
        )));
    }

    for &expr in &[w.reconstruct_precision, w.reconstruct_linear] {
        if expr_refs_var(post, expr, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    Ok(())
}

fn verify_mv_vars(
    pre: &Density<Constrained>,
    w: &LogQuadBlockDiagMvWitness,
) -> Result<DimId, CertError> {
    if w.prior_tau_var.is_none() && w.prior_chol_corr_var.is_none() {
        return Err(CertError::InvalidBlockDiagMv(
            "at least one of prior_tau_var or prior_chol_corr_var must be present".into(),
        ));
    }
    let mu_decl = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .find(|v| v.id == w.prior_mu_var)
        .ok_or_else(|| CertError::InvalidBlockDiagMv("prior_mu_var not found".into()))?;
    if mu_decl.ty.dtype != Dtype::Real || mu_decl.ty.dims != [w.feature_dim] {
        return Err(CertError::InvalidBlockDiagMv(
            "prior_mu_var must be Real[feature_dim]".into(),
        ));
    }
    if let Some(tau_id) = w.prior_tau_var {
        let tau_decl = pre
            .state_vars
            .iter()
            .chain(&pre.data_vars)
            .find(|v| v.id == tau_id)
            .ok_or_else(|| CertError::InvalidBlockDiagMv("prior_tau_var not found".into()))?;
        if tau_decl.ty.dtype != Dtype::Real
            || tau_decl.ty.dims != [w.feature_dim]
            || !var_has_nonneg_lower_support(pre, tau_id)
        {
            return Err(CertError::InvalidBlockDiagMv(
                "prior_tau_var must be strictly positive Real[feature_dim]".into(),
            ));
        }
    }
    if let Some(chol_id) = w.prior_chol_corr_var {
        let chol_decl = pre
            .state_vars
            .iter()
            .chain(&pre.data_vars)
            .find(|v| v.id == chol_id)
            .ok_or_else(|| CertError::InvalidBlockDiagMv("prior_chol_corr_var not found".into()))?;
        let valid_support = chol_decl.ty.support == Support::CholCorr(w.feature_dim)
            || chol_decl.ty.support == Support::CholCov(w.feature_dim, w.feature_dim)
            || chol_decl.ty.support == Support::Spd(w.feature_dim);
        if chol_decl.ty.dtype != Dtype::Real
            || chol_decl.ty.dims != [w.feature_dim, w.feature_dim]
            || !valid_support
        {
            return Err(CertError::InvalidBlockDiagMv(
                "prior_chol_corr_var must be CholCorr/Spd[feature_dim, feature_dim]".into(),
            ));
        }
    }
    let sigma_decl = pre
        .state_vars
        .iter()
        .chain(&pre.data_vars)
        .find(|v| v.id == w.obs_sigma_var)
        .ok_or_else(|| CertError::InvalidBlockDiagMv("obs_sigma_var not found".into()))?;
    if sigma_decl.ty.dtype != Dtype::Real
        || !sigma_decl.ty.dims.is_empty()
        || !var_has_nonneg_lower_support(pre, w.obs_sigma_var)
    {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_sigma_var must be strictly positive scalar Real".into(),
        ));
    }
    let design_decl = pre
        .data_vars
        .iter()
        .find(|v| v.id == w.design_var)
        .ok_or_else(|| CertError::InvalidBlockDiagMv("design_var not in data_vars".into()))?;
    if design_decl.ty.dtype != Dtype::Real
        || design_decl.ty.dims.len() != 2
        || design_decl.ty.dims[1] != w.feature_dim
    {
        return Err(CertError::InvalidBlockDiagMv(
            "design_var must be Real[obs_dim, feature_dim]".into(),
        ));
    }
    let obs_dim = design_decl.ty.dims[0];
    let group_decl = pre
        .data_vars
        .iter()
        .find(|v| v.id == w.group_map_var)
        .ok_or_else(|| CertError::InvalidBlockDiagMv("group_map_var not in data_vars".into()))?;
    if group_decl.ty.dtype != Dtype::Index(w.group_dim) || group_decl.ty.dims != [obs_dim] {
        return Err(CertError::InvalidBlockDiagMv(
            "group_map_var must be Index(group_dim)[obs_dim]".into(),
        ));
    }
    let y_decl = pre
        .data_vars
        .iter()
        .find(|v| v.id == w.obs_y_var)
        .ok_or_else(|| CertError::InvalidBlockDiagMv("obs_y_var not in data_vars".into()))?;
    if y_decl.ty.dtype != Dtype::Real || y_decl.ty.dims != [obs_dim] {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_y_var must be Real[obs_dim]".into(),
        ));
    }
    Ok(obs_dim)
}

fn unwrap_deterministic(d: &Density<Constrained>, mut expr: ExprId) -> ExprId {
    let mut visited = Vec::new();
    while let Some(ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    }) = d.exprs.get(expr).map(|n| &n.kind)
    {
        if visited.contains(vid) {
            break;
        }
        let Some(init) = d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
        else {
            break;
        };
        visited.push(*vid);
        expr = init;
    }
    expr
}

fn is_diag_of_var(d: &Density<Constrained>, expr: ExprId, dim: DimId, var: VarId) -> bool {
    let expr = unwrap_deterministic(d, expr);
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::LinOp(LinOp::Diag {
            dim: op_dim,
            diag,
        })) if *op_dim == dim && is_var_ref(d, *diag, var)
    )
}

fn matches_mv_chol_scale(
    d: &Density<Constrained>,
    expr: ExprId,
    w: &LogQuadBlockDiagMvWitness,
) -> bool {
    let expr = unwrap_deterministic(d, expr);
    match (w.prior_tau_var, w.prior_chol_corr_var) {
        (Some(tau_id), Some(chol_id)) => match d.exprs.get(expr).map(|n| &n.kind) {
            Some(ExprKind::Contract { inputs, output }) => {
                inputs.len() == 2
                    && output.as_slice() == [0, 2]
                    && inputs[0].1.as_slice() == [0, 1]
                    && inputs[1].1.as_slice() == [1, 2]
                    && is_diag_of_var(d, inputs[0].0, w.feature_dim, tau_id)
                    && is_var_ref(d, unwrap_deterministic(d, inputs[1].0), chol_id)
            }
            Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) => {
                args.len() == 2
                    && is_var_ref(d, unwrap_deterministic(d, args[0]), tau_id)
                    && is_var_ref(d, unwrap_deterministic(d, args[1]), chol_id)
            }
            _ => false,
        },
        (None, Some(chol_id)) => is_var_ref(d, expr, chol_id),
        (Some(tau_id), None) => is_diag_of_var(d, expr, w.feature_dim, tau_id),
        (None, None) => false,
    }
}

fn is_indexed_beta_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    w: &LogQuadBlockDiagMvWitness,
    obs_dim: DimId,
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
    *dim == w.group_dim
        && is_var_ref(d, *source, w.eliminated_var)
        && is_plate_gather(d, *index, w.group_map_var, obs_dim)
}

fn matches_mv_dot_mean(
    d: &Density<Constrained>,
    expr: ExprId,
    w: &LogQuadBlockDiagMvWitness,
    obs_dim: DimId,
) -> bool {
    let Some(ExprKind::Contract { inputs, output }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if inputs.len() != 2 || !output.is_empty() || inputs[0].1.len() != 1 || inputs[1].1.len() != 1 {
        return false;
    }
    if inputs[0].1[0] != inputs[1].1[0] {
        return false;
    }
    let a = inputs[0].0;
    let b = inputs[1].0;
    (is_plate_gather(d, a, w.design_var, obs_dim) && is_indexed_beta_gather(d, b, w, obs_dim))
        || (is_plate_gather(d, b, w.design_var, obs_dim)
            && is_indexed_beta_gather(d, a, w, obs_dim))
}
