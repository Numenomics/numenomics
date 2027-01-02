//! Pass 4 non-centered log-quadratic (`LogQuadNonCenteredBlockDiag` and multivariate
//! `LogQuadNonCenteredBlockDiagMv`) Gaussian elimination verifiers.

use super::expr_walk::{
    classify_obs_scale, collect_expr_vars, expr_has_free_plate_index, expr_plate_indices_subset,
    expr_refs_var, factor_refs_var, is_algebraically_positive, is_const_num, is_direct_var_ref,
    is_plate_gather, is_strictly_data_mask, is_var_ref, matches_indexed_ref,
    matches_opt_expr_or_const, support_bounds_ref_var,
};
use super::frame::{
    CertError, FrameDetVars, ensure_frame_preserved, ensure_fresh_factor_id,
    extract_raw_marginal_potential, find_factor, verify_pruned_det_vars_no_leaks,
};
use crate::cert::{
    KERNEL_LOGQUAD_NC_2D_COND_LINEAR, KERNEL_LOGQUAD_NC_2D_COND_PREC,
    KERNEL_LOGQUAD_NC_2D_MARGINAL, KERNEL_LOGQUAD_NC_COND_LINEAR, KERNEL_LOGQUAD_NC_COND_PREC,
    KERNEL_LOGQUAD_NC_MV_COND_LINEAR, KERNEL_LOGQUAD_NC_MV_COND_PREC,
    LogQuadNonCentered2dBlockDiagWitness, LogQuadNonCenteredBlockDiagMvWitness,
    LogQuadNonCenteredBlockDiagWitness, NonCentered2dCoupling, NonCentered2dTermWitness,
    ObsIndexSpec,
};
use numenomics_model::{
    Atom, Constrained, Density, DimId, DistFamily, DistModifier, Dtype, ExprId, ExprKind, Factor,
    FactorKind, FactorRole, LinOp, Literal, MapOp, Stage, Support, VarId,
};
use std::collections::BTreeSet;

#[allow(clippy::too_many_lines)]
pub(super) fn verify_logquad_nc_block_diag(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadNonCenteredBlockDiagWitness,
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

    // 3. Prior factor matches unmodified `plate g in plate_dim { z[g] ~ normal(0, 1) }`.
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    if !is_std_normal_prior(pre, prior, w.eliminated_var, w.plate_dim) {
        return Err(CertError::InvalidPriorFactor(
            "must be unmodified Latent Normal(0, 1) over Gather(eliminated_var, plate_dim, PlateIndex)"
                .into(),
        ));
    }

    // 4. Scalar prior location/scale expressions (when present) must be plate-free scalars.
    if let Some(mu) = w.prior_mean
        && !is_scalar_nc_param(pre, mu)
    {
        return Err(CertError::InvalidObsFactor(
            "non-centered prior_mean must be a plate-free scalar constant or parameter".into(),
        ));
    }
    if let Some(tau) = w.prior_sd
        && !is_scalar_nc_param(pre, tau)
    {
        return Err(CertError::InvalidObsFactor(
            "non-centered prior_sd must be a plate-free scalar constant or parameter".into(),
        ));
    }

    // 5. Observation factor matches `observe y[...] ~ normal(mu + tau * z[...], obs_sd)`.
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
            && matches_nc_affine_indexed(
                pre,
                args[0],
                w.eliminated_var,
                w.plate_dim,
                &w.obs_index,
                w.prior_mean,
                w.prior_sd,
            ) => {}
        _ => {
            return Err(CertError::InvalidObsFactor(
                "must be unmodified Observed Normal with non-centered affine mean over eliminated_var"
                    .into(),
            ));
        }
    }

    // 6. Exhaustiveness: eliminated_var (and pruned deterministic vars) may not leak into
    //    prior_mean, prior_sd, obs_sd, support bounds, or any surviving factor.
    let eliminated = [w.eliminated_var];
    if w.prior_mean
        .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
        || w.prior_sd
            .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
        || expr_refs_var(pre, w.obs_sd, w.eliminated_var)
        || support_bounds_ref_var(pre, w.eliminated_var)
    {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for factor in &pre.factors {
        if factor.id != w.prior_factor_id && factor.id != w.obs_factor_id {
            if factor_refs_var(pre, factor, w.eliminated_var) {
                return Err(CertError::LeakedVariableReference(w.eliminated_var));
            }
            for &det_id in &w.pruned_det_vars {
                if factor_refs_var(pre, factor, det_id) {
                    return Err(CertError::LeakedVariableReference(det_id));
                }
            }
        }
    }

    // 7. Strict positivity & indexing of `obs_sd`. (Posterior precision `1 + tau^2 * W >= 1 > 0`
    //    unconditionally for all finite real `tau`, so `prior_sd` requires no positivity guard.)
    if !is_algebraically_positive(pre, w.obs_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.obs_sd));
    }
    if classify_obs_scale(pre, w.obs_sd, w.plate_dim, &w.obs_index).is_none() {
        return Err(CertError::InvalidObsFactor(
            "obs_sd must be a scalar, data `se[i]` over the observation plate, or data `se[g[i]]` through the certified index map"
                .into(),
        ));
    }

    // 8. Verify frame preservation, deterministic pruning leak checks, and post factors.
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Pruned(&w.pruned_det_vars),
        CertError::InvalidPostFactors,
    )?;
    verify_pruned_det_vars_no_leaks(post, &eliminated, &w.pruned_det_vars)?;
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
    collect_expr_vars(pre, w.obs_sd, &mut expected_scope);
    let mut expected_args = vec![w.obs_sd];
    if let Some(mu) = w.prior_mean {
        collect_expr_vars(pre, mu, &mut expected_scope);
        expected_args.push(mu);
    }
    if let Some(tau) = w.prior_sd {
        collect_expr_vars(pre, tau, &mut expected_scope);
        expected_args.push(tau);
    }
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "non-centered 1D")?;
    let valid_marginal_call = post.exprs.get(marg_expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == "logquad.non_centered_block_diag_marginal"
                    && args.as_slice() == expected_args.as_slice()
        )
    });
    if !valid_marginal_call {
        return Err(CertError::InvalidPostFactors(
            "marginal potential must call `logquad.non_centered_block_diag_marginal` with certified args"
                .into(),
        ));
    }
    if factor_refs_var(post, marginal, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for &det_id in &w.pruned_det_vars {
        if factor_refs_var(post, marginal, det_id) {
            return Err(CertError::LeakedVariableReference(det_id));
        }
    }

    // 9. Verify certified non-centered conditional reconstruction expressions in `post.exprs`.
    verify_nc_1d_reconstruct_exprs(post, w)?;

    Ok(())
}

/// Verifies that `w.reconstruct_precision` and `w.reconstruct_linear` encode the exact
/// non-centered 1D conditional posterior `P_g = 1 + tau^2 * W_g` and
/// `b_g = tau * sum_{i: idx[i]=g} (y_i - mu) / obs_sd_i^2`.
fn verify_nc_1d_reconstruct_exprs(
    post: &Density<Constrained>,
    w: &LogQuadNonCenteredBlockDiagWitness,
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
                if kernel.0 == KERNEL_LOGQUAD_NC_COND_PREC
                    && args.len() == expected_prec_len
                    && matches_opt_expr_or_const(post, args[0], w.prior_sd, 1.0)
                    && args[1] == w.obs_sd
                    && index_map_var.is_none_or(|idx| is_direct_var_ref(post, args[2], idx))
        )
    });
    if !valid_prec {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_precision must call `{KERNEL_LOGQUAD_NC_COND_PREC}` with certified [prior_sd, obs_sd, index_map?] args"
        )));
    }

    let expected_lin_len = 4 + usize::from(index_map_var.is_some());
    let valid_lin = post.exprs.get(w.reconstruct_linear).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == KERNEL_LOGQUAD_NC_COND_LINEAR
                    && args.len() == expected_lin_len
                    && is_direct_var_ref(post, args[0], w.obs_var)
                    && matches_opt_expr_or_const(post, args[1], w.prior_mean, 0.0)
                    && matches_opt_expr_or_const(post, args[2], w.prior_sd, 1.0)
                    && args[3] == w.obs_sd
                    && index_map_var.is_none_or(|idx| is_direct_var_ref(post, args[4], idx))
        )
    });
    if !valid_lin {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_linear must call `{KERNEL_LOGQUAD_NC_COND_LINEAR}` with certified [obs_var, prior_mean, prior_sd, obs_sd, index_map?] args"
        )));
    }

    for &expr in &[w.reconstruct_precision, w.reconstruct_linear] {
        if expr_refs_var(post, expr, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
        for &det_id in &w.pruned_det_vars {
            if expr_refs_var(post, expr, det_id) {
                return Err(CertError::LeakedVariableReference(det_id));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
pub(super) fn verify_logquad_nc_block_diag_mv(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadNonCenteredBlockDiagMvWitness,
) -> Result<(), CertError> {
    if w.terms.len() < 2 {
        return Err(CertError::InvalidBlockDiagMv(
            "non-centered multivariate BlockDiag elimination requires at least 2 coupled terms"
                .into(),
        ));
    }
    if !pre.dims.iter().any(|d| d.id == w.group_dim) {
        return Err(CertError::InvalidBlockDiagMv(
            "group_dim not found in pre.dims".into(),
        ));
    }
    let obs_plate = match w.obs_index {
        ObsIndexSpec::DirectPlate => w.group_dim,
        ObsIndexSpec::IndexedMap {
            obs_dim,
            index_map_var,
        } => {
            if !pre.data_vars.iter().any(|v| {
                v.id == index_map_var
                    && v.ty.dtype == Dtype::Index(w.group_dim)
                    && v.ty.dims == [obs_dim]
            }) {
                return Err(CertError::InvalidBlockDiagMv(
                    "index_map_var must be Index(group_dim)[obs_dim] in data_vars".into(),
                ));
            }
            obs_dim
        }
    };
    if !pre
        .data_vars
        .iter()
        .any(|v| v.id == w.obs_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
    {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_var must be Real[obs_plate] in data_vars".into(),
        ));
    }

    // 1. Validate distinct eliminated state vars, distinct standard-normal priors, and covariates.
    let mut eliminated_vars = Vec::with_capacity(w.terms.len());
    let mut eliminated_factors = Vec::with_capacity(w.terms.len() + 1);
    for term in &w.terms {
        if eliminated_vars.contains(&term.eliminated_var) {
            return Err(CertError::InvalidBlockDiagMv(
                "duplicate eliminated_var in non-centered mv terms".into(),
            ));
        }
        if eliminated_factors.contains(&term.prior_factor_id)
            || term.prior_factor_id == w.obs_factor_id
        {
            return Err(CertError::InvalidBlockDiagMv(
                "duplicate or colliding prior_factor_id in non-centered mv terms".into(),
            ));
        }
        let elim = pre
            .state_vars
            .iter()
            .find(|v| v.id == term.eliminated_var)
            .ok_or_else(|| {
                CertError::InvalidEliminatedVar(term.eliminated_var, "not in pre.state_vars".into())
            })?;
        if elim.ty.dtype != Dtype::Real
            || elim.ty.support != Support::Real
            || elim.ty.dims != [w.group_dim]
        {
            return Err(CertError::InvalidEliminatedVar(
                term.eliminated_var,
                "must be Real[group_dim] with unconstrained Support::Real".into(),
            ));
        }
        let prior = find_factor(&pre.factors, term.prior_factor_id)
            .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
        if !is_std_normal_prior(pre, prior, term.eliminated_var, w.group_dim) {
            return Err(CertError::InvalidPriorFactor(
                "each non-centered mv term must have unmodified Latent Normal(0, 1) prior".into(),
            ));
        }
        if let Some(mu) = term.prior_mean
            && !is_scalar_nc_param(pre, mu)
        {
            return Err(CertError::InvalidBlockDiagMv(
                "non-centered mv prior_mean must be a plate-free scalar".into(),
            ));
        }
        if let Some(tau) = term.prior_sd
            && !is_scalar_nc_param(pre, tau)
        {
            return Err(CertError::InvalidBlockDiagMv(
                "non-centered mv prior_sd must be a plate-free scalar".into(),
            ));
        }
        if let Some(cov_var) = term.covariate_var
            && !pre
                .data_vars
                .iter()
                .any(|v| v.id == cov_var && v.ty.dtype == Dtype::Real && v.ty.dims == [obs_plate])
        {
            return Err(CertError::InvalidBlockDiagMv(
                "covariate_var must be Real[obs_plate] in data_vars".into(),
            ));
        }
        eliminated_vars.push(term.eliminated_var);
        eliminated_factors.push(term.prior_factor_id);
    }
    eliminated_factors.push(w.obs_factor_id);

    // 2. Post state vars must equal pre state vars minus all eliminated vars.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| !eliminated_vars.contains(&v.id))
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Observation factor matches `observe y[...] ~ normal(sum_r cov_r * (mu_r + tau_r * z_r[...]), obs_sd)`.
    let obs = find_factor(&pre.factors, w.obs_factor_id)
        .ok_or_else(|| CertError::InvalidObsFactor("obs factor not found".into()))?;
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
            && is_plate_gather(pre, *value, w.obs_var, obs_plate) =>
        {
            let mut summands = Vec::new();
            flatten_add_tree(pre, args[0], &mut summands);
            if summands.len() != w.terms.len() {
                return Err(CertError::InvalidObsFactor(
                    "observation mean additive term count does not match witness terms".into(),
                ));
            }
            for (&summand, term) in summands.iter().zip(&w.terms) {
                let matched = match term.covariate_var {
                    None => matches_nc_affine_indexed(
                        pre,
                        summand,
                        term.eliminated_var,
                        w.group_dim,
                        &w.obs_index,
                        term.prior_mean,
                        term.prior_sd,
                    ),
                    Some(cov_var) => matches_nc_weighted_term(
                        pre,
                        summand,
                        cov_var,
                        obs_plate,
                        term.eliminated_var,
                        w.group_dim,
                        &w.obs_index,
                        term.prior_mean,
                        term.prior_sd,
                    ),
                };
                if !matched {
                    return Err(CertError::InvalidObsFactor(
                        "observation mean summand does not match certified non-centered mv term"
                            .into(),
                    ));
                }
            }
        }
        _ => {
            return Err(CertError::InvalidObsFactor(
                "must be unmodified Observed Normal over y[i] with certified non-centered linear predictor"
                    .into(),
            ));
        }
    }

    // 4. Exhaustiveness: none of the eliminated vars (or pruned det vars) may leak outside certified factors.
    for &elim_id in &eliminated_vars {
        if expr_refs_var(pre, w.obs_sd, elim_id) || support_bounds_ref_var(pre, elim_id) {
            return Err(CertError::LeakedVariableReference(elim_id));
        }
        for term in &w.terms {
            if term
                .prior_mean
                .is_some_and(|e| expr_refs_var(pre, e, elim_id))
                || term
                    .prior_sd
                    .is_some_and(|e| expr_refs_var(pre, e, elim_id))
            {
                return Err(CertError::LeakedVariableReference(elim_id));
            }
        }
    }
    for factor in &pre.factors {
        if !eliminated_factors.contains(&factor.id) {
            for &elim_id in &eliminated_vars {
                if factor_refs_var(pre, factor, elim_id) {
                    return Err(CertError::LeakedVariableReference(elim_id));
                }
            }
            for &det_id in &w.pruned_det_vars {
                if factor_refs_var(pre, factor, det_id) {
                    return Err(CertError::LeakedVariableReference(det_id));
                }
            }
        }
    }

    // 5. Strict positivity & indexing of `obs_sd`.
    if !is_algebraically_positive(pre, w.obs_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.obs_sd));
    }
    if classify_obs_scale(pre, w.obs_sd, w.group_dim, &w.obs_index).is_none() {
        return Err(CertError::InvalidObsFactor(
            "obs_sd must be a scalar, data `se[i]`, or data `se[g[i]]` through the certified index map"
                .into(),
        ));
    }

    // 6. Verify frame preservation, deterministic pruning leak checks, and post factors.
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Pruned(&w.pruned_det_vars),
        CertError::InvalidPostFactors,
    )?;
    verify_pruned_det_vars_no_leaks(post, &eliminated_vars, &w.pruned_det_vars)?;
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| !eliminated_factors.contains(&f.id))
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for non-centered mv BlockDiag elimination".into(),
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
    collect_expr_vars(pre, w.obs_sd, &mut expected_scope);
    let mut expected_args = vec![w.obs_sd];
    for term in &w.terms {
        if let Some(mu) = term.prior_mean {
            collect_expr_vars(pre, mu, &mut expected_scope);
            expected_args.push(mu);
        }
        if let Some(tau) = term.prior_sd {
            collect_expr_vars(pre, tau, &mut expected_scope);
            expected_args.push(tau);
        }
    }
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "non-centered MV")?;
    let valid_marginal_call = post.exprs.get(marg_expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Call { kernel, args }
                if kernel.0 == "logquad.non_centered_block_diag_mv_marginal"
                    && args.as_slice() == expected_args.as_slice()
        )
    });
    if !valid_marginal_call {
        return Err(CertError::InvalidPostFactors(
            "marginal potential must call `logquad.non_centered_block_diag_mv_marginal` with certified args"
                .into(),
        ));
    }
    for &elim_id in &eliminated_vars {
        if factor_refs_var(post, marginal, elim_id) {
            return Err(CertError::LeakedVariableReference(elim_id));
        }
    }
    for &det_id in &w.pruned_det_vars {
        if factor_refs_var(post, marginal, det_id) {
            return Err(CertError::LeakedVariableReference(det_id));
        }
    }

    // 7. Verify certified non-centered MV conditional reconstruction expressions in `post.exprs`.
    verify_nc_mv_reconstruct_exprs(post, w, &eliminated_vars)?;

    Ok(())
}

/// Verifies that `w.reconstruct_precision` and `w.reconstruct_linear` encode the exact
/// non-centered MV conditional posterior `P_g = I_K + L_0^T (X_g^T W_g X_g) L_0` and
/// `b_g = L_0^T X_g^T W_g (y_g - X_g mu)`.
fn verify_nc_mv_reconstruct_exprs(
    post: &Density<Constrained>,
    w: &LogQuadNonCenteredBlockDiagMvWitness,
    eliminated_vars: &[VarId],
) -> Result<(), CertError> {
    let index_map_var = match w.obs_index {
        ObsIndexSpec::DirectPlate => None,
        ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(index_map_var),
    };
    let k = w.terms.len();
    let expected_prec_len = 1 + 2 * k + usize::from(index_map_var.is_some());
    let valid_prec = post.exprs.get(w.reconstruct_precision).is_some_and(|node| {
        let ExprKind::Call { kernel, args } = &node.kind else {
            return false;
        };
        if kernel.0 != KERNEL_LOGQUAD_NC_MV_COND_PREC
            || args.len() != expected_prec_len
            || args[0] != w.obs_sd
        {
            return false;
        }
        for (idx, term) in w.terms.iter().enumerate() {
            let base = 1 + 2 * idx;
            if !matches_opt_expr_or_const(post, args[base], term.prior_sd, 1.0) {
                return false;
            }
            let cov_ok = match term.covariate_var {
                Some(cv) => is_direct_var_ref(post, args[base + 1], cv),
                None => is_const_num(post, args[base + 1], 1.0),
            };
            if !cov_ok {
                return false;
            }
        }
        index_map_var.is_none_or(|idx_var| is_direct_var_ref(post, args[1 + 2 * k], idx_var))
    });
    if !valid_prec {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_precision must call `{KERNEL_LOGQUAD_NC_MV_COND_PREC}` with certified [obs_sd, (prior_sd, cov)*, index_map?] args"
        )));
    }

    let expected_lin_len = 2 + 3 * k + usize::from(index_map_var.is_some());
    let valid_lin = post.exprs.get(w.reconstruct_linear).is_some_and(|node| {
        let ExprKind::Call { kernel, args } = &node.kind else {
            return false;
        };
        if kernel.0 != KERNEL_LOGQUAD_NC_MV_COND_LINEAR
            || args.len() != expected_lin_len
            || !is_direct_var_ref(post, args[0], w.obs_var)
            || args[1] != w.obs_sd
        {
            return false;
        }
        for (idx, term) in w.terms.iter().enumerate() {
            let base = 2 + 3 * idx;
            if !matches_opt_expr_or_const(post, args[base], term.prior_mean, 0.0)
                || !matches_opt_expr_or_const(post, args[base + 1], term.prior_sd, 1.0)
            {
                return false;
            }
            let cov_ok = match term.covariate_var {
                Some(cv) => is_direct_var_ref(post, args[base + 2], cv),
                None => is_const_num(post, args[base + 2], 1.0),
            };
            if !cov_ok {
                return false;
            }
        }
        index_map_var.is_none_or(|idx_var| is_direct_var_ref(post, args[2 + 3 * k], idx_var))
    });
    if !valid_lin {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_linear must call `{KERNEL_LOGQUAD_NC_MV_COND_LINEAR}` with certified [obs_var, obs_sd, (prior_mean, prior_sd, cov)*, index_map?] args"
        )));
    }

    for &expr in &[w.reconstruct_precision, w.reconstruct_linear] {
        for &elim_id in eliminated_vars {
            if expr_refs_var(post, expr, elim_id) {
                return Err(CertError::LeakedVariableReference(elim_id));
            }
        }
        for &det_id in &w.pruned_det_vars {
            if expr_refs_var(post, expr, det_id) {
                return Err(CertError::LeakedVariableReference(det_id));
            }
        }
    }
    Ok(())
}

fn is_std_normal_prior(
    d: &Density<Constrained>,
    factor: &Factor,
    var: VarId,
    plate_dim: DimId,
) -> bool {
    matches!(
        &factor.kind,
        FactorKind::Dist {
            family: DistFamily::Normal,
            value,
            args,
            role: FactorRole::Latent,
        } if factor.modifier.is_none()
            && factor.plates == [plate_dim]
            && args.len() == 2
            && is_plate_gather(d, *value, var, plate_dim)
            && is_exact_zero_lit(d, args[0])
            && is_exact_one_lit(d, args[1])
    )
}

fn is_exact_zero_lit(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => *v == 0.0,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => *v == 0,
        _ => false,
    }
}

fn is_exact_one_lit(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => (*v - 1.0).abs() == 0.0,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        }) => *v == 1,
        _ => false,
    }
}

fn is_scalar_nc_param(d: &Density<Constrained>, expr: ExprId) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        }) => v.is_finite(),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(_)),
            ..
        }) => true,
        Some(ExprKind::Map {
            op: MapOp::Neg,
            args,
        }) if args.len() == 1 => is_scalar_nc_param(d, args[0]),
        Some(ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        }) => d
            .state_vars
            .iter()
            .chain(&d.data_vars)
            .any(|v| v.id == *vid && v.ty.dtype == Dtype::Real && v.ty.dims.is_empty()),
        _ => false,
    }
}

fn matches_affine_form(
    d: &Density<Constrained>,
    expr: ExprId,
    is_z: &impl Fn(ExprId) -> bool,
    prior_mean: Option<ExprId>,
    prior_sd: Option<ExprId>,
) -> bool {
    let is_scaled_z = |e: ExprId, tau: ExprId| -> bool {
        matches!(
            d.exprs.get(e).map(|n| &n.kind),
            Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) if args.len() == 2
                && ((args[0] == tau && is_z(args[1])) || (args[1] == tau && is_z(args[0])))
        )
    };
    match (prior_mean, prior_sd) {
        (None, None) => is_z(expr),
        (None, Some(tau)) => is_scaled_z(expr, tau),
        (Some(mu), None) => matches!(
            d.exprs.get(expr).map(|n| &n.kind),
            Some(ExprKind::Map {
                op: MapOp::Add,
                args,
            }) if args.len() == 2
                && ((args[0] == mu && is_z(args[1])) || (args[1] == mu && is_z(args[0])))
        ),
        (Some(mu), Some(tau)) => matches!(
            d.exprs.get(expr).map(|n| &n.kind),
            Some(ExprKind::Map {
                op: MapOp::Add,
                args,
            }) if args.len() == 2
                && ((args[0] == mu && is_scaled_z(args[1], tau))
                    || (args[1] == mu && is_scaled_z(args[0], tau)))
        ),
    }
}

fn matches_nc_affine_indexed(
    d: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    plate_dim: DimId,
    obs_index: &ObsIndexSpec,
    prior_mean: Option<ExprId>,
    prior_sd: Option<ExprId>,
) -> bool {
    // Form A: direct indexed affine expression `mu + tau * z[idx]` inside observation mean.
    if matches_affine_form(
        d,
        expr,
        &|e| matches_indexed_ref(d, e, z_var, plate_dim, obs_index),
        prior_mean,
        prior_sd,
    ) {
        return true;
    }
    // Form B: gathered deterministic variable `det[idx]` whose init is `mu + tau * z`.
    let Some(ExprKind::Gather {
        source,
        dim,
        axis: 0,
        ..
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if *dim != plate_dim {
        return false;
    }
    let Some(ExprKind::Atom {
        atom: Atom::Ref(det_vid),
        ..
    }) = d.exprs.get(*source).map(|n| &n.kind)
    else {
        return false;
    };
    if !matches_indexed_ref(d, expr, *det_vid, plate_dim, obs_index) {
        return false;
    }
    let Some(det) = d.deterministic_vars.iter().find(|v| v.id == *det_vid) else {
        return false;
    };
    if det.ty.dtype != Dtype::Real || det.ty.dims != [plate_dim] {
        return false;
    }
    let Some(mut cur_expr) = det.init else {
        return false;
    };
    let mut visited = vec![*det_vid];
    while let Some(ExprKind::Atom {
        atom: Atom::Ref(alias_vid),
        ..
    }) = d.exprs.get(cur_expr).map(|n| &n.kind)
    {
        if *alias_vid == z_var || visited.contains(alias_vid) {
            break;
        }
        let Some(next_init) = d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *alias_vid && v.ty.dims == [plate_dim])
            .and_then(|v| v.init)
        else {
            break;
        };
        visited.push(*alias_vid);
        cur_expr = next_init;
    }
    matches_affine_form(
        d,
        cur_expr,
        &|e| is_var_ref(d, e, z_var),
        prior_mean,
        prior_sd,
    )
}

#[allow(clippy::too_many_arguments)]
fn matches_nc_weighted_term(
    d: &Density<Constrained>,
    expr: ExprId,
    cov_var: VarId,
    obs_plate: DimId,
    z_var: VarId,
    group_dim: DimId,
    obs_index: &ObsIndexSpec,
    prior_mean: Option<ExprId>,
    prior_sd: Option<ExprId>,
) -> bool {
    let Some(ExprKind::Map {
        op: MapOp::Mul,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    (is_plate_gather(d, args[0], cov_var, obs_plate)
        && matches_nc_affine_indexed(
            d, args[1], z_var, group_dim, obs_index, prior_mean, prior_sd,
        ))
        || (is_plate_gather(d, args[1], cov_var, obs_plate)
            && matches_nc_affine_indexed(
                d, args[0], z_var, group_dim, obs_index, prior_mean, prior_sd,
            ))
}

fn flatten_add_tree(d: &Density<Constrained>, expr: ExprId, out: &mut Vec<ExprId>) {
    if let Some(ExprKind::Map {
        op: MapOp::Add,
        args,
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && args.len() == 2
    {
        flatten_add_tree(d, args[0], out);
        flatten_add_tree(d, args[1], out);
        return;
    }
    out.push(expr);
}

#[allow(clippy::too_many_lines)]
pub(super) fn verify_logquad_nc_2d_block_diag(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &LogQuadNonCentered2dBlockDiagWitness,
) -> Result<(), CertError> {
    if w.feature_dim == w.group_dim
        || !pre.dims.iter().any(|d| d.id == w.feature_dim)
        || !pre.dims.iter().any(|d| d.id == w.group_dim)
    {
        return Err(CertError::InvalidBlockDiagMv(
            "feature_dim and group_dim must exist and be distinct".into(),
        ));
    }
    if w.terms.is_empty() {
        return Err(CertError::InvalidBlockDiagMv(
            "non-centered 2D BlockDiag elimination requires at least one random-effect term".into(),
        ));
    }

    // 1. Eliminated variable is unconstrained `Real[feature_dim, group_dim]`.
    let elim = pre
        .state_vars
        .iter()
        .find(|v| v.id == w.eliminated_var)
        .ok_or_else(|| {
            CertError::InvalidEliminatedVar(w.eliminated_var, "not in pre.state_vars".into())
        })?;
    if elim.ty.dtype != Dtype::Real
        || elim.ty.support != Support::Real
        || elim.ty.dims != [w.feature_dim, w.group_dim]
    {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "must be Real[feature_dim, group_dim] with unconstrained Support::Real".into(),
        ));
    }

    // 2. Post state variables equal `pre.state_vars \ {eliminated_var}`.
    let expected_post_vars: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| v.id != w.eliminated_var)
        .cloned()
        .collect();
    if post.state_vars != expected_post_vars {
        return Err(CertError::SurvivingStateMismatch);
    }

    // 3. Prior factor matches unmodified 2D `z[m, g] ~ normal(0, 1)`.
    if w.prior_factor_id == w.obs_factor_id {
        return Err(CertError::InvalidPriorFactor(
            "prior_factor_id collides with obs_factor_id".into(),
        ));
    }
    let prior = find_factor(&pre.factors, w.prior_factor_id)
        .ok_or_else(|| CertError::InvalidPriorFactor("prior factor not found".into()))?;
    if !is_std_normal_2d_prior(pre, prior, w.eliminated_var, w.feature_dim, w.group_dim) {
        return Err(CertError::InvalidPriorFactor(
            "must be unmodified Latent Normal(0, 1) over z[feature_dim, group_dim]".into(),
        ));
    }

    // 4. Validate observation index, response var, coupling, and Stage::Data covariates.
    let obs_plate = match w.obs_index {
        ObsIndexSpec::DirectPlate => w.group_dim,
        ObsIndexSpec::IndexedMap {
            obs_dim,
            index_map_var,
        } => {
            if !pre.data_vars.iter().any(|v| {
                v.id == index_map_var
                    && v.ty.dtype == Dtype::Index(w.group_dim)
                    && v.ty.dims == [obs_dim]
            }) {
                return Err(CertError::InvalidObsFactor(
                    "index_map_var must be Index(group_dim)[obs_dim] in data_vars".into(),
                ));
            }
            obs_dim
        }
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

    match w.coupling {
        NonCentered2dCoupling::Uncorrelated => {
            let mut seen_rows = BTreeSet::new();
            for term in &w.terms {
                if !seen_rows.insert(term.row_idx) {
                    return Err(CertError::InvalidBlockDiagMv(
                        "duplicate row_idx in uncorrelated 2D non-centered terms".into(),
                    ));
                }
                if let Some(sd_e) = term.sd_expr {
                    if expr_has_free_plate_index(pre, sd_e) {
                        return Err(CertError::InvalidBlockDiagMv(
                            "uncorrelated 2D term sd_expr must be plate-free".into(),
                        ));
                    }
                    if expr_refs_var(pre, sd_e, w.eliminated_var) {
                        return Err(CertError::LeakedVariableReference(w.eliminated_var));
                    }
                    for &det_id in &w.pruned_det_vars {
                        if expr_refs_var(pre, sd_e, det_id) {
                            return Err(CertError::LeakedVariableReference(det_id));
                        }
                    }
                }
            }
        }
        NonCentered2dCoupling::Correlated { sd_var, chol_var } => {
            if sd_var.is_none() && chol_var.is_none() {
                return Err(CertError::InvalidBlockDiagMv(
                    "correlated 2D coupling requires at least sd_var or chol_var".into(),
                ));
            }
            if let Some(sd_id) = sd_var {
                if sd_id == w.eliminated_var {
                    return Err(CertError::LeakedVariableReference(w.eliminated_var));
                }
                if !pre.state_vars.iter().chain(&pre.data_vars).any(|v| {
                    v.id == sd_id && v.ty.dtype == Dtype::Real && v.ty.dims == [w.feature_dim]
                }) {
                    return Err(CertError::InvalidBlockDiagMv(
                        "correlated sd_var must be Real[feature_dim] in state_vars or data_vars"
                            .into(),
                    ));
                }
            }
            if let Some(chol_id) = chol_var {
                if chol_id == w.eliminated_var {
                    return Err(CertError::LeakedVariableReference(w.eliminated_var));
                }
                if !pre.state_vars.iter().chain(&pre.data_vars).any(|v| {
                    v.id == chol_id
                        && v.ty.dtype == Dtype::Real
                        && v.ty.dims == [w.feature_dim, w.feature_dim]
                }) {
                    return Err(CertError::InvalidBlockDiagMv(
                        "correlated chol_var must be Real[feature_dim, feature_dim] in state_vars or data_vars"
                            .into(),
                    ));
                }
            }
            for term in &w.terms {
                if term.sd_expr.is_some() {
                    return Err(CertError::InvalidBlockDiagMv(
                        "correlated 2D terms must not carry per-term sd_expr".into(),
                    ));
                }
            }
        }
    }

    for term in &w.terms {
        if let Some(cov_var) = term.covariate_var
            && !pre.data_vars.iter().any(|v| {
                v.id == cov_var
                    && v.ty.dtype == Dtype::Real
                    && v.ty.dims == [obs_plate]
                    && matches!(v.ty.stage, Stage::Static | Stage::Data)
            })
        {
            return Err(CertError::InvalidObsFactor(
                "covariate_var must be Stage::Data Real[obs_plate] in data_vars".into(),
            ));
        }
    }

    // 5. Verify observation factor, optional Stage::Data `| mi(mask)`, positive obs_sd,
    //    and exact algebraic match of `args[0]` to `base_offset + sum_t term_t`.
    let obs = find_factor(&pre.factors, w.obs_factor_id)
        .ok_or_else(|| CertError::InvalidObsFactor("obs factor not found".into()))?;
    match (w.missing_mask, &obs.modifier) {
        (None, None) => {}
        (Some(mask_expr), Some(DistModifier::Mi { is_missing })) if *is_missing == mask_expr => {
            if expr_refs_var(pre, mask_expr, w.eliminated_var) {
                return Err(CertError::LeakedVariableReference(w.eliminated_var));
            }
            for &det_id in &w.pruned_det_vars {
                if expr_refs_var(pre, mask_expr, det_id) {
                    return Err(CertError::LeakedVariableReference(det_id));
                }
            }
            if !is_strictly_data_mask(pre, mask_expr, obs_plate) {
                return Err(CertError::InvalidObsFactor(
                    "missing_mask must be strictly Stage::Data".into(),
                ));
            }
        }
        _ => {
            return Err(CertError::InvalidObsFactor(
                "obs factor may carry at most a single Stage::Data `| mi(mask)` modifier".into(),
            ));
        }
    }
    if obs.plates != [obs_plate] {
        return Err(CertError::InvalidObsFactor(
            "obs factor plates must match [obs_plate]".into(),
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
            "obs factor must be Observed Normal".into(),
        ));
    };
    if args.len() != 2 || args[1] != w.obs_sd || !is_plate_gather(pre, *value, w.obs_var, obs_plate)
    {
        return Err(CertError::InvalidObsFactor(
            "obs factor must target Gather(obs_var, obs_plate, PlateIndex) with certified obs_sd"
                .into(),
        ));
    }
    if expr_refs_var(pre, w.obs_sd, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for &det_id in &w.pruned_det_vars {
        if expr_refs_var(pre, w.obs_sd, det_id) {
            return Err(CertError::LeakedVariableReference(det_id));
        }
    }
    if !expr_plate_indices_subset(pre, w.obs_sd, obs_plate) {
        return Err(CertError::InvalidObsFactor(
            "obs_sd references a plate index outside obs_plate".into(),
        ));
    }
    if !is_algebraically_positive(pre, w.obs_sd) {
        return Err(CertError::UnprovedPositiveDefiniteness(w.obs_sd));
    }

    // 6. Frame preservation and deterministic pruning checks before inspecting post expressions.
    ensure_frame_preserved(
        pre,
        post,
        FrameDetVars::Pruned(&w.pruned_det_vars),
        CertError::InvalidPostFactors,
    )?;
    verify_pruned_det_vars_no_leaks(post, &[w.eliminated_var], &w.pruned_det_vars)?;

    if !matches_nc_2d_obs_mean(pre, post, args[0], w, obs_plate) {
        return Err(CertError::InvalidObsFactor(
            "observation mean does not match certified 2D non-centered linear predictor".into(),
        ));
    }
    if let Some(off) = w.base_offset {
        if expr_refs_var(post, off, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
        for &det_id in &w.pruned_det_vars {
            if expr_refs_var(post, off, det_id) {
                return Err(CertError::LeakedVariableReference(det_id));
            }
        }
        if !expr_plate_indices_subset(post, off, obs_plate) {
            return Err(CertError::InvalidObsFactor(
                "base_offset references a plate index outside obs_plate".into(),
            ));
        }
    }

    // 7. Exhaustiveness across support bounds, pre deterministics, and unclaimed pre factors.
    if support_bounds_ref_var(pre, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for &det_id in &w.pruned_det_vars {
        if support_bounds_ref_var(pre, det_id) {
            return Err(CertError::LeakedVariableReference(det_id));
        }
    }
    for dv in &pre.deterministic_vars {
        if !w.pruned_det_vars.contains(&dv.id)
            && dv
                .init
                .is_some_and(|e| expr_refs_var(pre, e, w.eliminated_var))
        {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
    }
    for factor in &pre.factors {
        if factor.id != w.prior_factor_id && factor.id != w.obs_factor_id {
            if factor_refs_var(pre, factor, w.eliminated_var) {
                return Err(CertError::LeakedVariableReference(w.eliminated_var));
            }
            for &det_id in &w.pruned_det_vars {
                if factor_refs_var(pre, factor, det_id) {
                    return Err(CertError::LeakedVariableReference(det_id));
                }
            }
        }
    }

    // 8. Verify post factors, canonical marginal potential, and reconstruction expressions.
    ensure_fresh_factor_id(pre, w.marginal_factor_id, "marginal_factor_id")?;
    let surviving_pre: Vec<_> = pre
        .factors
        .iter()
        .filter(|f| f.id != w.prior_factor_id && f.id != w.obs_factor_id)
        .collect();
    if post.factors.len() != surviving_pre.len() + 1 {
        return Err(CertError::InvalidPostFactors(
            "post.factors count mismatch for 2D non-centered BlockDiag elimination".into(),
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
    collect_expr_vars(pre, w.obs_sd, &mut expected_scope);
    if let Some(off) = w.base_offset {
        collect_expr_vars(post, off, &mut expected_scope);
    }
    if let Some(mask) = w.missing_mask {
        collect_expr_vars(pre, mask, &mut expected_scope);
    }
    match w.coupling {
        NonCentered2dCoupling::Uncorrelated => {
            for term in &w.terms {
                if let Some(sd_e) = term.sd_expr {
                    collect_expr_vars(pre, sd_e, &mut expected_scope);
                }
            }
        }
        NonCentered2dCoupling::Correlated { sd_var, chol_var } => {
            if let Some(v) = sd_var {
                expected_scope.push(v);
            }
            if let Some(v) = chol_var {
                expected_scope.push(v);
            }
        }
    }
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "non-centered 2D")?;
    verify_nc_2d_marginal_and_reconstruct_exprs(post, marg_expr, w)?;
    if factor_refs_var(post, marginal, w.eliminated_var) {
        return Err(CertError::LeakedVariableReference(w.eliminated_var));
    }
    for &det_id in &w.pruned_det_vars {
        if factor_refs_var(post, marginal, det_id) {
            return Err(CertError::LeakedVariableReference(det_id));
        }
    }
    Ok(())
}

fn is_const_bool_nc(d: &Density<Constrained>, expr: ExprId, expected: bool) -> bool {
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

fn is_const_usize(d: &Density<Constrained>, expr: ExprId, expected: usize) -> bool {
    d.exprs.get(expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Int(v)),
                dims,
            } if dims.is_empty() && usize::try_from(*v).ok() == Some(expected)
        )
    })
}

fn is_std_normal_2d_prior(
    d: &Density<Constrained>,
    factor: &Factor,
    var: VarId,
    feature_dim: DimId,
    group_dim: DimId,
) -> bool {
    let plates_ok = factor.plates.as_slice() == [feature_dim, group_dim]
        || factor.plates.as_slice() == [group_dim, feature_dim];
    if !plates_ok || factor.modifier.is_some() {
        return false;
    }
    let FactorKind::Dist {
        family: DistFamily::Normal,
        value,
        args,
        role: FactorRole::Latent,
    } = &factor.kind
    else {
        return false;
    };
    if args.len() != 2 || !is_exact_zero_lit(d, args[0]) || !is_exact_one_lit(d, args[1]) {
        return false;
    }
    let Some(ExprKind::Gather {
        source: inner,
        dim: d2,
        axis: 0,
        index: idx2,
    }) = d.exprs.get(*value).map(|n| &n.kind)
    else {
        return false;
    };
    if *d2 != group_dim
        || !matches!(
            d.exprs.get(*idx2).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == group_dim
        )
    {
        return false;
    }
    is_plate_gather(d, *inner, var, feature_dim)
}

#[allow(clippy::too_many_lines)]
fn matches_nc_2d_obs_mean(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    mean_expr: ExprId,
    w: &LogQuadNonCentered2dBlockDiagWitness,
    obs_plate: DimId,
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
    if var_terms.len() != w.terms.len() {
        return false;
    }

    let offset_ok = match (offsets.as_slice(), w.base_offset) {
        ([], None) => true,
        ([(false, single)], Some(off)) if *single == off => true,
        (_, Some(off)) if !offsets.is_empty() => {
            let mut post_offsets = Vec::new();
            decompose_post_offset(post, pre.exprs.len(), off, false, &mut post_offsets)
                && post_offsets == offsets
        }
        _ => false,
    };
    if !offset_ok {
        return false;
    }

    for (&(neg, term_expr), term_w) in var_terms.iter().zip(&w.terms) {
        if neg != term_w.negate {
            return false;
        }
        if !matches_nc_2d_term_with_cov(pre, term_expr, w, term_w, obs_plate) {
            return false;
        }
    }
    true
}

fn matches_nc_2d_term_with_cov(
    pre: &Density<Constrained>,
    expr: ExprId,
    w: &LogQuadNonCentered2dBlockDiagWitness,
    term_w: &NonCentered2dTermWitness,
    obs_plate: DimId,
) -> bool {
    match term_w.covariate_var {
        None => matches_nc_2d_effect(pre, expr, w, term_w),
        Some(cov_var) => {
            let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = pre.exprs.get(expr).map(|n| &n.kind)
            else {
                return false;
            };
            if args.len() != 2 {
                return false;
            }
            (is_plate_gather(pre, args[0], cov_var, obs_plate)
                && matches_nc_2d_effect(pre, args[1], w, term_w))
                || (is_plate_gather(pre, args[1], cov_var, obs_plate)
                    && matches_nc_2d_effect(pre, args[0], w, term_w))
        }
    }
}

fn matches_group_index(
    pre: &Density<Constrained>,
    idx_expr: ExprId,
    group_dim: DimId,
    obs_index: &ObsIndexSpec,
) -> bool {
    match *obs_index {
        ObsIndexSpec::DirectPlate => matches!(
            pre.exprs.get(idx_expr).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == group_dim
        ),
        ObsIndexSpec::IndexedMap {
            obs_dim,
            index_map_var,
        } => is_plate_gather(pre, idx_expr, index_map_var, obs_dim),
    }
}

fn unwrap_pruned_det(pre: &Density<Constrained>, mut expr: ExprId, pruned: &[VarId]) -> ExprId {
    let mut visited = Vec::new();
    while let Some(ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    }) = pre.exprs.get(expr).map(|n| &n.kind)
    {
        if visited.contains(vid) || !pruned.contains(vid) {
            break;
        }
        let Some(init) = pre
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

fn unwrap_any_det(pre: &Density<Constrained>, mut expr: ExprId) -> ExprId {
    let mut visited = Vec::new();
    while let Some(ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    }) = pre.exprs.get(expr).map(|n| &n.kind)
    {
        if visited.contains(vid) {
            break;
        }
        let Some(init) = pre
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

fn is_transpose_of(pre: &Density<Constrained>, expr: ExprId) -> Option<ExprId> {
    match pre.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Contract { inputs, output })
            if inputs.len() == 1
                && inputs[0].1.as_slice() == [0, 1]
                && output.as_slice() == [1, 0] =>
        {
            Some(inputs[0].0)
        }
        _ => None,
    }
}

fn matches_z_row_slice(
    pre: &Density<Constrained>,
    expr: ExprId,
    z_var: VarId,
    feature_dim: DimId,
    row_idx: usize,
) -> bool {
    matches!(
        pre.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Gather {
            source,
            dim,
            axis: 0,
            index,
        }) if *dim == feature_dim
            && is_var_ref(pre, *source, z_var)
            && is_const_usize(pre, *index, row_idx)
    )
}

fn matches_l0_matrix(
    pre: &Density<Constrained>,
    expr: ExprId,
    feature_dim: DimId,
    sd_var: Option<VarId>,
    chol_var: Option<VarId>,
) -> bool {
    let expr = unwrap_any_det(pre, expr);
    let is_diag_sd = |e: ExprId, sd_id: VarId| -> bool {
        let e = unwrap_any_det(pre, e);
        matches!(
            pre.exprs.get(e).map(|n| &n.kind),
            Some(ExprKind::LinOp(LinOp::Diag { dim, diag }))
                if *dim == feature_dim && is_var_ref(pre, *diag, sd_id)
        )
    };
    match (sd_var, chol_var) {
        (Some(sd_id), Some(chol_id)) => match pre.exprs.get(expr).map(|n| &n.kind) {
            Some(ExprKind::Contract { inputs, output }) => {
                inputs.len() == 2
                    && output.as_slice() == [0, 2]
                    && inputs[0].1.as_slice() == [0, 1]
                    && inputs[1].1.as_slice() == [1, 2]
                    && is_diag_sd(inputs[0].0, sd_id)
                    && is_var_ref(pre, unwrap_any_det(pre, inputs[1].0), chol_id)
            }
            Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) if args.len() == 2 => {
                is_var_ref(pre, unwrap_any_det(pre, args[0]), sd_id)
                    && is_var_ref(pre, unwrap_any_det(pre, args[1]), chol_id)
            }
            _ => false,
        },
        (Some(sd_id), None) => is_diag_sd(expr, sd_id),
        (None, Some(chol_id)) => is_var_ref(pre, expr, chol_id),
        (None, None) => false,
    }
}

fn matches_l0_times_z(
    pre: &Density<Constrained>,
    expr: ExprId,
    w: &LogQuadNonCentered2dBlockDiagWitness,
    sd_var: Option<VarId>,
    chol_var: Option<VarId>,
) -> bool {
    let expr = unwrap_pruned_det(pre, expr, &w.pruned_det_vars);
    let Some(ExprKind::Contract { inputs, output }) = pre.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    inputs.len() == 2
        && output.as_slice() == [0, 2]
        && inputs[0].1.as_slice() == [0, 1]
        && inputs[1].1.as_slice() == [1, 2]
        && matches_l0_matrix(pre, inputs[0].0, w.feature_dim, sd_var, chol_var)
        && is_var_ref(pre, inputs[1].0, w.eliminated_var)
}

fn matches_transposed_l0_times_z(
    pre: &Density<Constrained>,
    expr: ExprId,
    w: &LogQuadNonCentered2dBlockDiagWitness,
    sd_var: Option<VarId>,
    chol_var: Option<VarId>,
) -> bool {
    let expr = unwrap_pruned_det(pre, expr, &w.pruned_det_vars);
    is_transpose_of(pre, expr)
        .is_some_and(|inner| matches_l0_times_z(pre, inner, w, sd_var, chol_var))
}

/// Checks that `vec_expr` (shape `[group_dim]`) represents row `row_idx` of `L_0 @ z`
/// (either `transpose(r_1)[row_idx]`, `r_1[:, row_idx]`, or `r_raw[row_idx]`).
fn matches_correlated_row_vec(
    pre: &Density<Constrained>,
    vec_expr: ExprId,
    w: &LogQuadNonCentered2dBlockDiagWitness,
    row_idx: usize,
    sd_var: Option<VarId>,
    chol_var: Option<VarId>,
) -> bool {
    let expr = unwrap_pruned_det(pre, vec_expr, &w.pruned_det_vars);
    let Some(ExprKind::Gather {
        source,
        dim,
        axis,
        index,
    }) = pre.exprs.get(expr).map(|n| &n.kind)
    else {
        return false;
    };
    if *dim != w.feature_dim || !is_const_usize(pre, *index, row_idx) {
        return false;
    }
    if *axis == 0 {
        // Case 1: `r_raw[row_idx]` where `r_raw = L_0 @ z`
        if matches_l0_times_z(pre, *source, w, sd_var, chol_var) {
            return true;
        }
        // Case 2: `transpose(r_1)[row_idx]` where `r_1 = transpose(L_0 @ z)` (`brms` canonical!)
        let src_unwrapped = unwrap_pruned_det(pre, *source, &w.pruned_det_vars);
        if let Some(t_inner) = is_transpose_of(pre, src_unwrapped)
            && matches_transposed_l0_times_z(pre, t_inner, w, sd_var, chol_var)
        {
            return true;
        }
    } else if *axis == 1 {
        // Case 3: `r_1[:, row_idx]` where `r_1 = transpose(L_0 @ z)`
        if matches_transposed_l0_times_z(pre, *source, w, sd_var, chol_var) {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_lines)]
fn matches_nc_2d_effect(
    pre: &Density<Constrained>,
    expr: ExprId,
    w: &LogQuadNonCentered2dBlockDiagWitness,
    term_w: &NonCentered2dTermWitness,
) -> bool {
    match w.coupling {
        NonCentered2dCoupling::Uncorrelated => {
            let is_direct_z_elem = |e: ExprId| -> bool {
                matches!(
                    pre.exprs.get(e).map(|n| &n.kind),
                    Some(ExprKind::Gather {
                        source,
                        dim,
                        axis: 0,
                        index,
                    }) if *dim == w.group_dim
                        && matches_group_index(pre, *index, w.group_dim, &w.obs_index)
                        && matches_z_row_slice(pre, *source, w.eliminated_var, w.feature_dim, term_w.row_idx)
                )
            };
            // Form A: direct `z[row_idx, idx]` or `sd * z[row_idx, idx]`.
            let direct_ok = match term_w.sd_expr {
                None => is_direct_z_elem(expr),
                Some(sd) => matches!(
                    pre.exprs.get(expr).map(|n| &n.kind),
                    Some(ExprKind::Map { op: MapOp::Mul, args })
                        if args.len() == 2
                            && ((args[0] == sd && is_direct_z_elem(args[1]))
                                || (args[1] == sd && is_direct_z_elem(args[0])))
                ),
            };
            if direct_ok {
                return true;
            }
            // Form B: `det[idx]` where `det` is a pruned det var `sd * z[row_idx]` or `z[row_idx]`.
            let Some(ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            }) = pre.exprs.get(expr).map(|n| &n.kind)
            else {
                return false;
            };
            if *dim != w.group_dim || !matches_group_index(pre, *index, w.group_dim, &w.obs_index) {
                return false;
            }
            let vec_def = unwrap_pruned_det(pre, *source, &w.pruned_det_vars);
            match term_w.sd_expr {
                None => matches_z_row_slice(
                    pre,
                    vec_def,
                    w.eliminated_var,
                    w.feature_dim,
                    term_w.row_idx,
                ),
                Some(sd) => matches!(
                    pre.exprs.get(vec_def).map(|n| &n.kind),
                    Some(ExprKind::Map { op: MapOp::Mul, args })
                        if args.len() == 2
                            && ((args[0] == sd
                                && matches_z_row_slice(
                                    pre,
                                    args[1],
                                    w.eliminated_var,
                                    w.feature_dim,
                                    term_w.row_idx
                                ))
                                || (args[1] == sd
                                    && matches_z_row_slice(
                                        pre,
                                        args[0],
                                        w.eliminated_var,
                                        w.feature_dim,
                                        term_w.row_idx
                                    )))
                ),
            }
        }
        NonCentered2dCoupling::Correlated { sd_var, chol_var } => {
            // Form A: `r_k[idx]` where `r_k` is a correlated row slice of `L_0 @ z` (e.g. `transpose(r_1)[k]`).
            if let Some(ExprKind::Gather {
                source,
                dim,
                axis: 0,
                index,
            }) = pre.exprs.get(expr).map(|n| &n.kind)
                && *dim == w.group_dim
                && matches_group_index(pre, *index, w.group_dim, &w.obs_index)
                && matches_correlated_row_vec(pre, *source, w, term_w.row_idx, sd_var, chol_var)
            {
                return true;
            }
            // Form B: `r_1[idx, row_idx]` where `r_1 = transpose(L_0 @ z)`.
            if let Some(ExprKind::Gather {
                source: outer_src,
                dim: d_feat,
                axis: 0,
                index: feat_idx,
            }) = pre.exprs.get(expr).map(|n| &n.kind)
                && *d_feat == w.feature_dim
                && is_const_usize(pre, *feat_idx, term_w.row_idx)
                && let Some(ExprKind::Gather {
                    source: mat_src,
                    dim: d_grp,
                    axis: 0,
                    index: grp_idx,
                }) = pre.exprs.get(*outer_src).map(|n| &n.kind)
                && *d_grp == w.group_dim
                && matches_group_index(pre, *grp_idx, w.group_dim, &w.obs_index)
                && matches_transposed_l0_times_z(pre, *mat_src, w, sd_var, chol_var)
            {
                return true;
            }
            false
        }
    }
}

#[allow(clippy::too_many_lines)]
fn verify_nc_2d_marginal_and_reconstruct_exprs(
    post: &Density<Constrained>,
    marg_expr: ExprId,
    w: &LogQuadNonCentered2dBlockDiagWitness,
) -> Result<(), CertError> {
    let index_map_var = match w.obs_index {
        ObsIndexSpec::DirectPlate => None,
        ObsIndexSpec::IndexedMap { index_map_var, .. } => Some(index_map_var),
    };

    let check_coupling = |args: &[ExprId], cursor: &mut usize| -> bool {
        match w.coupling {
            NonCentered2dCoupling::Uncorrelated => true,
            NonCentered2dCoupling::Correlated { sd_var, chol_var } => {
                if let Some(sd_id) = sd_var {
                    if *cursor >= args.len() || !is_direct_var_ref(post, args[*cursor], sd_id) {
                        return false;
                    }
                    *cursor += 1;
                }
                if let Some(chol_id) = chol_var {
                    if *cursor >= args.len() || !is_direct_var_ref(post, args[*cursor], chol_id) {
                        return false;
                    }
                    *cursor += 1;
                }
                true
            }
        }
    };

    let check_terms = |args: &[ExprId], cursor: &mut usize, include_sign: bool| -> bool {
        let per_term = 3 + usize::from(include_sign);
        for term in &w.terms {
            if *cursor + per_term > args.len() {
                return false;
            }
            let row_ok = is_const_usize(post, args[*cursor], term.row_idx);
            let sd_ok = matches_opt_expr_or_const(post, args[*cursor + 1], term.sd_expr, 1.0);
            let cov_ok = match term.covariate_var {
                Some(cv) => is_direct_var_ref(post, args[*cursor + 2], cv),
                None => is_const_num(post, args[*cursor + 2], 1.0),
            };
            let sign_ok = !include_sign || is_const_bool_nc(post, args[*cursor + 3], term.negate);
            if !(row_ok && sd_ok && cov_ok && sign_ok) {
                return false;
            }
            *cursor += per_term;
        }
        true
    };

    let check_marg_or_lin = |expr: ExprId, expected_kernel: &str| -> bool {
        post.exprs.get(expr).is_some_and(|node| {
            let ExprKind::Call { kernel, args } = &node.kind else {
                return false;
            };
            if kernel.0 != expected_kernel
                || args.len() < 4
                || !is_direct_var_ref(post, args[0], w.obs_var)
                || !matches_opt_expr_or_const(post, args[1], w.base_offset, 0.0)
                || args[2] != w.obs_sd
                || !match w.missing_mask {
                    Some(mask) => args[3] == mask,
                    None => is_const_bool_nc(post, args[3], false),
                }
            {
                return false;
            }
            let mut cur = 4;
            if !check_coupling(args, &mut cur) || !check_terms(args, &mut cur, true) {
                return false;
            }
            if let Some(iv) = index_map_var {
                if cur >= args.len() || !is_direct_var_ref(post, args[cur], iv) {
                    return false;
                }
                cur += 1;
            }
            cur == args.len()
        })
    };

    if !check_marg_or_lin(marg_expr, KERNEL_LOGQUAD_NC_2D_MARGINAL) {
        return Err(CertError::InvalidPostFactors(format!(
            "marginal potential must call `{KERNEL_LOGQUAD_NC_2D_MARGINAL}` with canonical witness args"
        )));
    }

    let valid_prec = post.exprs.get(w.reconstruct_precision).is_some_and(|node| {
        let ExprKind::Call { kernel, args } = &node.kind else {
            return false;
        };
        if kernel.0 != KERNEL_LOGQUAD_NC_2D_COND_PREC
            || args.len() < 2
            || args[0] != w.obs_sd
            || !match w.missing_mask {
                Some(mask) => args[1] == mask,
                None => is_const_bool_nc(post, args[1], false),
            }
        {
            return false;
        }
        let mut cur = 2;
        if !check_coupling(args, &mut cur) || !check_terms(args, &mut cur, false) {
            return false;
        }
        if let Some(iv) = index_map_var {
            if cur >= args.len() || !is_direct_var_ref(post, args[cur], iv) {
                return false;
            }
            cur += 1;
        }
        cur == args.len()
    });
    if !valid_prec {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_precision must call `{KERNEL_LOGQUAD_NC_2D_COND_PREC}` with canonical witness args"
        )));
    }

    if !check_marg_or_lin(w.reconstruct_linear, KERNEL_LOGQUAD_NC_2D_COND_LINEAR) {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_linear must call `{KERNEL_LOGQUAD_NC_2D_COND_LINEAR}` with canonical witness args"
        )));
    }

    for &expr in &[w.reconstruct_precision, w.reconstruct_linear] {
        if expr_refs_var(post, expr, w.eliminated_var) {
            return Err(CertError::LeakedVariableReference(w.eliminated_var));
        }
        for &det_id in &w.pruned_det_vars {
            if expr_refs_var(post, expr, det_id) {
                return Err(CertError::LeakedVariableReference(det_id));
            }
        }
    }
    Ok(())
}
