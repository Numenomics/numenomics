//! Pass 4 non-centered log-quadratic (`LogQuadNonCenteredBlockDiag` and multivariate
//! `LogQuadNonCenteredBlockDiagMv`) Gaussian elimination verifiers.

use super::expr_walk::{
    classify_obs_scale, collect_expr_vars, expr_refs_var, factor_refs_var,
    is_algebraically_positive, is_const_num, is_direct_var_ref, is_plate_gather, is_var_ref,
    matches_indexed_ref, matches_opt_expr_or_const, support_bounds_ref_var,
};
use super::frame::{
    CertError, FrameDetVars, ensure_frame_preserved, ensure_fresh_factor_id,
    extract_raw_marginal_potential, find_factor, verify_pruned_det_vars_no_leaks,
};
use crate::cert::{
    KERNEL_LOGQUAD_NC_COND_LINEAR, KERNEL_LOGQUAD_NC_COND_PREC, KERNEL_LOGQUAD_NC_MV_COND_LINEAR,
    KERNEL_LOGQUAD_NC_MV_COND_PREC, LogQuadNonCenteredBlockDiagMvWitness,
    LogQuadNonCenteredBlockDiagWitness, ObsIndexSpec,
};
use numenomics_model::{
    Atom, Constrained, Density, DimId, DistFamily, Dtype, ExprId, ExprKind, Factor, FactorKind,
    FactorRole, Literal, MapOp, Support, VarId,
};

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
