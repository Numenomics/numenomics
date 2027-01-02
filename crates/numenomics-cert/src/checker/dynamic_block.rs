//! Pass 4 dynamic Gaussian state-space block (`DynamicBlock`) elimination verifier,
//! including Markov prior/potential matching and additive linear-term decomposition.

use super::expr_walk::{
    collect_expr_vars, dynamic_expr_is_scalar_in_plate, expr_has_free_plate_index, expr_refs_var,
    factor_refs_var, is_const_real_val, is_direct_var_ref, is_plate_gather, is_strictly_data_mask,
    support_bounds_ref_var, var_has_nonneg_lower_support,
};
use super::frame::{
    CertError, ExpectedDynamicCallArg, FrameDetVars, ensure_frame_preserved,
    ensure_fresh_factor_id, extract_raw_marginal_potential, find_factor,
};
use crate::cert::{
    DynamicBlockLinearTermWitness, DynamicBlockMarkovPrior, DynamicBlockTermAccess,
    DynamicBlockWitness, KERNEL_DYNAMIC_BLOCK_MARGINAL, KERNEL_DYNAMIC_BLOCK_RECONSTRUCT,
};
use crate::fp::expr_kind_bits_eq;
use numenomics_model::{
    Atom, Constrained, Density, DensityKernel, DimId, DimKind, DistFamily, DistModifier, Dtype,
    ExprId, ExprKind, FactorKind, FactorRole, Literal, MapOp, PotentialRole, Stage, Support, VarId,
};
use std::collections::BTreeSet;

/// Fail-closed replay verifier for `Cascade.Transforms.DynamicBlock.dynamicBlock_logMarginal_deriv`
/// (`scaledDesign_precision`, `groupedDesign_precision`, `TakahashiSelectedInverse`).
#[allow(clippy::too_many_lines)]
pub(super) fn verify_dynamic_block(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    w: &DynamicBlockWitness,
) -> Result<(), CertError> {
    let invalid = CertError::InvalidDynamicBlock;

    if w.eliminated_vars.is_empty() {
        return Err(invalid(
            "dynamic block requires at least one eliminated variable".into(),
        ));
    }
    if w.obs_factors.is_empty() {
        return Err(invalid(
            "dynamic block requires at least one observation factor".into(),
        ));
    }
    ensure_frame_preserved(pre, post, FrameDetVars::Pruned(&w.pruned_det_vars), invalid)?;

    // 1. Validate distinct eliminated state variables and their Gaussian priors.
    let mut elim_var_ids = Vec::with_capacity(w.eliminated_vars.len());
    let mut elim_var_set = BTreeSet::new();
    let mut elim_factor_set = BTreeSet::new();

    for ev in &w.eliminated_vars {
        if !elim_var_set.insert(ev.var_id) {
            return Err(invalid(
                "duplicate eliminated var in DynamicBlockWitness".into(),
            ));
        }
        if !elim_factor_set.insert(ev.prior_factor_id) {
            return Err(invalid(
                "duplicate prior_factor_id in DynamicBlockWitness".into(),
            ));
        }
        if let Some(mp) = &ev.markov_prior {
            if let Some(init_fid) = mp.init_factor_id
                && !elim_factor_set.insert(init_fid)
            {
                return Err(invalid(
                    "duplicate init_factor_id in DynamicBlockWitness".into(),
                ));
            }
            if let Some(flat_fid) = mp.flat_prior_factor_id
                && !elim_factor_set.insert(flat_fid)
            {
                return Err(invalid(
                    "duplicate flat_prior_factor_id in DynamicBlockWitness".into(),
                ));
            }
        }
        let var = pre
            .state_vars
            .iter()
            .find(|v| v.id == ev.var_id)
            .ok_or_else(|| {
                CertError::InvalidEliminatedVar(ev.var_id, "not found in pre.state_vars".into())
            })?;
        if var.ty.dtype != Dtype::Real || var.ty.support != Support::Real {
            return Err(CertError::InvalidEliminatedVar(
                ev.var_id,
                "must have Dtype::Real and unconstrained Support::Real".into(),
            ));
        }
        match ev.plate_dim {
            None => {
                if !var.ty.dims.is_empty() {
                    return Err(CertError::InvalidEliminatedVar(
                        ev.var_id,
                        "scalar dynamic block var must have empty dims".into(),
                    ));
                }
            }
            Some(dim) => {
                if var.ty.dims.as_slice() != [dim] {
                    return Err(CertError::InvalidEliminatedVar(
                        ev.var_id,
                        "1D dynamic block var dims do not match witness plate_dim".into(),
                    ));
                }
                if !pre.dims.iter().any(|d| d.id == dim) {
                    return Err(invalid("plate_dim not found in pre.dims".into()));
                }
            }
        }
        elim_var_ids.push(ev.var_id);
    }

    // Validate pruned_det_vars: distinct, all present in `pre.deterministic_vars`, all have init.
    let mut pruned_det_set = BTreeSet::new();
    for &dv_id in &w.pruned_det_vars {
        if !pruned_det_set.insert(dv_id) {
            return Err(invalid(
                "duplicate pruned_det_var in DynamicBlockWitness".into(),
            ));
        }
        let Some(dv) = pre.deterministic_vars.iter().find(|v| v.id == dv_id) else {
            return Err(invalid(format!(
                "pruned_det_var {dv_id:?} not found in pre.deterministic_vars"
            )));
        };
        if dv.init.is_none() {
            return Err(invalid(format!(
                "pruned_det_var {dv_id:?} has no initializer"
            )));
        }
    }

    // Check each prior factor: either
    // - unmodified Latent Normal(x, prior_mean, prior_sd) on var's plate (independent or Markov),
    //   OR
    // - unmodified Raw Potential on a `DimKind::Seq` plate encoding a first-order linear-Gaussian
    //   Markov chain via `normal_lpdf` (`select(t == 0, normal_lpdf(...), normal_lpdf(...))`,
    //   direct `normal_lpdf`, or split `init_factor_id` + `select(t > 0, normal_lpdf(...), 0.0)`).
    for ev in &w.eliminated_vars {
        let prior = find_factor(&pre.factors, ev.prior_factor_id).ok_or_else(|| {
            CertError::InvalidPriorFactor("dynamic block prior factor not found".into())
        })?;
        let expected_plates: Vec<DimId> = ev.plate_dim.into_iter().collect();
        if expr_refs_any_var(pre, ev.prior_sd, &elim_var_ids) {
            return Err(CertError::LeakedVariableReference(ev.var_id));
        }
        if !is_strictly_positive_dynamic(pre, ev.prior_sd, 0) {
            return Err(CertError::UnprovedPositiveDefiniteness(ev.prior_sd));
        }
        match &prior.kind {
            FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                role: FactorRole::Latent,
            } if prior.modifier.is_none()
                && prior.plates == expected_plates
                && args.len() == 2
                && args[0] == ev.prior_mean
                && args[1] == ev.prior_sd
                && match ev.plate_dim {
                    None => is_direct_var_ref(pre, *value, ev.var_id),
                    Some(dim) => is_plate_gather(pre, *value, ev.var_id, dim),
                } =>
            {
                match &ev.markov_prior {
                    None => {
                        if expr_refs_any_var(pre, ev.prior_mean, &elim_var_ids) {
                            return Err(CertError::LeakedVariableReference(ev.var_id));
                        }
                        if ev.is_non_centered
                            && (!is_const_real_val(pre, ev.prior_mean, 0.0)
                                || !is_const_real_val(pre, ev.prior_sd, 1.0))
                        {
                            return Err(CertError::InvalidPriorFactor(
                                "is_non_centered=true requires normal(0, 1) prior".into(),
                            ));
                        }
                    }
                    Some(mp) => {
                        if ev.is_non_centered {
                            return Err(CertError::InvalidPriorFactor(
                                "markov_prior cannot have is_non_centered=true".into(),
                            ));
                        }
                        if mp.init_sd.is_some()
                            || mp.init_factor_id.is_some()
                            || mp.flat_prior_factor_id.is_some()
                        {
                            return Err(CertError::InvalidPriorFactor(
                                "Dist(Normal) markov_prior must not set init_sd, init_factor_id, or flat_prior_factor_id"
                                    .into(),
                            ));
                        }
                        let Some(time_dim) = ev.plate_dim else {
                            return Err(CertError::InvalidPriorFactor(
                                "markov_prior requires a 1D Seq plate_dim".into(),
                            ));
                        };
                        if !pre
                            .dims
                            .iter()
                            .any(|d| d.id == time_dim && d.kind == DimKind::Seq)
                        {
                            return Err(CertError::InvalidPriorFactor(
                                "markov_prior plate_dim must have DimKind::Seq".into(),
                            ));
                        }
                        verify_dynamic_markov_prior_mean(
                            pre,
                            post,
                            ev,
                            mp,
                            time_dim,
                            &elim_var_ids,
                            &pruned_det_set,
                        )?;
                    }
                }
            }
            FactorKind::Potential {
                expr,
                role: PotentialRole::Raw,
                ..
            } if prior.modifier.is_none()
                && prior.plates == expected_plates
                && *expr == ev.prior_mean =>
            {
                let Some(mp) = &ev.markov_prior else {
                    return Err(CertError::InvalidPriorFactor(
                        "Potential prior factor requires markov_prior witness".into(),
                    ));
                };
                if ev.is_non_centered {
                    return Err(CertError::InvalidPriorFactor(
                        "markov_prior cannot have is_non_centered=true".into(),
                    ));
                }
                let Some(time_dim) = ev.plate_dim else {
                    return Err(CertError::InvalidPriorFactor(
                        "markov_prior requires a 1D Seq plate_dim".into(),
                    ));
                };
                if !pre
                    .dims
                    .iter()
                    .any(|d| d.id == time_dim && d.kind == DimKind::Seq)
                {
                    return Err(CertError::InvalidPriorFactor(
                        "markov_prior plate_dim must have DimKind::Seq".into(),
                    ));
                }
                if !dynamic_expr_is_scalar_in_plate(pre, ev.prior_sd, Some(time_dim), 0) {
                    return Err(CertError::InvalidPriorFactor(
                        "markov_prior prior_sd must be scalar in time_dim".into(),
                    ));
                }
                if let Some(sd0) = mp.init_sd {
                    if expr_refs_any_var(pre, sd0, &elim_var_ids) {
                        return Err(CertError::LeakedVariableReference(ev.var_id));
                    }
                    if !is_strictly_positive_dynamic(pre, sd0, 0) {
                        return Err(CertError::UnprovedPositiveDefiniteness(sd0));
                    }
                    if !dynamic_expr_is_scalar_in_plate(pre, sd0, Some(time_dim), 0) {
                        return Err(CertError::InvalidPriorFactor(
                            "markov_prior init_sd must be scalar in time_dim".into(),
                        ));
                    }
                }
                if let Some(flat_fid) = mp.flat_prior_factor_id {
                    let flat_f = find_factor(&pre.factors, flat_fid).ok_or_else(|| {
                        CertError::InvalidPriorFactor(
                            "markov_prior flat_prior_factor_id not found".into(),
                        )
                    })?;
                    let ok = flat_f.modifier.is_none()
                        && matches!(
                            &flat_f.kind,
                            FactorKind::Potential {
                                expr: fexpr,
                                role: PotentialRole::FlatPrior { target },
                                ..
                            } if *target == ev.var_id && is_const_real_val(pre, *fexpr, 0.0)
                        );
                    if !ok {
                        return Err(CertError::InvalidPriorFactor(
                            "markov_prior flat_prior_factor_id must be a zero-valued FlatPrior for var_id"
                                .into(),
                        ));
                    }
                }
                verify_dynamic_markov_potential_prior(
                    pre,
                    post,
                    ev,
                    mp,
                    *expr,
                    time_dim,
                    &elim_var_ids,
                    &pruned_det_set,
                )?;
            }
            _ => {
                return Err(CertError::InvalidPriorFactor(
                    "dynamic block prior must be unmodified Latent Normal or Markov normal_lpdf Potential on var's plate"
                        .into(),
                ));
            }
        }
    }

    // 2. Validate every observation factor: Observed Normal (unmodified or single Stage::Data
    //    `| mi(mask)`), strictly positive obs_sd free of ALL eliminated vars (GDSEM
    //    latent-to-scale soundness guard!), and exact affine decomposition of the location
    //    expression matching `offset + sum(terms)`.
    for obs in &w.obs_factors {
        if !elim_factor_set.insert(obs.factor_id) {
            return Err(invalid(
                "duplicate or colliding obs factor_id in DynamicBlockWitness".into(),
            ));
        }
        if obs.terms.is_empty() {
            return Err(CertError::InvalidObsFactor(
                "dynamic block observation must have at least one linear term".into(),
            ));
        }
        let expected_obs_dims: Vec<DimId> = obs.obs_dim.into_iter().collect();
        if let Some(dim) = obs.obs_dim
            && !pre.dims.iter().any(|d| d.id == dim)
        {
            return Err(CertError::InvalidObsFactor(
                "obs_dim not found in pre.dims".into(),
            ));
        }
        if !pre.data_vars.iter().any(|v| {
            v.id == obs.obs_var
                && v.ty.dtype == Dtype::Real
                && v.ty.dims == expected_obs_dims
                && matches!(v.ty.stage, Stage::Static | Stage::Data)
        }) {
            return Err(CertError::InvalidObsFactor(
                "obs_var must be Stage::Data Real matching obs_dim in data_vars".into(),
            ));
        }

        let factor = find_factor(&pre.factors, obs.factor_id).ok_or_else(|| {
            CertError::InvalidObsFactor("dynamic block observation factor not found".into())
        })?;
        match (obs.missing_mask, &factor.modifier) {
            (None, None) => {}
            (Some(mask_expr), Some(DistModifier::Mi { is_missing }))
                if *is_missing == mask_expr =>
            {
                let Some(odim) = obs.obs_dim else {
                    return Err(CertError::InvalidObsFactor(
                        "dynamic block missing_mask requires 1D obs_dim".into(),
                    ));
                };
                for &ev_id in &elim_var_ids {
                    if expr_refs_var(pre, mask_expr, ev_id) {
                        return Err(CertError::LeakedVariableReference(ev_id));
                    }
                }
                if !is_strictly_data_mask(pre, mask_expr, odim)
                    || !dynamic_expr_is_scalar_in_plate(pre, mask_expr, Some(odim), 0)
                {
                    return Err(CertError::InvalidObsFactor(
                        "dynamic block missing_mask must be a scalar Stage::Data Bool/Int expression (no state_vars, no foreign plate indices)"
                            .into(),
                    ));
                }
            }
            _ => {
                return Err(CertError::InvalidObsFactor(
                    "dynamic block observation may carry at most a single Stage::Data `| mi(mask)` modifier"
                        .into(),
                ));
            }
        }
        let mean_expr = match &factor.kind {
            FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                role: FactorRole::Observed,
            } if factor.plates == expected_obs_dims
                && args.len() == 2
                && args[1] == obs.obs_sd
                && match obs.obs_dim {
                    None => is_direct_var_ref(pre, *value, obs.obs_var),
                    Some(dim) => is_plate_gather(pre, *value, obs.obs_var, dim),
                } =>
            {
                args[0]
            }
            _ => {
                return Err(CertError::InvalidObsFactor(
                    "dynamic block observation must be Observed Normal matching obs_var and obs_sd"
                        .into(),
                ));
            }
        };

        // Strict GDSEM latent-to-scale soundness guard: obs_sd MUST be free of all eliminated vars
        // and algebraically strictly positive (`G_i(theta) = 1/sigma_i(theta)^2 > 0`).
        for &ev_id in &elim_var_ids {
            if expr_refs_var(pre, obs.obs_sd, ev_id) {
                return Err(CertError::LeakedVariableReference(ev_id));
            }
        }
        if !is_strictly_positive_dynamic(pre, obs.obs_sd, 0) {
            return Err(CertError::UnprovedPositiveDefiniteness(obs.obs_sd));
        }
        if let Some(off) = obs.offset {
            if post.exprs.get(off).is_none() {
                return Err(CertError::InvalidObsFactor(
                    "witness offset expr not found in post.exprs".into(),
                ));
            }
            for &ev_id in &elim_var_ids {
                if expr_refs_var(post, off, ev_id) {
                    return Err(CertError::LeakedVariableReference(ev_id));
                }
            }
        }

        // Validate each declared linear term's structural types, scalar/plate-free scale shapes,
        // and freedom from eliminated vars.
        for term in &obs.terms {
            let Some(ev) = w.eliminated_vars.get(term.var_idx) else {
                return Err(invalid("term.var_idx out of bounds".into()));
            };
            if let Some(s) = term.scale {
                for &ev_id in &elim_var_ids {
                    if expr_refs_var(pre, s, ev_id) {
                        return Err(CertError::LeakedVariableReference(ev_id));
                    }
                }
                if !dynamic_expr_is_scalar_in_plate(pre, s, obs.obs_dim, 0) {
                    return Err(invalid(
                        "dynamic block term scale must evaluate to a scalar inside obs plate"
                            .into(),
                    ));
                }
            }
            match term.access {
                DynamicBlockTermAccess::Scalar => {
                    if ev.plate_dim.is_some() {
                        return Err(invalid(
                            "Scalar access requires scalar eliminated var".into(),
                        ));
                    }
                }
                DynamicBlockTermAccess::DirectPlate => {
                    if ev.plate_dim.is_none() || ev.plate_dim != obs.obs_dim {
                        return Err(invalid(
                            "DirectPlate access requires eliminated plate_dim == obs_dim".into(),
                        ));
                    }
                }
                DynamicBlockTermAccess::IndexedMap { index_map_var } => {
                    let (Some(pdim), Some(odim)) = (ev.plate_dim, obs.obs_dim) else {
                        return Err(invalid(
                            "IndexedMap access requires both plate_dim and obs_dim".into(),
                        ));
                    };
                    if !pre.data_vars.iter().any(|v| {
                        v.id == index_map_var
                            && v.ty.dtype == Dtype::Index(pdim)
                            && v.ty.dims.as_slice() == [odim]
                    }) {
                        return Err(invalid(
                            "index_map_var must be Index(plate_dim)[obs_dim] in data_vars".into(),
                        ));
                    }
                }
                DynamicBlockTermAccess::MatVecDot {
                    design_var,
                    per_coord_scale,
                } => {
                    let (Some(pdim), Some(odim)) = (ev.plate_dim, obs.obs_dim) else {
                        return Err(invalid(
                            "MatVecDot access requires both plate_dim and obs_dim".into(),
                        ));
                    };
                    if !pre.data_vars.iter().any(|v| {
                        v.id == design_var
                            && v.ty.dtype == Dtype::Real
                            && v.ty.dims.as_slice() == [odim, pdim]
                            && matches!(v.ty.stage, Stage::Static | Stage::Data)
                    }) {
                        return Err(invalid(
                            "design_var must be Stage::Data Real[obs_dim, plate_dim] in data_vars"
                                .into(),
                        ));
                    }
                    if let Some(pcs) = per_coord_scale {
                        for &ev_id in &elim_var_ids {
                            if expr_refs_var(pre, pcs, ev_id) {
                                return Err(CertError::LeakedVariableReference(ev_id));
                            }
                        }
                        if expr_has_free_plate_index(pre, pcs) {
                            return Err(invalid(
                                "MatVecDot per_coord_scale must not depend on free plate indices"
                                    .into(),
                            ));
                        }
                    }
                }
            }
        }

        // Decompose `mean_expr` into additive leaves and verify exact 1-to-1 match with
        // `obs.offset` + `obs.terms` (fail-closed on any nonlinear or unmatched leaf!).
        let mut leaves = Vec::new();
        decompose_dynamic_additive_leaves(pre, mean_expr, &pruned_det_set, false, &mut leaves, 0);

        let mut offset_leaves = Vec::new();
        let mut matched_terms = vec![false; obs.terms.len()];
        for &(leaf_neg, leaf_expr) in &leaves {
            if !expr_refs_any_var(pre, leaf_expr, &elim_var_ids) {
                offset_leaves.push((leaf_neg, leaf_expr));
                continue;
            }
            let mut found = false;
            for (t_idx, term) in obs.terms.iter().enumerate() {
                if matched_terms[t_idx] {
                    continue;
                }
                if leaf_matches_dynamic_term(
                    pre,
                    leaf_expr,
                    leaf_neg,
                    obs.obs_dim,
                    &w.eliminated_vars[term.var_idx],
                    term,
                    &pruned_det_set,
                ) {
                    matched_terms[t_idx] = true;
                    found = true;
                    break;
                }
            }
            if !found {
                return Err(CertError::InvalidObsFactor(
                    "observation mean contains nonlinear or unmatched eliminated-var term".into(),
                ));
            }
        }
        if matched_terms.iter().any(|&m| !m) {
            return Err(CertError::InvalidObsFactor(
                "declared DynamicBlock linear term not present in observation mean".into(),
            ));
        }

        // Verify offset leaves match `obs.offset` exactly.
        match obs.offset {
            None => {
                if !offset_leaves.is_empty() {
                    return Err(CertError::InvalidObsFactor(
                        "observation mean has non-empty offset leaves but witness offset is None"
                            .into(),
                    ));
                }
            }
            Some(off_expr) => {
                let mut expected_off_leaves = Vec::new();
                decompose_dynamic_additive_leaves(
                    post,
                    off_expr,
                    &pruned_det_set,
                    false,
                    &mut expected_off_leaves,
                    0,
                );
                if expected_off_leaves.len() != offset_leaves.len() {
                    return Err(CertError::InvalidObsFactor(
                        "witness offset leaf count disagrees with observation mean offset".into(),
                    ));
                }
                let mut used = vec![false; expected_off_leaves.len()];
                for &(lneg, lexpr) in &offset_leaves {
                    let Some(pos) =
                        expected_off_leaves
                            .iter()
                            .enumerate()
                            .position(|(i, &(eneg, eexpr))| {
                                !used[i]
                                    && eneg == lneg
                                    && exprs_structurally_equal(post, lexpr, eexpr, 0)
                            })
                    else {
                        return Err(CertError::InvalidObsFactor(
                            "witness offset does not match observation mean offset leaves".into(),
                        ));
                    };
                    used[pos] = true;
                }
            }
        }
    }

    // 3. Exhaustiveness: no eliminated var or pruned det var may leak into any surviving factor,
    //    surviving deterministic var, or support bound.
    for &ev_id in &elim_var_ids {
        if support_bounds_ref_var(pre, ev_id) {
            return Err(CertError::LeakedVariableReference(ev_id));
        }
        for dv in &pre.deterministic_vars {
            if !pruned_det_set.contains(&dv.id)
                && dv.init.is_some_and(|e| expr_refs_var(pre, e, ev_id))
            {
                return Err(CertError::LeakedVariableReference(ev_id));
            }
        }
        for factor in &pre.factors {
            if !elim_factor_set.contains(&factor.id) && factor_refs_var(pre, factor, ev_id) {
                return Err(CertError::LeakedVariableReference(ev_id));
            }
        }
    }
    for &dv_id in &w.pruned_det_vars {
        if support_bounds_ref_var(pre, dv_id) {
            return Err(CertError::LeakedVariableReference(dv_id));
        }
        for dv in &pre.deterministic_vars {
            if !pruned_det_set.contains(&dv.id)
                && dv.init.is_some_and(|e| expr_refs_var(pre, e, dv_id))
            {
                return Err(CertError::LeakedVariableReference(dv_id));
            }
        }
        for factor in &pre.factors {
            if !elim_factor_set.contains(&factor.id) && factor_refs_var(pre, factor, dv_id) {
                return Err(CertError::LeakedVariableReference(dv_id));
            }
        }
    }

    // 4. Verify post state vars and factors (frame fields were verified upfront).
    let expected_post_state: Vec<_> = pre
        .state_vars
        .iter()
        .filter(|v| !elim_var_set.contains(&v.id))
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
            "post.factors count mismatch for dynamic block".into(),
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
    for ev in &w.eliminated_vars {
        if let Some(mp) = &ev.markov_prior {
            collect_expr_vars(post, mp.init_mean, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(mp.init_mean));
            if let Some(drift) = mp.step_drift {
                collect_expr_vars(post, drift, &mut expected_scope);
                expected_args.push(ExpectedDynamicCallArg::ExactExpr(drift));
            }
            if let Some(coef) = mp.step_coef {
                collect_expr_vars(pre, coef, &mut expected_scope);
                expected_args.push(ExpectedDynamicCallArg::ExactExpr(coef));
            }
            collect_expr_vars(pre, ev.prior_sd, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(ev.prior_sd));
            if let Some(sd0) = mp.init_sd {
                collect_expr_vars(pre, sd0, &mut expected_scope);
                expected_args.push(ExpectedDynamicCallArg::ExactExpr(sd0));
            }
        } else {
            collect_expr_vars(pre, ev.prior_mean, &mut expected_scope);
            collect_expr_vars(pre, ev.prior_sd, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(ev.prior_mean));
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(ev.prior_sd));
        }
    }
    for obs in &w.obs_factors {
        if let Some(mask) = obs.missing_mask {
            collect_expr_vars(pre, mask, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(mask));
        }
        if let Some(off) = obs.offset {
            collect_expr_vars(post, off, &mut expected_scope);
            expected_args.push(ExpectedDynamicCallArg::ExactExpr(off));
        }
        collect_expr_vars(pre, obs.obs_sd, &mut expected_scope);
        expected_args.push(ExpectedDynamicCallArg::ExactExpr(obs.obs_sd));
        expected_args.push(ExpectedDynamicCallArg::ObsVarRef(obs.obs_var));
        for term in &obs.terms {
            if let Some(s) = term.scale {
                collect_expr_vars(pre, s, &mut expected_scope);
                expected_args.push(ExpectedDynamicCallArg::ExactExpr(s));
            }
            if let DynamicBlockTermAccess::MatVecDot {
                per_coord_scale: Some(pcs),
                ..
            } = term.access
            {
                collect_expr_vars(pre, pcs, &mut expected_scope);
                expected_args.push(ExpectedDynamicCallArg::ExactExpr(pcs));
            }
        }
    }
    expected_scope.retain(|vid| !elim_var_set.contains(vid) && !pruned_det_set.contains(vid));
    let marg_expr = extract_raw_marginal_potential(marginal, expected_scope, "dynamic block")?;

    let check_dynamic_call = |expr_id: ExprId, expected_kernel: &str| {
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
    if !check_dynamic_call(marg_expr, KERNEL_DYNAMIC_BLOCK_MARGINAL) {
        return Err(CertError::InvalidPostFactors(format!(
            "marginal potential must call `{KERNEL_DYNAMIC_BLOCK_MARGINAL}` with canonical witness args"
        )));
    }
    if !check_dynamic_call(w.reconstruct_expr, KERNEL_DYNAMIC_BLOCK_RECONSTRUCT) {
        return Err(CertError::InvalidPostFactors(format!(
            "reconstruct_expr must call `{KERNEL_DYNAMIC_BLOCK_RECONSTRUCT}` with canonical witness args"
        )));
    }
    for &ev_id in &elim_var_ids {
        if factor_refs_var(post, marginal, ev_id) || expr_refs_var(post, w.reconstruct_expr, ev_id)
        {
            return Err(CertError::LeakedVariableReference(ev_id));
        }
    }
    for &dv_id in &w.pruned_det_vars {
        if factor_refs_var(post, marginal, dv_id) || expr_refs_var(post, w.reconstruct_expr, dv_id)
        {
            return Err(CertError::LeakedVariableReference(dv_id));
        }
    }

    Ok(())
}

fn expr_refs_any_var(d: &Density<Constrained>, expr: ExprId, targets: &[VarId]) -> bool {
    targets.iter().any(|&t| expr_refs_var(d, expr, t))
}

fn is_strictly_positive_dynamic(d: &Density<Constrained>, expr: ExprId, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(node) = d.exprs.get(expr) else {
        return false;
    };
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        } => *v > 0.0 && v.is_finite(),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            ..
        } => *v > 0,
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } => {
            if var_has_nonneg_lower_support(d, *vid) {
                return true;
            }
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                return is_strictly_positive_dynamic(d, init, depth + 1);
            }
            false
        }
        ExprKind::Gather { source, .. } => is_strictly_positive_dynamic(d, *source, depth + 1),
        ExprKind::Map {
            op: MapOp::Exp | MapOp::Softplus,
            args,
        } => args.len() == 1,
        ExprKind::Map {
            op: MapOp::Sqrt,
            args,
        } => args.len() == 1 && is_strictly_positive_dynamic(d, args[0], depth + 1),
        ExprKind::Map {
            op: MapOp::Mul | MapOp::Div | MapOp::Add,
            args,
        } => {
            args.len() == 2
                && is_strictly_positive_dynamic(d, args[0], depth + 1)
                && is_strictly_positive_dynamic(d, args[1], depth + 1)
        }
        ExprKind::Map {
            op: MapOp::Pow,
            args,
        } => args.len() == 2 && is_strictly_positive_dynamic(d, args[0], depth + 1),
        ExprKind::Map {
            op: MapOp::Select,
            args,
        } => {
            args.len() == 3
                && is_strictly_positive_dynamic(d, args[1], depth + 1)
                && is_strictly_positive_dynamic(d, args[2], depth + 1)
        }
        _ => false,
    }
}

#[allow(clippy::too_many_lines)]
fn verify_dynamic_markov_prior_mean(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    ev: &crate::cert::DynamicBlockVarWitness,
    mp: &DynamicBlockMarkovPrior,
    time_dim: DimId,
    elim_var_ids: &[VarId],
    pruned_det_set: &BTreeSet<VarId>,
) -> Result<(), CertError> {
    let Some(ExprKind::Map {
        op: MapOp::Select,
        args,
    }) = pre.exprs.get(ev.prior_mean).map(|n| &n.kind)
    else {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior mean must be select(t == 0 / t > 0, init_mean, step_mean)".into(),
        ));
    };
    if args.len() != 3 {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior select must have 3 arguments".into(),
        ));
    }
    let (init_branch, step_branch) = if is_dynamic_time_eq_zero(pre, args[0], time_dim) {
        (args[1], args[2])
    } else if is_dynamic_time_gt_zero(pre, args[0], time_dim) {
        (args[2], args[1])
    } else {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior select condition must test t == 0 or t > 0 on time_dim".into(),
        ));
    };

    if !exprs_structurally_equal(pre, init_branch, mp.init_mean, 0) {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior init_mean does not match select init branch".into(),
        ));
    }
    if expr_refs_any_var(pre, mp.init_mean, elim_var_ids) {
        return Err(CertError::LeakedVariableReference(ev.var_id));
    }
    if !dynamic_expr_is_scalar_in_plate(pre, mp.init_mean, Some(time_dim), 0) {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior init_mean must be scalar in time_dim".into(),
        ));
    }

    if let Some(coef) = mp.step_coef {
        if expr_refs_any_var(pre, coef, elim_var_ids) {
            return Err(CertError::LeakedVariableReference(ev.var_id));
        }
        if !dynamic_expr_is_scalar_in_plate(pre, coef, Some(time_dim), 0) {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_coef must be scalar in time_dim".into(),
            ));
        }
    }
    if let Some(drift) = mp.step_drift {
        if post.exprs.get(drift).is_none() {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_drift expr not found in post.exprs".into(),
            ));
        }
        if expr_refs_any_var(post, drift, elim_var_ids) {
            return Err(CertError::LeakedVariableReference(ev.var_id));
        }
        if !dynamic_expr_is_scalar_in_plate(post, drift, Some(time_dim), 0) {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_drift must be scalar in time_dim".into(),
            ));
        }
    }

    let mut step_leaves = Vec::new();
    decompose_dynamic_additive_leaves(pre, step_branch, pruned_det_set, false, &mut step_leaves, 0);

    let mut drift_leaves = Vec::new();
    let mut matched_lag = false;
    for &(leaf_neg, leaf_expr) in &step_leaves {
        if !expr_refs_any_var(pre, leaf_expr, elim_var_ids) {
            drift_leaves.push((leaf_neg, leaf_expr));
            continue;
        }
        if matched_lag {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step branch must contain exactly one lag-1 term".into(),
            ));
        }
        if leaf_neg != mp.negate_coef {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior lag-1 sign does not match witness negate_coef".into(),
            ));
        }
        let core = unwrap_pruned_det(pre, leaf_expr, pruned_det_set, 0);
        let ok = match mp.step_coef {
            None => is_dynamic_lag_one_gather(pre, core, ev.var_id, time_dim),
            Some(expected_coef) => {
                if let Some(ExprKind::Map {
                    op: MapOp::Mul,
                    args: margs,
                }) = pre.exprs.get(core).map(|n| &n.kind)
                    && margs.len() == 2
                {
                    (exprs_structurally_equal(pre, margs[0], expected_coef, 0)
                        && is_dynamic_lag_one_gather(pre, margs[1], ev.var_id, time_dim))
                        || (exprs_structurally_equal(pre, margs[1], expected_coef, 0)
                            && is_dynamic_lag_one_gather(pre, margs[0], ev.var_id, time_dim))
                } else {
                    false
                }
            }
        };
        if !ok {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step term must be (±coef *) x[t - 1]".into(),
            ));
        }
        matched_lag = true;
    }
    if !matched_lag {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior step branch missing x[t - 1] term".into(),
        ));
    }

    match mp.step_drift {
        None => {
            if !drift_leaves.is_empty() {
                return Err(CertError::InvalidPriorFactor(
                    "markov_prior step branch has drift leaves but witness step_drift is None"
                        .into(),
                ));
            }
        }
        Some(drift_expr) => {
            let mut expected_drift_leaves = Vec::new();
            decompose_dynamic_additive_leaves(
                post,
                drift_expr,
                pruned_det_set,
                false,
                &mut expected_drift_leaves,
                0,
            );
            if expected_drift_leaves.len() != drift_leaves.len() {
                return Err(CertError::InvalidPriorFactor(
                    "markov_prior witness step_drift leaf count mismatch".into(),
                ));
            }
            let mut used = vec![false; expected_drift_leaves.len()];
            for &(lneg, lexpr) in &drift_leaves {
                let Some(pos) =
                    expected_drift_leaves
                        .iter()
                        .enumerate()
                        .position(|(i, &(eneg, eexpr))| {
                            !used[i]
                                && eneg == lneg
                                && exprs_structurally_equal(post, lexpr, eexpr, 0)
                        })
                else {
                    return Err(CertError::InvalidPriorFactor(
                        "markov_prior witness step_drift does not match step drift leaves".into(),
                    ));
                };
                used[pos] = true;
            }
        }
    }
    Ok(())
}

fn extract_normal_lpdf_args(
    d: &Density<Constrained>,
    expr: ExprId,
) -> Option<(ExprId, ExprId, ExprId)> {
    let ExprKind::Call { kernel, args } = &d.exprs.get(expr)?.kind else {
        return None;
    };
    if DensityKernel::from_name(&kernel.0) == Some(DensityKernel::NormalLpdf) && args.len() == 3 {
        Some((args[0], args[1], args[2]))
    } else {
        None
    }
}

fn is_dynamic_zero_index_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    time_dim: DimId,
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
    *dim == time_dim
        && is_direct_var_ref(d, *source, var_id)
        && (is_dynamic_int_or_real_const(d, *index, 0)
            || is_dynamic_plate_index(d, *index, time_dim))
}

fn verify_dynamic_leaves_match_expr(
    post: &Density<Constrained>,
    expected_leaves: &[(bool, ExprId)],
    witness_expr: Option<ExprId>,
    pruned_det_set: &BTreeSet<VarId>,
    label: &str,
) -> Result<(), CertError> {
    let filtered: Vec<(bool, ExprId)> = expected_leaves
        .iter()
        .copied()
        .filter(|&(_, e)| !is_const_real_val(post, e, 0.0))
        .collect();
    match witness_expr {
        None => {
            if !filtered.is_empty() {
                return Err(CertError::InvalidPriorFactor(format!(
                    "{label}: residual has non-zero leaves but witness expr is None"
                )));
            }
        }
        Some(w_expr) => {
            let mut w_leaves = Vec::new();
            decompose_dynamic_additive_leaves(
                post,
                w_expr,
                pruned_det_set,
                false,
                &mut w_leaves,
                0,
            );
            let w_filtered: Vec<(bool, ExprId)> = w_leaves
                .into_iter()
                .filter(|&(_, e)| !is_const_real_val(post, e, 0.0))
                .collect();
            if w_filtered.len() != filtered.len() {
                return Err(CertError::InvalidPriorFactor(format!(
                    "{label}: witness leaf count mismatch"
                )));
            }
            let mut used = vec![false; w_filtered.len()];
            for &(lneg, lexpr) in &filtered {
                let Some(pos) = w_filtered
                    .iter()
                    .enumerate()
                    .position(|(i, &(eneg, eexpr))| {
                        !used[i] && eneg == lneg && exprs_structurally_equal(post, lexpr, eexpr, 0)
                    })
                else {
                    return Err(CertError::InvalidPriorFactor(format!(
                        "{label}: witness expr does not match parsed leaves"
                    )));
                };
                used[pos] = true;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verify_normal_lpdf_init_branch(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    ev: &crate::cert::DynamicBlockVarWitness,
    mp: &DynamicBlockMarkovPrior,
    branch_expr: ExprId,
    time_dim: DimId,
    elim_var_ids: &[VarId],
    pruned_det_set: &BTreeSet<VarId>,
) -> Result<(), CertError> {
    let Some((lhs, rhs, sd)) = extract_normal_lpdf_args(pre, branch_expr) else {
        return Err(CertError::InvalidPriorFactor(
            "markov potential init branch must call normal_lpdf(x, mu, sd)".into(),
        ));
    };
    let expected_sd0 = mp.init_sd.unwrap_or(ev.prior_sd);
    if !exprs_structurally_equal(pre, sd, expected_sd0, 0) {
        return Err(CertError::InvalidPriorFactor(
            "markov potential init sd does not match witness".into(),
        ));
    }
    let mut leaves = Vec::new();
    decompose_dynamic_additive_leaves(pre, lhs, pruned_det_set, false, &mut leaves, 0);
    decompose_dynamic_additive_leaves(pre, rhs, pruned_det_set, true, &mut leaves, 0);

    let mut x_sign: Option<bool> = None;
    let mut other_leaves = Vec::new();
    for (neg, leaf) in leaves {
        if !expr_refs_any_var(pre, leaf, elim_var_ids) {
            other_leaves.push((neg, leaf));
            continue;
        }
        if x_sign.is_some() {
            return Err(CertError::InvalidPriorFactor(
                "markov potential init branch must contain exactly one x[0] term".into(),
            ));
        }
        let core = unwrap_pruned_det(pre, leaf, pruned_det_set, 0);
        if !is_dynamic_zero_index_gather(pre, core, ev.var_id, time_dim) {
            return Err(CertError::InvalidPriorFactor(
                "markov potential init branch variable term must be x[0] or x[t]".into(),
            ));
        }
        x_sign = Some(neg);
    }
    let Some(neg_x) = x_sign else {
        return Err(CertError::InvalidPriorFactor(
            "markov potential init branch missing x[0] term".into(),
        ));
    };
    let init_mean_leaves: Vec<(bool, ExprId)> = other_leaves
        .into_iter()
        .map(|(neg, e)| (if neg_x { neg } else { !neg }, e))
        .collect();
    verify_dynamic_leaves_match_expr(
        post,
        &init_mean_leaves,
        Some(mp.init_mean),
        pruned_det_set,
        "markov potential init_mean",
    )
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn verify_normal_lpdf_step_branch(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    ev: &crate::cert::DynamicBlockVarWitness,
    mp: &DynamicBlockMarkovPrior,
    branch_expr: ExprId,
    time_dim: DimId,
    elim_var_ids: &[VarId],
    pruned_det_set: &BTreeSet<VarId>,
) -> Result<(), CertError> {
    let Some((lhs, rhs, sd)) = extract_normal_lpdf_args(pre, branch_expr) else {
        return Err(CertError::InvalidPriorFactor(
            "markov potential step branch must call normal_lpdf(x, mu, sd)".into(),
        ));
    };
    if !exprs_structurally_equal(pre, sd, ev.prior_sd, 0) {
        return Err(CertError::InvalidPriorFactor(
            "markov potential step sd does not match witness prior_sd".into(),
        ));
    }
    let mut leaves = Vec::new();
    decompose_dynamic_additive_leaves(pre, lhs, pruned_det_set, false, &mut leaves, 0);
    decompose_dynamic_additive_leaves(pre, rhs, pruned_det_set, true, &mut leaves, 0);

    let mut cur_sign: Option<bool> = None;
    let mut lag_term: Option<(bool, ExprId)> = None;
    let mut other_leaves = Vec::new();
    for (neg, leaf) in leaves {
        if !expr_refs_any_var(pre, leaf, elim_var_ids) {
            other_leaves.push((neg, leaf));
            continue;
        }
        let core = unwrap_pruned_det(pre, leaf, pruned_det_set, 0);
        if is_plate_gather(pre, core, ev.var_id, time_dim) {
            if cur_sign.is_some() {
                return Err(CertError::InvalidPriorFactor(
                    "markov potential step branch has duplicate x[t] term".into(),
                ));
            }
            cur_sign = Some(neg);
        } else {
            if lag_term.is_some() {
                return Err(CertError::InvalidPriorFactor(
                    "markov potential step branch must have exactly one lag-1 term".into(),
                ));
            }
            lag_term = Some((neg, core));
        }
    }
    let Some(neg_cur) = cur_sign else {
        return Err(CertError::InvalidPriorFactor(
            "markov potential step branch missing x[t] term".into(),
        ));
    };
    let Some((neg_lag_raw, lag_core)) = lag_term else {
        return Err(CertError::InvalidPriorFactor(
            "markov potential step branch missing x[t - 1] term".into(),
        ));
    };
    let neg_lag_norm = if neg_cur { !neg_lag_raw } else { neg_lag_raw };
    let expected_negate_coef = !neg_lag_norm;
    if expected_negate_coef != mp.negate_coef {
        return Err(CertError::InvalidPriorFactor(
            "markov potential lag-1 sign does not match witness negate_coef".into(),
        ));
    }
    let lag_ok = match mp.step_coef {
        None => is_dynamic_lag_one_gather(pre, lag_core, ev.var_id, time_dim),
        Some(expected_coef) => {
            if let Some(ExprKind::Map {
                op: MapOp::Mul,
                args: margs,
            }) = pre.exprs.get(lag_core).map(|n| &n.kind)
                && margs.len() == 2
            {
                (exprs_structurally_equal(pre, margs[0], expected_coef, 0)
                    && is_dynamic_lag_one_gather(pre, margs[1], ev.var_id, time_dim))
                    || (exprs_structurally_equal(pre, margs[1], expected_coef, 0)
                        && is_dynamic_lag_one_gather(pre, margs[0], ev.var_id, time_dim))
            } else {
                false
            }
        }
    };
    if !lag_ok {
        return Err(CertError::InvalidPriorFactor(
            "markov potential step term must be (±coef *) x[t - 1]".into(),
        ));
    }
    let drift_leaves: Vec<(bool, ExprId)> = other_leaves
        .into_iter()
        .map(|(neg, e)| {
            let norm = if neg_cur { !neg } else { neg };
            (!norm, e)
        })
        .collect();
    verify_dynamic_leaves_match_expr(
        post,
        &drift_leaves,
        mp.step_drift,
        pruned_det_set,
        "markov potential step_drift",
    )
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn verify_dynamic_markov_potential_prior(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    ev: &crate::cert::DynamicBlockVarWitness,
    mp: &DynamicBlockMarkovPrior,
    pot_expr: ExprId,
    time_dim: DimId,
    elim_var_ids: &[VarId],
    pruned_det_set: &BTreeSet<VarId>,
) -> Result<(), CertError> {
    if post.exprs.get(mp.init_mean).is_none() {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior init_mean not found in post.exprs".into(),
        ));
    }
    if expr_refs_any_var(post, mp.init_mean, elim_var_ids) {
        return Err(CertError::LeakedVariableReference(ev.var_id));
    }
    if !dynamic_expr_is_scalar_in_plate(post, mp.init_mean, Some(time_dim), 0) {
        return Err(CertError::InvalidPriorFactor(
            "markov_prior init_mean must be scalar in time_dim".into(),
        ));
    }
    if let Some(coef) = mp.step_coef {
        if expr_refs_any_var(pre, coef, elim_var_ids) {
            return Err(CertError::LeakedVariableReference(ev.var_id));
        }
        if !dynamic_expr_is_scalar_in_plate(pre, coef, Some(time_dim), 0) {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_coef must be scalar in time_dim".into(),
            ));
        }
    }
    if let Some(drift) = mp.step_drift {
        if post.exprs.get(drift).is_none() {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_drift not found in post.exprs".into(),
            ));
        }
        if expr_refs_any_var(post, drift, elim_var_ids) {
            return Err(CertError::LeakedVariableReference(ev.var_id));
        }
        if !dynamic_expr_is_scalar_in_plate(post, drift, Some(time_dim), 0) {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior step_drift must be scalar in time_dim".into(),
            ));
        }
    }

    // Case A: Split two-factor form (unplated `t == 0` factor + plated `select(t == 0, 0.0, normal_lpdf(...))`).
    if let Some(init_fid) = mp.init_factor_id {
        let init_factor = find_factor(&pre.factors, init_fid).ok_or_else(|| {
            CertError::InvalidPriorFactor("markov_prior init_factor_id not found".into())
        })?;
        if !init_factor.plates.is_empty() || init_factor.modifier.is_some() {
            return Err(CertError::InvalidPriorFactor(
                "markov_prior init_factor must be unplated and unmodified".into(),
            ));
        }
        let expected_sd0 = mp.init_sd.unwrap_or(ev.prior_sd);
        match &init_factor.kind {
            FactorKind::Dist {
                family: DistFamily::Normal,
                value,
                args,
                role: FactorRole::Latent,
            } if args.len() == 2
                && is_dynamic_zero_index_gather(pre, *value, ev.var_id, time_dim)
                && exprs_structurally_equal(post, args[0], mp.init_mean, 0)
                && exprs_structurally_equal(pre, args[1], expected_sd0, 0) => {}
            FactorKind::Potential {
                expr: init_expr,
                role: PotentialRole::Raw,
                ..
            } => {
                verify_normal_lpdf_init_branch(
                    pre,
                    post,
                    ev,
                    mp,
                    *init_expr,
                    time_dim,
                    elim_var_ids,
                    pruned_det_set,
                )?;
            }
            _ => {
                return Err(CertError::InvalidPriorFactor(
                    "markov_prior init_factor must be Latent Normal(x[0], ...) or normal_lpdf Potential"
                        .into(),
                ));
            }
        }
        let Some(ExprKind::Map {
            op: MapOp::Select,
            args,
        }) = pre.exprs.get(pot_expr).map(|n| &n.kind)
        else {
            return Err(CertError::InvalidPriorFactor(
                "split markov potential must be select(t == 0 / t > 0, 0.0, normal_lpdf(...))"
                    .into(),
            ));
        };
        if args.len() != 3 {
            return Err(CertError::InvalidPriorFactor(
                "markov potential select must have 3 arguments".into(),
            ));
        }
        let (zero_branch, step_branch) = if is_dynamic_time_eq_zero(pre, args[0], time_dim) {
            (args[1], args[2])
        } else if is_dynamic_time_gt_zero(pre, args[0], time_dim) {
            (args[2], args[1])
        } else {
            return Err(CertError::InvalidPriorFactor(
                "markov potential select condition must test t == 0 or t > 0".into(),
            ));
        };
        if !is_const_real_val(pre, zero_branch, 0.0) {
            return Err(CertError::InvalidPriorFactor(
                "split markov potential t == 0 branch must be 0.0".into(),
            ));
        }
        return verify_normal_lpdf_step_branch(
            pre,
            post,
            ev,
            mp,
            step_branch,
            time_dim,
            elim_var_ids,
            pruned_det_set,
        );
    }

    // Case B: Single plated `select(t == 0 / t > 0, normal_lpdf(...), normal_lpdf(...))`.
    if let Some(ExprKind::Map {
        op: MapOp::Select,
        args,
    }) = pre.exprs.get(pot_expr).map(|n| &n.kind)
    {
        if args.len() != 3 {
            return Err(CertError::InvalidPriorFactor(
                "markov potential select must have 3 arguments".into(),
            ));
        }
        let (init_branch, step_branch) = if is_dynamic_time_eq_zero(pre, args[0], time_dim) {
            (args[1], args[2])
        } else if is_dynamic_time_gt_zero(pre, args[0], time_dim) {
            (args[2], args[1])
        } else {
            return Err(CertError::InvalidPriorFactor(
                "markov potential select condition must test t == 0 or t > 0".into(),
            ));
        };
        verify_normal_lpdf_init_branch(
            pre,
            post,
            ev,
            mp,
            init_branch,
            time_dim,
            elim_var_ids,
            pruned_det_set,
        )?;
        return verify_normal_lpdf_step_branch(
            pre,
            post,
            ev,
            mp,
            step_branch,
            time_dim,
            elim_var_ids,
            pruned_det_set,
        );
    }

    // Case C: Direct plated `normal_lpdf(x[t], select(t == 0, init_mean, step_mean), sd)`.
    if let Some((lhs, rhs, sd)) = extract_normal_lpdf_args(pre, pot_expr) {
        if mp.init_sd.is_some() {
            return Err(CertError::InvalidPriorFactor(
                "direct normal_lpdf markov potential must not set init_sd".into(),
            ));
        }
        if !is_plate_gather(pre, lhs, ev.var_id, time_dim)
            || !exprs_structurally_equal(pre, sd, ev.prior_sd, 0)
        {
            return Err(CertError::InvalidPriorFactor(
                "direct normal_lpdf markov potential must have form normal_lpdf(x[t], select(...), prior_sd)"
                    .into(),
            ));
        }
        let mut fake_ev = ev.clone();
        fake_ev.prior_mean = rhs;
        return verify_dynamic_markov_prior_mean(
            pre,
            post,
            &fake_ev,
            mp,
            time_dim,
            elim_var_ids,
            pruned_det_set,
        );
    }

    Err(CertError::InvalidPriorFactor(
        "markov potential must be select(t == 0, normal_lpdf(...), normal_lpdf(...)) or normal_lpdf(x[t], select(...), sd)"
            .into(),
    ))
}

fn is_dynamic_plate_index(d: &Density<Constrained>, expr: ExprId, dim: DimId) -> bool {
    matches!(
        d.exprs.get(expr).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::PlateIndex(p),
            ..
        }) if *p == dim
    )
}

fn is_dynamic_int_or_real_const(d: &Density<Constrained>, expr: ExprId, target: i64) -> bool {
    match d.exprs.get(expr).map(|n| &n.kind) {
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        }) => dims.is_empty() && *v == target,
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        }) => {
            dims.is_empty()
                && i32::try_from(target).is_ok_and(|iv| v.to_bits() == f64::from(iv).to_bits())
        }
        _ => false,
    }
}

fn is_dynamic_time_eq_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map { op, args }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    match op {
        MapOp::Eq => {
            (is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 0))
                || (is_dynamic_int_or_real_const(d, args[0], 0)
                    && is_dynamic_plate_index(d, args[1], time_dim))
        }
        MapOp::Le => {
            is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 0)
        }
        MapOp::Ge => {
            is_dynamic_int_or_real_const(d, args[0], 0)
                && is_dynamic_plate_index(d, args[1], time_dim)
        }
        MapOp::Lt => {
            is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 1)
        }
        MapOp::Gt => {
            is_dynamic_int_or_real_const(d, args[0], 1)
                && is_dynamic_plate_index(d, args[1], time_dim)
        }
        _ => false,
    }
}

fn is_dynamic_time_gt_zero(d: &Density<Constrained>, expr: ExprId, time_dim: DimId) -> bool {
    let Some(ExprKind::Map { op, args }) = d.exprs.get(expr).map(|n| &n.kind) else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    match op {
        MapOp::Gt => {
            is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 0)
        }
        MapOp::Lt => {
            is_dynamic_int_or_real_const(d, args[0], 0)
                && is_dynamic_plate_index(d, args[1], time_dim)
        }
        MapOp::Ge => {
            is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 1)
        }
        MapOp::Le => {
            is_dynamic_int_or_real_const(d, args[0], 1)
                && is_dynamic_plate_index(d, args[1], time_dim)
        }
        MapOp::Ne => {
            (is_dynamic_plate_index(d, args[0], time_dim)
                && is_dynamic_int_or_real_const(d, args[1], 0))
                || (is_dynamic_int_or_real_const(d, args[0], 0)
                    && is_dynamic_plate_index(d, args[1], time_dim))
        }
        _ => false,
    }
}

fn is_dynamic_lag_one_gather(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    time_dim: DimId,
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
    if *dim != time_dim || !is_direct_var_ref(d, *source, var_id) {
        return false;
    }
    let Some(ExprKind::Map {
        op: MapOp::Sub,
        args,
    }) = d.exprs.get(*index).map(|n| &n.kind)
    else {
        return false;
    };
    args.len() == 2
        && is_dynamic_plate_index(d, args[0], time_dim)
        && is_dynamic_int_or_real_const(d, args[1], 1)
}

fn decompose_dynamic_additive_leaves(
    d: &Density<Constrained>,
    expr: ExprId,
    pruned_det_set: &BTreeSet<VarId>,
    neg: bool,
    out: &mut Vec<(bool, ExprId)>,
    depth: usize,
) {
    if depth > 64 {
        out.push((neg, expr));
        return;
    }
    let Some(node) = d.exprs.get(expr) else {
        out.push((neg, expr));
        return;
    };
    match &node.kind {
        ExprKind::Map {
            op: MapOp::Add,
            args,
        } if args.len() == 2 => {
            decompose_dynamic_additive_leaves(d, args[0], pruned_det_set, neg, out, depth + 1);
            decompose_dynamic_additive_leaves(d, args[1], pruned_det_set, neg, out, depth + 1);
        }
        ExprKind::Map {
            op: MapOp::Sub,
            args,
        } if args.len() == 2 => {
            decompose_dynamic_additive_leaves(d, args[0], pruned_det_set, neg, out, depth + 1);
            decompose_dynamic_additive_leaves(d, args[1], pruned_det_set, !neg, out, depth + 1);
        }
        ExprKind::Map {
            op: MapOp::Neg,
            args,
        } if args.len() == 1 => {
            decompose_dynamic_additive_leaves(d, args[0], pruned_det_set, !neg, out, depth + 1);
        }
        ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } if pruned_det_set.contains(vid) => {
            if let Some(init) = d
                .deterministic_vars
                .iter()
                .find(|v| v.id == *vid)
                .and_then(|v| v.init)
            {
                decompose_dynamic_additive_leaves(d, init, pruned_det_set, neg, out, depth + 1);
            } else {
                out.push((neg, expr));
            }
        }
        _ => out.push((neg, expr)),
    }
}

fn exprs_structurally_equal(d: &Density<Constrained>, a: ExprId, b: ExprId, depth: usize) -> bool {
    if a == b {
        return true;
    }
    if depth > 32 {
        return false;
    }
    let (Some(na), Some(nb)) = (d.exprs.get(a), d.exprs.get(b)) else {
        return false;
    };
    match (&na.kind, &nb.kind) {
        (ExprKind::Atom { atom: aa, dims: da }, ExprKind::Atom { atom: ab, dims: db }) => {
            da == db && expr_kind_bits_eq(&na.kind, &nb.kind) && aa == ab
        }
        (ExprKind::Map { op: oa, args: aa }, ExprKind::Map { op: ob, args: ab }) => {
            oa == ob
                && aa.len() == ab.len()
                && aa
                    .iter()
                    .zip(ab)
                    .all(|(&ca, &cb)| exprs_structurally_equal(d, ca, cb, depth + 1))
        }
        (
            ExprKind::Gather {
                source: sa,
                index: ia,
                dim: da,
                axis: axa,
            },
            ExprKind::Gather {
                source: sb,
                index: ib,
                dim: db,
                axis: axb,
            },
        ) => {
            da == db
                && axa == axb
                && exprs_structurally_equal(d, *sa, *sb, depth + 1)
                && exprs_structurally_equal(d, *ia, *ib, depth + 1)
        }
        (
            ExprKind::Call {
                kernel: ka,
                args: aa,
            },
            ExprKind::Call {
                kernel: kb,
                args: ab,
            },
        ) => {
            ka == kb
                && aa.len() == ab.len()
                && aa
                    .iter()
                    .zip(ab)
                    .all(|(&ca, &cb)| exprs_structurally_equal(d, ca, cb, depth + 1))
        }
        _ => expr_kind_bits_eq(&na.kind, &nb.kind),
    }
}

fn unwrap_pruned_det(
    d: &Density<Constrained>,
    expr: ExprId,
    pruned_det_set: &BTreeSet<VarId>,
    depth: usize,
) -> ExprId {
    if depth > 16 {
        return expr;
    }
    if let Some(ExprKind::Atom {
        atom: Atom::Ref(vid),
        ..
    }) = d.exprs.get(expr).map(|n| &n.kind)
        && pruned_det_set.contains(vid)
        && let Some(init) = d
            .deterministic_vars
            .iter()
            .find(|v| v.id == *vid)
            .and_then(|v| v.init)
    {
        return unwrap_pruned_det(d, init, pruned_det_set, depth + 1);
    }
    expr
}

#[allow(clippy::too_many_arguments)]
fn leaf_matches_dynamic_term(
    d: &Density<Constrained>,
    leaf_expr: ExprId,
    leaf_neg: bool,
    obs_dim: Option<DimId>,
    ev: &crate::cert::DynamicBlockVarWitness,
    term: &DynamicBlockLinearTermWitness,
    pruned_det_set: &BTreeSet<VarId>,
) -> bool {
    if leaf_neg != term.negate {
        return false;
    }
    let core = unwrap_pruned_det(d, leaf_expr, pruned_det_set, 0);
    // Split optional outer multiplication `scale * inner` or `inner * scale` (also handles
    // `Gather(Mul(scale, x), idx)` when `u = lam * z` was a pruned det var).
    match term.scale {
        None => inner_matches_dynamic_access(d, core, obs_dim, ev, &term.access, pruned_det_set),
        Some(expected_scale) => {
            // Case 1: direct `Mul(a, b)` where one side equals `expected_scale` and the other
            // matches `term.access`.
            if let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = d.exprs.get(core).map(|n| &n.kind)
                && args.len() == 2
            {
                let lhs_scale = exprs_structurally_equal(d, args[0], expected_scale, 0)
                    && inner_matches_dynamic_access(
                        d,
                        args[1],
                        obs_dim,
                        ev,
                        &term.access,
                        pruned_det_set,
                    );
                let rhs_scale = exprs_structurally_equal(d, args[1], expected_scale, 0)
                    && inner_matches_dynamic_access(
                        d,
                        args[0],
                        obs_dim,
                        ev,
                        &term.access,
                        pruned_det_set,
                    );
                if lhs_scale || rhs_scale {
                    return true;
                }
            }
            // Case 2: `Gather { source: Ref(det_var), index, .. }` where `det_var = expected_scale * x`
            // (with scalar `expected_scale`).
            if let Some(ExprKind::Gather { source, index, .. }) = d.exprs.get(core).map(|n| &n.kind)
            {
                let src_inner = unwrap_pruned_det(d, *source, pruned_det_set, 0);
                if let Some(ExprKind::Map {
                    op: MapOp::Mul,
                    args,
                }) = d.exprs.get(src_inner).map(|n| &n.kind)
                    && args.len() == 2
                {
                    let (scale_arg, vec_arg) =
                        if exprs_structurally_equal(d, args[0], expected_scale, 0) {
                            (args[0], args[1])
                        } else if exprs_structurally_equal(d, args[1], expected_scale, 0) {
                            (args[1], args[0])
                        } else {
                            return false;
                        };
                    let _ = scale_arg;
                    if is_direct_var_ref(d, vec_arg, ev.var_id) {
                        return gather_index_matches_access(d, *index, obs_dim, &term.access);
                    }
                }
            }
            false
        }
    }
}

fn gather_index_matches_access(
    d: &Density<Constrained>,
    index: ExprId,
    obs_dim: Option<DimId>,
    access: &DynamicBlockTermAccess,
) -> bool {
    let Some(odim) = obs_dim else {
        return false;
    };
    match *access {
        DynamicBlockTermAccess::DirectPlate => {
            matches!(
                d.exprs.get(index).map(|n| &n.kind),
                Some(ExprKind::Atom {
                    atom: Atom::PlateIndex(dim),
                    ..
                }) if *dim == odim
            )
        }
        DynamicBlockTermAccess::IndexedMap { index_map_var } => {
            is_plate_gather(d, index, index_map_var, odim)
        }
        DynamicBlockTermAccess::Scalar | DynamicBlockTermAccess::MatVecDot { .. } => false,
    }
}

fn inner_matches_dynamic_access(
    d: &Density<Constrained>,
    expr: ExprId,
    obs_dim: Option<DimId>,
    ev: &crate::cert::DynamicBlockVarWitness,
    access: &DynamicBlockTermAccess,
    pruned_det_set: &BTreeSet<VarId>,
) -> bool {
    let inner = unwrap_pruned_det(d, expr, pruned_det_set, 0);
    match *access {
        DynamicBlockTermAccess::Scalar => is_direct_var_ref(d, inner, ev.var_id),
        DynamicBlockTermAccess::DirectPlate => {
            let Some(odim) = obs_dim else {
                return false;
            };
            is_plate_gather(d, inner, ev.var_id, odim)
        }
        DynamicBlockTermAccess::IndexedMap { index_map_var } => {
            let Some(odim) = obs_dim else {
                return false;
            };
            matches!(
                d.exprs.get(inner).map(|n| &n.kind),
                Some(ExprKind::Gather { source, index, .. })
                    if is_direct_var_ref(d, *source, ev.var_id)
                        && is_plate_gather(d, *index, index_map_var, odim)
            )
        }
        DynamicBlockTermAccess::MatVecDot {
            design_var,
            per_coord_scale,
        } => {
            let Some(odim) = obs_dim else {
                return false;
            };
            // Pattern A: `dot(X[i], vec)` or `dot(vec, X[i])` where `vec` is `x` or `per_coord_scale * x`.
            if let Some(ExprKind::Contract { inputs, output }) = d.exprs.get(inner).map(|n| &n.kind)
                && inputs.len() == 2
                && output.is_empty()
                && inputs[0].1.len() == 1
                && inputs[1].1.len() == 1
                && inputs[0].1[0] == inputs[1].1[0]
            {
                let (a, b) = (inputs[0].0, inputs[1].0);
                let a_is_x = is_plate_gather(d, a, design_var, odim);
                let b_is_x = is_plate_gather(d, b, design_var, odim);
                if a_is_x
                    && vec_matches_scaled_var(d, b, ev.var_id, per_coord_scale, pruned_det_set)
                {
                    return true;
                }
                if b_is_x
                    && vec_matches_scaled_var(d, a, ev.var_id, per_coord_scale, pruned_det_set)
                {
                    return true;
                }
            }
            // Pattern B: `(X @ vec)[i]` (`Gather { source: Contract(X, vec), index: PlateIndex(odim) }`).
            if let Some(ExprKind::Gather { source, index, .. }) =
                d.exprs.get(inner).map(|n| &n.kind)
                && matches!(
                    d.exprs.get(*index).map(|n| &n.kind),
                    Some(ExprKind::Atom {
                        atom: Atom::PlateIndex(dim),
                        ..
                    }) if *dim == odim
                )
            {
                let src = unwrap_pruned_det(d, *source, pruned_det_set, 0);
                if let Some(ExprKind::Contract { inputs, output }) =
                    d.exprs.get(src).map(|n| &n.kind)
                    && inputs.len() == 2
                    && output.as_slice() == [0]
                    && inputs[0].1.as_slice() == [0, 1]
                    && inputs[1].1.as_slice() == [1]
                {
                    return is_direct_var_ref(d, inputs[0].0, design_var)
                        && vec_matches_scaled_var(
                            d,
                            inputs[1].0,
                            ev.var_id,
                            per_coord_scale,
                            pruned_det_set,
                        );
                }
            }
            false
        }
    }
}

fn vec_matches_scaled_var(
    d: &Density<Constrained>,
    expr: ExprId,
    var_id: VarId,
    per_coord_scale: Option<ExprId>,
    pruned_det_set: &BTreeSet<VarId>,
) -> bool {
    let inner = unwrap_pruned_det(d, expr, pruned_det_set, 0);
    match per_coord_scale {
        None => is_direct_var_ref(d, inner, var_id),
        Some(expected_pcs) => {
            if let Some(ExprKind::Map {
                op: MapOp::Mul,
                args,
            }) = d.exprs.get(inner).map(|n| &n.kind)
                && args.len() == 2
            {
                return (exprs_structurally_equal(d, args[0], expected_pcs, 0)
                    && is_direct_var_ref(d, args[1], var_id))
                    || (exprs_structurally_equal(d, args[1], expected_pcs, 0)
                        && is_direct_var_ref(d, args[0], var_id));
            }
            false
        }
    }
}
