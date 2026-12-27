//! Pass 5 non-centered hierarchical Gaussian blocks & observation factors.

use super::BoundData;
use super::logquad_scalar::{ObsScale, bind_index_map, bind_obs_scale};
use super::priors::{ScalarParamRef, extract_plate_gather_var};
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
use numenomics_cert::ObsIndexSpec;
use numenomics_model::{Atom, DistFamily, ExprId, ExprKind, Factor, SourceSpan, VarId};
use std::collections::BTreeMap;

/// Pass 5 non-centered hierarchical Gaussian block (`theta[g] = loc + scale * z[g]`).
#[derive(Debug, Clone)]
pub(super) struct NonCenterBlock {
    pub(super) centered_name: String,
    pub(super) z_offset: usize,
    pub(super) group_count: usize,
    pub(super) loc: ScalarParamRef,
    pub(super) scale: ScalarParamRef,
}

/// Observation likelihood term referencing a non-centered latent vector `theta`.
#[derive(Debug, Clone)]
pub(super) struct NonCenterObsFactor {
    pub(super) block_idx: usize,
    pub(super) family: DistFamily,
    /// Per-observation group index into `block_idx`'s plate.
    pub(super) group_idx: Vec<usize>,
    /// Per-observation response value (`f64`).
    pub(super) y: Vec<f64>,
    /// Observation sd (present exactly for `DistFamily::Normal`).
    pub(super) obs_sd: Option<ObsScale>,
    pub(super) span: SourceSpan,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn bind_nc_obs_factor(
    plan: &CompiledPlan,
    f: &Factor,
    family: DistFamily,
    value: ExprId,
    args: &[ExprId],
    nc_centered_to_idx: &BTreeMap<VarId, usize>,
    var_idx_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<Option<NonCenterObsFactor>, String> {
    if nc_centered_to_idx.is_empty() || f.plates.len() != 1 || f.modifier.is_some() {
        return Ok(None);
    }
    if !matches!(
        family,
        DistFamily::BernoulliLogit | DistFamily::PoissonLog | DistFamily::Normal
    ) {
        return Ok(None);
    }
    let obs_plate = f.plates[0];
    let obs_count = resolve_dim_len_checked(&plan.model, obs_plate, &data.dim_sizes)?;
    let Some(obs_var_id) = extract_plate_gather_var(plan, value, obs_plate) else {
        return Ok(None);
    };
    let obs_var_name = plan
        .post_constrained
        .data_vars
        .iter()
        .find(|v| v.id == obs_var_id)
        .ok_or_else(|| format!("missing observed data var {obs_var_id:?}"))?
        .name
        .clone();

    // Parse linear predictor expression `alpha[school[i]]` or `alpha[g]`.
    let lin_expr = args[0];
    let ExprKind::Gather {
        source,
        dim: target_dim,
        axis: 0,
        index,
    } = plan
        .post_constrained
        .exprs
        .get(lin_expr)
        .map(|n| &n.kind)
        .ok_or_else(|| format!("missing expr {lin_expr:?}"))?
    else {
        return Ok(None);
    };
    let Some(ExprKind::Atom {
        atom: Atom::Ref(alpha_vid),
        ..
    }) = plan.post_constrained.exprs.get(*source).map(|n| &n.kind)
    else {
        return Ok(None);
    };
    let Some(&block_idx) = nc_centered_to_idx.get(alpha_vid) else {
        return Ok(None);
    };
    let group_count = resolve_dim_len_checked(&plan.model, *target_dim, &data.dim_sizes)?;

    let (group_idx, obs_index): (Vec<usize>, _) = if obs_plate == *target_dim
        && matches!(
            plan.post_constrained.exprs.get(*index).map(|n| &n.kind),
            Some(ExprKind::Atom {
                atom: Atom::PlateIndex(p),
                ..
            }) if *p == obs_plate
        ) {
        ((0..obs_count).collect(), ObsIndexSpec::DirectPlate)
    } else if let Some(im_vid) = extract_plate_gather_var(plan, *index, obs_plate) {
        let im_name = &plan
            .post_constrained
            .data_vars
            .iter()
            .find(|v| v.id == im_vid)
            .ok_or_else(|| format!("missing index map var {im_vid:?}"))?
            .name;
        let dim_name = plan.model.dim(*target_dim).map_or("?", |d| d.name.as_str());
        (
            bind_index_map(data, im_name, obs_count, dim_name, group_count)?,
            ObsIndexSpec::IndexedMap {
                obs_dim: obs_plate,
                index_map_var: im_vid,
            },
        )
    } else {
        return Ok(None);
    };

    let y: Vec<f64> = if let Some(rv) = data.reals.get(&obs_var_name) {
        rv.clone()
    } else if let Some(iv) = data.ints.get(&obs_var_name) {
        #[allow(clippy::cast_precision_loss)]
        iv.iter().map(|&v| v as f64).collect()
    } else {
        return Err(format!("missing observed data `{obs_var_name}`"));
    };
    if y.len() != obs_count {
        return Err(format!(
            "observed `{obs_var_name}` len {} != {obs_count}",
            y.len()
        ));
    }
    if let Some(bad) = y.iter().find(|v| !v.is_finite()) {
        return Err(format!("non-finite entry {bad} in `{obs_var_name}`"));
    }
    match family {
        DistFamily::BernoulliLogit => {
            #[allow(clippy::float_cmp)]
            if let Some(&bad) = y.iter().find(|&&v| v != 0.0 && v != 1.0) {
                return Err(format!(
                    "bernoulli_logit observation `{obs_var_name}` must be 0 or 1, got {bad}"
                ));
            }
        }
        DistFamily::PoissonLog => {
            if let Some(&bad) = y.iter().find(|&&v| v < 0.0 || v.fract() != 0.0) {
                return Err(format!(
                    "poisson_log observation `{obs_var_name}` must be a non-negative integer, got {bad}"
                ));
            }
        }
        _ => {}
    }

    let obs_sd = if family == DistFamily::Normal {
        Some(bind_obs_scale(
            plan,
            args[1],
            *target_dim,
            &obs_index,
            &group_idx,
            group_count,
            var_idx_map,
            data,
        )?)
    } else {
        None
    };

    Ok(Some(NonCenterObsFactor {
        block_idx,
        family,
        group_idx,
        y,
        obs_sd,
        span: f.span,
    }))
}
