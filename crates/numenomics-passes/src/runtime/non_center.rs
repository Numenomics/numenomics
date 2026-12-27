//! Pass 5 non-centered hierarchical Gaussian blocks & observation factors.

use super::BoundData;
use super::logquad_scalar::{CenteredStats, ObsScale, bind_index_map, bind_obs_scale};
use super::priors::{ScalarParamRef, extract_plate_gather_var};
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
use numenomics_cert::ObsIndexSpec;
use numenomics_core::special::{lgamma, sigmoid, softplus};
use numenomics_model::{Atom, DistFamily, ExprId, ExprKind, Factor, VarId};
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
///
/// All observations of group `g` share the linear predictor `theta[g]`, so an evaluation visits
/// each group once, however many observations it has.
#[derive(Debug, Clone)]
pub(super) struct NonCenterObsFactor {
    pub(super) block_idx: usize,
    groups: GroupedObs,
}

/// Sufficient statistics of the observations, by group.
#[derive(Debug, Clone)]
enum GroupedObs {
    BernoulliLogit(Vec<BernoulliStats>),
    PoissonLog {
        groups: Vec<PoissonStats>,
        /// `sum_i ln(y_i!)` over all groups.
        ln_factorials: f64,
    },
    /// Known scales are folded into `groups`; `sigma` multiplies them (`1` if they are known).
    Normal {
        groups: Vec<CenteredStats>,
        sigma: ScalarParamRef,
    },
}

#[derive(Debug, Clone, Copy, Default)]
struct BernoulliStats {
    ones: f64,
    zeros: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct PoissonStats {
    count: f64,
    total: f64,
}

impl NonCenterObsFactor {
    /// Log-likelihood at `theta`, or `None` outside of the support. Adds its exact gradient to
    /// `g_theta`.
    pub(super) fn val_grad(
        &self,
        blk: &NonCenterBlock,
        theta: &[f64],
        g_theta: &mut [f64],
    ) -> Option<f64> {
        let loc = blk.loc.eval(theta);
        let scale = blk.scale.eval(theta);
        if scale <= 0.0 {
            return None;
        }
        let mut logp = 0.0;
        let mut d_loc = 0.0;
        let mut d_scale = 0.0;
        let mut add_group = |group: usize, value: f64, d_eta: f64| {
            let z_idx = blk.z_offset + group;
            logp += value;
            d_loc += d_eta;
            d_scale += d_eta * theta[z_idx];
            g_theta[z_idx] += d_eta * scale;
        };
        let eta = |group: usize| loc + scale * theta[blk.z_offset + group];
        let mut d_sigma = 0.0;
        // Groups without observations are skipped: `0 * exp(eta)` must not turn into NaN.
        match &self.groups {
            GroupedObs::BernoulliLogit(groups) => {
                for (g, s) in groups.iter().enumerate() {
                    if s.ones + s.zeros > 0.0 {
                        let eta = eta(g);
                        add_group(
                            g,
                            -s.ones * softplus(-eta) - s.zeros * softplus(eta),
                            // `sum y - n sigmoid(eta)` without its cancellation in either tail.
                            s.ones * sigmoid(-eta) - s.zeros * sigmoid(eta),
                        );
                    }
                }
            }
            GroupedObs::PoissonLog { groups, .. } => {
                for (g, s) in groups.iter().enumerate() {
                    if s.count > 0.0 {
                        let eta = eta(g);
                        let mean = s.count * eta.exp();
                        add_group(g, s.total * eta - mean, s.total - mean);
                    }
                }
            }
            GroupedObs::Normal { groups, sigma } => {
                let sigma = sigma.eval(theta);
                if sigma <= 0.0 {
                    return None;
                }
                for (g, s) in groups.iter().enumerate() {
                    // Zero for a group without observations.
                    let lik = s.log_density(eta(g), sigma);
                    add_group(g, lik.logp, lik.d_mu);
                    d_sigma += lik.d_sigma;
                }
            }
        }
        match &self.groups {
            GroupedObs::PoissonLog { ln_factorials, .. } => logp -= ln_factorials,
            GroupedObs::Normal { sigma, .. } => sigma.add_grad(d_sigma, g_theta),
            GroupedObs::BernoulliLogit(_) => {}
        }
        blk.loc.add_grad(d_loc, g_theta);
        blk.scale.add_grad(d_scale, g_theta);
        Some(logp)
    }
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
    let grouped = || group_idx.iter().copied().zip(y.iter().copied());
    let groups = match family {
        DistFamily::BernoulliLogit => {
            let mut groups = vec![BernoulliStats::default(); group_count];
            #[allow(clippy::float_cmp)]
            for (g, yi) in grouped() {
                if yi == 1.0 {
                    groups[g].ones += 1.0;
                } else if yi == 0.0 {
                    groups[g].zeros += 1.0;
                } else {
                    return Err(format!(
                        "bernoulli_logit observation `{obs_var_name}` must be 0 or 1, got {yi}"
                    ));
                }
            }
            GroupedObs::BernoulliLogit(groups)
        }
        DistFamily::PoissonLog => {
            let mut groups = vec![PoissonStats::default(); group_count];
            let mut ln_factorials = 0.0;
            for (g, yi) in grouped() {
                if yi < 0.0 || yi.fract() != 0.0 {
                    return Err(format!(
                        "poisson_log observation `{obs_var_name}` must be a non-negative integer, got {yi}"
                    ));
                }
                groups[g].count += 1.0;
                groups[g].total += yi;
                ln_factorials += lgamma(yi + 1.0);
            }
            GroupedObs::PoissonLog {
                groups,
                ln_factorials,
            }
        }
        _ => {
            let scale = bind_obs_scale(
                plan,
                args[1],
                *target_dim,
                &obs_index,
                &group_idx,
                group_count,
                var_idx_map,
                data,
            )?;
            let mut groups = vec![CenteredStats::default(); group_count];
            for (i, (g, yi)) in grouped().enumerate() {
                let sd = match &scale {
                    ObsScale::Shared(_) => 1.0,
                    ObsScale::Known(sds) => sds[i],
                };
                groups[g]
                    .push(yi, sd)
                    .map_err(|e| format!("observed `{obs_var_name}` at {i}: {e}"))?;
            }
            GroupedObs::Normal {
                groups,
                sigma: match scale {
                    ObsScale::Shared(sigma) => sigma,
                    ObsScale::Known(_) => ScalarParamRef::Const(1.0),
                },
            }
        }
    };

    Ok(Some(NonCenterObsFactor { block_idx, groups }))
}
