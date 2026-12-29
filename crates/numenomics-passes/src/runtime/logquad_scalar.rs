//! Pass 4 1D heteroscedastic Gaussian elimination & IID normal observations.

use super::BoundData;
use super::priors::{
    ScalarParamRef, extract_plate_gather_var, extract_var_ref, resolve_scalar_expr,
};
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
use numenomics_cert::{ObsIndexSpec, ObsScaleSpec, classify_obs_scale};
use numenomics_core::special::HALF_LN_2PI;
use numenomics_ir::interval::{TRANSCENDENTAL_ULPS, next_down_n, next_up_n};
use numenomics_model::{DimId, DistFamily, ExprId, Factor, VarId};
use std::collections::BTreeMap;

/// Centered weighted sufficient statistics of independent `y_i ~ normal(m, s_i)` with common `m`.
///
/// The mean is held as `anchor + offset`, where `anchor` is the first observation. All sums run
/// over `y_i - anchor`, so data with a large common level lose no digits to it.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct CenteredStats {
    /// Observation count `n`.
    count: usize,
    /// Total precision `W = ∑ s_i^-2`.
    weight: f64,
    /// First observation, the origin of `offset`.
    anchor: f64,
    /// Weighted mean of `y_i - anchor`.
    offset: f64,
    /// Weighted scatter `S = ∑ s_i^-2 (y_i - ȳ)^2` about the weighted mean.
    scatter: f64,
    /// Log-scale sum `D = ∑ ln s_i`.
    log_scale: f64,
    /// Exact observation scale `s_0` when `count == 1` (`0.0` otherwise), preserving bit-exact
    /// `sigma_g` without an `exp(ln(sigma))` round-trip for 1-observation groups.
    single_sd: f64,
    /// Outward-rounded FP64 interval bounds for certified multi-observation enclosures.
    weight_dn: f64,
    weight_up: f64,
    num_dn: f64,
    num_up: f64,
    scatter_dn: f64,
    scatter_up: f64,
    log_scale_dn: f64,
    log_scale_up: f64,
}

/// Marginal log-density of one group and its partials.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct GroupMarginal {
    pub(super) logp: f64,
    pub(super) d_mu: f64,
    pub(super) d_tau: f64,
    pub(super) d_sigma: f64,
}

impl CenteredStats {
    /// Adds observation `y` with scale `sd` (West's update of the weighted mean and scatter).
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub(super) fn push(&mut self, y: f64, sd: f64) -> Result<(), String> {
        if !y.is_finite() {
            return Err(format!("non-finite observation {y}"));
        }
        let old_weight = self.weight;
        let w = 1.0 / (sd * sd);
        let weight = old_weight + w;
        if sd <= 0.0 || w <= 0.0 || !weight.is_finite() {
            return Err(format!(
                "observation scale {sd} must be positive with a finite, nonzero precision"
            ));
        }
        let sd2_dn = (sd * sd).next_down().max(0.0);
        let sd2_up = (sd * sd).next_up();
        let wi_dn = if sd2_up.is_finite() && sd2_up > 0.0 {
            (1.0 / sd2_up).next_down().max(0.0)
        } else {
            0.0
        };
        let wi_up = if sd2_dn > 0.0 {
            (1.0 / sd2_dn).next_up()
        } else {
            f64::INFINITY
        };
        let ls_dn = next_down_n(sd.ln(), TRANSCENDENTAL_ULPS);
        let ls_up = next_up_n(sd.ln(), TRANSCENDENTAL_ULPS);

        if self.count == 0 {
            self.anchor = y;
            self.single_sd = sd;
            self.weight_dn = wi_dn;
            self.weight_up = wi_up;
            self.num_dn = 0.0;
            self.num_up = 0.0;
            self.scatter_dn = 0.0;
            self.scatter_up = 0.0;
            self.log_scale_dn = ls_dn;
            self.log_scale_up = ls_up;
        } else {
            self.single_sd = 0.0;
            let off_dn = if self.num_dn >= 0.0 {
                (self.num_dn / self.weight_up).next_down().max(0.0)
            } else {
                -((-self.num_dn) / self.weight_dn).next_up()
            };
            let off_up = if self.num_up >= 0.0 {
                (self.num_up / self.weight_dn).next_up()
            } else {
                -((-self.num_up) / self.weight_up).next_down().max(0.0)
            };
            let (dy_dn, dy_up) = if (y - self.anchor) == 0.0 {
                (0.0, 0.0)
            } else {
                ((y - self.anchor).next_down(), (y - self.anchor).next_up())
            };
            let d_dn = (dy_dn - off_up).next_down();
            let d_up = (dy_up - off_dn).next_up();
            let (d2_dn, d2_up) = if d_dn >= 0.0 {
                ((d_dn * d_dn).next_down().max(0.0), (d_up * d_up).next_up())
            } else if d_up <= 0.0 {
                let lo = -d_up;
                let hi = -d_dn;
                ((lo * lo).next_down().max(0.0), (hi * hi).next_up())
            } else {
                let m = (-d_dn).max(d_up);
                (0.0, (m * m).next_up())
            };
            // Monotone form `1 / (1/w_old + 1/wi)` avoids numerator/denominator dependency blowup.
            let inv_sum_up = ((1.0 / self.weight_dn).next_up() + (1.0 / wi_dn).next_up()).next_up();
            let inv_sum_dn = ((1.0 / self.weight_up).next_down().max(0.0)
                + (1.0 / wi_up).next_down().max(0.0))
            .next_down()
            .max(0.0);
            let coef_dn = if inv_sum_up.is_finite() && inv_sum_up > 0.0 {
                (1.0 / inv_sum_up).next_down().max(0.0)
            } else {
                0.0
            };
            let coef_up = if inv_sum_dn > 0.0 {
                (1.0 / inv_sum_dn).next_up()
            } else {
                f64::INFINITY
            };
            let inc_dn = if coef_dn == 0.0 || d2_dn == 0.0 {
                0.0
            } else {
                (coef_dn * d2_dn).next_down().max(0.0)
            };
            let inc_up = if coef_up == 0.0 || d2_up == 0.0 {
                0.0
            } else {
                (coef_up * d2_up).next_up()
            };
            self.scatter_dn = if self.scatter_dn == 0.0 {
                inc_dn
            } else if inc_dn == 0.0 {
                self.scatter_dn
            } else {
                (self.scatter_dn + inc_dn).next_down().max(0.0)
            };
            self.scatter_up = if self.scatter_up == 0.0 {
                inc_up
            } else if inc_up == 0.0 {
                self.scatter_up
            } else {
                (self.scatter_up + inc_up).next_up()
            };

            let term_dn = if dy_dn >= 0.0 {
                if wi_dn == 0.0 || dy_dn == 0.0 {
                    0.0
                } else {
                    (wi_dn * dy_dn).next_down().max(0.0)
                }
            } else {
                -(wi_up * (-dy_dn)).next_up()
            };
            let term_up = if dy_up >= 0.0 {
                if wi_up == 0.0 || dy_up == 0.0 {
                    0.0
                } else {
                    (wi_up * dy_up).next_up()
                }
            } else {
                -(wi_dn * (-dy_up)).next_down().max(0.0)
            };
            self.num_dn = (self.num_dn + term_dn).next_down();
            self.num_up = (self.num_up + term_up).next_up();
            self.weight_dn = (self.weight_dn + wi_dn).next_down().max(0.0);
            self.weight_up = (self.weight_up + wi_up).next_up();
            self.log_scale_dn = (self.log_scale_dn + ls_dn).next_down();
            self.log_scale_up = (self.log_scale_up + ls_up).next_up();
        }
        let delta = (y - self.anchor) - self.offset;
        let frac = w / weight;
        self.offset += delta * frac;
        // Order-invariant non-negative weighted scatter increment (avoids catastrophic
        // cancellation when `w >> old_weight` rounds `y - mean` to zero).
        self.scatter += old_weight * frac * delta * delta;
        self.weight = weight;
        self.log_scale += sd.ln();
        self.count += 1;
        Ok(())
    }

    /// `ȳ - mu`, or `0` without observations.
    fn mean_minus(&self, mu: f64) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            (self.anchor - mu) + self.offset
        }
    }

    #[allow(clippy::cast_precision_loss)]
    const fn n(&self) -> f64 {
        self.count as f64
    }

    pub(super) const fn count(&self) -> usize {
        self.count
    }

    pub(super) const fn weight(&self) -> f64 {
        self.weight
    }

    pub(super) fn y_bar(&self) -> f64 {
        self.anchor + self.offset
    }

    pub(super) const fn scatter(&self) -> f64 {
        self.scatter
    }

    pub(super) const fn log_scale(&self) -> f64 {
        self.log_scale
    }

    pub(super) fn exact_single_sd(&self) -> Option<f64> {
        (self.count == 1 && self.scatter == 0.0 && self.single_sd > 0.0).then_some(self.single_sd)
    }

    pub(super) fn y_bar_bounds(&self) -> (f64, f64) {
        if self.count <= 1 {
            (self.anchor, self.anchor)
        } else {
            let off_dn = if self.num_dn >= 0.0 {
                (self.num_dn / self.weight_up).next_down().max(0.0)
            } else {
                -((-self.num_dn) / self.weight_dn).next_up()
            };
            let off_up = if self.num_up >= 0.0 {
                (self.num_up / self.weight_dn).next_up()
            } else {
                -((-self.num_up) / self.weight_up).next_down().max(0.0)
            };
            (
                (self.anchor + off_dn).next_down(),
                (self.anchor + off_up).next_up(),
            )
        }
    }

    pub(super) const fn weight_bounds(&self) -> (f64, f64) {
        (self.weight_dn, self.weight_up)
    }

    pub(super) const fn scatter_bounds(&self) -> (f64, f64) {
        (self.scatter_dn, self.scatter_up)
    }

    pub(super) const fn log_scale_bounds(&self) -> (f64, f64) {
        (self.log_scale_dn, self.log_scale_up)
    }

    /// `∑ ln normal(y_i | mu, sigma s_i)` and its partials in `mu` and `sigma`.
    pub(super) fn log_density(&self, mu: f64, sigma: f64) -> GroupMarginal {
        self.marginal(mu, 0.0, sigma)
    }

    /// `ln ∫ normal(a | mu, tau) ∏ normal(y_i | a, sigma s_i) da` and its exact partials.
    ///
    /// With `W`, `S`, `D` taken at `sigma`, `v = 1 + tau² W` and `d = ȳ - mu`, the value is
    /// `-n/2 ln 2π - D - ½ ln v - ½ (S + W d² / v)`. An empty group contributes exactly `0`.
    pub(super) fn marginal(&self, mu: f64, tau: f64, sigma: f64) -> GroupMarginal {
        if self.count == 0 {
            return GroupMarginal::default();
        }
        let inv_sig2 = 1.0 / (sigma * sigma);
        let weight = self.weight * inv_sig2;
        let scatter = self.scatter * inv_sig2;
        let spread = tau * tau * weight;
        // Precision of `ȳ` around `mu`: `1 / (tau² + 1/W)`.
        let precision = weight / (1.0 + spread);
        let d = self.mean_minus(mu);
        let quad = precision * d * d;
        GroupMarginal {
            logp: -self.n() * (HALF_LN_2PI + sigma.ln())
                - self.log_scale
                - 0.5 * (spread.ln_1p() + scatter + quad),
            d_mu: precision * d,
            d_tau: tau * precision * (quad - 1.0),
            d_sigma: (tau * tau * precision + scatter + quad / (1.0 + spread) - self.n()) / sigma,
        }
    }

    /// Mean and sd of the latent `a | y`; the prior `(mu, tau)` itself without observations.
    pub(super) fn conditional(&self, mu: f64, tau: f64, sigma: f64) -> (f64, f64) {
        if self.count == 0 {
            return (mu, tau);
        }
        let inv_sig2 = 1.0 / (sigma * sigma);
        let weight = self.weight * inv_sig2;
        let spread = tau * tau * weight;
        if spread >= 1.0 {
            // Anchor at the observation mean `ȳ` when data precision dominates prior
            // precision so `mu + shrink * (ȳ - mu)` cannot cancel `ȳ` against `mu`.
            let y_bar = self.anchor + self.offset;
            let mean = y_bar + (mu - y_bar) / (1.0 + spread);
            let sd = 1.0 / (weight + 1.0 / (tau * tau)).sqrt();
            (mean, sd)
        } else {
            let shrink = spread / (1.0 + spread);
            (
                mu + shrink * self.mean_minus(mu),
                tau / (1.0 + spread).sqrt(),
            )
        }
    }

    /// Mean and sd of the standardized latent `z | y` (`z ~ N(0, 1)`, `y_i ~ N(mu + tau * z, sigma * s_i)`).
    /// Valid for all finite real `tau` (including `tau == 0` and negative `tau`).
    pub(super) fn conditional_non_centered(&self, mu: f64, tau: f64, sigma: f64) -> (f64, f64) {
        if self.count == 0 {
            return (0.0, 1.0);
        }
        let sqrt_w = self.weight.sqrt() / sigma;
        let s = tau * sqrt_w;
        let inv_h = 1.0 / 1.0_f64.hypot(s);
        let mean = (s * inv_h) * (inv_h * sqrt_w * self.mean_minus(mu));
        (mean, inv_h)
    }
}

/// Data-bound eliminated `BlockDiag` Gaussian block.
#[derive(Debug, Clone)]
pub(super) struct BlockSuffStats {
    pub(super) eliminated_name: String,
    /// Per-group statistics. Known scales are folded in; a shared scale is not.
    pub(super) groups: Vec<CenteredStats>,
    /// Prior mean binding (scalar var index in reduced layout, or constant).
    pub(super) prior_mean: ScalarParamRef,
    /// Prior sd binding.
    pub(super) prior_sd: ScalarParamRef,
    /// Shared observation sd multiplying the scales in `groups` (`1` if those are known).
    pub(super) obs_sd: ScalarParamRef,
    /// `true` when this block eliminated standardized `z ~ normal(0, 1)` (allowing any real `tau`).
    pub(super) is_non_centered: bool,
}

impl BlockSuffStats {
    /// Resolves `(mu, tau, sigma)`, or `None` if a required scale is not strictly positive.
    pub(super) fn hyperparameters(&self, theta: &[f64]) -> Option<(f64, f64, f64)> {
        let tau = self.prior_sd.eval(theta);
        let sigma = self.obs_sd.eval(theta);
        let tau_ok = if self.is_non_centered {
            tau.is_finite()
        } else {
            tau > 0.0
        };
        (tau_ok && sigma > 0.0).then(|| (self.prior_mean.eval(theta), tau, sigma))
    }
}

/// Observation scale resolved at data load.
#[derive(Debug, Clone)]
pub(super) enum ObsScale {
    /// One scalar for all observations.
    Shared(ScalarParamRef),
    /// Known strictly positive scale `s_i` of each observation.
    Known(Vec<f64>),
}

/// Data-bound iid scalar Normal observation block (`observe y[i] ~ normal(mu, sigma)`)
/// compressed to O(1) centered sufficient statistics.
#[derive(Debug, Clone)]
pub(super) struct IidNormalObs {
    pub(super) stats: CenteredStats,
    pub(super) mu: ScalarParamRef,
    pub(super) sigma: ScalarParamRef,
}

/// Reads an `IndexMap` of length `obs_count` and checks every entry against `group_count`.
pub(super) fn bind_index_map(
    data: &BoundData,
    name: &str,
    obs_count: usize,
    group_dim_name: &str,
    group_count: usize,
) -> Result<Vec<usize>, String> {
    let raw = data
        .ints
        .get(name)
        .ok_or_else(|| format!("missing index map data `{name}`"))?;
    if raw.len() != obs_count {
        return Err(format!(
            "index map `{name}` len {} != {obs_count}",
            raw.len()
        ));
    }
    raw.iter()
        .map(|&g| {
            usize::try_from(g)
                .ok()
                .filter(|&g| g < group_count)
                .ok_or_else(|| {
                    format!(
                        "IndexMap `{name}` entry {g} out of bounds for `{group_dim_name}` (size {group_count})"
                    )
                })
        })
        .collect()
}

/// Resolves the scale of every observation as [`classify_obs_scale`] certified it: a shared
/// scalar, `se[i]`, or `se[g[i]]`. Known scales must be strictly positive and finite.
#[allow(clippy::too_many_arguments)]
pub(super) fn bind_obs_scale(
    plan: &CompiledPlan,
    obs_sd: ExprId,
    plate_dim: DimId,
    obs_index: &ObsIndexSpec,
    group_idx: &[usize],
    group_count: usize,
    var_idx_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<ObsScale, String> {
    let load = |vid: VarId, expected: usize| {
        let name = &plan
            .model
            .var(vid)
            .ok_or_else(|| format!("missing observation scale var {vid:?}"))?
            .name;
        let sds = data
            .reals
            .get(name)
            .ok_or_else(|| format!("missing data `{name}`"))?;
        if sds.len() != expected {
            return Err(format!("data `{name}` len {} != {expected}", sds.len()));
        }
        if let Some(bad) = sds.iter().find(|&&v| v <= 0.0 || !v.is_finite()) {
            return Err(format!(
                "data `{name}` must be strictly positive and finite, got {bad}"
            ));
        }
        Ok(sds)
    };
    match classify_obs_scale(&plan.post_constrained, obs_sd, plate_dim, obs_index) {
        Some(ObsScaleSpec::Scalar) => {
            let scale = resolve_scalar_expr(plan, obs_sd, var_idx_map, data)?;
            if let ScalarParamRef::Const(c) = scale
                && (c <= 0.0 || !c.is_finite())
            {
                return Err(format!(
                    "observation sd must be strictly positive and finite, got {c}"
                ));
            }
            Ok(ObsScale::Shared(scale))
        }
        Some(ObsScaleSpec::PerObservation(vid)) => {
            Ok(ObsScale::Known(load(vid, group_idx.len())?.clone()))
        }
        Some(ObsScaleSpec::PerGroup(vid)) => {
            let sds = load(vid, group_count)?;
            Ok(ObsScale::Known(group_idx.iter().map(|&g| sds[g]).collect()))
        }
        None => Err(format!(
            "unsupported indexing in observation scale expression {obs_sd:?}"
        )),
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn bind_iid_normal_obs_factor(
    plan: &CompiledPlan,
    f: &Factor,
    family: DistFamily,
    value: ExprId,
    args: &[ExprId],
    var_idx_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<Option<IidNormalObs>, String> {
    if family != DistFamily::Normal || f.modifier.is_some() || args.len() != 2 || f.plates.len() > 1
    {
        return Ok(None);
    }
    let Ok(mu) = resolve_scalar_expr(plan, args[0], var_idx_map, data) else {
        return Ok(None);
    };
    let Ok(sigma) = resolve_scalar_expr(plan, args[1], var_idx_map, data) else {
        return Ok(None);
    };
    let (obs_vid, expected_len) = if f.plates.is_empty() {
        let Some(vid) = extract_var_ref(plan, value) else {
            return Ok(None);
        };
        (vid, 1usize)
    } else {
        let plate_dim = f.plates[0];
        let Some(vid) = extract_plate_gather_var(plan, value, plate_dim) else {
            return Ok(None);
        };
        (
            vid,
            resolve_dim_len_checked(&plan.model, plate_dim, &data.dim_sizes)?,
        )
    };
    let obs_name = plan
        .model
        .var(obs_vid)
        .map_or("?", |v| v.name.as_str())
        .to_owned();
    let y = data
        .reals
        .get(&obs_name)
        .ok_or_else(|| format!("missing observed data `{obs_name}`"))?;
    if y.len() != expected_len {
        return Err(format!(
            "observed data `{obs_name}` length {} != expected {expected_len}",
            y.len()
        ));
    }
    let mut stats = CenteredStats::default();
    for (i, &yi) in y.iter().enumerate() {
        stats
            .push(yi, 1.0)
            .map_err(|e| format!("observed data `{obs_name}` at {i}: {e}"))?;
    }
    Ok(Some(IidNormalObs { stats, mu, sigma }))
}

#[allow(clippy::too_many_lines)]
pub(super) fn bind_1d_blocks(
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<Vec<BlockSuffStats>, String> {
    let mut blocks = Vec::with_capacity(plan.eliminations.len());
    for elim in &plan.eliminations {
        let group_count = resolve_dim_len_checked(&plan.model, elim.plate_dim, &data.dim_sizes)?;
        let y = data
            .reals
            .get(&elim.obs_var_name)
            .ok_or_else(|| format!("missing observed data `{}`", elim.obs_var_name))?;

        let group_idx = match &elim.obs_index {
            ObsIndexSpec::DirectPlate => (0..group_count).collect(),
            ObsIndexSpec::IndexedMap { obs_dim, .. } => {
                let obs_count = resolve_dim_len_checked(&plan.model, *obs_dim, &data.dim_sizes)?;
                let im_name = elim
                    .index_map_name
                    .as_deref()
                    .ok_or_else(|| "missing index map name".to_owned())?;
                bind_index_map(data, im_name, obs_count, &elim.plate_dim_name, group_count)?
            }
        };
        if y.len() != group_idx.len() {
            return Err(format!(
                "observed `{}` len {} != plate dim `{}` len {}",
                elim.obs_var_name,
                y.len(),
                elim.obs_dim_name,
                group_idx.len()
            ));
        }

        let scale = bind_obs_scale(
            plan,
            elim.obs_sd,
            elim.plate_dim,
            &elim.obs_index,
            &group_idx,
            group_count,
            var_c_offset_map,
            data,
        )?;
        let mut groups = vec![CenteredStats::default(); group_count];
        for (i, (&g, &yi)) in group_idx.iter().zip(y).enumerate() {
            let sd = match &scale {
                ObsScale::Shared(_) => 1.0,
                ObsScale::Known(sds) => sds[i],
            };
            groups[g]
                .push(yi, sd)
                .map_err(|e| format!("observed `{}` at {i}: {e}", elim.obs_var_name))?;
        }

        blocks.push(BlockSuffStats {
            eliminated_name: elim.eliminated_name.clone(),
            groups,
            prior_mean: resolve_scalar_expr(plan, elim.prior_mean, var_c_offset_map, data)?,
            prior_sd: resolve_scalar_expr(plan, elim.prior_sd, var_c_offset_map, data)?,
            obs_sd: match scale {
                ObsScale::Shared(sd) => sd,
                ObsScale::Known(_) => ScalarParamRef::Const(1.0),
            },
            is_non_centered: elim.is_non_centered,
        });
    }
    Ok(blocks)
}
