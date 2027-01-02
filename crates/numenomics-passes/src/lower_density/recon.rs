use super::tensor::{expr_contains_nonfinite_const, sum_exprs};
use super::{LowerCtx, WitnessAccum};
use crate::conjugate::NonGaussianConjugateElimination;
use crate::logquad_multi_obs::MultiObsBlockDiagElimination;
use crate::logquad_nc_2d::BlockDiagNc2dElimination;
use crate::runtime::BoundData;
use numenomics_cert::{ConjugateFamily, ConjugateObsAccess, NonCentered2dCoupling, ObsIndexSpec};
use numenomics_core::special::{HALF_LN_2PI, lgamma};
use numenomics_ir::ProgramScratch;
use numenomics_ir::density_builder::{BranchCmp, CompiledVectorMap};
use numenomics_ir::graph::{Expr, UnOp};
use numenomics_model::{DimId, expr_uses_plate_index};

/// Compiled pure-Rust evaluator for Pass 5 non-centered reconstruction
/// (`theta -> [centered_0..., centered_1..., ..., nc_log_jacobian]`).
#[derive(Debug, Clone)]
pub(crate) struct NcReconEvaluator {
    /// `(centered_name, offset, len)` slices inside `map`'s output vector.
    pub(crate) slices: Vec<(String, usize, usize)>,
    /// Compiled map from constrained surviving `theta` (`total_c_dim`) to
    /// reconstructed centered coordinates plus the total Pass 5 log-Jacobian.
    pub(crate) map: CompiledVectorMap,
}

impl NcReconEvaluator {
    pub(crate) fn eval_into_with_scratch(
        &self,
        theta: &[f64],
        flat_out: &mut [f64],
        scratch: &mut ProgramScratch,
    ) -> Result<(), String> {
        if theta.len() != self.map.dim() {
            return Err(format!(
                "nc_recon input len {} != expected {}",
                theta.len(),
                self.map.dim()
            ));
        }
        self.map.eval_with_scratch(theta, flat_out, scratch);
        Ok(())
    }

    pub(crate) fn eval_centered(&self, theta: &[f64]) -> Result<Vec<(String, Vec<f64>)>, String> {
        let mut flat_out = vec![0.0_f64; self.map.out_dim()];
        let mut scratch = ProgramScratch::default();
        self.eval_into_with_scratch(theta, &mut flat_out, &mut scratch)?;
        Ok(self
            .slices
            .iter()
            .map(|(name, off, len)| (name.clone(), flat_out[*off..*off + *len].to_vec()))
            .collect())
    }

    pub(crate) fn eval_jacobian(&self, theta: &[f64]) -> Result<f64, String> {
        let mut flat_out = vec![0.0_f64; self.map.out_dim()];
        let mut scratch = ProgramScratch::default();
        self.eval_into_with_scratch(theta, &mut flat_out, &mut scratch)?;
        let jac = flat_out.last().copied().unwrap_or(0.0);
        if !jac.is_finite() {
            return Err("non-centered scale must be strictly positive".into());
        }
        Ok(jac)
    }
}

/// Compiled pure-Rust evaluator for Pass 4 2D non-centered `BlockDiag(M)` conditional
/// reconstruction (`theta -> [(mean_g[0..M], chol_lower_g[0..M*(M+1)/2]) for g in 0..G]`).
///
/// For each group `g`, `C_g` is the lower Cholesky factor of the strictly SPD posterior
/// precision `P_g = I_M + L_0^T A_g L_0 >= I_M` (`C_g C_g^T = P_g`), so conditional draws
/// are `z_{:, g} = mean_g + C_g^{-T} eps_g` with `eps_g ~ N(0, I_M)`.
#[derive(Debug, Clone)]
pub(crate) struct Nc2dReconEvaluator {
    /// `(eliminated_name, out_offset, feature_count, group_count)` per eliminated 2D block.
    pub(crate) blocks: Vec<(String, usize, usize, usize)>,
    /// Compiled map from constrained surviving `theta` (`total_c_dim`) to flat moment/Cholesky tuples.
    pub(crate) map: CompiledVectorMap,
}

impl Nc2dReconEvaluator {
    pub(crate) fn eval_flat_with_scratch(
        &self,
        theta: &[f64],
        flat_out: &mut [f64],
        scratch: &mut ProgramScratch,
    ) -> Result<(), String> {
        if theta.len() != self.map.dim() {
            return Err(format!(
                "nc_2d_recon input len {} != expected {}",
                theta.len(),
                self.map.dim()
            ));
        }
        self.map.eval_with_scratch(theta, flat_out, scratch);
        Ok(())
    }
}

/// Compiled pure-Rust evaluator for Pass 4 multi-observation affine-Gaussian conditional
/// moments (`theta -> [(mean_g, sd_g) for each group g of each eliminated block]`).
#[derive(Debug, Clone)]
pub(crate) struct MultiObsReconEvaluator {
    /// `(eliminated_name, offset, group_count)` slices inside `map`'s output vector
    /// (each group occupies 2 consecutive slots: `[mean_g, sd_g]`).
    pub(crate) blocks: Vec<(String, usize, usize)>,
    /// Compiled map from constrained surviving `theta` (`total_c_dim`) to
    /// flattened `[mean_0, sd_0, mean_1, sd_1, ...]`.
    pub(crate) map: CompiledVectorMap,
}

impl MultiObsReconEvaluator {
    pub(crate) fn eval_flat_with_scratch(
        &self,
        theta: &[f64],
        flat_out: &mut [f64],
        scratch: &mut ProgramScratch,
    ) -> Result<(), String> {
        if theta.len() != self.map.dim() {
            return Err(format!(
                "multi_obs_recon input len {} != expected {}",
                theta.len(),
                self.map.dim()
            ));
        }
        self.map.eval_with_scratch(theta, flat_out, scratch);
        Ok(())
    }

    pub(crate) fn eval_moments(
        &self,
        theta: &[f64],
        block_idx: usize,
    ) -> Result<Vec<(f64, f64)>, String> {
        let &(ref name, off, group_count) = self
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("multi-obs block {block_idx} out of range"))?;
        let mut flat_out = vec![0.0_f64; self.map.out_dim()];
        let mut scratch = ProgramScratch::default();
        self.eval_flat_with_scratch(theta, &mut flat_out, &mut scratch)?;
        let mut moments = Vec::with_capacity(group_count);
        for g in 0..group_count {
            let mean = flat_out[off + 2 * g];
            let sd = flat_out[off + 2 * g + 1];
            if !mean.is_finite() || !sd.is_finite() || sd <= 0.0 {
                return Err(format!(
                    "invalid conditional moments for `{name}[{g}]`: mean={mean}, sd={sd}"
                ));
            }
            moments.push((mean, sd));
        }
        Ok(moments)
    }
}

/// Precomputed data-load sufficient statistics for one Pass 4 non-Gaussian conjugate elimination.
pub(super) struct BoundConjugateStats {
    pub(super) group_count: usize,
    pub(super) event_len: usize,
    /// Per-group (or per-(group, category)) count sums `S_{y,g}`.
    pub(super) sum_y: Vec<f64>,
    /// Per-group auxiliary sum: failures `∑(n - y)` for Beta-Binomial, exposures `∑ e_i` for
    /// Gamma-Poisson, unused for Dirichlet-Multinomial.
    pub(super) sum_aux: Vec<f64>,
    /// Per-group total trials/counts `∑ n_i`.
    pub(super) sum_n: Vec<f64>,
    /// Exact combinatorial/exposure log constant `C_g` (`ExactNorm`).
    pub(super) log_const: Vec<f64>,
    /// True if any bound count/trial/exposure violates distribution support.
    pub(super) outside_support: bool,
}

/// One bound non-Gaussian conjugate block inside [`ConjugateReconEvaluator`].
#[derive(Debug, Clone)]
pub(crate) struct ConjugateReconBlock {
    pub(crate) family: ConjugateFamily,
    pub(crate) eliminated_name: String,
    /// Number of independent groups `G` (`1` for an unplated scalar or simplex latent).
    pub(crate) group_count: usize,
    /// Number of simplex categories `K` for `DirichletMultinomial` (`1` for scalar families).
    pub(crate) event_len: usize,
    /// Start offset of this block's posterior parameters inside `map`'s output vector:
    /// - `BetaBinomial`: `2 * group_count` slots (`[alpha'_0, beta'_0, ...]`)
    /// - `GammaPoisson`: `2 * group_count` slots (`[shape'_0, rate'_0, ...]`)
    /// - `DirichletMultinomial`: `group_count * event_len` slots (`[alpha'_{0,0}, ...]`)
    pub(crate) param_offset: usize,
}

/// Compiled pure-Rust evaluator for Pass 4 non-Gaussian conjugate posterior parameters
/// (`theta -> posterior Beta / Gamma / Dirichlet hyperparameters`).
#[derive(Debug, Clone)]
pub(crate) struct ConjugateReconEvaluator {
    pub(crate) blocks: Vec<ConjugateReconBlock>,
    pub(crate) map: CompiledVectorMap,
}

impl ConjugateReconEvaluator {
    pub(crate) fn eval_flat_with_scratch(
        &self,
        theta: &[f64],
        flat_out: &mut [f64],
        scratch: &mut ProgramScratch,
    ) -> Result<(), String> {
        if theta.len() != self.map.dim() {
            return Err(format!(
                "conjugate_recon input len {} != expected {}",
                theta.len(),
                self.map.dim()
            ));
        }
        self.map.eval_with_scratch(theta, flat_out, scratch);
        Ok(())
    }
}

pub(super) struct MultiObsTermExprs {
    pub(super) y: Expr,
    pub(super) offset: Expr,
    pub(super) slope: Expr,
    pub(super) scale: Expr,
}

struct Nc2dObsEntry {
    y: f64,
    x: Vec<f64>,
    offset: Expr,
    scale: Expr,
}

impl LowerCtx<'_> {
    /// Collects per-group observed `(y, offset, slope, scale)` tuples for `elim`, filtering out
    /// missing entries statically at bind time BEFORE ever reading `y[i]` (100% NaN-safe).
    #[allow(clippy::too_many_lines)]
    pub(super) fn collect_multi_obs_by_group(
        &mut self,
        elim: &MultiObsBlockDiagElimination,
        data: &BoundData,
    ) -> Result<Vec<Vec<MultiObsTermExprs>>, String> {
        let group_count = self.dim_sizes[&elim.plate_dim];
        let mut per_group: Vec<Vec<MultiObsTermExprs>> =
            (0..group_count).map(|_| Vec::new()).collect();

        for obs in &elim.obs_factors {
            let (obs_plate, group_idx): (DimId, Vec<usize>) = match &obs.obs_index {
                ObsIndexSpec::DirectPlate => (elim.plate_dim, (0..group_count).collect()),
                ObsIndexSpec::IndexedMap { obs_dim, .. } => {
                    let obs_count = self.dim_sizes[obs_dim];
                    let im_name = obs
                        .index_map_name
                        .as_deref()
                        .ok_or_else(|| "missing index map name".to_owned())?;
                    let raw_idx = data
                        .ints
                        .get(im_name)
                        .ok_or_else(|| format!("missing index map data `{im_name}`"))?;
                    if raw_idx.len() != obs_count {
                        return Err(format!(
                            "index map `{im_name}` len {} != {obs_count}",
                            raw_idx.len()
                        ));
                    }
                    let mut mapped = Vec::with_capacity(obs_count);
                    for &g in raw_idx {
                        let gu = usize::try_from(g)
                            .ok()
                            .filter(|&v| v < group_count)
                            .ok_or_else(|| {
                                format!(
                                    "IndexMap `{im_name}` entry {g} out of bounds for `{}` (size {group_count})",
                                    elim.plate_dim_name
                                )
                            })?;
                        mapped.push(gu);
                    }
                    (*obs_dim, mapped)
                }
            };
            let obs_count = group_idx.len();
            let y_raw: Vec<f64> = if let Some(rv) = data.reals.get(&obs.obs_var_name) {
                rv.clone()
            } else if let Some(iv) = data.ints.get(&obs.obs_var_name) {
                #[allow(clippy::cast_precision_loss)]
                iv.iter().map(|&v| v as f64).collect()
            } else {
                return Err(format!("missing observed data `{}`", obs.obs_var_name));
            };
            if y_raw.len() != obs_count {
                return Err(format!(
                    "observed `{}` len {} != plate dim `{}` len {obs_count}",
                    obs.obs_var_name,
                    y_raw.len(),
                    obs.obs_dim_name
                ));
            }

            let prev_idx = self.plate_indices.get(&obs_plate).copied();
            for (i, &g) in group_idx.iter().enumerate() {
                self.plate_indices.insert(obs_plate, i);
                // CRITICAL SOUNDNESS: evaluate `| mi(mask)` FIRST and skip missing entries
                // before ever touching `y_raw[i]` (which may be `NaN`!).
                if let Some(mask_expr) = obs.missing_mask
                    && self.eval_static_missing_indicator(mask_expr)?
                {
                    continue;
                }

                let yi = y_raw[i];
                if !yi.is_finite() {
                    return Err(format!(
                        "non-finite observed `{}` at index {i}: {yi}",
                        obs.obs_var_name
                    ));
                }
                let offset_expr = match obs.offset {
                    Some(off) => self.lower_expr(off)?.as_scalar()?.clone(),
                    None => Expr::c(0.0),
                };
                let slope_raw = match obs.slope {
                    Some(sl) => self.lower_expr(sl)?.as_scalar()?.clone(),
                    None => Expr::c(1.0),
                };
                let slope_expr = if obs.negate_slope {
                    -slope_raw
                } else {
                    slope_raw
                };
                let scale_expr = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
                if let Some(c) = scale_expr.as_const()
                    && (c <= 0.0 || !c.is_finite())
                {
                    return Err(format!(
                        "observation sd must be strictly positive and finite, got {c}"
                    ));
                }
                if self.has_mi_nonfinite_data
                    && (expr_contains_nonfinite_const(&offset_expr)
                        || expr_contains_nonfinite_const(&slope_expr)
                        || expr_contains_nonfinite_const(&scale_expr))
                {
                    return Err(format!(
                        "non-finite predictor/scale for `{}` at unmasked index {i}",
                        obs.obs_var_name
                    ));
                }
                per_group[g].push(MultiObsTermExprs {
                    y: Expr::c(yi),
                    offset: offset_expr,
                    slope: slope_expr,
                    scale: scale_expr,
                });
            }
            if let Some(old) = prev_idx {
                self.plate_indices.insert(obs_plate, old);
            } else {
                self.plate_indices.remove(&obs_plate);
            }
        }
        Ok(per_group)
    }

    /// Lowers the exact marginalized log-density for a Pass 4 multi-observation affine-Gaussian
    /// elimination into `self.builder`.
    ///
    /// Matches `NumenomicsPPL.logQuad_multiObsMasked_blockDiag_sound`:
    /// - All-missing group (`per_group[g].is_empty()`): exact marginal contribution `0.0`.
    /// - Observed group: centered around `mu_g`:
    ///   `logp_g = 0.5 * (tau^2 * r^2 / (1 + tau^2 * W) - ln(1 + tau^2 * W) - Q) - D`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_multi_obs_marginal(
        &mut self,
        elim: &MultiObsBlockDiagElimination,
        data: &BoundData,
    ) -> Result<(), String> {
        let per_group = self.collect_multi_obs_by_group(elim, data)?;
        let prev_idx = self.plate_indices.get(&elim.plate_dim).copied();

        for (g, obs_list) in per_group.into_iter().enumerate() {
            self.plate_indices.insert(elim.plate_dim, g);
            let prior_is_missing = match elim.prior_missing_mask {
                Some(mask_expr) => self.eval_static_missing_indicator(mask_expr)?,
                None => false,
            };
            if prior_is_missing {
                if obs_list.is_empty() {
                    return Err(format!(
                        "cannot marginalize `{}`[{g}] with masked prior and no active observations",
                        elim.eliminated_name
                    ));
                }
                if obs_list.len() == 1
                    && obs_list[0]
                        .slope
                        .as_const()
                        .is_some_and(|s| (s.abs() - 1.0) == 0.0)
                {
                    // ∫ N(y | offset ± x, sigma) dx = 1 identically (logp = 0.0).
                    continue;
                }
                let mut w_terms = Vec::with_capacity(obs_list.len());
                let mut eta_terms = Vec::with_capacity(obs_list.len());
                let mut q_terms = Vec::with_capacity(obs_list.len());
                let mut d_terms = Vec::with_capacity(obs_list.len());
                for term in obs_list {
                    let scale_b = self.builder.bind(&term.scale)?;
                    let inv_var = self
                        .builder
                        .bind(&(Expr::c(1.0) / (scale_b.clone() * scale_b.clone())))?;
                    let slope_b = self.builder.bind(&term.slope)?;
                    let resid = self.builder.bind(&(term.y - term.offset))?;
                    let slope_inv_var = self.builder.bind(&(slope_b.clone() * inv_var.clone()))?;
                    w_terms.push(slope_b * slope_inv_var.clone());
                    eta_terms.push(slope_inv_var * resid.clone());
                    q_terms.push(resid.clone() * resid * inv_var);
                    d_terms.push(scale_b.ln() + Expr::c(HALF_LN_2PI));
                }
                let w_g = self.builder.bind(&sum_exprs(w_terms))?;
                let eta_g = self.builder.bind(&sum_exprs(eta_terms))?;
                let q_g = sum_exprs(q_terms);
                let d_g = sum_exprs(d_terms);
                let logp_g = Expr::c(0.5) * (eta_g.clone() * eta_g / w_g.clone() - w_g.ln() - q_g)
                    - d_g
                    + Expr::c(HALF_LN_2PI);
                self.builder.add_log_density(&logp_g)?;
                continue;
            }
            let tau_g = self.lower_expr(elim.prior_sd)?.as_scalar()?.clone();
            if let Some(c) = tau_g.as_const()
                && (c <= 0.0 || !c.is_finite())
            {
                return Err(format!(
                    "prior sd must be strictly positive and finite, got {c}"
                ));
            }
            if obs_list.is_empty() {
                // All observations for group `g` are missing: prior integrates identically to 1
                // (marginal log-density contribution = 0.0).
                continue;
            }
            let mu_g = self.lower_expr(elim.prior_mean)?.as_scalar()?.clone();
            let mu_b = self.builder.bind(&mu_g)?;
            let tau_b = self.builder.bind(&tau_g)?;
            let tau2 = self.builder.bind(&(tau_b.clone() * tau_b))?;

            let mut w_terms = Vec::with_capacity(obs_list.len());
            let mut r_terms = Vec::with_capacity(obs_list.len());
            let mut q_terms = Vec::with_capacity(obs_list.len());
            let mut d_terms = Vec::with_capacity(obs_list.len());

            for term in obs_list {
                let scale_b = self.builder.bind(&term.scale)?;
                let inv_var = self
                    .builder
                    .bind(&(Expr::c(1.0) / (scale_b.clone() * scale_b.clone())))?;
                let slope_b = self.builder.bind(&term.slope)?;
                let resid = self
                    .builder
                    .bind(&(term.y - term.offset - slope_b.clone() * mu_b.clone()))?;
                let slope_inv_var = self.builder.bind(&(slope_b.clone() * inv_var.clone()))?;

                w_terms.push(slope_b * slope_inv_var.clone());
                r_terms.push(slope_inv_var * resid.clone());
                q_terms.push(resid.clone() * resid * inv_var);
                d_terms.push(scale_b.ln() + Expr::c(HALF_LN_2PI));
            }

            let w_g = self.builder.bind(&sum_exprs(w_terms))?;
            let r_g = self.builder.bind(&sum_exprs(r_terms))?;
            let q_g = sum_exprs(q_terms);
            let d_g = sum_exprs(d_terms);

            let spread = self.builder.bind(&(tau2.clone() * w_g))?;
            let one_plus_spread = self.builder.bind(&(Expr::c(1.0) + spread.clone()))?;
            let logp_g = Expr::c(0.5)
                * (tau2 * r_g.clone() * r_g / one_plus_spread - spread.apply(UnOp::Ln1p) - q_g)
                - d_g;
            self.builder.add_log_density(&logp_g)?;
        }

        if let Some(old) = prev_idx {
            self.plate_indices.insert(elim.plate_dim, old);
        } else {
            self.plate_indices.remove(&elim.plate_dim);
        }
        Ok(())
    }

    /// Lowers exact conditional Gaussian posterior moments `(mean_g, sd_g)` for each group
    /// `g in 0..G` into `self.builder` for [`MultiObsReconEvaluator`].
    pub(super) fn lower_multi_obs_moments(
        &mut self,
        elim: &MultiObsBlockDiagElimination,
        data: &BoundData,
    ) -> Result<Vec<Expr>, String> {
        let per_group = self.collect_multi_obs_by_group(elim, data)?;
        let prev_idx = self.plate_indices.get(&elim.plate_dim).copied();
        let mut out = Vec::with_capacity(per_group.len() * 2);

        for (g, obs_list) in per_group.into_iter().enumerate() {
            self.plate_indices.insert(elim.plate_dim, g);
            let prior_is_missing = match elim.prior_missing_mask {
                Some(mask_expr) => self.eval_static_missing_indicator(mask_expr)?,
                None => false,
            };
            if prior_is_missing {
                if obs_list.is_empty() {
                    return Err(format!(
                        "cannot reconstruct `{}`[{g}] with masked prior and no active observations",
                        elim.eliminated_name
                    ));
                }
                if obs_list.len() == 1
                    && let Some(s) = obs_list[0].slope.as_const()
                    && (s.abs() - 1.0) == 0.0
                {
                    let term = &obs_list[0];
                    let diff = term.y.clone() - term.offset.clone();
                    let mean_g = if s < 0.0 { -diff } else { diff };
                    out.push(mean_g);
                    out.push(term.scale.clone());
                    continue;
                }
                let mut w_terms = Vec::with_capacity(obs_list.len());
                let mut eta_terms = Vec::with_capacity(obs_list.len());
                for term in obs_list {
                    let scale_b = self.builder.bind(&term.scale)?;
                    let inv_var = self
                        .builder
                        .bind(&(Expr::c(1.0) / (scale_b.clone() * scale_b)))?;
                    let slope_b = self.builder.bind(&term.slope)?;
                    let slope_inv_var = self.builder.bind(&(slope_b.clone() * inv_var))?;
                    w_terms.push(slope_b * slope_inv_var.clone());
                    eta_terms.push(slope_inv_var * (term.y - term.offset));
                }
                let w_g = self.builder.bind(&sum_exprs(w_terms))?;
                let eta_g = sum_exprs(eta_terms);
                out.push(eta_g / w_g.clone());
                out.push(Expr::c(1.0) / w_g.sqrt());
                continue;
            }
            let mu_g = self.lower_expr(elim.prior_mean)?.as_scalar()?.clone();
            let tau_g = self.lower_expr(elim.prior_sd)?.as_scalar()?.clone();
            if obs_list.is_empty() {
                // Exact prior conditional N(mu_g, tau_g^2) when all observations are missing.
                out.push(mu_g);
                out.push(tau_g);
                continue;
            }
            let tau_b = self.builder.bind(&tau_g)?;
            let tau2 = self.builder.bind(&(tau_b.clone() * tau_b.clone()))?;

            let mut w_terms = Vec::with_capacity(obs_list.len());
            let mut eta_obs_terms = Vec::with_capacity(obs_list.len());
            for term in obs_list {
                let scale_b = self.builder.bind(&term.scale)?;
                let inv_var = self
                    .builder
                    .bind(&(Expr::c(1.0) / (scale_b.clone() * scale_b)))?;
                let slope_b = self.builder.bind(&term.slope)?;
                let slope_inv_var = self.builder.bind(&(slope_b.clone() * inv_var))?;
                w_terms.push(slope_b * slope_inv_var.clone());
                eta_obs_terms.push(slope_inv_var * (term.y - term.offset));
            }

            let w_g = sum_exprs(w_terms);
            let eta_obs_g = sum_exprs(eta_obs_terms);
            let one_plus_spread = self.builder.bind(&(Expr::c(1.0) + tau2.clone() * w_g))?;
            let mean_g = (mu_g + tau2 * eta_obs_g) / one_plus_spread.clone();
            let sd_g = tau_b / one_plus_spread.sqrt();
            out.push(mean_g);
            out.push(sd_g);
        }

        if let Some(old) = prev_idx {
            self.plate_indices.insert(elim.plate_dim, old);
        } else {
            self.plate_indices.remove(&elim.plate_dim);
        }
        Ok(out)
    }

    /// Collects active (unmasked) observation entries grouped by `g in 0..G` for a Pass 4
    /// 2D non-centered `BlockDiag(M)` elimination, hoisting `L_0` (`M × M`) once.
    #[allow(clippy::too_many_lines, clippy::type_complexity)]
    fn collect_nc_2d_groups(
        &mut self,
        elim: &BlockDiagNc2dElimination,
        data: &BoundData,
    ) -> Result<(usize, Vec<Vec<Expr>>, Vec<Vec<Nc2dObsEntry>>, Option<Expr>), String> {
        let m = self.dim_sizes[&elim.feature_dim];
        let g_count = self.dim_sizes[&elim.group_dim];
        for term in &elim.terms {
            if term.row_idx >= m {
                return Err(format!(
                    "2D non-centered term row_idx {} out of bounds for `{}` (size {m})",
                    term.row_idx, elim.feature_dim_name
                ));
            }
        }

        let (obs_plate, group_idx): (DimId, Vec<usize>) = match &elim.obs_index {
            ObsIndexSpec::DirectPlate => (elim.group_dim, (0..g_count).collect()),
            ObsIndexSpec::IndexedMap { obs_dim, .. } => {
                let obs_count = self.dim_sizes[obs_dim];
                let im_name = elim
                    .index_map_name
                    .as_deref()
                    .ok_or_else(|| "missing index map name".to_owned())?;
                let raw_idx = data
                    .ints
                    .get(im_name)
                    .ok_or_else(|| format!("missing index map data `{im_name}`"))?;
                if raw_idx.len() != obs_count {
                    return Err(format!(
                        "index map `{im_name}` len {} != {obs_count}",
                        raw_idx.len()
                    ));
                }
                let mut mapped = Vec::with_capacity(obs_count);
                for &g in raw_idx {
                    let gu = usize::try_from(g)
                        .ok()
                        .filter(|&v| v < g_count)
                        .ok_or_else(|| {
                            format!(
                                "IndexMap `{im_name}` entry {g} out of bounds for `{}` (size {g_count})",
                                elim.group_dim_name
                            )
                        })?;
                    mapped.push(gu);
                }
                (*obs_dim, mapped)
            }
        };
        let obs_count = group_idx.len();

        let y_raw: Vec<f64> = if let Some(rv) = data.reals.get(&elim.obs_var_name) {
            rv.clone()
        } else if let Some(iv) = data.ints.get(&elim.obs_var_name) {
            #[allow(clippy::cast_precision_loss)]
            iv.iter().map(|&v| v as f64).collect()
        } else {
            return Err(format!("missing observed data `{}`", elim.obs_var_name));
        };
        if y_raw.len() != obs_count {
            return Err(format!(
                "observed `{}` len {} != plate dim `{}` len {obs_count}",
                elim.obs_var_name,
                y_raw.len(),
                elim.obs_dim_name
            ));
        }

        let mut cov_cols: Vec<Option<&[f64]>> = Vec::with_capacity(elim.terms.len());
        for term in &elim.terms {
            let col = match &term.covariate_name {
                Some(name) => {
                    let vals = data
                        .reals
                        .get(name)
                        .ok_or_else(|| format!("missing covariate data `{name}`"))?;
                    if vals.len() != obs_count {
                        return Err(format!(
                            "covariate `{name}` len {} != {obs_count}",
                            vals.len()
                        ));
                    }
                    Some(vals.as_slice())
                }
                None => None,
            };
            cov_cols.push(col);
        }

        // Build `L_0` (`M × M`) once outside the observation/group loops.
        let mut l0 = vec![vec![Expr::c(0.0); m]; m];
        match elim.coupling {
            NonCentered2dCoupling::Uncorrelated => {
                for term in &elim.terms {
                    let sd_expr = match term.sd_expr {
                        Some(se) => {
                            let s = self.lower_expr(se)?.as_scalar()?.clone();
                            self.builder.bind(&s)?
                        }
                        None => Expr::c(1.0),
                    };
                    l0[term.row_idx][term.row_idx] = sd_expr;
                }
            }
            NonCentered2dCoupling::Correlated { sd_var, chol_var } => {
                let sd_vals = match sd_var {
                    Some(vid) => {
                        let t = self
                            .vars
                            .get(&vid)
                            .ok_or_else(|| format!("missing correlated sd var {vid:?}"))?;
                        if t.data.len() != m {
                            return Err(format!(
                                "correlated sd var len {} != feature_dim {m}",
                                t.data.len()
                            ));
                        }
                        Some(t.data.clone())
                    }
                    None => None,
                };
                let chol_vals = match chol_var {
                    Some(vid) => {
                        let t = self
                            .vars
                            .get(&vid)
                            .ok_or_else(|| format!("missing correlated chol var {vid:?}"))?;
                        if t.data.len() != m * m {
                            return Err(format!(
                                "correlated chol var len {} != feature_dim^2 {}",
                                t.data.len(),
                                m * m
                            ));
                        }
                        Some(t.data.clone())
                    }
                    None => None,
                };
                for r in 0..m {
                    for c in 0..m {
                        let entry = match (&sd_vals, &chol_vals) {
                            (Some(sd), Some(ch)) => {
                                let ch_rc = &ch[r * m + c];
                                if ch_rc.as_const() == Some(0.0) {
                                    Expr::c(0.0)
                                } else {
                                    self.builder.bind(&(sd[r].clone() * ch_rc.clone()))?
                                }
                            }
                            (Some(sd), None) => {
                                if r == c {
                                    sd[r].clone()
                                } else {
                                    Expr::c(0.0)
                                }
                            }
                            (None, Some(ch)) => ch[r * m + c].clone(),
                            (None, None) => Expr::c(0.0),
                        };
                        l0[r][c] = entry;
                    }
                }
            }
        }

        // Hoist `Xc @ b` row products in `base_offset` into a single `ConstMatMul`.
        if let Some(off) = elim.base_offset
            && !self.has_mi_nonfinite_data
        {
            self.cache_row_product(off, obs_plate)?;
        }

        // Hoist shared plate-invariant `obs_sd` once across all groups.
        let shared_sigma = if expr_uses_plate_index(&self.density.exprs, elim.obs_sd) {
            None
        } else {
            let s = self.lower_expr(elim.obs_sd)?.as_scalar()?.clone();
            if let Some(c) = s.as_const()
                && (c <= 0.0 || !c.is_finite())
            {
                return Err(format!(
                    "observation sd must be strictly positive and finite, got {c}"
                ));
            }
            Some(self.builder.bind(&s)?)
        };

        let mut per_group: Vec<Vec<Nc2dObsEntry>> = (0..g_count).map(|_| Vec::new()).collect();
        let prev_idx = self.plate_indices.get(&obs_plate).copied();
        for (i, &g) in group_idx.iter().enumerate() {
            self.plate_indices.insert(obs_plate, i);
            if let Some(mask_expr) = elim.missing_mask
                && self.eval_static_missing_indicator(mask_expr)?
            {
                continue;
            }
            let yi = y_raw[i];
            if !yi.is_finite() {
                return Err(format!(
                    "non-finite observed `{}` at index {i}: {yi}",
                    elim.obs_var_name
                ));
            }
            let mut x_row = vec![0.0_f64; m];
            for (term, col) in elim.terms.iter().zip(&cov_cols) {
                let c_val = match col {
                    Some(vals) => {
                        let v = vals[i];
                        if !v.is_finite() {
                            return Err(format!(
                                "non-finite covariate `{}` at unmasked index {i}: {v}",
                                term.covariate_name.as_deref().unwrap_or("?")
                            ));
                        }
                        v
                    }
                    None => 1.0,
                };
                x_row[term.row_idx] += if term.negate { -c_val } else { c_val };
            }
            let offset_expr = match elim.base_offset {
                Some(off) => self.lower_expr(off)?.as_scalar()?.clone(),
                None => Expr::c(0.0),
            };
            let scale_expr = if let Some(s) = &shared_sigma {
                s.clone()
            } else {
                let s = self.lower_expr(elim.obs_sd)?.as_scalar()?.clone();
                if let Some(c) = s.as_const()
                    && (c <= 0.0 || !c.is_finite())
                {
                    return Err(format!(
                        "observation sd must be strictly positive and finite, got {c}"
                    ));
                }
                s
            };
            if self.has_mi_nonfinite_data
                && (expr_contains_nonfinite_const(&offset_expr)
                    || expr_contains_nonfinite_const(&scale_expr))
            {
                return Err(format!(
                    "non-finite predictor/scale for `{}` at unmasked index {i}",
                    elim.obs_var_name
                ));
            }
            per_group[g].push(Nc2dObsEntry {
                y: yi,
                x: x_row,
                offset: offset_expr,
                scale: scale_expr,
            });
        }
        if let Some(old) = prev_idx {
            self.plate_indices.insert(obs_plate, old);
        } else {
            self.plate_indices.remove(&obs_plate);
        }
        Ok((m, l0, per_group, shared_sigma))
    }

    /// Computes lower-triangular Cholesky factor `C` (`C C^T = P`) of a symbolic `m × m`
    /// strictly SPD precision matrix `P >= I_m`, returning `chol[r][c]` for `c <= r`.
    fn lower_spd_chol_factor(&mut self, p: &[Vec<Expr>]) -> Result<Vec<Vec<Expr>>, String> {
        let m = p.len();
        let mut chol: Vec<Vec<Expr>> = (0..m).map(|r| vec![Expr::c(0.0); r + 1]).collect();
        for r in 0..m {
            for c in 0..r {
                let mut sum = p[r][c].clone();
                for k in 0..c {
                    sum = sum - chol[r][k].clone() * chol[c][k].clone();
                }
                chol[r][c] = self.builder.bind(&(sum / chol[c][c].clone()))?;
            }
            let mut diag_sq = p[r][r].clone();
            for ck in chol[r].iter().take(r) {
                diag_sq = diag_sq - ck.clone() * ck.clone();
            }
            chol[r][r] = self.builder.bind(&diag_sq.sqrt())?;
        }
        Ok(chol)
    }

    /// Computes whitened group system `(P_g, eta_g, Q_g, D_g)` for one non-empty group.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::type_complexity
    )]
    fn build_nc_2d_group_system(
        &mut self,
        m: usize,
        l0: &[Vec<Expr>],
        obs_list: &[Nc2dObsEntry],
        shared_sigma: Option<&Expr>,
    ) -> Result<(Vec<Vec<Expr>>, Vec<Expr>, Expr, Expr), String> {
        // 1. Assemble `A_g = sum w_i X_i X_i^T`, `b_g = sum w_i r_i X_i`, `Q_g`, `D_g`.
        let mut a_mat = vec![vec![Expr::c(0.0); m]; m];
        let mut b_terms: Vec<Vec<Expr>> =
            (0..m).map(|_| Vec::with_capacity(obs_list.len())).collect();
        let mut q_terms = Vec::with_capacity(obs_list.len());

        let d_g = if let Some(sig) = shared_sigma {
            let inv_sig2 = self
                .builder
                .bind(&(Expr::c(1.0) / (sig.clone() * sig.clone())))?;
            // Precompute pure-data `S_xx = sum X_i X_i^T` in f64 (O(1) IR ops per group!).
            let mut s_xx = vec![0.0_f64; m * m];
            for entry in obs_list {
                for r in 0..m {
                    for c in 0..=r {
                        s_xx[r * m + c] += entry.x[r] * entry.x[c];
                    }
                }
                let resid = self
                    .builder
                    .bind(&(Expr::c(entry.y) - entry.offset.clone()))?;
                q_terms.push(resid.clone() * resid.clone());
                for r in 0..m {
                    let xr = entry.x[r];
                    if xr != 0.0 {
                        b_terms[r].push(if (xr - 1.0) == 0.0 {
                            resid.clone()
                        } else if (xr + 1.0) == 0.0 {
                            -resid.clone()
                        } else {
                            Expr::c(xr) * resid.clone()
                        });
                    }
                }
            }
            for r in 0..m {
                for c in 0..=r {
                    let val = s_xx[r * m + c];
                    let e = if val == 0.0 {
                        Expr::c(0.0)
                    } else {
                        self.builder.bind(&(Expr::c(val) * inv_sig2.clone()))?
                    };
                    a_mat[r][c] = e.clone();
                    a_mat[c][r] = e;
                }
            }
            for terms in &mut b_terms {
                if !terms.is_empty() {
                    let s = sum_exprs(std::mem::take(terms));
                    terms.push(self.builder.bind(&(s * inv_sig2.clone()))?);
                }
            }
            let q_raw = sum_exprs(std::mem::take(&mut q_terms));
            q_terms.push(q_raw * inv_sig2);
            Expr::c(obs_list.len() as f64) * (sig.clone().ln() + Expr::c(HALF_LN_2PI))
        } else if obs_list.iter().all(|e| e.scale.as_const().is_some()) {
            // Pure-data per-observation scales `se[i]` (e.g. `b15.10`): precompute `A_g` and `D_g` in f64!
            let mut a_const = vec![0.0_f64; m * m];
            let mut d_const = 0.0_f64;
            for entry in obs_list {
                let se = entry.scale.as_const().expect("const scale");
                let w_i = 1.0 / (se * se);
                d_const += se.ln() + HALF_LN_2PI;
                for r in 0..m {
                    for c in 0..=r {
                        a_const[r * m + c] += w_i * entry.x[r] * entry.x[c];
                    }
                }
                let resid = self
                    .builder
                    .bind(&(Expr::c(entry.y) - entry.offset.clone()))?;
                q_terms.push(Expr::c(w_i) * resid.clone() * resid.clone());
                for r in 0..m {
                    let xr = entry.x[r];
                    if xr != 0.0 {
                        b_terms[r].push(Expr::c(w_i * xr) * resid.clone());
                    }
                }
            }
            for r in 0..m {
                for c in 0..=r {
                    let e = Expr::c(a_const[r * m + c]);
                    a_mat[r][c] = e.clone();
                    a_mat[c][r] = e;
                }
            }
            Expr::c(d_const)
        } else {
            let mut a_terms: Vec<Vec<Vec<Expr>>> = (0..m)
                .map(|r| {
                    (0..=r)
                        .map(|_| Vec::with_capacity(obs_list.len()))
                        .collect()
                })
                .collect();
            let mut d_terms = Vec::with_capacity(obs_list.len());
            for entry in obs_list {
                let scale_b = self.builder.bind(&entry.scale)?;
                let inv_var = self
                    .builder
                    .bind(&(Expr::c(1.0) / (scale_b.clone() * scale_b.clone())))?;
                let resid = self
                    .builder
                    .bind(&(Expr::c(entry.y) - entry.offset.clone()))?;
                let w_resid = self.builder.bind(&(inv_var.clone() * resid.clone()))?;
                q_terms.push(resid * w_resid.clone());
                d_terms.push(scale_b.ln() + Expr::c(HALF_LN_2PI));
                for r in 0..m {
                    let xr = entry.x[r];
                    if xr != 0.0 {
                        b_terms[r].push(Expr::c(xr) * w_resid.clone());
                        for c in 0..=r {
                            let xc = entry.x[c];
                            if xc != 0.0 {
                                a_terms[r][c].push(Expr::c(xr * xc) * inv_var.clone());
                            }
                        }
                    }
                }
            }
            for r in 0..m {
                for c in 0..=r {
                    let e = if a_terms[r][c].is_empty() {
                        Expr::c(0.0)
                    } else {
                        self.builder
                            .bind(&sum_exprs(std::mem::take(&mut a_terms[r][c])))?
                    };
                    a_mat[r][c] = e.clone();
                    a_mat[c][r] = e;
                }
            }
            sum_exprs(d_terms)
        };

        let mut b_vec = Vec::with_capacity(m);
        for terms in b_terms {
            if terms.is_empty() {
                b_vec.push(Expr::c(0.0));
            } else {
                b_vec.push(self.builder.bind(&sum_exprs(terms))?);
            }
        }
        let q_g = sum_exprs(q_terms);

        // 2. Compute `M_tmp = A_g @ L_0` (`m × m`), then `P_g = I_m + L_0^T @ M_tmp` and `eta_g = L_0^T @ b_g`.
        let mut al = vec![vec![Expr::c(0.0); m]; m];
        for r in 0..m {
            for c in 0..m {
                let mut acc = Vec::new();
                for k in 0..m {
                    if a_mat[r][k].as_const() != Some(0.0) && l0[k][c].as_const() != Some(0.0) {
                        acc.push(a_mat[r][k].clone() * l0[k][c].clone());
                    }
                }
                if !acc.is_empty() {
                    al[r][c] = self.builder.bind(&sum_exprs(acc))?;
                }
            }
        }
        let mut p_mat = vec![vec![Expr::c(0.0); m]; m];
        for r in 0..m {
            for c in 0..=r {
                let mut acc = Vec::new();
                if r == c {
                    acc.push(Expr::c(1.0));
                }
                for k in 0..m {
                    if l0[k][r].as_const() != Some(0.0) && al[k][c].as_const() != Some(0.0) {
                        acc.push(l0[k][r].clone() * al[k][c].clone());
                    }
                }
                let e = if acc.is_empty() {
                    Expr::c(0.0)
                } else {
                    self.builder.bind(&sum_exprs(acc))?
                };
                p_mat[r][c] = e.clone();
                p_mat[c][r] = e;
            }
        }
        let mut eta = Vec::with_capacity(m);
        for r in 0..m {
            let mut acc = Vec::new();
            for (l0_k, b_k) in l0.iter().zip(&b_vec) {
                if l0_k[r].as_const() != Some(0.0) && b_k.as_const() != Some(0.0) {
                    acc.push(l0_k[r].clone() * b_k.clone());
                }
            }
            eta.push(if acc.is_empty() {
                Expr::c(0.0)
            } else {
                self.builder.bind(&sum_exprs(acc))?
            });
        }

        Ok((p_mat, eta, q_g, d_g))
    }

    /// Lowers the exact marginalized log-density for a Pass 4 2D non-centered `BlockDiag(M)`
    /// elimination into `self.builder`.
    pub(super) fn lower_nc_2d_marginal(
        &mut self,
        elim: &BlockDiagNc2dElimination,
        data: &BoundData,
    ) -> Result<(), String> {
        let (m, l0, per_group, shared_sigma) = self.collect_nc_2d_groups(elim, data)?;
        for obs_list in &per_group {
            if obs_list.is_empty() {
                // Empty group (or all observations masked, e.g. `prior_only = 1`):
                // standard-normal prior integrates identically to 1 (logp = 0.0).
                continue;
            }
            let (p_mat, eta, q_g, d_g) =
                self.build_nc_2d_group_system(m, &l0, obs_list, shared_sigma.as_ref())?;
            if m == 1 {
                let spread = self.builder.bind(&(p_mat[0][0].clone() - Expr::c(1.0)))?;
                let logp_g = Expr::c(0.5)
                    * (eta[0].clone() * eta[0].clone() / p_mat[0][0].clone()
                        - spread.apply(UnOp::Ln1p)
                        - q_g)
                    - d_g;
                self.builder.add_log_density(&logp_g)?;
            } else {
                let chol = self.lower_spd_chol_factor(&p_mat)?;
                let mut v: Vec<Expr> = Vec::with_capacity(m);
                let mut ln_det_terms = Vec::with_capacity(m);
                let mut quad_terms = Vec::with_capacity(m);
                for r in 0..m {
                    ln_det_terms.push(chol[r][r].clone().ln());
                    let mut rhs = eta[r].clone();
                    for c in 0..r {
                        rhs = rhs - chol[r][c].clone() * v[c].clone();
                    }
                    let vr = self.builder.bind(&(rhs / chol[r][r].clone()))?;
                    quad_terms.push(vr.clone() * vr.clone());
                    v.push(vr);
                }
                let quad_form = sum_exprs(quad_terms);
                let ln_det_p = Expr::c(2.0) * sum_exprs(ln_det_terms);
                let logp_g = Expr::c(0.5) * (quad_form - ln_det_p - q_g) - d_g;
                self.builder.add_log_density(&logp_g)?;
            }
        }
        Ok(())
    }

    /// Lowers exact conditional Gaussian posterior parameters `(mean_g[0..M], chol_lower_g)`
    /// for each group `g in 0..G` into `self.builder` for [`Nc2dReconEvaluator`].
    pub(super) fn lower_nc_2d_moments(
        &mut self,
        elim: &BlockDiagNc2dElimination,
        data: &BoundData,
    ) -> Result<Vec<Expr>, String> {
        let (m, l0, per_group, shared_sigma) = self.collect_nc_2d_groups(elim, data)?;
        let tri_len = m * (m + 1) / 2;
        let mut out = Vec::with_capacity(per_group.len() * (m + tri_len));
        for obs_list in &per_group {
            if obs_list.is_empty() {
                for _ in 0..m {
                    out.push(Expr::c(0.0));
                }
                for r in 0..m {
                    for c in 0..=r {
                        out.push(Expr::c(if r == c { 1.0 } else { 0.0 }));
                    }
                }
                continue;
            }
            let (p_mat, eta, _q_g, _d_g) =
                self.build_nc_2d_group_system(m, &l0, obs_list, shared_sigma.as_ref())?;
            let chol = self.lower_spd_chol_factor(&p_mat)?;
            let mut v: Vec<Expr> = Vec::with_capacity(m);
            for r in 0..m {
                let mut rhs = eta[r].clone();
                for c in 0..r {
                    rhs = rhs - chol[r][c].clone() * v[c].clone();
                }
                v.push(self.builder.bind(&(rhs / chol[r][r].clone()))?);
            }
            let mut mu_z = vec![Expr::c(0.0); m];
            for r in (0..m).rev() {
                let mut rhs = v[r].clone();
                for c in (r + 1)..m {
                    rhs = rhs - chol[c][r].clone() * mu_z[c].clone();
                }
                mu_z[r] = self.builder.bind(&(rhs / chol[r][r].clone()))?;
            }
            out.extend(mu_z);
            for row in chol {
                out.extend(row);
            }
        }
        Ok(out)
    }

    /// Computes exact data-load sufficient statistics and validates all observation counts,
    /// exposures, and `IndexMap` bounds for a Pass 4 non-Gaussian conjugate elimination.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    pub(super) fn bind_conjugate_stats(
        &mut self,
        elim: &NonGaussianConjugateElimination,
        data: &BoundData,
    ) -> Result<BoundConjugateStats, String> {
        let group_count = match elim.plate_dim {
            None => 1,
            Some(pdim) => self.dim_sizes[&pdim],
        };
        let event_len = match elim.event_dim {
            None => 1,
            Some(kdim) => self.dim_sizes[&kdim],
        };
        let pair = match elim.family {
            ConjugateFamily::BetaBinomial => numenomics_cert::ConjugatePair::BetaBinomial,
            ConjugateFamily::GammaPoisson => numenomics_cert::ConjugatePair::GammaPoisson,
            ConjugateFamily::DirichletMultinomial => {
                numenomics_cert::ConjugatePair::DirichletMultinomial
            }
        };
        let latent_dim = group_count.saturating_mul(event_len);
        let dim_gate = crate::conjugate::check_conjugate_collapse_production_gate(
            &numenomics_cert::ConjugateCollapseInput {
                pair,
                group_count,
                latent_dim,
                has_factor_modifiers: false,
                isolated_fiber: true,
                hyperparams_positive: true,
                obs_in_domain: true,
                support_bounds_ref_latent: false,
            },
        );
        if !dim_gate.admitted {
            return Err(format!(
                "conjugate elimination `{}` ({pair:?}) requires group_count >= 1 and valid latent_dim (got group_count={group_count}, event_len={event_len})",
                elim.eliminated_name
            ));
        }

        let mut stats = BoundConjugateStats {
            group_count,
            event_len,
            sum_y: vec![0.0_f64; group_count * event_len],
            sum_aux: vec![0.0_f64; group_count],
            sum_n: vec![0.0_f64; group_count],
            log_const: vec![0.0_f64; group_count],
            outside_support: false,
        };
        let mut obs_in_domain = true;
        let mut obs_domain_err: Option<String> = None;

        for obs in &elim.obs_factors {
            let obs_plate = match obs.access {
                ConjugateObsAccess::Shared { obs_dim } => obs_dim,
                ConjugateObsAccess::DirectPlate => elim.plate_dim,
                ConjugateObsAccess::IndexedMap { obs_dim, .. }
                | ConjugateObsAccess::UnitDesignCol { obs_dim, .. } => Some(obs_dim),
            };
            let obs_count = match obs_plate {
                None => 1,
                Some(od) => self.dim_sizes[&od],
            };
            if let ConjugateObsAccess::UnitDesignCol {
                design_var,
                transposed,
                ..
            } = obs.access
            {
                if group_count != 1 {
                    return Err(format!(
                        "conjugate UnitDesignCol `{}` requires plate_dim size 1, got {group_count}",
                        elim.eliminated_name
                    ));
                }
                let expected_shape = if transposed {
                    [1usize, obs_count]
                } else {
                    [obs_count, 1usize]
                };
                let design_tensor = self.vars.get(&design_var).ok_or_else(|| {
                    format!(
                        "conjugate UnitDesignCol missing lowered design matrix `{design_var:?}`"
                    )
                })?;
                if design_tensor.shape.as_slice() != expected_shape
                    || design_tensor.data.len() != obs_count
                    || !design_tensor.data.iter().all(|e| {
                        e.as_const()
                            .is_some_and(|v| v.is_finite() && v.to_bits() == 1.0_f64.to_bits())
                    })
                {
                    return Err(format!(
                        "conjugate UnitDesignCol `{}` requires constant 1.0 column of length {obs_count}",
                        elim.eliminated_name
                    ));
                }
            }

            let y_raw: Vec<f64> = if let Some(iv) = data.ints.get(&obs.obs_var_name) {
                iv.iter().map(|&v| v as f64).collect()
            } else if let Some(rv) = data.reals.get(&obs.obs_var_name) {
                rv.clone()
            } else {
                return Err(format!("missing observed data `{}`", obs.obs_var_name));
            };
            let expected_y_len = obs_count * event_len;
            if y_raw.len() != expected_y_len {
                return Err(format!(
                    "observed `{}` len {} != expected {expected_y_len}",
                    obs.obs_var_name,
                    y_raw.len()
                ));
            }

            let idx_map: Option<Vec<usize>> = if let ConjugateObsAccess::IndexedMap { .. } =
                obs.access
            {
                let idx_name = obs
                    .index_map_name
                    .as_deref()
                    .ok_or_else(|| "missing conjugate index map name".to_owned())?;
                let raw_idx = data
                    .ints
                    .get(idx_name)
                    .ok_or_else(|| format!("missing index map `{idx_name}`"))?;
                if raw_idx.len() != obs_count {
                    return Err(format!(
                        "index map `{idx_name}` len {} != obs len {obs_count}",
                        raw_idx.len()
                    ));
                }
                let mut out_idx = Vec::with_capacity(obs_count);
                for (i, &g) in raw_idx.iter().enumerate() {
                    if g < 0 {
                        return Err(format!(
                            "index map `{idx_name}[{i}]` = {g} is negative (out of bounds for 0..{group_count})"
                        ));
                    }
                    let gu = usize::try_from(g)
                        .map_err(|_| format!("index map `{idx_name}[{i}]` = {g} out of bounds"))?;
                    if gu >= group_count {
                        return Err(format!(
                            "index map `{idx_name}[{i}]` = {gu} >= group count {group_count}"
                        ));
                    }
                    out_idx.push(gu);
                }
                Some(out_idx)
            } else {
                None
            };

            let prev_idx = obs_plate.and_then(|od| self.plate_indices.get(&od).copied());
            for i in 0..obs_count {
                if let Some(od) = obs_plate {
                    self.plate_indices.insert(od, i);
                }
                // Evaluate `| mi(mask)` FIRST and skip missing observations before reading
                // `y_raw[i]` or auxiliary data (100% NaN-safe; matches RefInterpreter semantics).
                if let Some(mask_expr) = obs.missing_mask
                    && self.eval_static_missing_indicator(mask_expr)?
                {
                    continue;
                }
                let g = match &obs.access {
                    ConjugateObsAccess::Shared { .. }
                    | ConjugateObsAccess::UnitDesignCol { .. } => 0,
                    ConjugateObsAccess::DirectPlate => i,
                    ConjugateObsAccess::IndexedMap { .. } => idx_map.as_ref().unwrap()[i],
                };
                match elim.family {
                    ConjugateFamily::BetaBinomial => {
                        let yv = y_raw[i];
                        let n_expr = obs
                            .aux_expr
                            .ok_or_else(|| "Beta-Binomial missing trial count n".to_owned())?;
                        let nv = self
                            .lower_expr(n_expr)?
                            .as_scalar()?
                            .as_const()
                            .ok_or_else(|| {
                                "Beta-Binomial trial count n must be constant/data".to_owned()
                            })?;
                        if !yv.is_finite() || yv < 0.0 || yv.fract() != 0.0 {
                            obs_in_domain = false;
                            obs_domain_err.get_or_insert_with(|| {
                                format!(
                                    "Beta-Binomial count `{}[{i}]` must be a non-negative integer, got {yv}",
                                    obs.obs_var_name
                                )
                            });
                            continue;
                        }
                        if !nv.is_finite() || nv < 0.0 || nv.fract() != 0.0 {
                            obs_in_domain = false;
                            obs_domain_err.get_or_insert_with(|| {
                                format!(
                                    "Beta-Binomial trial count n must be a non-negative integer, got {nv}"
                                )
                            });
                            continue;
                        }
                        if yv > nv {
                            obs_in_domain = false;
                            obs_domain_err.get_or_insert_with(|| {
                                format!(
                                    "Beta-Binomial count `{}[{i}]` = {yv} exceeds trials {nv}",
                                    obs.obs_var_name
                                )
                            });
                            continue;
                        }
                        let y_int = if yv == 0.0 { 0.0 } else { yv };
                        let n_int = if nv == 0.0 { 0.0 } else { nv };
                        let f_int = n_int - y_int;
                        stats.sum_y[g] += y_int;
                        stats.sum_aux[g] += f_int;
                        stats.sum_n[g] += n_int;
                        stats.log_const[g] +=
                            lgamma(n_int + 1.0) - lgamma(y_int + 1.0) - lgamma(f_int + 1.0);
                    }
                    ConjugateFamily::GammaPoisson => {
                        let yv = y_raw[i];
                        if !yv.is_finite() || yv < 0.0 || yv.fract() != 0.0 {
                            obs_in_domain = false;
                            obs_domain_err.get_or_insert_with(|| {
                                format!(
                                    "Gamma-Poisson count `{}[{i}]` must be a non-negative integer, got {yv}",
                                    obs.obs_var_name
                                )
                            });
                            continue;
                        }
                        let ev = if let Some(exp_expr) = obs.aux_expr {
                            let e_val = self
                                .lower_expr(exp_expr)?
                                .as_scalar()?
                                .as_const()
                                .ok_or_else(|| {
                                    "Gamma-Poisson exposure must be constant/data".to_owned()
                                })?;
                            if !e_val.is_finite() {
                                obs_in_domain = false;
                                obs_domain_err.get_or_insert_with(|| {
                                    format!("Gamma-Poisson exposure must be finite, got {e_val}")
                                });
                                continue;
                            }
                            e_val
                        } else {
                            1.0
                        };
                        let y_int = if yv == 0.0 { 0.0 } else { yv };
                        // Match `numenomics-ref` & `CompiledDensity` `DistFamily::Poisson` semantics:
                        // `rate = e_i * lam` must be strictly positive (`e_i <= 0.0 => OutsideSupport`).
                        if ev <= 0.0 {
                            stats.outside_support = true;
                        } else {
                            stats.sum_y[g] += y_int;
                            stats.sum_aux[g] += ev;
                            stats.sum_n[g] += 1.0;
                            let y_ln_e = if y_int > 0.0 { y_int * ev.ln() } else { 0.0 };
                            stats.log_const[g] += y_ln_e - lgamma(y_int + 1.0);
                        }
                    }
                    ConjugateFamily::DirichletMultinomial => {
                        let base = i * event_len;
                        let mut n_i = 0.0_f64;
                        let mut sum_lgamma_yk = 0.0_f64;
                        let mut row_valid = true;
                        for k in 0..event_len {
                            let yv = y_raw[base + k];
                            if !yv.is_finite() || yv < 0.0 || yv.fract() != 0.0 {
                                obs_in_domain = false;
                                row_valid = false;
                                obs_domain_err.get_or_insert_with(|| {
                                    format!(
                                        "Dirichlet-Multinomial count `{}[{i}, {k}]` must be a non-negative integer, got {yv}",
                                        obs.obs_var_name
                                    )
                                });
                                break;
                            }
                            let y_int = if yv == 0.0 { 0.0 } else { yv };
                            n_i += y_int;
                            sum_lgamma_yk += lgamma(y_int + 1.0);
                            stats.sum_y[g * event_len + k] += y_int;
                        }
                        if row_valid {
                            stats.sum_n[g] += n_i;
                            stats.log_const[g] += lgamma(n_i + 1.0) - sum_lgamma_yk;
                        }
                    }
                }
            }
            if let Some(od) = obs_plate {
                if let Some(old) = prev_idx {
                    self.plate_indices.insert(od, old);
                } else {
                    self.plate_indices.remove(&od);
                }
            }
        }

        let obs_gate = crate::conjugate::check_conjugate_collapse_production_gate(
            &numenomics_cert::ConjugateCollapseInput {
                pair,
                group_count,
                latent_dim,
                has_factor_modifiers: false,
                isolated_fiber: true,
                hyperparams_positive: true,
                obs_in_domain,
                support_bounds_ref_latent: false,
            },
        );
        if !obs_gate.admitted {
            return Err(obs_domain_err.unwrap_or_else(|| {
                format!(
                    "conjugate elimination `{}` ({pair:?}) rejected out-of-domain observations",
                    elim.eliminated_name
                )
            }));
        }

        Ok(stats)
    }

    /// Cancellation-free log rising factorial `ln Gamma(a + k) - ln Gamma(a)` for positive `a`
    /// and an exact non-negative bind-time integer `k`.
    ///
    /// - `k == 0`: exact `0.0` (zero ops, zero derivative).
    /// - `1 <= k <= 64`: exact direct sum `sum_{j=0}^{k-1} ln(a + j)` (exact in both value and
    ///   reverse-mode AD derivative `sum_{j=0}^{k-1} 1/(a + j)` with zero cancellation even on
    ///   concentrated priors like `a = 1e16`).
    /// - `k > 64`: uses a 6-term normalized Faulhaber power-series expansion in `t = k / a` when
    ///   `a > 1000 * k` (full IEEE-754 precision in value and derivative, error `< 1e-18`), and
    ///   `lgamma(a + k) - lgamma(a)` otherwise (`a <= 1000 * k`, where cancellation is bounded).
    pub(super) fn lower_log_rising_factorial(&mut self, a: &Expr, k: f64) -> Result<Expr, String> {
        if k == 0.0 {
            return Ok(Expr::c(0.0));
        }
        if k <= 64.0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let ku = k as usize;
            let mut terms = Vec::with_capacity(ku);
            for j in 0..ku {
                #[allow(clippy::cast_precision_loss)]
                let term = if j == 0 {
                    a.clone().ln()
                } else {
                    (a.clone() + Expr::c(j as f64)).ln()
                };
                terms.push(term);
            }
            return Ok(sum_exprs(terms));
        }
        // For `k > 64` and `a > 1000 * k`, `t = k / a < 1e-3`, so:
        // `sum_{j=0}^{k-1} ln(a + j) = k * (ln(a) + sum_{m=1}^{6} (-1)^{m-1} * (c_m / m) * t^m)`
        // where `c_m = (1 / k^{m+1}) * sum_{j=0}^{k-1} j^m` are exact normalized Faulhaber coeffs.
        let r = 1.0 / k;
        let omr = 1.0 - r;
        let tmr = 2.0 - r;
        let c1 = 0.5 * omr;
        let c2 = omr * tmr / 6.0;
        let c3 = 0.25 * omr * omr;
        let c4 = omr * tmr * (3.0 - 3.0 * r - r * r) / 30.0;
        let c5 = omr * omr * (2.0 - 2.0 * r - r * r) / 12.0;
        let c6 = omr * tmr * (3.0 * omr * omr - 3.0 * r * r * omr + r * r * r * r) / 42.0;

        let t = self.builder.bind(&(Expr::c(k) / a.clone()))?;
        let poly = Expr::c(c1)
            + t.clone()
                * (Expr::c(-c2 / 2.0)
                    + t.clone()
                        * (Expr::c(c3 / 3.0)
                            + t.clone()
                                * (Expr::c(-c4 / 4.0)
                                    + t.clone()
                                        * (Expr::c(c5 / 5.0) + t.clone() * Expr::c(-c6 / 6.0)))));
        let asym = Expr::c(k) * (a.clone().ln() + t * poly);
        let direct_lgamma =
            (a.clone() + Expr::c(k)).apply(UnOp::Lgamma) - a.clone().apply(UnOp::Lgamma);
        self.cond_or(
            BranchCmp::Gt,
            a.clone(),
            Expr::c(1e3 * k),
            asym,
            direct_lgamma,
        )
    }

    /// Lowers the exact marginalized log-PMF for a Pass 4 non-Gaussian conjugate elimination
    /// (`NumenomicsPPL.V010StructuralPasses` Section 1, exact `ExactNorm` normalization).
    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_conjugate_marginal(
        &mut self,
        elim: &NonGaussianConjugateElimination,
        stats: &BoundConjugateStats,
    ) -> Result<(), String> {
        if stats.outside_support {
            self.always_outside_support = true;
            return Ok(());
        }
        let prev_idx = elim
            .plate_dim
            .and_then(|pd| self.plate_indices.get(&pd).copied());

        match elim.family {
            ConjugateFamily::BetaBinomial => {
                let p2 = elim
                    .prior_param2
                    .ok_or_else(|| "Beta-Binomial missing beta hyperparameter".to_owned())?;
                for g in 0..stats.group_count {
                    if let Some(pd) = elim.plate_dim {
                        self.plate_indices.insert(pd, g);
                    }
                    let a_raw = self.lower_expr(elim.prior_param1)?.as_scalar()?.clone();
                    let b_raw = self.lower_expr(p2)?.as_scalar()?.clone();
                    let a = self.builder.bind(&a_raw)?;
                    let b = self.builder.bind(&b_raw)?;
                    let mut witnesses = WitnessAccum::default();
                    witnesses.push(self.witness_pos_finite(&a)?);
                    witnesses.push(self.witness_pos_finite(&b)?);
                    let sy = stats.sum_y[g];
                    let sf = stats.sum_aux[g];
                    let sn = stats.sum_n[g];
                    let raw_lp = if sn == 0.0 {
                        Expr::c(stats.log_const[g])
                    } else {
                        let ab = self.builder.bind(&(a.clone() + b.clone()))?;
                        let num_a = self.lower_log_rising_factorial(&a, sy)?;
                        let num_b = self.lower_log_rising_factorial(&b, sf)?;
                        let den_ab = self.lower_log_rising_factorial(&ab, sn)?;
                        Expr::c(stats.log_const[g]) + num_a + num_b - den_ab
                    };
                    let lp = witnesses.apply(raw_lp);
                    self.builder.add_log_density(&lp)?;
                }
            }
            ConjugateFamily::GammaPoisson => {
                let p2 = elim
                    .prior_param2
                    .ok_or_else(|| "Gamma-Poisson missing rate hyperparameter".to_owned())?;
                for g in 0..stats.group_count {
                    if let Some(pd) = elim.plate_dim {
                        self.plate_indices.insert(pd, g);
                    }
                    let a_raw = self.lower_expr(elim.prior_param1)?.as_scalar()?.clone();
                    let b_raw = self.lower_expr(p2)?.as_scalar()?.clone();
                    let a = self.builder.bind(&a_raw)?;
                    let b = self.builder.bind(&b_raw)?;
                    let mut witnesses = WitnessAccum::default();
                    witnesses.push(self.witness_pos_finite(&a)?);
                    witnesses.push(self.witness_pos_finite(&b)?);
                    let sy = stats.sum_y[g];
                    let se = stats.sum_aux[g];
                    let raw_lp = if sy == 0.0 && se == 0.0 {
                        Expr::c(stats.log_const[g])
                    } else {
                        let rf = self.lower_log_rising_factorial(&a, sy)?;
                        let rate_term = if se == 0.0 {
                            Expr::c(0.0)
                        } else {
                            let se_expr = Expr::c(se);
                            let b_plus_e = self.builder.bind(&(b.clone() + se_expr.clone()))?;
                            let log_b_plus_e = self.builder.bind(&b_plus_e.ln())?;
                            let s_term = if sy == 0.0 {
                                Expr::c(0.0)
                            } else {
                                -(Expr::c(sy) * log_b_plus_e.clone())
                            };
                            // Cancellation-free `a * ln(b) - a * ln(b + E)`:
                            // - `E <= b`: `-a * ln1p(E / b)` (exact value & AD even at `a=b=1e16`).
                            // - `E > b`: `a * (ln(b) - ln(b + E))` (overflow-free, gap >= ln 2).
                            let small_e =
                                -(a.clone() * (se_expr.clone() / b.clone()).apply(UnOp::Ln1p));
                            let large_e = a.clone() * (b.clone().ln() - log_b_plus_e);
                            let alpha_rate =
                                self.cond_or(BranchCmp::Le, se_expr, b.clone(), small_e, large_e)?;
                            alpha_rate + s_term
                        };
                        Expr::c(stats.log_const[g]) + rf + rate_term
                    };
                    let lp = witnesses.apply(raw_lp);
                    self.builder.add_log_density(&lp)?;
                }
            }
            ConjugateFamily::DirichletMultinomial => {
                let k_len = stats.event_len;
                for g in 0..stats.group_count {
                    if let Some(pd) = elim.plate_dim {
                        self.plate_indices.insert(pd, g);
                    }
                    let alpha_t = self.lower_expr(elim.prior_param1)?;
                    if alpha_t.data.len() != k_len {
                        return Err(format!(
                            "Dirichlet-Multinomial `{}` alpha len {} != event_len {k_len}",
                            elim.eliminated_name,
                            alpha_t.data.len()
                        ));
                    }
                    let mut witnesses = WitnessAccum::default();
                    let mut bound_a = Vec::with_capacity(k_len);
                    for a_raw in &alpha_t.data {
                        let a = self.builder.bind(a_raw)?;
                        witnesses.push(self.witness_pos_finite(&a)?);
                        bound_a.push(a);
                    }
                    let sn = stats.sum_n[g];
                    let raw_lp = if sn == 0.0 {
                        Expr::c(stats.log_const[g])
                    } else {
                        let sum_a = self.builder.bind(&sum_exprs(bound_a.clone()))?;
                        let mut terms = Vec::with_capacity(k_len + 2);
                        terms.push(Expr::c(stats.log_const[g]));
                        terms.push(-self.lower_log_rising_factorial(&sum_a, sn)?);
                        for (k, a_k) in bound_a.into_iter().enumerate() {
                            let sy_k = stats.sum_y[g * k_len + k];
                            if sy_k != 0.0 {
                                terms.push(self.lower_log_rising_factorial(&a_k, sy_k)?);
                            }
                        }
                        sum_exprs(terms)
                    };
                    let lp = witnesses.apply(raw_lp);
                    self.builder.add_log_density(&lp)?;
                }
            }
        }

        if let Some(pd) = elim.plate_dim {
            if let Some(old) = prev_idx {
                self.plate_indices.insert(pd, old);
            } else {
                self.plate_indices.remove(&pd);
            }
        }
        Ok(())
    }

    /// Lowers exact posterior conditional parameters for [`ConjugateReconEvaluator`]:
    /// - `BetaBinomial`: `[α_g + S_{y,g}, β_g + S_{f,g}]` per group `g`
    /// - `GammaPoisson`: `[α_g + S_{y,g}, β_g + E_g]` per group `g`
    /// - `DirichletMultinomial`: `[α_{g,0} + S_{g,0}, ..., α_{g,K-1} + S_{g,K-1}]` per group `g`
    pub(super) fn lower_conjugate_recon_params(
        &mut self,
        elim: &NonGaussianConjugateElimination,
        stats: &BoundConjugateStats,
    ) -> Result<Vec<Expr>, String> {
        let prev_idx = elim
            .plate_dim
            .and_then(|pd| self.plate_indices.get(&pd).copied());
        let mut out = Vec::new();
        match elim.family {
            ConjugateFamily::BetaBinomial | ConjugateFamily::GammaPoisson => {
                let p2 = elim
                    .prior_param2
                    .ok_or_else(|| "missing second conjugate prior param".to_owned())?;
                out.reserve(stats.group_count * 2);
                for g in 0..stats.group_count {
                    if let Some(pd) = elim.plate_dim {
                        self.plate_indices.insert(pd, g);
                    }
                    let a = self.lower_expr(elim.prior_param1)?.as_scalar()?.clone();
                    let b = self.lower_expr(p2)?.as_scalar()?.clone();
                    out.push(a + Expr::c(stats.sum_y[g]));
                    out.push(b + Expr::c(stats.sum_aux[g]));
                }
            }
            ConjugateFamily::DirichletMultinomial => {
                let k_len = stats.event_len;
                out.reserve(stats.group_count * k_len);
                for g in 0..stats.group_count {
                    if let Some(pd) = elim.plate_dim {
                        self.plate_indices.insert(pd, g);
                    }
                    let alpha_t = self.lower_expr(elim.prior_param1)?;
                    if alpha_t.data.len() != k_len {
                        return Err(format!(
                            "Dirichlet-Multinomial `{}` alpha len {} != event_len {k_len}",
                            elim.eliminated_name,
                            alpha_t.data.len()
                        ));
                    }
                    for (k, a_k) in alpha_t.data.into_iter().enumerate() {
                        out.push(a_k + Expr::c(stats.sum_y[g * k_len + k]));
                    }
                }
            }
        }
        if let Some(pd) = elim.plate_dim {
            if let Some(old) = prev_idx {
                self.plate_indices.insert(pd, old);
            } else {
                self.plate_indices.remove(&pd);
            }
        }
        Ok(out)
    }
}
