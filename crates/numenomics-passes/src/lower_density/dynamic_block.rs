use super::LowerCtx;
use super::tensor::{expr_uses_plate, sum_exprs};
use crate::dynamic_block::{DynamicBlockElimination, extract_sole_obs_group_index_var};
use crate::runtime::BoundData;
use numenomics_cert::DynamicBlockTermAccess;
use numenomics_core::special::HALF_LN_2PI;
use numenomics_ir::ProgramScratch;
use numenomics_ir::density_builder::{CompiledVectorMap, packed_lower_idx};
use numenomics_ir::graph::{Expr, UnOp};
use numenomics_ir::sparse_gaussian::{SparseGaussianPlan, SparseGaussianWorkspace};
use numenomics_model::DimId;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// One bound dynamic sparse Gaussian block inside [`DynamicBlockReconEvaluator`].
#[derive(Debug, Clone)]
pub(crate) struct DynamicBlockReconBlock {
    /// Cached AMD-ordered symbolic simplicial Cholesky plan.
    pub(crate) plan: Arc<SparseGaussianPlan>,
    /// Forward permutation `orig = perm_fwd[perm]`.
    pub(crate) perm_fwd: Vec<usize>,
    /// Offset of `q_lower[0..plan.a_nnz()]` inside `map`'s output vector.
    pub(crate) q_offset: usize,
    /// Offset of `b[0..plan.dim()]` inside `map`'s output vector.
    pub(crate) b_offset: usize,
    /// Optional `(mu_offset, tau_offset)` inside `map`'s output vector when conditional draws
    /// are sampled in whitened coordinates `z | y, θ` and mapped via
    /// `x[orig] = mu[orig] + tau[orig] * z[orig]` (zero division by `tau^2`, exact even when
    /// `tau = 1e-200`).
    pub(crate) whitened_affine: Option<(usize, usize)>,
    /// Eliminated variables in original unpermuted coordinate order: `(name, orig_offset, len)`.
    pub(crate) vars: Vec<(String, usize, usize)>,
}

/// Compiled pure-Rust evaluator for Pass 4 dynamic sparse Gaussian conditional sampling
/// (`theta -> [(q_lower, b) for each dynamic block]`, followed by exact triangular solve
/// `L^T x = L^T m + z`, `z ~ N(0, I)`).
#[derive(Debug, Clone)]
pub(crate) struct DynamicBlockReconEvaluator {
    pub(crate) blocks: Vec<DynamicBlockReconBlock>,
    pub(crate) map: CompiledVectorMap,
}

impl DynamicBlockReconEvaluator {
    pub(crate) fn eval_flat_with_scratch(
        &self,
        theta: &[f64],
        flat_out: &mut [f64],
        scratch: &mut ProgramScratch,
    ) -> Result<(), String> {
        if theta.len() != self.map.dim() {
            return Err(format!(
                "dynamic_block_recon input len {} != expected {}",
                theta.len(),
                self.map.dim()
            ));
        }
        self.map.eval_with_scratch(theta, flat_out, scratch);
        Ok(())
    }

    pub(crate) fn sample_block_into(
        &self,
        block_idx: usize,
        flat_params: &[f64],
        z_std_normal: &[f64],
        ws: &mut SparseGaussianWorkspace,
        x_perm_buf: &mut [f64],
        x_orig_out: &mut [f64],
    ) -> Result<(), String> {
        let blk = self
            .blocks
            .get(block_idx)
            .ok_or_else(|| format!("dynamic block {block_idx} out of range"))?;
        let dim = blk.plan.dim();
        let a_nnz = blk.plan.a_nnz();
        let q_lower = &flat_params[blk.q_offset..blk.q_offset + a_nnz];
        let linear_b = &flat_params[blk.b_offset..blk.b_offset + dim];
        if blk
            .plan
            .sample_conditional(q_lower, linear_b, &z_std_normal[..dim], ws, x_perm_buf)
            .is_none()
        {
            return Err(format!(
                "dynamic block {block_idx} conditional Cholesky/solve failed (non-SPD or non-finite)"
            ));
        }
        for (p, &orig_idx) in blk.perm_fwd.iter().enumerate() {
            x_orig_out[orig_idx] = x_perm_buf[p];
        }
        if let Some((mu_off, tau_off)) = blk.whitened_affine {
            let mu_slice = &flat_params[mu_off..mu_off + dim];
            let tau_slice = &flat_params[tau_off..tau_off + dim];
            for k in 0..dim {
                let mu_k = mu_slice[k];
                let tau_k = tau_slice[k];
                if !mu_k.is_finite() || !tau_k.is_finite() || tau_k <= 0.0 {
                    return Err(format!(
                        "dynamic block {block_idx} invalid whitened affine params at coord {k}: mu={mu_k}, tau={tau_k}"
                    ));
                }
                x_orig_out[k] = mu_k + tau_k * x_orig_out[k];
            }
        }
        Ok(())
    }
}

impl LowerCtx<'_> {
    /// Lowers the dynamic sparse Gaussian precision `q_lower(θ)`, linear term `b(θ)`, and
    /// base scalar `base(θ)` for `elim` into `self.builder` using the precomputed AMD-ordered
    /// [`SparseGaussianPlan`].
    #[allow(clippy::too_many_lines)]
    pub(super) fn lower_dynamic_block_system(
        &mut self,
        elim: &DynamicBlockElimination,
        data: &BoundData,
        bound: &BoundDynamicBlockPlan,
    ) -> Result<(Vec<Expr>, Vec<Expr>, Expr), String> {
        let dim = bound.plan.dim();
        let a_nnz = bound.plan.a_nnz();
        let mut q_terms: Vec<Vec<Expr>> = (0..a_nnz).map(|_| Vec::new()).collect();
        let mut b_terms: Vec<Vec<Expr>> = (0..dim).map(|_| Vec::new()).collect();
        let mut base_terms: Vec<Expr> = Vec::new();

        // 1. Gaussian priors `P(θ)`, `b_prior(θ)`, `base_prior(θ)` for every eliminated var.
        for (v_idx, ev) in elim.vars.iter().enumerate() {
            let &(_, v_off, v_len) = &bound.vars[v_idx];
            if ev.is_non_centered {
                for k in 0..v_len {
                    let p = bound.perm_inv[v_off + k];
                    let diag_slot = bound
                        .plan
                        .find_a_slot(p, p)
                        .ok_or_else(|| format!("missing diagonal slot ({p}, {p})"))?;
                    q_terms[diag_slot].push(Expr::c(1.0));
                }
                #[allow(clippy::cast_precision_loss)]
                base_terms.push(Expr::c(-(v_len as f64) * HALF_LN_2PI));
            } else if let Some(mp) = &ev.markov_prior {
                if v_len == 0 {
                    continue;
                }
                let prev_idx = self.plate_indices.get(&ev.plate_dim).copied();
                // t = 0: `x[0] ~ normal(init_mean, init_sd)`
                self.plate_indices.insert(ev.plate_dim, 0);
                let mu0 = self.lower_expr(mp.init_mean)?.as_scalar()?.clone();
                let sd0_expr = mp.init_sd.unwrap_or(ev.prior_sd);
                let sd0 = self.lower_expr(sd0_expr)?.as_scalar()?.clone();
                let sd0_b = self.builder.bind(&sd0)?;
                let w0 = self
                    .builder
                    .bind(&(Expr::c(1.0) / (sd0_b.clone() * sd0_b.clone())))?;
                let p0 = bound.perm_inv[v_off];
                let d0_slot = bound
                    .plan
                    .find_a_slot(p0, p0)
                    .ok_or_else(|| format!("missing diagonal slot ({p0}, {p0})"))?;
                q_terms[d0_slot].push(w0.clone());
                if mu0.as_const() == Some(0.0) {
                    base_terms.push(Expr::c(-HALF_LN_2PI) - sd0_b.ln());
                } else {
                    let mu0_b = self.builder.bind(&mu0)?;
                    b_terms[p0].push(mu0_b.clone() * w0.clone());
                    base_terms.push(
                        Expr::c(-HALF_LN_2PI)
                            - sd0_b.ln()
                            - Expr::c(0.5) * mu0_b.clone() * mu0_b * w0,
                    );
                }

                // t = 1..v_len: `x[t] ~ normal(drift(t) + (±phi(t)) * x[t - 1], prior_sd(t))`
                for t in 1..v_len {
                    self.plate_indices.insert(ev.plate_dim, t);
                    let sd_t = self.lower_expr(ev.prior_sd)?.as_scalar()?.clone();
                    let step_sd_b = self.builder.bind(&sd_t)?;
                    let w_t = self
                        .builder
                        .bind(&(Expr::c(1.0) / (step_sd_b.clone() * step_sd_b.clone())))?;
                    let phi_raw = match mp.step_coef {
                        Some(coef_expr) => self.lower_expr(coef_expr)?.as_scalar()?.clone(),
                        None => Expr::c(1.0),
                    };
                    let phi_expr = if mp.negate_coef { -phi_raw } else { phi_raw };
                    let is_unit_phi = phi_expr.as_const() == Some(1.0);
                    let is_neg_unit_phi = phi_expr.as_const() == Some(-1.0);
                    let p_cur = bound.perm_inv[v_off + t];
                    let p_prev = bound.perm_inv[v_off + t - 1];
                    let d_cur = bound
                        .plan
                        .find_a_slot(p_cur, p_cur)
                        .ok_or_else(|| format!("missing diagonal slot ({p_cur}, {p_cur})"))?;
                    let d_prev = bound
                        .plan
                        .find_a_slot(p_prev, p_prev)
                        .ok_or_else(|| format!("missing diagonal slot ({p_prev}, {p_prev})"))?;
                    let (hi, lo) = if p_cur > p_prev {
                        (p_cur, p_prev)
                    } else {
                        (p_prev, p_cur)
                    };
                    let off_slot = bound
                        .plan
                        .find_a_slot(hi, lo)
                        .ok_or_else(|| format!("missing Markov off-diag slot ({hi}, {lo})"))?;

                    q_terms[d_cur].push(w_t.clone());
                    let phi_bound = if is_unit_phi {
                        q_terms[d_prev].push(w_t.clone());
                        q_terms[off_slot].push(-w_t.clone());
                        None
                    } else if is_neg_unit_phi {
                        q_terms[d_prev].push(w_t.clone());
                        q_terms[off_slot].push(w_t.clone());
                        None
                    } else {
                        let phi_b = self.builder.bind(&phi_expr)?;
                        let w_phi = self.builder.bind(&(w_t.clone() * phi_b.clone()))?;
                        q_terms[d_prev].push(w_phi.clone() * phi_b.clone());
                        q_terms[off_slot].push(-w_phi);
                        Some(phi_b)
                    };

                    if let Some(drift_expr) = mp.step_drift {
                        let d_t = self.lower_expr(drift_expr)?.as_scalar()?.clone();
                        if d_t.as_const() == Some(0.0) {
                            base_terms.push(Expr::c(-HALF_LN_2PI) - step_sd_b.ln());
                        } else {
                            let d_b = self.builder.bind(&d_t)?;
                            let w_d = self.builder.bind(&(w_t.clone() * d_b.clone()))?;
                            b_terms[p_cur].push(w_d.clone());
                            if is_unit_phi {
                                b_terms[p_prev].push(-w_d.clone());
                            } else if is_neg_unit_phi {
                                b_terms[p_prev].push(w_d.clone());
                            } else if let Some(ref phi_b) = phi_bound {
                                b_terms[p_prev].push(-(w_d.clone() * phi_b.clone()));
                            }
                            base_terms.push(
                                Expr::c(-HALF_LN_2PI) - step_sd_b.ln() - Expr::c(0.5) * w_d * d_b,
                            );
                        }
                    } else {
                        base_terms.push(Expr::c(-HALF_LN_2PI) - step_sd_b.ln());
                    }
                }
                if let Some(old) = prev_idx {
                    self.plate_indices.insert(ev.plate_dim, old);
                } else {
                    self.plate_indices.remove(&ev.plate_dim);
                }
            } else {
                let prev_idx = self.plate_indices.get(&ev.plate_dim).copied();
                for k in 0..v_len {
                    self.plate_indices.insert(ev.plate_dim, k);
                    let mu_k = self.lower_expr(ev.prior_mean)?.as_scalar()?.clone();
                    let tau_k = self.lower_expr(ev.prior_sd)?.as_scalar()?.clone();
                    let tau_b = self.builder.bind(&tau_k)?;
                    let inv_var = self
                        .builder
                        .bind(&(Expr::c(1.0) / (tau_b.clone() * tau_b.clone())))?;
                    let p = bound.perm_inv[v_off + k];
                    let diag_slot = bound
                        .plan
                        .find_a_slot(p, p)
                        .ok_or_else(|| format!("missing diagonal slot ({p}, {p})"))?;
                    q_terms[diag_slot].push(inv_var.clone());
                    if mu_k.as_const() == Some(0.0) {
                        base_terms.push(Expr::c(-HALF_LN_2PI) - tau_b.ln());
                    } else {
                        let mu_b = self.builder.bind(&mu_k)?;
                        b_terms[p].push(mu_b.clone() * inv_var.clone());
                        base_terms.push(
                            Expr::c(-HALF_LN_2PI)
                                - tau_b.ln()
                                - Expr::c(0.5) * mu_b.clone() * mu_b * inv_var,
                        );
                    }
                }
                if let Some(old) = prev_idx {
                    self.plate_indices.insert(ev.plate_dim, old);
                } else {
                    self.plate_indices.remove(&ev.plate_dim);
                }
            }
        }

        // 2. Dynamic Gaussian observations: `Q += ∑_i w_i a_i a_i^T`, `b += ∑_i w_i r_i a_i`.
        for (obs_idx, obs) in elim.obs_factors.iter().enumerate() {
            let obs_count = self.dim_sizes[&obs.obs_dim];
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
            // Evaluate static `| mi(mask)` BEFORE inspecting `y_raw[i]` (100% NaN-safe).
            let observed_indices: Vec<usize> = if let Some(mask_expr) = obs.missing_mask {
                let prev_idx = self.plate_indices.get(&obs.obs_dim).copied();
                let mut kept = Vec::with_capacity(obs_count);
                for i in 0..obs_count {
                    self.plate_indices.insert(obs.obs_dim, i);
                    if !self.eval_static_missing_indicator(mask_expr)? {
                        kept.push(i);
                    }
                }
                if let Some(old) = prev_idx {
                    self.plate_indices.insert(obs.obs_dim, old);
                } else {
                    self.plate_indices.remove(&obs.obs_dim);
                }
                kept
            } else {
                (0..obs_count).collect()
            };
            for &i in &observed_indices {
                let yi = y_raw[i];
                if !yi.is_finite() {
                    return Err(format!(
                        "non-finite observed `{}` at index {i}: {yi}",
                        obs.obs_var_name
                    ));
                }
            }
            if observed_indices.is_empty() {
                continue;
            }

            // Pre-lower any plate-free `per_coord_scale` vectors for `MatVecDot` terms.
            let mut per_coord_vecs: Vec<Option<Vec<Expr>>> = Vec::with_capacity(obs.terms.len());
            for term in &obs.terms {
                if let DynamicBlockTermAccess::MatVecDot {
                    per_coord_scale: Some(pcs_expr),
                    ..
                } = term.access
                {
                    let tensor = self.lower_expr(pcs_expr)?;
                    let &(_, _, v_len) = &bound.vars[term.var_idx];
                    let vec = if tensor.data.len() == 1 {
                        let s = self.builder.bind(&tensor.data[0])?;
                        vec![s; v_len]
                    } else if tensor.data.len() == v_len {
                        let mut bound_v = Vec::with_capacity(v_len);
                        for e in &tensor.data {
                            bound_v.push(self.builder.bind(e)?);
                        }
                        bound_v
                    } else {
                        return Err(format!(
                            "per_coord_scale len {} != expected {v_len}",
                            tensor.data.len()
                        ));
                    };
                    per_coord_vecs.push(Some(vec));
                } else {
                    per_coord_vecs.push(None);
                }
            }

            let obs_bound = &bound.obs_data[obs_idx];
            // Fast O(a_nnz) hoisted sufficient-statistics path: when `obs_sd`, `offset`, and
            // every `term.scale` are invariant across `obs_dim` and each observation term targets
            // a distinct eliminated variable, hoist `G = A_data^T A_data`, `A_data^T y`,
            // `A_data^T 1`, `sum(y)`, `sum(y^2)` in pure `f64` once at bind time so IR size is
            // strictly `O(a_nnz)` (completely independent of `N`).
            let terms_disjoint_vars = {
                let mut seen = BTreeSet::new();
                obs.terms.iter().all(|t| seen.insert(t.var_idx))
            };
            let hoistable = terms_disjoint_vars
                && !expr_uses_plate(self.density, obs.obs_sd, obs.obs_dim, 0)
                && obs
                    .offset
                    .is_none_or(|off| !expr_uses_plate(self.density, off, obs.obs_dim, 0))
                && obs.terms.iter().all(|t| {
                    t.scale
                        .is_none_or(|s| !expr_uses_plate(self.density, s, obs.obs_dim, 0))
                });

            if hoistable {
                let sigma_expr = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
                let sigma_b = self.builder.bind(&sigma_expr)?;
                let w = self
                    .builder
                    .bind(&(Expr::c(1.0) / (sigma_b.clone() * sigma_b.clone())))?;
                let offset_b = match obs.offset {
                    Some(off) => {
                        let e = self.lower_expr(off)?.as_scalar()?.clone();
                        Some(self.builder.bind(&e)?)
                    }
                    None => None,
                };

                #[allow(clippy::cast_precision_loss)]
                let n_f64 = observed_indices.len() as f64;
                let y_bar = observed_indices.iter().map(|&i| y_raw[i]).sum::<f64>() / n_f64;
                let sum_y_c: f64 = observed_indices.iter().map(|&i| y_raw[i] - y_bar).sum();
                let ss_y: f64 = observed_indices
                    .iter()
                    .map(|&i| {
                        let d = y_raw[i] - y_bar;
                        d * d
                    })
                    .sum();
                let delta_bar = match &offset_b {
                    None => Expr::c(y_bar),
                    Some(off) => self.builder.bind(&(Expr::c(y_bar) - off.clone()))?,
                };
                let resid_sq = Expr::c(ss_y)
                    + Expr::c(2.0 * sum_y_c) * delta_bar.clone()
                    + Expr::c(n_f64) * delta_bar.clone() * delta_bar.clone();
                base_terms.push(
                    Expr::c(-n_f64 * HALF_LN_2PI)
                        - Expr::c(n_f64) * sigma_b.ln()
                        - Expr::c(0.5) * w.clone() * resid_sq,
                );

                // Per-coordinate dynamic scale `coord_scale[p]` (bound once per coordinate).
                let mut coord_scale: Vec<Option<Expr>> = vec![None; dim];
                for (t_idx, term) in obs.terms.iter().enumerate() {
                    let &(_, v_off, v_len) = &bound.vars[term.var_idx];
                    let is_unit_outer = term.scale.is_none() && !term.negate;
                    let outer_scale = if is_unit_outer {
                        Expr::c(1.0)
                    } else {
                        let raw_scale = match term.scale {
                            Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                            None => Expr::c(1.0),
                        };
                        if term.negate {
                            self.builder.bind(&(-raw_scale))?
                        } else {
                            self.builder.bind(&raw_scale)?
                        }
                    };
                    let pcs = per_coord_vecs[t_idx].as_deref();
                    for k in 0..v_len {
                        let p = bound.perm_inv[v_off + k];
                        let sc = match pcs {
                            Some(pv) if is_unit_outer => pv[k].clone(),
                            Some(pv) => {
                                self.builder.bind(&(outer_scale.clone() * pv[k].clone()))?
                            }
                            None => outer_scale.clone(),
                        };
                        coord_scale[p] = Some(sc);
                    }
                }

                // Accumulate centered pure-f64 sufficient statistics over `observed_indices`:
                // `stat_cyc[p] = sum_i c_{i,p} * (y_i - y_bar)` avoids catastrophic cancellation
                // for arbitrary large shifts `y + 1e8`.
                let mut stat_c = vec![0.0_f64; dim];
                let mut stat_cyc = vec![0.0_f64; dim];
                let mut stat_g = vec![0.0_f64; a_nnz];
                let is_dense_a = a_nnz == dim * (dim + 1) / 2;
                let a_col_ptr = bound.plan.a_col_ptr();
                let mut row_f64: Vec<(usize, f64)> = Vec::new();
                for &i in &observed_indices {
                    let yi_c = y_raw[i] - y_bar;
                    row_f64.clear();
                    for (t_idx, term) in obs.terms.iter().enumerate() {
                        let &(_, v_off, v_len) = &bound.vars[term.var_idx];
                        match &obs_bound.term_data[t_idx] {
                            BoundDynamicTermData::DirectPlate => {
                                row_f64.push((bound.perm_inv[v_off + i], 1.0));
                            }
                            BoundDynamicTermData::IndexedMap(idx_vec) => {
                                row_f64.push((bound.perm_inv[v_off + idx_vec[i]], 1.0));
                            }
                            BoundDynamicTermData::MatVecDot(x_row_major) => {
                                let row_start = i * v_len;
                                for k in 0..v_len {
                                    let x_ik = x_row_major[row_start + k];
                                    if x_ik != 0.0 {
                                        row_f64.push((bound.perm_inv[v_off + k], x_ik));
                                    }
                                }
                            }
                        }
                    }
                    row_f64.sort_unstable_by_key(|&(p, _)| p);
                    for (idx_a, &(pa, ca)) in row_f64.iter().enumerate() {
                        stat_c[pa] += ca;
                        stat_cyc[pa] += ca * yi_c;
                        let diag_slot = if is_dense_a {
                            a_col_ptr[pa]
                        } else {
                            bound
                                .plan
                                .find_a_slot(pa, pa)
                                .ok_or_else(|| format!("missing diagonal slot ({pa}, {pa})"))?
                        };
                        stat_g[diag_slot] += ca * ca;
                        for &(pb, cb) in &row_f64[(idx_a + 1)..] {
                            let slot = if is_dense_a {
                                a_col_ptr[pa] + (pb - pa)
                            } else {
                                bound
                                    .plan
                                    .find_a_slot(pb, pa)
                                    .ok_or_else(|| format!("missing lower slot ({pb}, {pa})"))?
                            };
                            stat_g[slot] += ca * cb;
                        }
                    }
                }

                // Emit O(dim) linear terms and O(a_nnz) precision terms.
                for p in 0..dim {
                    if stat_c[p] == 0.0 && stat_cyc[p] == 0.0 {
                        continue;
                    }
                    let Some(ref sc) = coord_scale[p] else {
                        continue;
                    };
                    let rhs = Expr::c(stat_cyc[p]) + delta_bar.clone() * Expr::c(stat_c[p]);
                    if sc.as_const() == Some(1.0) {
                        b_terms[p].push(w.clone() * rhs);
                    } else {
                        b_terms[p].push(w.clone() * sc.clone() * rhs);
                    }
                }
                for col in 0..dim {
                    let Some(ref sc_c) = coord_scale[col] else {
                        continue;
                    };
                    let w_sc_c = if sc_c.as_const() == Some(1.0) {
                        w.clone()
                    } else {
                        self.builder.bind(&(w.clone() * sc_c.clone()))?
                    };
                    for slot in bound.plan.a_col_ptr()[col]..bound.plan.a_col_ptr()[col + 1] {
                        let g_val = stat_g[slot];
                        if g_val == 0.0 {
                            continue;
                        }
                        let row = bound.plan.a_row_idx()[slot];
                        let Some(ref sc_r) = coord_scale[row] else {
                            continue;
                        };
                        if sc_r.as_const() == Some(1.0) {
                            q_terms[slot].push(w_sc_c.clone() * Expr::c(g_val));
                        } else {
                            q_terms[slot].push(w_sc_c.clone() * sc_r.clone() * Expr::c(g_val));
                        }
                    }
                }
                continue;
            }

            // Group-hoisted O(G + a_nnz) fast path for group-level heteroscedastic models (e.g.
            // `gdsem_heteroscedastic` with `obs_sd = exp(eta_s[g1[i]])` at large `N = 2000`):
            // when `obs_sd` depends on `obs_dim` exclusively through a single `Index(G)[obs_dim]`
            // data map and `offset`/`term.scale` are `obs_dim`-invariant, aggregate centered
            // sufficient statistics per group `g in 0..G` so IR size is strictly independent of `N`.
            let group_hoist_var = if terms_disjoint_vars
                && obs
                    .offset
                    .is_none_or(|off| !expr_uses_plate(self.density, off, obs.obs_dim, 0))
                && obs.terms.iter().all(|t| {
                    t.scale
                        .is_none_or(|s| !expr_uses_plate(self.density, s, obs.obs_dim, 0))
                }) {
                extract_sole_obs_group_index_var(self.density, obs.obs_sd, obs.obs_dim)
            } else {
                None
            };

            if let Some((sd_group_var, sd_group_dim)) = group_hoist_var
                && let Some(g_count) = self.dim_sizes.get(&sd_group_dim).copied()
                && let Some(im_name) = self
                    .density
                    .data_vars
                    .iter()
                    .find(|v| v.id == sd_group_var)
                    .map(|v| v.name.as_str())
                && let Some(raw_g) = data.ints.get(im_name)
                && raw_g.len() == obs_count
            {
                let mut obs_by_group: Vec<Vec<usize>> = (0..g_count).map(|_| Vec::new()).collect();
                let mut valid_groups = true;
                for &i in &observed_indices {
                    let gv = raw_g[i];
                    if let Some(gu) = usize::try_from(gv).ok().filter(|&v| v < g_count) {
                        obs_by_group[gu].push(i);
                    } else {
                        valid_groups = false;
                        break;
                    }
                }
                if valid_groups {
                    let offset_b = match obs.offset {
                        Some(off) => {
                            let e = self.lower_expr(off)?.as_scalar()?.clone();
                            Some(self.builder.bind(&e)?)
                        }
                        None => None,
                    };
                    let mut coord_scale: Vec<Option<Expr>> = vec![None; dim];
                    for (t_idx, term) in obs.terms.iter().enumerate() {
                        let &(_, v_off, v_len) = &bound.vars[term.var_idx];
                        let raw_scale = match term.scale {
                            Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                            None => Expr::c(1.0),
                        };
                        let outer_scale = if term.negate {
                            self.builder.bind(&(-raw_scale))?
                        } else {
                            self.builder.bind(&raw_scale)?
                        };
                        let pcs = per_coord_vecs[t_idx].as_deref();
                        for k in 0..v_len {
                            let p = bound.perm_inv[v_off + k];
                            let sc = match pcs {
                                Some(pv) => {
                                    self.builder.bind(&(outer_scale.clone() * pv[k].clone()))?
                                }
                                None => outer_scale.clone(),
                            };
                            coord_scale[p] = Some(sc);
                        }
                    }

                    let prev_idx = self.plate_indices.get(&obs.obs_dim).copied();
                    let mut row_f64: Vec<(usize, f64)> = Vec::new();
                    for group_obs in &obs_by_group {
                        if group_obs.is_empty() {
                            continue;
                        }
                        let rep_i = group_obs[0];
                        self.plate_indices.insert(obs.obs_dim, rep_i);
                        let sigma_g = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
                        let sigma_b = self.builder.bind(&sigma_g)?;
                        let w_g = self
                            .builder
                            .bind(&(Expr::c(1.0) / (sigma_b.clone() * sigma_b.clone())))?;

                        #[allow(clippy::cast_precision_loss)]
                        let ng_f64 = group_obs.len() as f64;
                        let y_bar_g = group_obs.iter().map(|&i| y_raw[i]).sum::<f64>() / ng_f64;
                        let sum_y_c_g: f64 = group_obs.iter().map(|&i| y_raw[i] - y_bar_g).sum();
                        let ss_y_g: f64 = group_obs
                            .iter()
                            .map(|&i| {
                                let d = y_raw[i] - y_bar_g;
                                d * d
                            })
                            .sum();
                        let delta_bar_g = match &offset_b {
                            None => Expr::c(y_bar_g),
                            Some(off) => self.builder.bind(&(Expr::c(y_bar_g) - off.clone()))?,
                        };
                        let resid_sq_g = Expr::c(ss_y_g)
                            + Expr::c(2.0 * sum_y_c_g) * delta_bar_g.clone()
                            + Expr::c(ng_f64) * delta_bar_g.clone() * delta_bar_g.clone();
                        base_terms.push(
                            Expr::c(-ng_f64 * HALF_LN_2PI)
                                - Expr::c(ng_f64) * sigma_b.ln()
                                - Expr::c(0.5) * w_g.clone() * resid_sq_g,
                        );

                        let mut g_c: BTreeMap<usize, f64> = BTreeMap::new();
                        let mut g_cyc: BTreeMap<usize, f64> = BTreeMap::new();
                        let mut g_slots: BTreeMap<usize, f64> = BTreeMap::new();
                        for &i in group_obs {
                            let yi_c = y_raw[i] - y_bar_g;
                            row_f64.clear();
                            for (t_idx, term) in obs.terms.iter().enumerate() {
                                let &(_, v_off, v_len) = &bound.vars[term.var_idx];
                                match &obs_bound.term_data[t_idx] {
                                    BoundDynamicTermData::DirectPlate => {
                                        row_f64.push((bound.perm_inv[v_off + i], 1.0));
                                    }
                                    BoundDynamicTermData::IndexedMap(idx_vec) => {
                                        row_f64.push((bound.perm_inv[v_off + idx_vec[i]], 1.0));
                                    }
                                    BoundDynamicTermData::MatVecDot(x_row_major) => {
                                        let row_start = i * v_len;
                                        for k in 0..v_len {
                                            let x_ik = x_row_major[row_start + k];
                                            if x_ik != 0.0 {
                                                row_f64.push((bound.perm_inv[v_off + k], x_ik));
                                            }
                                        }
                                    }
                                }
                            }
                            row_f64.sort_unstable_by_key(|&(p, _)| p);
                            for (idx_a, &(pa, ca)) in row_f64.iter().enumerate() {
                                *g_c.entry(pa).or_insert(0.0) += ca;
                                *g_cyc.entry(pa).or_insert(0.0) += ca * yi_c;
                                let diag_slot = bound
                                    .plan
                                    .find_a_slot(pa, pa)
                                    .ok_or_else(|| format!("missing diagonal slot ({pa}, {pa})"))?;
                                *g_slots.entry(diag_slot).or_insert(0.0) += ca * ca;
                                for &(pb, cb) in &row_f64[(idx_a + 1)..] {
                                    let slot = bound.plan.find_a_slot(pb, pa).ok_or_else(|| {
                                        format!("missing lower slot ({pb}, {pa})")
                                    })?;
                                    *g_slots.entry(slot).or_insert(0.0) += ca * cb;
                                }
                            }
                        }
                        for (&p, &sc_val) in &g_c {
                            let cyc_val = g_cyc.get(&p).copied().unwrap_or(0.0);
                            if sc_val == 0.0 && cyc_val == 0.0 {
                                continue;
                            }
                            let Some(ref sc) = coord_scale[p] else {
                                continue;
                            };
                            let rhs = Expr::c(cyc_val) + delta_bar_g.clone() * Expr::c(sc_val);
                            b_terms[p].push(w_g.clone() * sc.clone() * rhs);
                        }
                        for (&slot, &g_val) in &g_slots {
                            if g_val == 0.0 {
                                continue;
                            }
                            let row = bound.plan.a_row_idx()[slot];
                            let col = match bound.plan.a_col_ptr().binary_search(&slot) {
                                Ok(c) => c,
                                Err(next_c) => next_c - 1,
                            };
                            let (Some(sc_r), Some(sc_c)) = (&coord_scale[row], &coord_scale[col])
                            else {
                                continue;
                            };
                            q_terms[slot]
                                .push(w_g.clone() * sc_r.clone() * sc_c.clone() * Expr::c(g_val));
                        }
                    }
                    if let Some(old) = prev_idx {
                        self.plate_indices.insert(obs.obs_dim, old);
                    } else {
                        self.plate_indices.remove(&obs.obs_dim);
                    }
                    continue;
                }
            }

            let prev_idx = self.plate_indices.get(&obs.obs_dim).copied();
            for &i in &observed_indices {
                let yi = y_raw[i];
                self.plate_indices.insert(obs.obs_dim, i);
                let sigma_i = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
                let sigma_b = self.builder.bind(&sigma_i)?;
                let w_i = self
                    .builder
                    .bind(&(Expr::c(1.0) / (sigma_b.clone() * sigma_b.clone())))?;
                let offset_i = match obs.offset {
                    Some(off) => self.lower_expr(off)?.as_scalar()?.clone(),
                    None => Expr::c(0.0),
                };
                let r_i = self.builder.bind(&(Expr::c(yi) - offset_i))?;
                base_terms.push(
                    Expr::c(-HALF_LN_2PI)
                        - sigma_b.ln()
                        - Expr::c(0.5) * w_i.clone() * r_i.clone() * r_i.clone(),
                );

                // Assemble sparse row `a_i` in permuted coordinates (merging any duplicate cols).
                let mut row_map: BTreeMap<usize, Vec<Expr>> = BTreeMap::new();
                for (t_idx, term) in obs.terms.iter().enumerate() {
                    let &(_, v_off, v_len) = &bound.vars[term.var_idx];
                    let raw_scale = match term.scale {
                        Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                        None => Expr::c(1.0),
                    };
                    let outer_scale = if term.negate {
                        self.builder.bind(&(-raw_scale))?
                    } else {
                        self.builder.bind(&raw_scale)?
                    };

                    match &obs_bound.term_data[t_idx] {
                        BoundDynamicTermData::DirectPlate => {
                            let p = bound.perm_inv[v_off + i];
                            row_map.entry(p).or_default().push(outer_scale);
                        }
                        BoundDynamicTermData::IndexedMap(idx_vec) => {
                            let p = bound.perm_inv[v_off + idx_vec[i]];
                            row_map.entry(p).or_default().push(outer_scale);
                        }
                        BoundDynamicTermData::MatVecDot(x_row_major) => {
                            let row_start = i * v_len;
                            let pcs = per_coord_vecs[t_idx].as_deref();
                            for k in 0..v_len {
                                let x_ik = x_row_major[row_start + k];
                                if x_ik == 0.0 {
                                    continue;
                                }
                                let mut coeff = Expr::c(x_ik) * outer_scale.clone();
                                if let Some(pcs_v) = pcs {
                                    coeff = coeff * pcs_v[k].clone();
                                }
                                let coeff_b = self.builder.bind(&coeff)?;
                                let p = bound.perm_inv[v_off + k];
                                row_map.entry(p).or_default().push(coeff_b);
                            }
                        }
                    }
                }

                let mut row_entries: Vec<(usize, Expr)> = Vec::with_capacity(row_map.len());
                for (p, parts) in row_map {
                    let merged = if parts.len() == 1 {
                        parts.into_iter().next().unwrap()
                    } else {
                        self.builder.bind(&sum_exprs(parts))?
                    };
                    row_entries.push((p, merged));
                }

                let w_r = self.builder.bind(&(w_i.clone() * r_i))?;
                for (idx_a, &(pa, ref ca)) in row_entries.iter().enumerate() {
                    b_terms[pa].push(w_r.clone() * ca.clone());
                    let w_ca = self.builder.bind(&(w_i.clone() * ca.clone()))?;
                    let diag_slot = bound
                        .plan
                        .find_a_slot(pa, pa)
                        .ok_or_else(|| format!("missing diagonal slot ({pa}, {pa})"))?;
                    q_terms[diag_slot].push(w_ca.clone() * ca.clone());
                    for &(pb, ref cb) in &row_entries[(idx_a + 1)..] {
                        // Since `row_entries` comes from a `BTreeMap`, `pb > pa`.
                        let slot = bound
                            .plan
                            .find_a_slot(pb, pa)
                            .ok_or_else(|| format!("missing lower slot ({pb}, {pa})"))?;
                        q_terms[slot].push(w_ca.clone() * cb.clone());
                    }
                }
            }

            if let Some(old) = prev_idx {
                self.plate_indices.insert(obs.obs_dim, old);
            } else {
                self.plate_indices.remove(&obs.obs_dim);
            }
        }

        let q_lower: Vec<Expr> = q_terms.into_iter().map(sum_exprs).collect();
        let linear_b: Vec<Expr> = b_terms.into_iter().map(sum_exprs).collect();
        let base = sum_exprs(base_terms);
        Ok((q_lower, linear_b, base))
    }

    /// Exact Woodbury dual marginal log-density for a single non-Markov `MatVecDot` block with
    /// `0 < N < P`:
    ///
    /// `y | θ ~ N(c + X (s ⊙ μ), Σ(θ))`,  `Σ(θ) = σ² I_N + X diag((s ⊙ τ)²) X^T`,
    ///
    /// evaluated in `O(N² P + N³)` using `ConstMatMul` + blocked `faer` `Cholesky(N)` + `SolveLower(N)`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_lower_dynamic_block_woodbury_marginal(
        &mut self,
        elim: &DynamicBlockElimination,
        data: &BoundData,
        bound: &BoundDynamicBlockPlan,
    ) -> Result<bool, String> {
        if elim.vars.len() != 1 || elim.obs_factors.len() != 1 {
            return Ok(false);
        }
        let ev = &elim.vars[0];
        let obs = &elim.obs_factors[0];
        if ev.markov_prior.is_some()
            || obs.missing_mask.is_some()
            || obs.terms.len() != 1
            || expr_uses_plate(self.density, obs.obs_sd, obs.obs_dim, 0)
            || obs
                .offset
                .is_some_and(|off| expr_uses_plate(self.density, off, obs.obs_dim, 0))
            || obs.terms[0]
                .scale
                .is_some_and(|s| expr_uses_plate(self.density, s, obs.obs_dim, 0))
        {
            return Ok(false);
        }
        let term = &obs.terms[0];
        let DynamicBlockTermAccess::MatVecDot {
            per_coord_scale, ..
        } = term.access
        else {
            return Ok(false);
        };
        let obs_count = self.dim_sizes[&obs.obs_dim];
        let &(_, _, v_len) = &bound.vars[0];
        if obs_count == 0 || obs_count >= v_len {
            return Ok(false);
        }
        let BoundDynamicTermData::MatVecDot(ref x_row_major) = bound.obs_data[0].term_data[0]
        else {
            return Ok(false);
        };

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
        for (i, &yi) in y_raw.iter().enumerate() {
            if !yi.is_finite() {
                return Err(format!(
                    "non-finite observed `{}` at index {i}: {yi}",
                    obs.obs_var_name
                ));
            }
        }

        // Lower `sigma^2`, optional `offset`, and per-coordinate scale `s[j]`.
        let sigma_expr = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
        let sigma_b = self.builder.bind(&sigma_expr)?;
        let mut scale_guards = vec![sigma_b.clone().apply(UnOp::AssertPosFinite)];
        let sigma2 = self.builder.bind(&(sigma_b.clone() * sigma_b))?;
        let offset_b = match obs.offset {
            Some(off) => {
                let e = self.lower_expr(off)?.as_scalar()?.clone();
                Some(self.builder.bind(&e)?)
            }
            None => None,
        };
        let is_unit_outer = term.scale.is_none() && !term.negate;
        let outer_scale = if is_unit_outer {
            Expr::c(1.0)
        } else {
            let raw_scale = match term.scale {
                Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                None => Expr::c(1.0),
            };
            if term.negate {
                self.builder.bind(&(-raw_scale))?
            } else {
                self.builder.bind(&raw_scale)?
            }
        };
        let pcs_vec: Option<Vec<Expr>> = if let Some(pcs_expr) = per_coord_scale {
            let tensor = self.lower_expr(pcs_expr)?;
            if tensor.data.len() == 1 {
                let s = self.builder.bind(&tensor.data[0])?;
                Some(vec![s; v_len])
            } else if tensor.data.len() == v_len {
                let mut bound_v = Vec::with_capacity(v_len);
                for e in &tensor.data {
                    bound_v.push(self.builder.bind(e)?);
                }
                Some(bound_v)
            } else {
                return Err(format!(
                    "per_coord_scale len {} != expected {v_len}",
                    tensor.data.len()
                ));
            }
        } else {
            None
        };

        let mut scales = Vec::with_capacity(v_len);
        for k in 0..v_len {
            let sc = match pcs_vec.as_deref() {
                Some(pv) if is_unit_outer => pv[k].clone(),
                Some(pv) => self.builder.bind(&(outer_scale.clone() * pv[k].clone()))?,
                None => outer_scale.clone(),
            };
            scales.push(sc);
        }

        // Prior moments `(mu_j, tau_j)` -> effective variance `v_j = (s_j * tau_j)^2` and
        // shifted mean `s_j * mu_j`.
        let mut var_diag = Vec::with_capacity(v_len);
        let mut scaled_mu = Vec::with_capacity(v_len);
        let mut has_nonzero_mu = false;
        if ev.is_non_centered {
            for sc in &scales {
                var_diag.push(self.builder.bind(&(sc.clone() * sc.clone()))?);
            }
        } else {
            let prev_idx = self.plate_indices.get(&ev.plate_dim).copied();
            for (k, sc) in scales.iter().enumerate() {
                self.plate_indices.insert(ev.plate_dim, k);
                let mu_k = self.lower_expr(ev.prior_mean)?.as_scalar()?.clone();
                let tau_k = self.lower_expr(ev.prior_sd)?.as_scalar()?.clone();
                let tau_b = self.builder.bind(&tau_k)?;
                scale_guards.push(tau_b.clone().apply(UnOp::AssertPosFinite));
                let d_k = if sc.as_const() == Some(1.0) {
                    tau_b
                } else {
                    self.builder.bind(&(sc.clone() * tau_b))?
                };
                var_diag.push(self.builder.bind(&(d_k.clone() * d_k))?);
                if mu_k.as_const() != Some(0.0) {
                    has_nonzero_mu = true;
                }
                scaled_mu.push(sc.clone() * mu_k);
            }
            if let Some(old) = prev_idx {
                self.plate_indices.insert(ev.plate_dim, old);
            } else {
                self.plate_indices.remove(&ev.plate_dim);
            }
        }

        // Transpose `X` (`N x P` row-major) into column-major (`N x P`) for `ConstMatMul`.
        let mut x_col_major = vec![0.0_f64; obs_count * v_len];
        for i in 0..obs_count {
            let row_off = i * v_len;
            for j in 0..v_len {
                x_col_major[j * obs_count + i] = x_row_major[row_off + j];
            }
        }

        let prior_mean_proj: Option<Vec<Expr>> = if has_nonzero_mu {
            Some(self.builder.const_mat_mul(
                obs_count,
                v_len,
                x_col_major.clone(),
                1,
                &scaled_mu,
            )?)
        } else {
            None
        };

        let mut resid = Vec::with_capacity(obs_count);
        for (i, &yi) in y_raw.iter().enumerate() {
            let mut r = match &offset_b {
                None => Expr::c(yi),
                Some(off) => Expr::c(yi) - off.clone(),
            };
            if let Some(ref mp) = prior_mean_proj {
                r = r - mp[i].clone();
            }
            resid.push(self.builder.bind(&r)?);
        }

        // `B = diag(v) X^T` (`P x N` column-major): column `i` has `B[j, i] = v_j * X[i, j]`.
        let mut b_col_major = Vec::with_capacity(v_len * obs_count);
        for i in 0..obs_count {
            let row_off = i * v_len;
            for (j, vj) in var_diag.iter().enumerate() {
                let x_ij = x_row_major[row_off + j];
                if x_ij == 0.0 {
                    b_col_major.push(Expr::c(0.0));
                } else {
                    b_col_major.push(vj.clone() * Expr::c(x_ij));
                }
            }
        }
        // `C = X B = X diag(v) X^T` (`N x N` column-major, `faer` BLAS-3 GEMM + VJP).
        let c_mat =
            self.builder
                .const_mat_mul(obs_count, v_len, x_col_major, obs_count, &b_col_major)?;

        // Row-packed lower triangle of `Sigma = sigma^2 I_N + C`.
        let mut sigma_packed = Vec::with_capacity(obs_count * (obs_count + 1) / 2);
        for i in 0..obs_count {
            for j in 0..=i {
                let entry = c_mat[j * obs_count + i].clone();
                if i == j {
                    sigma_packed.push(entry + sigma2.clone());
                } else {
                    sigma_packed.push(entry);
                }
            }
        }

        let l_packed = self.builder.cholesky_op(obs_count, &sigma_packed)?;
        let z = self.builder.solve_lower(obs_count, &l_packed, &resid)?;
        let mut diag_lns = Vec::with_capacity(obs_count);
        let mut quad_terms = Vec::with_capacity(obs_count);
        for i in 0..obs_count {
            diag_lns.push(l_packed[packed_lower_idx(i, i)].clone().ln());
            quad_terms.push(z[i].clone() * z[i].clone());
        }
        #[allow(clippy::cast_precision_loss)]
        let lp = Expr::c(-(obs_count as f64) * HALF_LN_2PI)
            - sum_exprs(diag_lns)
            - Expr::c(0.5) * sum_exprs(quad_terms)
            + sum_exprs(scale_guards);
        self.builder.add_log_density(&lp)?;
        Ok(true)
    }

    /// Whitened conditional reconstruction system for a single centered non-Markov `MatVecDot`
    /// block (`x = mu + tau ⊙ z`, `z ~ N(0, I_P)`):
    ///
    /// Returns `Some((q_tilde_lower, b_tilde, mu_orig, tau_orig))` where
    /// `Q_tilde = I_P + (1/σ²) diag(s ⊙ τ) G diag(s ⊙ τ)` and
    /// `b_tilde = (1/σ²) diag(s ⊙ τ) X^T (y - c - X(s ⊙ μ))`, with zero division by `τ_k²`
    /// (numerically exact even when `τ_k = 1e-200`).
    #[allow(clippy::too_many_lines, clippy::type_complexity)]
    pub(super) fn try_lower_dynamic_block_whitened_recon_system(
        &mut self,
        elim: &DynamicBlockElimination,
        data: &BoundData,
        bound: &BoundDynamicBlockPlan,
    ) -> Result<Option<(Vec<Expr>, Vec<Expr>, Vec<Expr>, Vec<Expr>)>, String> {
        if elim.vars.len() != 1 || elim.obs_factors.len() != 1 {
            return Ok(None);
        }
        let ev = &elim.vars[0];
        let obs = &elim.obs_factors[0];
        if ev.is_non_centered
            || ev.markov_prior.is_some()
            || obs.missing_mask.is_some()
            || obs.terms.len() != 1
            || expr_uses_plate(self.density, obs.obs_sd, obs.obs_dim, 0)
            || obs
                .offset
                .is_some_and(|off| expr_uses_plate(self.density, off, obs.obs_dim, 0))
            || obs.terms[0]
                .scale
                .is_some_and(|s| expr_uses_plate(self.density, s, obs.obs_dim, 0))
        {
            return Ok(None);
        }
        let term = &obs.terms[0];
        let DynamicBlockTermAccess::MatVecDot {
            per_coord_scale, ..
        } = term.access
        else {
            return Ok(None);
        };
        let obs_count = self.dim_sizes[&obs.obs_dim];
        let &(_, _, v_len) = &bound.vars[0];
        if obs_count == 0 || v_len == 0 {
            return Ok(None);
        }
        let BoundDynamicTermData::MatVecDot(ref x_row_major) = bound.obs_data[0].term_data[0]
        else {
            return Ok(None);
        };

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
        for (i, &yi) in y_raw.iter().enumerate() {
            if !yi.is_finite() {
                return Err(format!(
                    "non-finite observed `{}` at index {i}: {yi}",
                    obs.obs_var_name
                ));
            }
        }

        let dim = bound.plan.dim();
        let a_nnz = bound.plan.a_nnz();
        let is_dense_a = a_nnz == dim * (dim + 1) / 2;
        let a_col_ptr = bound.plan.a_col_ptr();
        let a_row_idx = bound.plan.a_row_idx();

        #[allow(clippy::cast_precision_loss)]
        let n_f64 = obs_count as f64;
        let y_bar = y_raw.iter().sum::<f64>() / n_f64;

        let mut stat_c = vec![0.0_f64; dim];
        let mut stat_cyc = vec![0.0_f64; dim];
        let mut stat_g = vec![0.0_f64; a_nnz];
        let mut row_f64: Vec<(usize, f64)> = Vec::with_capacity(v_len);
        for (i, &yi) in y_raw.iter().enumerate() {
            let yi_c = yi - y_bar;
            row_f64.clear();
            let row_start = i * v_len;
            for k in 0..v_len {
                let x_ik = x_row_major[row_start + k];
                if x_ik != 0.0 {
                    row_f64.push((bound.perm_inv[k], x_ik));
                }
            }
            row_f64.sort_unstable_by_key(|&(p, _)| p);
            for (idx_a, &(pa, ca)) in row_f64.iter().enumerate() {
                stat_c[pa] += ca;
                stat_cyc[pa] += ca * yi_c;
                let diag_slot = if is_dense_a {
                    a_col_ptr[pa]
                } else {
                    bound
                        .plan
                        .find_a_slot(pa, pa)
                        .ok_or_else(|| format!("missing diagonal slot ({pa}, {pa})"))?
                };
                stat_g[diag_slot] += ca * ca;
                for &(pb, cb) in &row_f64[(idx_a + 1)..] {
                    let slot = if is_dense_a {
                        a_col_ptr[pa] + (pb - pa)
                    } else {
                        bound
                            .plan
                            .find_a_slot(pb, pa)
                            .ok_or_else(|| format!("missing lower slot ({pb}, {pa})"))?
                    };
                    stat_g[slot] += ca * cb;
                }
            }
        }

        let sigma_expr = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
        let sigma_b = self.builder.bind(&sigma_expr)?;
        let sigma_guard = sigma_b.clone().apply(UnOp::AssertPosFinite);
        let w = self
            .builder
            .bind(&(Expr::c(1.0) / (sigma_b.clone() * sigma_b) + sigma_guard))?;
        let offset_b = match obs.offset {
            Some(off) => {
                let e = self.lower_expr(off)?.as_scalar()?.clone();
                Some(self.builder.bind(&e)?)
            }
            None => None,
        };
        let delta_bar = match &offset_b {
            None => Expr::c(y_bar),
            Some(off) => self.builder.bind(&(Expr::c(y_bar) - off.clone()))?,
        };

        let is_unit_outer = term.scale.is_none() && !term.negate;
        let outer_scale = if is_unit_outer {
            Expr::c(1.0)
        } else {
            let raw_scale = match term.scale {
                Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                None => Expr::c(1.0),
            };
            if term.negate {
                self.builder.bind(&(-raw_scale))?
            } else {
                self.builder.bind(&raw_scale)?
            }
        };
        let pcs_vec: Option<Vec<Expr>> = if let Some(pcs_expr) = per_coord_scale {
            let tensor = self.lower_expr(pcs_expr)?;
            if tensor.data.len() == 1 {
                let s = self.builder.bind(&tensor.data[0])?;
                Some(vec![s; v_len])
            } else if tensor.data.len() == v_len {
                let mut bound_v = Vec::with_capacity(v_len);
                for e in &tensor.data {
                    bound_v.push(self.builder.bind(e)?);
                }
                Some(bound_v)
            } else {
                return Err(format!(
                    "per_coord_scale len {} != expected {v_len}",
                    tensor.data.len()
                ));
            }
        } else {
            None
        };

        let mut mu_orig = Vec::with_capacity(v_len);
        let mut tau_orig = Vec::with_capacity(v_len);
        let mut scaled_mu = Vec::with_capacity(v_len);
        let mut has_nonzero_mu = false;
        let mut d_perm = vec![Expr::c(0.0); dim];
        let prev_idx = self.plate_indices.get(&ev.plate_dim).copied();
        for k in 0..v_len {
            self.plate_indices.insert(ev.plate_dim, k);
            let mu_k = self.lower_expr(ev.prior_mean)?.as_scalar()?.clone();
            let tau_k = self.lower_expr(ev.prior_sd)?.as_scalar()?.clone();
            let mu_b = self.builder.bind(&mu_k)?;
            let tau_b = self.builder.bind(&tau_k)?;
            let sc = match pcs_vec.as_deref() {
                Some(pv) if is_unit_outer => pv[k].clone(),
                Some(pv) => self.builder.bind(&(outer_scale.clone() * pv[k].clone()))?,
                None => outer_scale.clone(),
            };
            if mu_k.as_const() != Some(0.0) {
                has_nonzero_mu = true;
            }
            scaled_mu.push(sc.clone() * mu_b.clone());
            let d_k = if sc.as_const() == Some(1.0) {
                tau_b.clone()
            } else {
                self.builder.bind(&(sc * tau_b.clone()))?
            };
            d_perm[bound.perm_inv[k]] = d_k;
            mu_orig.push(mu_b);
            tau_orig.push(tau_b);
        }
        if let Some(old) = prev_idx {
            self.plate_indices.insert(ev.plate_dim, old);
        } else {
            self.plate_indices.remove(&ev.plate_dim);
        }

        // When `prior_mean != 0`, compute `r = y - offset - X (s ⊙ μ)` and `X^T r` directly
        // (zero catastrophic cancellation when `y ≈ X (s ⊙ μ)` at `1e8` scale!).
        let direct_xtr: Option<Vec<Expr>> = if has_nonzero_mu {
            let mut x_col_major = vec![0.0_f64; obs_count * v_len];
            for i in 0..obs_count {
                let row_off = i * v_len;
                for j in 0..v_len {
                    x_col_major[j * obs_count + i] = x_row_major[row_off + j];
                }
            }
            let x_mu = self
                .builder
                .const_mat_mul(obs_count, v_len, x_col_major, 1, &scaled_mu)?;
            let mut resid = Vec::with_capacity(obs_count);
            for (i, &yi) in y_raw.iter().enumerate() {
                let r = match &offset_b {
                    None => Expr::c(yi) - x_mu[i].clone(),
                    Some(off) => Expr::c(yi) - off.clone() - x_mu[i].clone(),
                };
                resid.push(self.builder.bind(&r)?);
            }
            // `x_row_major` (`N x P` row-major) is identical to `X^T` (`P x N` column-major).
            Some(
                self.builder
                    .const_mat_mul(v_len, obs_count, x_row_major.clone(), 1, &resid)?,
            )
        } else {
            None
        };

        let mut w_d = Vec::with_capacity(dim);
        let mut b_tilde = Vec::with_capacity(dim);
        for p in 0..dim {
            let wd_p = self.builder.bind(&(w.clone() * d_perm[p].clone()))?;
            let rhs_p = match &direct_xtr {
                Some(xtr) => xtr[bound.perm_fwd[p]].clone(),
                None => Expr::c(stat_cyc[p]) + delta_bar.clone() * Expr::c(stat_c[p]),
            };
            b_tilde.push(wd_p.clone() * rhs_p);
            w_d.push(wd_p);
        }

        let mut q_tilde_lower = vec![Expr::c(0.0); a_nnz];
        for (col, wd_c) in w_d.iter().enumerate() {
            let start = a_col_ptr[col];
            let end = a_col_ptr[col + 1];
            for (slot, &row) in (start..end).zip(&a_row_idx[start..end]) {
                let g_val = stat_g[slot];
                let entry = if g_val == 0.0 {
                    if row == col {
                        Expr::c(1.0)
                    } else {
                        Expr::c(0.0)
                    }
                } else {
                    let prod = wd_c.clone() * d_perm[row].clone() * Expr::c(g_val);
                    if row == col {
                        Expr::c(1.0) + prod
                    } else {
                        prod
                    }
                };
                q_tilde_lower[slot] = entry;
            }
        }

        Ok(Some((q_tilde_lower, b_tilde, mu_orig, tau_orig)))
    }

    /// Exact whitened primal marginal log-density for a single non-Markov `MatVecDot` block
    /// with `1 <= P <= N`:
    ///
    /// Substitutes `x = μ + τ ⊙ z` (`z ~ N(0, I_P)`) so
    /// `Q_tilde = I_P + (1/σ²) diag(s ⊙ τ) (X^T X) diag(s ⊙ τ)` and residual
    /// `r = y - c - X (s ⊙ μ)` (evaluated strictly in `O(P^2)` via hoisted `G = X^T X`),
    /// avoiding any division by `τ_k²` (exact even when `τ_k = 1e-200` with nonzero `μ`!) and
    /// factoring `Q_tilde` via `Cholesky(P)` + `SolveLower(P)`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_lower_dynamic_block_whitened_primal_marginal(
        &mut self,
        elim: &DynamicBlockElimination,
        data: &BoundData,
        bound: &BoundDynamicBlockPlan,
    ) -> Result<bool, String> {
        if elim.vars.len() != 1 || elim.obs_factors.len() != 1 {
            return Ok(false);
        }
        let ev = &elim.vars[0];
        let obs = &elim.obs_factors[0];
        if ev.markov_prior.is_some()
            || obs.missing_mask.is_some()
            || obs.terms.len() != 1
            || expr_uses_plate(self.density, obs.obs_sd, obs.obs_dim, 0)
            || obs
                .offset
                .is_some_and(|off| expr_uses_plate(self.density, off, obs.obs_dim, 0))
            || obs.terms[0]
                .scale
                .is_some_and(|s| expr_uses_plate(self.density, s, obs.obs_dim, 0))
        {
            return Ok(false);
        }
        let term = &obs.terms[0];
        let DynamicBlockTermAccess::MatVecDot {
            per_coord_scale, ..
        } = term.access
        else {
            return Ok(false);
        };
        let obs_count = self.dim_sizes[&obs.obs_dim];
        let &(_, _, v_len) = &bound.vars[0];
        if obs_count == 0 || v_len == 0 || obs_count < v_len {
            return Ok(false);
        }
        let BoundDynamicTermData::MatVecDot(ref x_row_major) = bound.obs_data[0].term_data[0]
        else {
            return Ok(false);
        };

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
        for (i, &yi) in y_raw.iter().enumerate() {
            if !yi.is_finite() {
                return Err(format!(
                    "non-finite observed `{}` at index {i}: {yi}",
                    obs.obs_var_name
                ));
            }
        }

        // Centered pure-f64 sufficient statistics hoisted once at bind time (`O(N * P^2)`).
        #[allow(clippy::cast_precision_loss)]
        let n_f64 = obs_count as f64;
        let y_bar = y_raw.iter().sum::<f64>() / n_f64;
        let sum_y_c: f64 = y_raw.iter().map(|&yi| yi - y_bar).sum();
        let ss_y: f64 = y_raw
            .iter()
            .map(|&yi| {
                let d = yi - y_bar;
                d * d
            })
            .sum();

        let mut stat_c = vec![0.0_f64; v_len];
        let mut stat_cyc = vec![0.0_f64; v_len];
        let dense_nnz = v_len * (v_len + 1) / 2;
        let mut stat_g = vec![0.0_f64; dense_nnz];
        for (i, &yi) in y_raw.iter().enumerate() {
            let yi_c = yi - y_bar;
            let row = &x_row_major[i * v_len..(i + 1) * v_len];
            for r in 0..v_len {
                let xr = row[r];
                if xr == 0.0 {
                    continue;
                }
                stat_c[r] += xr;
                stat_cyc[r] += xr * yi_c;
                let base_idx = packed_lower_idx(r, 0);
                for c in 0..=r {
                    stat_g[base_idx + c] += xr * row[c];
                }
            }
        }

        let sigma_expr = self.lower_expr(obs.obs_sd)?.as_scalar()?.clone();
        let sigma_b = self.builder.bind(&sigma_expr)?;
        let mut scale_guards = vec![sigma_b.clone().apply(UnOp::AssertPosFinite)];
        let w = self
            .builder
            .bind(&(Expr::c(1.0) / (sigma_b.clone() * sigma_b.clone())))?;
        let offset_b = match obs.offset {
            Some(off) => {
                let e = self.lower_expr(off)?.as_scalar()?.clone();
                Some(self.builder.bind(&e)?)
            }
            None => None,
        };
        let delta_bar = match &offset_b {
            None => Expr::c(y_bar),
            Some(off) => self.builder.bind(&(Expr::c(y_bar) - off.clone()))?,
        };
        let resid_sq_0 = Expr::c(ss_y)
            + Expr::c(2.0 * sum_y_c) * delta_bar.clone()
            + Expr::c(n_f64) * delta_bar.clone() * delta_bar.clone();

        // Effective whitened scale `d[k] = (±scale) * pcs[k] * tau[k]` and optional prior mean
        // shift `scaled_mu[k] = (±scale) * pcs[k] * mu[k]`.
        let is_unit_outer = term.scale.is_none() && !term.negate;
        let outer_scale = if is_unit_outer {
            Expr::c(1.0)
        } else {
            let raw_scale = match term.scale {
                Some(s_expr) => self.lower_expr(s_expr)?.as_scalar()?.clone(),
                None => Expr::c(1.0),
            };
            if term.negate {
                self.builder.bind(&(-raw_scale))?
            } else {
                self.builder.bind(&raw_scale)?
            }
        };
        let pcs_vec: Option<Vec<Expr>> = if let Some(pcs_expr) = per_coord_scale {
            let tensor = self.lower_expr(pcs_expr)?;
            if tensor.data.len() == 1 {
                let s = self.builder.bind(&tensor.data[0])?;
                Some(vec![s; v_len])
            } else if tensor.data.len() == v_len {
                let mut bound_v = Vec::with_capacity(v_len);
                for e in &tensor.data {
                    bound_v.push(self.builder.bind(e)?);
                }
                Some(bound_v)
            } else {
                return Err(format!(
                    "per_coord_scale len {} != expected {v_len}",
                    tensor.data.len()
                ));
            }
        } else {
            None
        };

        let mut d_scales = Vec::with_capacity(v_len);
        let mut scaled_mu = Vec::with_capacity(v_len);
        let mut has_nonzero_mu = false;
        let prev_idx = self.plate_indices.get(&ev.plate_dim).copied();
        for k in 0..v_len {
            let base_sc = match pcs_vec.as_deref() {
                Some(pv) if is_unit_outer => pv[k].clone(),
                Some(pv) => self.builder.bind(&(outer_scale.clone() * pv[k].clone()))?,
                None => outer_scale.clone(),
            };
            if ev.is_non_centered {
                d_scales.push(base_sc);
            } else {
                self.plate_indices.insert(ev.plate_dim, k);
                let mu_k = self.lower_expr(ev.prior_mean)?.as_scalar()?.clone();
                let tau_k = self.lower_expr(ev.prior_sd)?.as_scalar()?.clone();
                let tau_b = self.builder.bind(&tau_k)?;
                scale_guards.push(tau_b.clone().apply(UnOp::AssertPosFinite));
                if mu_k.as_const() != Some(0.0) {
                    has_nonzero_mu = true;
                }
                let smu_k = if base_sc.as_const() == Some(1.0) {
                    self.builder.bind(&mu_k)?
                } else {
                    self.builder.bind(&(base_sc.clone() * mu_k))?
                };
                scaled_mu.push(smu_k);
                let d_k = if base_sc.as_const() == Some(1.0) {
                    tau_b
                } else {
                    self.builder.bind(&(base_sc * tau_b))?
                };
                d_scales.push(d_k);
            }
        }
        if !ev.is_non_centered {
            if let Some(old) = prev_idx {
                self.plate_indices.insert(ev.plate_dim, old);
            } else {
                self.plate_indices.remove(&ev.plate_dim);
            }
        }

        // When `prior_mean == 0`, use the strictly `O(P^2)` centered sufficient-statistics path
        // (zero `O(N)` IR nodes for HSGP / Horseshoe). When `prior_mean != 0`, form the exact
        // residual `r = y - c - X (s ⊙ μ)` directly so `‖r‖² = ∑ r_i²` and `X^T r` have zero
        // catastrophic cancellation even when `y ≈ X (s ⊙ μ)` at `1e8` scale!
        let (resid_sq, xtr_shifted) = if has_nonzero_mu {
            let mut x_col_major = vec![0.0_f64; obs_count * v_len];
            for i in 0..obs_count {
                let row_off = i * v_len;
                for j in 0..v_len {
                    x_col_major[j * obs_count + i] = x_row_major[row_off + j];
                }
            }
            let x_mu = self
                .builder
                .const_mat_mul(obs_count, v_len, x_col_major, 1, &scaled_mu)?;
            let mut resid = Vec::with_capacity(obs_count);
            let mut sq_terms = Vec::with_capacity(obs_count);
            for (i, &yi) in y_raw.iter().enumerate() {
                let r = match &offset_b {
                    None => Expr::c(yi) - x_mu[i].clone(),
                    Some(off) => Expr::c(yi) - off.clone() - x_mu[i].clone(),
                };
                let r_b = self.builder.bind(&r)?;
                sq_terms.push(r_b.clone() * r_b.clone());
                resid.push(r_b);
            }
            // `x_row_major` (`N x P` row-major) is identical to `X^T` (`P x N` column-major).
            let xtr =
                self.builder
                    .const_mat_mul(v_len, obs_count, x_row_major.clone(), 1, &resid)?;
            (sum_exprs(sq_terms), xtr)
        } else {
            let mut xtr0 = Vec::with_capacity(v_len);
            for k in 0..v_len {
                let rhs_k = Expr::c(stat_cyc[k]) + delta_bar.clone() * Expr::c(stat_c[k]);
                xtr0.push(self.builder.bind(&rhs_k)?);
            }
            (resid_sq_0, xtr0)
        };
        let base_obs = Expr::c(-n_f64 * HALF_LN_2PI)
            - Expr::c(n_f64) * sigma_b.ln()
            - Expr::c(0.5) * w.clone() * resid_sq;

        // Assemble row-packed `Q_tilde = I_P + w * diag(d) G diag(d)` and `b_tilde = w * d ⊙ (X^T r)`.
        let mut w_d = Vec::with_capacity(v_len);
        let mut b_tilde = Vec::with_capacity(v_len);
        for k in 0..v_len {
            let wd_k = self.builder.bind(&(w.clone() * d_scales[k].clone()))?;
            b_tilde.push(wd_k.clone() * xtr_shifted[k].clone());
            w_d.push(wd_k);
        }
        let mut q_packed = Vec::with_capacity(dense_nnz);
        for (r, d_r) in d_scales.iter().enumerate() {
            let base_idx = packed_lower_idx(r, 0);
            for (c, wd_c) in w_d.iter().enumerate().take(r + 1) {
                let g_rc = stat_g[base_idx + c];
                let entry = if g_rc == 0.0 {
                    if r == c { Expr::c(1.0) } else { Expr::c(0.0) }
                } else {
                    let prod = wd_c.clone() * d_r.clone() * Expr::c(g_rc);
                    if r == c { Expr::c(1.0) + prod } else { prod }
                };
                q_packed.push(entry);
            }
        }

        let l_packed = self.builder.cholesky_op(v_len, &q_packed)?;
        let u = self.builder.solve_lower(v_len, &l_packed, &b_tilde)?;
        let mut diag_lns = Vec::with_capacity(v_len);
        let mut quad_terms = Vec::with_capacity(v_len);
        for j in 0..v_len {
            diag_lns.push(l_packed[packed_lower_idx(j, j)].clone().ln());
            quad_terms.push(u[j].clone() * u[j].clone());
        }
        let total = base_obs + Expr::c(0.5) * sum_exprs(quad_terms) - sum_exprs(diag_lns)
            + sum_exprs(scale_guards);
        self.builder.add_log_density(&total)?;
        Ok(true)
    }

    /// Lowers the exact marginalized log-density for a Pass 4 dynamic sparse Gaussian block
    /// into `self.builder`:
    /// - Single-var homoscedastic `MatVecDot` with `N < P`: exact `N x N` Woodbury dual
    ///   (`ConstMatMul` + `faer` `Cholesky(N)` + `SolveLower(N)`).
    /// - Single-var zero-mean homoscedastic `MatVecDot` with `16 <= P <= N`: exact whitened
    ///   `P x P` blocked `faer` `Cholesky(P)` + `SolveLower(P)` (zero division by `tau_k^2`).
    /// - Dense precision blocks with `dim >= 16`: blocked `faer` `Cholesky(dim)` + `SolveLower(dim)`.
    /// - Sparse / tridiagonal SSM / small blocks: [`NativeDensityBuilder::gauss_marginal`]
    ///   (exact `DynamicBlock.dynamicBlock_logMarginal_deriv` + `TakahashiSelectedInverse` VJP).
    pub(super) fn lower_dynamic_block_marginal(
        &mut self,
        elim: &DynamicBlockElimination,
        data: &BoundData,
        bound: &BoundDynamicBlockPlan,
    ) -> Result<(), String> {
        if self.try_lower_dynamic_block_woodbury_marginal(elim, data, bound)? {
            return Ok(());
        }
        if self.try_lower_dynamic_block_whitened_primal_marginal(elim, data, bound)? {
            return Ok(());
        }
        let (q_lower, linear_b, base) = self.lower_dynamic_block_system(elim, data, bound)?;
        let dim = bound.plan.dim();
        let dense_nnz = dim * (dim + 1) / 2;
        if dim >= 16 && bound.plan.a_nnz() == dense_nnz {
            let mut q_packed = vec![Expr::c(0.0); dense_nnz];
            let a_col_ptr = bound.plan.a_col_ptr();
            let a_row_idx = bound.plan.a_row_idx();
            for col in 0..dim {
                let start = a_col_ptr[col];
                let end = a_col_ptr[col + 1];
                for (&row, q_val) in a_row_idx[start..end].iter().zip(&q_lower[start..end]) {
                    q_packed[packed_lower_idx(row, col)] = q_val.clone();
                }
            }
            let l_packed = self.builder.cholesky_op(dim, &q_packed)?;
            let u = self.builder.solve_lower(dim, &l_packed, &linear_b)?;
            let mut diag_lns = Vec::with_capacity(dim);
            let mut quad_terms = Vec::with_capacity(dim);
            for j in 0..dim {
                diag_lns.push(l_packed[packed_lower_idx(j, j)].clone().ln());
                quad_terms.push(u[j].clone() * u[j].clone());
            }
            #[allow(clippy::cast_precision_loss)]
            let marg = Expr::c(0.5) * sum_exprs(quad_terms) - sum_exprs(diag_lns)
                + Expr::c((dim as f64) * HALF_LN_2PI);
            let total = base + marg;
            self.builder.add_log_density(&total)?;
            return Ok(());
        }
        let marg = self
            .builder
            .gauss_marginal(Arc::clone(&bound.plan), &q_lower, &linear_b)?;
        let total = base + marg;
        self.builder.add_log_density(&total)?;
        Ok(())
    }
}

pub(super) enum BoundDynamicTermData {
    DirectPlate,
    IndexedMap(Vec<usize>),
    MatVecDot(Vec<f64>),
}

pub(super) struct BoundDynamicObsData {
    pub(super) term_data: Vec<BoundDynamicTermData>,
}

pub(super) struct BoundDynamicBlockPlan {
    pub(super) plan: Arc<SparseGaussianPlan>,
    pub(super) perm_fwd: Vec<usize>,
    pub(super) perm_inv: Vec<usize>,
    pub(super) vars: Vec<(String, usize, usize)>,
    pub(super) obs_data: Vec<BoundDynamicObsData>,
}

#[allow(clippy::too_many_lines)]
pub(super) fn build_dynamic_block_plan(
    elim: &DynamicBlockElimination,
    dim_sizes: &BTreeMap<DimId, usize>,
    data: &BoundData,
) -> Result<BoundDynamicBlockPlan, String> {
    let mut vars = Vec::with_capacity(elim.vars.len());
    let mut total_dim = 0usize;
    for ev in &elim.vars {
        let len = *dim_sizes
            .get(&ev.plate_dim)
            .ok_or_else(|| format!("missing dim size for `{}`", ev.plate_dim_name))?;
        vars.push((ev.name.clone(), total_dim, len));
        total_dim += len;
    }
    if total_dim == 0 {
        return Err("dynamic block has zero total dimension".to_owned());
    }

    let dense_tri_len = total_dim * (total_dim + 1) / 2;
    let mut seen_dense: Option<Vec<bool>> = if total_dim <= 512 {
        Some(vec![false; dense_tri_len])
    } else {
        None
    };
    let mut seen_sparse: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut sym_pairs: Vec<(usize, usize)> = Vec::with_capacity(total_dim * 2);
    let mut max_bw = 0usize;
    let mut push_pair = |r: usize, c: usize| -> usize {
        let (row, col) = if r >= c { (r, c) } else { (c, r) };
        let inserted = if let Some(ref mut bmp) = seen_dense {
            let idx = packed_lower_idx(row, col);
            if bmp[idx] {
                false
            } else {
                bmp[idx] = true;
                true
            }
        } else {
            seen_sparse.insert((row, col))
        };
        if inserted {
            max_bw = max_bw.max(row - col);
            sym_pairs.push((row, col));
        }
        sym_pairs.len()
    };

    for j in 0..total_dim {
        push_pair(j, j);
    }
    // First-order Markov priors couple consecutive time indices `(t, t - 1)`.
    for (v_idx, ev) in elim.vars.iter().enumerate() {
        if ev.markov_prior.is_some() {
            let &(_, v_off, v_len) = &vars[v_idx];
            for t in 1..v_len {
                push_pair(v_off + t, v_off + t - 1);
            }
        }
    }

    let mut obs_data = Vec::with_capacity(elim.obs_factors.len());
    for obs in &elim.obs_factors {
        let obs_count = *dim_sizes
            .get(&obs.obs_dim)
            .ok_or_else(|| format!("missing dim size for `{}`", obs.obs_dim_name))?;
        let mut term_data = Vec::with_capacity(obs.terms.len());
        for term in &obs.terms {
            let &(_, _, v_len) = &vars[term.var_idx];
            match term.access {
                DynamicBlockTermAccess::Scalar => {
                    return Err(
                        "scalar dynamic block access is unsupported in 1D block builder".to_owned(),
                    );
                }
                DynamicBlockTermAccess::DirectPlate => {
                    if v_len != obs_count {
                        return Err(format!(
                            "DirectPlate length mismatch: {v_len} != {obs_count}"
                        ));
                    }
                    term_data.push(BoundDynamicTermData::DirectPlate);
                }
                DynamicBlockTermAccess::IndexedMap { index_map_var } => {
                    let im_name = elim
                        .rewrite
                        .post
                        .data_vars
                        .iter()
                        .find(|v| v.id == index_map_var)
                        .map(|v| v.name.as_str())
                        .ok_or_else(|| format!("missing data_var {index_map_var:?}"))?;
                    let raw = data
                        .ints
                        .get(im_name)
                        .ok_or_else(|| format!("missing index map data `{im_name}`"))?;
                    if raw.len() != obs_count {
                        return Err(format!(
                            "index map `{im_name}` len {} != {obs_count}",
                            raw.len()
                        ));
                    }
                    let mut mapped = Vec::with_capacity(obs_count);
                    for &g in raw {
                        let gu = usize::try_from(g).ok().filter(|&v| v < v_len).ok_or_else(
                            || {
                                format!(
                                    "IndexMap `{im_name}` entry {g} out of bounds for size {v_len}"
                                )
                            },
                        )?;
                        mapped.push(gu);
                    }
                    term_data.push(BoundDynamicTermData::IndexedMap(mapped));
                }
                DynamicBlockTermAccess::MatVecDot { design_var, .. } => {
                    let x_name = elim
                        .rewrite
                        .post
                        .data_vars
                        .iter()
                        .find(|v| v.id == design_var)
                        .map(|v| v.name.as_str())
                        .ok_or_else(|| format!("missing design data_var {design_var:?}"))?;
                    let raw = data
                        .reals
                        .get(x_name)
                        .ok_or_else(|| format!("missing design matrix `{x_name}`"))?;
                    let expected = obs_count * v_len;
                    if raw.len() != expected {
                        return Err(format!(
                            "design matrix `{x_name}` len {} != expected {expected}",
                            raw.len()
                        ));
                    }
                    if raw.iter().any(|v| !v.is_finite()) {
                        return Err(format!("non-finite entry in design matrix `{x_name}`"));
                    }
                    term_data.push(BoundDynamicTermData::MatVecDot(raw.clone()));
                }
            }
        }

        let mut touched = Vec::new();
        for i in 0..obs_count {
            touched.clear();
            for (t_idx, term) in obs.terms.iter().enumerate() {
                let &(_, v_off, v_len) = &vars[term.var_idx];
                match &term_data[t_idx] {
                    BoundDynamicTermData::DirectPlate => touched.push(v_off + i),
                    BoundDynamicTermData::IndexedMap(idx_vec) => touched.push(v_off + idx_vec[i]),
                    BoundDynamicTermData::MatVecDot(x_mat) => {
                        let row_start = i * v_len;
                        for k in 0..v_len {
                            if x_mat[row_start + k] != 0.0 {
                                touched.push(v_off + k);
                            }
                        }
                    }
                }
            }
            touched.sort_unstable();
            touched.dedup();
            let mut is_full = false;
            for a in 0..touched.len() {
                for b in (a + 1)..touched.len() {
                    if push_pair(touched[b], touched[a]) == dense_tri_len {
                        is_full = true;
                    }
                }
            }
            if is_full {
                break;
            }
        }
        obs_data.push(BoundDynamicObsData { term_data });
    }

    // Preserve identity ordering for:
    // - bandwidth <= 1 (tridiagonal/diagonal SSM -> activates zero-fill O(T) canonical
    //   `SparseGaussianPlan` Cholesky, solve, and Takahashi VJP);
    // - complete dense cliques (`sym_pairs.len() == dense_tri_len` -> AMD is a no-op).
    let (plan, perm_fwd, perm_inv) = if max_bw <= 1 || sym_pairs.len() == dense_tri_len {
        let plan = SparseGaussianPlan::try_new(total_dim, &sym_pairs)
            .ok_or_else(|| "failed to build SparseGaussianPlan for dynamic block".to_owned())?;
        (plan, (0..total_dim).collect(), (0..total_dim).collect())
    } else {
        SparseGaussianPlan::try_new_amd(total_dim, &sym_pairs)
            .ok_or_else(|| "failed to build AMD SparseGaussianPlan for dynamic block".to_owned())?
    };
    Ok(BoundDynamicBlockPlan {
        plan: Arc::new(plan),
        perm_fwd,
        perm_inv,
        vars,
        obs_data,
    })
}
