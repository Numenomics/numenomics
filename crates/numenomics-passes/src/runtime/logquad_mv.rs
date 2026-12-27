//! Pass 4 multivariate `BlockDiag(k)` varying-slopes elimination (`O(G * K^3)`)
//! and dense Cholesky helpers.

use super::BoundData;
use crate::logquad_mv::BlockDiagMvElimination;
use crate::plan::{CompiledPlan, resolve_dim_len_checked};
use numenomics_core::rng::Substream;
use numenomics_core::simd::cholesky_in_place;
use numenomics_core::special::HALF_LN_2PI;
use numenomics_model::{FaultKind, Outcome, SourceSpan, VarId};
use std::collections::BTreeMap;

/// Precomputed data-load sufficient statistics for one eliminated multivariate
/// `BlockDiag(k)` varying-slopes Gaussian block.
#[derive(Debug, Clone)]
pub(super) struct BlockDiagMvStats {
    pub(super) eliminated_name: String,
    pub(super) group_count: usize,
    pub(super) feature_dim: usize,
    /// Per-group observation counts `n_g` (length `group_count`).
    pub(super) n_g: Vec<usize>,
    /// Per-group symmetric `K × K` design Gram matrices `X_g^T X_g` (row-major,
    /// length `group_count * K * K`).
    pub(super) gram_xx: Vec<f64>,
    /// Per-group `K`-vectors `X_g^T y_g` (length `group_count * K`).
    pub(super) cross_xy: Vec<f64>,
    /// Per-group scalar sums of squares `y_g^T y_g` (length `group_count`).
    pub(super) sum_sq_y: Vec<f64>,
    /// Offset of `mu: real[K]` in constrained state vector `theta`.
    pub(super) mu_offset: usize,
    /// Optional offset of `tau: positive[K]` in constrained state vector `theta`.
    pub(super) tau_offset: Option<usize>,
    /// Optional offset of `l_omega: chol_corr[K]` in constrained state vector `theta`.
    pub(super) chol_corr_offset: Option<usize>,
    /// Offset of scalar `sigma: positive` in constrained state vector `theta`.
    pub(super) sigma_offset: usize,
}

#[allow(clippy::too_many_lines)]
pub(super) fn bind_mv_block(
    mv: &BlockDiagMvElimination,
    plan: &CompiledPlan,
    var_c_offset_map: &BTreeMap<VarId, usize>,
    data: &BoundData,
) -> Result<BlockDiagMvStats, String> {
    let group_count = resolve_dim_len_checked(&plan.model, mv.group_dim, &data.dim_sizes)?;
    let feature_dim = resolve_dim_len_checked(&plan.model, mv.feature_dim, &data.dim_sizes)?;
    let obs_count = resolve_dim_len_checked(&plan.model, mv.obs_dim, &data.dim_sizes)?;

    let x_mat = data
        .reals
        .get(&mv.design_name)
        .ok_or_else(|| format!("missing mv BlockDiag design matrix `{}`", mv.design_name))?;
    if x_mat.len() != obs_count * feature_dim {
        return Err(format!(
            "design matrix `{}` len {} != {obs_count} * {feature_dim}",
            mv.design_name,
            x_mat.len()
        ));
    }
    let y_vec = data
        .reals
        .get(&mv.obs_y_name)
        .ok_or_else(|| format!("missing mv BlockDiag response `{}`", mv.obs_y_name))?;
    if y_vec.len() != obs_count {
        return Err(format!(
            "response `{}` len {} != {obs_count}",
            mv.obs_y_name,
            y_vec.len()
        ));
    }
    let group_map = data
        .ints
        .get(&mv.group_map_name)
        .ok_or_else(|| format!("missing mv BlockDiag group map `{}`", mv.group_map_name))?;
    if group_map.len() != obs_count {
        return Err(format!(
            "group map `{}` len {} != {obs_count}",
            mv.group_map_name,
            group_map.len()
        ));
    }

    let mu_offset = *var_c_offset_map
        .get(&mv.prior_mu_var)
        .ok_or_else(|| format!("missing prior mu var `{}`", mv.prior_mu_name))?;
    let tau_offset = match mv.prior_tau_var {
        Some(vid) => Some(
            *var_c_offset_map
                .get(&vid)
                .ok_or_else(|| format!("missing prior tau var {vid:?}"))?,
        ),
        None => None,
    };
    let chol_corr_offset = match mv.prior_chol_corr_var {
        Some(vid) => Some(
            *var_c_offset_map
                .get(&vid)
                .ok_or_else(|| format!("missing prior chol_corr var {vid:?}"))?,
        ),
        None => None,
    };
    let sigma_offset = *var_c_offset_map
        .get(&mv.obs_sigma_var)
        .ok_or_else(|| format!("missing obs sigma var {:?}", mv.obs_sigma_var))?;

    let mat_len = feature_dim * feature_dim;
    let mut n_g = vec![0usize; group_count];
    let mut gram_xx = vec![0.0_f64; group_count * mat_len];
    let mut cross_xy = vec![0.0_f64; group_count * feature_dim];
    let mut sum_sq_y = vec![0.0_f64; group_count];

    for (obs_idx, (&yi, &raw_g)) in y_vec.iter().zip(group_map).enumerate() {
        if !yi.is_finite() {
            return Err(format!(
                "non-finite entry in `{}` at {obs_idx}",
                mv.obs_y_name
            ));
        }
        #[allow(clippy::cast_possible_wrap)]
        if raw_g < 0 || raw_g >= group_count as i64 {
            return Err(format!(
                "IndexMap `{}` entry {raw_g} out of bounds for `{}` (size {group_count})",
                mv.group_map_name, mv.group_dim_name
            ));
        }
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        let grp = raw_g as usize;
        let x_row = &x_mat[obs_idx * feature_dim..(obs_idx + 1) * feature_dim];
        n_g[grp] += 1;
        sum_sq_y[grp] += yi * yi;
        let v_off = grp * feature_dim;
        let m_off = grp * mat_len;
        for (row, &xr) in x_row.iter().enumerate() {
            if !xr.is_finite() {
                return Err(format!(
                    "non-finite entry in `{}` at ({obs_idx}, {row})",
                    mv.design_name
                ));
            }
            cross_xy[v_off + row] += xr * yi;
            for (col, &xc) in x_row.iter().enumerate() {
                gram_xx[m_off + row * feature_dim + col] += xr * xc;
            }
        }
    }

    Ok(BlockDiagMvStats {
        eliminated_name: mv.eliminated_name.clone(),
        group_count,
        feature_dim,
        n_g,
        gram_xx,
        cross_xy,
        sum_sq_y,
        mu_offset,
        tau_offset,
        chol_corr_offset,
        sigma_offset,
    })
}

pub(super) fn build_prior_chol(blk: &BlockDiagMvStats, theta: &[f64]) -> Option<Vec<f64>> {
    let dim = blk.feature_dim;
    let mut l0 = vec![0.0_f64; dim * dim];
    match (blk.tau_offset, blk.chol_corr_offset) {
        (Some(tau_off), Some(chol_off)) => {
            for row in 0..dim {
                let scale = theta[tau_off + row];
                if scale <= 0.0 || !scale.is_finite() {
                    return None;
                }
                for col in 0..=row {
                    l0[row * dim + col] = scale * theta[chol_off + row * dim + col];
                }
            }
        }
        (None, Some(chol_off)) => {
            for row in 0..dim {
                for col in 0..=row {
                    l0[row * dim + col] = theta[chol_off + row * dim + col];
                }
            }
        }
        (Some(tau_off), None) => {
            for row in 0..dim {
                let scale = theta[tau_off + row];
                if scale <= 0.0 || !scale.is_finite() {
                    return None;
                }
                l0[row * dim + row] = scale;
            }
        }
        (None, None) => return None,
    }
    for diag in 0..dim {
        let val = l0[diag * dim + diag];
        if val <= 0.0 || !val.is_finite() {
            return None;
        }
    }
    Some(l0)
}

pub(super) fn lower_tri_factor(dim: usize, mat: &[f64]) -> Option<Vec<f64>> {
    let mut chol = mat.to_vec();
    cholesky_in_place(&mut chol, dim).ok()?;
    for row in 0..dim {
        for col in (row + 1)..dim {
            chol[row * dim + col] = 0.0;
        }
    }
    Some(chol)
}

pub(super) fn solve_lower(dim: usize, lower: &[f64], rhs: &[f64]) -> Vec<f64> {
    let mut sol = vec![0.0_f64; dim];
    for row in 0..dim {
        let mut sum = rhs[row];
        for col in 0..row {
            sum -= lower[row * dim + col] * sol[col];
        }
        sol[row] = sum / lower[row * dim + row];
    }
    sol
}

pub(super) fn solve_upper_from_lower_t(dim: usize, lower: &[f64], rhs: &[f64]) -> Vec<f64> {
    let mut sol = vec![0.0_f64; dim];
    for row in (0..dim).rev() {
        let mut sum = rhs[row];
        for col in (row + 1)..dim {
            sum -= lower[col * dim + row] * sol[col];
        }
        sol[row] = sum / lower[row * dim + row];
    }
    sol
}

pub(super) fn invert_lower(dim: usize, lower: &[f64]) -> Option<Vec<f64>> {
    let mut inv = vec![0.0_f64; dim * dim];
    for row in 0..dim {
        let diag = lower[row * dim + row];
        if diag <= 0.0 || !diag.is_finite() {
            return None;
        }
        inv[row * dim + row] = 1.0 / diag;
        for col in (0..row).rev() {
            let mut sum = 0.0_f64;
            for mid in col..row {
                sum += lower[row * dim + mid] * inv[mid * dim + col];
            }
            inv[row * dim + col] = -sum / diag;
        }
    }
    Some(inv)
}

/// Computes `M^T * M` where `M` is lower-triangular (used for `P = R^{-T} R^{-1}`).
pub(super) fn gram_lower_transpose(dim: usize, lower: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim * dim];
    for row in 0..dim {
        for col in 0..dim {
            let start = row.max(col);
            let mut sum = 0.0_f64;
            for mid in start..dim {
                sum += lower[mid * dim + row] * lower[mid * dim + col];
            }
            out[row * dim + col] = sum;
        }
    }
    out
}

pub(super) fn mat_vec(dim: usize, mat: &[f64], vec: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; dim];
    for row in 0..dim {
        let mut sum = 0.0_f64;
        for col in 0..dim {
            sum += mat[row * dim + col] * vec[col];
        }
        out[row] = sum;
    }
    out
}

#[allow(clippy::too_many_lines)]
pub(super) fn mv_block_val_grad(
    blk: &BlockDiagMvStats,
    theta: &[f64],
    g_theta: &mut [f64],
    site: SourceSpan,
) -> Result<f64, Outcome> {
    // Cancellation-free centered whitening parameterization (`beta_g = mu + L_0 * z_g`,
    // `z_g ~ N(0, I_k)`): avoids forming `P_0 = L_0^{-T} L_0^{-1}` and remains smooth and
    // accurate to machine precision even at funnel necks (`tau_j ~ 1e-9` or smaller).
    let dim = blk.feature_dim;
    let mat_len = dim * dim;
    let Some(l0) = build_prior_chol(blk, theta) else {
        return Err(Outcome::OutsideSupport);
    };
    let sigma = theta[blk.sigma_offset];
    if sigma <= 0.0 || !sigma.is_finite() {
        return Err(Outcome::OutsideSupport);
    }

    let mu = &theta[blk.mu_offset..blk.mu_offset + dim];
    let sig2 = sigma * sigma;
    let inv_sig2 = 1.0 / sig2;
    let inv_sig3 = inv_sig2 / sigma;
    let ln_sigma = sigma.ln();

    let mut logp = 0.0_f64;
    let mut g_mu = vec![0.0_f64; dim];
    let mut g_l0 = vec![0.0_f64; mat_len];
    let mut g_sigma = 0.0_f64;

    let mut g_l0_prod = vec![0.0_f64; mat_len];
    let mut l0t_g_l0 = vec![0.0_f64; mat_len];
    let mut mg_mat = vec![0.0_f64; mat_len];
    let mut sz_mat = vec![0.0_f64; mat_len];
    let mut cg = vec![0.0_f64; dim];
    let mut hg = vec![0.0_f64; dim];
    let mut delta = vec![0.0_f64; dim];

    for grp in 0..blk.group_count {
        let mat_off = grp * mat_len;
        let vec_off = grp * dim;
        let gram = &blk.gram_xx[mat_off..mat_off + mat_len];
        let xty = &blk.cross_xy[vec_off..vec_off + dim];
        #[allow(clippy::cast_precision_loss)]
        let ng_f = blk.n_g[grp] as f64;
        if blk.n_g[grp] == 0 {
            continue;
        }

        // c_g = X_g^T (y_g - X_g mu) = X_g^T y_g - G_g mu
        let g_mu_vec = mat_vec(dim, gram, mu);
        for d in 0..dim {
            cg[d] = xty[d] - g_mu_vec[d];
        }
        let mu_xty: f64 = mu.iter().zip(xty).map(|(&a, &b)| a * b).sum();
        let mu_g_mu: f64 = mu.iter().zip(&g_mu_vec).map(|(&a, &b)| a * b).sum();
        let norm_r2 = (blk.sum_sq_y[grp] - 2.0 * mu_xty + mu_g_mu).max(0.0);

        // A_g = G_g * L_0 (exploiting L_0 lower-triangular)
        for row in 0..dim {
            for col in 0..dim {
                let mut acc = 0.0_f64;
                for mid in col..dim {
                    acc += gram[row * dim + mid] * l0[mid * dim + col];
                }
                g_l0_prod[row * dim + col] = acc;
            }
        }
        // L0^T * A_g and M_g = I_k + sigma^{-2} L_0^T G_g L_0
        for row in 0..dim {
            for col in 0..dim {
                let mut acc = 0.0_f64;
                for mid in row..dim {
                    acc += l0[mid * dim + row] * g_l0_prod[mid * dim + col];
                }
                l0t_g_l0[row * dim + col] = acc;
                let eye = if row == col { 1.0 } else { 0.0 };
                mg_mat[row * dim + col] = eye + inv_sig2 * acc;
            }
        }
        let Some(rg) = lower_tri_factor(dim, &mg_mat) else {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::NonPositiveDefinite,
                message: format!("whitened precision matrix not positive definite for group {grp}"),
            });
        };
        let Some(inv_chol_m) = invert_lower(dim, &rg) else {
            return Err(Outcome::OutsideSupport);
        };
        let inv_mg = gram_lower_transpose(dim, &inv_chol_m);

        // h_g = sigma^{-2} L_0^T c_g, v_g = R_g^{-1} h_g, z_g* = R_g^{-T} v_g, delta* = L_0 z_g*
        for col in 0..dim {
            let mut acc = 0.0_f64;
            for row in col..dim {
                acc += l0[row * dim + col] * cg[row];
            }
            hg[col] = inv_sig2 * acc;
        }
        let vg = solve_lower(dim, &rg, &hg);
        let z_star = solve_upper_from_lower_t(dim, &rg, &vg);
        for row in 0..dim {
            let mut acc = 0.0_f64;
            for col in 0..=row {
                acc += l0[row * dim + col] * z_star[col];
            }
            delta[row] = acc;
        }

        let log_det_rg: f64 = (0..dim).map(|d| rg[d * dim + d].ln()).sum();
        let whitened_quad: f64 = vg.iter().map(|&v| v * v).sum();
        logp += -ng_f * (HALF_LN_2PI + ln_sigma) - log_det_rg - 0.5 * inv_sig2 * norm_r2
            + 0.5 * whitened_quad;

        // grad_mu = sigma^{-2} (c_g - G_g delta*)
        let g_delta = mat_vec(dim, gram, &delta);
        for d in 0..dim {
            g_mu[d] += inv_sig2 * (cg[d] - g_delta[d]);
        }

        // grad_L0 = sigma^{-2} (c_g z_g*^T - A_g (M_g^{-1} + z_g* z_g*^T))
        for r in 0..dim {
            for c in 0..dim {
                sz_mat[r * dim + c] = inv_mg[r * dim + c] + z_star[r] * z_star[c];
            }
        }
        for row in 0..dim {
            for col in 0..=row {
                let mut a_sz = 0.0_f64;
                for mid in 0..dim {
                    a_sz += g_l0_prod[row * dim + mid] * sz_mat[mid * dim + col];
                }
                g_l0[row * dim + col] += inv_sig2 * (cg[row] * z_star[col] - a_sz);
            }
        }

        // grad_sigma = -n_g/sigma + sigma^{-3} (||y_g - X_g beta_hat||^2 + tr(L_0^T G_g L_0 M_g^{-1}))
        let cg_delta: f64 = cg.iter().zip(&delta).map(|(&a, &b)| a * b).sum();
        let delta_g_delta: f64 = delta.iter().zip(&g_delta).map(|(&a, &b)| a * b).sum();
        let rss_hat = (norm_r2 - 2.0 * cg_delta + delta_g_delta).max(0.0);
        let tr_term: f64 = l0t_g_l0.iter().zip(&inv_mg).map(|(&a, &b)| a * b).sum();
        g_sigma += (rss_hat + tr_term) * inv_sig3 - ng_f / sigma;
    }

    for (row, &gm) in g_mu.iter().enumerate() {
        g_theta[blk.mu_offset + row] += gm;
    }
    g_theta[blk.sigma_offset] += g_sigma;

    for row in 0..dim {
        for col in 0..=row {
            let gl0_rc = g_l0[row * dim + col];
            match (blk.tau_offset, blk.chol_corr_offset) {
                (Some(tau_off), Some(chol_off)) => {
                    g_theta[tau_off + row] += gl0_rc * theta[chol_off + row * dim + col];
                    g_theta[chol_off + row * dim + col] += theta[tau_off + row] * gl0_rc;
                }
                (None, Some(chol_off)) => {
                    g_theta[chol_off + row * dim + col] += gl0_rc;
                }
                (Some(tau_off), None) => {
                    if row == col {
                        g_theta[tau_off + row] += gl0_rc;
                    }
                }
                (None, None) => unreachable!(),
            }
        }
    }

    Ok(logp)
}

pub(super) fn reconstruct_mv_block(
    blk: &BlockDiagMvStats,
    theta: &[f64],
    rng: &mut Substream,
) -> Result<Vec<f64>, String> {
    let dim = blk.feature_dim;
    let mat_len = dim * dim;
    let l0 = build_prior_chol(blk, theta)
        .ok_or_else(|| "prior Cholesky factor outside positive support".to_owned())?;
    let mu = &theta[blk.mu_offset..blk.mu_offset + dim];
    let sigma = theta[blk.sigma_offset];
    if sigma <= 0.0 || !sigma.is_finite() {
        return Err("sigma must be strictly positive".into());
    }
    let inv_sig2 = 1.0 / (sigma * sigma);

    let mut samples = Vec::with_capacity(blk.group_count * dim);
    let mut g_l0_prod = vec![0.0_f64; mat_len];
    let mut mg_mat = vec![0.0_f64; mat_len];
    let mut cg = vec![0.0_f64; dim];
    let mut hg = vec![0.0_f64; dim];
    let mut z_draw = vec![0.0_f64; dim];

    for grp in 0..blk.group_count {
        let mat_off = grp * mat_len;
        let vec_off = grp * dim;
        let gram = &blk.gram_xx[mat_off..mat_off + mat_len];
        let xty = &blk.cross_xy[vec_off..vec_off + dim];
        let g_mu_vec = mat_vec(dim, gram, mu);
        for d in 0..dim {
            cg[d] = xty[d] - g_mu_vec[d];
        }
        for row in 0..dim {
            for col in 0..dim {
                let mut acc = 0.0_f64;
                for mid in col..dim {
                    acc += gram[row * dim + mid] * l0[mid * dim + col];
                }
                g_l0_prod[row * dim + col] = acc;
            }
        }
        for row in 0..dim {
            for col in 0..dim {
                let mut acc = 0.0_f64;
                for mid in row..dim {
                    acc += l0[mid * dim + row] * g_l0_prod[mid * dim + col];
                }
                let eye = if row == col { 1.0 } else { 0.0 };
                mg_mat[row * dim + col] = eye + inv_sig2 * acc;
            }
        }
        let rg = lower_tri_factor(dim, &mg_mat)
            .ok_or_else(|| format!("whitened precision not SPD for group {grp}"))?;
        for col in 0..dim {
            let mut acc = 0.0_f64;
            for row in col..dim {
                acc += l0[row * dim + col] * cg[row];
            }
            hg[col] = inv_sig2 * acc;
        }
        let vg = solve_lower(dim, &rg, &hg);
        let z_star = solve_upper_from_lower_t(dim, &rg, &vg);
        for z_val in &mut z_draw {
            *z_val = rng.normal_f64();
        }
        let z_noise = solve_upper_from_lower_t(dim, &rg, &z_draw);
        for row in 0..dim {
            let mut delta_r = 0.0_f64;
            for col in 0..=row {
                delta_r += l0[row * dim + col] * (z_star[col] + z_noise[col]);
            }
            samples.push(mu[row] + delta_r);
        }
    }
    Ok(samples)
}
