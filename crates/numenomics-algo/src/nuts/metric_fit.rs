//! Warmup mass-matrix fitting: low-rank Fisher subspace extraction, block-diagonal + low-rank
//! (`BdLr`) fitting, dense SPD Fisher geometric mean (Riccati), plate-shared block pooling, and
//! symmetric eigensolvers.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::evd::{
    ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd, self_adjoint_evd_scratch,
};
use faer::linalg::matmul::triangular::{self as tri_matmul, BlockStructure};
use faer::{Auto, Mat, Par, Spec};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;

use super::metric::{
    BDLR_MAX_LOW_RANK_DIRECTIONS, DenseSpdFactor, FIT_MAX_LOW_RANK_DIRECTIONS, LOW_RANK_EIG_MAX,
    LOW_RANK_EIG_MIN, LowRankDiagMetric, MAX_DENSE_SPD_DIM, MAX_LOW_RANK_DIRECTIONS,
    MAX_SPD_BLOCK_SIZE, SpdBlock, axpy_slice,
};
use super::warmup::robust_winsorize_bounds;
use super::{all_finite, norm_sq_slice};

impl LowRankDiagMetric {
    /// Pool `K * n` whitened samples across `K` exchangeable coordinate blocks of equal size `m`
    /// into a single regularized `m × m` SPD Fisher geometric-mean block `B`, returning the
    /// frozen plate-shared metric `D^{1/2} (I_K ⊗ B) D^{1/2}` (`O(K m^2)` per step).
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn fit_plate_shared_fisher_from_history(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
        block_indices: &[Vec<usize>],
    ) -> Self {
        let dim = inv_mass_diag.len();
        let base = Self::diagonal(inv_mass_diag);
        let k_blocks = block_indices.len();
        if k_blocks == 0 || grads.len() != positions.len() {
            return base;
        }
        let m = block_indices[0].len();
        if !(2..=MAX_DENSE_SPD_DIM).contains(&m) || block_indices.iter().any(|b| b.len() != m) {
            return base;
        }
        let mut valid_idx: Vec<usize> = Vec::with_capacity(positions.len());
        for (t, q) in positions.iter().enumerate() {
            if q.len() == dim && all_finite(q) && grads[t].len() == dim && all_finite(&grads[t]) {
                valid_idx.push(t);
            }
        }
        let n = valid_idx.len();
        let total_samples = k_blocks.saturating_mul(n);
        if n < 2 || total_samples < (2 * m).max(16) {
            return base;
        }

        let (w_flat, g_flat, _norm_u_sq, _norm_v_sq) =
            prepare_whitened_history_with_norms(positions, grads, &valid_idx, &base);
        let mut u_pool = vec![0.0_f64; total_samples * m];
        let mut g_pool = vec![0.0_f64; total_samples * m];
        let mut row_out = 0_usize;
        for blk in block_indices {
            for t in 0..n {
                let src_row = t * dim;
                let dst_row = row_out * m;
                for (r, &idx) in blk.iter().enumerate() {
                    if idx >= dim {
                        return base;
                    }
                    u_pool[dst_row + r] = w_flat[src_row + idx];
                    g_pool[dst_row + r] = g_flat[src_row + idx];
                }
                row_out += 1;
            }
        }
        let n_eff = total_samples as f64;
        let inv_denom = (n_eff - 1.0).recip();
        let u_mat = faer::MatRef::from_row_major_slice(&u_pool, total_samples, m);
        let v_mat = faer::MatRef::from_row_major_slice(&g_pool, total_samples, m);
        let mut c_q = Mat::zeros(m, m);
        let mut c_g = Mat::zeros(m, m);
        faer::linalg::matmul::matmul(
            c_q.as_mut(),
            faer::Accum::Replace,
            u_mat.transpose(),
            u_mat,
            inv_denom,
            faer::Par::Seq,
        );
        faer::linalg::matmul::matmul(
            c_g.as_mut(),
            faer::Accum::Replace,
            v_mat.transpose(),
            v_mat,
            inv_denom,
            faer::Par::Seq,
        );
        simd::vzeroupper();
        symmetrize_mat_in_place(&mut c_q);
        symmetrize_mat_in_place(&mut c_g);
        if !all_finite_mat(&c_q) || !all_finite_mat(&c_g) {
            return base;
        }

        let ridge = ((m as f64) / ((total_samples + m) as f64)).clamp(1e-4, 0.40);
        let keep = 1.0 - ridge;
        for i in 0..m {
            for j in 0..m {
                c_q[(i, j)] *= keep;
                c_g[(i, j)] *= keep;
            }
            c_q[(i, i)] += ridge;
            c_g[(i, i)] += ridge;
        }

        let Some(m_inv_raw) = spd_fisher_geom_mean(&c_q, &c_g) else {
            return base;
        };
        let Some((s_m, u_m)) = sym_evd_seq(&m_inv_raw) else {
            return base;
        };

        let w = n_eff / (n_eff + 2.0 * (m as f64));
        let mut max_dev = 0.0_f64;
        let mut lam_shrunk = Vec::with_capacity(m);
        for &raw_s in &s_m {
            let raw_lam = raw_s.max(1e-8);
            let lam = (w * raw_lam.ln())
                .exp()
                .clamp(LOW_RANK_EIG_MIN, LOW_RANK_EIG_MAX);
            if !lam.is_finite() {
                return base;
            }
            max_dev = max_dev.max((lam - 1.0).abs());
            lam_shrunk.push(lam);
        }
        if max_dev < 0.05 {
            return base;
        }
        let b_mat = reconstruct_sym_from_evd(u_m.as_ref(), &lam_shrunk);
        if !all_finite_mat(&b_mat) {
            return base;
        }
        let Some(l_mat) = chol_lower_seq(&b_mat) else {
            return base;
        };
        let l_ref = l_mat.as_ref();
        let mut l_flat = vec![0.0_f64; m * m];
        for i in 0..m {
            let diag = l_ref[(i, i)];
            if !diag.is_finite() || diag <= 1e-12 {
                return base;
            }
            for j in 0..=i {
                l_flat[i * m + j] = l_ref[(i, j)];
            }
        }
        Self::from_plate_shared_blocks(inv_mass_diag, block_indices.to_vec(), &l_flat)
    }

    /// Fit an `O(k d)` (`k <= 6`) diagonal-plus-low-rank metric from warmup position and
    /// gradient history in whitened coordinates without ever forming a `d x d` matrix.
    ///
    /// Uses deterministic block power iteration with Rayleigh-Ritz diagonalization on whitened
    /// positions (`D^{-1/2}(q - q_bar)`) and whitened gradients (`D^{1/2}(g - g_bar)`). When
    /// paired gradients are provided, the directional Fisher ratio `sqrt(v_w / v_g)` cancels
    /// finite-sample Marchenko-Pastur noise even when `n < d`. Only activates directions whose
    /// regularized eigenvalue ratio lies outside `[0.5, 2.0]`, strictly clamped to `[0.05, 20.0]`.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    #[must_use]
    pub fn fit_from_history(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
    ) -> Self {
        Self::fit_ranked(positions, grads, inv_mass_diag, FIT_MAX_LOW_RANK_DIRECTIONS)
    }

    pub(super) fn fit_ranked(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
        rank: usize,
    ) -> Self {
        Self::fit_ranked_inner(positions, grads, inv_mass_diag, rank, false)
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn fit_ranked_inner(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
        rank: usize,
        balanced_rank_budget: bool,
    ) -> Self {
        let dim = inv_mass_diag.len();
        let base = Self::diagonal(inv_mass_diag);
        if dim < 2 || positions.len() < 12 {
            return base;
        }

        let has_grads = grads.len() == positions.len();
        let mut valid_idx: Vec<usize> = Vec::with_capacity(positions.len());
        for (t, q) in positions.iter().enumerate() {
            if q.len() != dim || !all_finite(q) {
                continue;
            }
            if has_grads && (grads[t].len() != dim || !all_finite(&grads[t])) {
                continue;
            }
            valid_idx.push(t);
        }
        let n = valid_idx.len();
        if n < 12 {
            return base;
        }
        let n_f = n as f64;
        let inv_n = 1.0 / n_f;
        let denom = n_f - 1.0;

        // Per-coordinate heavy-tail winsorization bounds on positions only (warmup-only outlier
        // protection when n >= 16 so Cauchy / Pareto position spikes never hijack subspace_top_k;
        // gradients are NEVER clamped because heavy-tailed scores are already bounded while large
        // gradients encode real stiff-wall curvature on curved ridges and funnels).
        // Use a row-major leverage pre-pass so normal coordinates never perform strided gathers.
        let mut q_bounds: Vec<Option<(f64, f64)>> = vec![None; dim];
        let mut any_q_bounds = false;
        let mut mean_q = vec![0.0_f64; dim];
        let mut mean_g = if has_grads {
            vec![0.0_f64; dim]
        } else {
            Vec::new()
        };

        for &t in &valid_idx {
            let q = &positions[t][..dim];
            for j in 0..dim {
                mean_q[j] += q[j];
            }
            if has_grads {
                let g = &grads[t][..dim];
                for j in 0..dim {
                    mean_g[j] += g[j];
                }
            }
        }
        for v in &mut mean_q {
            *v *= inv_n;
        }
        for v in &mut mean_g {
            *v *= inv_n;
        }

        if n >= 16 {
            let mut m2_q = vec![0.0_f64; dim];
            let mut max_sq_q = vec![0.0_f64; dim];
            for &t in &valid_idx {
                let q = &positions[t][..dim];
                for j in 0..dim {
                    let d = q[j] - mean_q[j];
                    let sq = d * d;
                    m2_q[j] += sq;
                    if sq > max_sq_q[j] {
                        max_sq_q[j] = sq;
                    }
                }
            }
            let thresh = 0.5 * ((n_f - 1.0) / n_f);
            let mut val_buf = Vec::new();
            let mut dev_buf = Vec::new();
            for j in 0..dim {
                if mean_q[j].is_finite() && (!m2_q[j].is_finite() || max_sq_q[j] > thresh * m2_q[j])
                {
                    if val_buf.is_empty() {
                        val_buf.resize(n, 0.0_f64);
                    }
                    for (i, &t) in valid_idx.iter().enumerate() {
                        val_buf[i] = positions[t][j];
                    }
                    if let Some((lo, hi)) = robust_winsorize_bounds(&mut val_buf, &mut dev_buf) {
                        q_bounds[j] = Some((lo, hi));
                        any_q_bounds = true;
                        let mut sum_c = 0.0_f64;
                        for &v in &val_buf {
                            sum_c += v.clamp(lo, hi);
                        }
                        mean_q[j] = sum_c * inv_n;
                    }
                }
            }
        }

        // Build contiguous centered whitened positions w = D^{-1/2} (q_clip - mean_q)
        // and whitened gradients g_tilde = D^{1/2} (g - mean_g), plus traces.
        let mut w_flat = vec![0.0_f64; n * dim];
        let mut g_flat = if has_grads {
            vec![0.0_f64; n * dim]
        } else {
            Vec::new()
        };
        let mut sum_sq_w = 0.0_f64;
        let mut sum_sq_g = 0.0_f64;
        let sqrt_mass = &base.sqrt_mass[..dim];
        let sqrt_inv_mass = &base.sqrt_inv_mass[..dim];

        for (row_idx, &t) in valid_idx.iter().enumerate() {
            let q = &positions[t][..dim];
            let w_row = &mut w_flat[row_idx * dim..(row_idx + 1) * dim];
            if any_q_bounds {
                for j in 0..dim {
                    let qj = match q_bounds[j] {
                        Some((lo, hi)) => q[j].clamp(lo, hi),
                        None => q[j],
                    };
                    w_row[j] = (qj - mean_q[j]) * sqrt_mass[j];
                }
            } else {
                for j in 0..dim {
                    w_row[j] = (q[j] - mean_q[j]) * sqrt_mass[j];
                }
            }
            sum_sq_w += norm_sq_slice(w_row);

            if has_grads {
                let g = &grads[t][..dim];
                let g_row = &mut g_flat[row_idx * dim..(row_idx + 1) * dim];
                for j in 0..dim {
                    g_row[j] = (g[j] - mean_g[j]) * sqrt_inv_mass[j];
                }
                sum_sq_g += norm_sq_slice(g_row);
            }
        }
        let tr_w = sum_sq_w / denom;
        let tr_g = sum_sq_g / denom;
        if !tr_w.is_finite() || tr_w <= 1e-18 {
            return base;
        }

        let (kept_basis, kept_delta) = fit_low_rank_from_whitened(
            &w_flat,
            &g_flat,
            has_grads,
            tr_w,
            tr_g,
            n,
            dim,
            rank,
            balanced_rank_budget,
        );

        if kept_basis.is_empty() {
            base
        } else {
            Self::from_parts(&base.inv_mass_diag, kept_basis, &kept_delta)
        }
    }

    /// Fit a block-diagonal + low-rank (`BdLr`) Fisher metric from paired warmup `(positions, grads)`
    /// history after diagonal Fisher whitening `D^{1/2}`.
    ///
    /// - Activates block discovery only when `n >= 48`, `4 <= dim <= 2048`, and paired gradients
    ///   are available (otherwise falls back to [`Self::fit_from_history`]).
    /// - Accepts coordinate edges `(i, j)` only when diagonal-whitened position correlation `rho_u`
    ///   and score correlation `rho_v` are both strong (`|rho_u| > 0.35`, `|rho_v| > 0.35`) and
    ///   opposite in sign (`rho_u * rho_v < 0.0`), cancelling finite-sample Marchenko–Pastur noise.
    /// - Greedily groups strongest edges into disjoint blocks capped at `b <= 12`, fits each block's
    ///   regularized SPD Fisher geometric mean `M_B^{-1} = C_q^{1/2} (C_q^{1/2} C_g C_q^{1/2})^{-1/2} C_q^{1/2}`
    ///   shrunk toward `I_b` by `n / (n + 2 b)` with eigenvalues clamped to `[0.05, 20.0]`, and
    ///   then extracts up to `k <= 8` global low-rank directions on the block-whitened residual.
    #[must_use]
    pub fn fit_block_diag_low_rank_from_history(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
    ) -> Self {
        Self::fit_block_diag_low_rank_core(
            positions,
            grads,
            inv_mass_diag,
            BDLR_MAX_LOW_RANK_DIRECTIONS,
            0.35,
            false,
        )
    }

    /// Budget-controlled `BdLr` Fisher metric fitter using
    /// [`numenomics_kernels::v06_schedule::v06_dplr_rank_budget`] for the low-rank residual cap
    /// and a caller-supplied Fisher-coherent edge threshold (clamped to `[0.15, 0.50]`).
    #[must_use]
    pub fn fit_block_diag_low_rank_with_budget(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
        max_rank: usize,
        corr_thresh: f64,
    ) -> Self {
        let clamped_thresh = corr_thresh.clamp(0.15, 0.50);
        Self::fit_block_diag_low_rank_core(
            positions,
            grads,
            inv_mass_diag,
            max_rank.min(MAX_LOW_RANK_DIRECTIONS),
            clamped_thresh,
            true,
        )
    }

    /// Fit a regularized full dense SPD Fisher geometric-mean metric
    /// (`M^{-1} = D^{1/2} A D^{1/2}` with `A = L L^T`) from paired warmup `(positions, grads)`
    /// history for moderate dimensions (`2 <= dim <= MAX_DENSE_SPD_DIM`) when sufficient finite
    /// samples (`n >= (2 * dim).max(32)`) are available.
    ///
    /// Falls back to [`Self::fit_block_diag_low_rank_from_history`] when sample count or dimension
    /// is outside the activation envelope or if Cholesky/eigendecomposition fails. Returns pure
    /// diagonal when all shrunk eigenvalues lie within `0.05` of `1.0`.
    #[allow(
        clippy::cast_precision_loss,
        clippy::similar_names,
        clippy::too_many_lines
    )]
    #[must_use]
    pub fn fit_dense_fisher_from_history(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
    ) -> Self {
        let dim = inv_mass_diag.len();
        let has_grads = grads.len() == positions.len();
        let min_samples = (2 * dim).max(32);
        if !has_grads || !(2..=MAX_DENSE_SPD_DIM).contains(&dim) || positions.len() < min_samples {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        }

        let base = Self::diagonal(inv_mass_diag);
        let mut valid_idx: Vec<usize> = Vec::with_capacity(positions.len());
        for (t, q) in positions.iter().enumerate() {
            if q.len() != dim || !all_finite(q) || grads[t].len() != dim || !all_finite(&grads[t]) {
                continue;
            }
            valid_idx.push(t);
        }
        let n = valid_idx.len();
        if n < min_samples {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        }

        let (w_flat, g_flat, _norm_u_sq, _norm_v_sq) =
            prepare_whitened_history_with_norms(positions, grads, &valid_idx, &base);
        let n_f = n as f64;
        let inv_denom = (n_f - 1.0).recip();

        let u_mat = faer::MatRef::from_row_major_slice(&w_flat, n, dim);
        let v_mat = faer::MatRef::from_row_major_slice(&g_flat, n, dim);
        let mut c_q = Mat::zeros(dim, dim);
        let mut c_g = Mat::zeros(dim, dim);
        if dim >= 64 {
            tri_matmul::matmul(
                c_q.as_mut(),
                BlockStructure::TriangularLower,
                faer::Accum::Replace,
                u_mat.transpose(),
                BlockStructure::Rectangular,
                u_mat,
                BlockStructure::Rectangular,
                inv_denom,
                faer::Par::Seq,
            );
            tri_matmul::matmul(
                c_g.as_mut(),
                BlockStructure::TriangularLower,
                faer::Accum::Replace,
                v_mat.transpose(),
                BlockStructure::Rectangular,
                v_mat,
                BlockStructure::Rectangular,
                inv_denom,
                faer::Par::Seq,
            );
            simd::vzeroupper();
            mirror_lower_mat_in_place(&mut c_q);
            mirror_lower_mat_in_place(&mut c_g);
        } else {
            faer::linalg::matmul::matmul(
                c_q.as_mut(),
                faer::Accum::Replace,
                u_mat.transpose(),
                u_mat,
                inv_denom,
                faer::Par::Seq,
            );
            faer::linalg::matmul::matmul(
                c_g.as_mut(),
                faer::Accum::Replace,
                v_mat.transpose(),
                v_mat,
                inv_denom,
                faer::Par::Seq,
            );
            simd::vzeroupper();
            symmetrize_mat_in_place(&mut c_q);
            symmetrize_mat_in_place(&mut c_g);
        }
        if !all_finite_mat(&c_q) || !all_finite_mat(&c_g) {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        }

        // Ridge / Ledoit-Wolf shrinkage before geometric mean keeps both factors strictly SPD.
        let ridge = ((dim as f64) / ((n + dim) as f64)).clamp(1e-4, 0.40);
        let keep = 1.0 - ridge;
        for i in 0..dim {
            for j in 0..dim {
                c_q[(i, j)] *= keep;
                c_g[(i, j)] *= keep;
            }
            c_q[(i, i)] += ridge;
            c_g[(i, i)] += ridge;
        }

        // M^{-1} = C_q_reg # C_g_reg^{-1} via Cholesky congruence (EVD fallback if near-singular).
        let Some(m_inv_raw) = spd_fisher_geom_mean(&c_q, &c_g) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };
        let Some((s_m, u_m)) = sym_evd_seq(&m_inv_raw) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };

        let w = n_f / (n_f + 2.0 * (dim as f64));
        let mut max_dev = 0.0_f64;
        let mut lam_shrunk = Vec::with_capacity(dim);
        for &raw_s in &s_m {
            let raw_lam = raw_s.max(1e-8);
            let lam = (w * raw_lam.ln())
                .exp()
                .clamp(LOW_RANK_EIG_MIN, LOW_RANK_EIG_MAX);
            if !lam.is_finite() {
                return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
            }
            max_dev = max_dev.max((lam - 1.0).abs());
            lam_shrunk.push(lam);
        }
        if max_dev < 0.05 {
            return base;
        }

        let a_mat = reconstruct_sym_from_evd(u_m.as_ref(), &lam_shrunk);
        if !all_finite_mat(&a_mat) {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        }
        let Some(l_mat) = chol_lower_seq(&a_mat) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };
        let l_ref = l_mat.as_ref();
        let mut l_flat = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            let diag = l_ref[(i, i)];
            if !diag.is_finite() || diag <= 1e-12 {
                return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
            }
            for j in 0..=i {
                l_flat[i * dim + j] = l_ref[(i, j)];
            }
        }
        let Some(dense_factor) = DenseSpdFactor::from_lower_cholesky(dim, &l_flat) else {
            return Self::fit_block_diag_low_rank_from_history(positions, grads, inv_mass_diag);
        };
        let mut out = base;
        out.install_dense(dense_factor);
        out
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::many_single_char_names
    )]
    fn fit_block_diag_low_rank_core(
        positions: &[Vec<f64>],
        grads: &[Vec<f64>],
        inv_mass_diag: &[f64],
        max_rank: usize,
        corr_thresh: f64,
        apply_dplr_rank_budget: bool,
    ) -> Self {
        const CORR_TILE: usize = 256;
        const HIGH_DIM_FULL_CORR_CAP: usize = 2048;
        const HIGH_DIM_BAND_HALF_WIDTH: usize = 32;

        let dim = inv_mass_diag.len();
        let has_grads = grads.len() == positions.len();
        let fallback_rank = |n_valid: usize| {
            if apply_dplr_rank_budget {
                let dim_u32 = u32::try_from(dim).unwrap_or(u32::MAX);
                let n_u32 = u32::try_from(n_valid).unwrap_or(u32::MAX);
                let max_u32 = u32::try_from(max_rank).unwrap_or(u32::MAX);
                numenomics_kernels::v06_schedule::v06_dplr_rank_budget(dim_u32, n_u32, max_u32)
                    as usize
            } else {
                max_rank
            }
        };
        if !has_grads || dim < 4 || positions.len() < 48 {
            return Self::fit_ranked_inner(
                positions,
                grads,
                inv_mass_diag,
                fallback_rank(positions.len()),
                apply_dplr_rank_budget,
            );
        }

        let base = Self::diagonal(inv_mass_diag);
        let mut valid_idx: Vec<usize> = Vec::with_capacity(positions.len());
        for (t, q) in positions.iter().enumerate() {
            if q.len() != dim || !all_finite(q) || grads[t].len() != dim || !all_finite(&grads[t]) {
                continue;
            }
            valid_idx.push(t);
        }
        let n = valid_idx.len();
        if n < 48 {
            return Self::fit_ranked_inner(
                positions,
                grads,
                inv_mass_diag,
                fallback_rank(n),
                apply_dplr_rank_budget,
            );
        }

        let denom = (n as f64) - 1.0;
        let (mut w_flat, mut g_flat, norm_u_sq, norm_v_sq) =
            prepare_whitened_history_with_norms(positions, grads, &valid_idx, &base);

        // Smooth correlation edge discovery without any `d > 2048` cliff or `O(n d^2)` wall-time
        // spike:
        // - For `dim <= 2048`, subsample up to `n_corr = 256` evenly strided rows for the tiled
        //   pairwise correlation GEMM when `dim > 256` (8x faster at `d = 2048` while preserving
        //   all `n` rows for exact block Fisher estimation and low-rank residual extraction).
        // - For `dim > 2048`, scan adjacent/local-band pairs `|i - j| <= 32` in
        //   `O(n_corr * 32 * dim)` with zero `d x d` allocation, eliminating the local-band
        //   correlation cliff at `d > 2048` while arbitrary long-range non-local pairs
        //   `(i, j)` with `|i - j| > 32` stay outside the local band and are captured by the
        //   balanced low-rank residual factor.
        let mut edges: Vec<(f64, usize, usize)> = Vec::new();
        if dim <= HIGH_DIM_FULL_CORR_CAP {
            let n_corr = if dim > 256 { n.min(256) } else { n };
            let corr_rows: Vec<usize> = if n_corr == n {
                (0..n).collect()
            } else {
                (0..n_corr).map(|k| (k * n) / n_corr).collect()
            };
            let mut inv_norm_u = vec![0.0_f64; dim];
            let mut inv_norm_v = vec![0.0_f64; dim];
            let mut valid_col = vec![false; dim];
            if n_corr == n {
                for j in 0..dim {
                    let nu = norm_u_sq[j].sqrt();
                    let nv = norm_v_sq[j].sqrt();
                    if nu.is_finite() && nu > 1e-12 && nv.is_finite() && nv > 1e-12 {
                        inv_norm_u[j] = nu.recip();
                        inv_norm_v[j] = nv.recip();
                        valid_col[j] = true;
                    }
                }
            } else {
                let mut su = vec![0.0_f64; dim];
                let mut sv = vec![0.0_f64; dim];
                for &r in &corr_rows {
                    let wr = &w_flat[r * dim..(r + 1) * dim];
                    let gr = &g_flat[r * dim..(r + 1) * dim];
                    for j in 0..dim {
                        su[j] += wr[j] * wr[j];
                        sv[j] += gr[j] * gr[j];
                    }
                }
                for j in 0..dim {
                    let nu = su[j].sqrt();
                    let nv = sv[j].sqrt();
                    if nu.is_finite() && nu > 1e-12 && nv.is_finite() && nv > 1e-12 {
                        inv_norm_u[j] = nu.recip();
                        inv_norm_v[j] = nv.recip();
                        valid_col[j] = true;
                    }
                }
            }

            let u_hat = Mat::from_fn(n_corr, dim, |ri, c| {
                w_flat[corr_rows[ri] * dim + c] * inv_norm_u[c]
            });
            let v_hat = Mat::from_fn(n_corr, dim, |ri, c| {
                g_flat[corr_rows[ri] * dim + c] * inv_norm_v[c]
            });

            let mut tile_u = Mat::zeros(CORR_TILE.min(dim), CORR_TILE.min(dim));
            let mut tile_v = Mat::zeros(CORR_TILE.min(dim), CORR_TILE.min(dim));

            let mut bi = 0;
            while bi < dim {
                let ni = (dim - bi).min(CORR_TILE);
                let u_bi = u_hat.submatrix(0, bi, n_corr, ni);
                let v_bi = v_hat.submatrix(0, bi, n_corr, ni);
                let mut bj = bi;
                while bj < dim {
                    let nj = (dim - bj).min(CORR_TILE);
                    let u_bj = u_hat.submatrix(0, bj, n_corr, nj);
                    let v_bj = v_hat.submatrix(0, bj, n_corr, nj);

                    let mut tu = tile_u.submatrix_mut(0, 0, ni, nj);
                    let mut tv = tile_v.submatrix_mut(0, 0, ni, nj);
                    if bi == bj {
                        tri_matmul::matmul(
                            tu.as_mut(),
                            BlockStructure::TriangularLower,
                            faer::Accum::Replace,
                            u_bi.transpose(),
                            BlockStructure::Rectangular,
                            u_bi,
                            BlockStructure::Rectangular,
                            1.0,
                            faer::Par::Seq,
                        );
                        tri_matmul::matmul(
                            tv.as_mut(),
                            BlockStructure::TriangularLower,
                            faer::Accum::Replace,
                            v_bi.transpose(),
                            BlockStructure::Rectangular,
                            v_bi,
                            BlockStructure::Rectangular,
                            1.0,
                            faer::Par::Seq,
                        );
                    } else {
                        faer::linalg::matmul::matmul(
                            tu.as_mut(),
                            faer::Accum::Replace,
                            u_bi.transpose(),
                            u_bj,
                            1.0,
                            faer::Par::Seq,
                        );
                        faer::linalg::matmul::matmul(
                            tv.as_mut(),
                            faer::Accum::Replace,
                            v_bi.transpose(),
                            v_bj,
                            1.0,
                            faer::Par::Seq,
                        );
                    }
                    simd::vzeroupper();

                    for li in 0..ni {
                        let i = bi + li;
                        if !valid_col[i] {
                            continue;
                        }
                        let lj_start = if bi == bj { li + 1 } else { 0 };
                        for lj in lj_start..nj {
                            let j = bj + lj;
                            if !valid_col[j] {
                                continue;
                            }
                            let (ru, rv) = if bi == bj {
                                (tu[(lj, li)], tv[(lj, li)])
                            } else {
                                (tu[(li, lj)], tv[(li, lj)])
                            };
                            if ru.is_finite()
                                && rv.is_finite()
                                && ru.abs() > corr_thresh
                                && rv.abs() > corr_thresh
                                && ru * rv < 0.0
                            {
                                edges.push((ru.abs() + rv.abs(), i, j));
                            }
                        }
                    }
                    bj += CORR_TILE;
                }
                bi += CORR_TILE;
            }
        } else {
            // O(n_corr * 32 * dim) column-major local-band correlation scan for `d > 2048`:
            // eliminates the adjacent/local-band correlation cliff without `O(d^2)` memory (long-
            // range non-local pairs with `|i - j| > 32` remain out of band and are left to the
            // balanced low-rank residual factor).
            let n_corr = n.min(128);
            let corr_rows: Vec<usize> = (0..n_corr).map(|k| (k * n) / n_corr).collect();
            let mut u_cols = vec![0.0_f64; dim * n_corr];
            let mut v_cols = vec![0.0_f64; dim * n_corr];
            let mut valid_col = vec![false; dim];
            for (ri, &r) in corr_rows.iter().enumerate() {
                let wr = &w_flat[r * dim..(r + 1) * dim];
                let gr = &g_flat[r * dim..(r + 1) * dim];
                for j in 0..dim {
                    u_cols[j * n_corr + ri] = wr[j];
                    v_cols[j * n_corr + ri] = gr[j];
                }
            }
            for j in 0..dim {
                let uc = &mut u_cols[j * n_corr..(j + 1) * n_corr];
                let vc = &mut v_cols[j * n_corr..(j + 1) * n_corr];
                let nu = norm_sq_slice(uc).sqrt();
                let nv = norm_sq_slice(vc).sqrt();
                if nu.is_finite() && nu > 1e-12 && nv.is_finite() && nv > 1e-12 {
                    let inv_u = nu.recip();
                    let inv_v = nv.recip();
                    for x in uc.iter_mut() {
                        *x *= inv_u;
                    }
                    for x in vc.iter_mut() {
                        *x *= inv_v;
                    }
                    valid_col[j] = true;
                }
            }
            for i in 0..dim {
                if !valid_col[i] {
                    continue;
                }
                let ui = &u_cols[i * n_corr..(i + 1) * n_corr];
                let vi = &v_cols[i * n_corr..(i + 1) * n_corr];
                let j_end = (i + 1 + HIGH_DIM_BAND_HALF_WIDTH).min(dim);
                for j in (i + 1)..j_end {
                    if !valid_col[j] {
                        continue;
                    }
                    let ru = simd::dot(ui, &u_cols[j * n_corr..(j + 1) * n_corr]);
                    let rv = simd::dot(vi, &v_cols[j * n_corr..(j + 1) * n_corr]);
                    if ru.is_finite()
                        && rv.is_finite()
                        && ru.abs() > corr_thresh
                        && rv.abs() > corr_thresh
                        && ru * rv < 0.0
                    {
                        edges.push((ru.abs() + rv.abs(), i, j));
                    }
                }
            }
        }

        // Greedy union-find grouping of strongest Fisher-coherent edges into disjoint blocks (b <= 12).
        edges.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
        });

        let mut parent: Vec<usize> = (0..dim).collect();
        let mut comp_size = vec![1_usize; dim];
        let find_root = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        };
        for &(_score, i, j) in &edges {
            let ri = find_root(&mut parent, i);
            let rj = find_root(&mut parent, j);
            if ri != rj && comp_size[ri] + comp_size[rj] <= MAX_SPD_BLOCK_SIZE {
                let (lo, hi) = if ri < rj { (ri, rj) } else { (rj, ri) };
                parent[hi] = lo;
                comp_size[lo] += comp_size[hi];
                comp_size[hi] = 0;
            }
        }

        let mut comp_members: Vec<Vec<usize>> = vec![Vec::new(); dim];
        for i in 0..dim {
            let r = find_root(&mut parent, i);
            if comp_size[r] >= 2 {
                comp_members[r].push(i);
            }
        }

        let mut blocks: Vec<SpdBlock> = Vec::new();
        for mut members in comp_members {
            if members.len() < 2 {
                continue;
            }
            members.sort_unstable();
            if let Some(blk) = fit_spd_block_fisher_geom_mean(&w_flat, &g_flat, n, dim, members) {
                blocks.push(blk);
            }
        }

        // Block-whiten residuals: u_tilde = L_blk^{-1} u, v_tilde = L_blk^T v.
        if !blocks.is_empty() {
            for row_idx in 0..n {
                let w_row = &mut w_flat[row_idx * dim..(row_idx + 1) * dim];
                let g_row = &mut g_flat[row_idx * dim..(row_idx + 1) * dim];
                for blk in &blocks {
                    blk.apply_rt_in_place(w_row);
                    blk.apply_lt_in_place(g_row);
                }
            }
        }

        let mut sum_sq_w = 0.0_f64;
        let mut sum_sq_g = 0.0_f64;
        for row_idx in 0..n {
            sum_sq_w += norm_sq_slice(&w_flat[row_idx * dim..(row_idx + 1) * dim]);
            sum_sq_g += norm_sq_slice(&g_flat[row_idx * dim..(row_idx + 1) * dim]);
        }
        let tr_w = sum_sq_w / denom;
        let tr_g = sum_sq_g / denom;

        let lr_cap = if apply_dplr_rank_budget {
            let dim_u32 = u32::try_from(dim).unwrap_or(u32::MAX);
            let n_u32 = u32::try_from(n).unwrap_or(u32::MAX);
            let max_u32 = u32::try_from(max_rank).unwrap_or(u32::MAX);
            numenomics_kernels::v06_schedule::v06_dplr_rank_budget(dim_u32, n_u32, max_u32) as usize
        } else {
            max_rank
        };
        let (kept_basis, kept_delta) = if lr_cap > 0 && tr_w.is_finite() && tr_w > 1e-18 {
            fit_low_rank_from_whitened(
                &w_flat,
                &g_flat,
                true,
                tr_w,
                tr_g,
                n,
                dim,
                lr_cap,
                apply_dplr_rank_budget,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        if blocks.is_empty() && kept_basis.is_empty() {
            base
        } else {
            Self::from_parts_with_blocks(&base.inv_mass_diag, blocks, kept_basis, &kept_delta)
        }
    }
}

/// Center, leverage-winsorize positions, and diagonal-whiten paired `(positions, grads)` rows
/// indexed by `valid_idx`, returning `(w_flat, g_flat, norm_u_sq, norm_v_sq)`.
#[allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names
)]
fn prepare_whitened_history_with_norms(
    positions: &[Vec<f64>],
    grads: &[Vec<f64>],
    valid_idx: &[usize],
    base: &LowRankDiagMetric,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let dim = base.dim();
    let n = valid_idx.len();
    let n_f = n as f64;
    let inv_n = 1.0 / n_f;

    let mut q_bounds: Vec<Option<(f64, f64)>> = vec![None; dim];
    let mut any_q_bounds = false;
    let mut mean_q = vec![0.0_f64; dim];
    let mut mean_g = vec![0.0_f64; dim];
    for &t in valid_idx {
        let q = &positions[t][..dim];
        let g = &grads[t][..dim];
        for j in 0..dim {
            mean_q[j] += q[j];
            mean_g[j] += g[j];
        }
    }
    for j in 0..dim {
        mean_q[j] *= inv_n;
        mean_g[j] *= inv_n;
    }

    let mut m2_q = vec![0.0_f64; dim];
    let mut max_sq_q = vec![0.0_f64; dim];
    for &t in valid_idx {
        let q = &positions[t][..dim];
        for j in 0..dim {
            let d = q[j] - mean_q[j];
            let sq = d * d;
            m2_q[j] += sq;
            if sq > max_sq_q[j] {
                max_sq_q[j] = sq;
            }
        }
    }
    let thresh = 0.5 * ((n_f - 1.0) / n_f);
    let mut val_buf = Vec::new();
    let mut dev_buf = Vec::new();
    for j in 0..dim {
        if mean_q[j].is_finite() && (!m2_q[j].is_finite() || max_sq_q[j] > thresh * m2_q[j]) {
            if val_buf.is_empty() {
                val_buf.resize(n, 0.0_f64);
            }
            for (i, &t) in valid_idx.iter().enumerate() {
                val_buf[i] = positions[t][j];
            }
            if let Some((lo, hi)) = robust_winsorize_bounds(&mut val_buf, &mut dev_buf) {
                q_bounds[j] = Some((lo, hi));
                any_q_bounds = true;
                let mut sum_c = 0.0_f64;
                for &v in &val_buf {
                    sum_c += v.clamp(lo, hi);
                }
                mean_q[j] = sum_c * inv_n;
            }
        }
    }

    let mut w_flat = vec![0.0_f64; n * dim];
    let mut g_flat = vec![0.0_f64; n * dim];
    let mut norm_u_sq = vec![0.0_f64; dim];
    let mut norm_v_sq = vec![0.0_f64; dim];
    let sqrt_mass = &base.sqrt_mass[..dim];
    let sqrt_inv_mass = &base.sqrt_inv_mass[..dim];

    for (row_idx, &t) in valid_idx.iter().enumerate() {
        let q = &positions[t][..dim];
        let g = &grads[t][..dim];
        let w_row = &mut w_flat[row_idx * dim..(row_idx + 1) * dim];
        let g_row = &mut g_flat[row_idx * dim..(row_idx + 1) * dim];
        if any_q_bounds {
            for j in 0..dim {
                let qj = match q_bounds[j] {
                    Some((lo, hi)) => q[j].clamp(lo, hi),
                    None => q[j],
                };
                let u = (qj - mean_q[j]) * sqrt_mass[j];
                let v = (g[j] - mean_g[j]) * sqrt_inv_mass[j];
                w_row[j] = u;
                g_row[j] = v;
                norm_u_sq[j] += u * u;
                norm_v_sq[j] += v * v;
            }
        } else {
            for j in 0..dim {
                let u = (q[j] - mean_q[j]) * sqrt_mass[j];
                let v = (g[j] - mean_g[j]) * sqrt_inv_mass[j];
                w_row[j] = u;
                g_row[j] = v;
                norm_u_sq[j] += u * u;
                norm_v_sq[j] += v * v;
            }
        }
    }

    (w_flat, g_flat, norm_u_sq, norm_v_sq)
}

fn symmetrize_mat_in_place(m: &mut Mat<f64>) {
    let d = m.nrows();
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = f64::midpoint(m[(i, j)], m[(j, i)]);
            m[(i, j)] = avg;
            m[(j, i)] = avg;
        }
    }
}

pub(super) fn all_finite_mat(m: &Mat<f64>) -> bool {
    let rows = m.nrows();
    let cols = m.ncols();
    for j in 0..cols {
        for i in 0..rows {
            if !m[(i, j)].is_finite() {
                return false;
            }
        }
    }
    true
}

/// Sequential (`Par::Seq`) self-adjoint eigendecomposition with D&C threshold lowered to 32.
fn sym_evd_seq(mat: &Mat<f64>) -> Option<(Vec<f64>, Mat<f64>)> {
    let n = mat.nrows();
    if n == 0 {
        return Some((Vec::new(), Mat::zeros(0, 0)));
    }
    let mut params = <SelfAdjointEvdParams as Auto<f64>>::auto();
    params.recursion_threshold = 32;
    let spec: Spec<SelfAdjointEvdParams, f64> = params.into();
    let mut s = Diag::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        n,
        ComputeEigenvectors::Yes,
        Par::Seq,
        spec,
    ));
    let res = self_adjoint_evd(
        mat.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        spec,
    );
    simd::vzeroupper();
    res.ok()?;
    let s_col = s.column_vector();
    let mut vals = Vec::with_capacity(n);
    for k in 0..n {
        let v = s_col[k];
        if !v.is_finite() {
            return None;
        }
        vals.push(v);
    }
    if !all_finite_mat(&u) {
        return None;
    }
    Some((vals, u))
}

/// Lower-triangular Cholesky factorization `A = L L^T` with explicit `faer::Par::Seq`
/// (avoiding `faer::get_global_parallelism()` inside outer Rayon chain/particle loops).
fn chol_lower_seq(mat: &Mat<f64>) -> Option<Mat<f64>> {
    let n = mat.nrows();
    if n != mat.ncols() {
        return None;
    }
    if n == 0 {
        return Some(Mat::zeros(0, 0));
    }
    let mut l = mat.clone();
    let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
        n,
        Par::Seq,
        Spec::default(),
    ));
    let res = cholesky_in_place(
        l.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    );
    simd::vzeroupper();
    res.ok()?;
    for j in 0..n {
        for i in 0..j {
            l[(i, j)] = 0.0;
        }
    }
    Some(l)
}

fn mirror_lower_mat_in_place(m: &mut Mat<f64>) {
    let d = m.nrows();
    for j in 0..d {
        for i in (j + 1)..d {
            m[(j, i)] = m[(i, j)];
        }
    }
}

fn reconstruct_sym_from_evd(u_mat: faer::MatRef<'_, f64>, weights: &[f64]) -> Mat<f64> {
    let d = weights.len();
    let mut u_scaled = Mat::zeros(d, d);
    for (k, &wk) in weights.iter().enumerate() {
        for i in 0..d {
            u_scaled[(i, k)] = u_mat[(i, k)] * wk;
        }
    }
    let mut out = Mat::zeros(d, d);
    tri_matmul::matmul(
        out.as_mut(),
        BlockStructure::TriangularLower,
        faer::Accum::Replace,
        u_scaled.as_ref(),
        BlockStructure::Rectangular,
        u_mat.transpose(),
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
    simd::vzeroupper();
    mirror_lower_mat_in_place(&mut out);
    out
}

fn sym_sandwich_faer(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let d = a.nrows();
    let mut tmp = Mat::zeros(d, d);
    let mut out = Mat::zeros(d, d);
    faer::linalg::matmul::matmul(
        tmp.as_mut(),
        faer::Accum::Replace,
        a.as_ref(),
        b.as_ref(),
        1.0,
        Par::Seq,
    );
    tri_matmul::matmul(
        out.as_mut(),
        BlockStructure::TriangularLower,
        faer::Accum::Replace,
        tmp.as_ref(),
        BlockStructure::Rectangular,
        a.as_ref(),
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
    simd::vzeroupper();
    mirror_lower_mat_in_place(&mut out);
    out
}

/// Compute the SPD matrix geometric mean `M = C_q # C_g^{-1}` solving `M C_g M = C_q`.
///
/// Uses the Cholesky congruence identity (`Cascade.Transforms.FisherCongruence`):
/// factoring `C_q = L_q L_q^T`, forming `S = L_q^T C_g L_q = U diag(s) U^T`, setting
/// `B = L_q U diag(s^{-1/4})`, and returning `M = B B^T = L_q S^{-1/2} L_q^T`.
/// Falls back to the symmetric-square-root EVD formula if `C_q` is near-singular or
/// Cholesky fails.
pub(super) fn spd_fisher_geom_mean(c_q: &Mat<f64>, c_g: &Mat<f64>) -> Option<Mat<f64>> {
    let d = c_q.nrows();
    if d == 0 {
        return Some(Mat::zeros(0, 0));
    }
    if let Some(l_q_mat) = chol_lower_seq(c_q) {
        let l_q = l_q_mat.as_ref();
        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;
        for i in 0..d {
            let v = l_q[(i, i)];
            if !v.is_finite() || v <= 0.0 {
                min_diag = 0.0;
                break;
            }
            min_diag = min_diag.min(v);
            max_diag = max_diag.max(v);
        }
        // Use Cholesky congruence when L_q is well-conditioned (cond(C_q) <= ~1e12);
        // otherwise fall through to the spectral-clamping EVD fallback below.
        if min_diag > 0.0 && max_diag.is_finite() && min_diag > 1e-6 * max_diag {
            // T1 = C_g * L_q (lower-triangular RHS), then S = L_q^T * T1 (symmetric lower).
            let mut t1 = Mat::<f64>::zeros(d, d);
            tri_matmul::matmul(
                t1.as_mut(),
                BlockStructure::Rectangular,
                faer::Accum::Replace,
                c_g.as_ref(),
                BlockStructure::Rectangular,
                l_q,
                BlockStructure::TriangularLower,
                1.0,
                Par::Seq,
            );
            let mut s_mat = Mat::<f64>::zeros(d, d);
            tri_matmul::matmul(
                s_mat.as_mut(),
                BlockStructure::TriangularLower,
                faer::Accum::Replace,
                l_q.transpose(),
                BlockStructure::TriangularUpper,
                t1.as_ref(),
                BlockStructure::Rectangular,
                1.0,
                Par::Seq,
            );
            mirror_lower_mat_in_place(&mut s_mat);
            if all_finite_mat(&s_mat)
                && let Some((s_vals, u_s)) = sym_evd_seq(&s_mat)
            {
                // W = U_s * diag(s^{-1/4}), B = L_q * W, M = B * B^T.
                let mut w_mat = Mat::<f64>::zeros(d, d);
                for (k, &sk) in s_vals.iter().enumerate() {
                    let scale = sk.max(1e-8).sqrt().sqrt().recip();
                    for i in 0..d {
                        w_mat[(i, k)] = u_s[(i, k)] * scale;
                    }
                }
                let mut b_mat = Mat::<f64>::zeros(d, d);
                tri_matmul::matmul(
                    b_mat.as_mut(),
                    BlockStructure::Rectangular,
                    faer::Accum::Replace,
                    l_q,
                    BlockStructure::TriangularLower,
                    w_mat.as_ref(),
                    BlockStructure::Rectangular,
                    1.0,
                    Par::Seq,
                );
                let mut m_mat = Mat::<f64>::zeros(d, d);
                tri_matmul::matmul(
                    m_mat.as_mut(),
                    BlockStructure::TriangularLower,
                    faer::Accum::Replace,
                    b_mat.as_ref(),
                    BlockStructure::Rectangular,
                    b_mat.transpose(),
                    BlockStructure::Rectangular,
                    1.0,
                    Par::Seq,
                );
                mirror_lower_mat_in_place(&mut m_mat);
                if all_finite_mat(&m_mat) {
                    return Some(m_mat);
                }
            }
        }
    }

    // Safe EVD fallback for near-singular / ill-conditioned C_q.
    let (s_q, u_q) = sym_evd_seq(c_q)?;
    let w_q: Vec<f64> = s_q.iter().map(|&v| v.max(1e-8).sqrt()).collect();
    let cq_half = reconstruct_sym_from_evd(u_q.as_ref(), &w_q);
    let t_mat = sym_sandwich_faer(&cq_half, c_g);
    if !all_finite_mat(&t_mat) {
        return None;
    }
    let (s_t, u_t) = sym_evd_seq(&t_mat)?;
    let w_t: Vec<f64> = s_t.iter().map(|&v| v.max(1e-8).sqrt().recip()).collect();
    let t_inv_half = reconstruct_sym_from_evd(u_t.as_ref(), &w_t);
    let m_inv_raw = sym_sandwich_faer(&cq_half, &t_inv_half);
    all_finite_mat(&m_inv_raw).then_some(m_inv_raw)
}

/// Shared low-rank Fisher subspace extraction on pre-whitened `(w_flat, g_flat)` rows.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn fit_low_rank_from_whitened(
    w_flat: &[f64],
    g_flat: &[f64],
    has_grads: bool,
    tr_w: f64,
    tr_g: f64,
    n: usize,
    dim: usize,
    max_directions: usize,
    balanced_rank_budget: bool,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    if max_directions == 0 || n < 2 || dim == 0 {
        return (Vec::new(), Vec::new());
    }
    let n_f = n as f64;
    let denom = n_f - 1.0;

    // Extract top whitened position directions (large variance) and whitened gradient
    // directions (stiff / high curvature) via O(n k d) block power iteration, keeping
    // the candidate subspace <= dim / 2 so the residual bulk scale stays well-estimated.
    let dim_frac_cap = if balanced_rank_budget {
        dim / 4
    } else {
        dim / 8
    };
    let sample_cap = if balanced_rank_budget { n / 10 } else { n / 15 };
    let min_floor = 4.min(max_directions);
    let max_cand = max_directions
        .min(dim_frac_cap.clamp(min_floor, max_directions))
        .min(sample_cap.max(min_floor))
        .min((dim / 2).max(1));
    let r_grad_cap = if has_grads && tr_g.is_finite() && tr_g > 1e-18 {
        let g_floor = 2.min(max_cand);
        if balanced_rank_budget {
            (max_cand / 2).max(g_floor).min(max_cand)
        } else {
            (max_cand / 3).max(g_floor).min(max_cand / 2).min(max_cand)
        }
    } else {
        0
    };
    let r_pos = (max_cand - r_grad_cap).min(n - 1);
    let pos_dirs = if r_pos > 0 {
        subspace_top_k(w_flat, n, dim, r_pos, 0x4C52_504F_535F_0001_u64)
    } else {
        Vec::new()
    };
    let grad_dirs = if r_grad_cap > 0 {
        let r_grad = r_grad_cap.min(n - 1);
        subspace_top_k(g_flat, n, dim, r_grad, 0x4C52_4752_4144_0002_u64)
    } else {
        Vec::new()
    };

    // Merge and double-orthonormalize candidate directions (capped at max_directions).
    let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(max_directions);
    for mut u in pos_dirs.into_iter().chain(grad_dirs) {
        if candidates.len() >= max_directions {
            break;
        }
        for _pass in 0..2 {
            for prev in &candidates {
                let proj = simd::dot(&u, prev);
                axpy_slice(&mut u, -proj, prev);
            }
        }
        let norm = norm_sq_slice(&u).sqrt();
        if norm.is_finite() && norm > 1e-3 {
            let inv_norm = norm.recip();
            for ui in &mut u {
                *ui *= inv_norm;
            }
            candidates.push(u);
        }
    }
    if candidates.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Compute directional whitened position and score variances in two single-pass GEMMs
    // (reading `w_flat` and `g_flat` once instead of `k_cand` times).
    let k_cand = candidates.len();
    let mut v_w = vec![0.0_f64; k_cand];
    let mut v_g = vec![0.0_f64; k_cand];
    let u_mat = Mat::from_fn(dim, k_cand, |c, m| candidates[m][c]);
    let w_view = faer::MatRef::from_row_major_slice(w_flat, n, dim);
    let mut proj_w = Mat::zeros(n, k_cand);
    faer::linalg::matmul::matmul(
        proj_w.as_mut(),
        faer::Accum::Replace,
        w_view,
        u_mat.as_ref(),
        1.0,
        faer::Par::Seq,
    );
    simd::vzeroupper();
    for m in 0..k_cand {
        let mut acc_w = 0.0_f64;
        for row_idx in 0..n {
            let p = proj_w[(row_idx, m)];
            acc_w += p * p;
        }
        v_w[m] = acc_w / denom;
    }
    let proj_g_opt = if has_grads {
        let g_view = faer::MatRef::from_row_major_slice(g_flat, n, dim);
        let mut proj_g = Mat::zeros(n, k_cand);
        faer::linalg::matmul::matmul(
            proj_g.as_mut(),
            faer::Accum::Replace,
            g_view,
            u_mat.as_ref(),
            1.0,
            faer::Par::Seq,
        );
        simd::vzeroupper();
        for m in 0..k_cand {
            let mut acc_g = 0.0_f64;
            for row_idx in 0..n {
                let p = proj_g[(row_idx, m)];
                acc_g += p * p;
            }
            v_g[m] = acc_g / denom;
        }
        Some(proj_g)
    } else {
        None
    };

    // Estimate residual bulk scale orthogonal to the candidate subspace so directional
    // ratios measure true anisotropy relative to the ambient diagonal bulk.
    let rem_dim = dim.saturating_sub(k_cand);
    let (bulk_w, bulk_g) = if rem_dim > 0 {
        let rem_w = (tr_w - v_w.iter().sum::<f64>()) / (rem_dim as f64);
        let rem_g = if has_grads {
            (tr_g - v_g.iter().sum::<f64>()) / (rem_dim as f64)
        } else {
            1.0
        };
        (
            if rem_w.is_finite() && rem_w > 1e-12 {
                rem_w
            } else {
                1.0
            },
            if rem_g.is_finite() && rem_g > 1e-12 {
                rem_g
            } else {
                1.0
            },
        )
    } else {
        (1.0, 1.0)
    };

    let mp_edge = (1.0 + (dim as f64 / n_f).sqrt()).powi(2);

    // When gradients are available, compute the exact small subspace matrix geometric mean
    // `A = C^{1/2} (C^{1/2} G C^{1/2})^{-1/2} C^{1/2}` on the orthonormal candidate subspace `U`
    // (`C = U^T C_q U / bulk_w`, `G = U^T C_g U / bulk_g`) instead of discarding coupled
    // directions where scalar position and inverse-score thresholds disagree.
    if let Some(proj_g) = proj_g_opt {
        let mut c_sub = Mat::zeros(k_cand, k_cand);
        let mut g_sub = Mat::zeros(k_cand, k_cand);
        faer::linalg::matmul::matmul(
            c_sub.as_mut(),
            faer::Accum::Replace,
            proj_w.transpose(),
            proj_w.as_ref(),
            (denom * bulk_w).recip(),
            faer::Par::Seq,
        );
        faer::linalg::matmul::matmul(
            g_sub.as_mut(),
            faer::Accum::Replace,
            proj_g.transpose(),
            proj_g.as_ref(),
            (denom * bulk_g).recip(),
            faer::Par::Seq,
        );
        simd::vzeroupper();
        symmetrize_mat_in_place(&mut c_sub);
        symmetrize_mat_in_place(&mut g_sub);
        if all_finite_mat(&c_sub) && all_finite_mat(&g_sub) {
            let ridge = ((k_cand as f64) / ((n + k_cand) as f64)).clamp(1e-4, 0.40);
            let keep = 1.0 - ridge;
            for i in 0..k_cand {
                for j in 0..k_cand {
                    c_sub[(i, j)] *= keep;
                    g_sub[(i, j)] *= keep;
                }
                c_sub[(i, i)] += ridge;
                g_sub[(i, i)] += ridge;
            }
            if let Some(a_mat) = spd_fisher_geom_mean(&c_sub, &g_sub)
                && let Some((s_a, u_a)) = sym_evd_seq(&a_mat)
            {
                let v_a = u_a.as_ref();
                let w_shrink = n_f / (n_f + (2.0 * (k_cand as f64)).max(10.0));
                let high_rank_thresh = if balanced_rank_budget && n >= 256 {
                    24
                } else {
                    6
                };
                let mut kept_basis: Vec<Vec<f64>> = Vec::with_capacity(k_cand);
                let mut kept_delta: Vec<f64> = Vec::with_capacity(k_cand);
                let mut order: Vec<usize> = (0..k_cand).collect();
                order.sort_by(|&a, &b| {
                    let da = s_a[a].max(1e-12).ln().abs();
                    let db = s_a[b].max(1e-12).ln().abs();
                    db.total_cmp(&da)
                });
                for idx in order {
                    let raw_lam = s_a[idx];
                    if !raw_lam.is_finite() || raw_lam <= 0.0 {
                        continue;
                    }
                    let high_rank = kept_basis.len() >= high_rank_thresh;
                    let base_coh = if balanced_rank_budget && !high_rank {
                        1.35_f64
                    } else if high_rank {
                        2.0_f64
                    } else {
                        1.5_f64
                    };
                    let mp_factor = if balanced_rank_budget { 0.65 } else { 0.85 };
                    let coh = base_coh.max(mp_factor * mp_edge);
                    // Directional Fisher coherence check: accept an eigenvector only if
                    // position variance and inverse gradient variance agree in direction.
                    let mut r_c = 0.0_f64;
                    let mut g_quad = 0.0_f64;
                    for i in 0..k_cand {
                        let vi = v_a[(i, idx)];
                        let mut ci = 0.0_f64;
                        let mut gi = 0.0_f64;
                        for j in 0..k_cand {
                            let vj = v_a[(j, idx)];
                            ci += c_sub[(i, j)] * vj;
                            gi += g_sub[(i, j)] * vj;
                        }
                        r_c += vi * ci;
                        g_quad += vi * gi;
                    }
                    let r_g = g_quad.max(1e-12).recip();
                    let coherent = r_c.is_finite()
                        && r_g.is_finite()
                        && ((r_c > coh && r_g > coh) || (r_c < coh.recip() && r_g < coh.recip()));
                    // Shrink incoherent directions toward 1.0 (filtered out by deadband).
                    let lam = if coherent {
                        (w_shrink * raw_lam.ln()).exp()
                    } else {
                        1.0
                    };
                    let dead_hi = if high_rank {
                        2.5_f64.max(mp_edge)
                    } else {
                        1.65_f64.max(0.75 * mp_edge)
                    };
                    let dead_lo = dead_hi.recip();
                    if !lam.is_finite() || (dead_lo..=dead_hi).contains(&lam) {
                        continue;
                    }
                    let mut u_rot = vec![0.0_f64; dim];
                    for m in 0..k_cand {
                        axpy_slice(&mut u_rot, v_a[(m, idx)], &candidates[m]);
                    }
                    let norm = norm_sq_slice(&u_rot).sqrt();
                    if norm.is_finite() && norm > 1e-6 {
                        let inv_norm = norm.recip();
                        for ui in &mut u_rot {
                            *ui *= inv_norm;
                        }
                        let clamped = lam.clamp(LOW_RANK_EIG_MIN, LOW_RANK_EIG_MAX);
                        kept_basis.push(u_rot);
                        kept_delta.push(clamped - 1.0);
                    }
                }
                return (kept_basis, kept_delta);
            }
        }
        return (Vec::new(), Vec::new());
    }

    let w_shrink = n_f / (n_f + (dim as f64).max(10.0));
    let mut kept_basis: Vec<Vec<f64>> = Vec::with_capacity(k_cand);
    let mut kept_delta: Vec<f64> = Vec::with_capacity(k_cand);
    for (m, u) in candidates.into_iter().enumerate() {
        let high_rank = kept_basis.len() >= 6;
        let raw_lam = if v_w[m].is_finite() && v_w[m] > 1e-15 {
            v_w[m] / bulk_w
        } else {
            continue;
        };

        if !raw_lam.is_finite() || raw_lam <= 0.0 {
            continue;
        }
        let lam = (w_shrink * raw_lam.ln()).exp();
        let dead_hi = (if high_rank { 3.0_f64 } else { 2.0_f64 }).max(mp_edge);
        let dead_lo = dead_hi.recip();
        if lam.is_finite() && !(dead_lo..=dead_hi).contains(&lam) {
            let clamped = lam.clamp(0.05, 20.0);
            kept_basis.push(u);
            kept_delta.push(clamped - 1.0);
        }
    }

    (kept_basis, kept_delta)
}

/// Small `b x b` (`b <= 12`) symmetric sandwich product `A * B * A` for symmetric `A, B`.
fn small_sym_sandwich(a: &[f64], b_mat: &[f64], b: usize) -> Vec<f64> {
    let mut tmp = vec![0.0_f64; b * b];
    for i in 0..b {
        for j in 0..b {
            let mut sum = 0.0_f64;
            for k in 0..b {
                sum += a[i * b + k] * b_mat[k * b + j];
            }
            tmp[i * b + j] = sum;
        }
    }
    let mut out = vec![0.0_f64; b * b];
    for i in 0..b {
        for j in i..b {
            let mut sum = 0.0_f64;
            for k in 0..b {
                sum += tmp[i * b + k] * a[k * b + j];
            }
            out[i * b + j] = sum;
            out[j * b + i] = sum;
        }
    }
    out
}

/// Fit one regularized `b x b` (`2 <= b <= 12`) Fisher geometric-mean SPD block
/// `M_B^{-1} = C_q^{1/2} (C_q^{1/2} C_g C_q^{1/2})^{-1/2} C_q^{1/2}`, shrunk smoothly
/// toward `I_b` by `n / (n + 2 b)` in log-eigenvalue space with eigenvalues clamped to `[0.05, 20.0]`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn fit_spd_block_fisher_geom_mean(
    u_flat: &[f64],
    v_flat: &[f64],
    n: usize,
    dim: usize,
    indices: Vec<usize>,
) -> Option<SpdBlock> {
    let b = indices.len();
    if !(2..=MAX_SPD_BLOCK_SIZE).contains(&b) || n < 2 {
        return None;
    }
    let denom = (n - 1) as f64;
    let mut c_q = vec![0.0_f64; b * b];
    let mut c_g = vec![0.0_f64; b * b];
    for row in 0..n {
        let u_row = &u_flat[row * dim..(row + 1) * dim];
        let v_row = &v_flat[row * dim..(row + 1) * dim];
        for r in 0..b {
            let ur = u_row[indices[r]];
            let vr = v_row[indices[r]];
            for c in r..b {
                c_q[r * b + c] += ur * u_row[indices[c]];
                c_g[r * b + c] += vr * v_row[indices[c]];
            }
        }
    }
    for r in 0..b {
        for c in r..b {
            let vq = c_q[r * b + c] / denom;
            let vg = c_g[r * b + c] / denom;
            c_q[r * b + c] = vq;
            c_q[c * b + r] = vq;
            c_g[r * b + c] = vg;
            c_g[c * b + r] = vg;
        }
    }
    if !all_finite(&c_q) || !all_finite(&c_g) {
        return None;
    }

    // C_q^{1/2}
    let (evals_q, evecs_q) = symmetric_jacobi_eigen(c_q, b);
    let mut cq_half = vec![0.0_f64; b * b];
    for k in 0..b {
        let s = evals_q[k].max(1e-8).sqrt();
        let ev = &evecs_q[k];
        for i in 0..b {
            for j in i..b {
                let inc = s * ev[i] * ev[j];
                cq_half[i * b + j] += inc;
                if i != j {
                    cq_half[j * b + i] += inc;
                }
            }
        }
    }

    // T = C_q^{1/2} C_g C_q^{1/2}, then T^{-1/2}
    let t_mat = small_sym_sandwich(&cq_half, &c_g, b);
    let (evals_t, evecs_t) = symmetric_jacobi_eigen(t_mat, b);
    let mut t_inv_half = vec![0.0_f64; b * b];
    for k in 0..b {
        let inv_s = evals_t[k].max(1e-8).sqrt().recip();
        let ev = &evecs_t[k];
        for i in 0..b {
            for j in i..b {
                let inc = inv_s * ev[i] * ev[j];
                t_inv_half[i * b + j] += inc;
                if i != j {
                    t_inv_half[j * b + i] += inc;
                }
            }
        }
    }

    // M_B^{-1} = C_q^{1/2} T^{-1/2} C_q^{1/2}
    let m_inv_raw = small_sym_sandwich(&cq_half, &t_inv_half, b);
    let (evals_m, evecs_m) = symmetric_jacobi_eigen(m_inv_raw, b);

    let n_f = n as f64;
    let w = n_f / (n_f + 2.0 * (b as f64));
    let mut max_dev = 0.0_f64;
    let mut a_blk = vec![0.0_f64; b * b];
    for k in 0..b {
        let raw_lam = evals_m[k].max(1e-8);
        let lam = (w * raw_lam.ln())
            .exp()
            .clamp(LOW_RANK_EIG_MIN, LOW_RANK_EIG_MAX);
        max_dev = max_dev.max((lam - 1.0).abs());
        let ev = &evecs_m[k];
        for i in 0..b {
            for j in i..b {
                let inc = lam * ev[i] * ev[j];
                a_blk[i * b + j] += inc;
                if i != j {
                    a_blk[j * b + i] += inc;
                }
            }
        }
    }
    if max_dev < 0.05 || !all_finite(&a_blk) {
        return None;
    }

    // Exact lower-triangular Cholesky A_B = L L^T.
    let mut l_mat = vec![0.0_f64; b * b];
    for i in 0..b {
        for j in 0..=i {
            let mut sum = a_blk[i * b + j];
            for k in 0..j {
                sum -= l_mat[i * b + k] * l_mat[j * b + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-12 {
                    return None;
                }
                l_mat[i * b + i] = sum.sqrt();
            } else {
                l_mat[i * b + j] = sum / l_mat[j * b + j];
            }
        }
    }

    SpdBlock::from_lower_cholesky(indices, &l_mat)
}

/// Symmetric eigendecomposition for small-to-medium `r x r` (`r <= 50`) matrices.
///
/// Dispatches to `numenomics_core::dense::symmetric_eigen` (Householder+QL) for `r < 32`,
/// `faer::linalg::evd::self_adjoint_evd` (`Par::Seq`) for `r >= 32`, and falls back to
/// classical Jacobi on non-finite inputs or solver failure.
///
/// Returns `(eigenvalues, eigenvectors_col_major)` sorted in descending eigenvalue order.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
pub(super) fn symmetric_jacobi_eigen(a: Vec<f64>, r: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    if r == 0 {
        return (Vec::new(), Vec::new());
    }
    if r == 1 {
        return (vec![a[0]], vec![vec![1.0]]);
    }
    if all_finite(&a) {
        if r < 32 {
            let mut m = vec![0.0_f64; r * r];
            for i in 0..r {
                m[i * r + i] = a[i * r + i];
                for j in 0..i {
                    let s = f64::midpoint(a[i * r + j], a[j * r + i]);
                    m[i * r + j] = s;
                    m[j * r + i] = s;
                }
            }
            let mut w = vec![0.0_f64; r];
            let mut v = vec![0.0_f64; r * r];
            let mut work = vec![0.0_f64; 2 * r];
            if numenomics_core::dense::symmetric_eigen(&mut m, &mut w, &mut v, &mut work)
                && all_finite(&w)
                && all_finite(&v)
            {
                let mut evals = Vec::with_capacity(r);
                let mut evecs = Vec::with_capacity(r);
                // `symmetric_eigen` returns eigenvalues in ascending order; reverse for descending.
                for col in (0..r).rev() {
                    evals.push(w[col]);
                    evecs.push(v[col * r..(col + 1) * r].to_vec());
                }
                return (evals, evecs);
            }
        } else {
            let mat = Mat::from_fn(r, r, |i, j| {
                if i >= j {
                    f64::midpoint(a[i * r + j], a[j * r + i])
                } else {
                    0.0
                }
            });
            if let Some((vals, u)) = sym_evd_seq(&mat) {
                let mut order: Vec<usize> = (0..r).collect();
                order.sort_by(|&i, &j| vals[j].total_cmp(&vals[i]));
                let mut evals = Vec::with_capacity(r);
                let mut evecs = Vec::with_capacity(r);
                for col in order {
                    evals.push(vals[col]);
                    let mut vec_col = Vec::with_capacity(r);
                    for row in 0..r {
                        vec_col.push(u[(row, col)]);
                    }
                    evecs.push(vec_col);
                }
                return (evals, evecs);
            }
        }
    }
    symmetric_jacobi_eigen_fallback(a, r)
}

#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn symmetric_jacobi_eigen_fallback(mut a: Vec<f64>, r: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut v = vec![0.0_f64; r * r];
    for i in 0..r {
        v[i * r + i] = 1.0;
    }

    let max_sweeps = 64 * r * r;
    for _ in 0..max_sweeps {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0_f64;
        for i in 0..r {
            for j in (i + 1)..r {
                let val = a[i * r + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
        let app = a[p * r + p];
        let aqq = a[q * r + q];
        let apq = a[p * r + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * r + p] = app - t * apq;
        a[q * r + q] = aqq + t * apq;
        a[p * r + q] = 0.0;
        a[q * r + p] = 0.0;

        for k in 0..r {
            if k != p && k != q {
                let akp = a[k * r + p];
                let akq = a[k * r + q];
                let new_kp = c * akp - s * akq;
                let new_kq = s * akp + c * akq;
                a[k * r + p] = new_kp;
                a[p * r + k] = new_kp;
                a[k * r + q] = new_kq;
                a[q * r + k] = new_kq;
            }
        }
        for k in 0..r {
            let vkp = v[k * r + p];
            let vkq = v[k * r + q];
            v[k * r + p] = c * vkp - s * vkq;
            v[k * r + q] = s * vkp + c * vkq;
        }
    }

    let mut order: Vec<usize> = (0..r).collect();
    order.sort_by(|&i, &j| a[j * r + j].total_cmp(&a[i * r + i]));

    let mut evals = Vec::with_capacity(r);
    let mut evecs = Vec::with_capacity(r);
    for col in order {
        evals.push(a[col * r + col]);
        let mut vec_col = Vec::with_capacity(r);
        for row in 0..r {
            vec_col.push(v[row * r + col]);
        }
        evecs.push(vec_col);
    }
    (evals, evecs)
}

/// Deterministic `O(n k d)` block power iteration + Rayleigh-Ritz top-`k` right singular
/// subspace of a flat row-major `n x dim` centered sample matrix `rows_flat`, without forming
/// `d x d` matrices or allocating inside power iterations.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn subspace_top_k(
    rows_flat: &[f64],
    n_rows: usize,
    dim: usize,
    top_k: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    if top_k == 0 || dim == 0 || n_rows < 2 {
        return Vec::new();
    }
    assert_eq!(rows_flat.len(), n_rows * dim);
    let r_work = (top_k + 2).min(dim).min(n_rows - 1);
    if r_work == 0 {
        return Vec::new();
    }

    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
    let mut q_basis = vec![0.0_f64; r_work * dim];
    let mut rank = 0_usize;
    let mut cand = vec![0.0_f64; dim];
    for _ in 0..r_work {
        for vi in &mut cand {
            *vi = rng.normal_f64();
        }
        for _pass in 0..2 {
            for prev_idx in 0..rank {
                let prev = &q_basis[prev_idx * dim..(prev_idx + 1) * dim];
                let proj = simd::dot(&cand, prev);
                axpy_slice(&mut cand, -proj, prev);
            }
        }
        let norm = norm_sq_slice(&cand).sqrt();
        if norm.is_finite() && norm > 1e-12 {
            let inv_norm = norm.recip();
            let dst = &mut q_basis[rank * dim..(rank + 1) * dim];
            for j in 0..dim {
                dst[j] = cand[j] * inv_norm;
            }
            rank += 1;
        }
    }
    if rank == 0 {
        return Vec::new();
    }
    q_basis.truncate(rank * dim);

    // 8 SIMD-accelerated block power iterations on (W^T W) via deterministic zero-copy `faer` GEMM.
    let w_mat = faer::MatRef::from_row_major_slice(rows_flat, n_rows, dim);
    let mut q_mat = Mat::from_fn(dim, rank, |c, j| q_basis[j * dim + c]);
    let mut z_mat = Mat::zeros(n_rows, rank);
    let mut y_mat = Mat::zeros(dim, rank);

    for _iter in 0..8 {
        // Z = W * Q  (n_rows x rank)
        faer::linalg::matmul::matmul(
            z_mat.as_mut(),
            faer::Accum::Replace,
            w_mat,
            q_mat.as_ref(),
            1.0,
            faer::Par::Seq,
        );
        // Y = W^T * Z  (dim x rank)
        faer::linalg::matmul::matmul(
            y_mat.as_mut(),
            faer::Accum::Replace,
            w_mat.transpose(),
            z_mat.as_ref(),
            1.0,
            faer::Par::Seq,
        );

        // Copy columns of Y into contiguous row-major `q_basis` and orthonormalize via double MGS.
        for j in 0..rank {
            let dst = &mut q_basis[j * dim..(j + 1) * dim];
            for c in 0..dim {
                dst[c] = y_mat[(c, j)];
            }
        }
        let mut ok_count = 0_usize;
        for col in 0..rank {
            let (accepted, rest) = q_basis.split_at_mut(col * dim);
            let cur = &mut rest[..dim];
            for _pass in 0..2 {
                for prev_idx in 0..ok_count {
                    let prev = &accepted[prev_idx * dim..(prev_idx + 1) * dim];
                    let proj = simd::dot(cur, prev);
                    axpy_slice(cur, -proj, prev);
                }
            }
            let norm = norm_sq_slice(cur).sqrt();
            if norm.is_finite() && norm > 1e-12 {
                let inv_norm = norm.recip();
                for x in cur.iter_mut() {
                    *x *= inv_norm;
                }
                if ok_count != col {
                    let (dst_part, src_part) = q_basis.split_at_mut(col * dim);
                    dst_part[ok_count * dim..(ok_count + 1) * dim]
                        .copy_from_slice(&src_part[..dim]);
                }
                ok_count += 1;
            }
        }
        if ok_count < rank {
            break;
        }
        for j in 0..rank {
            let src = &q_basis[j * dim..(j + 1) * dim];
            for c in 0..dim {
                q_mat[(c, j)] = src[c];
            }
        }
    }

    let r_final = rank;

    // Final projection Z = W * Q and small r_final x r_final C = Z^T Z / (n - 1).
    faer::linalg::matmul::matmul(
        z_mat.as_mut(),
        faer::Accum::Replace,
        w_mat,
        q_mat.as_ref(),
        1.0,
        faer::Par::Seq,
    );

    let denom = (n_rows - 1) as f64;
    let mut cov_mat = Mat::zeros(r_final, r_final);
    faer::linalg::matmul::matmul(
        cov_mat.as_mut(),
        faer::Accum::Replace,
        z_mat.transpose(),
        z_mat.as_ref(),
        denom.recip(),
        faer::Par::Seq,
    );
    simd::vzeroupper();
    let mut cov_small = vec![0.0_f64; r_final * r_final];
    for i in 0..r_final {
        for j in i..r_final {
            let val = f64::midpoint(cov_mat[(i, j)], cov_mat[(j, i)]);
            cov_small[i * r_final + j] = val;
            cov_small[j * r_final + i] = val;
        }
    }

    let (evals, evecs) = symmetric_jacobi_eigen(cov_small, r_final);
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(top_k.min(r_final));
    for (ev, coeff) in evals.into_iter().zip(evecs).take(top_k) {
        if !ev.is_finite() || ev <= 1e-18 {
            continue;
        }
        let mut u = vec![0.0_f64; dim];
        for (j, &cj) in coeff.iter().enumerate() {
            axpy_slice(&mut u, cj, &q_basis[j * dim..(j + 1) * dim]);
        }
        let norm = norm_sq_slice(&u).sqrt();
        if norm.is_finite() && norm > 1e-12 {
            let inv_norm = norm.recip();
            for ui in &mut u {
                *ui *= inv_norm;
            }
            out.push(u);
        }
    }
    out
}
