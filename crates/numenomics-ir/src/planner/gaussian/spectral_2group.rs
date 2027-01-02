//! Fast Path A: Spectral 2-Group (`P = tau_y G + tau_w M_0`, `M_0` SPD).

use numenomics_core::rng::Substream;
use numenomics_core::special::HALF_LN_2PI;

use crate::error::{IrError, IrResult};
use crate::graph::SlotSource;
use crate::linalg;
use crate::scalar::Real;

use super::eig::symmetric_evd;
use super::hoist::{
    FastEval, FastSlotGrads, GroupHeader, GroupPrecEval, GroupPrecF64, HoistedForm,
    MAX_GROUP_OFFSETS,
};

// ---------------------------------------------------------------------------------------
// Fast Path A: Spectral 2-Group (`P = tau_y G + tau_w M_0`, `M_0` SPD)
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(super) struct SpectralTwoGroup {
    dim: usize,
    /// Data group (`G`, `tau_y`) header.
    data_hdr: GroupHeader,
    /// Prior group (`M_0`, `tau_w`) header.
    prior_hdr: GroupHeader,
    /// Generalized eigenvalues `lam_k >= 0` (`V^T G V = diag(lam)`, `V^T M_0 V = I`).
    lam: Vec<f64>,
    /// `V` (`d x d`, row-major): `P^{-1} = V diag(1 / (tau_y lam_k + tau_w)) V^T`.
    v_mat: Vec<f64>,
    /// `ln det(M_0)` (`0.0` when `M_0 = I`).
    log_det_m0: f64,
    /// Pre-rotated linear basis `V^T B_{data, t}` for each `t in 0..data_hdr.n_u()`, shape `n_u x d`.
    bt_data: Vec<f64>,
    /// Pre-rotated linear basis `V^T B_{prior, t}` for each `t in 0..prior_hdr.n_u()`, shape `n_u x d`.
    bt_prior: Vec<f64>,
    /// True if `bt_prior` is identically zero and `data_hdr.n_u() == 1` (the `b = tau_y b_0` hot case).
    pure_scaled_data_rhs: bool,
}

fn is_diagonal_spd(mat: &[f64], d: usize) -> Option<(bool, Vec<f64>)> {
    let mut is_identity = true;
    let mut diag = Vec::with_capacity(d);
    for i in 0..d {
        let di = mat[i * d + i];
        if !(di > 0.0) || !di.is_finite() {
            return None;
        }
        #[allow(clippy::float_cmp)]
        if di != 1.0 {
            is_identity = false;
        }
        diag.push(di);
        for j in 0..d {
            if i != j && mat[i * d + j] != 0.0 {
                return None;
            }
        }
    }
    Some((is_identity, diag))
}

/// Compute `||V^T M V - diag(target_diag)||_F`, returning `None` if any intermediate is nonfinite.
fn congruent_diag_residual_frob(
    m: &[f64],
    v: &[f64],
    d: usize,
    target_diag: &[f64],
) -> Option<f64> {
    // T = M * V (row-major d x d), inner loop contiguous over k.
    let mut mv = vec![0.0; d * d];
    for i in 0..d {
        let mv_row = &mut mv[i * d..(i + 1) * d];
        for j in 0..d {
            let mij = m[i * d + j];
            if mij == 0.0 {
                continue;
            }
            let v_row = &v[j * d..(j + 1) * d];
            for k in 0..d {
                mv_row[k] += mij * v_row[k];
            }
        }
    }
    // R = V^T * (M * V) (row-major d x d), inner loop contiguous over b.
    let mut r = vec![0.0; d * d];
    for i in 0..d {
        let v_row = &v[i * d..(i + 1) * d];
        let mv_row = &mv[i * d..(i + 1) * d];
        for a in 0..d {
            let via = v_row[a];
            if via == 0.0 {
                continue;
            }
            let r_row = &mut r[a * d..(a + 1) * d];
            for b in 0..d {
                r_row[b] += via * mv_row[b];
            }
        }
    }
    let mut err_sq = 0.0_f64;
    for a in 0..d {
        for b in 0..d {
            let val = r[a * d + b];
            if !val.is_finite() {
                return None;
            }
            let expected = if a == b { target_diag[a] } else { 0.0 };
            let diff = val - expected;
            err_sq += diff * diff;
        }
    }
    err_sq.is_finite().then(|| err_sq.sqrt())
}

#[allow(clippy::too_many_lines)]
pub(super) fn try_build_spectral(form: &HoistedForm) -> Option<SpectralTwoGroup> {
    if form.groups.len() != 2 {
        return None;
    }
    let d = form.dim;
    let gram0 = form.groups[0].mat.to_dense(d);
    let gram1 = form.groups[1].mat.to_dense(d);
    // Choose candidate `(data_idx, prior_idx)` orderings: prefer identity `M_0`, then diagonal
    // SPD `M_0`, then whichever dense group is well-conditioned SPD (trying both orders so a
    // rank-deficient data Gram with tiny roundoff pivots never shadows a well-conditioned `M_0`).
    let d0 = is_diagonal_spd(&gram0, d);
    let d1 = is_diagonal_spd(&gram1, d);
    let prior_is_zero = matches!(
        (&d0, &d1),
        (Some((true, _)), Some((false, _)) | None) | (Some(_), None)
    );
    let candidates: [(usize, usize); 2] = if prior_is_zero {
        [(1, 0), (0, 1)]
    } else {
        [(0, 1), (1, 0)]
    };
    for (data_idx, prior_idx) in candidates {
        if let Some(sp) = try_build_spectral_ordered(form, &gram0, &gram1, data_idx, prior_idx) {
            return Some(sp);
        }
    }
    None
}

#[allow(clippy::too_many_lines)]
fn try_build_spectral_ordered(
    form: &HoistedForm,
    gram0: &[f64],
    gram1: &[f64],
    data_idx: usize,
    prior_idx: usize,
) -> Option<SpectralTwoGroup> {
    let d = form.dim;
    let g_data = &form.groups[data_idx];
    let g_prior = &form.groups[prior_idx];
    let (gram_data, gram_prior) = if data_idx == 0 {
        (gram0, gram1)
    } else {
        (gram1, gram0)
    };

    let (lam, v_mat, log_det_m0) = if let Some((is_id, diag_m0)) = is_diagonal_spd(gram_prior, d) {
        if is_id {
            let (lam, q) = symmetric_evd(gram_data, d)?;
            (lam, q, 0.0)
        } else {
            let inv_sqrt: Vec<f64> = diag_m0.iter().map(|&m| 1.0 / m.sqrt()).collect();
            let mut g_tilde = vec![0.0; d * d];
            for i in 0..d {
                for j in 0..d {
                    g_tilde[i * d + j] = inv_sqrt[i] * gram_data[i * d + j] * inv_sqrt[j];
                }
            }
            let (lam, u) = symmetric_evd(&g_tilde, d)?;
            let mut v = vec![0.0; d * d];
            for i in 0..d {
                for k in 0..d {
                    v[i * d + k] = inv_sqrt[i] * u[i * d + k];
                }
            }
            let ld: f64 = diag_m0.iter().map(|&m| m.ln()).sum();
            (lam, v, ld)
        }
    } else {
        let mut l0 = gram_prior.to_vec();
        linalg::cholesky_f64(&mut l0, d).ok()?;
        let ld = linalg::chol_log_det(&l0, d);
        // Form G_tilde = L0^{-1} G L0^{-T} via two triangular solves.
        let mut tmp = vec![0.0; d * d];
        let mut col = vec![0.0; d];
        for j in 0..d {
            for i in 0..d {
                col[i] = gram_data[i * d + j];
            }
            linalg::solve_lower(&l0, d, &mut col);
            for i in 0..d {
                tmp[i * d + j] = col[i];
            }
        }
        let mut g_tilde = vec![0.0; d * d];
        for i in 0..d {
            col.copy_from_slice(&tmp[i * d..(i + 1) * d]);
            linalg::solve_lower(&l0, d, &mut col);
            for j in 0..d {
                g_tilde[i * d + j] = col[j];
            }
        }
        // Symmetrize floating-point roundoff.
        for i in 0..d {
            for j in 0..i {
                let avg = f64::midpoint(g_tilde[i * d + j], g_tilde[j * d + i]);
                g_tilde[i * d + j] = avg;
                g_tilde[j * d + i] = avg;
            }
        }
        let (lam, u) = symmetric_evd(&g_tilde, d)?;
        let mut v = vec![0.0; d * d];
        for k in 0..d {
            for i in 0..d {
                col[i] = u[i * d + k];
            }
            linalg::solve_upper_t(&l0, d, &mut col);
            for i in 0..d {
                v[i * d + k] = col[i];
            }
        }
        (lam, v, ld)
    };

    if !log_det_m0.is_finite() || !v_mat.iter().all(|x| x.is_finite()) {
        return None;
    }

    // Validate PSD eigenvalues (clamp tiny negative roundoff relative to `lam_max`, never `.max(1.0)`).
    let lam_max = lam.iter().copied().fold(0.0_f64, f64::max);
    if !lam_max.is_finite() {
        return None;
    }
    let mut lam_clean = Vec::with_capacity(d);
    for &lk in &lam {
        if !lk.is_finite() {
            return None;
        }
        let neg_tol = if lam_max == 0.0 {
            0.0
        } else {
            -1e-10 * lam_max
        };
        if lk < neg_tol {
            return None;
        }
        lam_clean.push(lk.max(0.0));
    }

    // Independently validate BOTH generalized eigenvector identities:
    //   1) `||V^T M_0 V - I||_F <= 1e-8 * sqrt(d)`
    //   2) `||V^T G V - diag(lam)||_F <= 1e-8 * ||diag(lam)||_F` (exact zero if G == 0)
    #[allow(clippy::cast_precision_loss)]
    let eye_frob = (d as f64).sqrt();
    let ones = vec![1.0; d];
    let err_m0 = congruent_diag_residual_frob(gram_prior, &v_mat, d, &ones)?;
    if err_m0 > 1e-8 * eye_frob {
        return None;
    }

    let g_is_zero = gram_data.iter().all(|&x| x == 0.0);
    let lam_frob = lam_clean.iter().map(|&l| l * l).sum::<f64>().sqrt();
    if !lam_frob.is_finite() || (!g_is_zero && lam_frob == 0.0) {
        return None;
    }
    let err_g = congruent_diag_residual_frob(gram_data, &v_mat, d, &lam_clean)?;
    if err_g > 1e-8 * lam_frob {
        return None;
    }

    // Pre-rotate linear basis vectors: bt[t * d + k] = sum_i V[i, k] * B[t * d + i].
    let rotate_basis = |lin_basis: &[f64], n_u: usize| -> Vec<f64> {
        let mut out = vec![0.0; n_u * d];
        if lin_basis.is_empty() {
            return out;
        }
        for t in 0..n_u {
            let src_row = &lin_basis[t * d..(t + 1) * d];
            let dst_row = &mut out[t * d..(t + 1) * d];
            for i in 0..d {
                let bi = src_row[i];
                if bi == 0.0 {
                    continue;
                }
                let vrow = &v_mat[i * d..(i + 1) * d];
                for k in 0..d {
                    dst_row[k] += bi * vrow[k];
                }
            }
        }
        out
    };

    let bt_data = rotate_basis(&g_data.lin_basis, g_data.header.n_u());
    let bt_prior = rotate_basis(&g_prior.lin_basis, g_prior.header.n_u());
    let pure_scaled_data_rhs =
        g_data.header.n_u() == 1 && g_prior.header.n_u() == 1 && bt_prior.iter().all(|&x| x == 0.0);

    Some(SpectralTwoGroup {
        dim: d,
        data_hdr: g_data.header.clone(),
        prior_hdr: g_prior.header.clone(),
        lam: lam_clean,
        v_mat,
        log_det_m0,
        bt_data,
        bt_prior,
        pure_scaled_data_rhs,
    })
}

impl SpectralTwoGroup {
    pub(super) fn eval_generic<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<FastEval<T>> {
        let d = self.dim;
        let (tau_y, ln_y) = match self.data_hdr.prec.eval(src)? {
            GroupPrecEval::Valid { tau, ln_norm } => (tau, ln_norm),
            GroupPrecEval::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecEval::Invalid => return Ok(FastEval::Ok(T::cst(f64::NEG_INFINITY))),
        };
        let (tau_w, ln_w) = match self.prior_hdr.prec.eval(src)? {
            GroupPrecEval::Valid { tau, ln_norm } => (tau, ln_norm),
            GroupPrecEval::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecEval::Invalid => return Ok(FastEval::Ok(T::cst(f64::NEG_INFINITY))),
        };
        let u_y = self.data_hdr.eval_u(src)?;
        let u_w = self.prior_hdr.eval_u(src)?;
        let Some(rest_y) = self.data_hdr.eval_rest_checked(&tau_y, &u_y) else {
            return Ok(FastEval::Fallback);
        };
        let Some(rest_w) = self.prior_hdr.eval_rest_checked(&tau_w, &u_w) else {
            return Ok(FastEval::Fallback);
        };

        let c = ln_y + T::cst(self.data_hdr.const_alpha) - (tau_y.clone() * rest_y).scale(0.5)
            + ln_w
            + T::cst(self.prior_hdr.const_alpha)
            - (tau_w.clone() * rest_w).scale(0.5);
        if !c.value().is_finite() {
            return Ok(FastEval::Ok(c));
        }

        let mut quad = T::cst(0.0);
        let mut log_det = T::cst(self.log_det_m0);

        if self.pure_scaled_data_rhs {
            for k in 0..d {
                let dk = tau_y.scale(self.lam[k]) + tau_w.clone();
                if !(dk.lower() > 0.0) {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "spectral eigenvalue {k} = {}",
                        dk.value()
                    )));
                }
                if !dk.value().is_finite() {
                    return Ok(FastEval::Fallback);
                }
                // Scale `bk / sqrt(dk)` before squaring so `bk ~ 1e156, dk ~ 1e300` never overflows.
                let s = (tau_y.clone() / dk.sqrt()).scale(self.bt_data[k]);
                quad = quad + s.sq();
                log_det = log_det + dk.ln();
            }
        } else {
            let coef_y: Vec<T> = u_y.iter().map(|ut| tau_y.clone() * ut.clone()).collect();
            let coef_w: Vec<T> = u_w.iter().map(|ut| tau_w.clone() * ut.clone()).collect();
            for k in 0..d {
                let dk = tau_y.scale(self.lam[k]) + tau_w.clone();
                if !(dk.lower() > 0.0) {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "spectral eigenvalue {k} = {}",
                        dk.value()
                    )));
                }
                if !dk.value().is_finite() {
                    return Ok(FastEval::Fallback);
                }
                let mut bk = T::cst(0.0);
                for (t, cy) in coef_y.iter().enumerate() {
                    let v = self.bt_data[t * d + k];
                    if v != 0.0 {
                        bk = bk + cy.scale(v);
                    }
                }
                for (t, cw) in coef_w.iter().enumerate() {
                    let v = self.bt_prior[t * d + k];
                    if v != 0.0 {
                        bk = bk + cw.scale(v);
                    }
                }
                let s = bk / dk.sqrt();
                quad = quad + s.sq();
                log_det = log_det + dk.ln();
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let df = d as f64;
        let out = c + quad.scale(0.5) + T::cst(df * HALF_LN_2PI) - log_det.scale(0.5);
        if !out.value().is_finite() {
            return Ok(FastEval::Fallback);
        }
        Ok(FastEval::Ok(out))
    }

    pub(super) fn eval_val_grad(
        &self,
        src: &dyn SlotSource<f64>,
    ) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        let d = self.dim;
        let (tau_y, ln_y, raw_y) = match self.data_hdr.prec.eval_f64(src)? {
            GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
            GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecF64::Invalid => {
                return Ok(FastEval::Ok((f64::NEG_INFINITY, FastSlotGrads::new())));
            }
        };
        let (tau_w, ln_w, raw_w) = match self.prior_hdr.prec.eval_f64(src)? {
            GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
            GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecF64::Invalid => {
                return Ok(FastEval::Ok((f64::NEG_INFINITY, FastSlotGrads::new())));
            }
        };
        let mut u_y_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let mut u_w_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let ny = self.data_hdr.eval_u_f64_buf(src, &mut u_y_buf)?;
        let nw = self.prior_hdr.eval_u_f64_buf(src, &mut u_w_buf)?;
        let mut qu_y = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let mut qu_w = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let Some(rest_y) =
            self.data_hdr
                .eval_rest_and_qu_checked_f64_buf(tau_y, &u_y_buf[..ny], &mut qu_y)
        else {
            return Ok(FastEval::Fallback);
        };
        let Some(rest_w) =
            self.prior_hdr
                .eval_rest_and_qu_checked_f64_buf(tau_w, &u_w_buf[..nw], &mut qu_w)
        else {
            return Ok(FastEval::Fallback);
        };

        let c = ln_y + self.data_hdr.const_alpha - (tau_y * rest_y) * 0.5
            + ln_w
            + self.prior_hdr.const_alpha
            - (tau_w * rest_w) * 0.5;
        if !c.is_finite() {
            return Ok(FastEval::Ok((c, FastSlotGrads::new())));
        }

        let mut quad = 0.0;
        let mut log_det = self.log_det_m0;
        let mut d_tau_y = -0.5 * rest_y;
        let mut d_tau_w = -0.5 * rest_w;
        let mut d_u_y = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let mut d_u_w = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        for t in 1..ny {
            d_u_y[t] -= tau_y * qu_y[t];
        }
        for t in 1..nw {
            d_u_w[t] -= tau_w * qu_w[t];
        }

        if self.pure_scaled_data_rhs {
            let mut d_ty_quad = 0.0;
            let mut d_ty_p = 0.0;
            let mut d_tw_p = 0.0;
            for k in 0..d {
                let lk = self.lam[k];
                let dk = tau_y * lk + tau_w;
                if !(dk > 0.0) {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "spectral eigenvalue {k} = {dk}"
                    )));
                }
                if !dk.is_finite() {
                    return Ok(FastEval::Fallback);
                }
                let b0k = self.bt_data[k];
                let sqrt_d = dk.sqrt();
                let s = (tau_y / sqrt_d) * b0k;
                quad += s * s;
                log_det += dk.ln();
                let inv_d = 1.0 / dk;
                let bk_div_d = (tau_y / dk) * b0k;
                let term = bk_div_d * bk_div_d + inv_d;
                d_ty_quad += bk_div_d * b0k;
                d_ty_p += lk * term;
                d_tw_p += term;
            }
            d_tau_y += d_ty_quad - 0.5 * d_ty_p;
            d_tau_w -= 0.5 * d_tw_p;
        } else {
            let mut coef_y = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let mut coef_w = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            for t in 0..ny {
                coef_y[t] = tau_y * u_y_buf[t];
            }
            for t in 0..nw {
                coef_w[t] = tau_w * u_w_buf[t];
            }
            let mut d_cy = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let mut d_cw = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let mut d_ty_p = 0.0;
            let mut d_tw_p = 0.0;
            for k in 0..d {
                let lk = self.lam[k];
                let dk = tau_y * lk + tau_w;
                if !(dk > 0.0) {
                    return Err(IrError::NotPositiveDefinite(format!(
                        "spectral eigenvalue {k} = {dk}"
                    )));
                }
                if !dk.is_finite() {
                    return Ok(FastEval::Fallback);
                }
                let mut bk = 0.0;
                for t in 0..ny {
                    let v = self.bt_data[t * d + k];
                    if v != 0.0 {
                        bk += coef_y[t] * v;
                    }
                }
                for t in 0..nw {
                    let v = self.bt_prior[t * d + k];
                    if v != 0.0 {
                        bk += coef_w[t] * v;
                    }
                }
                let sqrt_d = dk.sqrt();
                let s = bk / sqrt_d;
                quad += s * s;
                log_det += dk.ln();
                let inv_d = 1.0 / dk;
                let bk_div_d = bk / dk;
                let term = bk_div_d * bk_div_d + inv_d;
                d_ty_p += lk * term;
                d_tw_p += term;
                for t in 0..ny {
                    let v = self.bt_data[t * d + k];
                    if v != 0.0 {
                        d_cy[t] += bk_div_d * v;
                    }
                }
                for t in 0..nw {
                    let v = self.bt_prior[t * d + k];
                    if v != 0.0 {
                        d_cw[t] += bk_div_d * v;
                    }
                }
            }
            d_tau_y -= 0.5 * d_ty_p;
            d_tau_w -= 0.5 * d_tw_p;
            for t in 0..ny {
                d_tau_y += u_y_buf[t] * d_cy[t];
                if t >= 1 {
                    d_u_y[t] += tau_y * d_cy[t];
                }
            }
            for t in 0..nw {
                d_tau_w += u_w_buf[t] * d_cw[t];
                if t >= 1 {
                    d_u_w[t] += tau_w * d_cw[t];
                }
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let df = d as f64;
        let value = c + quad * 0.5 + df * HALF_LN_2PI - log_det * 0.5;
        if !value.is_finite()
            || !d_tau_y.is_finite()
            || !d_tau_w.is_finite()
            || !d_u_y[1..ny].iter().all(|v| v.is_finite())
            || !d_u_w[1..nw].iter().all(|v| v.is_finite())
        {
            return Ok(FastEval::Fallback);
        }

        let mut grads = FastSlotGrads::new();
        self.data_hdr
            .prec
            .backprop_tau(src, raw_y, tau_y, d_tau_y, &mut grads)?;
        self.prior_hdr
            .prec
            .backprop_tau(src, raw_w, tau_w, d_tau_w, &mut grads)?;
        for (idx, expr) in self.data_hdr.offsets.iter().enumerate() {
            expr.reverse_accum(src, d_u_y[1 + idx], &mut grads)?;
        }
        for (idx, expr) in self.prior_hdr.offsets.iter().enumerate() {
            expr.reverse_accum(src, d_u_w[1 + idx], &mut grads)?;
        }
        Ok(FastEval::Ok((value, grads)))
    }

    /// Exact `O(d^2)` spectral back-sampling with zero Cholesky:
    /// `w = V * (b_tilde / d_k + z / sqrt(d_k))`.
    pub(super) fn sample_conditional(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
    ) -> IrResult<FastEval<Vec<f64>>> {
        let d = self.dim;
        let tau_y = match self.data_hdr.prec.eval_f64(src)? {
            GroupPrecF64::Valid { tau, .. } => tau,
            GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecF64::Invalid => {
                return Err(IrError::NotPositiveDefinite(
                    "invalid or non-finite data scale in spectral conditional sample".into(),
                ));
            }
        };
        let tau_w = match self.prior_hdr.prec.eval_f64(src)? {
            GroupPrecF64::Valid { tau, .. } => tau,
            GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
            GroupPrecF64::Invalid => {
                return Err(IrError::NotPositiveDefinite(
                    "invalid or non-finite prior scale in spectral conditional sample".into(),
                ));
            }
        };
        // Pre-validate every spectral eigenvalue BEFORE consuming any RNG.
        for &lam_k in &self.lam {
            let dk = tau_y * lam_k + tau_w;
            if !(dk > 0.0) || !dk.is_finite() {
                return Ok(FastEval::Fallback);
            }
        }
        let mut u_y_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let mut u_w_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let ny = self.data_hdr.eval_u_f64_buf(src, &mut u_y_buf)?;
        let nw = self.prior_hdr.eval_u_f64_buf(src, &mut u_w_buf)?;

        let mut y_spec = vec![0.0; d];
        if self.pure_scaled_data_rhs {
            for k in 0..d {
                let dk = tau_y * self.lam[k] + tau_w;
                let bk = tau_y * self.bt_data[k];
                let z = rng.normal_f64();
                y_spec[k] = bk / dk + z / dk.sqrt();
            }
        } else {
            let mut coef_y = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let mut coef_w = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            for t in 0..ny {
                coef_y[t] = tau_y * u_y_buf[t];
            }
            for t in 0..nw {
                coef_w[t] = tau_w * u_w_buf[t];
            }
            for k in 0..d {
                let dk = tau_y * self.lam[k] + tau_w;
                let mut bk = 0.0;
                for t in 0..ny {
                    bk += coef_y[t] * self.bt_data[t * d + k];
                }
                for t in 0..nw {
                    bk += coef_w[t] * self.bt_prior[t * d + k];
                }
                let z = rng.normal_f64();
                y_spec[k] = bk / dk + z / dk.sqrt();
            }
        }

        let mut w = vec![0.0; d];
        for i in 0..d {
            let vrow = &self.v_mat[i * d..(i + 1) * d];
            let mut s = 0.0;
            for k in 0..d {
                s += vrow[k] * y_spec[k];
            }
            w[i] = s;
        }
        Ok(FastEval::Ok(w))
    }
}
