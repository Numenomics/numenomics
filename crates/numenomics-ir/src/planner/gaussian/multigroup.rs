//! Fast Path C: Pre-Hoisted Multi-Group with Diagonal-Inverse Trace Identity.

use numenomics_core::rng::Substream;
use numenomics_core::special::HALF_LN_2PI;

use crate::error::{IrError, IrResult};
use crate::graph::SlotSource;
use crate::linalg;
use crate::scalar::Real;

use super::assemble::log_z_from_factor;
use super::hoist::{
    EmptySlotSource, FastEval, FastScratch, FastSlotGrads, GroupHeader, GroupMat, GroupPrec,
    GroupPrecEval, GroupPrecF64, HoistedForm, MAX_FAST_PATH_BYTES, MAX_GROUP_OFFSETS, ScalarExpr,
    SlotGradSink, with_fast_scratch,
};

// ---------------------------------------------------------------------------------------
// Fast Path C: Pre-Hoisted Multi-Group with Diagonal-Inverse Trace Identity
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct MultiGroupEntry {
    header: GroupHeader,
    mat: GroupMat,
    /// `(1 + m_g) x d` row-major linear basis (empty if identically zero).
    lin_basis: Vec<f64>,
    /// Optional per-coordinate dynamic scaling `s_{g,k}(θ)`.
    coord_scales: Vec<(usize, ScalarExpr)>,
}

#[derive(Clone, Debug)]
pub(super) struct HoistedMultiGroup {
    dim: usize,
    groups: Vec<MultiGroupEntry>,
    /// Index of the unique dense group when all other groups are `Diagonal` or `Sparse`.
    unique_dense_group: Option<usize>,
    /// True if all non-dense groups are strictly `Diagonal` (so ONLY `diag(P^{-1})` is needed).
    only_diag_others: bool,
    /// True if any group carries non-trivial per-coordinate dynamic scaling `coord_scales`.
    any_coord_scales: bool,
    /// Pre-evaluated exact constant `ln Z` when every group is compile-time constant
    /// (zero kept dependencies -> zero gradient and O(1) return).
    const_log_z: Option<f64>,
}

pub(super) fn build_multigroup(form: HoistedForm) -> Option<HoistedMultiGroup> {
    let d = form.dim;
    // Bound thread-local dense scratch (`mg_p` + `mg_li` = 2 * d^2 * 8 bytes).
    let scratch_bytes = d.checked_mul(d)?.checked_mul(2 * size_of::<f64>())?;
    if scratch_bytes > MAX_FAST_PATH_BYTES {
        return None;
    }
    let mut groups = Vec::with_capacity(form.groups.len());
    let mut dense_indices = Vec::new();
    let mut any_sparse = false;
    let mut any_coord_scales = false;
    for (gi, g) in form.groups.into_iter().enumerate() {
        match &g.mat {
            GroupMat::Dense(_) => dense_indices.push(gi),
            GroupMat::Sparse { .. } => any_sparse = true,
            GroupMat::Diagonal(_) => {}
        }
        any_coord_scales |= !g.coord_scales.is_empty();
        groups.push(MultiGroupEntry {
            header: g.header,
            mat: g.mat,
            lin_basis: g.lin_basis,
            coord_scales: g.coord_scales,
        });
    }
    let unique_dense_group = if dense_indices.len() == 1 {
        Some(dense_indices[0])
    } else {
        None
    };
    let only_diag_others = dense_indices.len() <= 1 && !any_sparse;
    let all_const = groups.iter().all(|g| {
        matches!(g.header.prec, GroupPrec::Const { .. })
            && g.header.offsets.is_empty()
            && g.coord_scales.is_empty()
    });
    let mut mg = HoistedMultiGroup {
        dim: d,
        groups,
        unique_dense_group,
        only_diag_others,
        any_coord_scales,
        const_log_z: None,
    };
    if all_const
        && let Ok(FastEval::Ok(v)) = mg.eval_generic::<f64>(&EmptySlotSource)
        && v.is_finite()
    {
        mg.const_log_z = Some(v);
    }
    Some(mg)
}

/// Lower-triangle `f64` Cholesky (`A = L L^T`), delegating directly to [`linalg::cholesky_f64`]
/// (which dispatches to `faer::Par::Seq` for `n >= 32` when `faer` is enabled and zeroes the
/// strict upper triangle).
#[inline]
fn fast_cholesky_f64(a: &mut [f64], n: usize) -> IrResult<()> {
    linalg::cholesky_f64(a, n)
}

/// Compute lower-triangular inverse `L^{-1}` stored column-major (`li[j * d + i] = (L^{-1})_{ij}`
/// for `i >= j`) into `li` (`d * d`) and `diag(P^{-1})_j = sum_{i >= j} (L^{-1})_{ij}^2` into
/// `diag` (`d`), zero heap allocations once buffers are warm.
fn compute_lower_inv_and_diag(l: &[f64], d: usize, li: &mut [f64], diag: &mut [f64]) {
    #[cfg(feature = "faer")]
    if d >= 48 {
        use faer::linalg::triangular_inverse::invert_lower_triangular;
        use faer::{MatMut, MatRef, Par};
        let mut li_row = vec![0.0; d * d];
        invert_lower_triangular(
            MatMut::from_row_major_slice_mut(&mut li_row, d, d),
            MatRef::from_row_major_slice(l, d, d),
            Par::Seq,
        );
        for i in 0..d {
            for j in 0..=i {
                li[j * d + i] = li_row[i * d + j];
            }
        }
        for j in 0..d {
            let col = &li[j * d..(j + 1) * d];
            let mut s = 0.0;
            for &v in &col[j..d] {
                s += v * v;
            }
            diag[j] = s;
        }
        return;
    }
    for j in 0..d {
        let base = j * d;
        let inv_jj = 1.0 / l[j * d + j];
        li[base + j] = inv_jj;
        let mut norm_sq = inv_jj * inv_jj;
        for i in (j + 1)..d {
            let l_slice = &l[i * d + j..i * d + i];
            let li_slice = &li[base + j..base + i];
            let mut s = 0.0;
            for (&lv, &liv) in l_slice.iter().zip(li_slice) {
                s += lv * liv;
            }
            let val = -s / l[i * d + i];
            li[base + i] = val;
            norm_sq += val * val;
        }
        diag[j] = norm_sq;
    }
}

/// Entry `(P^{-1})_{ij} = sum_{k >= max(i,j)} (L^{-1})_{ki} (L^{-1})_{kj}` from column-major `L^{-1}`.
#[inline]
fn pinv_entry_from_li(li: &[f64], d: usize, i: usize, j: usize) -> f64 {
    let start = i.max(j);
    let ci = &li[i * d..(i + 1) * d];
    let cj = &li[j * d..(j + 1) * d];
    let mut s = 0.0;
    for k in start..d {
        s += ci[k] * cj[k];
    }
    s
}

impl HoistedMultiGroup {
    /// Assemble `(P, b)` in `f64`.
    ///
    /// Returns `Err(NotPositiveDefinite)` immediately if any group has a non-positive or
    /// non-finite raw scale/precision (preventing negative `sigma` from squaring into positive
    /// precision), `Ok(false)` if a valid positive extreme scale overflowed/underflowed `tau`
    /// (signaling `FastEval::Fallback` to QR), or `Ok(true)` on normal assembly.
    pub(super) fn assemble_f64_into(
        &self,
        src: &dyn SlotSource<f64>,
        p: &mut [f64],
        b: &mut [f64],
    ) -> IrResult<bool> {
        let d = self.dim;
        p[..d * d].fill(0.0);
        b[..d].fill(0.0);
        let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
        let mut s_buf = if self.any_coord_scales {
            vec![1.0_f64; d]
        } else {
            Vec::new()
        };
        for g in &self.groups {
            let tau = match g.header.prec.eval_f64(src)? {
                GroupPrecF64::Valid { tau, .. } => tau,
                GroupPrecF64::OverflowOrUnderflow => return Ok(false),
                GroupPrecF64::Invalid => {
                    return Err(IrError::NotPositiveDefinite(
                        "invalid or non-finite scale in hoisted multi-group".into(),
                    ));
                }
            };
            let nu = g.header.eval_u_f64_buf(src, &mut u_buf)?;
            if g.coord_scales.is_empty() {
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * v;
                        }
                        for &(i, j, v) in lower {
                            p[i * d + j] += tau * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            for j in 0..=i {
                                p[row_off + j] += tau * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            b[k] += ct * row[k];
                        }
                    }
                }
            } else {
                s_buf.fill(1.0);
                for (k, expr) in &g.coord_scales {
                    let sv = expr.eval::<f64>(src)?;
                    if !sv.is_finite() {
                        return Err(IrError::NotPositiveDefinite(
                            "non-finite coordinate scale in hoisted multi-group".into(),
                        ));
                    }
                    s_buf[*k] = sv;
                }
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            let si = s_buf[i];
                            p[i * d + i] += tau * si * si * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            let si = s_buf[i];
                            p[i * d + i] += tau * si * si * v;
                        }
                        for &(i, j, v) in lower {
                            p[i * d + j] += tau * s_buf[i] * s_buf[j] * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            let tsi = tau * s_buf[i];
                            for j in 0..=i {
                                p[row_off + j] += tsi * s_buf[j] * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            b[k] += ct * s_buf[k] * row[k];
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    pub(super) fn eval_generic<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<FastEval<T>> {
        if let Some(v) = self.const_log_z {
            return Ok(FastEval::Ok(T::cst(v)));
        }
        let d = self.dim;
        let mut p = vec![T::cst(0.0); d * d];
        let mut b = vec![T::cst(0.0); d];
        let mut c = T::cst(0.0);

        for g in &self.groups {
            let (tau, ln_norm) = match g.header.prec.eval(src)? {
                GroupPrecEval::Valid { tau, ln_norm } => (tau, ln_norm),
                GroupPrecEval::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecEval::Invalid => return Ok(FastEval::Ok(T::cst(f64::NEG_INFINITY))),
            };
            let u = g.header.eval_u(src)?;
            let Some(rest) = g.header.eval_rest_checked(&tau, &u) else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + T::cst(g.header.const_alpha) - (tau.clone() * rest).scale(0.5);
            if g.coord_scales.is_empty() {
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p[i * d + i] = p[i * d + i].clone() + tau.scale(v);
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p[i * d + i] = p[i * d + i].clone() + tau.scale(v);
                        }
                        for &(i, j, v) in lower {
                            let tv = tau.scale(v);
                            p[i * d + j] = p[i * d + j].clone() + tv.clone();
                            p[j * d + i] = p[j * d + i].clone() + tv;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            for j in 0..=i {
                                let v = gram[i * d + j];
                                if v != 0.0 {
                                    let tv = tau.scale(v);
                                    p[i * d + j] = p[i * d + j].clone() + tv.clone();
                                    if i != j {
                                        p[j * d + i] = p[j * d + i].clone() + tv;
                                    }
                                }
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for (t, ut) in u.iter().enumerate() {
                        let ct = tau.clone() * ut.clone();
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            if row[k] != 0.0 {
                                b[k] = b[k].clone() + ct.scale(row[k]);
                            }
                        }
                    }
                }
            } else {
                let mut s = vec![T::cst(1.0); d];
                for (k, expr) in &g.coord_scales {
                    s[*k] = expr.eval(src)?;
                }
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            let tv = (tau.clone() * s[i].sq()).scale(v);
                            p[i * d + i] = p[i * d + i].clone() + tv;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            let tv = (tau.clone() * s[i].sq()).scale(v);
                            p[i * d + i] = p[i * d + i].clone() + tv;
                        }
                        for &(i, j, v) in lower {
                            let tv = (tau.clone() * s[i].clone() * s[j].clone()).scale(v);
                            p[i * d + j] = p[i * d + j].clone() + tv.clone();
                            p[j * d + i] = p[j * d + i].clone() + tv;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            for j in 0..=i {
                                let v = gram[i * d + j];
                                if v != 0.0 {
                                    let tv = (tau.clone() * s[i].clone() * s[j].clone()).scale(v);
                                    p[i * d + j] = p[i * d + j].clone() + tv.clone();
                                    if i != j {
                                        p[j * d + i] = p[j * d + i].clone() + tv;
                                    }
                                }
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for (t, ut) in u.iter().enumerate() {
                        let ct = tau.clone() * ut.clone();
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            if row[k] != 0.0 {
                                b[k] = b[k].clone() + (ct.clone() * s[k].clone()).scale(row[k]);
                            }
                        }
                    }
                }
            }
        }
        if !c.value().is_finite() {
            return Ok(FastEval::Ok(c));
        }
        let p_diag: Vec<f64> = (0..d)
            .map(|i| p[i * d + i].value().abs().max(1.0))
            .collect();
        let chol_res = T::cholesky(&mut p, d);
        let cancelled = chol_res.is_err()
            || (0..d).any(|i| {
                let lv = p[i * d + i].value();
                !lv.is_finite() || lv * lv <= 1e-12 * p_diag[i]
            });
        if cancelled && !T::is_enclosure() {
            return Ok(FastEval::Fallback);
        }
        chol_res?;
        linalg::solve_lower(&p, d, &mut b);
        Ok(FastEval::Ok(log_z_from_factor(c, &b, &p, d)))
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_val_grad(
        &self,
        src: &dyn SlotSource<f64>,
    ) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        let mut grads = FastSlotGrads::new();
        match self.eval_val_grad_into(src, &mut grads)? {
            FastEval::Ok(v) => Ok(FastEval::Ok((v, grads))),
            FastEval::Fallback => Ok(FastEval::Fallback),
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_val_grad_into<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        if let Some(v) = self.const_log_z {
            return Ok(FastEval::Ok(v));
        }
        if self.dim <= 2 && self.groups.len() <= 4 && self.any_coord_scales {
            return self.eval_val_grad_small_d2(src, grads);
        }
        with_fast_scratch(|scratch| self.eval_val_grad_with_scratch(src, scratch, grads))
    }

    /// Zero-TLS, zero-allocation stack fast path for `d <= 2, k_groups <= 4` with per-coord
    /// parameter scales (e.g., 1D/2D non-centered hierarchical plate blocks like `radon_vis_nc`).
    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_val_grad_small_d2<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        let d = self.dim;
        let k_groups = self.groups.len();
        let mut p = [0.0_f64; 4];
        let mut b = [0.0_f64; 2];
        let mut c = 0.0_f64;
        let mut taus = [0.0_f64; 4];
        let mut raws = [0.0_f64; 4];
        let mut d_tau = [0.0_f64; 4];
        let mut us = [([0.0_f64; MAX_GROUP_OFFSETS + 1], 0usize); 4];
        let mut d_u = [[0.0_f64; MAX_GROUP_OFFSETS + 1]; 4];
        let mut scales = [[1.0_f64; 2]; 4];

        for (gi, g) in self.groups.iter().enumerate() {
            let (tau, ln_norm, raw) = match g.header.prec.eval_f64(src)? {
                GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
                GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecF64::Invalid => return Ok(FastEval::Ok(f64::NEG_INFINITY)),
            };
            let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let nu = g.header.eval_u_f64_buf(src, &mut u_buf)?;
            let mut qu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let Some(rest) = g
                .header
                .eval_rest_and_qu_checked_f64_buf(tau, &u_buf[..nu], &mut qu)
            else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + g.header.const_alpha - (tau * rest) * 0.5;
            d_tau[gi] -= 0.5 * rest;
            for t in 1..nu {
                d_u[gi][t] -= tau * qu[t];
            }
            if !g.coord_scales.is_empty() {
                for (k, expr) in &g.coord_scales {
                    scales[gi][*k] = expr.eval::<f64>(src)?;
                }
            }
            let s = &scales[gi];
            match &g.mat {
                GroupMat::Diagonal(diag) => {
                    for &(i, v) in diag {
                        p[i * d + i] += tau * s[i] * s[i] * v;
                    }
                }
                GroupMat::Sparse { diag, lower } => {
                    for &(i, v) in diag {
                        p[i * d + i] += tau * s[i] * s[i] * v;
                    }
                    for &(i, j, v) in lower {
                        p[i * d + j] += tau * s[i] * s[j] * v;
                    }
                }
                GroupMat::Dense(gram) => {
                    for i in 0..d {
                        let row_off = i * d;
                        let tsi = tau * s[i];
                        for j in 0..=i {
                            p[row_off + j] += tsi * s[j] * gram[row_off + j];
                        }
                    }
                }
            }
            if !g.lin_basis.is_empty() {
                for t in 0..nu {
                    let ct = tau * u_buf[t];
                    if ct == 0.0 {
                        continue;
                    }
                    let row = &g.lin_basis[t * d..(t + 1) * d];
                    for k in 0..d {
                        b[k] += ct * s[k] * row[k];
                    }
                }
            }
            taus[gi] = tau;
            raws[gi] = raw;
            us[gi] = (u_buf, nu);
        }

        if !c.is_finite() {
            return Ok(FastEval::Ok(c));
        }

        let (mu, sigma, value) = if d == 1 {
            let p00 = p[0];
            if !(p00 > 0.0 && p00.is_finite()) {
                return Err(IrError::NotPositiveDefinite(
                    "non-positive 1x1 precision in hoisted multi-group".into(),
                ));
            }
            let l00 = p00.sqrt();
            let y0 = b[0] / l00;
            let mu0 = y0 / l00;
            let inv_l00 = 1.0 / l00;
            let val = c + 0.5 * (y0 * y0) + HALF_LN_2PI - l00.ln();
            ([mu0, 0.0], [inv_l00 * inv_l00, 0.0, 0.0, 0.0], val)
        } else {
            let p00 = p[0];
            let p10 = p[2];
            let p11 = p[3];
            if !(p00 > 0.0 && p00.is_finite()) {
                return Err(IrError::NotPositiveDefinite(
                    "non-positive 2x2 precision in hoisted multi-group".into(),
                ));
            }
            let l00 = p00.sqrt();
            let l10 = p10 / l00;
            let d11 = p11 - l10 * l10;
            if !d11.is_finite() || d11 <= 1e-12 * p11.abs().max(1.0) {
                return Ok(FastEval::Fallback);
            }
            let l11 = d11.sqrt();
            let y0 = b[0] / l00;
            let y1 = (b[1] - l10 * y0) / l11;
            let quad = y0 * y0 + y1 * y1;
            let val = c + 0.5 * quad + 2.0 * HALF_LN_2PI - (l00.ln() + l11.ln());
            let mu1 = y1 / l11;
            let mu0 = (y0 - l10 * mu1) / l00;
            let inv_l00 = 1.0 / l00;
            let inv_l11 = 1.0 / l11;
            let inv_l10 = -l10 * inv_l00 * inv_l11;
            let s00 = inv_l00 * inv_l00 + inv_l10 * inv_l10;
            let s10 = inv_l10 * inv_l11;
            let s11 = inv_l11 * inv_l11;
            ([mu0, mu1], [s00, s10, s10, s11], val)
        };

        for (gi, g) in self.groups.iter().enumerate() {
            let has_scales = !g.coord_scales.is_empty();
            let s = &scales[gi];
            let tau_g = taus[gi];
            let mut m_g_sum = 0.0;
            let mut d_s = [0.0_f64; 2];
            match &g.mat {
                GroupMat::Diagonal(diag) => {
                    for &(i, v) in diag {
                        let si = s[i];
                        let mii = mu[i] * mu[i] + sigma[i * d + i];
                        m_g_sum += mii * si * si * v;
                        if has_scales {
                            d_s[i] -= tau_g * mii * v * si;
                        }
                    }
                }
                GroupMat::Sparse { diag, lower } => {
                    for &(i, v) in diag {
                        let si = s[i];
                        let mii = mu[i] * mu[i] + sigma[i * d + i];
                        m_g_sum += mii * si * si * v;
                        if has_scales {
                            d_s[i] -= tau_g * mii * v * si;
                        }
                    }
                    for &(i, j, v) in lower {
                        let si = s[i];
                        let sj = s[j];
                        let mij = mu[i] * mu[j] + sigma[i * d + j];
                        m_g_sum += 2.0 * mij * si * sj * v;
                        if has_scales {
                            d_s[i] -= tau_g * mij * v * sj;
                            d_s[j] -= tau_g * mij * v * si;
                        }
                    }
                }
                GroupMat::Dense(gram) => {
                    for i in 0..d {
                        let si = s[i];
                        let row = &gram[i * d..(i + 1) * d];
                        let v_ii = row[i];
                        if v_ii != 0.0 {
                            let mii = mu[i] * mu[i] + sigma[i * d + i];
                            m_g_sum += mii * si * si * v_ii;
                            if has_scales {
                                d_s[i] -= tau_g * mii * v_ii * si;
                            }
                        }
                        for j in 0..i {
                            let v_ij = row[j];
                            if v_ij != 0.0 {
                                let sj = s[j];
                                let mij = mu[i] * mu[j] + sigma[i * d + j];
                                m_g_sum += 2.0 * mij * si * sj * v_ij;
                                if has_scales {
                                    d_s[i] -= tau_g * mij * v_ij * sj;
                                    d_s[j] -= tau_g * mij * v_ij * si;
                                }
                            }
                        }
                    }
                }
            }
            d_tau[gi] -= 0.5 * m_g_sum;
            if !g.lin_basis.is_empty() {
                let (ug, nu) = &us[gi];
                for t in 0..*nu {
                    let row = &g.lin_basis[t * d..(t + 1) * d];
                    let mut bm = 0.0;
                    for k in 0..d {
                        let rk = row[k];
                        if rk != 0.0 {
                            bm += rk * s[k] * mu[k];
                            if has_scales {
                                d_s[k] += tau_g * ug[t] * rk * mu[k];
                            }
                        }
                    }
                    d_tau[gi] += ug[t] * bm;
                    if t >= 1 {
                        d_u[gi][t] += tau_g * bm;
                    }
                }
            }
            if has_scales {
                for (k, expr) in &g.coord_scales {
                    expr.reverse_accum(src, d_s[*k], grads)?;
                }
            }
        }
        for gi in 0..k_groups {
            let g = &self.groups[gi];
            g.header
                .prec
                .backprop_tau(src, raws[gi], taus[gi], d_tau[gi], grads)?;
            for (idx, expr) in g.header.offsets.iter().enumerate() {
                expr.reverse_accum(src, d_u[gi][1 + idx], grads)?;
            }
        }
        Ok(FastEval::Ok(value))
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn eval_val_grad_with_scratch<S: SlotGradSink + ?Sized>(
        &self,
        src: &dyn SlotSource<f64>,
        scratch: &mut FastScratch,
        grads: &mut S,
    ) -> IrResult<FastEval<f64>> {
        let d = self.dim;
        let dd = d * d;
        let k_groups = self.groups.len();
        if scratch.mg_p.len() < dd {
            scratch.mg_p.resize(dd, 0.0);
        }
        if scratch.mg_b.len() < d {
            scratch.mg_b.resize(d, 0.0);
        }
        let p = &mut scratch.mg_p[..dd];
        let b = &mut scratch.mg_b[..d];
        p.fill(0.0);
        b.fill(0.0);
        let mut c = 0.0;

        scratch.taus.clear();
        scratch.raws.clear();
        scratch.us.clear();
        scratch.d_tau.clear();
        scratch.d_tau.resize(k_groups, 0.0);
        scratch.d_u.clear();
        scratch.traces.clear();
        scratch.traces.resize(k_groups, 0.0);
        if self.any_coord_scales {
            let need = k_groups * d;
            if scratch.mg_scales.len() < need {
                scratch.mg_scales.resize(need, 1.0);
            }
        }

        for (gi, g) in self.groups.iter().enumerate() {
            let (tau, ln_norm, raw) = match g.header.prec.eval_f64(src)? {
                GroupPrecF64::Valid { tau, ln_norm, raw } => (tau, ln_norm, raw),
                GroupPrecF64::OverflowOrUnderflow => return Ok(FastEval::Fallback),
                GroupPrecF64::Invalid => return Ok(FastEval::Ok(f64::NEG_INFINITY)),
            };
            let mut u_buf = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let nu = g.header.eval_u_f64_buf(src, &mut u_buf)?;
            let mut qu = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            let Some(rest) = g
                .header
                .eval_rest_and_qu_checked_f64_buf(tau, &u_buf[..nu], &mut qu)
            else {
                return Ok(FastEval::Fallback);
            };
            c = c + ln_norm + g.header.const_alpha - (tau * rest) * 0.5;
            scratch.d_tau[gi] -= 0.5 * rest;
            let mut du = [0.0_f64; MAX_GROUP_OFFSETS + 1];
            for t in 1..nu {
                du[t] -= tau * qu[t];
            }
            if g.coord_scales.is_empty() {
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * v;
                        }
                        for &(i, j, v) in lower {
                            p[i * d + j] += tau * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            for j in 0..=i {
                                p[row_off + j] += tau * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            b[k] += ct * row[k];
                        }
                    }
                }
            } else {
                let s = &mut scratch.mg_scales[gi * d..(gi + 1) * d];
                s.fill(1.0);
                for (k, expr) in &g.coord_scales {
                    s[*k] = expr.eval::<f64>(src)?;
                }
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * s[i] * s[i] * v;
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            p[i * d + i] += tau * s[i] * s[i] * v;
                        }
                        for &(i, j, v) in lower {
                            p[i * d + j] += tau * s[i] * s[j] * v;
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let row_off = i * d;
                            let tsi = tau * s[i];
                            for j in 0..=i {
                                p[row_off + j] += tsi * s[j] * gram[row_off + j];
                            }
                        }
                    }
                }
                if !g.lin_basis.is_empty() {
                    for t in 0..nu {
                        let ct = tau * u_buf[t];
                        if ct == 0.0 {
                            continue;
                        }
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        for k in 0..d {
                            b[k] += ct * s[k] * row[k];
                        }
                    }
                }
            }
            scratch.taus.push(tau);
            scratch.raws.push(raw);
            scratch.us.push((u_buf, nu));
            scratch.d_u.push(du);
        }

        if !c.is_finite() {
            return Ok(FastEval::Ok(c));
        }

        let taus = &scratch.taus;
        let us = &scratch.us;
        let d_tau = &mut scratch.d_tau;
        let d_u = &mut scratch.d_u;
        let traces = &mut scratch.traces;

        if self.any_coord_scales {
            if scratch.mg_sigma.len() < dd {
                scratch.mg_sigma.resize(dd, 0.0);
            }
            if scratch.mg_d_s.len() < d {
                scratch.mg_d_s.resize(d, 0.0);
            }
            let sigma = &mut scratch.mg_sigma[..dd];
            let value = if d == 1 {
                let p00 = p[0];
                if !(p00 > 0.0 && p00.is_finite()) {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive 1x1 precision in hoisted multi-group".into(),
                    ));
                }
                let l00 = p00.sqrt();
                let y0 = b[0] / l00;
                b[0] = y0 / l00;
                let inv_l00 = 1.0 / l00;
                sigma[0] = inv_l00 * inv_l00;
                c + 0.5 * (y0 * y0) + HALF_LN_2PI - l00.ln()
            } else if d == 2 {
                let p00 = p[0];
                let p10 = p[2];
                let p11 = p[3];
                if !(p00 > 0.0 && p00.is_finite()) {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive 2x2 precision in hoisted multi-group".into(),
                    ));
                }
                let l00 = p00.sqrt();
                let l10 = p10 / l00;
                let d11 = p11 - l10 * l10;
                if !(d11 > 0.0 && d11.is_finite()) {
                    return Err(IrError::NotPositiveDefinite(
                        "non-positive 2x2 precision in hoisted multi-group".into(),
                    ));
                }
                let l11 = d11.sqrt();
                let y0 = b[0] / l00;
                let y1 = (b[1] - l10 * y0) / l11;
                let mu1 = y1 / l11;
                let mu0 = (y0 - l10 * mu1) / l00;
                b[0] = mu0;
                b[1] = mu1;
                let inv_l00 = 1.0 / l00;
                let inv_l11 = 1.0 / l11;
                let inv_l10 = -l10 * inv_l00 * inv_l11;
                let s00 = inv_l00 * inv_l00 + inv_l10 * inv_l10;
                let s10 = inv_l10 * inv_l11;
                let s11 = inv_l11 * inv_l11;
                sigma[0] = s00;
                sigma[1] = s10;
                sigma[2] = s10;
                sigma[3] = s11;
                let quad = y0 * y0 + y1 * y1;
                c + 0.5 * quad + 2.0 * HALF_LN_2PI - (l00.ln() + l11.ln())
            } else {
                if scratch.mg_diag.len() < d {
                    scratch.mg_diag.resize(d, 0.0);
                }
                for i in 0..d {
                    scratch.mg_diag[i] = p[i * d + i].abs().max(1.0);
                }
                if fast_cholesky_f64(p, d).is_err()
                    || (0..d).any(|i| {
                        let lv = p[i * d + i];
                        !lv.is_finite() || lv * lv <= 1e-12 * scratch.mg_diag[i]
                    })
                {
                    return Ok(FastEval::Fallback);
                }
                linalg::solve_lower(p, d, b);
                let v = log_z_from_factor(c, b, p, d);
                linalg::solve_upper_t(p, d, b);
                linalg::chol_inverse_sym(p, d, sigma);
                v
            };
            let mu = &*b;
            let scales_flat = &scratch.mg_scales;
            let d_s = &mut scratch.mg_d_s[..d];
            for (gi, g) in self.groups.iter().enumerate() {
                let has_scales = !g.coord_scales.is_empty();
                let s_slice = if has_scales {
                    &scales_flat[gi * d..(gi + 1) * d]
                } else {
                    &[]
                };
                let tau_g = taus[gi];
                let s_at = |idx: usize| if has_scales { s_slice[idx] } else { 1.0 };
                let mut m_g_sum = 0.0;
                if has_scales {
                    d_s.fill(0.0);
                }
                match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        for &(i, v) in diag {
                            let si = s_at(i);
                            let mii = mu[i] * mu[i] + sigma[i * d + i];
                            m_g_sum += mii * si * si * v;
                            if has_scales {
                                d_s[i] -= tau_g * mii * v * si;
                            }
                        }
                    }
                    GroupMat::Sparse { diag, lower } => {
                        for &(i, v) in diag {
                            let si = s_at(i);
                            let mii = mu[i] * mu[i] + sigma[i * d + i];
                            m_g_sum += mii * si * si * v;
                            if has_scales {
                                d_s[i] -= tau_g * mii * v * si;
                            }
                        }
                        for &(i, j, v) in lower {
                            let si = s_at(i);
                            let sj = s_at(j);
                            let mij = mu[i] * mu[j] + sigma[i * d + j];
                            m_g_sum += 2.0 * mij * si * sj * v;
                            if has_scales {
                                d_s[i] -= tau_g * mij * v * sj;
                                d_s[j] -= tau_g * mij * v * si;
                            }
                        }
                    }
                    GroupMat::Dense(gram) => {
                        for i in 0..d {
                            let si = s_at(i);
                            let row = &gram[i * d..(i + 1) * d];
                            let v_ii = row[i];
                            if v_ii != 0.0 {
                                let mii = mu[i] * mu[i] + sigma[i * d + i];
                                m_g_sum += mii * si * si * v_ii;
                                if has_scales {
                                    d_s[i] -= tau_g * mii * v_ii * si;
                                }
                            }
                            for j in 0..i {
                                let v_ij = row[j];
                                if v_ij != 0.0 {
                                    let sj = s_at(j);
                                    let mij = mu[i] * mu[j] + sigma[i * d + j];
                                    m_g_sum += 2.0 * mij * si * sj * v_ij;
                                    if has_scales {
                                        d_s[i] -= tau_g * mij * v_ij * sj;
                                        d_s[j] -= tau_g * mij * v_ij * si;
                                    }
                                }
                            }
                        }
                    }
                }
                d_tau[gi] -= 0.5 * m_g_sum;
                if !g.lin_basis.is_empty() {
                    let (ug, nu) = &us[gi];
                    for t in 0..*nu {
                        let row = &g.lin_basis[t * d..(t + 1) * d];
                        let mut bm = 0.0;
                        for k in 0..d {
                            let rk = row[k];
                            if rk != 0.0 {
                                bm += rk * s_at(k) * mu[k];
                                if has_scales {
                                    d_s[k] += tau_g * ug[t] * rk * mu[k];
                                }
                            }
                        }
                        d_tau[gi] += ug[t] * bm;
                        if t >= 1 {
                            d_u[gi][t] += tau_g * bm;
                        }
                    }
                }
                if has_scales {
                    for (k, expr) in &g.coord_scales {
                        expr.reverse_accum(src, d_s[*k], grads)?;
                    }
                }
            }
            for (gi, g) in self.groups.iter().enumerate() {
                g.header
                    .prec
                    .backprop_tau(src, scratch.raws[gi], taus[gi], d_tau[gi], grads)?;
                for (idx, expr) in g.header.offsets.iter().enumerate() {
                    expr.reverse_accum(src, d_u[gi][1 + idx], grads)?;
                }
            }
            return Ok(FastEval::Ok(value));
        }

        if scratch.mg_diag.len() < d {
            scratch.mg_diag.resize(d, 0.0);
        }
        for i in 0..d {
            scratch.mg_diag[i] = p[i * d + i].abs().max(1.0);
        }
        if fast_cholesky_f64(p, d).is_err()
            || (0..d).any(|i| {
                let lv = p[i * d + i];
                !lv.is_finite() || lv * lv <= 1e-12 * scratch.mg_diag[i]
            })
        {
            return Ok(FastEval::Fallback);
        }
        linalg::solve_lower(p, d, b);
        let value = log_z_from_factor(c, b, p, d);
        linalg::solve_upper_t(p, d, b);
        let mu = &*b;

        if k_groups == 1 && taus[0] != 0.0 {
            #[allow(clippy::cast_precision_loss)]
            {
                traces[0] = (d as f64) / taus[0];
            }
        } else if self.unique_dense_group.is_some() || self.only_diag_others {
            if scratch.mg_li.len() < dd {
                scratch.mg_li.resize(dd, 0.0);
            }
            if scratch.mg_diag.len() < d {
                scratch.mg_diag.resize(d, 0.0);
            }
            let li = &mut scratch.mg_li[..dd];
            let diag_pinv = &mut scratch.mg_diag[..d];
            compute_lower_inv_and_diag(p, d, li, diag_pinv);
            let mut sum_other = 0.0;
            for (gi, g) in self.groups.iter().enumerate() {
                if self.unique_dense_group == Some(gi) {
                    continue;
                }
                let tr = match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        diag.iter().map(|&(i, v)| diag_pinv[i] * v).sum::<f64>()
                    }
                    GroupMat::Sparse { diag, lower } => {
                        let mut s: f64 = diag.iter().map(|&(i, v)| diag_pinv[i] * v).sum();
                        for &(i, j, v) in lower {
                            s += 2.0 * v * pinv_entry_from_li(li, d, i, j);
                        }
                        s
                    }
                    GroupMat::Dense(_) => unreachable!(),
                };
                traces[gi] = tr;
                sum_other += taus[gi] * tr;
            }
            if let Some(gd) = self.unique_dense_group {
                let tau_d = taus[gd];
                if tau_d == 0.0 {
                    if scratch.mg_sigma.len() < dd {
                        scratch.mg_sigma.resize(dd, 0.0);
                    }
                    let sigma = &mut scratch.mg_sigma[..dd];
                    linalg::chol_inverse_sym(p, d, sigma);
                    if let GroupMat::Dense(gram) = &self.groups[gd].mat {
                        let mut tr = 0.0;
                        for i in 0..d {
                            tr += sigma[i * d + i] * gram[i * d + i];
                            for j in 0..i {
                                tr += 2.0 * sigma[i * d + j] * gram[i * d + j];
                            }
                        }
                        traces[gd] = tr;
                    }
                } else {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        traces[gd] = ((d as f64) - sum_other) / tau_d;
                    }
                }
            }
        } else {
            if scratch.mg_sigma.len() < dd {
                scratch.mg_sigma.resize(dd, 0.0);
            }
            let sigma = &mut scratch.mg_sigma[..dd];
            linalg::chol_inverse_sym(p, d, sigma);
            for (gi, g) in self.groups.iter().enumerate() {
                traces[gi] = match &g.mat {
                    GroupMat::Diagonal(diag) => {
                        diag.iter().map(|&(i, v)| sigma[i * d + i] * v).sum()
                    }
                    GroupMat::Sparse { diag, lower } => {
                        let mut s: f64 = diag.iter().map(|&(i, v)| sigma[i * d + i] * v).sum();
                        for &(i, j, v) in lower {
                            s += 2.0 * v * sigma[i * d + j];
                        }
                        s
                    }
                    GroupMat::Dense(gram) => {
                        let mut tr = 0.0;
                        for i in 0..d {
                            tr += sigma[i * d + i] * gram[i * d + i];
                            for j in 0..i {
                                tr += 2.0 * sigma[i * d + j] * gram[i * d + j];
                            }
                        }
                        tr
                    }
                };
            }
        }

        for (gi, g) in self.groups.iter().enumerate() {
            let mu_g_mu = match &g.mat {
                GroupMat::Diagonal(diag) => {
                    diag.iter().map(|&(i, v)| mu[i] * mu[i] * v).sum::<f64>()
                }
                GroupMat::Sparse { diag, lower } => {
                    let mut s: f64 = diag.iter().map(|&(i, v)| mu[i] * mu[i] * v).sum();
                    for &(i, j, v) in lower {
                        s += 2.0 * v * mu[i] * mu[j];
                    }
                    s
                }
                GroupMat::Dense(gram) => {
                    let mut s = 0.0;
                    for i in 0..d {
                        let mi = mu[i];
                        let row = &gram[i * d..(i + 1) * d];
                        let mut rs = row[i] * mi;
                        for j in 0..i {
                            rs += 2.0 * row[j] * mu[j];
                        }
                        s += mi * rs;
                    }
                    s
                }
            };
            d_tau[gi] -= f64::midpoint(mu_g_mu, traces[gi]);
            if !g.lin_basis.is_empty() {
                let tau_g = taus[gi];
                let (ug, nu) = &us[gi];
                for t in 0..*nu {
                    let row = &g.lin_basis[t * d..(t + 1) * d];
                    let mut bm = 0.0;
                    for k in 0..d {
                        bm += row[k] * mu[k];
                    }
                    d_tau[gi] += ug[t] * bm;
                    if t >= 1 {
                        d_u[gi][t] += tau_g * bm;
                    }
                }
            }
        }

        for (gi, g) in self.groups.iter().enumerate() {
            g.header
                .prec
                .backprop_tau(src, scratch.raws[gi], taus[gi], d_tau[gi], grads)?;
            for (idx, expr) in g.header.offsets.iter().enumerate() {
                expr.reverse_accum(src, d_u[gi][1 + idx], grads)?;
            }
        }
        Ok(FastEval::Ok(value))
    }

    pub(super) fn conditional(
        &self,
        src: &dyn SlotSource<f64>,
    ) -> IrResult<FastEval<(Vec<f64>, Vec<f64>)>> {
        let d = self.dim;
        let mut p = vec![0.0; d * d];
        let mut mean = vec![0.0; d];
        if !self.assemble_f64_into(src, &mut p, &mut mean)? {
            return Ok(FastEval::Fallback);
        }
        let p_diag: Vec<f64> = (0..d).map(|i| p[i * d + i].abs().max(1.0)).collect();
        if linalg::cholesky_f64(&mut p, d).is_err()
            || (0..d).any(|i| {
                let lv = p[i * d + i];
                !lv.is_finite() || lv * lv <= 1e-12 * p_diag[i]
            })
        {
            return Ok(FastEval::Fallback);
        }
        linalg::solve_lower(&p, d, &mut mean);
        linalg::solve_upper_t(&p, d, &mut mean);
        Ok(FastEval::Ok((mean, p)))
    }

    pub(super) fn sample_conditional(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
    ) -> IrResult<FastEval<Vec<f64>>> {
        with_fast_scratch(|scratch| {
            let d = self.dim;
            let dd = d * d;
            if scratch.mg_p.len() < dd {
                scratch.mg_p.resize(dd, 0.0);
            }
            if scratch.mg_diag.len() < d {
                scratch.mg_diag.resize(d, 0.0);
            }
            let mut y = vec![0.0; d];
            if !self.assemble_f64_into(src, &mut scratch.mg_p[..dd], &mut y)? {
                return Ok(FastEval::Fallback);
            }
            for i in 0..d {
                scratch.mg_diag[i] = scratch.mg_p[i * d + i].abs().max(1.0);
            }
            // Relative pivot guard BEFORE consuming RNG so rank-deficient / cancelled precision
            // matrices route cleanly through QR / fallback instead of sampling from roundoff noise.
            if fast_cholesky_f64(&mut scratch.mg_p[..dd], d).is_err()
                || (0..d).any(|i| {
                    let lv = scratch.mg_p[i * d + i];
                    !lv.is_finite() || lv * lv <= 1e-12 * scratch.mg_diag[i]
                })
            {
                return Ok(FastEval::Fallback);
            }
            linalg::solve_lower(&scratch.mg_p[..dd], d, &mut y);
            for yi in &mut y {
                *yi += rng.normal_f64();
            }
            linalg::solve_upper_t(&scratch.mg_p[..dd], d, &mut y);
            Ok(FastEval::Ok(y))
        })
    }
}
