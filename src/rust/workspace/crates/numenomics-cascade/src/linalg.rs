//! Small-to-medium dense linear algebra (row-major `f64`): Cholesky, triangular solves,
//! symmetric eigendecomposition (`faer` SIMD-blocked `self_adjoint_evd` for `n >= 32`,
//! Householder+QL for `n < 32`, cyclic Jacobi fallback), the SoftAbs positive-definite map,
//! and symmetric pseudo-inverses. Large hoisted Gaussian blocks are factorized inside
//! `numenomics-ir`.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::inverse::{
    inverse as faer_llt_inverse, inverse_scratch as faer_llt_inverse_scratch,
};
use faer::linalg::evd::{
    ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd, self_adjoint_evd_scratch,
};
use faer::linalg::matmul::triangular::{self as tri_matmul, BlockStructure};
use faer::{Accum, Auto, Mat, Par, Spec};
use numenomics_core::simd;
use numenomics_ir::linalg::cholesky_f64;

/// Dimension threshold above which [`chol_inverse`] dispatches to `faer`'s blocked `llt::inverse`
/// (`Par::Seq`, `~n^3/3` flops vs `2 n^3` for `n` column solves).
const FAER_CHOL_INV_MIN_DIM: usize = 32;

/// Dimension threshold above which [`eig_rebuild`] dispatches to `faer`'s blocked triangular
/// SYRK-style matmul (`Par::Seq`, `n^3` flops vs Level-2 row-dot loops).
const FAER_EIG_REBUILD_MIN_DIM: usize = 32;

/// Solve `L x = b` in place (lower triangular).
pub fn solve_lower(l: &[f64], n: usize, b: &mut [f64]) {
    simd::solve_lower_in_place(l, n, b);
}

/// Solve `L^T x = b` in place using unit-stride row-oriented updates (`axpy`).
pub fn solve_upper_t(l: &[f64], n: usize, b: &mut [f64]) {
    simd::solve_upper_t_in_place(l, n, b);
}

/// `y = L^T x`.
pub fn mul_lower_t(l: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    mul_lower_t_into(l, n, x, &mut y);
    y
}

/// `y = L^T x` into `y` (no allocation; row-major `L` is traversed row by row with SIMD axpy).
pub fn mul_lower_t_into(l: &[f64], n: usize, x: &[f64], y: &mut [f64]) {
    y[..n].fill(0.0);
    for k in 0..n {
        let xk = x[k];
        if xk != 0.0 {
            simd::axpy(&mut y[..=k], xk, &l[(k * n)..=(k * n + k)]);
        }
    }
}

/// `y = L x`.
pub fn mul_lower(l: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    mul_lower_into(l, n, x, &mut y);
    y
}

/// `y = L x` into `y` (no allocation; 4-row-unrolled SIMD lower-triangular matvec).
pub fn mul_lower_into(l: &[f64], n: usize, x: &[f64], y: &mut [f64]) {
    simd::lower_tri_matvec(l, n, x, y);
}

/// `ln det(L L^T) = 2 sum ln L_ii`.
pub fn chol_log_det(l: &[f64], n: usize) -> f64 {
    2.0 * (0..n).map(|i| l[i * n + i].ln()).sum::<f64>()
}

/// Solve `A x = b` with a Cholesky factor `L` of `A`.
pub fn chol_solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = b.to_vec();
    solve_lower(l, n, &mut x);
    solve_upper_t(l, n, &mut x);
    x
}

/// Solve `A x = b` in place with a Cholesky factor `L` of `A` (zero allocation).
pub fn chol_solve_in_place(l: &[f64], n: usize, b: &mut [f64]) {
    solve_lower(l, n, b);
    solve_upper_t(l, n, b);
}

/// `A^{-1}` from a Cholesky factor of `A`.
pub fn chol_inverse(l: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n >= FAER_CHOL_INV_MIN_DIM {
        // Use stride-padded column-major `faer::Mat` for both input and output to get unit-stride
        // SIMD and avoid power-of-2 cache-set aliasing at n = 256, 512, 1024.
        let l_cm = Mat::from_fn(n, n, |i, j| if i >= j { l[i * n + j] } else { 0.0 });
        let mut inv_mat = Mat::<f64>::zeros(n, n);
        let mut mem = MemBuffer::new(faer_llt_inverse_scratch::<f64>(n, Par::Seq));
        faer_llt_inverse(
            inv_mat.as_mut(),
            l_cm.as_ref(),
            Par::Seq,
            MemStack::new(&mut mem),
        );
        simd::vzeroupper();
        let mut inv = vec![0.0_f64; n * n];
        for j in 0..n {
            let col = inv_mat.col(j);
            inv[j * n + j] = col[j];
            for i in (j + 1)..n {
                let v = col[i];
                inv[i * n + j] = v;
                inv[j * n + i] = v;
            }
        }
        return inv;
    }
    let mut inv = vec![0.0; n * n];
    let mut col = vec![0.0; n];
    for c in 0..n {
        col[..c].fill(0.0);
        col[c] = 1.0 / l[c * n + c];
        for i in (c + 1)..n {
            col[i] = -simd::dot(&l[i * n + c..i * n + i], &col[c..i]) / l[i * n + i];
        }
        solve_upper_t(l, n, &mut col);
        for r in 0..n {
            inv[r * n + c] = col[r];
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = f64::midpoint(inv[i * n + j], inv[j * n + i]);
            inv[i * n + j] = avg;
            inv[j * n + i] = avg;
        }
    }
    inv
}

/// `y = A x` for row-major `A` (`rows x cols`).
pub fn matvec(a: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; rows];
    simd::gemv_row_major(a, rows, cols, x, &mut y);
    y
}

/// `y = A^T x` for row-major `A` (`rows x cols`).
pub fn matvec_t(a: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; cols];
    simd::gemv_t_accum_strided(a, rows, cols, cols, x, &mut y);
    y
}

/// Dimension threshold at which `sym_eig` switches from scalar Householder+QL
/// (`tred2`/`tql2`) to `faer`'s SIMD-blocked Householder + divide-and-conquer eigensolver.
/// Below 32, `tred2`/`tql2` has lower setup overhead; at 32+ `faer` is strictly faster and
/// avoids scalar cache-striding cliffs at `n >= 64`.
const FAER_EIG_MIN_DIM: usize = 32;

/// Divide-and-conquer recursion threshold for `faer::linalg::evd::self_adjoint_evd`.
/// Lowering from `faer`'s default of 128 to 32 activates divide-and-conquer for `n ∈ [32, 127]`
/// (including `D = 100`), beating QR iteration by ~10–15% while maintaining `< 1e-12` accuracy.
const FAER_DC_THRESHOLD: usize = 32;

/// Symmetric eigenvalues only (in no guaranteed order).
///
/// For `n >= 32`, delegates to `faer`'s `self_adjoint_evd` with `ComputeEigenvectors::No`
/// (`Par::Seq`), which is ~4–5× faster than computing full eigenvectors when only the spectrum
/// is required. Falls back to [`sym_eig`] for `n < 32` or on non-finite input / solver failure.
pub fn sym_eigvals(a: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![a[0]];
    }
    if n >= FAER_EIG_MIN_DIM
        && simd::all_finite(&a[..n * n])
        && let Some(vals) = sym_eigvals_faer(a, n)
    {
        return vals;
    }
    sym_eig(a, n).0
}

/// SIMD-blocked symmetric eigenvalues-only decomposition via `faer` (`Side::Lower`, `Par::Seq`).
fn sym_eigvals_faer(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mat = Mat::from_fn(n, n, |i, j| {
        if i >= j {
            f64::midpoint(a[i * n + j], a[j * n + i])
        } else {
            0.0
        }
    });
    let par = Par::Seq;
    let mut params = <SelfAdjointEvdParams as Auto<f64>>::auto();
    params.recursion_threshold = FAER_DC_THRESHOLD;
    let spec: Spec<SelfAdjointEvdParams, f64> = params.into();
    let mut s = Diag::<f64>::zeros(n);
    let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        n,
        ComputeEigenvectors::No,
        par,
        spec,
    ));
    let res = self_adjoint_evd(
        mat.as_ref(),
        s.as_mut(),
        None,
        par,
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
    Some(vals)
}

/// Symmetric eigendecomposition: returns `(eigenvalues, eigenvectors)` with eigenvector `k`
/// stored in column `k` of the row-major matrix (eigenvalues in no guaranteed order).
///
/// For `n >= 32`, delegates to `faer`'s SIMD-blocked `self_adjoint_evd` on the symmetrized
/// lower triangle with `Par::Seq` (strict serial/parallel bit-identity and zero Rayon
/// contention). For `2 <= n < 32`, uses Householder tridiagonalization + implicit-shift QL
/// (`tred2`/`tql2`). Non-finite input, or any solver failure, falls back to cyclic Jacobi.
pub fn sym_eig(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![a[0]], vec![1.0]);
    }
    if simd::all_finite(&a[..n * n]) {
        let res = if n >= FAER_EIG_MIN_DIM {
            sym_eig_faer(a, n)
        } else {
            sym_eig_ql(a, n)
        };
        if let Some(r) = res {
            return r;
        }
    }
    sym_eig_jacobi(a, n)
}

/// SIMD-blocked symmetric eigendecomposition via `faer` (`Side::Lower` convention, `Par::Seq`).
fn sym_eig_faer(a: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let mat = Mat::from_fn(n, n, |i, j| {
        if i >= j {
            f64::midpoint(a[i * n + j], a[j * n + i])
        } else {
            0.0
        }
    });
    let par = Par::Seq;
    let mut params = <SelfAdjointEvdParams as Auto<f64>>::auto();
    params.recursion_threshold = FAER_DC_THRESHOLD;
    let spec: Spec<SelfAdjointEvdParams, f64> = params.into();
    let mut s = Diag::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        n,
        ComputeEigenvectors::Yes,
        par,
        spec,
    ));
    let res = self_adjoint_evd(
        mat.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        par,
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
    let mut vecs = vec![0.0; n * n];
    for j in 0..n {
        let col = u.col(j);
        for i in 0..n {
            let v = col[i];
            if !v.is_finite() {
                return None;
            }
            vecs[i * n + j] = v;
        }
    }
    Some((vals, vecs))
}

/// `tred2` + `tql2` (Bowdler, Martin, Reinsch & Wilkinson; EISPACK / JAMA form).
fn sym_eig_ql(a: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            v[i * n + j] = f64::midpoint(a[i * n + j], a[j * n + i]);
        }
    }
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    // --- tred2: Householder reduction to tridiagonal form, accumulating V.
    for j in 0..n {
        d[j] = v[(n - 1) * n + j];
    }
    for i in (1..n).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for k in 0..i {
            scale += d[k].abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
                v[j * n + i] = 0.0;
            }
        } else {
            for k in 0..i {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for x in &mut e[..i] {
                *x = 0.0;
            }
            for j in 0..i {
                f = d[j];
                v[j * n + i] = f;
                g = e[j] + v[j * n + j] * f;
                for k in j + 1..i {
                    g += v[k * n + j] * d[k];
                    e[k] += v[k * n + j] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for k in j..i {
                    v[k * n + j] -= f * e[k] + g * d[k];
                }
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..n - 1 {
        v[(n - 1) * n + i] = v[i * n + i];
        v[i * n + i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = v[k * n + i + 1] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += v[k * n + i + 1] * v[k * n + j];
                }
                for k in 0..=i {
                    v[k * n + j] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            v[k * n + i + 1] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = v[(n - 1) * n + j];
        v[(n - 1) * n + j] = 0.0;
    }
    v[(n - 1) * n + n - 1] = 1.0;
    e[0] = 0.0;
    // --- tql2: implicit-shift QL on the tridiagonal (d, e), rotating V.
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0;
    let mut tst1 = 0.0_f64;
    let eps = f64::EPSILON;
    let max_iter = 30 * n.max(1);
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 && e[m].abs() > eps * tst1 {
            m += 1;
        }
        if m > l {
            let mut iter = 0;
            loop {
                iter += 1;
                if iter > max_iter {
                    return None;
                }
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for x in &mut d[l + 2..] {
                    *x -= h;
                }
                f += h;
                p = d[m];
                let mut c = 1.0;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0;
                let mut s2 = 0.0;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    for k in 0..n {
                        let row = &mut v[k * n..(k + 1) * n];
                        let hk = row[i + 1];
                        row[i + 1] = s * row[i] + c * hk;
                        row[i] = c * row[i] - s * hk;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if !(e[l].abs() > eps * tst1) {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    (d.iter().all(|x| x.is_finite()) && v.iter().all(|x| x.is_finite())).then_some((d, v))
}

/// Cyclic Jacobi rotations (robust fallback of [`sym_eig`]). Converges quadratically;
/// iterates until the off-diagonal norm is at round-off.
fn sym_eig_jacobi(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    // Symmetrize defensively.
    for i in 0..n {
        for j in 0..i {
            let s = f64::midpoint(m[i * n + j], m[j * n + i]);
            m[i * n + j] = s;
            m[j * n + i] = s;
        }
    }
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale: f64 = m
        .iter()
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt()
        .max(f64::MIN_POSITIVE);
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| m[i * n + j] * m[i * n + j])
            .sum::<f64>()
            .sqrt();
        if off <= f64::EPSILON * scale {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[p * n + q];
                if apq.abs() <= f64::MIN_POSITIVE {
                    continue;
                }
                let app = m[p * n + p];
                let aqq = m[q * n + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let mkp = m[k * n + p];
                    let mkq = m[k * n + q];
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let mpk = m[p * n + k];
                    let mqk = m[q * n + k];
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| m[i * n + i]).collect(), v)
}

/// Rebuild `V diag(f(lambda)) V^T`.
pub fn eig_rebuild(vals: &[f64], vecs: &[f64], n: usize, f: impl Fn(f64) -> f64) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let fl: Vec<f64> = vals.iter().map(|&l| f(l)).collect();
    if n >= FAER_EIG_REBUILD_MIN_DIM {
        // Build stride-padded column-major `V` and `V diag(f)` so faer's blocked triangular
        // GEMM runs with unit-stride SIMD and zero power-of-2 cache-set aliasing.
        let v_mat = Mat::from_fn(n, n, |i, j| vecs[i * n + j]);
        let mut vf_mat = Mat::<f64>::zeros(n, n);
        for (j, &s) in fl.iter().enumerate() {
            for i in 0..n {
                vf_mat[(i, j)] = v_mat[(i, j)] * s;
            }
        }
        let mut out_mat = Mat::<f64>::zeros(n, n);
        tri_matmul::matmul(
            out_mat.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Replace,
            vf_mat.as_ref(),
            BlockStructure::Rectangular,
            v_mat.transpose(),
            BlockStructure::Rectangular,
            1.0,
            Par::Seq,
        );
        simd::vzeroupper();
        let mut out = vec![0.0_f64; n * n];
        for j in 0..n {
            let col = out_mat.col(j);
            out[j * n + j] = col[j];
            for i in (j + 1)..n {
                let v = col[i];
                out[i * n + j] = v;
                out[j * n + i] = v;
            }
        }
        return out;
    }
    // Scaled rows `(V diag(f))_i`.
    let mut vf = vecs[..n * n].to_vec();
    for row in vf.chunks_exact_mut(n) {
        for (x, s) in row.iter_mut().zip(&fl) {
            *x *= s;
        }
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let v = simd::dot(&vf[i * n..(i + 1) * n], &vecs[j * n..(j + 1) * n]);
            out[i * n + j] = v;
            out[j * n + i] = v;
        }
    }
    out
}

/// SoftAbs map (Betancourt 2013) of a symmetric matrix `H` (here: the negative Hessian /
/// precision of a block): `lambda -> lambda coth(lambda / floor)`, which equals
/// `|lambda|` for `|lambda| >> floor` and is bounded below by `floor` exactly
/// (`lim_{lambda -> 0} lambda coth(lambda / floor) = floor`). The floor is a theorem/IR
/// quantity (block prior precision), never a tuning constant.
pub fn softabs(h: &[f64], n: usize, floor: f64) -> Vec<f64> {
    let (vals, vecs) = sym_eig(h, n);
    let a = floor.max(f64::MIN_POSITIVE);
    eig_rebuild(&vals, &vecs, n, |l| {
        let x = l / a;
        if x.abs() < 1e-8 {
            // Series lambda coth(lambda/a) = a (1 + x^2/3 + ...).
            a * (1.0 + x * x / 3.0)
        } else {
            l / x.tanh()
        }
    })
}

/// Moore–Penrose pseudo-inverse of a symmetric matrix, truncating eigenvalues whose
/// magnitude is below `n * eps * max|lambda|` (the numerical-rank boundary).
pub fn sym_pinv(a: &[f64], n: usize) -> Vec<f64> {
    let (vals, vecs) = sym_eig(a, n);
    let mx = vals.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let tol = n as f64 * f64::EPSILON * mx;
    eig_rebuild(
        &vals,
        &vecs,
        n,
        |l| if l.abs() > tol { 1.0 / l } else { 0.0 },
    )
}

/// Solve the symmetric positive semi-definite least-squares normal equations `A x = b`
/// with Tikhonov-free Cholesky, falling back to the pseudo-inverse when singular.
pub fn spd_solve_or_pinv(a: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut l = a.to_vec();
    if cholesky_f64(&mut l, n).is_ok() {
        chol_solve(&l, n, b)
    } else {
        let p = sym_pinv(a, n);
        matvec(&p, n, n, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::{PhaseDomain, Substream};

    /// Build a deterministic orthogonal matrix via Modified Gram-Schmidt on a seeded Gaussian.
    fn random_orthogonal(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, u32::try_from(n).unwrap_or(0), 0);
        let mut q = vec![0.0_f64; n * n];
        for col in 0..n {
            let mut v: Vec<f64> = (0..n).map(|_| rng.normal_f64()).collect();
            for prev in 0..col {
                let mut proj = 0.0;
                for i in 0..n {
                    proj += q[i * n + prev] * v[i];
                }
                for i in 0..n {
                    v[i] -= proj * q[i * n + prev];
                }
            }
            // Second pass for full machine-precision orthogonality.
            for prev in 0..col {
                let mut proj = 0.0;
                for i in 0..n {
                    proj += q[i * n + prev] * v[i];
                }
                for i in 0..n {
                    v[i] -= proj * q[i * n + prev];
                }
            }
            let nrm = simd::dot(&v, &v).sqrt();
            for i in 0..n {
                q[i * n + col] = v[i] / nrm;
            }
        }
        q
    }

    /// Construct symmetric matrix `A = Q diag(eigs) Q^T` with known exact spectrum.
    fn matrix_with_spectrum(eigs: &[f64], seed: u64) -> Vec<f64> {
        let n = eigs.len();
        let q = random_orthogonal(n, seed);
        eig_rebuild(eigs, &q, n, |l| l)
    }

    /// Verify `||V diag(vals) V^T - A_sym||_max / scale < tol` and `||V^T V - I||_max < tol`.
    fn assert_sym_eig_accurate(a: &[f64], n: usize, tol: f64, label: &str) {
        let (vals, vecs) = sym_eig(a, n);
        assert_eq!(vals.len(), n, "{label}: vals len");
        assert_eq!(vecs.len(), n * n, "{label}: vecs len");
        assert!(
            vals.iter().all(|x| x.is_finite()),
            "{label}: non-finite eigenvalue"
        );
        assert!(
            vecs.iter().all(|x| x.is_finite()),
            "{label}: non-finite eigenvector entry"
        );

        let recon = eig_rebuild(&vals, &vecs, n, |l| l);
        let mut scale = 1.0_f64;
        let mut max_rec_err = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let aij = f64::midpoint(a[i * n + j], a[j * n + i]);
                scale = scale.max(aij.abs());
                max_rec_err = max_rec_err.max((recon[i * n + j] - aij).abs());
            }
        }
        let rel_rec_err = max_rec_err / scale;
        assert!(
            rel_rec_err < tol,
            "{label}: reconstruction error {rel_rec_err:.3e} >= {tol:.3e} (abs={max_rec_err:.3e}, scale={scale:.3e})"
        );

        let mut max_orth_err = 0.0_f64;
        for c1 in 0..n {
            for c2 in 0..=c1 {
                let mut ip = 0.0;
                for r in 0..n {
                    ip += vecs[r * n + c1] * vecs[r * n + c2];
                }
                let expected = if c1 == c2 { 1.0 } else { 0.0 };
                max_orth_err = max_orth_err.max((ip - expected).abs());
            }
        }
        assert!(
            max_orth_err < tol,
            "{label}: orthogonality error {max_orth_err:.3e} >= {tol:.3e}"
        );
    }

    #[test]
    fn sym_eig_empty_and_scalar() {
        let (v0, q0) = sym_eig(&[], 0);
        assert!(v0.is_empty() && q0.is_empty());

        let (v1, q1) = sym_eig(&[-3.25], 1);
        assert_eq!(v1, vec![-3.25]);
        assert_eq!(q1, vec![1.0]);
    }

    #[test]
    fn sym_eig_accurate_across_dimensions_and_spectra() {
        const DIMS: [usize; 7] = [1, 2, 4, 16, 64, 100, 128];
        const TOL: f64 = 1e-12;

        for &d in &DIMS {
            // 1. Well-conditioned random symmetric matrix (mixed positive/negative entries).
            let mut rng = Substream::new(101, PhaseDomain::Pilot, u32::try_from(d).unwrap_or(0), 0);
            let mut a = vec![0.0_f64; d * d];
            for i in 0..d {
                a[i * d + i] = rng.normal_f64();
                for j in 0..i {
                    let v = rng.normal_f64();
                    a[i * d + j] = v;
                    a[j * d + i] = v;
                }
            }
            assert_sym_eig_accurate(&a, d, TOL, &format!("random_sym d={d}"));

            // 2. Repeated / degenerate eigenvalues (blocks of multiplicity 3..4 + zero).
            let rep_eigs: Vec<f64> = (0..d)
                .map(|i| match i % 4 {
                    0 => -2.5,
                    1 => 0.0,
                    _ => 3.5,
                })
                .collect();
            let a_rep = matrix_with_spectrum(&rep_eigs, 202);
            assert_sym_eig_accurate(&a_rep, d, TOL, &format!("repeated d={d}"));

            // 3. Ill-conditioned spectrum (kappa = 1e6) with exact eigenvalue check.
            let ill_eigs: Vec<f64> = (0..d)
                .map(|i| {
                    if d == 1 {
                        1.0
                    } else {
                        #[allow(clippy::cast_precision_loss)]
                        let frac = (i as f64) / ((d - 1) as f64);
                        10.0_f64.powf(6.0 * frac - 3.0)
                    }
                })
                .collect();
            let a_ill = matrix_with_spectrum(&ill_eigs, 303);
            assert_sym_eig_accurate(&a_ill, d, TOL, &format!("ill_cond_1e6 d={d}"));
            let (mut got_ill, _) = sym_eig(&a_ill, d);
            got_ill.sort_by(f64::total_cmp);
            for (k, (&got, &want)) in got_ill.iter().zip(&ill_eigs).enumerate() {
                let err = (got - want).abs();
                assert!(
                    err < 1e-10 * ill_eigs[d - 1],
                    "ill_cond_1e6 d={d} eig[{k}]: got {got}, want {want}, err={err:.3e}"
                );
            }

            // 4. All-negative and mixed-sign eigenvalues.
            let neg_eigs: Vec<f64> = (0..d)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let x = (i as f64) + 1.0;
                    if i % 3 == 0 { -5.0 * x } else { -0.25 * x }
                })
                .collect();
            let a_neg = matrix_with_spectrum(&neg_eigs, 404);
            assert_sym_eig_accurate(&a_neg, d, TOL, &format!("negative d={d}"));
        }
    }

    #[test]
    fn sym_eig_deterministic_and_symmetrizes_input() {
        let d = 64;
        let mut rng = Substream::new(505, PhaseDomain::Pilot, 64, 0);
        let mut a = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                a[i * d + j] = rng.normal_f64();
            }
        }
        // Intentionally non-symmetric: `sym_eig` must symmetrize `(A + A^T) / 2`.
        assert_sym_eig_accurate(&a, d, 1e-12, "asymmetric_symmetrize d=64");
        let (v1, q1) = sym_eig(&a, d);
        let (v2, q2) = sym_eig(&a, d);
        assert_eq!(v1, v2, "eigenvalues must be bitwise deterministic");
        assert_eq!(q1, q2, "eigenvectors must be bitwise deterministic");
    }

    #[test]
    fn sym_eig_matches_ql_reference_spectrum() {
        for &d in &[2_usize, 4, 16, 32, 64, 100, 128] {
            let mut rng = Substream::new(606, PhaseDomain::Pilot, u32::try_from(d).unwrap_or(0), 0);
            let mut a = vec![0.0_f64; d * d];
            for i in 0..d {
                a[i * d + i] = rng.normal_f64();
                for j in 0..i {
                    let v = rng.normal_f64();
                    a[i * d + j] = v;
                    a[j * d + i] = v;
                }
            }
            let (mut vals_faer, vecs_faer) = sym_eig_faer(&a, d).expect("faer evd");
            let (mut vals_ql, _) = sym_eig_ql(&a, d).expect("ql reference");
            // Verify faer directly even below FAER_EIG_MIN_DIM.
            let recon = eig_rebuild(&vals_faer, &vecs_faer, d, |l| l);
            let scale = a.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for k in 0..d * d {
                assert!(
                    (recon[k] - a[k]).abs() < 1e-12 * scale,
                    "d={d} faer recon[{k}] err={:.3e}",
                    (recon[k] - a[k]).abs() / scale
                );
            }
            vals_faer.sort_by(f64::total_cmp);
            vals_ql.sort_by(f64::total_cmp);
            let eig_scale = vals_ql.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (k, (&vf, &vq)) in vals_faer.iter().zip(&vals_ql).enumerate() {
                assert!(
                    (vf - vq).abs() < 1e-12 * eig_scale,
                    "d={d} eig[{k}]: faer={vf} vs ql={vq}"
                );
            }
        }
    }

    #[test]
    fn sym_eig_non_finite_does_not_panic() {
        let a = [1.0, f64::NAN, f64::NAN, 2.0];
        let (vals, vecs) = sym_eig(&a, 2);
        assert_eq!(vals.len(), 2);
        assert_eq!(vecs.len(), 4);
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn cholesky_inverse_and_eig_rebuild_thresholds_and_bad_conditions() {
        // Empty cases.
        assert_eq!(chol_inverse(&[], 0).len(), 0);
        assert_eq!(eig_rebuild(&[], &[], 0, |x| x).len(), 0);

        // Cholesky on both sides of the size where `faer` takes over (and small dims 1, 2, 64, 65).
        for &n in &[1_usize, 2, 64, 65, 255, 256, 280] {
            let mut rng = Substream::new(808, PhaseDomain::Pilot, u32::try_from(n).unwrap_or(0), 0);
            let mut a = vec![0.0_f64; n * n];
            for i in 0..n {
                a[i * n + i] = (n as f64) + 2.0;
                for j in 0..i {
                    let v = 0.05 * rng.normal_f64();
                    a[i * n + j] = v;
                    // Deliberately poison upper triangle to verify only lower is read.
                    a[j * n + i] = if n >= 256 { 1e200 } else { v };
                }
            }
            let mut l = a.clone();
            cholesky_f64(&mut l, n).expect("SPD cholesky");
            // Upper triangle must be zeroed.
            for i in 0..n {
                for j in (i + 1)..n {
                    assert_eq!(l[i * n + j], 0.0, "n={n}: non-zero upper ({i},{j})");
                }
            }
            // Spot-check reconstruction L L^T == A_lower on strided rows.
            let step = (n / 16).max(1);
            for i in (0..n).step_by(step) {
                for j in (0..=i).step_by(step) {
                    let acc = simd::dot(&l[i * n..=i * n + j], &l[j * n..=j * n + j]);
                    assert!(
                        (acc - a[i * n + j]).abs() < 1e-10 * a[i * n + j].abs().max(1.0),
                        "n={n} L*L^T({i},{j})={acc} vs {}",
                        a[i * n + j]
                    );
                }
            }
        }

        // Non-SPD and NaN/Inf at n=256 (faer path) return Err cleanly.
        let mut not_spd = vec![0.0_f64; 256 * 256];
        for i in 0..256 {
            not_spd[i * 256 + i] = if i == 200 { -1.0 } else { 2.0 };
        }
        assert!(cholesky_f64(&mut not_spd, 256).is_err());
        let mut nan_mat = vec![0.0_f64; 256 * 256];
        for i in 0..256 {
            nan_mat[i * 256 + i] = 1.0;
        }
        nan_mat[10 * 256 + 5] = f64::NAN;
        assert!(cholesky_f64(&mut nan_mat, 256).is_err());

        // chol_inverse and eig_rebuild across FAER_*_MIN_DIM = 32 boundary.
        for &n in &[1_usize, 2, 31, 32, 64, 65, 100] {
            let mut rng = Substream::new(909, PhaseDomain::Pilot, u32::try_from(n).unwrap_or(0), 0);
            let mut a = vec![0.0_f64; n * n];
            for i in 0..n {
                a[i * n + i] = (n as f64) + 2.0;
                for j in 0..i {
                    let v = 0.05 * rng.normal_f64();
                    a[i * n + j] = v;
                    a[j * n + i] = v;
                }
            }
            let mut l = a.clone();
            cholesky_f64(&mut l, n).expect("chol");
            let inv = chol_inverse(&l, n);
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(inv[i * n + j].to_bits(), inv[j * n + i].to_bits());
                    let prod = simd::dot(&a[i * n..(i + 1) * n], &inv[j * n..(j + 1) * n]);
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (prod - want).abs() < 1e-10,
                        "n={n} (A*A^-1)[({i},{j})]={prod} want {want}"
                    );
                }
            }

            // eig_rebuild vs A^{-1} using f(lam) = 1/lam.
            let (vals, vecs) = sym_eig(&a, n);
            let reb_inv = eig_rebuild(&vals, &vecs, n, f64::recip);
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(reb_inv[i * n + j].to_bits(), reb_inv[j * n + i].to_bits());
                    assert!(
                        (reb_inv[i * n + j] - inv[i * n + j]).abs() < 1e-10,
                        "n={n} eig_rebuild vs chol_inverse ({i},{j}): {} vs {}",
                        reb_inv[i * n + j],
                        inv[i * n + j]
                    );
                }
            }
        }

        // Ill-conditioned (cond = 1e10) and extreme scales (1e-100, 1e100) for eig_rebuild & chol_inverse.
        let n = 40_usize;
        let mut l_ill = vec![0.0_f64; n * n];
        for i in 0..n {
            let frac = (i as f64) / ((n - 1) as f64);
            l_ill[i * n + i] = 10.0_f64.powf(5.0 * frac);
        }
        let inv_ill = chol_inverse(&l_ill, n);
        assert!((inv_ill[0] - 1.0).abs() < 1e-12);
        assert!((inv_ill[(n - 1) * n + (n - 1)] - 1e-10).abs() < 1e-18);

        for scale in [1e-100_f64, 1e100_f64] {
            let id: Vec<f64> = (0..n * n)
                .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
                .collect();
            let vals = vec![scale; n];
            let reb = eig_rebuild(&vals, &id, n, |x| x);
            assert!((reb[0] - scale).abs() <= 1e-12 * scale);
        }
    }

    #[test]
    #[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_sym_eig_faer_vs_ql() {
        use core::hint::black_box;
        use std::time::Instant;

        println!(
            "{:>5} | {:>12} | {:>12} | {:>10}",
            "D", "ql(us)", "faer(us)", "speedup"
        );
        println!("{}", "-".repeat(49));
        for &d in &[16_usize, 32, 49, 64, 100, 128, 199] {
            let mut rng = Substream::new(707, PhaseDomain::Pilot, u32::try_from(d).unwrap_or(0), 0);
            let mut a = vec![0.0_f64; d * d];
            for i in 0..d {
                #[allow(clippy::cast_precision_loss)]
                {
                    a[i * d + i] = (d as f64) + rng.normal_f64();
                }
                for j in 0..i {
                    let v = rng.normal_f64();
                    a[i * d + j] = v;
                    a[j * d + i] = v;
                }
            }
            let iters = if d <= 32 {
                500
            } else if d <= 64 {
                150
            } else {
                40
            };
            for _ in 0..5 {
                black_box(sym_eig_ql(black_box(&a), d));
                black_box(sym_eig_faer(black_box(&a), d));
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(sym_eig_ql(black_box(&a), d));
            }
            #[allow(clippy::cast_precision_loss)]
            let ql_us = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                black_box(sym_eig_faer(black_box(&a), d));
            }
            #[allow(clippy::cast_precision_loss)]
            let faer_us = (t1.elapsed().as_secs_f64() * 1e6) / (iters as f64);

            println!(
                "{d:>5} | {ql_us:>12.2} | {faer_us:>12.2} | {:>9.2}x",
                ql_us / faer_us
            );
        }
    }

    #[test]
    fn sym_eigvals_matches_sym_eig_across_dimensions() {
        for &d in &[0_usize, 1, 2, 16, 31, 32, 64, 100] {
            let mut rng = Substream::new(909, PhaseDomain::Pilot, u32::try_from(d).unwrap_or(0), 0);
            let mut a = vec![0.0_f64; d * d];
            for i in 0..d {
                #[allow(clippy::cast_precision_loss)]
                {
                    a[i * d + i] = (i as f64) * 0.25 + rng.normal_f64();
                }
                for j in 0..i {
                    let v = 0.3 * rng.normal_f64();
                    a[i * d + j] = v;
                    a[j * d + i] = v;
                }
            }
            let mut vals_only = sym_eigvals(&a, d);
            let (mut vals_full, _) = sym_eig(&a, d);
            vals_only.sort_by(f64::total_cmp);
            vals_full.sort_by(f64::total_cmp);
            assert_eq!(vals_only.len(), vals_full.len());
            for (e1, e2) in vals_only.iter().zip(&vals_full) {
                assert!(
                    (e1 - e2).abs() <= 1e-11 * (1.0 + e2.abs()),
                    "sym_eigvals mismatch at d={d}: {e1} vs {e2}"
                );
            }
        }
    }
}
