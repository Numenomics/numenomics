//! Dense kernels for the small matrices inside statistical models (a few to a few hundred rows):
//! matrix products and the symmetric eigendecomposition.
//!
//! Matrices are column-major. As in [`vmath`](crate::vmath), each kernel is compiled a second
//! time for AVX2 + FMA and selected at runtime on `x86_64`.

#![allow(clippy::inline_always, clippy::many_single_char_names)]

use crate::vmath::madd;

/// Run `$imp::<FMA>(args)` in the widest build the CPU supports.
macro_rules! widest {
    ($imp:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?) => {{
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,fma")]
            fn wide($($arg: $ty),*) $(-> $ret)? {
                $imp::<true>($($arg),*)
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2 and FMA were just detected on this CPU.
                return unsafe { wide($($arg),*) };
            }
        }
        $imp::<false>($($arg),*)
    }};
}

/// `out += A B` for `A` of shape `r x k` and `B` of shape `k x c`.
///
/// # Panics
/// Panics if a slice does not match its shape.
pub fn gemm_add((r, k, c): (usize, usize, usize), a: &[f64], b: &[f64], out: &mut [f64]) {
    let rk = r.checked_mul(k).expect("gemm_add: r * k overflows usize");
    let kc = k.checked_mul(c).expect("gemm_add: k * c overflows usize");
    let rc = r.checked_mul(c).expect("gemm_add: r * c overflows usize");
    assert_eq!((a.len(), b.len(), out.len()), (rk, kc, rc));
    if r == 0 || k == 0 {
        return;
    }
    widest!(gemm_loop(r: usize, k: usize, a: &[f64], b: &[f64], out: &mut [f64]));
}

#[inline(always)]
fn gemm_loop<const FMA: bool>(r: usize, k: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    for (out, b) in out.chunks_exact_mut(r).zip(b.chunks_exact(k)) {
        // Four columns per pass keep `out` in registers for most of the arithmetic.
        let (b4, b1) = b.as_chunks::<4>();
        let (a4, a1) = a.split_at(4 * r * b4.len());
        for (a, &[p, q, s, t]) in a4.chunks_exact(4 * r).zip(b4) {
            let (a0, a) = a.split_at(r);
            let (a1, a) = a.split_at(r);
            let (a2, a3) = a.split_at(r);
            for ((((o, &x), &y), &z), &w) in out.iter_mut().zip(a0).zip(a1).zip(a2).zip(a3) {
                let v = madd::<FMA>(x, p, *o);
                let v = madd::<FMA>(y, q, v);
                let v = madd::<FMA>(z, s, v);
                *o = madd::<FMA>(w, t, v);
            }
        }
        for (a, &p) in a1.chunks_exact(r).zip(b1) {
            axpy::<FMA>(out, p, a);
        }
    }
}

/// Write the transpose of the `r x c` matrix `a` to `out`.
///
/// # Panics
/// Panics if a slice does not have `r * c` elements.
pub fn transpose(r: usize, c: usize, a: &[f64], out: &mut [f64]) {
    let rc = r.checked_mul(c).expect("transpose: r * c overflows usize");
    assert_eq!((a.len(), out.len()), (rc, rc));
    for (j, col) in a.chunks_exact(r.max(1)).enumerate() {
        for (i, &x) in col.iter().enumerate() {
            out[j + c * i] = x;
        }
    }
}

fn validate_symmetric_eigen_dims(n: usize, a_len: usize, v_len: usize, work_len: usize) {
    let nn = n
        .checked_mul(n)
        .expect("symmetric_eigen: n * n overflows usize");
    let two_n = n
        .checked_mul(2)
        .expect("symmetric_eigen: 2 * n overflows usize");
    assert_eq!((a_len, v_len, work_len), (nn, nn, two_n));
}

/// Eigendecomposition `A = V diag(w) V'` of a symmetric `n x n` matrix, eigenvalues ascending.
///
/// `a` holds the full matrix and is destroyed; the eigenvectors are the columns of `v`. The
/// sign of an eigenvector, and the basis of a repeated eigenvalue, are arbitrary. Returns
/// `false`, with unspecified outputs, if the matrix is not finite or the iteration stalls.
///
/// # Panics
/// Panics if `a` or `v` do not have `n * n` elements, `w` not `n`, or `work` not `2 * n`,
/// or if `n * n` / `2 * n` overflows `usize`.
pub fn symmetric_eigen(a: &mut [f64], w: &mut [f64], v: &mut [f64], work: &mut [f64]) -> bool {
    validate_symmetric_eigen_dims(w.len(), a.len(), v.len(), work.len());
    widest!(eigen_loop(a: &mut [f64], w: &mut [f64], v: &mut [f64], work: &mut [f64]) -> bool)
}

#[inline(always)]
fn dot<const FMA: bool>(a: &[f64], b: &[f64]) -> f64 {
    let ((a4, a1), (b4, b1)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    let mut acc = [0.0; 4];
    for (x, y) in a4.iter().zip(b4) {
        for l in 0..4 {
            acc[l] = madd::<FMA>(x[l], y[l], acc[l]);
        }
    }
    let tail: f64 = a1.iter().zip(b1).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f64>() + tail
}

#[inline(always)]
fn axpy<const FMA: bool>(dst: &mut [f64], k: f64, x: &[f64]) {
    for (d, &x) in dst.iter_mut().zip(x) {
        *d = madd::<FMA>(x, k, *d);
    }
}

#[inline(always)]
fn eigen_loop<const FMA: bool>(
    a: &mut [f64],
    d: &mut [f64],
    v: &mut [f64],
    work: &mut [f64],
) -> bool {
    let n = d.len();
    // A scaled matrix cannot overflow in the squared norms below.
    let scale = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if !a.iter().all(|x| x.is_finite()) {
        return false;
    }
    v.fill(0.0);
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if scale == 0.0 {
        d.fill(0.0);
        return true;
    }
    for x in a.iter_mut() {
        *x /= scale;
    }
    let (e, tau) = work.split_at_mut(n);
    tridiagonalize::<FMA>(a, d, e, tau);
    // Accumulate the reflectors, last one first, so each acts on the trailing block only.
    for k in (0..n.saturating_sub(2)).rev() {
        let h = &a[k * n + k + 1..(k + 1) * n];
        for col in v.chunks_exact_mut(n).skip(k + 1) {
            let col = &mut col[k + 1..];
            axpy::<FMA>(col, -tau[k] * dot::<FMA>(h, col), h);
        }
    }
    if !implicit_ql::<FMA>(d, e, v) {
        return false;
    }
    for x in d.iter_mut() {
        *x *= scale;
    }
    // Selection sort: `n` column swaps at most.
    for i in 0..n {
        let k = (i..n).fold(i, |k, j| if d[j] < d[k] { j } else { k });
        if k != i {
            d.swap(i, k);
            let (left, right) = v.split_at_mut(k * n);
            left[i * n..(i + 1) * n].swap_with_slice(&mut right[..n]);
        }
    }
    true
}

/// Reduce the symmetric `a` to tridiagonal form with diagonal `d` and off-diagonal
/// `e[..n - 1]`. Reflector `k` is `I - tau[k] h h'` with `h` left in column `k` below the
/// diagonal.
#[inline(always)]
fn tridiagonalize<const FMA: bool>(a: &mut [f64], d: &mut [f64], e: &mut [f64], tau: &mut [f64]) {
    let n = d.len();
    e.fill(0.0);
    for k in 0..n {
        d[k] = a[k * n + k];
        if k + 2 > n {
            break;
        }
        let (done, rest) = a.split_at_mut((k + 1) * n);
        let h = &mut done[k * n + k + 1..];
        let head = h[0];
        let tail_sq = dot::<FMA>(&h[1..], &h[1..]);
        if tail_sq == 0.0 {
            (e[k], tau[k]) = (head, 0.0);
            continue;
        }
        let norm = (head * head + tail_sq).sqrt();
        let alpha = if head > 0.0 { -norm } else { norm };
        h[0] = head - alpha;
        e[k] = alpha;
        tau[k] = 1.0 / (alpha * (alpha - head));
        // p = tau A h and w = p - (tau p'h / 2) h turn the update into A -= h w' + w h'.
        let m = n - k - 1;
        let p = &mut d[k + 1..];
        p.fill(0.0);
        for (j, &hj) in h.iter().enumerate() {
            axpy::<FMA>(p, tau[k] * hj, &rest[j * n + k + 1..][..m]);
        }
        let shift = -0.5 * tau[k] * dot::<FMA>(p, h);
        axpy::<FMA>(p, shift, h);
        for j in 0..m {
            let col = &mut rest[j * n + k + 1..][..m];
            let (pj, hj) = (p[j], h[j]);
            for ((x, &hi), &pi) in col.iter_mut().zip(&*h).zip(&*p) {
                *x = madd::<FMA>(-hj, pi, madd::<FMA>(-pj, hi, *x));
            }
        }
    }
}

/// Diagonalize the tridiagonal `(d, e)` by implicitly shifted QL, applying the rotations to
/// the columns of `v`. Returns `false` if an eigenvalue does not converge.
#[inline(always)]
fn implicit_ql<const FMA: bool>(d: &mut [f64], e: &mut [f64], v: &mut [f64]) -> bool {
    const MAX_SWEEPS: usize = 60;
    let n = d.len();
    for l in 0..n {
        let mut sweeps = 0;
        loop {
            let small = |m: usize| e[m].abs() <= f64::EPSILON * (d[m].abs() + d[m + 1].abs());
            let m = (l..n - 1).find(|&m| small(m)).unwrap_or(n - 1);
            if m == l {
                break;
            }
            sweeps += 1;
            if sweeps > MAX_SWEEPS {
                return false;
            }
            // Wilkinson shift from the leading 2 x 2 block.
            let g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = (g * g + 1.0).sqrt();
            let mut g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut split = false;
            for i in (l..m).rev() {
                let (f, b) = (s * e[i], c * e[i]);
                let r = (f * f + g * g).sqrt();
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    split = true;
                    break;
                }
                let inv = 1.0 / r;
                (s, c) = (f * inv, g * inv);
                let g0 = d[i + 1] - p;
                let r = (d[i] - g0) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g0 + p;
                g = c * r - b;
                let (left, right) = v.split_at_mut((i + 1) * n);
                for (x, y) in left[i * n..].iter_mut().zip(&mut right[..n]) {
                    let (vx, vy) = (*x, *y);
                    *y = madd::<FMA>(s, vx, c * vy);
                    *x = madd::<FMA>(c, vx, -s * vy);
                }
            }
            if !split {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
    true
}

/// Overflow/underflow-safe Euclidean 2-norm of column `j` of a row-major `nrows x ncols` matrix.
fn col_two_norm(a: &[f64], nrows: usize, ncols: usize, j: usize) -> f64 {
    let mut max_abs = 0.0_f64;
    for i in 0..nrows {
        max_abs = max_abs.max(a[i * ncols + j].abs());
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let mut sum_sq = 0.0_f64;
    for i in 0..nrows {
        let s = a[i * ncols + j] / max_abs;
        sum_sq += s * s;
    }
    max_abs * sum_sq.sqrt()
}

/// Applies a Householder reflection `I - beta * v * v'` to columns `k..ncols` of a row-major
/// `nrows x ncols` matrix starting at row `k`.
fn apply_householder_cols(mat: &mut [f64], ncols: usize, k: usize, v: &[f64], beta: f64) {
    // Stream each row once per phase. Keeping the same accumulation
    // order within columns preserves the scalar Householder result.
    let rows = &mut mat[k * ncols..];
    let mut scales = vec![0.0; ncols - k];
    for (&vi, row) in v.iter().zip(rows.chunks_exact(ncols)) {
        for (d, &x) in scales.iter_mut().zip(&row[k..]) {
            *d += vi * x;
        }
    }
    for d in &mut scales {
        *d *= beta;
    }
    for (&vi, row) in v.iter().zip(rows.chunks_exact_mut(ncols)) {
        for (x, &scale) in row[k..].iter_mut().zip(&scales) {
            *x -= scale * vi;
        }
    }
}

/// Thin Householder QR decomposition `A = Q R` of a row-major `nrows x ncols` matrix
/// (`nrows >= ncols >= 1`) with canonical strictly-positive `R` diagonal (matching Stan Math's
/// `qr_thin_Q` / `qr_thin_R` sign convention).
///
/// Returns `(Q, R)` in row-major layout where `Q` has shape `nrows x ncols` (`Q' Q = I`)
/// and `R` has shape `ncols x ncols` (upper triangular with `R[j, j] > 0`).
///
/// # Errors
/// Returns an error if `nrows < ncols`, `ncols == 0`, `a.len() != nrows * ncols`, any
/// entry is non-finite, or `a` is rank-deficient.
pub fn qr_thin_row_major(
    nrows: usize,
    ncols: usize,
    a: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    if ncols == 0 || nrows < ncols {
        return Err("qr_thin requires nrows >= ncols >= 1");
    }
    let Some(expected_len) = nrows.checked_mul(ncols) else {
        return Err("qr_thin dimensions overflow usize");
    };
    if a.len() != expected_len {
        return Err("qr_thin input length does not match nrows * ncols");
    }
    if !a.iter().all(|x| x.is_finite()) {
        return Err("qr_thin input contains non-finite values");
    }

    let mut r = a.to_vec();
    let mut reflectors: Vec<(Vec<f64>, f64)> = Vec::with_capacity(ncols);

    for k in 0..ncols {
        let len = nrows - k;
        let mut v = vec![0.0; len];
        let mut max_abs = 0.0_f64;
        for i in 0..len {
            let val = r[(k + i) * ncols + k];
            v[i] = val;
            max_abs = max_abs.max(val.abs());
        }
        if max_abs == 0.0 {
            reflectors.push((v, 0.0));
            continue;
        }
        // Scale by `max_abs` to avoid intermediate overflow/underflow in squared norms.
        let mut sum_sq = 0.0_f64;
        for x in &mut v {
            *x /= max_abs;
            sum_sq += *x * *x;
        }
        let norm_scaled = sum_sq.sqrt();
        let alpha_scaled = if v[0] >= 0.0 {
            -norm_scaled
        } else {
            norm_scaled
        };
        v[0] -= alpha_scaled;
        let v_norm_sq: f64 = v.iter().map(|x| x * x).sum();
        if v_norm_sq == 0.0 {
            reflectors.push((v, 0.0));
            continue;
        }
        let beta = 2.0 / v_norm_sq;
        apply_householder_cols(&mut r, ncols, k, &v, beta);
        r[k * ncols + k] = alpha_scaled * max_abs;
        for i in 1..len {
            r[(k + i) * ncols + k] = 0.0;
        }
        reflectors.push((v, beta));
    }

    // Accumulate thin `Q` (`nrows x ncols`) from the reflectors in reverse order.
    let mut q = vec![0.0; nrows * ncols];
    for j in 0..ncols {
        q[j * ncols + j] = 1.0;
    }
    for k in (0..ncols).rev() {
        let (ref v, beta) = reflectors[k];
        if beta != 0.0 {
            apply_householder_cols(&mut q, ncols, k, v, beta);
        }
    }

    // Extract upper-triangular `R` (`ncols x ncols`) and enforce canonical `R[j, j] > 0`.
    // Reject rank-deficient matrices via column-relative criterion (`|R[j, j]| <= 1e-13 * ||X[:,j]||_2`)
    // so differently-scaled orthogonal full-rank columns (e.g. `diag(1, 1e-14)`) succeed cleanly.
    let mut r_thin = vec![0.0; ncols * ncols];
    for i in 0..ncols {
        for j in i..ncols {
            r_thin[i * ncols + j] = r[i * ncols + j];
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let rel_rank_tol = (16.0 * (nrows.max(ncols) as f64) * f64::EPSILON).max(1e-13);
    for j in 0..ncols {
        let col_norm = col_two_norm(a, nrows, ncols, j);
        if col_norm == 0.0
            || !col_norm.is_finite()
            || r_thin[j * ncols + j].abs() <= rel_rank_tol * col_norm
        {
            return Err("qr_thin requires a full-column-rank matrix");
        }
        if r_thin[j * ncols + j] < 0.0 {
            for c in j..ncols {
                r_thin[j * ncols + c] = -r_thin[j * ncols + c];
            }
            for i in 0..nrows {
                q[i * ncols + j] = -q[i * ncols + j];
            }
        }
    }
    if !q.iter().all(|x| x.is_finite()) || !r_thin.iter().all(|x| x.is_finite()) {
        return Err("qr_thin produced non-finite entries");
    }
    Ok((q, r_thin))
}

/// Dense matrix inverse `A^{-1}` of a row-major square `n x n` matrix via partial-pivoting
/// Gauss-Jordan elimination.
///
/// # Errors
/// Returns an error if `n == 0`, `a.len() != n * n`, any entry is non-finite, or the matrix
/// is singular.
pub fn matrix_inverse_row_major(n: usize, a: &[f64]) -> Result<Vec<f64>, &'static str> {
    if n == 0 {
        return Err("matrix inverse requires n >= 1");
    }
    let Some(expected_len) = n.checked_mul(n) else {
        return Err("matrix inverse dimension overflows usize");
    };
    if a.len() != expected_len {
        return Err("matrix inverse input length does not match n * n");
    }
    if !a.iter().all(|x| x.is_finite()) {
        return Err("matrix inverse input contains non-finite values");
    }

    let mut m = a.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = m[col * n + col].abs();
        for row in (col + 1)..n {
            let cand = m[row * n + col].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = row;
            }
        }
        let pivot = m[pivot_row * n + col];
        if pivot == 0.0 || !pivot.is_finite() {
            return Err("singular matrix in inverse");
        }
        if pivot_row != col {
            for j in 0..n {
                m.swap(col * n + j, pivot_row * n + j);
                inv.swap(col * n + j, pivot_row * n + j);
            }
        }
        let inv_pivot = 1.0 / pivot;
        for j in col..n {
            m[col * n + j] *= inv_pivot;
        }
        for j in 0..n {
            inv[col * n + j] *= inv_pivot;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = m[row * n + col];
            if factor != 0.0 {
                for j in col..n {
                    m[row * n + j] -= factor * m[col * n + j];
                }
                for j in 0..n {
                    inv[row * n + j] -= factor * inv[col * n + j];
                }
            }
        }
    }

    if !inv.iter().all(|x| x.is_finite()) {
        return Err("singular or ill-conditioned matrix in inverse");
    }
    Ok(inv)
}

/// In-place row-major dense LU factorization with partial pivoting (`P A = L U`).
///
/// Stores unit-lower multipliers `L[i, j]` (`i > j`) and upper triangle `U[i, j]` (`j >= i`)
/// in `a` (`n * n`, row-major), and pivot row swaps in `piv` (`n`).
///
/// Returns `false` (fail closed) if `n == 0`, dimensions mismatch, any entry is non-finite,
/// or any pivot satisfies `|U[k, k]| <= singular_rel_tol * max_abs(A)` or `<= 1e-300`.
#[must_use]
pub fn lu_factor_in_place(
    n: usize,
    a: &mut [f64],
    piv: &mut [usize],
    singular_rel_tol: f64,
) -> bool {
    let Some(expected) = n.checked_mul(n) else {
        return false;
    };
    if n == 0 || a.len() < expected || piv.len() < n {
        return false;
    }
    let mut max_abs = 0.0_f64;
    for &v in &a[..expected] {
        if !v.is_finite() {
            return false;
        }
        max_abs = max_abs.max(v.abs());
    }
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return false;
    }
    let thresh = (singular_rel_tol * max_abs).max(1e-300);

    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = a[k * n + k].abs();
        for row in (k + 1)..n {
            let cand = a[row * n + k].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= thresh {
            return false;
        }
        piv[k] = pivot_row;
        if pivot_row != k {
            for col in 0..n {
                a.swap(k * n + col, pivot_row * n + col);
            }
        }
        let inv_diag = 1.0 / a[k * n + k];
        if !inv_diag.is_finite() {
            return false;
        }
        for row in (k + 1)..n {
            let factor = a[row * n + k] * inv_diag;
            a[row * n + k] = factor;
            if factor != 0.0 {
                for col in (k + 1)..n {
                    a[row * n + col] -= factor * a[k * n + col];
                }
            }
        }
    }
    true
}

/// Solves `A x = b` in place given the LU factorization `(lu, piv)` from [`lu_factor_in_place`].
///
/// Overwrites `rhs[..n]` with `x`. Returns `false` if dimensions mismatch or any output entry
/// is non-finite.
#[must_use]
pub fn lu_solve_in_place(n: usize, lu: &[f64], piv: &[usize], rhs: &mut [f64]) -> bool {
    let Some(expected) = n.checked_mul(n) else {
        return false;
    };
    if n == 0 || lu.len() < expected || piv.len() < n || rhs.len() < n {
        return false;
    }
    // Apply row permutation P b.
    for (k, &p) in piv.iter().enumerate().take(n) {
        if p >= n {
            return false;
        }
        if p != k {
            rhs.swap(k, p);
        }
    }
    // Forward substitution: L y = P b (unit lower triangular).
    for i in 1..n {
        let mut sum = rhs[i];
        let row = &lu[i * n..i * n + i];
        for (j, &l_ij) in row.iter().enumerate() {
            sum -= l_ij * rhs[j];
        }
        rhs[i] = sum;
    }
    // Back substitution: U x = y.
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        let row = &lu[i * n..(i + 1) * n];
        for j in (i + 1)..n {
            sum -= row[j] * rhs[j];
        }
        let diag = row[i];
        let val = sum / diag;
        if !val.is_finite() {
            return false;
        }
        rhs[i] = val;
    }
    true
}

/// Solves `A^T x = b` in place given the LU factorization `(lu, piv)` of `A` from
/// [`lu_factor_in_place`].
///
/// Since `P A = L U`, `A^T = U^T L^T P`, so solving `U^T y = b`, `L^T z = y`, and applying
/// `x = P^T z` yields `A^T x = b` without re-factoring or transposing `A`.
///
/// Overwrites `rhs[..n]` with `x`. Returns `false` if dimensions mismatch or any output entry
/// is non-finite.
#[must_use]
pub fn lu_solve_transpose_in_place(n: usize, lu: &[f64], piv: &[usize], rhs: &mut [f64]) -> bool {
    let Some(expected) = n.checked_mul(n) else {
        return false;
    };
    if n == 0 || lu.len() < expected || piv.len() < n || rhs.len() < n {
        return false;
    }
    // Forward substitution: U^T y = b.
    for i in 0..n {
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= lu[j * n + i] * rhs[j];
        }
        let val = sum / lu[i * n + i];
        if !val.is_finite() {
            return false;
        }
        rhs[i] = val;
    }
    // Back substitution: L^T z = y (unit upper triangular).
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= lu[j * n + i] * rhs[j];
        }
        if !sum.is_finite() {
            return false;
        }
        rhs[i] = sum;
    }
    // Apply inverse permutation x = P^T z (reverse swap order).
    for k in (0..n).rev() {
        let p = piv[k];
        if p >= n {
            return false;
        }
        if p != k {
            rhs.swap(k, p);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic entries in `(-1, 1)`.
    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                #[allow(clippy::cast_precision_loss)]
                let x = (s >> 11) as f64;
                x / 4_503_599_627_370_496.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn products_match_the_definition_for_every_shape() {
        for (r, k, c) in [
            (1, 1, 1),
            (3, 4, 2),
            (5, 7, 3),
            (9, 9, 9),
            (4, 0, 2),
            (0, 3, 2),
        ] {
            let (a, b) = (noise(r * k, 1), noise(k * c, 2));
            let start = noise(r * c, 3);
            let (mut wide, mut portable) = (start.clone(), start.clone());
            gemm_add((r, k, c), &a, &b, &mut wide);
            if r > 0 && k > 0 {
                gemm_loop::<false>(r, k, &a, &b, &mut portable);
            }
            for j in 0..c {
                for i in 0..r {
                    let dot: f64 = (0..k).map(|l| a[i + r * l] * b[l + k * j]).sum();
                    for got in [wide[i + r * j], portable[i + r * j]] {
                        assert!((got - start[i + r * j] - dot).abs() < 1e-14);
                    }
                }
            }
        }
    }

    fn check_eigen(n: usize, a: &[f64]) {
        let top = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for wide in [true, false] {
            let (mut w, mut v, mut work) = (vec![0.0; n], vec![0.0; n * n], vec![0.0; 2 * n]);
            let mut m = a.to_vec();
            assert!(if wide {
                symmetric_eigen(&mut m, &mut w, &mut v, &mut work)
            } else {
                eigen_loop::<false>(&mut m, &mut w, &mut v, &mut work)
            });
            assert!(w.windows(2).all(|p| p[0] <= p[1]), "{w:?}");
            for i in 0..n {
                for j in 0..n {
                    let (vi, vj) = (&v[i * n..][..n], &v[j * n..][..n]);
                    let ortho = vi.iter().zip(vj).map(|(x, y)| x * y).sum::<f64>();
                    let unit = if i == j { 1.0 } else { 0.0 };
                    assert!((ortho - unit).abs() < 1e-13, "n={n} {ortho}");
                    let back: f64 = (0..n).map(|k| v[i + n * k] * w[k] * v[j + n * k]).sum();
                    assert!((back - a[i + n * j]).abs() <= 1e-13 * top, "n={n}");
                }
            }
        }
    }

    #[test]
    fn eigendecomposition_reconstructs_the_matrix() {
        for n in [1, 2, 3, 5, 12, 31] {
            let x = noise(n * n, 9);
            let sym: Vec<f64> = (0..n * n)
                .map(|i| 1e3 * (x[i] + x[(i % n) * n + i / n]))
                .collect();
            check_eigen(n, &sym);
        }
    }

    #[test]
    fn eigendecomposition_handles_repeated_and_tiny_eigenvalues() {
        let n = 12;
        check_eigen(n, &vec![0.0; n * n]);
        check_eigen(n, &vec![1e-200; n * n]);
        // A Gaussian kernel: most eigenvalues agree to rounding with the diagonal shift.
        let kernel: Vec<f64> = (0..n * n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let d = (i % n) as f64 - (i / n) as f64;
                (-0.01 * d * d).exp() + if d == 0.0 { 1e-5 } else { 0.0 }
            })
            .collect();
        check_eigen(n, &kernel);
        let mut m = vec![f64::NAN; 4];
        assert!(!symmetric_eigen(
            &mut m,
            &mut [0.0; 2],
            &mut [0.0; 4],
            &mut [0.0; 4]
        ));
    }

    #[test]
    fn transpose_swaps_rows_and_columns() {
        let a = noise(6, 4);
        let mut t = vec![0.0; 6];
        transpose(2, 3, &a, &mut t);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(t[j + 3 * i].to_bits(), a[i + 2 * j].to_bits());
            }
        }
    }

    #[test]
    fn qr_thin_and_matrix_inverse_satisfy_identities() {
        for (nrows, ncols) in [(1, 1), (3, 1), (5, 3), (8, 4), (4, 4)] {
            let a = noise(nrows * ncols, (nrows * 31 + ncols) as u64);
            let (q, r) = qr_thin_row_major(nrows, ncols, &a).expect("qr_thin succeeds");
            assert_eq!(q.len(), nrows * ncols);
            assert_eq!(r.len(), ncols * ncols);
            // R upper-triangular with canonical nonnegative diagonal.
            for i in 0..ncols {
                assert!(r[i * ncols + i] >= 0.0, "negative R diag at {i}");
                for j in 0..i {
                    assert_eq!(r[i * ncols + j], 0.0);
                }
            }
            // Q' * Q == I.
            for i in 0..ncols {
                for j in 0..ncols {
                    let dot: f64 = (0..nrows)
                        .map(|row| q[row * ncols + i] * q[row * ncols + j])
                        .sum();
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (dot - expected).abs() < 1e-13,
                        "Q'Q[{i},{j}]={dot} != {expected}"
                    );
                }
            }
            // Q * R == A.
            for i in 0..nrows {
                for j in 0..ncols {
                    let val: f64 = (0..ncols)
                        .map(|k| q[i * ncols + k] * r[k * ncols + j])
                        .sum();
                    assert!(
                        (val - a[i * ncols + j]).abs() < 1e-13,
                        "QR[{i},{j}]={val} != {}",
                        a[i * ncols + j]
                    );
                }
            }
            // R^{-1} * R == I and R * R^{-1} == I.
            let r_inv = matrix_inverse_row_major(ncols, &r).expect("R invertible");
            for i in 0..ncols {
                for j in 0..ncols {
                    let prod: f64 = (0..ncols)
                        .map(|k| r[i * ncols + k] * r_inv[k * ncols + j])
                        .sum();
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (prod - expected).abs() < 1e-12,
                        "R*R_inv[{i},{j}]={prod} != {expected}"
                    );
                }
            }
        }
        // Reject nrows < ncols, rank-deficient QR matrices, and singular inverse matrices.
        assert!(qr_thin_row_major(2, 3, &[1.0; 6]).is_err());
        assert!(qr_thin_row_major(2, 2, &[0.0, 0.0, 1.0, 0.0]).is_err());
        assert!(qr_thin_row_major(2, 2, &[0.0, 0.0, 0.0, 0.0]).is_err());
        assert!(qr_thin_row_major(2, 2, &[1.0, 2.0, 2.0, 4.0]).is_err());
        assert!(matrix_inverse_row_major(2, &[1.0, 2.0, 2.0, 4.0]).is_err());

        // Overflowing dimensions must return Err cleanly (never wrap to 0 in release).
        let huge = 1_usize << (usize::BITS / 2);
        assert!(matrix_inverse_row_major(huge, &[]).is_err());
        assert!(qr_thin_row_major(huge, huge, &[]).is_err());
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn gemm_add_panics_cleanly_on_dim_overflow() {
        let huge = 1_usize << (usize::BITS / 2);
        gemm_add((huge, huge, 0), &[], &[], &mut []);
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn transpose_panics_cleanly_on_dim_overflow() {
        let huge = 1_usize << (usize::BITS / 2);
        transpose(huge, huge, &[], &mut []);
    }

    #[test]
    fn lu_factor_solve_and_transpose_solve_exact() {
        for n in [1usize, 2, 3, 5, 8] {
            let a = noise(n * n, (n * 97 + 13) as u64);
            let b = noise(n, (n * 53 + 7) as u64);
            let mut lu = a.clone();
            let mut piv = vec![0usize; n];
            assert!(lu_factor_in_place(n, &mut lu, &mut piv, 1e-14));

            // Solve A x = b
            let mut x = b.clone();
            assert!(lu_solve_in_place(n, &lu, &piv, &mut x));
            for i in 0..n {
                let ax_i: f64 = (0..n).map(|j| a[i * n + j] * x[j]).sum();
                assert!(
                    (ax_i - b[i]).abs() < 1e-12,
                    "n={n} (A x)[{i}]={ax_i} != {}",
                    b[i]
                );
            }

            // Solve A^T y = b
            let mut y = b.clone();
            assert!(lu_solve_transpose_in_place(n, &lu, &piv, &mut y));
            for i in 0..n {
                let aty_i: f64 = (0..n).map(|j| a[j * n + i] * y[j]).sum();
                assert!(
                    (aty_i - b[i]).abs() < 1e-12,
                    "n={n} (A^T y)[{i}]={aty_i} != {}",
                    b[i]
                );
            }
        }
        // Singular and non-finite matrices must fail closed.
        let mut sing = vec![1.0, 2.0, 2.0, 4.0];
        let mut piv = vec![0usize; 2];
        assert!(!lu_factor_in_place(2, &mut sing, &mut piv, 1e-14));
        let mut zero = vec![0.0; 4];
        assert!(!lu_factor_in_place(2, &mut zero, &mut piv, 1e-14));
        let mut nan = vec![1.0, f64::NAN, 0.0, 1.0];
        assert!(!lu_factor_in_place(2, &mut nan, &mut piv, 1e-14));
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn symmetric_eigen_panics_cleanly_on_dim_overflow() {
        let huge = 1_usize << (usize::BITS / 2);
        validate_symmetric_eigen_dims(huge, 0, 0, 0);
    }
}
