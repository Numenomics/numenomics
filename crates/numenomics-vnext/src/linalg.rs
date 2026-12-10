//! Small dense linear algebra (row-major `f64`): Cholesky, triangular solves, cyclic
//! Jacobi symmetric eigendecomposition, the SoftAbs positive-definite map, and symmetric
//! pseudo-inverses. Blocks here are small (plate blocks, MBAR state counts, PoE experts);
//! large hoisted Gaussian blocks are factorized inside `numenomics-ir`.

use crate::error::VNextError;

/// Unrolled dot product (four independent accumulators, so the reduction vectorizes).
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0_f64; 4];
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (x, y) in ca.iter().zip(cb.iter()) {
        acc[0] += x[0] * y[0];
        acc[1] += x[1] * y[1];
        acc[2] += x[2] * y[2];
        acc[3] += x[3] * y[3];
    }
    let tail: f64 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail
}

/// In-place lower Cholesky `A = L L^T` (upper triangle zeroed).
///
/// Row-oriented (Cholesky–Banachiewicz): every inner product runs over two contiguous
/// row prefixes, so the `n^3 / 6` multiply-adds stream through cache and vectorize.
///
/// # Errors
/// Returns [`VNextError::Numerical`] if `A` is not positive definite.
pub fn cholesky(a: &mut [f64], n: usize) -> Result<(), VNextError> {
    for i in 0..n {
        let (done, rest) = a.split_at_mut(i * n);
        let row_i = &mut rest[..n];
        for j in 0..i {
            let row_j = &done[(j * n)..=(j * n + j)];
            let s = row_i[j] - dot(&row_i[..j], &row_j[..j]);
            row_i[j] = s / row_j[j];
        }
        let d = row_i[i] - dot(&row_i[..i], &row_i[..i]);
        if !(d > 0.0) || !d.is_finite() {
            return Err(VNextError::Numerical(format!(
                "matrix not positive definite at pivot {i} ({d})"
            )));
        }
        row_i[i] = d.sqrt();
        for v in &mut row_i[i + 1..] {
            *v = 0.0;
        }
    }
    Ok(())
}

/// Solve `L x = b` in place (lower triangular).
pub fn solve_lower(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let s = b[i] - dot(&l[i * n..i * n + i], &b[..i]);
        b[i] = s / l[i * n + i];
    }
}

/// Solve `L^T x = b` in place.
pub fn solve_upper_t(l: &[f64], n: usize, b: &mut [f64]) {
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= l[k * n + i] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
}

/// `y = L^T x`.
pub fn mul_lower_t(l: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    mul_lower_t_into(l, n, x, &mut y);
    y
}

/// `y = L^T x` into `y` (no allocation; row-major `L` is traversed row by row).
pub fn mul_lower_t_into(l: &[f64], n: usize, x: &[f64], y: &mut [f64]) {
    y[..n].fill(0.0);
    for k in 0..n {
        let xk = x[k];
        for (yi, lki) in y[..=k].iter_mut().zip(&l[(k * n)..=(k * n + k)]) {
            *yi += lki * xk;
        }
    }
}

/// `y = L x`.
pub fn mul_lower(l: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    mul_lower_into(l, n, x, &mut y);
    y
}

/// `y = L x` into `y` (no allocation).
pub fn mul_lower_into(l: &[f64], n: usize, x: &[f64], y: &mut [f64]) {
    for i in 0..n {
        y[i] = dot(&l[i * n..=i * n + i], &x[..=i]);
    }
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

/// `A^{-1}` from a Cholesky factor of `A`.
pub fn chol_inverse(l: &[f64], n: usize) -> Vec<f64> {
    let mut inv = vec![0.0; n * n];
    for c in 0..n {
        let mut e = vec![0.0; n];
        e[c] = 1.0;
        let x = chol_solve(l, n, &e);
        for r in 0..n {
            inv[r * n + c] = x[r];
        }
    }
    inv
}

/// `y = A x` for row-major `A` (`rows x cols`).
pub fn matvec(a: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    (0..rows)
        .map(|r| dot(&a[r * cols..(r + 1) * cols], &x[..cols]))
        .collect()
}

/// `y = A^T x` for row-major `A` (`rows x cols`).
pub fn matvec_t(a: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; cols];
    for r in 0..rows {
        for c in 0..cols {
            y[c] += a[r * cols + c] * x[r];
        }
    }
    y
}

/// Symmetric eigendecomposition: returns `(eigenvalues, eigenvectors)` with eigenvector `k`
/// stored in column `k` of the row-major matrix (eigenvalues in no guaranteed order).
///
/// Householder tridiagonalization followed by the implicit-shift QL iteration (EISPACK
/// `tred2` / `tql2`): `~ 9 n^3` flops in total, against `~ 6 n^3` flops **per sweep** of
/// cyclic Jacobi. Non-finite input, or a QL iteration that fails to deflate within its
/// `30 n` sweep bound, falls back to cyclic Jacobi rotations.
pub fn sym_eig(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if a[..n * n].iter().all(|x| x.is_finite())
        && let Some(r) = sym_eig_ql(a, n)
    {
        return r;
    }
    sym_eig_jacobi(a, n)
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
    let fl: Vec<f64> = vals.iter().map(|&l| f(l)).collect();
    // Scaled rows `(V diag(f))_i`, then contiguous row-row dot products (symmetric fill).
    let mut vf = vecs[..n * n].to_vec();
    for row in vf.chunks_exact_mut(n.max(1)) {
        for (x, s) in row.iter_mut().zip(&fl) {
            *x *= s;
        }
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let v = dot(&vf[i * n..(i + 1) * n], &vecs[j * n..(j + 1) * n]);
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
    if cholesky(&mut l, n).is_ok() {
        chol_solve(&l, n, b)
    } else {
        let p = sym_pinv(a, n);
        matvec(&p, n, n, b)
    }
}
