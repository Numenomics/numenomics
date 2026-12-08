//! Small dense linear algebra (row-major `f64`): Cholesky, triangular solves, cyclic
//! Jacobi symmetric eigendecomposition, the SoftAbs positive-definite map, and symmetric
//! pseudo-inverses. Blocks here are small (plate blocks, MBAR state counts, PoE experts);
//! large hoisted Gaussian blocks are factorized inside `numenomics-ir`.

use crate::error::VNextError;

/// In-place lower Cholesky `A = L L^T` (upper triangle zeroed).
///
/// # Errors
/// Returns [`VNextError::Numerical`] if `A` is not positive definite.
pub fn cholesky(a: &mut [f64], n: usize) -> Result<(), VNextError> {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if !(d > 0.0) || !d.is_finite() {
            return Err(VNextError::Numerical(format!(
                "matrix not positive definite at pivot {j} ({d})"
            )));
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
        for k in j + 1..n {
            a[j * n + k] = 0.0;
        }
    }
    Ok(())
}

/// Solve `L x = b` in place (lower triangular).
pub fn solve_lower(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * b[k];
        }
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
    (0..n)
        .map(|i| (i..n).map(|k| l[k * n + i] * x[k]).sum())
        .collect()
}

/// `y = L x`.
pub fn mul_lower(l: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    (0..n)
        .map(|i| (0..=i).map(|k| l[i * n + k] * x[k]).sum())
        .collect()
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
        .map(|r| (0..cols).map(|c| a[r * cols + c] * x[c]).sum())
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

/// Symmetric eigendecomposition by cyclic Jacobi rotations: returns `(eigenvalues,
/// eigenvectors)` with eigenvector `k` stored in column `k` of the row-major matrix.
/// Converges quadratically; iterates until the off-diagonal norm is at round-off.
pub fn sym_eig(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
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
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = (0..n)
                .map(|k| vecs[i * n + k] * fl[k] * vecs[j * n + k])
                .sum();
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
