//! Dense symmetric linear algebra generic over [`Real`] (Cholesky, solves, log-determinants).
//!
//! The generic path differentiates exactly through jets and encloses through intervals.
//! With the `faer` feature, large `f64` factorizations dispatch to `faer`'s blocked LLT.

use crate::error::{IrError, IrResult};
use crate::scalar::Real;

/// Size from which `f64` factorizations use `faer` (when the feature is enabled).
#[cfg(feature = "faer")]
const FAER_MIN_DIM: usize = 48;

/// In-place lower Cholesky `A = L L^T` of a row-major `n x n` SPD matrix (upper triangle
/// is zeroed).
///
/// # Errors
/// Returns [`IrError::NotPositiveDefinite`] when a pivot is not certified positive.
pub fn cholesky_in_place<T: Real>(a: &mut [T], n: usize) -> IrResult<()> {
    if a.len() != n * n {
        return Err(IrError::DimensionMismatch {
            expected: n * n,
            actual: a.len(),
        });
    }
    for j in 0..n {
        let mut d = a[j * n + j].clone();
        for k in 0..j {
            d = d - a[j * n + k].sq();
        }
        if !(d.lower() > 0.0) || !d.value().is_finite() {
            return Err(IrError::NotPositiveDefinite(format!(
                "pivot {j} = {:?}",
                d.value()
            )));
        }
        let ljj = d.sqrt();
        a[j * n + j] = ljj.clone();
        let inv = ljj.recip();
        for i in j + 1..n {
            let mut s = a[i * n + j].clone();
            for k in 0..j {
                s = s - a[i * n + k].clone() * a[j * n + k].clone();
            }
            a[i * n + j] = s * inv.clone();
        }
        for i in 0..j {
            a[i * n + j] = T::cst(0.0);
        }
    }
    Ok(())
}

/// `f64` Cholesky with the `faer` fast path for large matrices.
///
/// # Errors
/// Returns [`IrError::NotPositiveDefinite`] when the matrix is not SPD.
pub fn cholesky_f64(a: &mut [f64], n: usize) -> IrResult<()> {
    #[cfg(feature = "faer")]
    if n >= FAER_MIN_DIM {
        return cholesky_faer(a, n);
    }
    cholesky_in_place(a, n)
}

#[cfg(feature = "faer")]
fn cholesky_faer(a: &mut [f64], n: usize) -> IrResult<()> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::cholesky::llt::factor::{
        LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
    };
    use faer::{Mat, Par, Spec};
    let mut m = Mat::<f64>::from_fn(n, n, |i, j| a[i * n + j]);
    let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
        n,
        Par::Seq,
        Spec::default(),
    ));
    cholesky_in_place(
        m.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .map_err(|e| IrError::NotPositiveDefinite(format!("faer LLT failed: {e:?}")))?;
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = if j <= i { m[(i, j)] } else { 0.0 };
        }
        if !(a[i * n + i] > 0.0) || !a[i * n + i].is_finite() {
            return Err(IrError::NotPositiveDefinite(format!("pivot {i}")));
        }
    }
    Ok(())
}

/// Solve `L y = b` in place.
pub fn solve_lower<T: Real>(l: &[T], n: usize, b: &mut [T]) {
    for i in 0..n {
        let mut s = b[i].clone();
        for k in 0..i {
            s = s - l[i * n + k].clone() * b[k].clone();
        }
        b[i] = s / l[i * n + i].clone();
    }
}

/// Solve `L^T x = y` in place.
pub fn solve_upper_t<T: Real>(l: &[T], n: usize, b: &mut [T]) {
    for i in (0..n).rev() {
        let mut s = b[i].clone();
        for k in i + 1..n {
            s = s - l[k * n + i].clone() * b[k].clone();
        }
        b[i] = s / l[i * n + i].clone();
    }
}

/// `ln det(A) = 2 sum ln L_ii`.
#[must_use]
pub fn chol_log_det<T: Real>(l: &[T], n: usize) -> T {
    let mut s = T::cst(0.0);
    for i in 0..n {
        s = s + l[i * n + i].ln();
    }
    s.scale(2.0)
}

/// Dense inverse from a Cholesky factor (`f64`).
#[must_use]
pub fn chol_inverse(l: &[f64], n: usize) -> Vec<f64> {
    let mut inv = vec![0.0; n * n];
    let mut col = vec![0.0; n];
    for j in 0..n {
        col.fill(0.0);
        col[j] = 1.0;
        solve_lower(l, n, &mut col);
        solve_upper_t(l, n, &mut col);
        for i in 0..n {
            inv[i * n + j] = col[i];
        }
    }
    inv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solves_spd_system() {
        let n = 60;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let d = (i as f64 - j as f64).abs();
                a[i * n + j] = (-0.1 * d * d).exp() + if i == j { 0.5 } else { 0.0 };
            }
        }
        let orig = a.clone();
        let mut l = a.clone();
        cholesky_f64(&mut l, n).unwrap();
        let mut l2 = a.clone();
        cholesky_in_place(&mut l2, n).unwrap();
        for (x, y) in l.iter().zip(&l2) {
            assert!((x - y).abs() < 1e-12);
        }
        let b: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let mut x = b.clone();
        solve_lower(&l, n, &mut x);
        solve_upper_t(&l, n, &mut x);
        for i in 0..n {
            let r: f64 = (0..n).map(|j| orig[i * n + j] * x[j]).sum();
            assert!((r - b[i]).abs() < 1e-10);
        }
        a[0] = -1.0;
        assert!(cholesky_in_place(&mut a, n).is_err());
    }
}
