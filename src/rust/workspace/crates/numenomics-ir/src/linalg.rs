//! Dense symmetric linear algebra generic over [`Real`] (Cholesky, solves, log-determinants).
//!
//! The generic path differentiates exactly through jets and encloses through intervals.
//! With the `faer` feature, large `f64` factorizations dispatch to `faer`'s blocked LLT.

use numenomics_core::simd;

use crate::error::{IrError, IrResult};
use crate::scalar::Real;

/// Size from which `f64` factorizations use `faer` (when the feature is enabled). It is as fast
/// as the kernel of `numenomics-core` or faster from here on: 1.3 to 1.9 times at 32, 1.0 to 1.3
/// at 48 to 384 (measured on `x86_64` with AVX2).
#[cfg(feature = "faer")]
const FAER_MIN_DIM: usize = 32;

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

/// `f64` Cholesky of a row-major matrix: [`simd::cholesky_in_place`], or `faer` for large ones.
///
/// # Errors
/// Returns [`IrError::NotPositiveDefinite`] when the matrix is not SPD.
pub fn cholesky_f64(a: &mut [f64], n: usize) -> IrResult<()> {
    if a.len() != n * n {
        return Err(IrError::DimensionMismatch {
            expected: n * n,
            actual: a.len(),
        });
    }
    #[cfg(feature = "faer")]
    if n >= FAER_MIN_DIM {
        return cholesky_faer(a, n);
    }
    simd::cholesky_in_place(a, n)
        .map_err(|(j, d)| IrError::NotPositiveDefinite(format!("pivot {j} = {d:?}")))
}

/// Thread-local `faer` scratch memory reused across factorizations (no per-call
/// allocation once warm; WASM-clean: single-threaded targets get one static buffer).
#[cfg(feature = "faer")]
mod faer_scratch {
    use core::cell::RefCell;

    use faer::dyn_stack::{MemBuffer, MemStack, StackReq};

    struct Scratch {
        buf: MemBuffer,
        req: StackReq,
    }

    thread_local! {
        static SCRATCH: RefCell<Option<Scratch>> = const { RefCell::new(None) };
    }

    /// Run `f` on a stack satisfying `req`, growing the cached buffer monotonically when needed
    /// (via `prev.or(req)` so alternating size/alignment requirements never ping-pong).
    pub(super) fn with_stack<R>(req: StackReq, f: impl FnOnce(&mut MemStack) -> R) -> R {
        let mut f = Some(f);
        let reused = SCRATCH.with(|cell| {
            // Re-entrant use (never expected) falls back to a fresh buffer below.
            let mut slot = cell.try_borrow_mut().ok()?;
            let fits = slot.as_ref().is_some_and(|s| {
                s.req.size_bytes() >= req.size_bytes() && s.req.align_bytes() >= req.align_bytes()
            });
            if !fits {
                let next_req = match slot.as_ref() {
                    Some(prev) => prev.req.or(req),
                    None => req,
                };
                *slot = Some(Scratch {
                    buf: MemBuffer::new(next_req),
                    req: next_req,
                });
            }
            let scratch = slot.as_mut()?;
            let f = f.take()?;
            Some(f(MemStack::new(&mut scratch.buf)))
        });
        match (reused, f) {
            (Some(r), _) => r,
            (None, Some(f)) => f(MemStack::new(&mut MemBuffer::new(req))),
            (None, None) => unreachable!("closure consumed without a result"),
        }
    }
}

#[cfg(feature = "faer")]
fn cholesky_faer(a: &mut [f64], n: usize) -> IrResult<()> {
    use faer::linalg::cholesky::llt::factor::{
        LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
    };
    use faer::{MatMut, Par, Spec};
    // Mirror the lower triangle into the upper one: the column-major view of the row-major
    // buffer is then the same symmetric matrix and faer factors it in place (no copy).
    for i in 0..n {
        for j in 0..i {
            a[j * n + i] = a[i * n + j];
        }
    }
    let req = cholesky_in_place_scratch::<f64>(n, Par::Seq, Spec::default());
    faer_scratch::with_stack(req, |stack| {
        cholesky_in_place(
            MatMut::from_column_major_slice_mut(&mut *a, n, n),
            LltRegularization::default(),
            Par::Seq,
            stack,
            Spec::default(),
        )
    })
    .map_err(|e| IrError::NotPositiveDefinite(format!("faer LLT failed: {e:?}")))?;
    // The column-major lower factor is the row-major upper triangle: transpose it back.
    for i in 0..n {
        for j in 0..i {
            a[i * n + j] = a[j * n + i];
            a[j * n + i] = 0.0;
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

/// Full symmetric inverse `A^{-1} = L^{-T} L^{-1}` (row-major, both triangles) from the
/// lower Cholesky factor `L` of `A`, written to `out` (`n x n`).
///
/// Costs `~n^3 / 3` flops (triangular inverse plus a triangular product) instead of the
/// `2 n^3` of `n` column solves; dispatches to `faer` (`Par::Seq`, reusing thread-local
/// `MemBuffer` scratch) for large `n` when enabled, and reuses caller-owned `li_scratch`
/// on the small-`n` / non-`faer` fallback path (zero heap allocations in steady state).
///
/// # Panics
/// Panics if `l` or `out` is shorter than `n * n`.
pub fn chol_inverse_sym_with_scratch(
    l: &[f64],
    n: usize,
    li_scratch: &mut Vec<f64>,
    out: &mut [f64],
) {
    assert!(l.len() >= n * n && out.len() >= n * n, "buffer too short");
    #[cfg(feature = "faer")]
    if n >= FAER_MIN_DIM {
        use faer::linalg::cholesky::llt::inverse::{inverse, inverse_scratch};
        use faer::{MatMut, MatRef, Par};
        let req = inverse_scratch::<f64>(n, Par::Seq);
        faer_scratch::with_stack(req, |stack| {
            inverse(
                MatMut::from_row_major_slice_mut(&mut out[..n * n], n, n),
                MatRef::from_row_major_slice(&l[..n * n], n, n),
                Par::Seq,
                stack,
            );
        });
        mirror_lower(out, n);
        return;
    }
    // Columns of L^{-1} stored as rows: li[j * n + i] = (L^{-1})_{ij} for i >= j.
    let nn = n * n;
    if li_scratch.len() < nn {
        li_scratch.resize(nn, 0.0);
    }
    let li = &mut li_scratch[..nn];
    for j in 0..n {
        li[j * n + j] = 1.0 / l[j * n + j];
        for i in j + 1..n {
            let s = simd::dot(&l[i * n + j..i * n + i], &li[j * n + j..j * n + i]);
            li[j * n + i] = -s / l[i * n + i];
        }
    }
    // (A^{-1})_{ij} = sum_{k >= i} (L^{-1})_{ki} (L^{-1})_{kj} for i >= j.
    for i in 0..n {
        for j in 0..=i {
            out[i * n + j] = simd::dot(&li[i * n + i..i * n + n], &li[j * n + i..j * n + n]);
        }
    }
    mirror_lower(out, n);
}

/// Full symmetric inverse `A^{-1} = L^{-T} L^{-1}` (row-major, both triangles) from the
/// lower Cholesky factor `L` of `A`, written to `out` (`n x n`).
///
/// Costs `~n^3 / 3` flops (triangular inverse plus a triangular product) instead of the
/// `2 n^3` of `n` column solves; dispatches to `faer` for large `n` when enabled.
/// Use [`chol_inverse_sym_with_scratch`] in hot loops to also avoid allocating for `n < 32`.
///
/// # Panics
/// Panics if `l` or `out` is shorter than `n * n`.
pub fn chol_inverse_sym(l: &[f64], n: usize, out: &mut [f64]) {
    let mut scratch = Vec::new();
    chol_inverse_sym_with_scratch(l, n, &mut scratch, out);
}

/// Copy the lower triangle of a row-major `n x n` matrix into its upper triangle.
fn mirror_lower(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..i {
            a[j * n + i] = a[i * n + j];
        }
    }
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

    #[test]
    fn symmetric_inverse_matches_column_solves_on_both_paths() {
        // n = 12 exercises the generic path, n = 32 and 60 the faer path (when enabled).
        let mut li_scratch = Vec::new();
        for n in [1, 12, 32, 60, 16] {
            let mut a = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    let d = (i as f64 - j as f64).abs();
                    a[i * n + j] = (-0.2 * d).exp() + if i == j { 0.3 } else { 0.0 };
                }
            }
            let mut l = a.clone();
            cholesky_f64(&mut l, n).unwrap();
            let reference = chol_inverse(&l, n);
            let mut inv = vec![f64::NAN; n * n];
            chol_inverse_sym_with_scratch(&l, n, &mut li_scratch, &mut inv);
            for i in 0..n {
                for j in 0..n {
                    let (x, y) = (inv[i * n + j], reference[i * n + j]);
                    assert!(
                        (x - y).abs() < 1e-11 * y.abs().max(1.0),
                        "n={n} ({i},{j}) {x} vs {y}"
                    );
                    assert_eq!(inv[i * n + j].to_bits(), inv[j * n + i].to_bits());
                }
            }
            // A A^{-1} = I.
            for i in 0..n {
                for j in 0..n {
                    let r: f64 = (0..n).map(|k| a[i * n + k] * inv[k * n + j]).sum();
                    let e = if i == j { 1.0 } else { 0.0 };
                    assert!((r - e).abs() < 1e-10, "n={n}: ({i},{j}) {r}");
                }
            }
        }
    }

    #[test]
    fn faer_and_generic_cholesky_agree_and_reuse_scratch() {
        // Repeated large factorizations reuse the thread-local scratch; results stay exact.
        for n in [48, 80, 50] {
            let mut a = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..=i {
                    let v = 1.0 / (1.0 + (i as f64 - j as f64).abs())
                        + if i == j { n as f64 } else { 0.0 };
                    a[i * n + j] = v;
                    // Upper triangle deliberately left as garbage: only the lower one is read.
                    a[j * n + i] = if i == j { v } else { 1e300 };
                }
            }
            let mut l1 = a.clone();
            cholesky_f64(&mut l1, n).unwrap();
            let mut l2 = a.clone();
            cholesky_in_place(&mut l2, n).unwrap();
            for (x, y) in l1.iter().zip(&l2) {
                assert!((x - y).abs() < 1e-12 * y.abs().max(1.0));
            }
        }
    }
}
