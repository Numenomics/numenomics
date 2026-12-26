//! The contracts of [`numenomics_core::stats`] and of the Cholesky factorization in
//! [`numenomics_core::simd`]. Also runs under Miri.

#![allow(clippy::float_cmp)]

use numenomics_core::simd::{cholesky_in_place, cholesky_packed_in_place, dot};
use numenomics_core::stats::{lower_median, median, median_pair, quantile_sorted};

const INF: f64 = f64::INFINITY;
const NAN: f64 = f64::NAN;

/// A fixed sequence of values in `[-1, 1)` without a pattern.
fn values(n: usize, seed: u32) -> Vec<f64> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(state) / f64::from(1_u32 << 31) - 1.0
    };
    (0..n).map(|_| next()).collect()
}

#[test]
fn medians_match_the_sorted_slice() {
    for n in 1..20 {
        // Rounding to eighths makes ties.
        for scale in [1.0, 8.0] {
            let v: Vec<f64> = (values(n, 7).iter())
                .map(|x| {
                    if scale == 1.0 {
                        *x
                    } else {
                        (x * scale).round()
                    }
                })
                .collect();
            let mut sorted = v.clone();
            sorted.sort_by(f64::total_cmp);
            let (lo, hi) = (sorted[(n - 1) / 2], sorted[n / 2]);
            assert_eq!(median_pair(&mut v.clone()), Some((lo, hi)));
            assert_eq!(median(&mut v.clone()), Some(f64::midpoint(lo, hi)));
            assert_eq!(lower_median(&mut v.clone()), Some(lo));
            assert_eq!(quantile_sorted(&sorted, 0.5), f64::midpoint(lo, hi));
        }
    }
}

#[test]
fn median_edges() {
    assert_eq!(median(&mut []), None);
    assert_eq!(median(&mut [1.0, NAN, 2.0]), None);
    assert_eq!(lower_median(&mut [NAN]), None);
    assert_eq!(median(&mut [INF, 1.0, -INF]), Some(1.0));
    assert_eq!(median(&mut [INF, 1.0]), Some(INF));
    assert_eq!(lower_median(&mut [INF, 1.0]), Some(1.0));
    assert_eq!(median(&mut [f64::MAX, f64::MAX]), Some(f64::MAX));
    assert!(median(&mut [-INF, INF]).is_some_and(f64::is_nan));
}

#[test]
fn quantile_edges() {
    assert!(quantile_sorted(&[], 0.5).is_nan());
    assert!(quantile_sorted(&[1.0, 2.0], NAN).is_nan());
    let v = [-INF, 0.0, 1.0, 3.0, INF];
    for (p, want) in [
        (-1.0, -INF),
        (0.0, -INF),
        (0.25, 0.0),
        (0.375, 0.5),
        (0.5, 1.0),
        (0.75, 3.0),
        (1.0, INF),
        (2.0, INF),
    ] {
        assert_eq!(quantile_sorted(&v, p), want, "{p}");
    }
    assert_eq!(quantile_sorted(&[4.0], 0.3), 4.0);
    assert_eq!(quantile_sorted(&[INF, INF], 0.3), INF);
}

/// `B B^T + I / 10` in row-major order.
fn positive_definite(n: usize) -> Vec<f64> {
    let b = values(n * n, 11);
    let row = |i: usize| &b[i * n..(i + 1) * n];
    (0..n * n)
        .map(|k| {
            let (i, j) = (k / n, k % n);
            dot(row(i), row(j)) + if i == j { 0.1 } else { 0.0 }
        })
        .collect()
}

fn pack(a: &[f64], n: usize) -> Vec<f64> {
    (0..n).flat_map(|i| a[i * n..=i * n + i].to_vec()).collect()
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn cholesky_reproduces_the_matrix_in_both_layouts() {
    for n in [0, 1, 2, 3, 7, 8, 9, 12, 17] {
        let a = positive_definite(n);
        let mut l = a.clone();
        // The strict upper triangle is not read.
        for i in 0..n {
            l[i * n + i + 1..(i + 1) * n].fill(NAN);
        }
        cholesky_in_place(&mut l, n).expect("positive definite");
        for i in 0..n {
            assert!(l[i * n + i] > 0.0);
            assert!(l[i * n + i + 1..(i + 1) * n].iter().all(|&x| x == 0.0));
            for j in 0..=i {
                let (r, s) = (&l[i * n..=i * n + j], &l[j * n..=j * n + j]);
                let product: f64 = r.iter().zip(s).map(|(x, y)| x * y).sum();
                let size: f64 = r.iter().zip(s).map(|(x, y)| (x * y).abs()).sum();
                let error = (product - a[i * n + j]).abs();
                let bound = 2.0 * (n + 1) as f64 * f64::EPSILON * size;
                assert!(
                    error <= bound,
                    "n {n} ({i}, {j}): {error:e} exceeds {bound:e}"
                );
            }
        }
        let mut packed = pack(&a, n);
        cholesky_packed_in_place(&mut packed, n).expect("positive definite");
        assert_eq!(packed, pack(&l, n), "n {n}");
    }
}

#[test]
fn cholesky_rejects_what_is_not_positive_definite() {
    for n in [1, 4, 9] {
        let spd = positive_definite(n);
        for bad in 0..n {
            for value in [-1.0, 0.0, NAN, INF, -INF] {
                let mut a = spd.clone();
                a[bad * n + bad] = value;
                let mut packed = pack(&a, n);
                let row = cholesky_in_place(&mut a, n).expect_err("bad pivot").0;
                assert_eq!(row, bad, "n {n}: {value}");
                let row = cholesky_packed_in_place(&mut packed, n)
                    .expect_err("bad pivot")
                    .0;
                assert_eq!(row, bad, "n {n}: {value}");
                if bad > 0 && !value.is_finite() {
                    let mut a = spd.clone();
                    a[bad * n] = value;
                    let row = cholesky_in_place(&mut a, n).expect_err("bad entry").0;
                    assert_eq!(row, bad, "n {n}: {value} below the diagonal");
                }
            }
        }
    }
}
