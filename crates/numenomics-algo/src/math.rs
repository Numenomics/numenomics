//! Shared numerical, linear-algebra, and provenance utilities (native Rust; portable to `wasm32`).

use core::f64::consts::PI;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::inverse::{
    inverse as llt_inverse, inverse_scratch as llt_inverse_scratch,
};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Mat, MatMut, Par, Spec};
use numenomics_core::oracle::{NormalizationProvenance, OracleDescriptor};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::RunProvenance;
use numenomics_core::rng::{RNG_SPEC_ID, Substream};
use numenomics_core::special::{HALF_LN_2PI, lgamma};

/// Sample `Gamma(shape, rate = 1)` using Marsaglia & Tsang (2000) with Ahrens-Dieter boost for `shape < 1`.
#[allow(clippy::many_single_char_names)]
pub(crate) fn sample_gamma(shape: f64, rng: &mut Substream) -> f64 {
    debug_assert!(shape > 0.0 && shape.is_finite());
    if shape < 1.0 {
        let g = sample_gamma(shape + 1.0, rng);
        let u = rng.uniform_f64();
        return g * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.normal_f64();
        let v_root = 1.0 + c * x;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u = rng.uniform_f64();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

/// Sample `ChiSquare(df)` = `2 * Gamma(df / 2, 1)`.
#[inline]
pub(crate) fn sample_chi2(df: f64, rng: &mut Substream) -> f64 {
    2.0 * sample_gamma(0.5 * df, rng)
}

/// Precomputed Gaussian log-normalizer `-d * 0.5 * ln(2 * pi) - sum_i ln(scale_i)`.
#[must_use]
pub(crate) fn diag_gaussian_log_norm(scale: &[f64]) -> f64 {
    scale.iter().map(|&si| -HALF_LN_2PI - si.ln()).sum()
}

/// Precomputed multivariate Student-`t(df, mean, Sigma)` log-normalizer given `log|det L|`
/// where `Sigma = L L^T` (or `-log|det L_prec|` when `Sigma = (L_prec L_prec^T)^{-1}`).
#[allow(clippy::cast_precision_loss)]
#[must_use]
pub(crate) fn mvt_log_norm(dim: usize, df: f64, log_det_l_cov: f64) -> f64 {
    let d_f = dim as f64;
    lgamma(f64::midpoint(df, d_f)) - lgamma(0.5 * df) - 0.5 * d_f * (df * PI).ln() - log_det_l_cov
}

/// Exact log-density of multivariate Gaussian `N(mean, diag(scale^2))`.
#[must_use]
pub(crate) fn diag_gaussian_log_density(x: &[f64], mean: &[f64], scale: &[f64]) -> f64 {
    let mut lp = 0.0;
    for ((&xi, &mi), &si) in x.iter().zip(mean.iter()).zip(scale.iter()) {
        let z = (xi - mi) / si;
        lp += -HALF_LN_2PI - si.ln() - 0.5 * z * z;
    }
    lp
}

/// Exact log-density of multivariate Student-`t(df, mean, diag(scale^2))` (elliptical multivariate `t`).
#[allow(clippy::cast_precision_loss, dead_code)]
#[must_use]
pub(crate) fn diag_mvt_log_density(x: &[f64], mean: &[f64], scale: &[f64], df: f64) -> f64 {
    let d = x.len() as f64;
    let mut quad = 0.0;
    let mut log_det_scale = 0.0;
    for ((&xi, &mi), &si) in x.iter().zip(mean.iter()).zip(scale.iter()) {
        let z = (xi - mi) / si;
        quad += z * z;
        log_det_scale += si.ln();
    }
    lgamma(f64::midpoint(df, d))
        - lgamma(0.5 * df)
        - 0.5 * d * (df * PI).ln()
        - log_det_scale
        - f64::midpoint(df, d) * (quad / df).ln_1p()
}

/// Exact log-density of multivariate Student-`t(df, mean, Sigma)` given lower Cholesky `L` of `Sigma` (`Sigma = L L^T`).
#[allow(clippy::cast_precision_loss)]
#[must_use]
pub(crate) fn chol_mvt_log_density(x: &[f64], mean: &[f64], chol_l: &Mat<f64>, df: f64) -> f64 {
    let d = x.len();
    let d_f = d as f64;
    // Forward solve L * z = x - mean via faer blocked triangular solve (Par::Seq).
    let mut z = Vec::with_capacity(d);
    let mut log_det_l = 0.0;
    for i in 0..d {
        z.push(x[i] - mean[i]);
        log_det_l += chol_l[(i, i)].ln();
    }
    solve_lower_in_place(chol_l, &mut z);
    let quad = numenomics_core::simd::dot(&z, &z);
    lgamma(f64::midpoint(df, d_f))
        - lgamma(0.5 * df)
        - 0.5 * d_f * (df * PI).ln()
        - log_det_l
        - f64::midpoint(df, d_f) * (quad / df).ln_1p()
}

/// Lower Cholesky factor `L` of `a = L L^T`, reading the lower triangle of `a` only; the strict
/// upper triangle of the result is zero. `None` unless every pivot is positive and finite, which
/// is the contract of `numenomics_core::simd::cholesky_in_place`. This is its counterpart for
/// column-major `Mat`, by `faer`'s blocked LLT (`Par::Seq`).
#[must_use]
pub(crate) fn cholesky_mat(mut a: Mat<f64>) -> Option<Mat<f64>> {
    let n = a.nrows();
    let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
        n,
        Par::Seq,
        Spec::default(),
    ));
    cholesky_in_place(
        a.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .ok()?;
    for j in 0..n {
        let pivot = a[(j, j)];
        if !(pivot > 0.0 && pivot.is_finite()) {
            return None;
        }
        // `faer` uses the strict upper triangle as workspace.
        for i in 0..j {
            a[(i, j)] = 0.0;
        }
    }
    Some(a)
}

/// `ln det(L L^T)` of a lower Cholesky factor `L` (Lean: `cholesky_log_det`).
#[must_use]
pub(crate) fn cholesky_log_det(l: &Mat<f64>) -> f64 {
    (0..l.nrows()).map(|i| 2.0 * l[(i, i)].ln()).sum()
}

/// Factorize a symmetric matrix `A` with adaptive diagonal jitter, returning `(L, log_det_A)`
/// where `A + jitter * I = L L^T`.
#[must_use]
pub(crate) fn stabilized_cholesky(a: &Mat<f64>) -> Option<(Mat<f64>, f64)> {
    let mut jitter = 0.0;
    for attempt in 0..10 {
        let mut candidate = a.clone();
        if attempt > 0 {
            for i in 0..a.nrows() {
                candidate[(i, i)] += jitter;
            }
        }
        if let Some(l) = cholesky_mat(candidate) {
            let log_det = cholesky_log_det(&l);
            return Some((l, log_det));
        }
        jitter = if attempt == 0 { 1e-8 } else { jitter * 10.0 };
    }
    None
}

/// Solve lower-triangular `L y = b` in-place (overwriting `buf` with `y`) using `faer` (`Par::Seq`).
#[allow(clippy::many_single_char_names)]
pub(crate) fn solve_lower_in_place(l: &Mat<f64>, buf: &mut [f64]) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    solve_lower_triangular_in_place(
        l.as_ref(),
        MatMut::from_column_major_slice_mut(buf, n, 1),
        Par::Seq,
    );
}

/// Solve upper-triangular transpose `L^T x = y` in-place (overwriting `buf` with `x`) using `faer` (`Par::Seq`).
#[allow(clippy::many_single_char_names)]
pub(crate) fn solve_upper_transpose_in_place(l: &Mat<f64>, buf: &mut [f64]) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    solve_upper_triangular_in_place(
        l.as_ref().transpose(),
        MatMut::from_column_major_slice_mut(buf, n, 1),
        Par::Seq,
    );
}

/// Solve `L L^T x = b` in-place given lower-triangular Cholesky factor `L` (overwriting `buf` with `x`).
#[inline]
pub(crate) fn solve_chol_in_place(l: &Mat<f64>, buf: &mut [f64]) {
    solve_lower_in_place(l, buf);
    solve_upper_transpose_in_place(l, buf);
}

/// Solve `L L^T x = b` given lower-triangular Cholesky factor `L`.
#[must_use]
pub(crate) fn solve_chol_vec(l: &Mat<f64>, b: &[f64]) -> Vec<f64> {
    let mut x = b.to_vec();
    solve_chol_in_place(l, &mut x);
    x
}

/// Invert a lower-triangular matrix `L` and return `Sigma = (L L^T)^{-1}` and its lower Cholesky `L_cov`
/// via `faer`'s blocked `llt::inverse` (`Par::Seq`).
#[must_use]
pub(crate) fn invert_precision_chol(l_prec: &Mat<f64>) -> Option<(Mat<f64>, Mat<f64>)> {
    let n = l_prec.nrows();
    if n == 0 {
        return Some((Mat::zeros(0, 0), Mat::zeros(0, 0)));
    }
    for i in 0..n {
        let diag = l_prec[(i, i)];
        if !diag.is_finite() || diag == 0.0 {
            return None;
        }
    }
    let mut cov = Mat::<f64>::zeros(n, n);
    let mut mem = MemBuffer::new(llt_inverse_scratch::<f64>(n, Par::Seq));
    llt_inverse(
        cov.as_mut(),
        l_prec.as_ref(),
        Par::Seq,
        MemStack::new(&mut mem),
    );
    // `llt::inverse` populates only the lower triangle; mirror to upper and check finiteness.
    for j in 0..n {
        if !cov[(j, j)].is_finite() {
            return None;
        }
        for i in (j + 1)..n {
            let v = cov[(i, j)];
            if !v.is_finite() {
                return None;
            }
            cov[(j, i)] = v;
        }
    }
    let (l_cov, _) = stabilized_cholesky(&cov)?;
    Some((cov, l_cov))
}

/// Returns `true` iff the Oracle's normalization provenance permits reporting an **absolute**
/// evidence estimate (`NormalizationProvenance::Exact` ONLY; `KnownRelative` is kept distinct
/// and never labeled as absolute evidence).
#[must_use]
pub(crate) fn can_report_evidence(desc: &OracleDescriptor) -> bool {
    desc.kind
        .density_semantics()
        .is_some_and(|sem| sem.normalization == NormalizationProvenance::Exact)
}

/// Build a canonical [`RunProvenance`] from a bound plan, oracle descriptor, and device.
#[must_use]
#[allow(clippy::trivially_copy_pass_by_ref)]
pub(crate) fn make_provenance(
    method_name: &str,
    desc: &OracleDescriptor,
    device: &ExecutionDevice,
    plan: &InferencePlan,
    notes: Vec<String>,
) -> RunProvenance {
    RunProvenance {
        method_name: method_name.to_owned(),
        oracle_name: desc.name.clone(),
        device_profile: device.profile,
        execution_precision: plan.execution_precision,
        rng_spec: RNG_SPEC_ID.to_owned(),
        root_seed: plan.seed,
        gil_bound: false,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::{PhaseDomain, Substream};

    fn make_spd_mat(d: usize, seed: u64) -> Mat<f64> {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, u32::try_from(d).unwrap_or(0), 0);
        let mut a = Mat::<f64>::zeros(d, d);
        for i in 0..d {
            #[allow(clippy::cast_precision_loss)]
            {
                a[(i, i)] = (d as f64) + 2.0;
            }
            for j in 0..i {
                let v = 0.1 * rng.normal_f64();
                a[(i, j)] = v;
                a[(j, i)] = v;
            }
        }
        a
    }

    #[test]
    fn cholesky_mat_accepts_exactly_the_positive_definite_matrices() {
        let empty = cholesky_mat(Mat::zeros(0, 0)).expect("empty product");
        assert_eq!(empty.nrows(), 0);
        for d in [1, 3, 40] {
            let good = make_spd_mat(d, 7);
            let l = cholesky_mat(good.clone()).expect("positive definite");
            for i in 0..d {
                for j in 0..d {
                    let product: f64 = (0..d).map(|k| l[(i, k)] * l[(j, k)]).sum();
                    let scale = (good[(i, i)] * good[(j, j)]).sqrt();
                    assert!((product - good[(i, j)]).abs() < 1e-13 * scale, "{i} {j}");
                    assert!(j <= i || l[(i, j)].to_bits() == 0, "{i} {j}");
                }
            }
            for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for at in [(0, 0), (d - 1, d - 1), (d - 1, 0)] {
                    if at.0 != at.1 && bad.is_finite() {
                        continue;
                    }
                    let mut a = good.clone();
                    a[at] = bad;
                    assert!(cholesky_mat(a).is_none(), "{d} {at:?} {bad}");
                }
            }
        }
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::similar_names
    )]
    fn solve_triangular_and_mvt_accuracy_across_dims_and_edges() {
        // Empty case.
        let l0 = Mat::<f64>::zeros(0, 0);
        let mut b0: Vec<f64> = Vec::new();
        solve_lower_in_place(&l0, &mut b0);
        solve_upper_transpose_in_place(&l0, &mut b0);
        assert_eq!(b0.len(), 0);

        for &d in &[1_usize, 2, 64, 65, 100] {
            let a = make_spd_mat(d, 100 + d as u64);
            let (l, _) = stabilized_cholesky(&a).expect("spd cholesky");
            let mut rng = Substream::new(200, PhaseDomain::Pilot, u32::try_from(d).unwrap_or(0), 0);
            let b: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();

            // Verify L * y == b.
            let mut y = b.clone();
            solve_lower_in_place(&l, &mut y);
            for i in 0..d {
                let mut acc = 0.0;
                for j in 0..=i {
                    acc += l[(i, j)] * y[j];
                }
                assert!(
                    (acc - b[i]).abs() < 1e-11 * b[i].abs().max(1.0),
                    "d={d} solve_lower row {i}: {acc} vs {}",
                    b[i]
                );
            }

            // Verify L^T * x == y.
            let mut x = y.clone();
            solve_upper_transpose_in_place(&l, &mut x);
            for i in 0..d {
                let mut acc = 0.0;
                for j in i..d {
                    acc += l[(j, i)] * x[j];
                }
                assert!(
                    (acc - y[i]).abs() < 1e-11 * y[i].abs().max(1.0),
                    "d={d} solve_upper_t row {i}: {acc} vs {}",
                    y[i]
                );
            }

            // Verify chol_mvt_log_density matches scalar reference.
            let mean: Vec<f64> = (0..d).map(|_| 0.25 * rng.normal_f64()).collect();
            let pt: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            let got = chol_mvt_log_density(&pt, &mean, &l, 7.0);
            let mut z_ref = vec![0.0; d];
            let mut log_det_l = 0.0;
            for i in 0..d {
                let mut s = pt[i] - mean[i];
                for j in 0..i {
                    s -= l[(i, j)] * z_ref[j];
                }
                z_ref[i] = s / l[(i, i)];
                log_det_l += l[(i, i)].ln();
            }
            let quad_ref: f64 = z_ref.iter().map(|v| v * v).sum();
            let want = mvt_log_norm(d, 7.0, log_det_l)
                - f64::midpoint(7.0, d as f64) * (quad_ref / 7.0).ln_1p();
            assert!(
                (got - want).abs() < 1e-11 * want.abs().max(1.0),
                "d={d} mvt_log_density: got={got} want={want}"
            );
        }

        // Extreme scales (1e-100, 1e100) and NaN/Inf do not panic.
        for scale in [1e-100_f64, 1e100_f64] {
            let mut l = Mat::<f64>::zeros(2, 2);
            l[(0, 0)] = scale;
            l[(1, 1)] = scale;
            let mut b = [scale, -2.0 * scale];
            solve_lower_in_place(&l, &mut b);
            assert!((b[0] - 1.0).abs() < 1e-12 && (b[1] + 2.0).abs() < 1e-12);
        }
        let mut l_nan = Mat::<f64>::zeros(2, 2);
        l_nan[(0, 0)] = f64::NAN;
        l_nan[(1, 1)] = 1.0;
        let lp_nan = chol_mvt_log_density(&[0.0, 0.0], &[0.0, 0.0], &l_nan, 5.0);
        assert!(lp_nan.is_nan());
    }

    #[test]
    fn invert_precision_chol_accuracy_and_bad_conditions() {
        // Empty case.
        let (c0, l0) = invert_precision_chol(&Mat::<f64>::zeros(0, 0)).expect("empty");
        assert_eq!((c0.nrows(), l0.nrows()), (0, 0));

        // Dimensions including 1, 2, 64, 65, 100.
        for &d in &[1_usize, 2, 64, 65, 100] {
            let a = make_spd_mat(d, 300 + d as u64);
            let (l_prec, _) = stabilized_cholesky(&a).expect("spd cholesky");
            let (cov, l_cov) = invert_precision_chol(&l_prec).expect("invert");
            // Check exact bitwise symmetry and A * cov == I.
            for i in 0..d {
                for j in 0..d {
                    assert_eq!(cov[(i, j)].to_bits(), cov[(j, i)].to_bits());
                    let mut prod = 0.0;
                    for k in 0..d {
                        prod += a[(i, k)] * cov[(k, j)];
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (prod - want).abs() < 1e-10,
                        "d={d} (A*cov)[({i},{j})] = {prod}, want {want}"
                    );
                }
            }
            // Check L_cov * L_cov^T == cov.
            for i in 0..d {
                for j in 0..=i {
                    let mut acc = 0.0;
                    for k in 0..=j {
                        acc += l_cov[(i, k)] * l_cov[(j, k)];
                    }
                    assert!(
                        (acc - cov[(i, j)]).abs() < 1e-10,
                        "d={d} L_cov recon ({i},{j}): {acc} vs {}",
                        cov[(i, j)]
                    );
                }
            }
        }

        // Ill-conditioned diagonal precision (cond(L L^T) = 1e10).
        let mut l_ill = Mat::<f64>::zeros(4, 4);
        l_ill[(0, 0)] = 1.0;
        l_ill[(1, 1)] = 1e2;
        l_ill[(2, 2)] = 1e4;
        l_ill[(3, 3)] = 1e5;
        let (cov_ill, _) = invert_precision_chol(&l_ill).expect("ill-conditioned");
        assert!((cov_ill[(0, 0)] - 1.0).abs() < 1e-12);
        assert!((cov_ill[(3, 3)] - 1e-10).abs() < 1e-18);

        // Extreme scales (1e-50, 1e50) and singular / NaN / Inf inputs return cleanly.
        let mut l_zero = Mat::<f64>::zeros(3, 3);
        l_zero[(0, 0)] = 1.0;
        l_zero[(1, 1)] = 0.0;
        l_zero[(2, 2)] = 1.0;
        assert!(invert_precision_chol(&l_zero).is_none());

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut l_bad = Mat::<f64>::identity(3, 3);
            l_bad[(1, 0)] = bad;
            assert!(invert_precision_chol(&l_bad).is_none());
            let mut l_bad_diag = Mat::<f64>::identity(3, 3);
            l_bad_diag[(1, 1)] = bad;
            assert!(invert_precision_chol(&l_bad_diag).is_none());
        }
    }
}
