//! Shared numerical, linear-algebra, and provenance utilities (native Rust; portable to `wasm32`).

use core::f64::consts::PI;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::{Mat, Par, Spec};
use numenomics_core::golden::lgamma_pos;
use numenomics_core::oracle::{NormalizationProvenance, OracleDescriptor};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::RunProvenance;
use numenomics_core::rng::{RNG_SPEC_ID, Substream};

/// `0.5 * ln(2 * pi)` (nearest IEEE-754 double `0x3fed67f1c864beb5`, unified with `numenomics-ir`).
pub const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

/// Numerically stable `ln(exp(a) + exp(b))`.
#[inline]
#[must_use]
pub(crate) fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + (-(a - b).abs()).exp().ln_1p()
}

/// Numerically stable `log(sum_i exp(xs[i]))`.
#[must_use]
pub(crate) fn log_sum_exp(xs: &[f64]) -> f64 {
    let max_x = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_x.is_finite() {
        return max_x;
    }
    let sum: f64 = xs.iter().map(|&x| (x - max_x).exp()).sum();
    max_x + sum.ln()
}

/// Dot product of two equal-length slices.
#[inline]
#[must_use]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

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
    lgamma_pos(f64::midpoint(df, d_f))
        - lgamma_pos(0.5 * df)
        - 0.5 * d_f * (df * PI).ln()
        - log_det_l_cov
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
    lgamma_pos(f64::midpoint(df, d))
        - lgamma_pos(0.5 * df)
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
    // Forward solve L * z = x - mean.
    let mut z = vec![0.0; d];
    let mut log_det_l = 0.0;
    for i in 0..d {
        let mut s = x[i] - mean[i];
        for j in 0..i {
            s -= chol_l[(i, j)] * z[j];
        }
        let diag = chol_l[(i, i)];
        z[i] = s / diag;
        log_det_l += diag.ln();
    }
    let quad: f64 = z.iter().map(|&zi| zi * zi).sum();
    lgamma_pos(f64::midpoint(df, d_f))
        - lgamma_pos(0.5 * df)
        - 0.5 * d_f * (df * PI).ln()
        - log_det_l
        - f64::midpoint(df, d_f) * (quad / df).ln_1p()
}

/// Factorize a symmetric matrix `A` with adaptive diagonal jitter via `faer` LLT Cholesky,
/// returning `(L, log_det_A)` where `A + jitter * I = L L^T`.
#[must_use]
pub(crate) fn stabilized_cholesky(a: &Mat<f64>) -> Option<(Mat<f64>, f64)> {
    let n = a.nrows();
    if n == 0 {
        return Some((Mat::zeros(0, 0), 0.0));
    }
    let mut jitter = 0.0;
    for attempt in 0..10 {
        let mut candidate = if attempt == 0 {
            a.clone()
        } else {
            let mut m = a.clone();
            for i in 0..n {
                m[(i, i)] += jitter;
            }
            m
        };
        let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
            n,
            Par::Seq,
            Spec::default(),
        ));
        if cholesky_in_place(
            candidate.as_mut(),
            LltRegularization::default(),
            Par::Seq,
            MemStack::new(&mut mem),
            Spec::default(),
        )
        .is_ok()
        {
            let mut l_mat = Mat::zeros(n, n);
            let mut log_det = 0.0;
            for i in 0..n {
                let diag = candidate[(i, i)];
                if !diag.is_finite() || diag <= 0.0 {
                    log_det = f64::NAN;
                    break;
                }
                log_det += 2.0 * diag.ln();
                for j in 0..=i {
                    l_mat[(i, j)] = candidate[(i, j)];
                }
            }
            if log_det.is_finite() {
                return Some((l_mat, log_det));
            }
        }
        jitter = if attempt == 0 { 1e-8 } else { jitter * 10.0 };
    }
    None
}

/// Solve lower-triangular `L y = b` in-place (overwriting `buf` with `y`).
#[allow(clippy::many_single_char_names)]
pub(crate) fn solve_lower_in_place(l: &Mat<f64>, buf: &mut [f64]) {
    let n = buf.len();
    for i in 0..n {
        let mut s = buf[i];
        for j in 0..i {
            s -= l[(i, j)] * buf[j];
        }
        buf[i] = s / l[(i, i)];
    }
}

/// Solve upper-triangular transpose `L^T x = y` in-place (overwriting `buf` with `x`).
#[allow(clippy::many_single_char_names)]
pub(crate) fn solve_upper_transpose_in_place(l: &Mat<f64>, buf: &mut [f64]) {
    let n = buf.len();
    for i in (0..n).rev() {
        let mut s = buf[i];
        for j in (i + 1)..n {
            s -= l[(j, i)] * buf[j];
        }
        buf[i] = s / l[(i, i)];
    }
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

/// Invert a lower-triangular matrix `L` and return `Sigma = (L L^T)^{-1}` and its lower Cholesky `L_cov`.
#[must_use]
pub(crate) fn invert_precision_chol(l_prec: &Mat<f64>) -> Option<(Mat<f64>, Mat<f64>)> {
    let n = l_prec.nrows();
    let mut cov = Mat::zeros(n, n);
    let mut col_buf = vec![0.0; n];
    for col in 0..n {
        col_buf.fill(0.0);
        col_buf[col] = 1.0;
        solve_chol_in_place(l_prec, &mut col_buf);
        for row in 0..n {
            cov[(row, col)] = col_buf[row];
        }
    }
    // Symmetrize numerically.
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = f64::midpoint(cov[(i, j)], cov[(j, i)]);
            cov[(i, j)] = avg;
            cov[(j, i)] = avg;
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
