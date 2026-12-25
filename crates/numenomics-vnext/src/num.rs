//! Scalar numerics and summary statistics shared by every engine.

use core::f64::consts::TAU;

use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
use faer::{Accum, Mat, Par};
use numenomics_ir::special;

use crate::par::par_map;

/// `ln(2 pi) / 2`.
pub const HALF_LN_2PI: f64 = special::HALF_LN_2PI;

/// Numerically stable `ln sum_i exp(x_i)` (`-inf` for an empty or all `-inf` input).
pub fn logsumexp(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    m + xs.iter().map(|&x| (x - m).exp()).sum::<f64>().ln()
}

/// Normalized weights `exp(lw - max(lw)) / sum exp(lw - max(lw))` (zeros for non-finite entries).
pub fn normalize_log_weights(lw: &[f64]) -> Vec<f64> {
    let m = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return vec![0.0; lw.len()];
    }
    let mut w: Vec<f64> = lw
        .iter()
        .map(|&x| if x.is_finite() { (x - m).exp() } else { 0.0 })
        .collect();
    let total: f64 = w.iter().sum();
    if total > 0.0 && total.is_finite() {
        for wi in &mut w {
            *wi /= total;
        }
    } else {
        w.fill(0.0);
    }
    w
}

/// Kish effective sample size `1 / sum w_n^2` of normalized weights.
pub fn kish_ess(w: &[f64]) -> f64 {
    let s2: f64 = w.iter().map(|x| x * x).sum();
    if s2 > 0.0 { 1.0 / s2 } else { 0.0 }
}

/// Empirical `chi^2(pi || q)` of `N` normalized importance weights,
/// `N sum_n w_n^2 - 1 = N / ESS_Kish - 1` (zero extra evaluations; the plug-in estimate of
/// `E_q[(pi / q)^2] / Z^2 - 1`). `+inf` when no weight is positive.
pub fn chi2_hat(w: &[f64]) -> f64 {
    let ess = kish_ess(w);
    if ess > 0.0 {
        (w.len() as f64 / ess - 1.0).max(0.0)
    } else {
        f64::INFINITY
    }
}

/// `TV <= sqrt(chi^2) / 2` (from `TV <= sqrt(KL / 2)` and `KL <= ln(1 + chi^2) <= chi^2`),
/// capped at the vacuous `1` (also for `NaN`); rounding-negative inputs map to `0`. Applied
/// to [`chi2_hat`] this is an *empirical* diagnostic, to a certified `chi^2` bound a
/// population certificate ([`crate::tce::proposal::DominationCertificate::tv_upper`]).
pub fn tv_from_chi2(chi2: f64) -> f64 {
    if chi2.is_nan() {
        return 1.0;
    }
    (0.5 * chi2.max(0.0).sqrt()).min(1.0)
}

/// Upper bound `1 / sqrt(ESS)` on the largest normalized weight with Kish ESS `ess`
/// (`+inf` when `ess <= 0`, i.e. no bound).
///
/// For `w_i >= 0` with `sum w_i = 1`, `max_i w_i^2 <= sum_i w_i^2 = 1 / ESS(w)`, so
/// `max_i w_i <= 1 / sqrt(ESS(w))`; in particular an ESS gate `ESS >= tau n` caps every
/// weight at `1 / sqrt(tau n)` (pudding
/// `Phase3SMCAndResampling.smc_ess_threshold_max_weight_bound`).
pub fn ess_max_weight_bound(ess: f64) -> f64 {
    if ess > 0.0 {
        ess.sqrt().recip()
    } else {
        f64::INFINITY
    }
}

/// Invariant check for a normalized weight vector `w` and its reported Kish ESS `ess`:
/// every `w_i` is finite and non-negative, `sum w_i = 1`, and `max_i w_i <=`
/// [`ess_max_weight_bound`]`(ess)`. An all-zero `w` with `ess = 0` (no finite weight) is
/// accepted. Equalities are checked up to the floating-point summation error bound
/// `(n + 1) eps` of `n` terms (one extra rounding for the final division), so a `false`
/// flags a normalization bug, underflow, or an ESS computed from different weights.
///
/// Zero-cost in release builds when used under `debug_assert!`.
pub fn ess_max_weight_invariant(w: &[f64], ess: f64) -> bool {
    if ess.is_nan() || w.iter().any(|&x| !(x >= 0.0) || !x.is_finite()) {
        return false;
    }
    if !(ess > 0.0) {
        return w.iter().all(|&x| x == 0.0);
    }
    let slack = (w.len() + 1) as f64 * f64::EPSILON;
    let total: f64 = w.iter().sum();
    let max = w.iter().copied().fold(0.0, f64::max);
    (total - 1.0).abs() <= slack && max <= ess_max_weight_bound(ess) * (1.0 + slack)
}

/// Conditional ESS of incremental log-weights `dl` under normalized previous weights `w`:
/// `(sum w_n e^{dl_n})^2 / sum w_n e^{2 dl_n}` (Zhou, Johansen & Aston 2016), in `[0, N]`
/// when multiplied by `N` — returned here as the **fraction** in `[0, 1]`.
pub fn cess_fraction(w: &[f64], dl: &[f64]) -> f64 {
    let m = dl.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return 0.0;
    }
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    for (&wi, &d) in w.iter().zip(dl) {
        if d.is_finite() {
            let e = (d - m).exp();
            s1 += wi * e;
            s2 += wi * e * e;
        }
    }
    if s2 > 0.0 { (s1 * s1) / s2 } else { 0.0 }
}

/// Sample mean.
pub fn mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    x.iter().sum::<f64>() / x.len() as f64
}

/// Unbiased sample variance (`0` for fewer than two values).
pub fn variance(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let m = mean(x);
    x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (n - 1) as f64
}

/// Weighted mean and variance with normalized weights.
pub fn weighted_mean_var(x: &[f64], w: &[f64]) -> (f64, f64) {
    let m: f64 = x.iter().zip(w).map(|(a, b)| a * b).sum();
    let v: f64 = x.iter().zip(w).map(|(a, b)| b * (a - m) * (a - m)).sum();
    (m, v)
}

/// Standard normal CDF.
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * special::erfc(-x / core::f64::consts::SQRT_2)
}

/// Standard normal quantile (Acklam's rational approximation refined by one Halley step,
/// relative error below `1e-15` on `(0, 1)`).
pub fn norm_quantile(p: f64) -> f64 {
    if !(p > 0.0) {
        return f64::NEG_INFINITY;
    }
    if !(p < 1.0) {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let p_low = 0.024_25;
    let x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - p_low {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // One Halley refinement step on Phi(x) - p.
    let e = norm_cdf(x) - p;
    let u = e * (2.0 * core::f64::consts::PI).sqrt() * (0.5 * x * x).exp();
    x - u / (1.0 + 0.5 * x * u)
}

/// `ln Gamma(x)`.
pub fn lgamma(x: f64) -> f64 {
    special::lgamma(x)
}

/// Regularized lower incomplete gamma `P(a, x)` (series for `x < a + 1`, Lentz continued
/// fraction otherwise; Numerical Recipes §6.2, converged to machine precision).
pub fn gamma_p(a: f64, x: f64) -> f64 {
    if !(x > 0.0) {
        return 0.0;
    }
    if x.is_infinite() {
        return 1.0;
    }
    let gln = lgamma(a);
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..10_000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * f64::EPSILON {
                break;
            }
        }
        (sum.ln() - x + a * x.ln() - gln).exp().clamp(0.0, 1.0)
    } else {
        1.0 - gamma_q_cf(a, x, gln)
    }
}

/// Regularized upper incomplete gamma `Q(a, x) = 1 - P(a, x)`, evaluated directly via the
/// Lentz continued fraction for `x >= a + 1` to avoid catastrophic cancellation near `1`.
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if !(x > 0.0) {
        return 1.0;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let gln = lgamma(a);
    if x < a + 1.0 {
        (1.0 - gamma_p(a, x)).clamp(0.0, 1.0)
    } else {
        gamma_q_cf(a, x, gln)
    }
}

fn gamma_q_cf(a: f64, x: f64, gln: f64) -> f64 {
    let tiny = f64::MIN_POSITIVE / f64::EPSILON;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..10_000 {
        let an = -f64::from(i) * (f64::from(i) - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + an / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < f64::EPSILON {
            break;
        }
    }
    ((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0)
}

/// Chi-square survival function `Pr(X >= x)` for `X ~ chi^2_dof` (`1` when `dof == 0`).
pub fn chi2_sf(x: f64, dof: usize) -> f64 {
    if dof == 0 {
        return 1.0;
    }
    let a = dof as f64 / 2.0;
    if x < a + 1.0 {
        1.0 - gamma_p(a, x / 2.0)
    } else {
        gamma_q_cf(a, x / 2.0, lgamma(a))
    }
}

/// Compute symmetric row-major `d x d` weighted covariance / Gram matrix
/// `scale * sum_{t=0..n} w_t (x_t - mu_t)(x_t - mu_t)^T` using parallel chunked
/// `faer::linalg::matmul::triangular::matmul` with explicit `Par::Seq`.
///
/// - When `weights` is `None`, all sample weights are `1.0`.
/// - When `center_idx` is `None`, all samples share `centers[0]`; otherwise sample `t`
///   uses `centers[center_idx[t]]`.
/// - For tiny `d < 16` or tiny `n < 16`, or if any weight is strictly negative, falls
///   back to the direct scalar lower-triangle loop so small dimensions never regress.
/// - Deterministic chunk partitioning guarantees bit-identical results between serial
///   (`--no-default-features`) and parallel builds.
pub(crate) fn weighted_cov_syrk(
    samples: &[&[f64]],
    weights: Option<&[f64]>,
    centers: &[&[f64]],
    center_idx: Option<&[usize]>,
    d: usize,
    scale: f64,
) -> Vec<f64> {
    let n = samples.len();
    if d == 0 || n == 0 {
        return vec![0.0; d * d];
    }
    let has_neg_weight = weights.is_some_and(|w| w.iter().any(|&wi| !(wi >= 0.0)));
    if d < 16 || n < 16 || has_neg_weight {
        return weighted_cov_scalar(samples, weights, centers, center_idx, d, scale);
    }

    // Partition deterministically by total work; each task streams cache-friendly panels
    // through one local `d x d` lower-triangular accumulator using `Par::Seq`.
    let work = n.saturating_mul(d).saturating_mul(d);
    let n_tasks = if work < 524_288 {
        1
    } else {
        (work / 2_097_152).clamp(2, 16).min(n / 16).max(1)
    };
    const PANEL_COLS: usize = 512;

    let partials: Vec<Mat<f64>> = par_map(n_tasks, |tid| {
        let start = tid * n / n_tasks;
        let end = (tid + 1) * n / n_tasks;
        let mut c_local = Mat::<f64>::zeros(d, d);
        let max_panel = (end - start).min(PANEL_COLS);
        let mut y_panel = Mat::<f64>::zeros(d, max_panel);

        let mut pos = start;
        while pos < end {
            let panel_end = (pos + PANEL_COLS).min(end);
            let mut cols = 0usize;
            for t in pos..panel_end {
                let sw = match weights {
                    None => 1.0,
                    Some(w) => {
                        let wi = w[t];
                        if wi == 0.0 {
                            continue;
                        }
                        wi.sqrt()
                    }
                };
                let x = samples[t];
                let mu = match center_idx {
                    None => centers[0],
                    Some(idx) => centers[idx[t]],
                };
                let col = y_panel.col_mut(cols);
                if let Some(slice) = col.try_as_col_major_mut() {
                    let dst = slice.as_slice_mut();
                    if sw == 1.0 {
                        for j in 0..d {
                            dst[j] = x[j] - mu[j];
                        }
                    } else {
                        for j in 0..d {
                            dst[j] = sw * (x[j] - mu[j]);
                        }
                    }
                } else {
                    for j in 0..d {
                        y_panel[(j, cols)] = sw * (x[j] - mu[j]);
                    }
                }
                cols += 1;
            }
            if cols > 0 {
                let y_sub = y_panel.as_ref().subcols(0, cols);
                tri_matmul(
                    c_local.as_mut(),
                    BlockStructure::TriangularLower,
                    Accum::Add,
                    y_sub,
                    BlockStructure::Rectangular,
                    y_sub.transpose(),
                    BlockStructure::Rectangular,
                    1.0,
                    Par::Seq,
                );
            }
            pos = panel_end;
        }
        c_local
    });

    let mut iter = partials.into_iter();
    let mut c_total = iter.next().unwrap_or_else(|| Mat::<f64>::zeros(d, d));
    for part in iter {
        for j in 0..d {
            for i in j..d {
                c_total[(i, j)] += part[(i, j)];
            }
        }
    }

    let mut cov = vec![0.0; d * d];
    for j in 0..d {
        let col = c_total.col(j);
        for i in j..d {
            let v = col[i] * scale;
            cov[i * d + j] = v;
            cov[j * d + i] = v;
        }
    }
    cov
}

fn weighted_cov_scalar(
    samples: &[&[f64]],
    weights: Option<&[f64]>,
    centers: &[&[f64]],
    center_idx: Option<&[usize]>,
    d: usize,
    scale: f64,
) -> Vec<f64> {
    let mut cov = vec![0.0; d * d];
    let mut dev = vec![0.0; d];
    for (t, &x) in samples.iter().enumerate() {
        let wi = weights.map_or(1.0, |w| w[t]);
        if wi == 0.0 {
            continue;
        }
        let mu = match center_idx {
            None => centers[0],
            Some(idx) => centers[idx[t]],
        };
        for j in 0..d {
            dev[j] = x[j] - mu[j];
        }
        for i in 0..d {
            let wy = wi * dev[i];
            let row = &mut cov[(i * d)..=(i * d + i)];
            for (c, &dj) in row.iter_mut().zip(&dev[..=i]) {
                *c += wy * dj;
            }
        }
    }
    for i in 0..d {
        for j in 0..=i {
            let v = cov[i * d + j] * scale;
            cov[i * d + j] = v;
            cov[j * d + i] = v;
        }
    }
    cov
}

/// Nested R-hat (Margossian et al. 2024) for `chains[k][m][n]`: `K` superchains of `M`
/// subchains with `N` draws each. Falls back to the classical (non-split) between/within
/// ratio when `K == 1`.
pub fn nested_rhat(chains: &[Vec<Vec<f64>>]) -> f64 {
    let k = chains.len();
    if k < 2 {
        let flat: Vec<&[f64]> = chains.iter().flatten().map(Vec::as_slice).collect();
        return classical_rhat_slices(&flat);
    }
    let groups: Vec<Vec<&[f64]>> = chains
        .iter()
        .map(|sc| sc.iter().map(Vec::as_slice).collect())
        .collect();
    let group_refs: Vec<&[&[f64]]> = groups.iter().map(Vec::as_slice).collect();
    nested_rhat_slices(&group_refs)
}

/// Zero-clone [`nested_rhat`] over borrowed chain slices `chains[k][m]`.
pub(crate) fn nested_rhat_slices(chains: &[&[&[f64]]]) -> f64 {
    let k = chains.len();
    if k < 2 {
        let flat: Vec<&[f64]> = chains.iter().flat_map(|sc| sc.iter().copied()).collect();
        return classical_rhat_slices(&flat);
    }
    let m = chains[0].len();
    let mut super_means = Vec::with_capacity(k);
    let mut w_tilde = Vec::with_capacity(k);
    let mut chain_means = Vec::with_capacity(m);
    for sc in chains {
        chain_means.clear();
        let mut within_sum = 0.0;
        for c in *sc {
            chain_means.push(mean(c));
            within_sum += variance(c);
        }
        let sm = mean(&chain_means);
        super_means.push(sm);
        let between_sub = if m > 1 { variance(&chain_means) } else { 0.0 };
        let within = within_sum / m.max(1) as f64;
        w_tilde.push(between_sub + within);
    }
    let b = variance(&super_means);
    let w = mean(&w_tilde);
    if !(w > 0.0) {
        return if b > 0.0 { f64::INFINITY } else { 1.0 };
    }
    (1.0 + b / w).sqrt()
}

/// Classical Gelman–Rubin potential scale reduction over equal-length chains.
pub fn classical_rhat(chains: &[Vec<f64>]) -> f64 {
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    classical_rhat_slices(&refs)
}

fn classical_rhat_slices(chains: &[&[f64]]) -> f64 {
    let m = chains.len();
    if m < 2 {
        return 1.0;
    }
    let n = chains.iter().map(|c| c.len()).min().unwrap_or(0);
    if n < 2 {
        return f64::INFINITY;
    }
    let means: Vec<f64> = chains.iter().map(|c| mean(&c[..n])).collect();
    let b = n as f64 * variance(&means);
    let w = chains.iter().map(|c| variance(&c[..n])).sum::<f64>() / m as f64;
    if !(w > 0.0) {
        return if b > 0.0 { f64::INFINITY } else { 1.0 };
    }
    let var_plus = (n as f64 - 1.0) / n as f64 * w + b / n as f64;
    (var_plus / w).sqrt()
}

/// Acklam's rational approximation to `Phi^{-1}(p)`, matching `numenomics_diag`'s exact
/// Blom normal-score polynomial for bit-level parity.
#[allow(clippy::excessive_precision)]
#[inline]
fn diag_ndtri(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_690e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[inline]
fn is_exact_constant(slice: &[f64]) -> bool {
    let Some(&first) = slice.first() else {
        return true;
    };
    slice.iter().all(|&x| x == first)
}

/// Reusable scratch buffers for fused rank-normalized split-`Rhat` and bulk-only `ESS`.
#[derive(Clone, Debug, Default)]
pub(crate) struct DiagScratch {
    flat: Vec<f64>,
    pairs: Vec<(f64, usize)>,
    z_buf: Vec<f64>,
    re: Vec<f64>,
    im: Vec<f64>,
    sum_power: Vec<f64>,
    bit_rev: Vec<usize>,
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
    fft_len: usize,
    means: Vec<f64>,
    vars: Vec<f64>,
    rho_hat: Vec<f64>,
    p_hat: Vec<f64>,
}

impl DiagScratch {
    fn prepare_fft(&mut self, half: usize) {
        let fft_len = (2 * half).next_power_of_two();
        if self.fft_len == fft_len {
            return;
        }
        self.fft_len = fft_len;
        self.re.resize(fft_len, 0.0);
        self.im.resize(fft_len, 0.0);
        self.sum_power.resize(fft_len, 0.0);

        // Precompute bit-reversal table.
        self.bit_rev.resize(fft_len, 0);
        let mut j = 0usize;
        self.bit_rev[0] = 0;
        for i in 1..fft_len {
            let mut bit = fft_len >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            self.bit_rev[i] = j;
        }

        // Precompute forward twiddle factors for stages len = 2, 4, ..., fft_len
        // (stored contiguously: stage `len` starts at offset `len/2 - 1` of length `len/2`).
        self.tw_re.clear();
        self.tw_im.clear();
        self.tw_re.reserve(fft_len);
        self.tw_im.reserve(fft_len);
        let mut len = 2;
        while len <= fft_len {
            let h = len >> 1;
            let step = -TAU / (len as f64);
            for k in 0..h {
                let (s, c) = (step * (k as f64)).sin_cos();
                self.tw_re.push(c);
                self.tw_im.push(s);
            }
            len <<= 1;
        }
    }

    fn fft_radix2(&mut self, inverse: bool) {
        let n = self.fft_len;
        for i in 0..n {
            let j = self.bit_rev[i];
            if i < j {
                self.re.swap(i, j);
                self.im.swap(i, j);
            }
        }

        let mut tw_off = 0usize;
        let mut len = 2;
        while len <= n {
            let half = len >> 1;
            let tw_r = &self.tw_re[tw_off..tw_off + half];
            let tw_i = &self.tw_im[tw_off..tw_off + half];
            let mut i = 0;
            if inverse {
                while i < n {
                    for k in 0..half {
                        let wr = tw_r[k];
                        let wi = -tw_i[k];
                        let u_re = self.re[i + k];
                        let u_im = self.im[i + k];
                        let v_re = self.re[i + k + half];
                        let v_im = self.im[i + k + half];
                        let t_re = v_re * wr - v_im * wi;
                        let t_im = v_re * wi + v_im * wr;
                        self.re[i + k] = u_re + t_re;
                        self.im[i + k] = u_im + t_im;
                        self.re[i + k + half] = u_re - t_re;
                        self.im[i + k + half] = u_im - t_im;
                    }
                    i += len;
                }
            } else {
                while i < n {
                    for k in 0..half {
                        let wr = tw_r[k];
                        let wi = tw_i[k];
                        let u_re = self.re[i + k];
                        let u_im = self.im[i + k];
                        let v_re = self.re[i + k + half];
                        let v_im = self.im[i + k + half];
                        let t_re = v_re * wr - v_im * wi;
                        let t_im = v_re * wi + v_im * wr;
                        self.re[i + k] = u_re + t_re;
                        self.im[i + k] = u_im + t_im;
                        self.re[i + k + half] = u_re - t_re;
                        self.im[i + k + half] = u_im - t_im;
                    }
                    i += len;
                }
            }
            tw_off += half;
            len <<= 1;
        }

        if inverse {
            let inv_n = 1.0 / (n as f64);
            for x in &mut self.re[..n] {
                *x *= inv_n;
            }
            for x in &mut self.im[..n] {
                *x *= inv_n;
            }
        }
    }
}

/// Rank-normalize `flat` into `z_buf` using a single value-inline `(val, idx)` sort and
/// simultaneously return the exact median order-statistic pair `(lo, hi)`.
fn rank_normalize_with_median_pair(
    flat: &[f64],
    pairs: &mut Vec<(f64, usize)>,
    z_buf: &mut Vec<f64>,
) -> (f64, f64) {
    let n = flat.len();
    pairs.clear();
    pairs.reserve(n.saturating_sub(pairs.capacity()));
    for (idx, &v) in flat.iter().enumerate() {
        pairs.push((v, idx));
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    z_buf.resize(n, 0.0);
    let denom = (n as f64) + 0.25;
    let mut i = 0;
    while i < n {
        let bits = pairs[i].0.to_bits();
        let mut j = i + 1;
        while j < n && pairs[j].0.to_bits() == bits {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        let z = diag_ndtri((avg_rank - 0.375) / denom);
        for &(_, idx) in &pairs[i..j] {
            z_buf[idx] = z;
        }
        i = j;
    }

    if n % 2 == 1 {
        let v = pairs[n / 2].0;
        (v, v)
    } else {
        (pairs[n / 2 - 1].0, pairs[n / 2].0)
    }
}

fn split_rhat_raw(flat: &[f64], m: usize, n: usize, means: &mut Vec<f64>) -> f64 {
    let m_f = m as f64;
    let n_f = n as f64;
    means.clear();
    let mut sum_vars = 0.0;
    for ch in flat.chunks_exact(n) {
        let mean_c = ch.iter().sum::<f64>() / n_f;
        let var_c = ch.iter().map(|&x| (x - mean_c) * (x - mean_c)).sum::<f64>() / (n_f - 1.0);
        means.push(mean_c);
        sum_vars += var_c;
    }
    let grand_mean = means.iter().sum::<f64>() / m_f;
    let b = n_f
        * means
            .iter()
            .map(|&mu| (mu - grand_mean) * (mu - grand_mean))
            .sum::<f64>()
        / (m_f - 1.0);
    let w = sum_vars / m_f;
    if w == 0.0 {
        return if b == 0.0 { f64::NAN } else { f64::INFINITY };
    }
    let var_hat = ((n_f - 1.0) / n_f) * w + (1.0 / n_f) * b;
    (var_hat / w).sqrt()
}

/// Bulk-only split-chain Geyer IPS/IMS ESS on flat row-major split chains (`m` chains of
/// length `n`). Pairs every two real chains into one complex forward FFT and sums their
/// power spectra before a single inverse FFT (`m/2 + 1` FFTs total instead of `2m`).
fn ess_from_split_chains_fast(flat: &[f64], m: usize, n: usize, scratch: &mut DiagScratch) -> f64 {
    if m == 0 || n < 2 {
        return 0.0;
    }
    scratch.prepare_fft(n);
    let fft_len = scratch.fft_len;
    let m_f = m as f64;
    let n_f = n as f64;

    scratch.means.clear();
    scratch.vars.clear();
    scratch.sum_power[..fft_len].fill(0.0);

    let mut c = 0usize;
    while c < m {
        let ch0 = &flat[c * n..(c + 1) * n];
        let mean0 = ch0.iter().sum::<f64>() / n_f;
        let mut ss0 = 0.0;
        for (dst, &x) in scratch.re[..n].iter_mut().zip(ch0) {
            let d = x - mean0;
            *dst = d;
            ss0 += d * d;
        }
        scratch.re[n..fft_len].fill(0.0);
        scratch.means.push(mean0);
        scratch.vars.push(ss0 / (n_f - 1.0));

        if c + 1 < m {
            let ch1 = &flat[(c + 1) * n..(c + 2) * n];
            let mean1 = ch1.iter().sum::<f64>() / n_f;
            let mut ss1 = 0.0;
            for (dst, &x) in scratch.im[..n].iter_mut().zip(ch1) {
                let d = x - mean1;
                *dst = d;
                ss1 += d * d;
            }
            scratch.im[n..fft_len].fill(0.0);
            scratch.means.push(mean1);
            scratch.vars.push(ss1 / (n_f - 1.0));
            c += 2;
        } else {
            scratch.im[..fft_len].fill(0.0);
            c += 1;
        }

        scratch.fft_radix2(false);
        for i in 0..fft_len {
            let r = scratch.re[i];
            let im = scratch.im[i];
            scratch.sum_power[i] += r * r + im * im;
        }
    }

    // One single inverse FFT of the summed power spectra yields `sum_c (acov_c[t] * n)` in `re[t]`.
    scratch.re[..fft_len].copy_from_slice(&scratch.sum_power[..fft_len]);
    scratch.im[..fft_len].fill(0.0);
    scratch.fft_radix2(true);

    let grand_mean = scratch.means.iter().sum::<f64>() / m_f;
    let w = scratch.vars.iter().sum::<f64>() / m_f;
    let b = if m > 1 {
        n_f * scratch
            .means
            .iter()
            .map(|&mu| (mu - grand_mean) * (mu - grand_mean))
            .sum::<f64>()
            / (m_f - 1.0)
    } else {
        0.0
    };
    let var_plus = ((n_f - 1.0) / n_f) * w + (1.0 / n_f) * b;
    if var_plus <= 0.0 || !var_plus.is_finite() {
        return 0.0;
    }

    let inv_mn = 1.0 / (m_f * n_f);
    scratch.rho_hat.clear();
    scratch.rho_hat.push(1.0);
    for t in 1..n {
        let mean_acov_t = scratch.re[t] * inv_mn;
        scratch.rho_hat.push(1.0 - (w - mean_acov_t) / var_plus);
    }

    scratch.p_hat.clear();
    let mut t = 0;
    while t + 1 < n {
        let pair_sum = scratch.rho_hat[t] + scratch.rho_hat[t + 1];
        if pair_sum <= 0.0 {
            break;
        }
        scratch.p_hat.push(pair_sum);
        t += 2;
    }
    if scratch.p_hat.is_empty() {
        return m_f * n_f;
    }
    for i in 1..scratch.p_hat.len() {
        if scratch.p_hat[i] > scratch.p_hat[i - 1] {
            scratch.p_hat[i] = scratch.p_hat[i - 1];
        }
    }
    let total_samples = m_f * n_f;
    let tau_hat = (-1.0 + 2.0 * scratch.p_hat.iter().sum::<f64>()).max(1.0);
    let ess = (total_samples / tau_hat).min(total_samples);
    if ess.is_finite() && ess > 0.0 {
        ess
    } else {
        0.0
    }
}

/// Fused rank-normalized split `Rhat` and bulk-only `ESS` on borrowed chain slices, sharing
/// a single sort for `z_bulk` and the exact median pair `(lo, hi)`, using overflow-safe
/// quarter-scaled folding `|((x/4 - lo/4) + (x/4 - hi/4))|`, skipping `ess_tail` entirely,
/// and reusing all sort/FFT scratch across calls.
pub(crate) fn rank_split_rhat_and_bulk_ess_slices(
    chains: &[&[f64]],
    scratch: &mut DiagScratch,
) -> (f64, f64) {
    if chains.is_empty() || chains[0].len() < 4 || chains.iter().any(|c| c.len() != chains[0].len())
    {
        return (f64::NAN, 0.0);
    }
    if chains.iter().any(|c| c.iter().any(|x| !x.is_finite())) {
        return (f64::NAN, 0.0);
    }
    if chains.iter().all(|c| is_exact_constant(c)) {
        let first_val = chains[0][0];
        let all_identical = chains.iter().all(|c| c[0] == first_val);
        let rhat = if all_identical {
            f64::NAN
        } else {
            f64::INFINITY
        };
        return (rhat, 0.0);
    }

    let n = chains[0].len();
    let half = n / 2;
    let second_start = n - half;
    let m = chains.len() * 2;

    scratch.flat.clear();
    scratch
        .flat
        .reserve((m * half).saturating_sub(scratch.flat.capacity()));
    for ch in chains {
        scratch.flat.extend_from_slice(&ch[..half]);
        scratch.flat.extend_from_slice(&ch[second_start..]);
    }

    // 1. Single sort yields BOTH `z_bulk` and exact median order-statistic pair `(lo, hi)`.
    let (lo, hi) =
        rank_normalize_with_median_pair(&scratch.flat, &mut scratch.pairs, &mut scratch.z_buf);
    let rhat_bulk = split_rhat_raw(&scratch.z_buf, m, half, &mut scratch.means);
    let ess_bulk = {
        // Borrow `z_buf` without cloning by swapping temporarily.
        let z_bulk = core::mem::take(&mut scratch.z_buf);
        let e = ess_from_split_chains_fast(&z_bulk, m, half, scratch);
        scratch.z_buf = z_bulk;
        e
    };

    // 2. Overflow-safe, scale-invariant quarter-scaled folding:
    //    `|(x/4 - lo/4) + (x/4 - hi/4)| = (1/2) |x - (lo + hi)/2|`.
    let half_med = f64::midpoint(lo, hi) * 0.5;
    for x in &mut scratch.flat {
        *x = (*x * 0.5 - half_med).abs();
    }
    let _ = rank_normalize_with_median_pair(&scratch.flat, &mut scratch.pairs, &mut scratch.z_buf);
    let rhat_folded = split_rhat_raw(&scratch.z_buf, m, half, &mut scratch.means);

    let rhat = if rhat_bulk.is_infinite() || rhat_folded.is_infinite() {
        f64::INFINITY
    } else if rhat_bulk.is_nan() && rhat_folded.is_nan() {
        f64::NAN
    } else if rhat_folded.is_nan() {
        rhat_bulk
    } else if rhat_bulk.is_nan() {
        rhat_folded
    } else {
        rhat_bulk.max(rhat_folded)
    };
    (rhat, ess_bulk)
}

/// Fused rank-normalized split `Rhat` and bulk-only `ESS` of `chains[c][n]`.
pub fn rank_split_rhat_and_bulk_ess(chains: &[Vec<f64>]) -> (f64, f64) {
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    let mut scratch = DiagScratch::default();
    rank_split_rhat_and_bulk_ess_slices(&refs, &mut scratch)
}

/// Rank-normalized split R-hat of `chains[c][n]`.
pub fn split_rhat(chains: &[Vec<f64>]) -> f64 {
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    if refs.is_empty() || refs[0].len() < 4 || refs.iter().any(|c| c.len() != refs[0].len()) {
        return f64::NAN;
    }
    if refs.iter().any(|c| c.iter().any(|x| !x.is_finite())) {
        return f64::NAN;
    }
    if refs.iter().all(|c| is_exact_constant(c)) {
        let first_val = refs[0][0];
        return if refs.iter().all(|c| c[0] == first_val) {
            f64::NAN
        } else {
            f64::INFINITY
        };
    }
    let n = refs[0].len();
    let half = n / 2;
    let second_start = n - half;
    let m = refs.len() * 2;
    let mut scratch = DiagScratch::default();
    scratch.flat.reserve(m * half);
    for ch in &refs {
        scratch.flat.extend_from_slice(&ch[..half]);
        scratch.flat.extend_from_slice(&ch[second_start..]);
    }
    let (lo, hi) =
        rank_normalize_with_median_pair(&scratch.flat, &mut scratch.pairs, &mut scratch.z_buf);
    let rhat_bulk = split_rhat_raw(&scratch.z_buf, m, half, &mut scratch.means);
    let half_med = f64::midpoint(lo, hi) * 0.5;
    for x in &mut scratch.flat {
        *x = (*x * 0.5 - half_med).abs();
    }
    let _ = rank_normalize_with_median_pair(&scratch.flat, &mut scratch.pairs, &mut scratch.z_buf);
    let rhat_folded = split_rhat_raw(&scratch.z_buf, m, half, &mut scratch.means);
    if rhat_bulk.is_infinite() || rhat_folded.is_infinite() {
        f64::INFINITY
    } else if rhat_bulk.is_nan() && rhat_folded.is_nan() {
        f64::NAN
    } else if rhat_folded.is_nan() {
        rhat_bulk
    } else if rhat_bulk.is_nan() {
        rhat_folded
    } else {
        rhat_bulk.max(rhat_folded)
    }
}

/// Bulk-only rank-normalized ESS of `chains[c][n]` (skips `ess_tail` quantile indicators).
pub fn bulk_ess(chains: &[Vec<f64>]) -> f64 {
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    if refs.is_empty() || refs[0].len() < 4 || refs.iter().any(|c| c.len() != refs[0].len()) {
        return 0.0;
    }
    if refs.iter().any(|c| c.iter().any(|x| !x.is_finite())) {
        return 0.0;
    }
    if refs.iter().all(|c| is_exact_constant(c)) {
        return 0.0;
    }
    let n = refs[0].len();
    let half = n / 2;
    let second_start = n - half;
    let m = refs.len() * 2;
    let mut scratch = DiagScratch::default();
    scratch.flat.reserve(m * half);
    for ch in &refs {
        scratch.flat.extend_from_slice(&ch[..half]);
        scratch.flat.extend_from_slice(&ch[second_start..]);
    }
    let _ = rank_normalize_with_median_pair(&scratch.flat, &mut scratch.pairs, &mut scratch.z_buf);
    let z_bulk = core::mem::take(&mut scratch.z_buf);
    ess_from_split_chains_fast(&z_bulk, m, half, &mut scratch)
}

/// Halton radical inverse in base 2 (van der Corput) of `i + 1` — deterministic jitter.
pub fn van_der_corput(i: u64) -> f64 {
    let mut n = i + 1;
    let mut q = 0.0;
    let mut bk = 0.5;
    while n > 0 {
        if n & 1 == 1 {
            q += bk;
        }
        n >>= 1;
        bk *= 0.5;
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::{self, StreamTag};
    use numenomics_core::rng::PhaseDomain;

    #[test]
    fn ess_max_weight_bound_holds_on_normalized_weights() {
        // Uniform weights: ESS = n, max w = 1/n <= 1/sqrt(n).
        let uniform = vec![0.25; 4];
        assert!(ess_max_weight_invariant(&uniform, kish_ess(&uniform)));
        // One-hot weights attain it exactly: ESS = 1, max w = 1.
        let one_hot = [0.0, 1.0, 0.0];
        assert!((ess_max_weight_bound(kish_ess(&one_hot)) - 1.0).abs() <= f64::EPSILON);
        assert!(ess_max_weight_invariant(&one_hot, kish_ess(&one_hot)));
        // Large constant-offset log weights must not lose normalization precision.
        for &(offset, n) in &[(1000.0, 8), (-1e6, 16), (1e6, 13)] {
            let lw = vec![offset; n];
            let w = normalize_log_weights(&lw);
            assert!(
                ess_max_weight_invariant(&w, kish_ess(&w)),
                "offset = {offset}, n = {n}"
            );
        }
        // Random log-normal weights over many sizes and spreads.
        for (lane, &(n, spread)) in [(2, 0.1), (10, 1.0), (100, 3.0), (1000, 8.0), (5000, 20.0)]
            .iter()
            .enumerate()
        {
            let mut rng = sampling::stream(
                7,
                PhaseDomain::Production,
                lane as u64,
                StreamTag::Resample,
                0,
            );
            let lw: Vec<f64> = (0..n).map(|_| spread * rng.normal_f64()).collect();
            let w = normalize_log_weights(&lw);
            let ess = kish_ess(&w);
            let max = w.iter().copied().fold(0.0, f64::max);
            assert!(max <= ess_max_weight_bound(ess) * (1.0 + f64::from(n) * f64::EPSILON));
            assert!(
                ess_max_weight_invariant(&w, ess),
                "n = {n}, spread = {spread}"
            );
        }
    }

    #[test]
    fn ess_max_weight_invariant_catches_bugs() {
        let w = [0.5, 0.3, 0.2];
        let ess = kish_ess(&w);
        assert!(ess_max_weight_invariant(&w, ess));
        // Unnormalized weights (the bound alone is scale-invariant; normalization is not).
        let doubled: Vec<f64> = w.iter().map(|x| 2.0 * x).collect();
        assert!(!ess_max_weight_invariant(&doubled, kish_ess(&doubled)));
        // ESS reported from different (flatter) weights than the ones used.
        assert!(!ess_max_weight_invariant(&[0.9, 0.05, 0.05], ess));
        // Non-finite / negative weights and NaN ESS.
        assert!(!ess_max_weight_invariant(&[f64::NAN, 1.0], 1.0));
        assert!(!ess_max_weight_invariant(&[-0.5, 1.5], 1.0));
        assert!(!ess_max_weight_invariant(&w, f64::NAN));
        // Fully degenerate batch: all weights zero, ESS zero, no bound.
        assert!(ess_max_weight_invariant(&[0.0, 0.0], 0.0));
        assert!(ess_max_weight_bound(0.0).is_infinite());
    }
}
