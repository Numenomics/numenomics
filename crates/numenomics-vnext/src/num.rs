//! Scalar numerics and summary statistics shared by every engine.

use numenomics_ir::special;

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

/// Nested R-hat (Margossian et al. 2024) for `chains[k][m][n]`: `K` superchains of `M`
/// subchains with `N` draws each. Falls back to the classical (non-split) between/within
/// ratio when `K == 1`.
pub fn nested_rhat(chains: &[Vec<Vec<f64>>]) -> f64 {
    let k = chains.len();
    if k < 2 {
        let flat: Vec<Vec<f64>> = chains.iter().flatten().cloned().collect();
        return classical_rhat(&flat);
    }
    let m = chains[0].len();
    let mut super_means = Vec::with_capacity(k);
    let mut w_tilde = Vec::with_capacity(k);
    for sc in chains {
        let chain_means: Vec<f64> = sc.iter().map(|c| mean(c)).collect();
        let sm = mean(&chain_means);
        super_means.push(sm);
        let between_sub = if m > 1 { variance(&chain_means) } else { 0.0 };
        let within: f64 = sc.iter().map(|c| variance(c)).sum::<f64>() / m.max(1) as f64;
        w_tilde.push(between_sub + within);
    }
    let b = variance(&super_means);
    let w = mean(&w_tilde);
    if !(w > 0.0) {
        return if b > 0.0 { f64::INFINITY } else { 1.0 };
    }
    (1.0 + b / w).sqrt()
}

/// Zero-allocation nested R-hat over borrowed chain slices `traces[c]` grouped into
/// superchains `groups[k] = [chain indices]` (truncated to equal subchain count per group).
/// Produces bit-identical results to [`nested_rhat`] without cloning traces.
pub(crate) fn nested_rhat_indexed(traces: &[&[f64]], groups: &[Vec<usize>]) -> f64 {
    let k = groups.len();
    if k < 2 {
        let flat: Vec<&[f64]> = groups
            .iter()
            .flat_map(|g| g.iter().map(|&c| traces[c]))
            .collect();
        return classical_rhat_slices(&flat);
    }
    let m = groups[0].len();
    let mut super_means = Vec::with_capacity(k);
    let mut w_tilde = Vec::with_capacity(k);
    let mut chain_means = Vec::with_capacity(m);
    for sc in groups {
        chain_means.clear();
        let mut within_sum = 0.0;
        for &c in sc {
            let tr = traces[c];
            chain_means.push(mean(tr));
            within_sum += variance(tr);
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

/// Classical Gelman–Rubin potential scale reduction over equal-length chains.
pub fn classical_rhat(chains: &[Vec<f64>]) -> f64 {
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    classical_rhat_slices(&refs)
}

/// Rank-normalized split R-hat of `chains[c][n]` via `numenomics-diag`.
pub fn split_rhat(chains: &[Vec<f64>]) -> f64 {
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    numenomics_diag::rhat::rank_split_rhat(&refs).value
}

/// Bulk ESS of `chains[c][n]` via `numenomics-diag` (bulk-only fast path, skipping tail FFTs).
pub fn bulk_ess(chains: &[Vec<f64>]) -> f64 {
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    numenomics_diag::ess::bulk_ess_only(&refs)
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
