//! Scalar numerics and summary statistics shared by every engine.

use numenomics_core::special::gamma_q;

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

/// Chi-square survival function `Pr(X >= x)` for `X ~ chi^2_dof` (`1` when `dof == 0`).
pub fn chi2_sf(x: f64, dof: usize) -> f64 {
    if dof == 0 {
        return 1.0;
    }
    gamma_q(0.5 * dof as f64, 0.5 * x)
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

/// Classical Gelman–Rubin potential scale reduction over equal-length chains.
pub fn classical_rhat(chains: &[Vec<f64>]) -> f64 {
    let m = chains.len();
    if m < 2 {
        return 1.0;
    }
    let n = chains.iter().map(Vec::len).min().unwrap_or(0);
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

/// Rank-normalized split R-hat of `chains[c][n]` via `numenomics-diag`.
pub fn split_rhat(chains: &[Vec<f64>]) -> f64 {
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    numenomics_diag::rhat::rank_split_rhat(&refs).value
}

/// Bulk ESS of `chains[c][n]` via `numenomics-diag`.
pub fn bulk_ess(chains: &[Vec<f64>]) -> f64 {
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    numenomics_diag::ess::bulk_ess(&refs)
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
