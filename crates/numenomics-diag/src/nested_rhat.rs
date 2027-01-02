//! Margossian et al. (2024) nested-$\widehat{R}$ convergence diagnostic for many-chain /
//! superchain MCMC (`K >= 2` superchains, each containing `M >= 1` subchains of length `N >= 2`).
//!
//! Aligned 1-for-1 with `NumenomicsPPL.V011TargetEssStopping` (`nestedBSuper`, `nestedWSuper`,
//! `nestedRhatSq = (W_super + B_super) / W_super`):
//! - Between-superchain variance:
//!   $$B_{\text{super}} = \frac{1}{K - 1} \sum_{k=1}^{K} (\bar{x}_{k,\cdot} - \bar{x}_{\cdot,\cdot})^2$$
//! - Mean within-superchain total variance:
//!   $$W_{\text{super}} = \frac{1}{K} \sum_{k=1}^{K} \left( \frac{1}{M} \sum_{m=1}^{M} s_{k,m}^2
//!     + \mathbb{1}_{M \ge 2} \frac{1}{M - 1} \sum_{m=1}^{M} (\bar{x}_{k,m} - \bar{x}_{k,\cdot})^2 \right)$$
//! - Nested potential scale reduction factor:
//!   $$\widehat{R}_{\text{nested}} = \sqrt{\frac{W_{\text{super}} + B_{\text{super}}}{W_{\text{super}}}}
//!   = \sqrt{1 + \frac{B_{\text{super}}}{W_{\text{super}}}}$$
//!
//! Constant / zero-variance parameters are handled cleanly without `NaN`:
//! - Identical constant chains across all superchains (`W_super == 0 && B_super == 0`) return
//!   `value = 1.0` with `RhatStatus::UndefinedIdenticalConstants`.
//! - Distinct constant superchains (`W_super == 0 && B_super > 0`) return `value = f64::INFINITY`
//!   with `RhatStatus::DivergentConstantChains`.

use numenomics_core::result::RhatStatus;
use serde::{Deserialize, Serialize};

use crate::{is_exact_constant, rank_normalize};

/// Result of computing Margossian et al. (2024) nested-$\widehat{R}$.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedRhatResult {
    /// Final nested-$\widehat{R}$ (`max(rhat_bulk, rhat_folded)` for rank-normalized mode, or
    /// raw $\sqrt{1 + B_{\text{super}} / W_{\text{super}}}$ for untransformed mode).
    pub value: f64,
    /// Bulk nested-$\widehat{R}$.
    pub rhat_bulk: f64,
    /// Folded nested-$\widehat{R}$ (equals `rhat_bulk` for untransformed mode).
    pub rhat_folded: f64,
    /// Between-superchain variance component $B_{\text{super}}$ (from bulk draws).
    pub b_super: f64,
    /// Within-superchain variance component $W_{\text{super}}$ (from bulk draws).
    pub w_super: f64,
    /// Number of superchains $K$.
    pub n_superchains: usize,
    /// Number of subchains (lanes) $M$ per superchain.
    pub lanes_per_superchain: usize,
    /// Structured status classification.
    pub status: RhatStatus,
}

/// Exact Margossian et al. (2024) / `V011TargetEssStopping.lean` nested-$\widehat{R}$ on flat
/// row-major draws of shape `[k][m][n]` (`flat.len() == k * m * n`).
///
/// Returns `(rhat, b_super, w_super)` where:
/// - `w_super == 0.0 && b_super == 0.0` yields `(1.0, 0.0, 0.0)` (no `NaN`),
/// - `w_super == 0.0 && b_super > 0.0` yields `(f64::INFINITY, b_super, 0.0)`,
/// - `w_super > 0.0` yields `(((w_super + b_super) / w_super).sqrt(), b_super, w_super)`.
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
pub(crate) fn nested_rhat_raw(flat: &[f64], k: usize, m: usize, n: usize) -> (f64, f64, f64) {
    debug_assert_eq!(flat.len(), k * m * n);
    debug_assert!(k >= 2 && m >= 1 && n >= 2);

    let k_f = k as f64;
    let m_f = m as f64;
    let n_f = n as f64;

    let mut super_means = Vec::with_capacity(k);
    let mut sub_means = Vec::with_capacity(m);
    let mut sum_w_k = 0.0_f64;

    for super_slice in flat.chunks_exact(m * n) {
        sub_means.clear();
        let mut sum_sub_var = 0.0_f64;
        for sub_slice in super_slice.chunks_exact(n) {
            let mean_km = sub_slice.iter().sum::<f64>() / n_f;
            let var_km = sub_slice
                .iter()
                .map(|&x| {
                    let d = x - mean_km;
                    d * d
                })
                .sum::<f64>()
                / (n_f - 1.0);
            sub_means.push(mean_km);
            sum_sub_var += var_km;
        }
        let mean_k = sub_means.iter().sum::<f64>() / m_f;
        let within_sub_k = sum_sub_var / m_f;
        let between_sub_k = if m >= 2 {
            sub_means
                .iter()
                .map(|&mu| {
                    let d = mu - mean_k;
                    d * d
                })
                .sum::<f64>()
                / (m_f - 1.0)
        } else {
            0.0
        };
        sum_w_k += within_sub_k + between_sub_k;
        super_means.push(mean_k);
    }

    let grand_mean = super_means.iter().sum::<f64>() / k_f;
    let b_super = super_means
        .iter()
        .map(|&mu| {
            let d = mu - grand_mean;
            d * d
        })
        .sum::<f64>()
        / (k_f - 1.0);
    let w_super = sum_w_k / k_f;

    if !w_super.is_finite() || !b_super.is_finite() {
        return (f64::INFINITY, b_super, w_super);
    }
    if w_super == 0.0 {
        if b_super == 0.0 {
            return (1.0, 0.0, 0.0);
        }
        return (f64::INFINITY, b_super, 0.0);
    }

    let rhat_sq = (w_super + b_super) / w_super;
    let rhat = if rhat_sq.is_finite() {
        rhat_sq.max(1.0).sqrt()
    } else {
        f64::INFINITY
    };
    (rhat, b_super, w_super)
}

fn validate_and_flatten(
    superchains: &[&[&[f64]]],
) -> Result<(Vec<f64>, usize, usize, usize), usize> {
    let k = superchains.len();
    let m = superchains.first().map_or(0, |s| s.len());
    if k < 2 {
        return Err(m);
    }
    if m == 0 || superchains.iter().any(|s| s.len() != m) {
        return Err(m);
    }
    let n = superchains[0][0].len();
    if n < 2 || superchains.iter().any(|s| s.iter().any(|c| c.len() != n)) {
        return Err(m);
    }
    let mut flat = Vec::with_capacity(k * m * n);
    for s in superchains {
        for c in *s {
            if c.iter().any(|x| !x.is_finite()) {
                return Err(m);
            }
            flat.extend_from_slice(c);
        }
    }
    Ok((flat, k, m, n))
}

fn insufficient(k: usize, m: usize) -> NestedRhatResult {
    NestedRhatResult {
        value: f64::INFINITY,
        rhat_bulk: f64::INFINITY,
        rhat_folded: f64::INFINITY,
        b_super: 0.0,
        w_super: 0.0,
        n_superchains: k,
        lanes_per_superchain: m,
        status: RhatStatus::InsufficientDraws,
    }
}

/// Compute untransformed (raw) Margossian et al. (2024) nested-$\widehat{R}$ directly matching
/// `NumenomicsPPL.V011TargetEssStopping.nestedRhatSq`.
///
/// Requires `K >= 2` superchains, equal `M >= 1` subchains per superchain, and equal `N >= 2`
/// finite draws per subchain. Constant identical chains return `value = 1.0` (never `NaN`) with
/// `RhatStatus::UndefinedIdenticalConstants`; distinct constant superchains return `f64::INFINITY`
/// with `RhatStatus::DivergentConstantChains`.
#[must_use]
pub fn nested_rhat_untransformed(superchains: &[&[&[f64]]]) -> NestedRhatResult {
    let (flat, k, m, n) = match validate_and_flatten(superchains) {
        Ok(v) => v,
        Err(m) => return insufficient(superchains.len(), m),
    };
    if is_exact_constant(&flat) {
        return NestedRhatResult {
            value: 1.0,
            rhat_bulk: 1.0,
            rhat_folded: 1.0,
            b_super: 0.0,
            w_super: 0.0,
            n_superchains: k,
            lanes_per_superchain: m,
            status: RhatStatus::UndefinedIdenticalConstants,
        };
    }
    let (rhat, b_super, w_super) = nested_rhat_raw(&flat, k, m, n);
    let status = if rhat.is_infinite() {
        RhatStatus::DivergentConstantChains
    } else {
        RhatStatus::Finite
    };
    NestedRhatResult {
        value: rhat,
        rhat_bulk: rhat,
        rhat_folded: rhat,
        b_super,
        w_super,
        n_superchains: k,
        lanes_per_superchain: m,
        status,
    }
}

/// Compute scale-invariant rank-normalized & folded Margossian et al. (2024) nested-$\widehat{R}$.
///
/// Applies Blom rank-normalization to both the bulk draws and folded `|x - median|` draws
/// (following Vehtari et al. 2021 + Margossian et al. 2024) and evaluates exact
/// $\sqrt{1 + B_{\text{super}} / W_{\text{super}}}$ on each, returning
/// `max(rhat_bulk, rhat_folded)`.
///
/// Constant / zero-variance identical chains return `value = 1.0` (never `NaN`) with
/// `RhatStatus::UndefinedIdenticalConstants`. Distinct constant superchains return
/// `value = f64::INFINITY` with `RhatStatus::DivergentConstantChains`.
#[must_use]
pub fn nested_rhat(superchains: &[&[&[f64]]]) -> NestedRhatResult {
    let (flat, k, m, n) = match validate_and_flatten(superchains) {
        Ok(v) => v,
        Err(m) => return insufficient(superchains.len(), m),
    };
    if is_exact_constant(&flat) {
        return NestedRhatResult {
            value: 1.0,
            rhat_bulk: 1.0,
            rhat_folded: 1.0,
            b_super: 0.0,
            w_super: 0.0,
            n_superchains: k,
            lanes_per_superchain: m,
            status: RhatStatus::UndefinedIdenticalConstants,
        };
    }

    // Check if every superchain is constant internally at distinct values (zero within-superchain
    // variance); even after rank normalization, `w_super == 0 && b_super > 0` detects this!
    let (bulk_scores, (lo, hi)) = rank_normalize(&flat);
    let (rhat_bulk, b_super, w_super) = nested_rhat_raw(&bulk_scores, k, m, n);

    // Scale-invariant folded draws `|(x/4 - lo/4) + (x/4 - hi/4)|` (exact parity with `rhat.rs`).
    let (lo_q, hi_q) = (lo * 0.25, hi * 0.25);
    let folded: Vec<f64> = flat
        .iter()
        .map(|&x| {
            let xq = x * 0.25;
            ((xq - lo_q) + (xq - hi_q)).abs()
        })
        .collect();
    let rhat_folded = if is_exact_constant(&folded) {
        1.0
    } else {
        let (folded_scores, _) = rank_normalize(&folded);
        nested_rhat_raw(&folded_scores, k, m, n).0
    };

    let value = if rhat_bulk.is_infinite() || rhat_folded.is_infinite() {
        f64::INFINITY
    } else {
        rhat_bulk.max(rhat_folded)
    };
    let status = if value.is_infinite() {
        RhatStatus::DivergentConstantChains
    } else {
        RhatStatus::Finite
    };

    NestedRhatResult {
        value,
        rhat_bulk,
        rhat_folded,
        b_super,
        w_super,
        n_superchains: k,
        lanes_per_superchain: m,
        status,
    }
}

/// Convenience wrapper grouping `K * M` flat chains into `K` contiguous superchains of
/// `lanes_per_superchain = M` subchains and computing rank-normalized folded [`nested_rhat`].
#[must_use]
pub fn nested_rhat_from_chains(chains: &[&[f64]], lanes_per_superchain: usize) -> NestedRhatResult {
    if lanes_per_superchain == 0 || !chains.len().is_multiple_of(lanes_per_superchain) {
        return insufficient(0, lanes_per_superchain);
    }
    let k = chains.len() / lanes_per_superchain;
    if k < 2 {
        return insufficient(k, lanes_per_superchain);
    }
    let superchains: Vec<&[&[f64]]> = chains.chunks_exact(lanes_per_superchain).collect();
    nested_rhat(&superchains)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::{PhaseDomain, Substream};

    #[test]
    fn untransformed_exact_anova_and_m1_identity() {
        // K = 3 superchains, M = 1 subchain each, N = 4 draws each.
        let c0 = [1.0, 2.0, 3.0, 4.0];
        let c1 = [2.0, 3.0, 4.0, 5.0];
        let c2 = [1.5, 2.5, 3.5, 4.5];
        let s0: [&[f64]; 1] = [&c0];
        let s1: [&[f64]; 1] = [&c1];
        let s2: [&[f64]; 1] = [&c2];
        let res = nested_rhat_untransformed(&[&s0, &s1, &s2]);
        assert_eq!(res.status, RhatStatus::Finite);
        assert_eq!(res.n_superchains, 3);
        assert_eq!(res.lanes_per_superchain, 1);

        // Means are 2.5, 3.5, 3.0 -> grand mean 3.0 -> B_super = (0.25 + 0.25 + 0) / 2 = 0.25.
        // Each chain variance is 5/3 -> W_super = 5/3.
        let expected_b: f64 = 0.25;
        let expected_w: f64 = 5.0 / 3.0;
        let expected_rhat = ((expected_w + expected_b) / expected_w).sqrt();
        assert!((res.b_super - expected_b).abs() < 1e-12);
        assert!((res.w_super - expected_w).abs() < 1e-12);
        assert!((res.value - expected_rhat).abs() < 1e-12);
        assert!((res.value * res.value - (1.0 + res.b_super / res.w_super)).abs() < 1e-12);
    }

    #[test]
    fn constant_and_divergent_constant_superchains_have_no_nan() {
        // Identical constant across all superchains: value == 1.0, NOT NaN.
        let a = [3.5_f64; 16];
        let s0: [&[f64]; 2] = [&a, &a];
        let s1: [&[f64]; 2] = [&a, &a];
        for res in [
            nested_rhat(&[&s0, &s1]),
            nested_rhat_untransformed(&[&s0, &s1]),
        ] {
            assert!(!res.value.is_nan(), "constant draws must never produce NaN");
            assert!((res.value - 1.0).abs() < 1e-15);
            assert_eq!(res.status, RhatStatus::UndefinedIdenticalConstants);
        }

        // Distinct constant superchains: value == INFINITY (catches total non-mixing).
        let b = [10.0_f64; 16];
        let d0: [&[f64]; 2] = [&a, &a];
        let d1: [&[f64]; 2] = [&b, &b];
        for res in [
            nested_rhat(&[&d0, &d1]),
            nested_rhat_untransformed(&[&d0, &d1]),
        ] {
            assert!(res.value.is_infinite());
            assert_eq!(res.status, RhatStatus::DivergentConstantChains);
        }
    }

    #[test]
    fn catches_bimodal_non_mixing_superchains() {
        let mut rng = Substream::new(77, PhaseDomain::Pilot, 0, 0);
        // Superchain 0 stuck around -5, superchain 1 stuck around +5 (4 lanes each, 64 draws).
        let mut chains: Vec<Vec<f64>> = Vec::with_capacity(8);
        for k in 0..2 {
            let center = if k == 0 { -5.0 } else { 5.0 };
            for _ in 0..4 {
                let draws: Vec<f64> = (0..64).map(|_| center + 0.5 * rng.normal_f64()).collect();
                chains.push(draws);
            }
        }
        let slices: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
        let res = nested_rhat_from_chains(&slices, 4);
        assert_eq!(res.status, RhatStatus::Finite);
        assert!(
            res.value > 1.5,
            "dispersed bimodal superchains must have nested_rhat >> 1.01, got {}",
            res.value
        );
    }

    #[test]
    fn well_mixed_4x4_superchains_satisfy_threshold() {
        let mut rng = Substream::new(99, PhaseDomain::Production, 0, 0);
        // 4 superchains x 4 lanes = 16 chains, 250 draws each from N(2.0, 1.0).
        let mut chains: Vec<Vec<f64>> = Vec::with_capacity(16);
        for _ in 0..16 {
            let draws: Vec<f64> = (0..250).map(|_| 2.0 + rng.normal_f64()).collect();
            chains.push(draws);
        }
        let slices: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
        let res = nested_rhat_from_chains(&slices, 4);
        assert_eq!(res.status, RhatStatus::Finite);
        assert_eq!(res.n_superchains, 4);
        assert_eq!(res.lanes_per_superchain, 4);
        assert!(
            res.value <= 1.01,
            "well-mixed 4x4 superchains must have nested_rhat <= 1.01, got {}",
            res.value
        );
    }

    #[test]
    fn rank_normalized_nested_rhat_is_scale_invariant() {
        let mut rng = Substream::new(123, PhaseDomain::Production, 1, 0);
        let base: Vec<Vec<f64>> = (0..8)
            .map(|k| {
                let shift = if k < 4 { -0.5 } else { 0.5 };
                (0..64).map(|_| shift + rng.normal_f64()).collect()
            })
            .collect();
        let tiny: Vec<Vec<f64>> = base
            .iter()
            .map(|ch| ch.iter().map(|&x| x * 1e-200).collect())
            .collect();
        let refs_base: Vec<&[f64]> = base.iter().map(Vec::as_slice).collect();
        let refs_tiny: Vec<&[f64]> = tiny.iter().map(Vec::as_slice).collect();
        let r_base = nested_rhat_from_chains(&refs_base, 4);
        let r_tiny = nested_rhat_from_chains(&refs_tiny, 4);
        assert!(
            (r_base.value - r_tiny.value).abs() < 1e-12,
            "rank-normalized nested_rhat must be scale-invariant: {} vs {}",
            r_base.value,
            r_tiny.value
        );
    }

    #[test]
    fn insufficient_superchains_preserves_lanes_per_superchain_metadata() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let s0: [&[f64]; 4] = [&a, &a, &a, &a];
        let res = nested_rhat(&[&s0]);
        assert_eq!(res.status, RhatStatus::InsufficientDraws);
        assert_eq!(res.n_superchains, 1);
        assert_eq!(res.lanes_per_superchain, 4);
    }
}
