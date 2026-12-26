//! Layer 1 (`numenomics-diag`): Native pure-Rust empirical statistical diagnostics (portable to `wasm32`).
//!
//! Depends strictly on Layer 0 (`numenomics-core`). Re-exports `numenomics_core::cert::*`
//! for ergonomic access alongside empirical diagnostics.

pub use numenomics_core::cert::*;

pub mod cascade_audit;
pub mod ess;
pub mod psis;
pub mod rhat;
mod split;
pub mod straggler;

/// Acklam's rational approximation to the standard normal inverse CDF `Phi^{-1}(p)` (`ndtri`)
/// with one Halley refinement step (accurate to ~1e-15 on `(0, 1)`).
#[allow(clippy::excessive_precision)]
pub(crate) fn ndtri(p: f64) -> f64 {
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

/// Average-rank (midrank) Blom normal scores `Phi^{-1}((r - 3/8) / (N + 1/4))` of the values in
/// `flat`, and their two middle order statistics (see [`median_pair`]). The scores depend only on
/// the order of the values, so they are strictly scale-invariant.
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
pub(crate) fn rank_normalize(flat: &[f64]) -> (Vec<f64>, (f64, f64)) {
    let n = flat.len();
    let mut sorted: Vec<(f64, usize)> = flat.iter().copied().zip(0..).collect();
    sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut scores = vec![0.0; n];
    let denom = (n as f64) + 0.25;
    let mut i = 0;
    for tied in sorted.chunk_by(|a, b| a.0 == b.0) {
        // Average 1-based rank of the tied range.
        let avg_rank = i as f64 + 0.5 * (tied.len() + 1) as f64;
        let z = ndtri((avg_rank - 0.375) / denom);
        for &(_, idx) in tied {
            scores[idx] = z;
        }
        i += tied.len();
    }
    (scores, (sorted[(n - 1) / 2].0, sorted[n / 2].0))
}

/// The two middle order statistics `(lo, hi)` of a non-empty slice (`lo == hi` when
/// `values.len()` is odd; `median = (lo + hi) / 2` when even).
pub(crate) fn median_pair(values: &[f64]) -> (f64, f64) {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    (sorted[(sorted.len() - 1) / 2], sorted[sorted.len() / 2])
}

/// Exact constancy check: returns `true` iff every element equals `slice[0]` bitwise/numerically.
/// Never uses an absolute epsilon threshold, preserving scale invariance down to `1e-300`.
#[allow(clippy::float_cmp)]
pub(crate) fn is_exact_constant(slice: &[f64]) -> bool {
    let Some(&first) = slice.first() else {
        return true;
    };
    slice.iter().all(|&x| x == first)
}
