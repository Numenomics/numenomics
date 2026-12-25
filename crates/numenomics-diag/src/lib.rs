//! Layer 1 (`numenomics-diag`): Native pure-Rust empirical statistical diagnostics (portable to `wasm32`).
//!
//! Depends strictly on Layer 0 (`numenomics-core`). Re-exports `numenomics_core::cert::*`
//! for ergonomic access alongside empirical diagnostics.

pub use numenomics_core::cert::*;

pub mod cascade_audit;
pub mod ess;
pub mod psis;
pub mod rhat;
pub mod straggler;

use ess::{EssResult, EssScratch, ess_from_split_chains, quantile_from_sorted_keys};
use numenomics_core::result::RhatStatus;
use rhat::{RhatResult, split_rhat_raw};

/// Combined output of fused rank-normalized split-`Rhat` and bulk/tail ESS.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RhatEssResult {
    /// Uncapped rank-normalized split-`Rhat` (bulk and folded).
    pub rhat: RhatResult,
    /// Bulk and tail effective sample sizes.
    pub ess: EssResult,
}

/// Bijective order-preserving map from IEEE-754 `f64` (`f64::total_cmp` order) to `u64`.
///
/// Sorting `(f64_to_sortable_u64(x), idx)` directly avoids indirect slice loads during sort
/// comparisons while matching `f64::total_cmp` on every finite value, `-0.0`/`+0.0`, `±Inf`,
/// and `±NaN`.
#[inline]
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
pub(crate) const fn f64_to_sortable_u64(x: f64) -> u64 {
    let bits = x.to_bits();
    let mask = ((bits as i64) >> 63) as u64;
    bits ^ (mask >> 1) ^ (1_u64 << 63)
}

/// Exact inverse of [`f64_to_sortable_u64`].
#[inline]
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
pub(crate) const fn sortable_u64_to_f64(k: u64) -> f64 {
    let mask = (((!k) as i64) >> 63) as u64;
    let bits = k ^ (mask >> 1) ^ (1_u64 << 63);
    f64::from_bits(bits)
}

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

/// Fill `lut` with Blom normal scores `Phi^{-1}(((i + 1) - 3/8) / (n + 1/4))` for `i in 0..n`.
#[allow(clippy::cast_precision_loss)]
fn fill_ndtri_lut(lut: &mut Vec<f64>, n: usize) {
    if lut.len() == n {
        return;
    }
    lut.resize(n, 0.0);
    let denom = (n as f64) + 0.25;
    for (i, dst) in lut.iter_mut().enumerate() {
        *dst = ndtri((((i + 1) as f64) - 0.375) / denom);
    }
}

/// Write average-rank (midrank) Blom normal scores into `scores` from an already-sorted
/// `(sortable_u64, orig_idx)` slice, using `ndtri_lut` on untied positions (zero `ndtri` calls).
#[allow(clippy::cast_precision_loss)]
fn bulk_scores_from_sorted(sorted: &[(u64, usize)], ndtri_lut: &[f64], scores: &mut [f64]) {
    let n = sorted.len();
    debug_assert_eq!(ndtri_lut.len(), n);
    debug_assert_eq!(scores.len(), n);
    let denom = (n as f64) + 0.25;
    let mut i = 0;
    while i < n {
        let key_i = sorted[i].0;
        let mut j = i + 1;
        while j < n && sorted[j].0 == key_i {
            j += 1;
        }
        if j == i + 1 {
            scores[sorted[i].1] = ndtri_lut[i];
        } else {
            let avg_rank = 0.5 * ((i + 1 + j) as f64);
            let z = ndtri((avg_rank - 0.375) / denom);
            for &(_, idx) in &sorted[i..j] {
                scores[idx] = z;
            }
        }
        i = j;
    }
}

/// Compute folded average-rank Blom normal scores on `|x * 0.5 - med * 0.5|` directly from an
/// already-sorted `(sortable_u64, orig_idx)` slice in `O(N)` via two-way merge — zero second sort!
///
/// Because `a_0 <= ... <= a_{n-1}` is sorted, `|a_i * 0.5 - half_med|` is non-increasing on
/// `{i : a_i <= med}` and non-decreasing on `{i : a_i > med}` (proven in Pudding
/// `Cascade.Certificates.DiagnosticsIdentities.folded_split_two_monotone_halves`).
#[allow(clippy::cast_precision_loss)]
fn folded_scores_from_sorted(
    sorted: &[(u64, usize)],
    ndtri_lut: &[f64],
    tie_buf: &mut Vec<usize>,
    scores: &mut [f64],
) {
    let n = sorted.len();
    debug_assert_eq!(ndtri_lut.len(), n);
    debug_assert_eq!(scores.len(), n);
    if n == 0 {
        return;
    }

    let med = if n % 2 == 1 {
        sortable_u64_to_f64(sorted[n / 2].0)
    } else {
        f64::midpoint(
            sortable_u64_to_f64(sorted[n / 2 - 1].0),
            sortable_u64_to_f64(sorted[n / 2].0),
        )
    };
    let half_med = med * 0.5;

    // Partition at first index with value > med.
    let split = sorted.partition_point(|&(k, _)| sortable_u64_to_f64(k) <= med);
    let mut l = split; // left stream yields sorted[l - 1], sorted[l - 2], ..., sorted[0]
    let mut r = split; // right stream yields sorted[r], sorted[r + 1], ..., sorted[n - 1]

    // Current head folded values (always non-negative finite f64; IEEE .abs() clears sign bit).
    let mut has_l = l > 0;
    let mut left_val = if has_l {
        (sortable_u64_to_f64(sorted[l - 1].0) * 0.5 - half_med).abs()
    } else {
        0.0
    };
    let mut left_bits = left_val.to_bits();

    let mut has_r = r < n;
    let mut right_val = if has_r {
        (sortable_u64_to_f64(sorted[r].0) * 0.5 - half_med).abs()
    } else {
        0.0
    };
    let mut right_bits = right_val.to_bits();

    let denom = (n as f64) + 0.25;
    let mut pos = 0_usize;

    while pos < n {
        // Choose the smaller head distance (exact total order on non-negative finite f64 == u64 bits).
        let (cur_bits, first_idx) = if has_l && (!has_r || left_bits <= right_bits) {
            let idx = sorted[l - 1].1;
            let bits = left_bits;
            l -= 1;
            has_l = l > 0;
            if has_l {
                left_val = (sortable_u64_to_f64(sorted[l - 1].0) * 0.5 - half_med).abs();
                left_bits = left_val.to_bits();
            }
            (bits, idx)
        } else {
            let idx = sorted[r].1;
            let bits = right_bits;
            r += 1;
            has_r = r < n;
            if has_r {
                right_val = (sortable_u64_to_f64(sorted[r].0) * 0.5 - half_med).abs();
                right_bits = right_val.to_bits();
            }
            (bits, idx)
        };

        // Fast path: untied element (next head on both sides strictly larger).
        if (!has_l || left_bits != cur_bits) && (!has_r || right_bits != cur_bits) {
            scores[first_idx] = ndtri_lut[pos];
            pos += 1;
            continue;
        }

        // Tied run: drain all matching elements from both left and right streams.
        tie_buf.clear();
        tie_buf.push(first_idx);
        let start = pos;
        pos += 1;

        while has_l && left_bits == cur_bits {
            tie_buf.push(sorted[l - 1].1);
            pos += 1;
            l -= 1;
            has_l = l > 0;
            if has_l {
                left_val = (sortable_u64_to_f64(sorted[l - 1].0) * 0.5 - half_med).abs();
                left_bits = left_val.to_bits();
            }
        }
        while has_r && right_bits == cur_bits {
            tie_buf.push(sorted[r].1);
            pos += 1;
            r += 1;
            has_r = r < n;
            if has_r {
                right_val = (sortable_u64_to_f64(sorted[r].0) * 0.5 - half_med).abs();
                right_bits = right_val.to_bits();
            }
        }

        let avg_rank = 0.5 * ((start + 1 + pos) as f64);
        let z = ndtri((avg_rank - 0.375) / denom);
        for &idx in tie_buf.iter() {
            scores[idx] = z;
        }
    }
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

/// Classification of validated raw chains before split-chain diagnostic work.
enum ChainValidation {
    Invalid,
    IdenticalConstants,
    DivergentConstants,
    NonConstant { half: usize, m: usize },
}

#[allow(clippy::float_cmp)]
fn validate_chains(chains: &[&[f64]]) -> ChainValidation {
    if chains.is_empty() || chains[0].len() < 4 || chains.iter().any(|c| c.len() != chains[0].len())
    {
        return ChainValidation::Invalid;
    }
    if chains.iter().any(|c| c.iter().any(|x| !x.is_finite())) {
        return ChainValidation::Invalid;
    }
    if chains.iter().all(|c| is_exact_constant(c)) {
        let first_val = chains[0][0];
        if chains.iter().all(|c| c[0] == first_val) {
            return ChainValidation::IdenticalConstants;
        }
        return ChainValidation::DivergentConstants;
    }
    let n = chains[0].len();
    ChainValidation::NonConstant {
        half: n / 2,
        m: chains.len() * 2,
    }
}

fn combine_rhat(rhat_bulk: f64, rhat_folded: f64) -> RhatResult {
    let value = if rhat_bulk.is_infinite() || rhat_folded.is_infinite() {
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

    let status = if value.is_infinite() {
        RhatStatus::DivergentConstantChains
    } else if value.is_nan() {
        RhatStatus::UndefinedIdenticalConstants
    } else {
        RhatStatus::Finite
    };

    RhatResult {
        value,
        rhat_bulk,
        rhat_folded,
        status,
    }
}

/// Reusable, thread-local-friendly scratch workspace for fused rank-normalized split-`Rhat`
/// and bulk/tail ESS computations across many parameters with the same `(n_chains, n_draws)`.
///
/// Amortizes the `ndtri` lookup table, real-to-complex half-size FFT plan/twiddles, and all
/// intermediate sort/score/indicator buffers to zero per-parameter heap allocations.
#[derive(Debug)]
pub struct DiagWorkspace {
    ndtri_lut: Vec<f64>,
    flat: Vec<f64>,
    sorted: Vec<(u64, usize)>,
    z_buf: Vec<f64>,
    ind_buf: Vec<f64>,
    tie_buf: Vec<usize>,
    chain_means: Vec<f64>,
    ess_scratch: EssScratch,
}

impl DiagWorkspace {
    /// Create a workspace pre-sized for `n_chains` chains of `n_draws` draws each.
    ///
    /// If later called on a different `(n_chains, n_draws)`, buffers and plans resize automatically.
    #[must_use]
    pub fn new(n_chains: usize, n_draws: usize) -> Self {
        let half = n_draws / 2;
        let m = n_chains * 2;
        let total = m * half;
        let mut ndtri_lut = Vec::new();
        if total > 0 {
            fill_ndtri_lut(&mut ndtri_lut, total);
        }
        Self {
            ndtri_lut,
            flat: Vec::with_capacity(total),
            sorted: Vec::with_capacity(total),
            z_buf: vec![0.0; total],
            ind_buf: vec![0.0; total],
            tie_buf: Vec::new(),
            chain_means: Vec::with_capacity(m),
            ess_scratch: EssScratch::new(m, half.max(2)),
        }
    }

    /// Flatten split chains (`m = 2 * C` halves of length `half`) and sort `(sortable_u64, idx)` once.
    fn prepare_flat_and_sort(&mut self, chains: &[&[f64]], half: usize, m: usize) {
        let n = chains[0].len();
        let second_start = n - half;
        let total = m * half;

        self.flat.clear();
        self.flat.reserve(total);
        for ch in chains {
            self.flat.extend_from_slice(&ch[..half]);
            self.flat.extend_from_slice(&ch[second_start..]);
        }

        self.sorted.clear();
        self.sorted.reserve(total);
        for (idx, &x) in self.flat.iter().enumerate() {
            self.sorted.push((f64_to_sortable_u64(x), idx));
        }
        self.sorted.sort_unstable_by_key(|&(k, _)| k);

        fill_ndtri_lut(&mut self.ndtri_lut, total);
        self.z_buf.resize(total, 0.0);
    }

    /// Compute fused rank-normalized split-`Rhat` + bulk ESS + tail ESS in a single sort pass.
    #[must_use]
    pub fn rank_split_rhat_and_ess(&mut self, chains: &[&[f64]]) -> RhatEssResult {
        let (half, m) = match validate_chains(chains) {
            ChainValidation::Invalid => {
                return RhatEssResult {
                    rhat: RhatResult {
                        value: f64::NAN,
                        rhat_bulk: f64::NAN,
                        rhat_folded: f64::NAN,
                        status: RhatStatus::InsufficientDraws,
                    },
                    ess: EssResult {
                        ess_bulk: 0.0,
                        ess_tail: 0.0,
                    },
                };
            }
            ChainValidation::IdenticalConstants => {
                return RhatEssResult {
                    rhat: RhatResult {
                        value: f64::NAN,
                        rhat_bulk: f64::NAN,
                        rhat_folded: f64::NAN,
                        status: RhatStatus::UndefinedIdenticalConstants,
                    },
                    ess: EssResult {
                        ess_bulk: 0.0,
                        ess_tail: 0.0,
                    },
                };
            }
            ChainValidation::DivergentConstants => {
                return RhatEssResult {
                    rhat: RhatResult {
                        value: f64::INFINITY,
                        rhat_bulk: f64::INFINITY,
                        rhat_folded: f64::INFINITY,
                        status: RhatStatus::DivergentConstantChains,
                    },
                    ess: EssResult {
                        ess_bulk: 0.0,
                        ess_tail: 0.0,
                    },
                };
            }
            ChainValidation::NonConstant { half, m } => (half, m),
        };

        self.prepare_flat_and_sort(chains, half, m);
        let total = m * half;

        // 1. Bulk rank-normalized scores -> both rhat_bulk AND ess_bulk.
        bulk_scores_from_sorted(&self.sorted, &self.ndtri_lut, &mut self.z_buf);
        let rhat_bulk = split_rhat_raw(&self.z_buf, m, half, &mut self.chain_means);
        self.ess_scratch.ensure(m, half);
        let ess_bulk = ess_from_split_chains(&self.z_buf, m, half, &mut self.ess_scratch);

        // 2. Folded rank-normalized scores via O(N) two-way merge -> rhat_folded.
        folded_scores_from_sorted(
            &self.sorted,
            &self.ndtri_lut,
            &mut self.tie_buf,
            &mut self.z_buf,
        );
        let rhat_folded = split_rhat_raw(&self.z_buf, m, half, &mut self.chain_means);

        // 3. Tail ESS from O(1) q05 / q95 on the already-sorted keys.
        let q05 = quantile_from_sorted_keys(&self.sorted, 0.05);
        let q95 = quantile_from_sorted_keys(&self.sorted, 0.95);
        self.ind_buf.resize(total, 0.0);

        for (dst, &x) in self.ind_buf.iter_mut().zip(self.flat.iter()) {
            *dst = if x <= q05 { 1.0 } else { 0.0 };
        }
        let ess_q05 = ess_from_split_chains(&self.ind_buf, m, half, &mut self.ess_scratch);

        for (dst, &x) in self.ind_buf.iter_mut().zip(self.flat.iter()) {
            *dst = if x <= q95 { 1.0 } else { 0.0 };
        }
        let ess_q95 = ess_from_split_chains(&self.ind_buf, m, half, &mut self.ess_scratch);

        RhatEssResult {
            rhat: combine_rhat(rhat_bulk, rhat_folded),
            ess: EssResult {
                ess_bulk,
                ess_tail: ess_q05.min(ess_q95),
            },
        }
    }

    /// Compute fused rank-normalized split-`Rhat` + bulk ESS only (skipping tail indicator FFTs).
    ///
    /// Ideal for convergence monitors (e.g. `tce::stationary::convergence`) that need `split_rhat`
    /// and `ess_bulk` without paying for tail ESS.
    #[must_use]
    pub fn rank_split_rhat_and_bulk_ess(&mut self, chains: &[&[f64]]) -> (RhatResult, f64) {
        let (half, m) = match validate_chains(chains) {
            ChainValidation::Invalid => {
                return (
                    RhatResult {
                        value: f64::NAN,
                        rhat_bulk: f64::NAN,
                        rhat_folded: f64::NAN,
                        status: RhatStatus::InsufficientDraws,
                    },
                    0.0,
                );
            }
            ChainValidation::IdenticalConstants => {
                return (
                    RhatResult {
                        value: f64::NAN,
                        rhat_bulk: f64::NAN,
                        rhat_folded: f64::NAN,
                        status: RhatStatus::UndefinedIdenticalConstants,
                    },
                    0.0,
                );
            }
            ChainValidation::DivergentConstants => {
                return (
                    RhatResult {
                        value: f64::INFINITY,
                        rhat_bulk: f64::INFINITY,
                        rhat_folded: f64::INFINITY,
                        status: RhatStatus::DivergentConstantChains,
                    },
                    0.0,
                );
            }
            ChainValidation::NonConstant { half, m } => (half, m),
        };

        self.prepare_flat_and_sort(chains, half, m);

        bulk_scores_from_sorted(&self.sorted, &self.ndtri_lut, &mut self.z_buf);
        let rhat_bulk = split_rhat_raw(&self.z_buf, m, half, &mut self.chain_means);
        self.ess_scratch.ensure(m, half);
        let ess_bulk = ess_from_split_chains(&self.z_buf, m, half, &mut self.ess_scratch);

        folded_scores_from_sorted(
            &self.sorted,
            &self.ndtri_lut,
            &mut self.tie_buf,
            &mut self.z_buf,
        );
        let rhat_folded = split_rhat_raw(&self.z_buf, m, half, &mut self.chain_means);

        (combine_rhat(rhat_bulk, rhat_folded), ess_bulk)
    }

    /// Compute rank-normalized split-`Rhat` using this reusable workspace (single sort + `O(N)` merge).
    #[must_use]
    pub fn rank_split_rhat(&mut self, chains: &[&[f64]]) -> RhatResult {
        let (half, m) = match validate_chains(chains) {
            ChainValidation::Invalid => {
                return RhatResult {
                    value: f64::NAN,
                    rhat_bulk: f64::NAN,
                    rhat_folded: f64::NAN,
                    status: RhatStatus::InsufficientDraws,
                };
            }
            ChainValidation::IdenticalConstants => {
                return RhatResult {
                    value: f64::NAN,
                    rhat_bulk: f64::NAN,
                    rhat_folded: f64::NAN,
                    status: RhatStatus::UndefinedIdenticalConstants,
                };
            }
            ChainValidation::DivergentConstants => {
                return RhatResult {
                    value: f64::INFINITY,
                    rhat_bulk: f64::INFINITY,
                    rhat_folded: f64::INFINITY,
                    status: RhatStatus::DivergentConstantChains,
                };
            }
            ChainValidation::NonConstant { half, m } => (half, m),
        };

        self.prepare_flat_and_sort(chains, half, m);

        bulk_scores_from_sorted(&self.sorted, &self.ndtri_lut, &mut self.z_buf);
        let rhat_bulk = split_rhat_raw(&self.z_buf, m, half, &mut self.chain_means);

        folded_scores_from_sorted(
            &self.sorted,
            &self.ndtri_lut,
            &mut self.tie_buf,
            &mut self.z_buf,
        );
        let rhat_folded = split_rhat_raw(&self.z_buf, m, half, &mut self.chain_means);

        combine_rhat(rhat_bulk, rhat_folded)
    }

    /// Compute bulk and tail ESS using this reusable workspace (single sort + half-size FFTs).
    #[must_use]
    pub fn bulk_tail_ess(&mut self, chains: &[&[f64]]) -> EssResult {
        let ChainValidation::NonConstant { half, m } = validate_chains(chains) else {
            return EssResult {
                ess_bulk: 0.0,
                ess_tail: 0.0,
            };
        };

        self.prepare_flat_and_sort(chains, half, m);
        let total = m * half;

        bulk_scores_from_sorted(&self.sorted, &self.ndtri_lut, &mut self.z_buf);
        self.ess_scratch.ensure(m, half);
        let ess_bulk = ess_from_split_chains(&self.z_buf, m, half, &mut self.ess_scratch);

        let q05 = quantile_from_sorted_keys(&self.sorted, 0.05);
        let q95 = quantile_from_sorted_keys(&self.sorted, 0.95);
        self.ind_buf.resize(total, 0.0);

        for (dst, &x) in self.ind_buf.iter_mut().zip(self.flat.iter()) {
            *dst = if x <= q05 { 1.0 } else { 0.0 };
        }
        let ess_q05 = ess_from_split_chains(&self.ind_buf, m, half, &mut self.ess_scratch);

        for (dst, &x) in self.ind_buf.iter_mut().zip(self.flat.iter()) {
            *dst = if x <= q95 { 1.0 } else { 0.0 };
        }
        let ess_q95 = ess_from_split_chains(&self.ind_buf, m, half, &mut self.ess_scratch);

        EssResult {
            ess_bulk,
            ess_tail: ess_q05.min(ess_q95),
        }
    }

    /// Compute bulk ESS only using this reusable workspace (skips tail indicator FFTs).
    #[must_use]
    pub fn bulk_ess_only(&mut self, chains: &[&[f64]]) -> f64 {
        let ChainValidation::NonConstant { half, m } = validate_chains(chains) else {
            return 0.0;
        };

        self.prepare_flat_and_sort(chains, half, m);
        bulk_scores_from_sorted(&self.sorted, &self.ndtri_lut, &mut self.z_buf);
        self.ess_scratch.ensure(m, half);
        ess_from_split_chains(&self.z_buf, m, half, &mut self.ess_scratch)
    }
}

/// Convenience one-shot fused rank-normalized split-`Rhat` + bulk/tail ESS.
///
/// When evaluating many parameters of identical shape, prefer creating a [`DiagWorkspace`]
/// once per worker thread to amortize the `ndtri` LUT, FFT twiddles, and scratch buffers.
#[must_use]
pub fn rank_split_rhat_and_ess(chains: &[&[f64]]) -> RhatEssResult {
    let n_draws = chains.first().map_or(0, |c| c.len());
    let mut ws = DiagWorkspace::new(chains.len(), n_draws);
    ws.rank_split_rhat_and_ess(chains)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ess::{bulk_ess_only, bulk_tail_ess};
    use crate::rhat::rank_split_rhat;
    use numenomics_core::rng::{PhaseDomain, Substream};

    /// Reference indirect-sort rank normalization (original algorithm) for parity checks.
    #[allow(clippy::cast_precision_loss)]
    fn ref_rank_normalize(flat: &[f64]) -> Vec<f64> {
        let n = flat.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| flat[a].total_cmp(&flat[b]));
        let mut scores = vec![0.0; n];
        let denom = (n as f64) + 0.25;
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && flat[order[j]].to_bits() == flat[order[i]].to_bits() {
                j += 1;
            }
            let avg_rank = 0.5 * ((i + 1 + j) as f64);
            let z = ndtri((avg_rank - 0.375) / denom);
            for &idx in &order[i..j] {
                scores[idx] = z;
            }
            i = j;
        }
        scores
    }

    fn ref_median(values: &[f64]) -> f64 {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        if n % 2 == 1 {
            sorted[n / 2]
        } else {
            f64::midpoint(sorted[n / 2 - 1], sorted[n / 2])
        }
    }

    /// Reference direct O(N^2) lag autocovariance split-chain ESS.
    #[allow(
        clippy::cast_precision_loss,
        clippy::float_cmp,
        clippy::many_single_char_names
    )]
    fn ref_ess_from_split_chains(flat: &[f64], m: usize, n: usize) -> f64 {
        if m == 0 || n < 2 {
            return 0.0;
        }
        let m_f = m as f64;
        let n_f = n as f64;
        let mut means = Vec::with_capacity(m);
        let mut vars = Vec::with_capacity(m);
        let mut sum_acov = vec![0.0; n];
        for ch in flat.chunks_exact(n) {
            let mean = ch.iter().sum::<f64>() / n_f;
            let centered: Vec<f64> = ch.iter().map(|&x| x - mean).collect();
            let acov0 = centered.iter().map(|&x| x * x).sum::<f64>() / n_f;
            means.push(mean);
            vars.push(acov0 * (n_f / (n_f - 1.0)));
            for t in 1..n {
                let mut s = 0.0;
                for i in 0..(n - t) {
                    s += centered[i] * centered[i + t];
                }
                sum_acov[t] += s / n_f;
            }
        }
        let grand_mean = means.iter().sum::<f64>() / m_f;
        let w = vars.iter().sum::<f64>() / m_f;
        let b = if m > 1 {
            n_f * means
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
        let mut rho_hat = Vec::with_capacity(n);
        rho_hat.push(1.0);
        for &sa in &sum_acov[1..n] {
            rho_hat.push(1.0 - (w - sa / m_f) / var_plus);
        }
        let mut p_hat = Vec::new();
        let mut t = 0;
        while t + 1 < n {
            let pair = rho_hat[t] + rho_hat[t + 1];
            if pair <= 0.0 {
                break;
            }
            p_hat.push(pair);
            t += 2;
        }
        if p_hat.is_empty() {
            return m_f * n_f;
        }
        for i in 1..p_hat.len() {
            if p_hat[i] > p_hat[i - 1] {
                p_hat[i] = p_hat[i - 1];
            }
        }
        let total = m_f * n_f;
        let tau = (-1.0 + 2.0 * p_hat.iter().sum::<f64>()).max(1.0);
        let ess = (total / tau).min(total);
        if ess.is_finite() && ess > 0.0 {
            ess
        } else {
            0.0
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn ref_rhat_and_ess(chains: &[&[f64]]) -> (RhatResult, EssResult) {
        let ChainValidation::NonConstant { half, m } = validate_chains(chains) else {
            panic!("ref_rhat_and_ess expects valid non-constant chains");
        };
        let n = chains[0].len();
        let second_start = n - half;
        let mut flat = Vec::with_capacity(m * half);
        for ch in chains {
            flat.extend_from_slice(&ch[..half]);
            flat.extend_from_slice(&ch[second_start..]);
        }
        let z_bulk = ref_rank_normalize(&flat);
        let mut means = Vec::new();
        let rhat_bulk = split_rhat_raw(&z_bulk, m, half, &mut means);
        let ess_bulk = ref_ess_from_split_chains(&z_bulk, m, half);

        let med = ref_median(&flat);
        let half_med = med * 0.5;
        let folded: Vec<f64> = flat.iter().map(|&x| (x * 0.5 - half_med).abs()).collect();
        let z_folded = ref_rank_normalize(&folded);
        let rhat_folded = split_rhat_raw(&z_folded, m, half, &mut means);

        let mut sorted = flat.clone();
        sorted.sort_by(f64::total_cmp);
        let q = |p: f64| {
            let pos = p * ((sorted.len() - 1) as f64);
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(sorted.len() - 1);
            let frac = pos - (lo as f64);
            sorted[lo] * (1.0 - frac) + sorted[hi] * frac
        };
        let q05 = q(0.05);
        let q95 = q(0.95);
        let ind05: Vec<f64> = flat
            .iter()
            .map(|&x| if x <= q05 { 1.0 } else { 0.0 })
            .collect();
        let ind95: Vec<f64> = flat
            .iter()
            .map(|&x| if x <= q95 { 1.0 } else { 0.0 })
            .collect();
        let ess_tail = ref_ess_from_split_chains(&ind05, m, half)
            .min(ref_ess_from_split_chains(&ind95, m, half));

        (
            combine_rhat(rhat_bulk, rhat_folded),
            EssResult { ess_bulk, ess_tail },
        )
    }

    fn assert_rhat_close(got: RhatResult, want: RhatResult, tol: f64, label: &str) {
        assert_eq!(got.status, want.status, "{label}: status mismatch");
        if want.value.is_nan() {
            assert!(
                got.value.is_nan(),
                "{label}: expected NaN, got {}",
                got.value
            );
        } else if want.value.is_infinite() {
            assert!(
                got.value.is_infinite(),
                "{label}: expected Inf, got {}",
                got.value
            );
        } else {
            assert!(
                (got.value - want.value).abs() <= tol,
                "{label}: value got={} want={}",
                got.value,
                want.value
            );
            assert!(
                (got.rhat_bulk - want.rhat_bulk).abs() <= tol
                    || (got.rhat_bulk.is_nan() && want.rhat_bulk.is_nan()),
                "{label}: rhat_bulk got={} want={}",
                got.rhat_bulk,
                want.rhat_bulk
            );
            assert!(
                (got.rhat_folded - want.rhat_folded).abs() <= tol
                    || (got.rhat_folded.is_nan() && want.rhat_folded.is_nan()),
                "{label}: rhat_folded got={} want={}",
                got.rhat_folded,
                want.rhat_folded
            );
        }
    }

    #[test]
    fn f64_sortable_u64_roundtrip_and_total_cmp_parity() {
        let vals = [
            f64::from_bits(0xfff8_0000_0000_0001), // -NaN
            f64::NEG_INFINITY,
            -f64::MAX,
            -1e300,
            -1.0,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0,
            1e300,
            f64::MAX,
            f64::INFINITY,
            f64::from_bits(0x7ff8_0000_0000_0001), // +NaN
        ];
        for &x in &vals {
            let k = f64_to_sortable_u64(x);
            assert_eq!(sortable_u64_to_f64(k).to_bits(), x.to_bits());
        }
        for i in 0..vals.len() {
            for j in 0..vals.len() {
                assert_eq!(
                    f64_to_sortable_u64(vals[i]).cmp(&f64_to_sortable_u64(vals[j])),
                    vals[i].total_cmp(&vals[j]),
                    "ordering mismatch between idx {i} and {j}"
                );
            }
        }
    }

    #[test]
    fn fused_rhat_ess_constant_near_constant_and_extreme_draws() {
        // Identical constant chains
        let c_a = vec![3.5; 40];
        let c_b = vec![3.5; 40];
        let fused = rank_split_rhat_and_ess(&[&c_a, &c_b]);
        assert_eq!(fused.rhat.status, RhatStatus::UndefinedIdenticalConstants);
        assert!(fused.rhat.value.is_nan());
        assert_eq!(fused.ess.ess_bulk, 0.0);
        assert_eq!(fused.ess.ess_tail, 0.0);
        assert_eq!(bulk_ess_only(&[&c_a, &c_b]), 0.0);

        // Divergent constant chains
        let c_c = vec![-2.0; 40];
        let fused_div = rank_split_rhat_and_ess(&[&c_a, &c_c]);
        assert_eq!(fused_div.rhat.status, RhatStatus::DivergentConstantChains);
        assert!(fused_div.rhat.value.is_infinite());
        assert_eq!(fused_div.ess.ess_bulk, 0.0);
        assert_eq!(bulk_ess_only(&[&c_a, &c_c]), 0.0);

        // Near-constant 1e-200 rescaled draws preserve exact finite Rhat & ESS
        let mut rng = Substream::new(777, PhaseDomain::Production, 1, 0);
        let raw: Vec<Vec<f64>> = (0..4)
            .map(|_| {
                let mut v = vec![0.0; 120];
                rng.fill_normal_f64(&mut v);
                v
            })
            .collect();
        let tiny: Vec<Vec<f64>> = raw
            .iter()
            .map(|c| c.iter().map(|&x| x * 1e-200).collect())
            .collect();
        let raw_refs: Vec<&[f64]> = raw.iter().map(Vec::as_slice).collect();
        let tiny_refs: Vec<&[f64]> = tiny.iter().map(Vec::as_slice).collect();
        let res_raw = rank_split_rhat_and_ess(&raw_refs);
        let res_tiny = rank_split_rhat_and_ess(&tiny_refs);
        assert_eq!(res_tiny.rhat.status, RhatStatus::Finite);
        assert!((res_raw.rhat.value - res_tiny.rhat.value).abs() < 1e-12);
        assert!((res_raw.ess.ess_bulk - res_tiny.ess.ess_bulk).abs() < 1e-10);
        assert!((res_raw.ess.ess_tail - res_tiny.ess.ess_tail).abs() < 1e-10);
        assert_eq!(
            bulk_ess_only(&tiny_refs).to_bits(),
            res_tiny.ess.ess_bulk.to_bits()
        );

        // Extreme +/-1e300 and +/-f64::MAX draws: overflow-safe |x*0.5 - med*0.5| folding!
        let ext: Vec<Vec<f64>> = raw
            .iter()
            .map(|c| {
                c.iter()
                    .enumerate()
                    .map(|(i, &x)| {
                        if i % 5 == 0 {
                            1e300
                        } else if i % 5 == 1 {
                            -1e300
                        } else if i % 5 == 2 {
                            f64::MAX
                        } else if i % 5 == 3 {
                            -f64::MAX
                        } else {
                            x * 1e299
                        }
                    })
                    .collect()
            })
            .collect();
        let ext_refs: Vec<&[f64]> = ext.iter().map(Vec::as_slice).collect();
        let res_ext = rank_split_rhat_and_ess(&ext_refs);
        let (ref_r, ref_e) = ref_rhat_and_ess(&ext_refs);
        assert_eq!(res_ext.rhat.status, RhatStatus::Finite);
        assert!(res_ext.rhat.value.is_finite());
        assert_rhat_close(res_ext.rhat, ref_r, 1e-12, "extreme_1e300");
        assert!((res_ext.ess.ess_bulk - ref_e.ess_bulk).abs() < 1e-9);
        assert!((res_ext.ess.ess_tail - ref_e.ess_tail).abs() < 1e-9);
    }

    #[test]
    fn fused_rhat_ess_heavy_ties_discrete_signed_zero_nan_inf() {
        // 1. Binary / discrete draws with heavy ties across left/right folded streams
        let c1 = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
        let c2 = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        let refs_bin: [&[f64]; 2] = [&c1, &c2];
        let got_bin = rank_split_rhat_and_ess(&refs_bin);
        let (ref_r, ref_e) = ref_rhat_and_ess(&refs_bin);
        assert_rhat_close(got_bin.rhat, ref_r, 1e-12, "binary_ties");
        assert!((got_bin.ess.ess_bulk - ref_e.ess_bulk).abs() < 1e-9);
        assert!((got_bin.ess.ess_tail - ref_e.ess_tail).abs() < 1e-9);

        // 2. Mixed -0.0 and +0.0 with symmetric +/-1.0 ties around median 0.0
        let z1 = [-0.0, 0.0, -1.0, 1.0, -0.0, 0.0, -2.0, 2.0, -0.0, 0.0];
        let z2 = [0.0, -0.0, 1.0, -1.0, 0.0, -0.0, 2.0, -2.0, 0.0, -0.0];
        let refs_zero: [&[f64]; 2] = [&z1, &z2];
        let got_zero = rank_split_rhat_and_ess(&refs_zero);
        let (ref_rhat_z, ref_ess_z) = ref_rhat_and_ess(&refs_zero);
        assert_rhat_close(got_zero.rhat, ref_rhat_z, 1e-12, "signed_zero_ties");
        assert!((got_zero.ess.ess_bulk - ref_ess_z.ess_bulk).abs() < 1e-9);
        assert!((got_zero.ess.ess_tail - ref_ess_z.ess_tail).abs() < 1e-9);
        assert_eq!(got_zero.rhat, rank_split_rhat(&refs_zero));
        assert_eq!(got_zero.ess, bulk_tail_ess(&refs_zero));

        // 3. NaN / +Inf / -Inf rejected cleanly
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let bad_c = [1.0, 2.0, bad, 4.0, 5.0, 6.0];
            let ok_c = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
            let res = rank_split_rhat_and_ess(&[&bad_c, &ok_c]);
            assert_eq!(res.rhat.status, RhatStatus::InsufficientDraws);
            assert!(res.rhat.value.is_nan());
            assert_eq!(res.ess.ess_bulk, 0.0);
            assert_eq!(res.ess.ess_tail, 0.0);
            assert_eq!(bulk_ess_only(&[&bad_c, &ok_c]), 0.0);
        }
    }

    #[test]
    fn fused_rhat_ess_tiny_non_pow2_odd_and_single_chains() {
        let mut rng = Substream::new(2026, PhaseDomain::Production, 9, 0);
        let mut ws = DiagWorkspace::new(1, 4);

        // N = 2, 3 -> InsufficientDraws & 0.0 ESS
        for n in [2_u32, 3] {
            let c1: Vec<f64> = (0..n).map(f64::from).collect();
            let c2: Vec<f64> = (0..n).map(|i| f64::from(i + 1)).collect();
            let res = ws.rank_split_rhat_and_ess(&[&c1, &c2]);
            assert_eq!(res.rhat.status, RhatStatus::InsufficientDraws);
            assert_eq!(res.ess.ess_bulk, 0.0);
            assert_eq!(ws.bulk_ess_only(&[&c1, &c2]), 0.0);
        }

        // N = 4, 5, 7, 16, 17, 33, 65 across C = 1, 2, 3, 5 reusing the SAME DiagWorkspace
        for &n in &[4_usize, 5, 7, 16, 17, 33, 65] {
            for &c_count in &[1_usize, 2, 3, 5] {
                let chains: Vec<Vec<f64>> = (0..c_count)
                    .map(|_| {
                        let mut v = vec![0.0; n];
                        rng.fill_normal_f64(&mut v);
                        v
                    })
                    .collect();
                let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
                let got = ws.rank_split_rhat_and_ess(&refs);
                let (got_rhat_b, got_ess_b) = ws.rank_split_rhat_and_bulk_ess(&refs);
                let got_only = ws.bulk_ess_only(&refs);
                let one_shot = rank_split_rhat_and_ess(&refs);
                let (ref_r, ref_e) = ref_rhat_and_ess(&refs);

                // Workspace reuse is bit-identical to one-shot & bulk-only APIs
                assert_eq!(got.rhat.value.to_bits(), one_shot.rhat.value.to_bits());
                assert_eq!(got.rhat.value.to_bits(), got_rhat_b.value.to_bits());
                assert_eq!(got.ess.ess_bulk.to_bits(), one_shot.ess.ess_bulk.to_bits());
                assert_eq!(got.ess.ess_bulk.to_bits(), got_ess_b.to_bits());
                assert_eq!(got.ess.ess_bulk.to_bits(), got_only.to_bits());
                assert_eq!(got.ess.ess_tail.to_bits(), one_shot.ess.ess_tail.to_bits());

                // Close match to exact O(N^2) direct autocovariance reference
                assert_rhat_close(got.rhat, ref_r, 1e-12, &format!("C={c_count} N={n}"));
                assert!(
                    (got.ess.ess_bulk - ref_e.ess_bulk).abs() <= 1e-8 * ref_e.ess_bulk.max(1.0),
                    "C={c_count} N={n} bulk: got={} want={}",
                    got.ess.ess_bulk,
                    ref_e.ess_bulk
                );
                assert!(
                    (got.ess.ess_tail - ref_e.ess_tail).abs() <= 1e-8 * ref_e.ess_tail.max(1.0),
                    "C={c_count} N={n} tail: got={} want={}",
                    got.ess.ess_tail,
                    ref_e.ess_tail
                );
            }
        }
    }
}
