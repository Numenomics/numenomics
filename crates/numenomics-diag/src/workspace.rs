//! Fused single-sort, reusable-FFT workspace for single-parameter MCMC diagnostics.
//!
//! Computes uncapped rank-normalized split-`Rhat`, bulk ESS, tail ESS, and MCSE in one pass
//! using a single sort per parameter and a cached radix-2 FFT plan built once per half-chain
//! length rather than 3 times per parameter.
//!
//! In steady state (once scratch buffers and the FFT plan match `(n_chains, n_draws)`), every
//! call to [`DiagnosticWorkspace::compute`] or [`DiagnosticWorkspace::compute_contiguous`]
//! performs zero heap allocations while preserving exact numerical parity with
//! [`rank_split_rhat`](crate::rhat::rank_split_rhat) and
//! [`bulk_tail_ess`](crate::ess::bulk_tail_ess).

use numenomics_core::result::RhatStatus;
use numenomics_core::special::normal_quantile;
use numenomics_core::stats::quantile_sorted;
use serde::{Deserialize, Serialize};

use crate::ess::EssScratch;
use crate::is_exact_constant;
use crate::rhat::{RhatResult, split_rhat_raw_with_scratch, undefined};

/// Complete single-parameter convergence diagnostics computed in one fused pass.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParamDiagnostics {
    /// Uncapped rank-normalized split-`Rhat` (bulk, folded, max value, and status).
    pub rhat: RhatResult,
    /// Rank-normalized bulk effective sample size (`0.0` on constant or invalid chains).
    pub ess_bulk: f64,
    /// Minimum of 5% and 95% quantile indicator ESS (`0.0` on constant or invalid chains).
    pub ess_tail: f64,
    /// Pooled Monte Carlo standard error `sd / sqrt(ess_bulk)`, or `f64::NAN` when `ess_bulk`
    /// is not finite and strictly positive.
    pub mcse: f64,
}

impl ParamDiagnostics {
    fn invalid(status: RhatStatus) -> Self {
        Self {
            rhat: undefined(status),
            ess_bulk: 0.0,
            ess_tail: 0.0,
            mcse: f64::NAN,
        }
    }
}

/// Reusable per-thread scratch workspace and cached radix-2 FFT plan for fused single-parameter
/// MCMC diagnostics.
///
/// Construct once per worker thread via [`DiagnosticWorkspace::new`] (or
/// [`DiagnosticWorkspace::default`]) and reuse across all parameters of a chain archive.
#[derive(Clone, Debug, Default)]
pub struct DiagnosticWorkspace {
    ess: EssScratch,
    /// Cached untied Blom normal scores `Phi^{-1}(((i + 1) - 3/8) / (split_len + 1/4))` for the
    /// current `split_len = 2 * n_chains * (n_draws / 2)`, built once per `(n_chains, n_draws)`.
    blom_scores: Vec<f64>,
    /// `(value, split_flat_index)` pairs sorted once per parameter (`len = 2 * n_chains * half`).
    sorted: Vec<(f64, usize)>,
    /// Reusable split-chain buffer (`len = 2 * n_chains * half`) holding, in turn:
    /// bulk normal scores, folded normal scores, lower-tail indicators, and upper-tail indicators.
    scores: Vec<f64>,
    /// Scratch buffer for dropped middle draws when `n_draws` is odd (`len = n_chains`).
    dropped: Vec<f64>,
    /// Scratch sorted buffer of all `n_chains * n_draws` draws when `n_draws` is odd.
    all_sorted: Vec<f64>,
}

/// Internal zero-allocation view over equal-length chains (either `&[&[f64]]` or a contiguous
/// `[n_chains, n_draws]` slice).
trait ChainView {
    fn n_chains(&self) -> usize;
    fn chain(&self, index: usize) -> &[f64];
}

impl ChainView for &[&[f64]] {
    fn n_chains(&self) -> usize {
        self.len()
    }

    fn chain(&self, index: usize) -> &[f64] {
        self[index]
    }
}

struct ContiguousChains<'a> {
    draws: &'a [f64],
    n_chains: usize,
    n_draws: usize,
}

impl ChainView for ContiguousChains<'_> {
    fn n_chains(&self) -> usize {
        self.n_chains
    }

    fn chain(&self, index: usize) -> &[f64] {
        let start = index * self.n_draws;
        &self.draws[start..start + self.n_draws]
    }
}

impl DiagnosticWorkspace {
    /// Pre-allocate scratch buffers and build the radix-2 FFT plan once for `n_chains` chains of
    /// `n_draws` draws each.
    ///
    /// Subsequent calls to [`compute`](Self::compute) or
    /// [`compute_contiguous`](Self::compute_contiguous) with matching (or smaller) dimensions
    /// perform zero heap allocations and zero FFT rebuilds.
    #[must_use]
    pub fn new(n_chains: usize, n_draws: usize) -> Self {
        let mut ws = Self::default();
        ws.prepare(n_chains, n_draws);
        ws
    }

    /// Ensure all scratch buffers and the cached FFT plan are sized for `(n_chains, n_draws)`.
    pub fn prepare(&mut self, n_chains: usize, n_draws: usize) {
        if n_chains == 0 || n_draws < 4 {
            return;
        }
        let half = n_draws / 2;
        let m = 2 * n_chains;
        let split_len = m * half;

        self.ess.prepare(m, half);
        self.ensure_blom_scores(split_len);

        self.sorted.clear();
        if self.sorted.capacity() < split_len {
            self.sorted.reserve(split_len);
        }
        self.scores.clear();
        if self.scores.capacity() < split_len {
            self.scores.reserve(split_len);
        }
        if !n_draws.is_multiple_of(2) {
            let total = n_chains * n_draws;
            self.dropped.clear();
            if self.dropped.capacity() < n_chains {
                self.dropped.reserve(n_chains);
            }
            self.all_sorted.clear();
            if self.all_sorted.capacity() < total {
                self.all_sorted.reserve(total);
            }
        }
    }

    /// Length of the currently cached radix-2 FFT plan (`0` if not yet initialized).
    #[must_use]
    pub fn fft_len(&self) -> usize {
        self.ess.fft_len()
    }

    /// Compute fused `(rhat, ess_bulk, ess_tail, mcse)` for one parameter given per-chain slices,
    /// reusing this workspace's scratch buffers and cached FFT plan.
    #[must_use]
    pub fn compute(&mut self, chains: &[&[f64]]) -> ParamDiagnostics {
        self.compute_view(&chains)
    }

    /// Compute fused `(rhat, ess_bulk, ess_tail, mcse)` for one parameter stored contiguously as
    /// `n_chains` back-to-back chains of length `n_draws` (`draws[c * n_draws..(c + 1) * n_draws]`).
    ///
    /// Avoids allocating an intermediate `Vec<&[f64]>` in column-major archive packers.
    #[must_use]
    pub fn compute_contiguous(
        &mut self,
        draws: &[f64],
        n_chains: usize,
        n_draws: usize,
    ) -> ParamDiagnostics {
        if n_chains == 0 || n_draws < 4 || draws.len() != n_chains.saturating_mul(n_draws) {
            return ParamDiagnostics::invalid(RhatStatus::InsufficientDraws);
        }
        let view = ContiguousChains {
            draws,
            n_chains,
            n_draws,
        };
        self.compute_view(&view)
    }

    /// Compute rank-normalized split-`Rhat` and bulk ESS for one parameter stored contiguously as
    /// `n_chains` back-to-back chains of length `n_draws`, skipping the two tail-ESS FFT passes
    /// and MCSE computation while preserving bit-exact parity with
    /// [`rank_split_rhat_and_bulk_ess`](crate::rhat::rank_split_rhat_and_bulk_ess).
    #[must_use]
    pub fn compute_rhat_and_bulk_ess_contiguous(
        &mut self,
        draws: &[f64],
        n_chains: usize,
        n_draws: usize,
    ) -> (RhatResult, f64) {
        if n_chains == 0 || n_draws < 4 || draws.len() != n_chains.saturating_mul(n_draws) {
            return (undefined(RhatStatus::InsufficientDraws), 0.0);
        }
        let view = ContiguousChains {
            draws,
            n_chains,
            n_draws,
        };
        self.compute_rhat_and_bulk_ess_view(&view)
    }

    /// Compute uncapped rank-normalized split-`Rhat` only for one parameter stored contiguously,
    /// skipping all FFT passes while preserving bit-exact parity with
    /// [`rank_split_rhat`](crate::rhat::rank_split_rhat).
    #[must_use]
    pub fn compute_rhat_contiguous(
        &mut self,
        draws: &[f64],
        n_chains: usize,
        n_draws: usize,
    ) -> RhatResult {
        if n_chains == 0 || n_draws < 4 || draws.len() != n_chains.saturating_mul(n_draws) {
            return undefined(RhatStatus::InsufficientDraws);
        }
        let view = ContiguousChains {
            draws,
            n_chains,
            n_draws,
        };
        self.compute_rhat_view(&view)
    }

    fn compute_rhat_view<C: ChainView>(&mut self, chains: &C) -> RhatResult {
        let len = match validate_chains(chains) {
            Ok(len) => len,
            Err(status) => return undefined(status),
        };
        let n_chains = chains.n_chains();
        let half = len / 2;
        let m = 2 * n_chains;
        let n = half;

        self.sort_split_draws(chains, half, len);
        self.fill_bulk_scores();
        let rhat_bulk = split_rhat_raw_with_scratch(&self.scores, m, n, &mut self.ess.means);
        let (lo, hi, _, _) = self.median_and_tail_quantiles(chains, half, len);
        self.fill_folded_scores(lo, hi);
        let rhat_folded = split_rhat_raw_with_scratch(&self.scores, m, n, &mut self.ess.means);
        combine_rhat(rhat_bulk, rhat_folded)
    }

    fn compute_rhat_and_bulk_ess_view<C: ChainView>(&mut self, chains: &C) -> (RhatResult, f64) {
        let len = match validate_chains(chains) {
            Ok(len) => len,
            Err(status) => return (undefined(status), 0.0),
        };
        let n_chains = chains.n_chains();
        let half = len / 2;
        let m = 2 * n_chains;
        let n = half;

        self.sort_split_draws(chains, half, len);
        self.fill_bulk_scores();
        let rhat_bulk = split_rhat_raw_with_scratch(&self.scores, m, n, &mut self.ess.means);
        let ess_bulk = self.ess.split_chain_ess(&self.scores, m, n);
        let (lo, hi, _, _) = self.median_and_tail_quantiles(chains, half, len);
        self.fill_folded_scores(lo, hi);
        let rhat_folded = split_rhat_raw_with_scratch(&self.scores, m, n, &mut self.ess.means);
        (combine_rhat(rhat_bulk, rhat_folded), ess_bulk)
    }

    fn compute_view<C: ChainView>(&mut self, chains: &C) -> ParamDiagnostics {
        let len = match validate_chains(chains) {
            Ok(len) => len,
            Err(status) => return ParamDiagnostics::invalid(status),
        };
        let n_chains = chains.n_chains();
        let half = len / 2;
        let m = 2 * n_chains;
        let n = half;

        // 1. Single sort of split draws + bulk Blom normal scores.
        self.sort_split_draws(chains, half, len);
        self.fill_bulk_scores();

        // 2. Bulk split-Rhat and bulk ESS from `self.scores`.
        let rhat_bulk = split_rhat_raw_with_scratch(&self.scores, m, n, &mut self.ess.means);
        let ess_bulk = self.ess.split_chain_ess(&self.scores, m, n);

        // 3. Median pair `(lo, hi)` and tail quantiles `(q05, q95)` from the already-sorted draws.
        let (lo, hi, q05, q95) = self.median_and_tail_quantiles(chains, half, len);

        // 4. Folded Blom normal scores via O(N) two-pointer merge on `self.sorted` (no 2nd sort).
        self.fill_folded_scores(lo, hi);
        let rhat_folded = split_rhat_raw_with_scratch(&self.scores, m, n, &mut self.ess.means);
        let rhat = combine_rhat(rhat_bulk, rhat_folded);

        // 5. Tail ESS reusing `self.scores` and the cached FFT plan.
        //    Upper tail uses `x >= q95` for tie symmetry (stan-dev/posterior#471).
        let ess_tail = if n >= 3 {
            fill_split_indicator(&mut self.scores, chains, half, len, |x| x <= q05);
            let ess_lo = self.ess.split_chain_ess(&self.scores, m, n);
            fill_split_indicator(&mut self.scores, chains, half, len, |x| x >= q95);
            let ess_hi = self.ess.split_chain_ess(&self.scores, m, n);
            ess_lo.min(ess_hi)
        } else {
            0.0
        };

        // 6. Pooled sample SD and MCSE = sd / sqrt(ess_bulk).
        let mcse = compute_mcse(chains, len, ess_bulk);

        ParamDiagnostics {
            rhat,
            ess_bulk,
            ess_tail,
            mcse,
        }
    }

    fn sort_split_draws<C: ChainView>(&mut self, chains: &C, half: usize, len: usize) {
        let split_len = 2 * chains.n_chains() * half;
        self.sorted.clear();
        if self.sorted.capacity() < split_len {
            self.sorted.reserve(split_len);
        }
        let mut idx = 0_usize;
        for c in 0..chains.n_chains() {
            let ch = chains.chain(c);
            for &x in &ch[..half] {
                self.sorted.push((x, idx));
                idx += 1;
            }
            for &x in &ch[len - half..] {
                self.sorted.push((x, idx));
                idx += 1;
            }
        }
        debug_assert_eq!(self.sorted.len(), split_len);
        self.sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    }

    #[allow(clippy::cast_precision_loss)]
    fn ensure_blom_scores(&mut self, split_len: usize) {
        if self.blom_scores.len() == split_len {
            return;
        }
        let denom = (split_len as f64) + 0.25;
        self.blom_scores.clear();
        if self.blom_scores.capacity() < split_len {
            self.blom_scores.reserve(split_len);
        }
        for i in 0..split_len {
            let avg_rank = i as f64 + 1.0;
            self.blom_scores
                .push(normal_quantile((avg_rank - 0.375) / denom));
        }
    }

    #[allow(clippy::cast_precision_loss, clippy::float_cmp)]
    fn fill_bulk_scores(&mut self) {
        let split_len = self.sorted.len();
        self.ensure_blom_scores(split_len);
        self.scores.resize(split_len, 0.0);
        let denom = (split_len as f64) + 0.25;
        let mut rank_start = 0_usize;
        for tied in self.sorted.chunk_by(|a, b| a.0 == b.0) {
            if tied.len() == 1 {
                self.scores[tied[0].1] = self.blom_scores[rank_start];
            } else {
                let avg_rank = rank_start as f64 + 0.5 * (tied.len() + 1) as f64;
                let z = normal_quantile((avg_rank - 0.375) / denom);
                for &(_, pos) in tied {
                    self.scores[pos] = z;
                }
            }
            rank_start += tied.len();
        }
    }

    /// Derive `(lo, hi, q05, q95)` directly from `self.sorted` when `len` is even, or by
    /// merging the `n_chains` dropped middle draws in linear time when `len` is odd.
    fn median_and_tail_quantiles<C: ChainView>(
        &mut self,
        chains: &C,
        half: usize,
        len: usize,
    ) -> (f64, f64, f64, f64) {
        let split_len = self.sorted.len();
        if len.is_multiple_of(2) {
            return (
                self.sorted[(split_len - 1) / 2].0,
                self.sorted[split_len / 2].0,
                quantile_sorted_pairs(&self.sorted, 0.05),
                quantile_sorted_pairs(&self.sorted, 0.95),
            );
        }

        let n_chains = chains.n_chains();
        self.dropped.clear();
        if self.dropped.capacity() < n_chains {
            self.dropped.reserve(n_chains);
        }
        for c in 0..n_chains {
            self.dropped.push(chains.chain(c)[half]);
        }
        self.dropped.sort_unstable_by(f64::total_cmp);

        let total = split_len + n_chains;
        self.all_sorted.clear();
        if self.all_sorted.capacity() < total {
            self.all_sorted.reserve(total);
        }
        let mut a = 0_usize;
        let mut b = 0_usize;
        while a < split_len && b < n_chains {
            let va = self.sorted[a].0;
            let vb = self.dropped[b];
            if va.total_cmp(&vb).is_le() {
                self.all_sorted.push(va);
                a += 1;
            } else {
                self.all_sorted.push(vb);
                b += 1;
            }
        }
        for &(va, _) in &self.sorted[a..] {
            self.all_sorted.push(va);
        }
        self.all_sorted.extend_from_slice(&self.dropped[b..]);
        debug_assert_eq!(self.all_sorted.len(), total);

        (
            self.all_sorted[(total - 1) / 2],
            self.all_sorted[total / 2],
            quantile_sorted(&self.all_sorted, 0.05),
            quantile_sorted(&self.all_sorted, 0.95),
        )
    }

    /// Compute folded Blom normal scores in `O(N)` via a two-pointer merge on `self.sorted`.
    ///
    /// `signed_folded(x) = (x/4 - lo/4) + (x/4 - hi/4)` is monotonically non-decreasing in finite
    /// IEEE-754 arithmetic without overflow on `±f64::MAX`, so its absolute value is monotonically
    /// non-decreasing outward from `pivot` in both directions.
    #[allow(clippy::cast_precision_loss, clippy::float_cmp)]
    fn fill_folded_scores(&mut self, lo: f64, hi: f64) {
        let split_len = self.sorted.len();
        let denom = (split_len as f64) + 0.25;
        let lo_q = lo * 0.25;
        let hi_q = hi * 0.25;
        let signed_folded = |x: f64| -> f64 {
            let x_q = x * 0.25;
            (x_q - lo_q) + (x_q - hi_q)
        };
        let pivot = self
            .sorted
            .partition_point(|&(x, _)| signed_folded(x) < 0.0);

        let mut left = pivot;
        let mut right = pivot;
        let mut emitted = 0_usize;
        while left > 0 || right < split_len {
            let next_val = match (left > 0, right < split_len) {
                (true, true) => {
                    let lv = signed_folded(self.sorted[left - 1].0).abs();
                    let rv = signed_folded(self.sorted[right].0).abs();
                    lv.min(rv)
                }
                (true, false) => signed_folded(self.sorted[left - 1].0).abs(),
                (false, true) => signed_folded(self.sorted[right].0).abs(),
                (false, false) => unreachable!(),
            };

            let mut l_end = left;
            while l_end > 0 && signed_folded(self.sorted[l_end - 1].0).abs() == next_val {
                l_end -= 1;
            }
            let mut r_end = right;
            while r_end < split_len && signed_folded(self.sorted[r_end].0).abs() == next_val {
                r_end += 1;
            }

            let count = (left - l_end) + (r_end - right);
            let z = if count == 1 {
                self.blom_scores[emitted]
            } else {
                let avg_rank = emitted as f64 + 0.5 * (count + 1) as f64;
                normal_quantile((avg_rank - 0.375) / denom)
            };
            for &(_, pos) in &self.sorted[l_end..left] {
                self.scores[pos] = z;
            }
            for &(_, pos) in &self.sorted[right..r_end] {
                self.scores[pos] = z;
            }

            left = l_end;
            right = r_end;
            emitted += count;
        }
        debug_assert_eq!(emitted, split_len);
    }
}

#[allow(clippy::float_cmp)]
fn validate_chains<C: ChainView>(chains: &C) -> Result<usize, RhatStatus> {
    let n_chains = chains.n_chains();
    let len = if n_chains > 0 {
        chains.chain(0).len()
    } else {
        0
    };
    if len < 4 {
        return Err(RhatStatus::InsufficientDraws);
    }
    for c in 0..n_chains {
        let ch = chains.chain(c);
        if ch.len() != len || ch.iter().any(|x| !x.is_finite()) {
            return Err(RhatStatus::InsufficientDraws);
        }
    }
    // Exact constancy check (no epsilon) to preserve scale invariance down to `1e-300`.
    if (0..n_chains).all(|c| is_exact_constant(chains.chain(c))) {
        let first = chains.chain(0)[0];
        return Err(if (1..n_chains).all(|c| chains.chain(c)[0] == first) {
            RhatStatus::UndefinedIdenticalConstants
        } else {
            RhatStatus::DivergentConstantChains
        });
    }
    Ok(len)
}

fn combine_rhat(rhat_bulk: f64, rhat_folded: f64) -> RhatResult {
    let value = if rhat_bulk.is_infinite() || rhat_folded.is_infinite() {
        f64::INFINITY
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

#[allow(clippy::cast_precision_loss)]
fn compute_mcse<C: ChainView>(chains: &C, len: usize, ess_bulk: f64) -> f64 {
    if !(ess_bulk > 0.0 && ess_bulk.is_finite()) {
        return f64::NAN;
    }
    let n_chains = chains.n_chains();
    let total_draws = n_chains * len;
    let total_n = total_draws as f64;
    let mut sum = 0.0;
    for c in 0..n_chains {
        for &x in chains.chain(c) {
            sum += x;
        }
    }
    let mean = sum / total_n;
    let var = if total_draws > 1 {
        let mut sum_sq = 0.0;
        for c in 0..n_chains {
            for &x in chains.chain(c) {
                sum_sq += (x - mean) * (x - mean);
            }
        }
        sum_sq / (total_n - 1.0)
    } else {
        0.0
    };
    var.sqrt() / ess_bulk.sqrt()
}

fn fill_split_indicator<C: ChainView>(
    out: &mut [f64],
    chains: &C,
    half: usize,
    len: usize,
    inside: impl Fn(f64) -> bool,
) {
    let mut dst = 0_usize;
    for c in 0..chains.n_chains() {
        let ch = chains.chain(c);
        for &x in &ch[..half] {
            out[dst] = f64::from(u8::from(inside(x)));
            dst += 1;
        }
        for &x in &ch[len - half..] {
            out[dst] = f64::from(u8::from(inside(x)));
            dst += 1;
        }
    }
    debug_assert_eq!(dst, out.len());
}

/// Type-7 quantile on ascending `(value, index)` pairs, matching
/// [`numenomics_core::stats::quantile_sorted`] bit-for-bit.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]
fn quantile_sorted_pairs(sorted: &[(f64, usize)], p: f64) -> f64 {
    let Some(last) = sorted.len().checked_sub(1) else {
        return f64::NAN;
    };
    if p.is_nan() {
        return f64::NAN;
    }
    let position = p.clamp(0.0, 1.0) * last as f64;
    let below = (position as usize).min(last);
    let weight = position - below as f64;
    if weight == 0.0 || sorted[below].0 == sorted[below + 1].0 {
        return sorted[below].0;
    }
    sorted[below].0 * (1.0 - weight) + sorted[below + 1].0 * weight
}
