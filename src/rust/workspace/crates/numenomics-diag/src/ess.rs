//! Bulk and tail effective sample size, as in Stan's `posterior` R package (1.8.1).
//!
//! This is the workspace's only rank-normalized ESS. Constant or invalid chains return `0.0`,
//! never `NaN` or `Inf`. As in `posterior`, ESS is not capped at the number of draws: antithetic
//! chains estimate means better than independent draws do.

use core::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use numenomics_core::stats::quantile_sorted;

use crate::split::{SplitDraws, split_into};

/// Bulk and Tail effective sample sizes for a single parameter.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EssResult {
    /// Rank-normalized bulk ESS.
    pub ess_bulk: f64,
    /// Minimum of 5% and 95% quantile indicator ESS.
    pub ess_tail: f64,
}

/// Radix-2 FFT of one fixed power-of-two length, with its tables computed once.
#[derive(Clone, Debug, Default)]
pub(crate) struct Fft {
    bit_rev: Vec<usize>,
    /// Forward twiddles of every stage in turn: stage `len` takes `len / 2` entries.
    twiddles: Vec<(f64, f64)>,
}

impl Fft {
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn new(len: usize) -> Self {
        debug_assert!(len.is_power_of_two());
        let mut bit_rev = vec![0; len];
        for i in 1..len {
            bit_rev[i] = (bit_rev[i >> 1] >> 1) | if i & 1 == 1 { len >> 1 } else { 0 };
        }
        let mut twiddles = Vec::with_capacity(len);
        let mut stage = 2;
        while stage <= len {
            let step = -TAU / stage as f64;
            twiddles.extend((0..stage / 2).map(|k| {
                let (sin, cos) = (step * k as f64).sin_cos();
                (cos, sin)
            }));
            stage *= 2;
        }
        Self { bit_rev, twiddles }
    }

    pub(crate) fn len(&self) -> usize {
        self.bit_rev.len()
    }

    /// In-place forward transform.
    pub(crate) fn forward(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.bit_rev.len();
        for (i, &j) in self.bit_rev.iter().enumerate() {
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut twiddles = self.twiddles.as_slice();
        let mut half = 1;
        while half < n {
            let (stage, rest) = twiddles.split_at(half);
            twiddles = rest;
            for (re, im) in re
                .chunks_exact_mut(2 * half)
                .zip(im.chunks_exact_mut(2 * half))
            {
                let (re_lo, re_hi) = re.split_at_mut(half);
                let (im_lo, im_hi) = im.split_at_mut(half);
                for (k, &(w_re, w_im)) in stage.iter().enumerate() {
                    let t_re = re_hi[k] * w_re - im_hi[k] * w_im;
                    let t_im = re_hi[k] * w_im + im_hi[k] * w_re;
                    re_hi[k] = re_lo[k] - t_re;
                    im_hi[k] = im_lo[k] - t_im;
                    re_lo[k] += t_re;
                    im_lo[k] += t_im;
                }
            }
            half *= 2;
        }
    }
}

/// Reusable FFT plan and scratch buffers for zero-allocation split-chain ESS evaluation.
#[derive(Clone, Debug, Default)]
pub(crate) struct EssScratch {
    fft: Fft,
    power: Vec<f64>,
    re: Vec<f64>,
    im: Vec<f64>,
    pub(crate) means: Vec<f64>,
}

impl EssScratch {
    /// Ensure the cached FFT plan and scratch buffers cover `m` split chains of length `n`.
    pub(crate) fn prepare(&mut self, m: usize, n: usize) {
        self.means.clear();
        if self.means.capacity() < m {
            self.means.reserve(m);
        }
        if n >= 3 {
            let fft_len = (2 * n).next_power_of_two();
            if self.fft.len() != fft_len {
                self.fft = Fft::new(fft_len);
            }
            if self.power.len() != fft_len {
                self.power.resize(fft_len, 0.0);
            }
            if self.re.len() != fft_len {
                self.re.resize(fft_len, 0.0);
            }
            if self.im.len() != fft_len {
                self.im.resize(fft_len, 0.0);
            }
        }
    }

    pub(crate) fn fft_len(&self) -> usize {
        self.fft.len()
    }

    /// ESS of `m` chains of length `n`, already split and stored one after the other in `flat`,
    /// reusing the cached FFT plan and scratch buffers.
    ///
    /// Geyer's initial monotone positive sequence with the estimator details of `posterior`.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn split_chain_ess(&mut self, flat: &[f64], m: usize, n: usize) -> f64 {
        debug_assert_eq!(flat.len(), m * n);
        if m == 0 || n < 3 {
            return 0.0;
        }
        let (m_f, n_f) = (m as f64, n as f64);
        let fft_len = (2 * n).next_power_of_two();
        if self.fft.len() != fft_len
            || self.power.len() != fft_len
            || self.re.len() != fft_len
            || self.im.len() != fft_len
            || self.means.capacity() < m
        {
            self.prepare(m, n);
        }
        let len = self.fft.len();
        self.power.fill(0.0);
        self.means.clear();
        // Two real chains share a transform: the autocovariances of `x + iy` have the sum of the
        // autocovariances of `x` and `y` as their real part, and only that sum is needed.
        for pair in flat.chunks(2 * n) {
            self.re.fill(0.0);
            self.im.fill(0.0);
            for (chain, dst) in pair.chunks_exact(n).zip([&mut self.re, &mut self.im]) {
                let mean = chain.iter().sum::<f64>() / n_f;
                self.means.push(mean);
                for (d, &x) in dst.iter_mut().zip(chain) {
                    *d = x - mean;
                }
            }
            self.fft.forward(&mut self.re, &mut self.im);
            for ((p, r), i) in self.power.iter_mut().zip(&self.re).zip(&self.im) {
                *p += r * r + i * i;
            }
        }
        // Only the real part of the inverse is needed, and a forward transform gives its conjugate.
        self.im.fill(0.0);
        self.fft.forward(&mut self.power, &mut self.im);
        let scale = 1.0 / (len as f64 * m_f * n_f);
        let acov = |t: usize| self.power[t] * scale;

        let within = acov(0) * n_f / (n_f - 1.0);
        let grand_mean = self.means.iter().sum::<f64>() / m_f;
        let between = if m > 1 {
            self.means
                .iter()
                .map(|x| (x - grand_mean).powi(2))
                .sum::<f64>()
                / (m_f - 1.0)
        } else {
            0.0
        };
        let var_plus = acov(0) + between;
        if !(var_plus > 0.0 && var_plus.is_finite() && within > 0.0) {
            return 0.0;
        }
        let rho = |t: usize| {
            if t == 0 {
                1.0
            } else {
                1.0 - (within - acov(t)) / var_plus
            }
        };

        // Keep pairs of lags while their sum is positive, and make those sums non-increasing. The
        // last few lags are too noisy to use.
        let usable = ((n - 3) / 2).max(1);
        let (mut sum, mut smallest, mut kept) = (0.0, f64::INFINITY, 0);
        while kept < usable {
            let pair = rho(2 * kept) + rho(2 * kept + 1);
            if pair <= 0.0 {
                break;
            }
            smallest = pair.min(smallest);
            sum += smallest;
            kept += 1;
        }
        // The even lag after the cut lowers the variance for antithetic chains.
        let extra = if 2 * kept < n {
            rho(2 * kept).max(0.0)
        } else {
            0.0
        };
        let total = m_f * n_f;
        let tau = (-1.0 + 2.0 * sum + extra).max(1.0 / total.log10());
        total / tau
    }
}

/// ESS of `m` chains of length `n`, already split and stored one after the other in `flat`.
///
/// Geyer's initial monotone positive sequence with the estimator details of `posterior`.
pub(crate) fn split_chain_ess(flat: &[f64], m: usize, n: usize) -> f64 {
    let mut scratch = EssScratch::default();
    scratch.split_chain_ess(flat, m, n)
}

/// Rank-normalized bulk ESS. Cheaper than [`bulk_tail_ess`] when the tail ESS is not needed.
///
/// Returns `0.0` on constant or invalid chains.
#[must_use]
pub fn bulk_ess(chains: &[&[f64]]) -> f64 {
    SplitDraws::new(chains).map_or(0.0, |split| split.bulk_ess())
}

/// Compute Bulk ESS and Tail ESS across `chains`.
///
/// Returns `EssResult { ess_bulk: 0.0, ess_tail: 0.0 }` cleanly on constant or invalid chains.
#[must_use]
pub fn bulk_tail_ess(chains: &[&[f64]]) -> EssResult {
    let Ok(split) = SplitDraws::new(chains) else {
        return EssResult {
            ess_bulk: 0.0,
            ess_tail: 0.0,
        };
    };
    let mut sorted = chains.concat();
    sorted.sort_unstable_by(f64::total_cmp);
    let (q05, q95) = (
        quantile_sorted(&sorted, 0.05),
        quantile_sorted(&sorted, 0.95),
    );
    let mut indicator = Vec::new();
    let mut tail = |inside: &dyn Fn(f64) -> bool| {
        split_into(&mut indicator, chains, |x| f64::from(u8::from(inside(x))));
        split_chain_ess(&indicator, split.m, split.n)
    };
    // The upper tail is `x >= q95`, not `x <= q95`, so that ties at a quantile count the same way
    // in both tails (stan-dev/posterior#471).
    let ess_tail = tail(&|x| x <= q05).min(tail(&|x| x >= q95));
    EssResult {
        ess_bulk: split.bulk_ess(),
        ess_tail,
    }
}
