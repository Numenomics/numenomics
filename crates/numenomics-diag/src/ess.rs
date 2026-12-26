//! Bulk and tail effective sample size, as in Stan's `posterior` R package (1.8.1).
//!
//! This is the workspace's only rank-normalized ESS. Constant or invalid chains return `0.0`,
//! never `NaN` or `Inf`. As in `posterior`, ESS is not capped at the number of draws: antithetic
//! chains estimate means better than independent draws do.

use core::f64::consts::TAU;

use serde::{Deserialize, Serialize};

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
struct Fft {
    bit_rev: Vec<usize>,
    /// Forward twiddles of every stage in turn: stage `len` takes `len / 2` entries.
    twiddles: Vec<(f64, f64)>,
}

impl Fft {
    #[allow(clippy::cast_precision_loss)]
    fn new(len: usize) -> Self {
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

    /// In-place forward transform.
    fn forward(&self, re: &mut [f64], im: &mut [f64]) {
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

/// ESS of `m` chains of length `n`, already split and stored one after the other in `flat`.
///
/// Geyer's initial monotone positive sequence with the estimator details of `posterior`.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn split_chain_ess(flat: &[f64], m: usize, n: usize) -> f64 {
    debug_assert_eq!(flat.len(), m * n);
    if m == 0 || n < 3 {
        return 0.0;
    }
    let (m_f, n_f) = (m as f64, n as f64);
    let fft = Fft::new((2 * n).next_power_of_two());
    let len = fft.bit_rev.len();
    let mut power = vec![0.0; len];
    let mut means = Vec::with_capacity(m);
    let (mut re, mut im) = (vec![0.0; len], vec![0.0; len]);
    // Two real chains share a transform: the autocovariances of `x + iy` have the sum of the
    // autocovariances of `x` and `y` as their real part, and only that sum is needed.
    for pair in flat.chunks(2 * n) {
        re.fill(0.0);
        im.fill(0.0);
        for (chain, dst) in pair.chunks_exact(n).zip([&mut re, &mut im]) {
            let mean = chain.iter().sum::<f64>() / n_f;
            means.push(mean);
            for (d, &x) in dst.iter_mut().zip(chain) {
                *d = x - mean;
            }
        }
        fft.forward(&mut re, &mut im);
        for ((p, r), i) in power.iter_mut().zip(&re).zip(&im) {
            *p += r * r + i * i;
        }
    }
    // Only the real part of the inverse is needed, and a forward transform gives its conjugate.
    im.fill(0.0);
    fft.forward(&mut power, &mut im);
    let scale = 1.0 / (len as f64 * m_f * n_f);
    let acov = |t: usize| power[t] * scale;

    let within = acov(0) * n_f / (n_f - 1.0);
    let grand_mean = means.iter().sum::<f64>() / m_f;
    let between = if m > 1 {
        means.iter().map(|x| (x - grand_mean).powi(2)).sum::<f64>() / (m_f - 1.0)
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

/// Quantile `q` in `[0, 1]` of sorted values, by linear interpolation (R's type 7).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let pos = q * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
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
