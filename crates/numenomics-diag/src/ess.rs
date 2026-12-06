//! Bulk and Tail Effective Sample Size (Vehtari et al. 2021) via pure-Rust
//! `O(N log N)` radix-2 FFT autocorrelation and Geyer's initial positive sequence (IPS).
//!
//! Returns `0.0` cleanly on constant chains (never `NaN` or `Inf`).

use core::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::{is_exact_constant, rank_normalize};

/// Bulk and Tail effective sample sizes for a single parameter.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EssResult {
    /// Rank-normalized bulk ESS.
    pub ess_bulk: f64,
    /// Minimum of 5% and 95% quantile indicator ESS.
    pub ess_tail: f64,
}

/// Iterative in-place radix-2 Cooley-Tukey FFT (`inverse = false` for forward, `true` for inverse).
#[allow(clippy::cast_precision_loss)]
fn fft_radix2(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation.
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let half = len >> 1;
        let angle = sign * TAU / (len as f64);
        let (w_im, w_re) = angle.sin_cos();
        let mut i = 0;
        while i < n {
            let mut cur_re = 1.0;
            let mut cur_im = 0.0;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let t_re = re[i + k + half] * cur_re - im[i + k + half] * cur_im;
                let t_im = re[i + k + half] * cur_im + im[i + k + half] * cur_re;

                re[i + k] = u_re + t_re;
                im[i + k] = u_im + t_im;
                re[i + k + half] = u_re - t_re;
                im[i + k + half] = u_im - t_im;

                let next_re = cur_re * w_re - cur_im * w_im;
                cur_im = cur_re * w_im + cur_im * w_re;
                cur_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for x in re.iter_mut() {
            *x *= inv_n;
        }
        for x in im.iter_mut() {
            *x *= inv_n;
        }
    }
}

/// Reusable FFT and split-chain scratch buffers for [`ess_from_split_chains`].
struct EssScratch {
    re: Vec<f64>,
    im: Vec<f64>,
    means: Vec<f64>,
    vars: Vec<f64>,
    sum_acov: Vec<f64>,
    rho_hat: Vec<f64>,
    p_hat: Vec<f64>,
}

impl EssScratch {
    fn new(m: usize, n: usize) -> Self {
        let fft_len = (2 * n).next_power_of_two();
        Self {
            re: vec![0.0; fft_len],
            im: vec![0.0; fft_len],
            means: Vec::with_capacity(m),
            vars: Vec::with_capacity(m),
            sum_acov: vec![0.0; n],
            rho_hat: Vec::with_capacity(n),
            p_hat: Vec::with_capacity(n / 2),
        }
    }
}

/// Core split-chain Geyer Initial Positive Sequence ESS on flat row-major split chains
/// (`m` chains of length `n`, stored contiguously as `flat[c * n..(c + 1) * n]`).
#[allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]
fn ess_from_split_chains(flat: &[f64], m: usize, n: usize, scratch: &mut EssScratch) -> f64 {
    if m == 0 || n < 2 {
        return 0.0;
    }
    debug_assert_eq!(flat.len(), m * n);
    let m_f = m as f64;
    let n_f = n as f64;
    let fft_len = scratch.re.len();

    scratch.means.clear();
    scratch.vars.clear();
    scratch.sum_acov.fill(0.0);

    for ch in flat.chunks_exact(n) {
        let mean = ch.iter().sum::<f64>() / n_f;
        for (dst, &x) in scratch.re[..n].iter_mut().zip(ch.iter()) {
            *dst = x - mean;
        }
        scratch.re[n..fft_len].fill(0.0);
        scratch.im[..fft_len].fill(0.0);

        fft_radix2(&mut scratch.re, &mut scratch.im, false);
        for i in 0..fft_len {
            scratch.re[i] = scratch.re[i] * scratch.re[i] + scratch.im[i] * scratch.im[i];
            scratch.im[i] = 0.0;
        }
        fft_radix2(&mut scratch.re, &mut scratch.im, true);

        // Unbiased lag-0 variance scaling matches Vehtari et al. (2021) / Stan convention:
        // acov[t] = (1 / n) * sum_{i=0}^{n-1-t} (x_i - mu)(x_{i+t} - mu),
        // with chain variance s_m^2 = (n / (n - 1)) * acov[0].
        let acov0 = scratch.re[0] / n_f;
        let var = acov0 * (n_f / (n_f - 1.0));
        scratch.means.push(mean);
        scratch.vars.push(var);
        for t in 1..n {
            scratch.sum_acov[t] += scratch.re[t] / n_f;
        }
    }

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

    // Combined autocorrelation rho_hat[t] = 1 - (W - mean_m(acov_m[t])) / var_plus.
    scratch.rho_hat.clear();
    scratch.rho_hat.push(1.0);
    for t in 1..n {
        let mean_acov_t = scratch.sum_acov[t] / m_f;
        let rho_t = 1.0 - (w - mean_acov_t) / var_plus;
        scratch.rho_hat.push(rho_t);
    }

    // Geyer's Initial Positive Sequence (IPS) + monotone sequence.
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

    // Enforce monotone decreasing pairs (Geyer IMS).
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

/// Compute quantile `q in [0, 1]` via linear interpolation on already-sorted values.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Compute Bulk ESS and Tail ESS across `chains`.
///
/// Returns `EssResult { ess_bulk: 0.0, ess_tail: 0.0 }` cleanly on constant or invalid chains.
#[must_use]
pub fn bulk_tail_ess(chains: &[&[f64]]) -> EssResult {
    if chains.is_empty() || chains[0].len() < 4 || chains.iter().any(|c| c.len() != chains[0].len())
    {
        return EssResult {
            ess_bulk: 0.0,
            ess_tail: 0.0,
        };
    }
    if chains.iter().any(|c| c.iter().any(|x| !x.is_finite())) {
        return EssResult {
            ess_bulk: 0.0,
            ess_tail: 0.0,
        };
    }

    // Exact constancy check across all chains -> return 0.0 cleanly.
    if chains.iter().all(|c| is_exact_constant(c)) {
        return EssResult {
            ess_bulk: 0.0,
            ess_tail: 0.0,
        };
    }

    let n = chains[0].len();
    let half = n / 2;
    let second_start = n - half;
    let m = chains.len() * 2;

    let mut flat = Vec::with_capacity(m * half);
    for ch in chains {
        flat.extend_from_slice(&ch[..half]);
        flat.extend_from_slice(&ch[second_start..]);
    }

    let mut scratch = EssScratch::new(m, half);

    // Bulk ESS: rank-normalized draws (flat layout, zero Vec<Vec<f64>> copies)
    let z = rank_normalize(&flat);
    let ess_bulk = ess_from_split_chains(&z, m, half, &mut scratch);

    // Tail ESS: sort once for both q05 and q95, reusing a single flat indicator buffer.
    let mut sorted = flat.clone();
    sorted.sort_by(f64::total_cmp);
    let q05 = quantile_sorted(&sorted, 0.05);
    let q95 = quantile_sorted(&sorted, 0.95);

    let mut indicator = sorted;
    for (dst, &x) in indicator.iter_mut().zip(flat.iter()) {
        *dst = if x <= q05 { 1.0 } else { 0.0 };
    }
    let ess_q05 = ess_from_split_chains(&indicator, m, half, &mut scratch);

    for (dst, &x) in indicator.iter_mut().zip(flat.iter()) {
        *dst = if x <= q95 { 1.0 } else { 0.0 };
    }
    let ess_q95 = ess_from_split_chains(&indicator, m, half, &mut scratch);
    let ess_tail = ess_q05.min(ess_q95);

    EssResult { ess_bulk, ess_tail }
}
