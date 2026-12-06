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

/// Compute autocovariance sequence `acov[0..n]` of a centered chain using `O(N log N)` FFT.
#[allow(clippy::cast_precision_loss)]
fn autocovariance_fft(chain: &[f64]) -> Vec<f64> {
    let n = chain.len();
    let n_f = n as f64;
    let mean = chain.iter().sum::<f64>() / n_f;
    let fft_len = (2 * n).next_power_of_two();

    let mut re = vec![0.0; fft_len];
    let mut im = vec![0.0; fft_len];
    for (i, &x) in chain.iter().enumerate() {
        re[i] = x - mean;
    }

    fft_radix2(&mut re, &mut im, false);
    for i in 0..fft_len {
        re[i] = re[i] * re[i] + im[i] * im[i];
        im[i] = 0.0;
    }
    fft_radix2(&mut re, &mut im, true);

    // Unbiased lag-0 variance scaling matches Vehtari et al. (2021) / Stan convention:
    // acov[t] = (1 / n) * sum_{i=0}^{n-1-t} (x_i - mu)(x_{i+t} - mu),
    // with chain variance s_m^2 = (n / (n - 1)) * acov[0].
    re.truncate(n);
    for x in &mut re {
        *x /= n_f;
    }
    re
}

/// Core split-chain Geyer Initial Positive Sequence ESS on equal-length chains.
#[allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]
fn ess_from_split_chains(split: &[Vec<f64>]) -> f64 {
    let m = split.len();
    let n = split[0].len();
    if m == 0 || n < 2 {
        return 0.0;
    }
    let m_f = m as f64;
    let n_f = n as f64;

    let mut means = Vec::with_capacity(m);
    let mut acovs = Vec::with_capacity(m);
    let mut vars = Vec::with_capacity(m);

    for ch in split {
        let mean = ch.iter().sum::<f64>() / n_f;
        let acov = autocovariance_fft(ch);
        let var = acov[0] * (n_f / (n_f - 1.0));
        means.push(mean);
        vars.push(var);
        acovs.push(acov);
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

    // Combined autocorrelation rho_hat[t] = 1 - (W - mean_m(acov_m[t])) / var_plus.
    let mut rho_hat = Vec::with_capacity(n);
    rho_hat.push(1.0);
    for t in 1..n {
        let mean_acov_t = acovs.iter().map(|a| a[t]).sum::<f64>() / m_f;
        let rho_t = 1.0 - (w - mean_acov_t) / var_plus;
        rho_hat.push(rho_t);
    }

    // Geyer's Initial Positive Sequence (IPS) + monotone sequence.
    let mut p_hat = Vec::new();
    let mut t = 0;
    while t + 1 < n {
        let pair_sum = rho_hat[t] + rho_hat[t + 1];
        if pair_sum <= 0.0 {
            break;
        }
        p_hat.push(pair_sum);
        t += 2;
    }

    if p_hat.is_empty() {
        return m_f * n_f;
    }

    // Enforce monotone decreasing pairs (Geyer IMS).
    for i in 1..p_hat.len() {
        if p_hat[i] > p_hat[i - 1] {
            p_hat[i] = p_hat[i - 1];
        }
    }

    let total_samples = m_f * n_f;
    let tau_hat = (-1.0 + 2.0 * p_hat.iter().sum::<f64>()).max(1.0);
    let ess = (total_samples / tau_hat).min(total_samples);
    if ess.is_finite() && ess > 0.0 {
        ess
    } else {
        0.0
    }
}

/// Compute quantile `q in [0, 1]` via linear interpolation on sorted values.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn quantile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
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

    // Bulk ESS: rank-normalized draws
    let z = rank_normalize(&flat);
    let bulk_split: Vec<Vec<f64>> = (0..m)
        .map(|i| z[i * half..(i + 1) * half].to_vec())
        .collect();
    let ess_bulk = ess_from_split_chains(&bulk_split);

    // Tail ESS: min(ESS(I(x <= q05)), ESS(I(x <= q95)))
    let q05 = quantile(&flat, 0.05);
    let q95 = quantile(&flat, 0.95);

    let ind05: Vec<Vec<f64>> = (0..m)
        .map(|i| {
            flat[i * half..(i + 1) * half]
                .iter()
                .map(|&x| if x <= q05 { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();
    let ind95: Vec<Vec<f64>> = (0..m)
        .map(|i| {
            flat[i * half..(i + 1) * half]
                .iter()
                .map(|&x| if x <= q95 { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();

    let ess_q05 = ess_from_split_chains(&ind05);
    let ess_q95 = ess_from_split_chains(&ind95);
    let ess_tail = ess_q05.min(ess_q95);

    EssResult { ess_bulk, ess_tail }
}
