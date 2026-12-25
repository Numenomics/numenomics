//! Bulk and Tail Effective Sample Size (Vehtari et al. 2021) via pure-Rust
//! `O(N log N)` half-size real-to-complex radix-2 FFT autocorrelation and Geyer's
//! initial positive sequence (IPS).
//!
//! Returns `0.0` cleanly on constant chains (never `NaN` or `Inf`).

use core::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::{DiagWorkspace, sortable_u64_to_f64};

/// Bulk and Tail effective sample sizes for a single parameter.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EssResult {
    /// Rank-normalized bulk ESS.
    pub ess_bulk: f64,
    /// Minimum of 5% and 95% quantile indicator ESS.
    pub ess_tail: f64,
}

/// Precomputed half-size real-to-complex FFT plan for linear autocorrelation of length-`n`
/// real signals (`fft_len = (2 * n).next_power_of_two()`, complex FFT size `half_len = fft_len / 2`).
#[derive(Debug)]
pub(crate) struct RealAutocorrPlan {
    half_len: usize,
    bit_rev: Vec<usize>,
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
    unpack_cos: Vec<f64>,
    unpack_sin: Vec<f64>,
}

impl RealAutocorrPlan {
    /// Build a reusable real autocorrelation plan for real sequences up to length `n`.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn new(n: usize) -> Self {
        let fft_len = (2 * n.max(2)).next_power_of_two();
        let half_len = fft_len >> 1;
        let bits = half_len.trailing_zeros();

        let mut bit_rev = vec![0_usize; half_len];
        for (i, dst) in bit_rev.iter_mut().enumerate() {
            *dst = i.reverse_bits() >> (usize::BITS - bits);
        }

        // Precompute stage twiddles for forward complex FFT of size `half_len`:
        // stage sizes len = 2, 4, ..., half_len; total count = half_len - 1.
        let mut tw_re = Vec::with_capacity(half_len.saturating_sub(1));
        let mut tw_im = Vec::with_capacity(half_len.saturating_sub(1));
        let mut len = 2;
        while len <= half_len {
            let half = len >> 1;
            let step = -TAU / (len as f64);
            for k in 0..half {
                let (s, c) = ((k as f64) * step).sin_cos();
                tw_re.push(c);
                tw_im.push(s);
            }
            len <<= 1;
        }

        // Real-to-complex unpack/pack twiddles cos(2pi k / fft_len), sin(2pi k / fft_len)
        // for k = 0..=half_len/2.
        let half_k = half_len >> 1;
        let mut unpack_cos = Vec::with_capacity(half_k + 1);
        let mut unpack_sin = Vec::with_capacity(half_k + 1);
        let step_u = TAU / (fft_len as f64);
        for k in 0..=half_k {
            let (s, c) = ((k as f64) * step_u).sin_cos();
            unpack_cos.push(c);
            unpack_sin.push(s);
        }

        Self {
            half_len,
            bit_rev,
            tw_re,
            tw_im,
            unpack_cos,
            unpack_sin,
        }
    }

    #[inline]
    pub(crate) fn half_len(&self) -> usize {
        self.half_len
    }

    /// In-place `half_len`-point complex radix-2 FFT using precomputed bit-reversal and twiddles.
    #[allow(clippy::cast_precision_loss)]
    fn fft_complex(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let n = self.half_len;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);

        for (i, &j) in self.bit_rev.iter().enumerate() {
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let mut tw_offset = 0_usize;
        let mut len = 2;
        if inverse {
            while len <= n {
                let half = len >> 1;
                let tw_r = &self.tw_re[tw_offset..tw_offset + half];
                let tw_i = &self.tw_im[tw_offset..tw_offset + half];
                let mut i = 0;
                while i < n {
                    for k in 0..half {
                        let wr = tw_r[k];
                        let wi = -tw_i[k];
                        let idx1 = i + k;
                        let idx2 = idx1 + half;
                        let vr = re[idx2];
                        let vi = im[idx2];
                        let tr = vr * wr - vi * wi;
                        let ti = vr * wi + vi * wr;
                        let ur = re[idx1];
                        let ui = im[idx1];
                        re[idx1] = ur + tr;
                        im[idx1] = ui + ti;
                        re[idx2] = ur - tr;
                        im[idx2] = ui - ti;
                    }
                    i += len;
                }
                tw_offset += half;
                len <<= 1;
            }
            let inv_n = 1.0 / (n as f64);
            for x in re.iter_mut() {
                *x *= inv_n;
            }
            for x in im.iter_mut() {
                *x *= inv_n;
            }
        } else {
            while len <= n {
                let half = len >> 1;
                let tw_r = &self.tw_re[tw_offset..tw_offset + half];
                let tw_i = &self.tw_im[tw_offset..tw_offset + half];
                let mut i = 0;
                while i < n {
                    for k in 0..half {
                        let wr = tw_r[k];
                        let wi = tw_i[k];
                        let idx1 = i + k;
                        let idx2 = idx1 + half;
                        let vr = re[idx2];
                        let vi = im[idx2];
                        let tr = vr * wr - vi * wi;
                        let ti = vr * wi + vi * wr;
                        let ur = re[idx1];
                        let ui = im[idx1];
                        re[idx1] = ur + tr;
                        im[idx1] = ui + ti;
                        re[idx2] = ur - tr;
                        im[idx2] = ui - ti;
                    }
                    i += len;
                }
                tw_offset += half;
                len <<= 1;
            }
        }
    }

    /// Pack a centered real signal `centered[..n]` into `(re, im)`, run one half-size forward FFT,
    /// and add its power spectrum `|X[k]|^2` into `power_acc[0..=half_len]`.
    #[allow(clippy::manual_midpoint)]
    pub(crate) fn accumulate_power(
        &self,
        centered: &[f64],
        re: &mut [f64],
        im: &mut [f64],
        power_acc: &mut [f64],
    ) {
        let k_len = self.half_len;
        let n = centered.len();
        debug_assert!(n <= k_len);
        debug_assert_eq!(power_acc.len(), k_len + 1);

        let pairs = n >> 1;
        for k in 0..pairs {
            re[k] = centered[2 * k];
            im[k] = centered[2 * k + 1];
        }
        let start_zero = if n & 1 == 1 {
            re[pairs] = centered[2 * pairs];
            im[pairs] = 0.0;
            pairs + 1
        } else {
            pairs
        };
        re[start_zero..k_len].fill(0.0);
        im[start_zero..k_len].fill(0.0);

        self.fft_complex(re, im, false);

        // Unpack bins 0 and K = half_len.
        let z0_re = re[0];
        let z0_im = im[0];
        let x0 = z0_re + z0_im;
        let xk = z0_re - z0_im;
        power_acc[0] += x0 * x0;
        power_acc[k_len] += xk * xk;

        // Unpack paired bins k and K - k for k = 1..K/2.
        let half_k = k_len >> 1;
        for k in 1..half_k {
            let mk = k_len - k;
            let a_re = re[k];
            let a_im = im[k];
            let b_re = re[mk];
            let b_im = -im[mk];

            let e_re = 0.5 * (a_re + b_re);
            let e_im = 0.5 * (a_im + b_im);
            let d_re = 0.5 * (a_im - b_im);
            let d_im = 0.5 * (b_re - a_re);

            let c = self.unpack_cos[k];
            let s = self.unpack_sin[k];
            let o_re = d_re * c + d_im * s;
            let o_im = d_im * c - d_re * s;

            let pos_re = e_re + o_re;
            let pos_im = e_im + o_im;
            let mirror_re = e_re - o_re;
            let mirror_im = e_im - o_im;

            power_acc[k] += pos_re * pos_re + pos_im * pos_im;
            power_acc[mk] += mirror_re * mirror_re + mirror_im * mirror_im;
        }

        // Nyquist/quarter bin K/2.
        let rh = re[half_k];
        let ih = im[half_k];
        power_acc[half_k] += rh * rh + ih * ih;
    }

    /// Invert an even-symmetric real power spectrum `power[0..=half_len]` into the first
    /// `out_acov.len()` unnormalized autocovariance lags using one half-size inverse FFT.
    #[allow(clippy::manual_midpoint)]
    pub(crate) fn inverse_power(
        &self,
        power: &[f64],
        re: &mut [f64],
        im: &mut [f64],
        out_acov: &mut [f64],
    ) {
        let k_len = self.half_len;
        debug_assert_eq!(power.len(), k_len + 1);
        debug_assert!(out_acov.len() <= 2 * k_len);

        re[0] = 0.5 * (power[0] + power[k_len]);
        im[0] = 0.5 * (power[0] - power[k_len]);

        let half_k = k_len >> 1;
        for k in 1..half_k {
            let mk = k_len - k;
            let pk = power[k];
            let pmk = power[mk];
            let e = 0.5 * (pk + pmk);
            let d = 0.5 * (pk - pmk);
            let c = self.unpack_cos[k];
            let s = self.unpack_sin[k];
            let sd = s * d;
            let cd = c * d;
            re[k] = e - sd;
            im[k] = cd;
            re[mk] = e + sd;
            im[mk] = cd;
        }

        re[half_k] = power[half_k];
        im[half_k] = 0.0;

        self.fft_complex(re, im, true);

        let out_len = out_acov.len();
        let pairs = out_len >> 1;
        for k in 0..pairs {
            out_acov[2 * k] = re[k];
            out_acov[2 * k + 1] = im[k];
        }
        if out_len & 1 == 1 {
            out_acov[2 * pairs] = re[pairs];
        }
    }
}

/// Reusable FFT plan and split-chain scratch buffers for [`ess_from_split_chains`].
#[derive(Debug)]
pub(crate) struct EssScratch {
    plan: RealAutocorrPlan,
    re: Vec<f64>,
    im: Vec<f64>,
    centered: Vec<f64>,
    power_sum: Vec<f64>,
    means: Vec<f64>,
    sum_acov: Vec<f64>,
    rho_hat: Vec<f64>,
    p_hat: Vec<f64>,
}

impl EssScratch {
    pub(crate) fn new(m: usize, n: usize) -> Self {
        let plan = RealAutocorrPlan::new(n);
        let k = plan.half_len();
        Self {
            plan,
            re: vec![0.0; k],
            im: vec![0.0; k],
            centered: vec![0.0; n],
            power_sum: vec![0.0; k + 1],
            means: Vec::with_capacity(m),
            sum_acov: vec![0.0; n],
            rho_hat: Vec::with_capacity(n),
            p_hat: Vec::with_capacity(n / 2),
        }
    }

    pub(crate) fn ensure(&mut self, m: usize, n: usize) {
        let needed_half = (2 * n.max(2)).next_power_of_two() >> 1;
        if self.plan.half_len() != needed_half {
            self.plan = RealAutocorrPlan::new(n);
            self.re.resize(needed_half, 0.0);
            self.im.resize(needed_half, 0.0);
            self.power_sum.resize(needed_half + 1, 0.0);
        }
        if self.centered.len() != n {
            self.centered.resize(n, 0.0);
        }
        if self.sum_acov.len() != n {
            self.sum_acov.resize(n, 0.0);
        }
        if self.means.capacity() < m {
            self.means.reserve(m - self.means.capacity());
        }
    }
}

/// Core split-chain Geyer Initial Positive Sequence ESS on flat row-major split chains
/// (`m` chains of length `n`, stored contiguously as `flat[c * n..(c + 1) * n]`).
///
/// Accumulates the power spectra across all `m` split chains and performs only ONE half-size
/// inverse FFT by linearity of the DFT.
#[allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]
pub(crate) fn ess_from_split_chains(
    flat: &[f64],
    m: usize,
    n: usize,
    scratch: &mut EssScratch,
) -> f64 {
    if m == 0 || n < 2 {
        return 0.0;
    }
    debug_assert_eq!(flat.len(), m * n);
    let m_f = m as f64;
    let n_f = n as f64;

    scratch.means.clear();
    scratch.power_sum.fill(0.0);
    let mut sum_vars = 0.0;

    for ch in flat.chunks_exact(n) {
        let mean = ch.iter().sum::<f64>() / n_f;
        let mut ssq = 0.0;
        for (dst, &x) in scratch.centered.iter_mut().zip(ch.iter()) {
            let d = x - mean;
            *dst = d;
            ssq += d * d;
        }
        scratch.means.push(mean);
        sum_vars += ssq / (n_f - 1.0);

        scratch.plan.accumulate_power(
            &scratch.centered,
            &mut scratch.re,
            &mut scratch.im,
            &mut scratch.power_sum,
        );
    }

    let grand_mean = scratch.means.iter().sum::<f64>() / m_f;
    let w = sum_vars / m_f;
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

    // Single inverse FFT of the summed power spectrum yields sum_c (n * acov_c[t]).
    scratch.plan.inverse_power(
        &scratch.power_sum,
        &mut scratch.re,
        &mut scratch.im,
        &mut scratch.sum_acov,
    );

    // Combined autocorrelation rho_hat[t] = 1 - (W - mean_m(acov_m[t])) / var_plus.
    let inv_mn = 1.0 / (m_f * n_f);
    let inv_var_plus = 1.0 / var_plus;
    scratch.rho_hat.clear();
    scratch.rho_hat.push(1.0);
    for t in 1..n {
        let mean_acov_t = scratch.sum_acov[t] * inv_mn;
        let rho_t = 1.0 - (w - mean_acov_t) * inv_var_plus;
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

/// Compute quantile `q in [0, 1]` via linear interpolation directly on sorted `(sortable_u64, idx)`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub(crate) fn quantile_from_sorted_keys(sorted: &[(u64, usize)], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sortable_u64_to_f64(sorted[0].0);
    }
    let pos = q * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sortable_u64_to_f64(sorted[lo].0) * (1.0 - frac) + sortable_u64_to_f64(sorted[hi].0) * frac
}

/// Compute Bulk ESS and Tail ESS across `chains`.
///
/// Returns `EssResult { ess_bulk: 0.0, ess_tail: 0.0 }` cleanly on constant or invalid chains.
#[must_use]
pub fn bulk_tail_ess(chains: &[&[f64]]) -> EssResult {
    let n_draws = chains.first().map_or(0, |c| c.len());
    let mut ws = DiagWorkspace::new(chains.len(), n_draws);
    ws.bulk_tail_ess(chains)
}

/// Compute rank-normalized Bulk ESS only across `chains`, skipping the tail-quantile
/// indicator passes and FFTs.
///
/// Returns `0.0` cleanly on constant or invalid chains.
#[must_use]
pub fn bulk_ess_only(chains: &[&[f64]]) -> f64 {
    let n_draws = chains.first().map_or(0, |c| c.len());
    let mut ws = DiagWorkspace::new(chains.len(), n_draws);
    ws.bulk_ess_only(chains)
}
