//! Normalized Local-Bank Shrinkage KDE (`LocalBankKde`) in whitened `u`-space.
//!
//! Stores train-split `(s_i, u_i)` pairs, finds the top-`k` nearest neighbors in standardized
//! summary space for any query `s_obs`, applies Epanechnikov weights and a local ridge-regularized
//! linear adjustment `u_tilde_m = u_{i_m} + B_loc (s_obs - s_{i_m})`, and constructs an exact
//! normalized Gaussian-mixture KDE:
//!
//! `q_kde(u | s_obs) = sum_{m=1}^k w_m * N(u; u_tilde_m, h^2 Sigma_loc)`.
//!
//! Because `q_kde` is an explicit normalized Gaussian mixture in `u`-space (pushed through
//! [`crate::prism::SupportTransform`] to `theta`-space), it yields 100% in-support draws and
//! exact normalized `log_prob`, making it directly stackable by proper log score with neural heads.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::solve::solve_in_place;
use faer::{Mat, Par, Spec};
use numenomics_core::rng::Substream;
use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::nn::sample_categorical;

/// Maximum number of stored reference rows in `LocalBankKde` to keep query latency & JSON compact.
const MAX_KDE_BANK_SIZE: usize = 4096;

/// Pre-queried local Gaussian mixture for a fixed observation summary `s_obs`.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalKdeQuery {
    dim: usize,
    /// Normalized Epanechnikov mixture weights `[k]`.
    weights: Vec<f64>,
    /// Log weights `[k]`.
    log_weights: Vec<f64>,
    /// Adjusted component centers `u_tilde_m` packed row-major `[k, dim]`.
    centers: Vec<f64>,
    /// Lower-triangular Cholesky factor `L_cov` of `h^2 * Sigma_loc` (`[dim, dim]` row-major).
    chol_l: Vec<f64>,
    /// Precomputed `-d/2 * ln(2*pi) - log |det L_cov|`.
    log_norm_const: f64,
    /// Minimum Euclidean distance from `s_obs` to the training summary bank.
    min_summary_dist: f64,
}

impl LocalKdeQuery {
    /// Minimum Euclidean distance from `s_obs` to any training summary in the bank.
    #[must_use]
    pub const fn min_summary_dist(&self) -> f64 {
        self.min_summary_dist
    }

    /// Exact normalized `log q_kde(u | s_obs)` in whitened `u`-space.
    #[must_use]
    pub fn log_prob_u(&self, u: &[f64]) -> f64 {
        let d = self.dim;
        let k = self.weights.len();
        let mut z = vec![0.0; d];
        let mut comp_lps = Vec::with_capacity(k);

        for m in 0..k {
            let c = &self.centers[m * d..(m + 1) * d];
            // Forward substitution solving L_cov * z = u - c.
            let mut sq = 0.0;
            for i in 0..d {
                let mut rhs = u[i] - c[i];
                let row_off = i * d;
                for j in 0..i {
                    rhs -= self.chol_l[row_off + j] * z[j];
                }
                let zi = rhs / self.chol_l[row_off + i];
                z[i] = zi;
                sq += zi * zi;
            }
            comp_lps.push(self.log_weights[m] + self.log_norm_const - 0.5 * sq);
        }
        log_sum_exp(&comp_lps)
    }

    /// Exact sample `u ~ q_kde(. | s_obs)`.
    #[must_use]
    pub fn sample_u(&self, rng: &mut Substream) -> Vec<f64> {
        let d = self.dim;
        let m = sample_categorical(&self.weights, rng);
        let c = &self.centers[m * d..(m + 1) * d];
        let mut z = vec![0.0; d];
        for zi in &mut z {
            *zi = rng.normal_f64();
        }
        let mut u = vec![0.0; d];
        for i in 0..d {
            let row_off = i * d;
            let mut acc = c[i];
            for j in 0..=i {
                acc += self.chol_l[row_off + j] * z[j];
            }
            u[i] = acc;
        }
        u
    }
}

/// Nonparametric normalized Local-Bank Shrinkage KDE in whitened `u`-space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocalBankKde {
    summary_dim: usize,
    dim: usize,
    n_bank: usize,
    /// Row-major `[n_bank, summary_dim]` standardized training summaries.
    bank_s: Vec<f64>,
    /// Row-major `[n_bank, dim]` whitened training parameters.
    bank_u: Vec<f64>,
    /// Selected neighbor count `k`.
    k_neighbors: usize,
    /// Selected Scott bandwidth multiplier `bw_scale`.
    bw_scale: f64,
}

impl LocalBankKde {
    /// Fit a [`LocalBankKde`] on the train split and tune `(k_neighbors, bw_scale)` on the
    /// disjoint selection split (`sel_s, sel_u`).
    ///
    /// # Errors
    /// Returns [`SbiError`] if inputs are too small or have mismatched dimensions.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn fit(
        train_s: &[f64],
        train_u: &[f64],
        n_train: usize,
        sel_s: &[f64],
        sel_u: &[f64],
        n_sel: usize,
        summary_dim: usize,
        dim: usize,
    ) -> Result<Self, SbiError> {
        const BW_SCALES: [f64; 5] = [0.55, 0.8, 1.0, 1.35, 1.8];
        if dim == 0 || summary_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "LocalBankKde dimensions must be positive".to_owned(),
            });
        }
        if n_train < 8 {
            return Err(SbiError::InsufficientData {
                detail: format!("LocalBankKde requires n_train >= 8, got {n_train}"),
            });
        }
        if train_s.len() != n_train * summary_dim || train_u.len() != n_train * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * dim,
                actual: train_u.len(),
            });
        }
        if sel_s.len() != n_sel * summary_dim || sel_u.len() != n_sel * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_sel * dim,
                actual: sel_u.len(),
            });
        }

        // Subsample deterministically with uniform stride if train bank exceeds MAX_KDE_BANK_SIZE.
        let (bank_s, bank_u, n_bank) = if n_train <= MAX_KDE_BANK_SIZE {
            (train_s.to_vec(), train_u.to_vec(), n_train)
        } else {
            let mut bs = Vec::with_capacity(MAX_KDE_BANK_SIZE * summary_dim);
            let mut bu = Vec::with_capacity(MAX_KDE_BANK_SIZE * dim);
            for i in 0..MAX_KDE_BANK_SIZE {
                let idx = (i * n_train) / MAX_KDE_BANK_SIZE;
                bs.extend_from_slice(&train_s[idx * summary_dim..(idx + 1) * summary_dim]);
                bu.extend_from_slice(&train_u[idx * dim..(idx + 1) * dim]);
            }
            (bs, bu, MAX_KDE_BANK_SIZE)
        };

        let max_k = (n_bank / 2).max(4);
        let mut candidate_ks = Vec::new();
        for &ck in &[32_usize, 64, 128, 256] {
            let k_clamped = ck.min(max_k).max(4);
            if !candidate_ks.contains(&k_clamped) {
                candidate_ks.push(k_clamped);
            }
        }
        if candidate_ks.is_empty() {
            candidate_ks.push(max_k);
        }

        let mut kde = Self {
            summary_dim,
            dim,
            n_bank,
            bank_s,
            bank_u,
            k_neighbors: candidate_ks[0],
            bw_scale: 1.0,
        };

        if kde.n_bank >= 8 {
            // Tune `(k_neighbors, bw_scale)` strictly inside the training bank via leave-one-out
            // proper log score so the outer selection split remains 100% untouched for stacking.
            // Each tuning point scans distances and selects top-k_max ONCE, then computes local
            // ridge + unscaled Cholesky L_0 + whitened squared residuals ONCE per (t, k),
            // evaluating all `BW_SCALES` in O(k) scalar ops via the exact bandwidth-scaling
            // Mahalanobis identity: ||(h L_0)^-1 (u - c)||^2 = ||L_0^-1 (u - c)||^2 / h^2.
            let n_tune = kde.n_bank.min(128);
            let k_max = candidate_ks.iter().copied().max().unwrap_or(4);
            let n_bw = BW_SCALES.len();

            #[cfg(feature = "parallel")]
            let per_t_lps: Vec<Vec<f64>> = (0..n_tune)
                .into_par_iter()
                .map_init(
                    || KdeTuneScratch::new(kde.n_bank, k_max, summary_dim, dim),
                    |scratch, t| {
                        let idx = (t * kde.n_bank) / n_tune;
                        kde.eval_loo_point_all_k_bw(idx, &candidate_ks, &BW_SCALES, scratch)
                    },
                )
                .collect();

            #[cfg(not(feature = "parallel"))]
            let per_t_lps: Vec<Vec<f64>> = {
                let mut scratch = KdeTuneScratch::new(kde.n_bank, k_max, summary_dim, dim);
                (0..n_tune)
                    .map(|t| {
                        let idx = (t * kde.n_bank) / n_tune;
                        kde.eval_loo_point_all_k_bw(idx, &candidate_ks, &BW_SCALES, &mut scratch)
                    })
                    .collect()
            };

            let mut best_k = candidate_ks[0];
            let mut best_bw = 1.0;
            let mut best_nll = f64::INFINITY;

            // Deterministic index-ordered reduction matching the serial (k, bw, t) loop.
            for (ki, &k) in candidate_ks.iter().enumerate() {
                for (bi, &bw) in BW_SCALES.iter().enumerate() {
                    let slot = ki * n_bw + bi;
                    let mut nll = 0.0;
                    let mut valid = true;
                    for t_lps in &per_t_lps {
                        let lp = t_lps[slot];
                        if !lp.is_finite() {
                            valid = false;
                            break;
                        }
                        nll -= lp;
                    }
                    if valid && nll < best_nll {
                        best_nll = nll;
                        best_k = k;
                        best_bw = bw;
                    }
                }
            }
            kde.k_neighbors = best_k;
            kde.bw_scale = best_bw;
        }

        Ok(kde)
    }

    /// Selected neighbor count `k`.
    #[must_use]
    pub const fn k_neighbors(&self) -> usize {
        self.k_neighbors
    }

    /// Selected bandwidth multiplier.
    #[must_use]
    pub const fn bw_scale(&self) -> f64 {
        self.bw_scale
    }

    /// Build a reusable [`LocalKdeQuery`] conditioned on summary `s_obs`.
    #[must_use]
    pub fn query(&self, s_obs: &[f64]) -> LocalKdeQuery {
        self.build_query_inner(s_obs, self.k_neighbors, self.bw_scale, None)
    }

    /// Evaluate exact normalized `log q_kde(u | s_obs)` directly.
    #[must_use]
    pub fn log_prob_u(&self, u: &[f64], s_obs: &[f64]) -> f64 {
        self.query(s_obs).log_prob_u(u)
    }

    /// Sample one draw `u ~ q_kde(. | s_obs)` directly.
    #[must_use]
    pub fn sample_u(&self, s_obs: &[f64], rng: &mut Substream) -> Vec<f64> {
        self.query(s_obs).sample_u(rng)
    }

    #[allow(clippy::too_many_lines)]
    fn build_query_inner(
        &self,
        s_obs: &[f64],
        k_req: usize,
        bw_scale: f64,
        exclude_bank_idx: Option<usize>,
    ) -> LocalKdeQuery {
        let d_s = self.summary_dim;
        let d_u = self.dim;
        let avail = if exclude_bank_idx.is_some() {
            self.n_bank.saturating_sub(1)
        } else {
            self.n_bank
        };
        let k = k_req.min(avail).max(2);

        // 1. Squared Euclidean distances in standardized summary space.
        let mut dists: Vec<(f64, usize)> = Vec::with_capacity(avail);
        for i in 0..self.n_bank {
            if exclude_bank_idx == Some(i) {
                continue;
            }
            let si = &self.bank_s[i * d_s..(i + 1) * d_s];
            let mut sq = 0.0;
            for j in 0..d_s {
                let diff = s_obs[j] - si[j];
                sq += diff * diff;
            }
            dists.push((sq, i));
        }

        if k < dists.len() {
            dists.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            dists.truncate(k);
        }
        dists.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let min_dist = dists[0].0.max(0.0).sqrt();
        let r_max = dists[k - 1].0.max(0.0).sqrt() * 1.05 + 1e-12;

        // 2. Normalized Epanechnikov weights.
        let mut weights = Vec::with_capacity(k);
        let mut w_sum = 0.0;
        for &(sq, _) in &dists {
            let ratio = sq.max(0.0).sqrt() / r_max;
            let w = (1.0 - ratio * ratio).max(1e-6);
            weights.push(w);
            w_sum += w;
        }
        for w in &mut weights {
            *w /= w_sum;
        }
        let log_weights: Vec<f64> = weights.iter().map(|&w| w.ln()).collect();

        // 3. Weighted local means s_bar, u_bar.
        let mut s_bar = vec![0.0; d_s];
        let mut u_bar = vec![0.0; d_u];
        let mut sum_w2 = 0.0;
        for (m, &(_, idx)) in dists.iter().enumerate() {
            let wm = weights[m];
            sum_w2 += wm * wm;
            let si = &self.bank_s[idx * d_s..(idx + 1) * d_s];
            let ui = &self.bank_u[idx * d_u..(idx + 1) * d_u];
            for j in 0..d_s {
                s_bar[j] += wm * si[j];
            }
            for j in 0..d_u {
                u_bar[j] += wm * ui[j];
            }
        }

        // 4. Local ridge-regularized linear adjustment B_loc:
        //    (sum_m w_m ds_m ds_m^T + lambda_loc * I) Beta = sum_m w_m ds_m du_m^T.
        let mut xtx = Mat::<f64>::zeros(d_s, d_s);
        let mut xty = Mat::<f64>::zeros(d_s, d_u);
        for (m, &(_, idx)) in dists.iter().enumerate() {
            let wm = weights[m];
            let si = &self.bank_s[idx * d_s..(idx + 1) * d_s];
            let ui = &self.bank_u[idx * d_u..(idx + 1) * d_u];
            for a in 0..d_s {
                let dsa = si[a] - s_bar[a];
                let w_dsa = wm * dsa;
                for b in 0..=a {
                    xtx[(a, b)] += w_dsa * (si[b] - s_bar[b]);
                }
                for c in 0..d_u {
                    xty[(a, c)] += w_dsa * (ui[c] - u_bar[c]);
                }
            }
        }
        let mut trace_s = 0.0;
        for a in 0..d_s {
            trace_s += xtx[(a, a)];
        }
        let avg_var_s = (trace_s / (d_s as f64)).max(1e-3);
        let lambda_loc = avg_var_s * (0.25 + 0.5 * (d_s as f64) / (k as f64));
        for a in 0..d_s {
            xtx[(a, a)] += lambda_loc;
        }
        let mut mem_s = MemBuffer::new(cholesky_in_place_scratch::<f64>(
            d_s,
            Par::Seq,
            Spec::default(),
        ));
        if cholesky_in_place(
            xtx.as_mut(),
            LltRegularization::default(),
            Par::Seq,
            MemStack::new(&mut mem_s),
            Spec::default(),
        )
        .is_ok()
        {
            solve_in_place(xtx.as_ref(), xty.as_mut(), Par::Seq, MemStack::new(&mut []));
        } else {
            xty.fill(0.0);
        }
        let beta = xty;

        // Dampen linear extrapolation gently for far-OOD queries.
        let mut obs_shift_sq = 0.0;
        for j in 0..d_s {
            let diff = s_obs[j] - s_bar[j];
            obs_shift_sq += diff * diff;
        }
        let extrap_damp = 1.0 / (1.0 + obs_shift_sq / (4.0 * r_max * r_max + 1e-12));

        // Adjusted centers u_tilde_m = u_{i_m} + extrap_damp * Beta^T (s_obs - s_{i_m}).
        let mut centers = vec![0.0; k * d_u];
        let mut u_tilde_bar = vec![0.0; d_u];
        let mut delta_s = vec![0.0; d_s];
        for (m, &(_, idx)) in dists.iter().enumerate() {
            let si = &self.bank_s[idx * d_s..(idx + 1) * d_s];
            let ui = &self.bank_u[idx * d_u..(idx + 1) * d_u];
            for j in 0..d_s {
                delta_s[j] = s_obs[j] - si[j];
            }
            let c_row = &mut centers[m * d_u..(m + 1) * d_u];
            for c in 0..d_u {
                let mut adj = 0.0;
                for j in 0..d_s {
                    adj += beta[(j, c)] * delta_s[j];
                }
                let val = ui[c] + extrap_damp * adj;
                c_row[c] = val;
                u_tilde_bar[c] += weights[m] * val;
            }
        }

        // 5. Local shrinkage covariance Sigma_loc + Scott bandwidth h.
        let denom = (1.0 - sum_w2).max(0.25);
        let k_eff = (1.0 / sum_w2.max(1e-12)).max(2.0);
        let mut cov = vec![0.0; d_u * d_u];
        for m in 0..k {
            let wm = weights[m] / denom;
            let c_row = &centers[m * d_u..(m + 1) * d_u];
            for a in 0..d_u {
                let da = c_row[a] - u_tilde_bar[a];
                for b in 0..=a {
                    cov[a * d_u + b] += wm * da * (c_row[b] - u_tilde_bar[b]);
                }
            }
        }
        let gamma = ((d_u + 2) as f64) / (k_eff + (d_u + 2) as f64);
        let h_scott = k_eff.powf(-1.0 / ((d_u + 4) as f64));
        let h2 = (bw_scale * h_scott).powi(2).max(1e-6);

        let mut sigma = Mat::<f64>::zeros(d_u, d_u);
        for a in 0..d_u {
            for b in 0..=a {
                let s_ab = cov[a * d_u + b];
                let v = if a == b {
                    h2 * (s_ab.max(0.0) + 1e-4)
                } else {
                    h2 * (1.0 - gamma) * s_ab
                };
                sigma[(a, b)] = v;
                sigma[(b, a)] = v;
            }
        }

        let mut chol_l = vec![0.0; d_u * d_u];
        let mut log_det_l = 0.0;
        let mut mem_u = MemBuffer::new(cholesky_in_place_scratch::<f64>(
            d_u,
            Par::Seq,
            Spec::default(),
        ));
        let chol_ok = if cholesky_in_place(
            sigma.as_mut(),
            LltRegularization::default(),
            Par::Seq,
            MemStack::new(&mut mem_u),
            Spec::default(),
        )
        .is_ok()
        {
            let mut valid = true;
            for i in 0..d_u {
                let diag = sigma[(i, i)];
                if !diag.is_finite() || diag <= 1e-12 {
                    valid = false;
                    break;
                }
                log_det_l += diag.ln();
                for j in 0..=i {
                    chol_l[i * d_u + j] = sigma[(i, j)];
                }
            }
            valid
        } else {
            false
        };
        if !chol_ok {
            chol_l.fill(0.0);
            log_det_l = 0.0;
            for i in 0..d_u {
                let sd = (h2 * (cov[i * d_u + i].max(0.0) + 1e-4)).sqrt();
                chol_l[i * d_u + i] = sd;
                log_det_l += sd.ln();
            }
        }
        let log_norm_const = -(d_u as f64) * HALF_LN_2PI - log_det_l;

        LocalKdeQuery {
            dim: d_u,
            weights,
            log_weights,
            centers,
            chol_l,
            log_norm_const,
            min_summary_dist: min_dist,
        }
    }

    /// Evaluate leave-one-out log-densities at bank point `exclude_idx` across all candidate
    /// `(k, bw)` pairs in a single distance scan, one top-`k_max` selection, and one ridge +
    /// unscaled Cholesky `L_0` factorization per `k`.
    #[allow(clippy::too_many_lines)]
    fn eval_loo_point_all_k_bw(
        &self,
        exclude_idx: usize,
        candidate_ks: &[usize],
        bw_scales: &[f64],
        scratch: &mut KdeTuneScratch,
    ) -> Vec<f64> {
        let d_s = self.summary_dim;
        let d_u = self.dim;
        let avail = self.n_bank.saturating_sub(1);
        let s_obs = &self.bank_s[exclude_idx * d_s..(exclude_idx + 1) * d_s];
        let u_obs = &self.bank_u[exclude_idx * d_u..(exclude_idx + 1) * d_u];
        let k_max = candidate_ks
            .iter()
            .copied()
            .max()
            .unwrap_or(2)
            .min(avail)
            .max(2);

        // 1. Scan distances ONCE for this tuning point and select top-k_max in exact total order.
        scratch.dists.clear();
        for i in 0..self.n_bank {
            if i == exclude_idx {
                continue;
            }
            let si = &self.bank_s[i * d_s..(i + 1) * d_s];
            let mut sq = 0.0;
            for j in 0..d_s {
                let diff = s_obs[j] - si[j];
                sq += diff * diff;
            }
            scratch.dists.push((sq, i));
        }
        if k_max < scratch.dists.len() {
            scratch.dists.select_nth_unstable_by(k_max, |a, b| {
                a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
            });
            scratch.dists.truncate(k_max);
        }
        scratch
            .dists
            .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let n_bw = bw_scales.len();
        let mut lps_out = vec![f64::NEG_INFINITY; candidate_ks.len() * n_bw];

        // 2. Each smaller `k` is a strict prefix of the sorted top-k_max neighbors.
        for (ki, &k_req) in candidate_ks.iter().enumerate() {
            let k = k_req.min(avail).max(2);
            let k_dists = &scratch.dists[..k];
            let r_max = k_dists[k - 1].0.max(0.0).sqrt() * 1.05 + 1e-12;
            let inv_r_max = 1.0 / r_max;

            // Epanechnikov weights.
            let weights = &mut scratch.weights[..k];
            let log_weights = &mut scratch.log_weights[..k];
            let mut w_sum = 0.0;
            for (m, &(sq, _)) in k_dists.iter().enumerate() {
                let ratio = sq.max(0.0).sqrt() * inv_r_max;
                let w = (1.0 - ratio * ratio).max(1e-6);
                weights[m] = w;
                w_sum += w;
            }
            let inv_w_sum = 1.0 / w_sum;
            for m in 0..k {
                let w = weights[m] * inv_w_sum;
                weights[m] = w;
                log_weights[m] = w.ln();
            }

            // Weighted local means s_bar, u_bar.
            scratch.s_bar.fill(0.0);
            scratch.u_bar.fill(0.0);
            let mut sum_w2 = 0.0;
            for (m, &(_, idx)) in k_dists.iter().enumerate() {
                let wm = weights[m];
                sum_w2 += wm * wm;
                let si = &self.bank_s[idx * d_s..(idx + 1) * d_s];
                let ui = &self.bank_u[idx * d_u..(idx + 1) * d_u];
                for j in 0..d_s {
                    scratch.s_bar[j] += wm * si[j];
                }
                for j in 0..d_u {
                    scratch.u_bar[j] += wm * ui[j];
                }
            }

            // Local ridge regression (lower-triangular xtx, explicit Par::Seq Cholesky).
            scratch.xtx.fill(0.0);
            scratch.xty.fill(0.0);
            for (m, &(_, idx)) in k_dists.iter().enumerate() {
                let wm = weights[m];
                let si = &self.bank_s[idx * d_s..(idx + 1) * d_s];
                let ui = &self.bank_u[idx * d_u..(idx + 1) * d_u];
                for a in 0..d_s {
                    let dsa = si[a] - scratch.s_bar[a];
                    let w_dsa = wm * dsa;
                    for b in 0..=a {
                        scratch.xtx[(a, b)] += w_dsa * (si[b] - scratch.s_bar[b]);
                    }
                    for c in 0..d_u {
                        scratch.xty[(a, c)] += w_dsa * (ui[c] - scratch.u_bar[c]);
                    }
                }
            }
            let mut trace_s = 0.0;
            for a in 0..d_s {
                trace_s += scratch.xtx[(a, a)];
            }
            let avg_var_s = (trace_s / (d_s as f64)).max(1e-3);
            let lambda_loc = avg_var_s * (0.25 + 0.5 * (d_s as f64) / (k as f64));
            for a in 0..d_s {
                scratch.xtx[(a, a)] += lambda_loc;
            }
            if cholesky_in_place(
                scratch.xtx.as_mut(),
                LltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut scratch.mem_s),
                Spec::default(),
            )
            .is_ok()
            {
                solve_in_place(
                    scratch.xtx.as_ref(),
                    scratch.xty.as_mut(),
                    Par::Seq,
                    MemStack::new(&mut []),
                );
            } else {
                scratch.xty.fill(0.0);
            }

            // Dampen linear extrapolation gently for far-OOD queries.
            let mut obs_shift_sq = 0.0;
            for j in 0..d_s {
                let diff = s_obs[j] - scratch.s_bar[j];
                obs_shift_sq += diff * diff;
            }
            let extrap_damp = 1.0 / (1.0 + obs_shift_sq / (4.0 * r_max * r_max + 1e-12));

            // Adjusted centers u_tilde_m.
            let centers = &mut scratch.centers[..k * d_u];
            scratch.u_tilde_bar.fill(0.0);
            for (m, &(_, idx)) in k_dists.iter().enumerate() {
                let si = &self.bank_s[idx * d_s..(idx + 1) * d_s];
                let ui = &self.bank_u[idx * d_u..(idx + 1) * d_u];
                for j in 0..d_s {
                    scratch.delta_s[j] = s_obs[j] - si[j];
                }
                let c_row = &mut centers[m * d_u..(m + 1) * d_u];
                let wm = weights[m];
                for c in 0..d_u {
                    let mut adj = 0.0;
                    for j in 0..d_s {
                        adj += scratch.xty[(j, c)] * scratch.delta_s[j];
                    }
                    let val = ui[c] + extrap_damp * adj;
                    c_row[c] = val;
                    scratch.u_tilde_bar[c] += wm * val;
                }
            }

            // Unscaled local shrinkage covariance Sigma_0 = (1-gamma) cov + gamma diag(cov) + 1e-4 I.
            let denom = (1.0 - sum_w2).max(0.25);
            let k_eff = (1.0 / sum_w2.max(1e-12)).max(2.0);
            scratch.cov.fill(0.0);
            for m in 0..k {
                let wm = weights[m] / denom;
                let c_row = &centers[m * d_u..(m + 1) * d_u];
                for a in 0..d_u {
                    let da = c_row[a] - scratch.u_tilde_bar[a];
                    for b in 0..=a {
                        scratch.cov[a * d_u + b] += wm * da * (c_row[b] - scratch.u_tilde_bar[b]);
                    }
                }
            }
            let gamma = ((d_u + 2) as f64) / (k_eff + (d_u + 2) as f64);
            let h_scott = k_eff.powf(-1.0 / ((d_u + 4) as f64));

            scratch.sigma0.fill(0.0);
            for a in 0..d_u {
                for b in 0..=a {
                    let s_ab = scratch.cov[a * d_u + b];
                    let v = if a == b {
                        s_ab.max(0.0) + 1e-4
                    } else {
                        (1.0 - gamma) * s_ab
                    };
                    scratch.sigma0[(a, b)] = v;
                }
            }

            // Factor unscaled L_0 ONCE per (t, k).
            scratch.chol_l0.fill(0.0);
            let mut log_det_l0 = 0.0;
            let chol_ok = if cholesky_in_place(
                scratch.sigma0.as_mut(),
                LltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut scratch.mem_u),
                Spec::default(),
            )
            .is_ok()
            {
                let mut valid = true;
                for i in 0..d_u {
                    let diag = scratch.sigma0[(i, i)];
                    if !diag.is_finite() || diag <= 1e-12 {
                        valid = false;
                        break;
                    }
                    log_det_l0 += diag.ln();
                    for j in 0..=i {
                        scratch.chol_l0[i * d_u + j] = scratch.sigma0[(i, j)];
                    }
                }
                valid
            } else {
                false
            };
            if !chol_ok {
                scratch.chol_l0.fill(0.0);
                log_det_l0 = 0.0;
                for i in 0..d_u {
                    let sd = (scratch.cov[i * d_u + i].max(0.0) + 1e-4).sqrt();
                    scratch.chol_l0[i * d_u + i] = sd;
                    log_det_l0 += sd.ln();
                }
            }

            // Solve unscaled L_0 * z_m = u_obs - c_m ONCE per component m in 0..k.
            let sq0 = &mut scratch.sq0[..k];
            let z = &mut scratch.z_buf[..d_u];
            for m in 0..k {
                let c_row = &centers[m * d_u..(m + 1) * d_u];
                let mut sq = 0.0;
                for i in 0..d_u {
                    let mut rhs = u_obs[i] - c_row[i];
                    let row_off = i * d_u;
                    for j in 0..i {
                        rhs -= scratch.chol_l0[row_off + j] * z[j];
                    }
                    let zi = rhs / scratch.chol_l0[row_off + i];
                    z[i] = zi;
                    sq += zi * zi;
                }
                sq0[m] = sq;
            }

            // Evaluate ALL bandwidth scales in O(k) scalar ops each:
            //   log |det(h L_0)| = log |det L_0| + (d_u / 2) * ln(h^2),
            //   ||(h L_0)^-1 (u - c_m)||^2 = sq0[m] / h^2.
            let base_log_norm = -(d_u as f64) * HALF_LN_2PI - log_det_l0;
            let comp_lps = &mut scratch.comp_lps[..k];
            for (bi, &bw) in bw_scales.iter().enumerate() {
                let h2 = (bw * h_scott).powi(2).max(1e-6);
                let inv_h2 = 1.0 / h2;
                let log_norm_bw = base_log_norm - 0.5 * (d_u as f64) * h2.ln();
                for m in 0..k {
                    comp_lps[m] = log_weights[m] + log_norm_bw - 0.5 * sq0[m] * inv_h2;
                }
                lps_out[ki * n_bw + bi] = log_sum_exp(comp_lps);
            }
        }

        lps_out
    }
}

/// Per-worker reusable scratch buffers for [`LocalBankKde::fit`] LOO bandwidth/neighbor tuning.
struct KdeTuneScratch {
    dists: Vec<(f64, usize)>,
    weights: Vec<f64>,
    log_weights: Vec<f64>,
    s_bar: Vec<f64>,
    u_bar: Vec<f64>,
    xtx: Mat<f64>,
    xty: Mat<f64>,
    mem_s: MemBuffer,
    delta_s: Vec<f64>,
    centers: Vec<f64>,
    u_tilde_bar: Vec<f64>,
    cov: Vec<f64>,
    sigma0: Mat<f64>,
    mem_u: MemBuffer,
    chol_l0: Vec<f64>,
    z_buf: Vec<f64>,
    sq0: Vec<f64>,
    comp_lps: Vec<f64>,
}

impl KdeTuneScratch {
    fn new(n_bank: usize, k_max: usize, d_s: usize, d_u: usize) -> Self {
        Self {
            dists: Vec::with_capacity(n_bank),
            weights: vec![0.0; k_max],
            log_weights: vec![0.0; k_max],
            s_bar: vec![0.0; d_s],
            u_bar: vec![0.0; d_u],
            xtx: Mat::zeros(d_s, d_s),
            xty: Mat::zeros(d_s, d_u),
            mem_s: MemBuffer::new(cholesky_in_place_scratch::<f64>(
                d_s,
                Par::Seq,
                Spec::default(),
            )),
            delta_s: vec![0.0; d_s],
            centers: vec![0.0; k_max * d_u],
            u_tilde_bar: vec![0.0; d_u],
            cov: vec![0.0; d_u * d_u],
            sigma0: Mat::zeros(d_u, d_u),
            mem_u: MemBuffer::new(cholesky_in_place_scratch::<f64>(
                d_u,
                Par::Seq,
                Spec::default(),
            )),
            chol_l0: vec![0.0; d_u * d_u],
            z_buf: vec![0.0; d_u],
            sq0: vec![0.0; k_max],
            comp_lps: vec![0.0; k_max],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::PhaseDomain;

    #[test]
    fn loo_fast_path_matches_build_query_inner_to_machine_precision() {
        const BW_SCALES: [f64; 5] = [0.55, 0.8, 1.0, 1.35, 1.8];
        let mut rng = Substream::new(202_611, PhaseDomain::Pilot, 0, 0);

        for &(n_bank, d_s, d_u, duplicates) in &[
            (12_usize, 3_usize, 1_usize, false),
            (64, 5, 4, false),
            (72, 4, 3, true),
        ] {
            let mut bank_s = vec![0.0; n_bank * d_s];
            let mut bank_u = vec![0.0; n_bank * d_u];
            for i in 0..n_bank {
                for j in 0..d_s {
                    bank_s[i * d_s + j] = if duplicates {
                        ((i % 5) as f64) * 0.5 + 0.1 * (j as f64)
                    } else {
                        rng.normal_f64()
                    };
                }
                for j in 0..d_u {
                    bank_u[i * d_u + j] = if duplicates && j > 0 {
                        2.0 * bank_u[i * d_u]
                    } else {
                        rng.normal_f64()
                    };
                }
            }

            let max_k = (n_bank / 2).max(4);
            let mut candidate_ks = Vec::new();
            for &ck in &[32_usize, 64, 128, 256] {
                let kc = ck.min(max_k).max(4);
                if !candidate_ks.contains(&kc) {
                    candidate_ks.push(kc);
                }
            }
            let k_max = *candidate_ks.last().unwrap();

            let kde = LocalBankKde {
                summary_dim: d_s,
                dim: d_u,
                n_bank,
                bank_s,
                bank_u,
                k_neighbors: candidate_ks[0],
                bw_scale: 1.0,
            };
            let mut scratch = KdeTuneScratch::new(n_bank, k_max, d_s, d_u);

            for idx in [0, n_bank / 3, n_bank - 1] {
                let fast_lps =
                    kde.eval_loo_point_all_k_bw(idx, &candidate_ks, &BW_SCALES, &mut scratch);
                let s = &kde.bank_s[idx * d_s..(idx + 1) * d_s];
                let u = &kde.bank_u[idx * d_u..(idx + 1) * d_u];
                for (ki, &k) in candidate_ks.iter().enumerate() {
                    for (bi, &bw) in BW_SCALES.iter().enumerate() {
                        let ref_lp = kde.build_query_inner(s, k, bw, Some(idx)).log_prob_u(u);
                        let fast_lp = fast_lps[ki * BW_SCALES.len() + bi];
                        let err = (fast_lp - ref_lp).abs();
                        assert!(
                            err < 1e-12,
                            "LOO mismatch n={n_bank} ds={d_s} du={d_u} dup={duplicates} idx={idx} k={k} bw={bw}: fast={fast_lp} ref={ref_lp} err={err:.3e}"
                        );
                    }
                }
            }
        }
    }
}
