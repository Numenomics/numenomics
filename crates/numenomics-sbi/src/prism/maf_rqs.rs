//! Masked Autoregressive Rational-Quadratic Spline Flow (`MaskedAutoregressiveRqs` / MAF-RQS)
//! in whitened `u`-space for low-to-moderate parameter dimensions (`d_theta <= 16`).
//!
//! Each block applies a deterministic coordinate permutation followed by a 2-hidden-layer
//! residual MADE network whose masks enforce strict lower-triangular dependence `∂params_k / ∂x_j = 0`
//! for all `j >= k`, while keeping full nonlinear conditioning on the observation summary `s` for
//! EVERY coordinate including `k = 0`.
//!
//! - Forward (`log_prob_u` & training): `O(1)` batched `faer` GEMMs per block (independent of `d`).
//! - Inverse (`sample_u` & `sample_u_batch_from_z`): `d` sequential batched `faer` GEMMs per block.
//! - Backward: exact reverse-mode gradients wrt parameters, input `u`, AND conditioning summary `s`
//!   (ready for end-to-end learned encoders).

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::PI;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_sum_exp};
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::nn::{
    AdamState, AdamStep, Linear, RQS_MAX_BINS, ResMlp, ResMlpBatchWorkspace, ResMlpGrads,
    log_pdf_standard_normal, log_pdf_standard_t, rqs_backward_1d, rqs_forward_1d, rqs_inverse_1d,
    rqs_params_per_dim, sample_categorical, sample_standard_t, shuffle_indices, silu, silu_deriv,
};

/// Maximum parameter dimension where MAF-RQS is automatically enabled in the Prism portfolio.
pub const MAF_RQS_MAX_AUTO_DIM: usize = 16;
/// Smooth `tanh` center & half-width bounding GMM base `log_sigma` strictly inside `(-2.5, +2.0)`.
const GMM_LOG_STD_MID: f64 = -0.25;
const GMM_LOG_STD_HALF: f64 = 2.25;
/// Initial bias for `raw_ls` such that `log_sigma ≈ 0.0` (`sigma ≈ 1.0`) at step 0.
const GMM_RAW_LS_INIT_BIAS: f64 = 0.251;
/// Initial batch-averaged component usage regularizer weight (annealed linearly to 0 over first 25% epochs).
pub(crate) const GMM_USAGE_REG_INIT: f64 = 0.05;

#[inline]
fn gmm_bound_log_std(raw: f64) -> (f64, f64) {
    let th = (raw / GMM_LOG_STD_HALF).tanh();
    (GMM_LOG_STD_MID + GMM_LOG_STD_HALF * th, 1.0 - th * th)
}

/// Conditional `K`-component diagonal Gaussian / Student-$t$ mixture latent base `p_Z(z | s)` for
/// [`MaskedAutoregressiveRqs`] and joint-encoder flows.
///
/// Pullback through a single bijective [`MafRqsStack`] yields an exact `NormalizedPosterior`
/// capable of representing disconnected multimodal posteriors with heavy-tailed outlier robustness
/// (`base_df = Some(7.0)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ConditionalGmmBase {
    cond_dim: usize,
    dim: usize,
    n_components: usize,
    hidden_dim: usize,
    #[serde(default)]
    base_df: Option<f64>,
    l0: Linear,
    l1: Linear,
}

pub(crate) struct ConditionalGmmGrads {
    gw0: Vec<f64>,
    gb0: Vec<f64>,
    gw1: Vec<f64>,
    gb1: Vec<f64>,
}

impl ConditionalGmmGrads {
    pub(crate) fn zeros_like(gmm: &ConditionalGmmBase) -> Self {
        Self {
            gw0: vec![0.0; gmm.l0.w.len()],
            gb0: vec![0.0; gmm.l0.b.len()],
            gw1: vec![0.0; gmm.l1.w.len()],
            gb1: vec![0.0; gmm.l1.b.len()],
        }
    }

    pub(crate) fn zero(&mut self) {
        self.gw0.fill(0.0);
        self.gb0.fill(0.0);
        self.gw1.fill(0.0);
        self.gb1.fill(0.0);
    }

    pub(crate) fn grad_sq_norm(&self) -> f64 {
        let mut sq = 0.0;
        for slice in [&self.gw0, &self.gb0, &self.gw1, &self.gb1] {
            for &g in slice {
                sq += g * g;
            }
        }
        sq
    }
}

#[derive(Default)]
pub(crate) struct ConditionalGmmWorkspace {
    z0: Vec<f64>,
    h0: Vec<f64>,
    raw: Vec<f64>,
    d_raw: Vec<f64>,
    d_h0: Vec<f64>,
    d_z0: Vec<f64>,
    d_cond: Vec<f64>,
}

impl ConditionalGmmBase {
    pub(crate) fn new(
        cond_dim: usize,
        dim: usize,
        n_components: usize,
        hidden_dim: usize,
        base_df: Option<f64>,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if cond_dim == 0 || dim == 0 || !(2..=12).contains(&n_components) || hidden_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "ConditionalGmmBase invalid config: cond_dim={cond_dim}, dim={dim}, K={n_components}"
                ),
            });
        }
        if let Some(df) = base_df
            && (!df.is_finite() || df <= 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("ConditionalGmmBase base_df must be finite > 0, got {df}"),
            });
        }
        let h = hidden_dim.max(16);
        let out_dim = n_components * (1 + 2 * dim);
        let l0 = Linear::new_xavier(cond_dim, h, 1.0, rng);
        let mut l1 = Linear::new_xavier(h, out_dim, 0.05, rng);

        // Deterministic well-separated symmetry-breaking initial centers on unit sphere (radius 1.0),
        // uniform initial logits (`0.0`), and unit initial scales (`sigma ≈ 1.0`).
        for k in 0..n_components {
            l1.b[k] = 0.0;
            let mut v = vec![0.0; dim];
            if k < 4 && dim >= 2 {
                // First 4 components start on orthogonal +/- corners of the leading 2D plane so
                // 2-mode and 4-mode symmetries separate cleanly from epoch 0.
                v[0] = if k % 2 == 0 { 1.0 } else { -1.0 };
                v[1] = if k / 2 == 0 { 1.0 } else { -1.0 };
                for j in 2..dim {
                    v[j] = 0.25 * rng.normal_f64();
                }
            } else {
                for j in 0..dim {
                    v[j] = rng.normal_f64();
                }
            }
            let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-6);
            let mu_off = n_components + k * dim;
            let ls_off = n_components + n_components * dim + k * dim;
            for j in 0..dim {
                l1.b[mu_off + j] = v[j] / norm;
                l1.b[ls_off + j] = GMM_RAW_LS_INIT_BIAS;
            }
        }

        Ok(Self {
            cond_dim,
            dim,
            n_components,
            hidden_dim: h,
            base_df,
            l0,
            l1,
        })
    }

    #[inline]
    fn base_const_term(&self) -> f64 {
        let d = self.dim as f64;
        match self.base_df {
            Some(df) => lgamma(f64::midpoint(df, d)) - lgamma(0.5 * df) - 0.5 * d * (df * PI).ln(),
            None => -d * HALF_LN_2PI,
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        self.l0.param_count() + self.l1.param_count()
    }

    pub(crate) fn append_params(&self, dst: &mut Vec<f64>) {
        self.l0.append_params(dst);
        self.l1.append_params(dst);
    }

    pub(crate) fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        self.l0.load_params(src, offset);
        self.l1.load_params(src, offset);
    }

    pub(crate) fn adam_step(
        &mut self,
        grads: &ConditionalGmmGrads,
        adam: &mut AdamState,
        offset: &mut usize,
        step: AdamStep,
    ) {
        self.l0.adam_step(&grads.gw0, &grads.gb0, adam, offset, step);
        self.l1.adam_step(&grads.gw1, &grads.gb1, adam, offset, step);
    }

    /// Evaluate raw GMM parameters `[K * (1 + 2 * dim)]` for a single conditioning summary.
    pub(crate) fn eval_raw_single(&self, cond: &[f64]) -> Vec<f64> {
        let mut z0 = vec![0.0; self.hidden_dim];
        let mut h0 = vec![0.0; self.hidden_dim];
        self.l0.forward(cond, &mut z0);
        for i in 0..self.hidden_dim {
            h0[i] = silu(z0[i]);
        }
        let mut raw = vec![0.0; self.n_components * (1 + 2 * self.dim)];
        self.l1.forward(&h0, &mut raw);
        raw
    }

    /// Evaluate exact normalized `log p_Z(z | raw)` from precomputed raw parameters.
    #[inline]
    pub(crate) fn log_prob_from_raw(&self, z: &[f64], raw: &[f64]) -> f64 {
        let k_n = self.n_components;
        let d = self.dim;
        let logits = &raw[..k_n];
        let lse_pi = log_sum_exp(logits);
        let const_term = self.base_const_term();
        let mut log_c = [f64::NEG_INFINITY; 12];
        for k in 0..k_n {
            let mu = &raw[k_n + k * d..k_n + (k + 1) * d];
            let raw_ls = &raw[k_n + k_n * d + k * d..k_n + k_n * d + (k + 1) * d];
            let mut sum_ls = 0.0;
            let mut q = 0.0;
            for j in 0..d {
                let (ls, _) = gmm_bound_log_std(raw_ls[j]);
                let e = (z[j] - mu[j]) * (-ls).exp();
                sum_ls += ls;
                q += e * e;
            }
            let kernel = match self.base_df {
                Some(df) => -0.5 * (df + d as f64) * (1.0 + q / df).ln(),
                None => -0.5 * q,
            };
            log_c[k] = (logits[k] - lse_pi) + const_term - sum_ls + kernel;
        }
        log_sum_exp(&log_c[..k_n])
    }

    /// Exact single-pass base draw `z ~ p_Z(. | raw)` using precomputed raw parameters.
    pub(crate) fn sample_z_from_raw(&self, raw: &[f64], rng: &mut Substream, z_out: &mut [f64]) {
        let k_n = self.n_components;
        let d = self.dim;
        let logits = &raw[..k_n];
        let lse_pi = log_sum_exp(logits);
        let mut probs = [0.0; 12];
        for k in 0..k_n {
            probs[k] = (logits[k] - lse_pi).exp();
        }
        let k = sample_categorical(&probs[..k_n], rng);
        let mu = &raw[k_n + k * d..k_n + (k + 1) * d];
        let raw_ls = &raw[k_n + k_n * d + k * d..k_n + k_n * d + (k + 1) * d];
        match self.base_df {
            Some(df) => {
                sample_standard_t(df, rng, &mut z_out[..d]);
                for j in 0..d {
                    let (ls, _) = gmm_bound_log_std(raw_ls[j]);
                    z_out[j] = mu[j] + ls.exp() * z_out[j];
                }
            }
            None => {
                for j in 0..d {
                    let (ls, _) = gmm_bound_log_std(raw_ls[j]);
                    z_out[j] = mu[j] + ls.exp() * rng.normal_f64();
                }
            }
        }
    }

    /// Batched `log p_Z(z_i | cond_i)` for `n` paired rows.
    pub(crate) fn log_prob_pairs_batch(
        &self,
        zs: &[f64],
        conds: &[f64],
        n: usize,
        out: &mut [f64],
    ) {
        if n == 0 {
            return;
        }
        let h = self.hidden_dim;
        let out_dim = self.n_components * (1 + 2 * self.dim);
        let mut z0 = vec![0.0; n * h];
        let mut h0 = vec![0.0; n * h];
        let mut raw = vec![0.0; n * out_dim];
        self.l0.forward_batch_blocked(conds, n, &mut z0);
        for i in 0..(n * h) {
            h0[i] = silu(z0[i]);
        }
        self.l1.forward_batch_blocked(&h0, n, &mut raw);
        for i in 0..n {
            out[i] = self.log_prob_from_raw(
                &zs[i * self.dim..(i + 1) * self.dim],
                &raw[i * out_dim..(i + 1) * out_dim],
            );
        }
    }

    /// Batched forward + exact reverse-mode backward of
    /// `L_base = -(1/B) sum_b log p_Z(z_b | s_b) - usage_reg_beta * sum_k ln(r_bar_k + 1e-6)`.
    ///
    /// Writes `d_z_out = dL_base / dz`, accumulates parameter gradients into `grads`, and optionally
    /// accumulates `dL_base / d(cond)` into `d_cond_out`. Returns total batch loss `L_base`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn forward_backward_batch_accum(
        &self,
        zs: &[f64],
        conds: &[f64],
        batch: usize,
        usage_reg_beta: f64,
        ws: &mut ConditionalGmmWorkspace,
        grads: &mut ConditionalGmmGrads,
        d_z_out: &mut [f64],
        mut d_cond_out: Option<&mut [f64]>,
    ) -> f64 {
        if batch == 0 {
            return 0.0;
        }
        let k_n = self.n_components;
        let d = self.dim;
        let h = self.hidden_dim;
        let out_dim = k_n * (1 + 2 * d);
        let nh = batch * h;

        ws.z0.resize(nh, 0.0);
        ws.h0.resize(nh, 0.0);
        ws.raw.resize(batch * out_dim, 0.0);
        ws.d_raw.resize(batch * out_dim, 0.0);
        ws.d_h0.resize(nh, 0.0);
        ws.d_z0.resize(nh, 0.0);
        ws.d_cond.resize(batch * self.cond_dim, 0.0);

        self.l0.forward_batch(conds, batch, &mut ws.z0[..nh]);
        for i in 0..nh {
            ws.h0[i] = silu(ws.z0[i]);
        }
        self.l1
            .forward_batch(&ws.h0[..nh], batch, &mut ws.raw[..batch * out_dim]);

        let inv_b = 1.0 / (batch as f64);
        let const_term = self.base_const_term();

        // Pass 1: compute per-sample responsibilities `r[b, k]`, `q[b, k]`, NLL, and batch-mean `r_bar[k]`.
        let mut resp = vec![0.0; batch * k_n];
        let mut pis = vec![0.0; batch * k_n];
        let mut q_buf = vec![0.0; batch * k_n];
        let mut r_bar = [0.0; 12];
        let mut nll_sum = 0.0;
        for b in 0..batch {
            let z = &zs[b * d..(b + 1) * d];
            let raw_b = &ws.raw[b * out_dim..(b + 1) * out_dim];
            let logits = &raw_b[..k_n];
            let lse_pi = log_sum_exp(logits);
            let mut log_c = [f64::NEG_INFINITY; 12];
            for k in 0..k_n {
                let lpi = logits[k] - lse_pi;
                pis[b * k_n + k] = lpi.exp();
                let mu = &raw_b[k_n + k * d..k_n + (k + 1) * d];
                let raw_ls = &raw_b[k_n + k_n * d + k * d..k_n + k_n * d + (k + 1) * d];
                let mut sum_ls = 0.0;
                let mut q = 0.0;
                for j in 0..d {
                    let (ls, _) = gmm_bound_log_std(raw_ls[j]);
                    let e = (z[j] - mu[j]) * (-ls).exp();
                    sum_ls += ls;
                    q += e * e;
                }
                q_buf[b * k_n + k] = q;
                let kernel = match self.base_df {
                    Some(df) => -0.5 * (df + d as f64) * (1.0 + q / df).ln(),
                    None => -0.5 * q,
                };
                log_c[k] = lpi + const_term - sum_ls + kernel;
            }
            let lp = log_sum_exp(&log_c[..k_n]);
            nll_sum -= lp;
            for k in 0..k_n {
                let rk = (log_c[k] - lp).exp();
                resp[b * k_n + k] = rk;
                r_bar[k] += rk * inv_b;
            }
        }

        // Batch-averaged usage regularizer `R = -beta * sum_k ln(r_bar_k + 1e-6)`.
        let mut reg_loss = 0.0;
        let mut u_reg = [0.0; 12];
        if usage_reg_beta > 0.0 {
            for k in 0..k_n {
                reg_loss -= usage_reg_beta * (r_bar[k] + 1e-6).ln();
                u_reg[k] = -usage_reg_beta * inv_b / (r_bar[k] + 1e-6);
            }
        }

        // Pass 2: exact reverse-mode gradients wrt `z` and `raw`.
        d_z_out[..batch * d].fill(0.0);
        ws.d_raw[..batch * out_dim].fill(0.0);
        for b in 0..batch {
            let z = &zs[b * d..(b + 1) * d];
            let raw_b = &ws.raw[b * out_dim..(b + 1) * out_dim];
            let d_raw_b = &mut ws.d_raw[b * out_dim..(b + 1) * out_dim];
            let dz_b = &mut d_z_out[b * d..(b + 1) * d];
            let r_row = &resp[b * k_n..(b + 1) * k_n];
            let pi_row = &pis[b * k_n..(b + 1) * k_n];

            let mut r_dot_u = 0.0;
            if usage_reg_beta > 0.0 {
                for k in 0..k_n {
                    r_dot_u += r_row[k] * u_reg[k];
                }
            }

            for k in 0..k_n {
                let rk = r_row[k];
                let delta_k = if usage_reg_beta > 0.0 {
                    rk * (u_reg[k] - r_dot_u)
                } else {
                    0.0
                };
                // `w_eff = -dL / d(log_c_k)` (note `sum_k w_eff == inv_b`).
                let w_eff = inv_b * rk - delta_k;
                d_raw_b[k] = inv_b * pi_row[k] - w_eff;

                let t_scale = match self.base_df {
                    Some(df) => (df + d as f64) / (df + q_buf[b * k_n + k]),
                    None => 1.0,
                };
                let mu_off = k_n + k * d;
                let ls_off = k_n + k_n * d + k * d;
                for j in 0..d {
                    let (ls, dls_draw) = gmm_bound_log_std(raw_b[ls_off + j]);
                    let inv_sig = (-ls).exp();
                    let e = (z[j] - raw_b[mu_off + j]) * inv_sig;
                    let g_z = w_eff * t_scale * e * inv_sig;
                    dz_b[j] += g_z;
                    d_raw_b[mu_off + j] = -g_z;
                    d_raw_b[ls_off + j] = w_eff * (1.0 - t_scale * e * e) * dls_draw;
                }
            }
        }

        // Backprop through `l1 -> silu -> l0`.
        self.l1.backward_batch(
            &ws.h0[..nh],
            &ws.d_raw[..batch * out_dim],
            batch,
            &mut grads.gw1,
            &mut grads.gb1,
            &mut ws.d_h0[..nh],
        );
        for i in 0..nh {
            ws.d_z0[i] = ws.d_h0[i] * silu_deriv(ws.z0[i]);
        }
        self.l0.backward_batch(
            conds,
            &ws.d_z0[..nh],
            batch,
            &mut grads.gw0,
            &mut grads.gb0,
            &mut ws.d_cond[..batch * self.cond_dim],
        );

        if let Some(ref mut dc_all) = d_cond_out {
            for i in 0..(batch * self.cond_dim) {
                dc_all[i] += ws.d_cond[i];
            }
        }

        nll_sum * inv_b + reg_loss
    }
}

/// Linear warmup (up to 5 epochs) followed by cosine decay to `0.02 * lr_max`.
#[inline]
fn warmup_cosine_lr(epoch: usize, max_epochs: usize, lr_max: f64) -> f64 {
    if max_epochs <= 1 {
        return lr_max;
    }
    let lr_min = 0.02 * lr_max;
    let warmup = (max_epochs / 10).clamp(1, 5);
    if epoch < warmup {
        let frac = ((epoch + 1) as f64) / (warmup as f64);
        lr_min + (lr_max - lr_min) * frac
    } else {
        let denom = (max_epochs - warmup).max(1) as f64;
        let progress = ((epoch - warmup) as f64) / denom;
        lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (PI * progress).cos())
    }
}

/// Deterministic internal train / early-stopping split strictly inside the training partition.
fn build_internal_split(n: usize, rng: &mut Substream) -> (Vec<usize>, Vec<usize>) {
    let mut perm: Vec<usize> = (0..n).collect();
    shuffle_indices(&mut perm, rng);
    if n < 48 {
        return (perm, Vec::new());
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n_es = (((n as f64) * 0.12).round() as usize).clamp(6, n / 4);
    let es = perm.split_off(n - n_es);
    (perm, es)
}

/// Deterministic alternating permutation & inverse permutation for block `blk_idx`.
fn make_block_permutation(dim: usize, blk_idx: usize) -> (Vec<usize>, Vec<usize>) {
    let shift = (blk_idx / 2) % dim.max(1);
    let perm: Vec<usize> = if blk_idx.is_multiple_of(2) {
        (0..dim).map(|k| (k + shift) % dim).collect()
    } else {
        (0..dim).map(|k| dim - 1 - ((k + shift) % dim)).collect()
    };
    let mut inv_perm = vec![0_usize; dim];
    for (k, &orig) in perm.iter().enumerate() {
        inv_perm[orig] = k;
    }
    (perm, inv_perm)
}

/// Binary autoregressive masks for a 2-hidden-layer residual MADE `ResMlp`.
///
/// Hidden unit `i` receives degree `deg(i) = i % dim`:
/// - `l0` (`[h, dim + cond_dim]`): `x_j -> h_i` allowed iff `j < deg(i)`; `s_c -> h_i` ALWAYS allowed.
/// - `l1` (`[h, h]`): `h_i -> h_o` allowed iff `deg(i) <= deg(o)` (matching residual skip `h1 = h0 + silu(z1)`).
/// - `l2` (`[dim * per_dim, h]`): `h_i -> out_{k,p}` allowed iff `deg(i) <= k`.
///
/// Any path `x_j -> h_i -> h_o -> out_k` satisfies `j < deg(i) <= deg(o) <= k => j < k` strictly.
/// Units with `deg(i) == 0` receive full `s` and zero `x`, guaranteeing nonlinear summary
/// conditioning on `k = 0` as well as all `k >= 1`.
#[derive(Clone, Debug)]
pub(crate) struct MadeMasks {
    m0: Vec<f64>,
    m1: Vec<f64>,
    m2: Vec<f64>,
}

impl MadeMasks {
    pub(crate) fn build(dim: usize, cond_dim: usize, hidden_dim: usize, per_dim: usize) -> Self {
        let in_dim = dim + cond_dim;
        let out_dim = dim * per_dim;
        let mut m0 = vec![0.0; hidden_dim * in_dim];
        for i in 0..hidden_dim {
            let deg_i = i % dim;
            let row = &mut m0[i * in_dim..(i + 1) * in_dim];
            for j in 0..deg_i {
                row[j] = 1.0;
            }
            for j in dim..in_dim {
                row[j] = 1.0;
            }
        }
        let mut m1 = vec![0.0; hidden_dim * hidden_dim];
        for o in 0..hidden_dim {
            let deg_o = o % dim;
            let row = &mut m1[o * hidden_dim..(o + 1) * hidden_dim];
            for i in 0..hidden_dim {
                if (i % dim) <= deg_o {
                    row[i] = 1.0;
                }
            }
        }
        let mut m2 = vec![0.0; out_dim * hidden_dim];
        for k in 0..dim {
            for p in 0..per_dim {
                let row = &mut m2[(k * per_dim + p) * hidden_dim..(k * per_dim + p + 1) * hidden_dim];
                for i in 0..hidden_dim {
                    if (i % dim) <= k {
                        row[i] = 1.0;
                    }
                }
            }
        }
        Self { m0, m1, m2 }
    }

    #[inline]
    fn apply_to_net(&self, net: &mut ResMlp) {
        for (w, &m) in net.l0.w.iter_mut().zip(&self.m0) {
            *w *= m;
        }
        for (w, &m) in net.l1.w.iter_mut().zip(&self.m1) {
            *w *= m;
        }
        for (w, &m) in net.l2.w.iter_mut().zip(&self.m2) {
            *w *= m;
        }
    }

    #[inline]
    fn apply_to_grads(&self, grads: &mut ResMlpGrads) {
        for (g, &m) in grads.gw0.iter_mut().zip(&self.m0) {
            *g *= m;
        }
        for (g, &m) in grads.gw1.iter_mut().zip(&self.m1) {
            *g *= m;
        }
        for (g, &m) in grads.gw2.iter_mut().zip(&self.m2) {
            *g *= m;
        }
    }
}

/// One masked-autoregressive RQS block (`perm` + masked `ResMlp`).
///
/// Masked entries of `net.{l0,l1,l2}.w` are identically `0.0` at all times, so serialized JSON
/// stays compact without duplicating mask buffers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct MadeRqsBlock {
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    net: ResMlp,
}

/// Multi-block stack of [`MadeRqsBlock`]s with exact batched forward, backward, and inverse.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct MafRqsStack {
    dim: usize,
    cond_dim: usize,
    n_bins: usize,
    bound: f64,
    hidden_dim: usize,
    blocks: Vec<MadeRqsBlock>,
}

struct MafBlockWorkspace {
    x_perm: Vec<f64>,
    made_in: Vec<f64>,
    raw: Vec<f64>,
    mlp_ws: ResMlpBatchWorkspace,
}

pub(crate) struct MafRqsStackWorkspace {
    cur_x: Vec<f64>,
    next_x: Vec<f64>,
    d_y: Vec<f64>,
    d_x_perm: Vec<f64>,
    d_raw: Vec<f64>,
    d_made_in: Vec<f64>,
    blocks: Vec<MafBlockWorkspace>,
}

impl MafRqsStackWorkspace {
    pub(crate) fn new(stack: &MafRqsStack) -> Self {
        let blocks = stack
            .blocks
            .iter()
            .map(|_| MafBlockWorkspace {
                x_perm: Vec::new(),
                made_in: Vec::new(),
                raw: Vec::new(),
                mlp_ws: ResMlpBatchWorkspace::new(),
            })
            .collect();
        Self {
            cur_x: Vec::new(),
            next_x: Vec::new(),
            d_y: Vec::new(),
            d_x_perm: Vec::new(),
            d_raw: Vec::new(),
            d_made_in: Vec::new(),
            blocks,
        }
    }
}

pub(crate) struct MafRqsStackGrads {
    blocks: Vec<ResMlpGrads>,
}

impl MafRqsStackGrads {
    pub(crate) fn zeros_like(stack: &MafRqsStack) -> Self {
        Self {
            blocks: stack
                .blocks
                .iter()
                .map(|b| ResMlpGrads::zeros_like(&b.net))
                .collect(),
        }
    }

    pub(crate) fn zero(&mut self) {
        for g in &mut self.blocks {
            g.zero();
        }
    }

    pub(crate) fn grad_sq_norm(&self) -> f64 {
        self.blocks.iter().map(ResMlpGrads::grad_sq_norm).sum()
    }
}

impl MafRqsStack {
    pub(crate) fn new(
        dim: usize,
        cond_dim: usize,
        n_blocks: usize,
        n_bins: usize,
        bound: f64,
        hidden_dim: usize,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if dim == 0 || cond_dim == 0 || n_blocks == 0 || hidden_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "MafRqsStack dimensions and n_blocks must be positive".to_owned(),
            });
        }
        if !(2..=RQS_MAX_BINS).contains(&n_bins) {
            return Err(SbiError::InvalidConfig {
                detail: format!("MafRqsStack n_bins must be in 2..={RQS_MAX_BINS}, got {n_bins}"),
            });
        }
        if !bound.is_finite() || bound <= 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("MafRqsStack bound must be finite > 0, got {bound}"),
            });
        }
        // Guarantee at least 4 hidden units per autoregressive degree bucket.
        let eff_hidden = hidden_dim.max(4 * dim);
        let per_dim = rqs_params_per_dim(n_bins);
        let masks = MadeMasks::build(dim, cond_dim, eff_hidden, per_dim);
        let in_dim = dim + cond_dim;
        let out_dim = dim * per_dim;

        let mut blocks = Vec::with_capacity(n_blocks);
        for b_idx in 0..n_blocks {
            let (perm, inv_perm) = make_block_permutation(dim, b_idx);
            let mut net = ResMlp::new(in_dim, eff_hidden, out_dim, 0.0, rng);
            masks.apply_to_net(&mut net);
            blocks.push(MadeRqsBlock {
                perm,
                inv_perm,
                net,
            });
        }

        Ok(Self {
            dim,
            cond_dim,
            n_bins,
            bound,
            hidden_dim: eff_hidden,
            blocks,
        })
    }

    fn masks(&self) -> MadeMasks {
        MadeMasks::build(
            self.dim,
            self.cond_dim,
            self.hidden_dim,
            rqs_params_per_dim(self.n_bins),
        )
    }

    pub(crate) fn param_count(&self) -> usize {
        self.blocks.iter().map(|b| b.net.param_count()).sum()
    }

    pub(crate) fn append_params(&self, dst: &mut Vec<f64>) {
        for blk in &self.blocks {
            blk.net.append_params(dst);
        }
    }

    pub(crate) fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        for blk in &mut self.blocks {
            blk.net.load_params(src, offset);
        }
    }

    pub(crate) fn adam_step(
        &mut self,
        grads: &MafRqsStackGrads,
        adam: &mut AdamState,
        offset: &mut usize,
        step: AdamStep,
        masks: &MadeMasks,
    ) {
        for (blk, g) in self.blocks.iter_mut().zip(&grads.blocks) {
            blk.net.adam_step(g, adam, offset, step);
            masks.apply_to_net(&mut blk.net);
        }
    }

    /// Evaluate the raw spline parameters of block `blk_idx` at `(x_perm, cond)` (used by tests to
    /// verify exact lower-triangularity and summary conditioning on coordinate `0`).
    #[cfg(test)]
    pub(crate) fn eval_block_raw(&self, blk_idx: usize, x_perm: &[f64], cond: &[f64]) -> Vec<f64> {
        let in_dim = self.dim + self.cond_dim;
        let out_dim = self.dim * rqs_params_per_dim(self.n_bins);
        let mut inp = vec![0.0; in_dim];
        inp[..self.dim].copy_from_slice(x_perm);
        inp[self.dim..in_dim].copy_from_slice(cond);
        let mut raw = vec![0.0; out_dim];
        self.blocks[blk_idx].net.forward(&inp, &mut raw);
        raw
    }

    /// Single-point forward transform `x -> (z, log |det dz/dx|)`.
    pub(crate) fn forward_single(&self, x: &[f64], cond: &[f64], z_out: &mut [f64]) -> f64 {
        let d = self.dim;
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        let mut cur = x.to_vec();
        let mut next = vec![0.0; d];
        let mut inp = vec![0.0; in_dim];
        let mut raw = vec![0.0; out_dim];
        inp[d..in_dim].copy_from_slice(cond);
        let mut log_det = 0.0;

        for blk in &self.blocks {
            for k in 0..d {
                inp[k] = cur[blk.perm[k]];
            }
            blk.net.forward(&inp, &mut raw);
            for k in 0..d {
                let slice = &raw[k * per_dim..(k + 1) * per_dim];
                let (y, ld) = rqs_forward_1d(inp[k], slice, self.n_bins, self.bound);
                next[k] = y;
                log_det += ld;
            }
            core::mem::swap(&mut cur, &mut next);
        }
        z_out.copy_from_slice(&cur);
        log_det
    }

    /// Single-point exact inverse transform `z -> (x, log |det dx/dz|)`.
    pub(crate) fn inverse_single(&self, z: &[f64], cond: &[f64], x_out: &mut [f64]) -> f64 {
        let d = self.dim;
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        let mut cur = z.to_vec();
        let mut prev = vec![0.0; d];
        let mut inp = vec![0.0; in_dim];
        let mut raw = vec![0.0; out_dim];
        inp[d..in_dim].copy_from_slice(cond);
        let mut log_det = 0.0;

        for blk in self.blocks.iter().rev() {
            inp[..d].fill(0.0);
            for k in 0..d {
                blk.net.forward(&inp, &mut raw);
                let slice = &raw[k * per_dim..(k + 1) * per_dim];
                let (x_val, ld_inv) = rqs_inverse_1d(cur[k], slice, self.n_bins, self.bound);
                inp[k] = x_val;
                log_det += ld_inv;
            }
            for k in 0..d {
                prev[blk.perm[k]] = inp[k];
            }
            core::mem::swap(&mut cur, &mut prev);
        }
        x_out.copy_from_slice(&cur);
        log_det
    }

    /// Batched forward transform `x -> (z, log_det)` with per-row conditioning `cond: [batch, cond_dim]`.
    pub(crate) fn forward_batch(
        &self,
        x: &[f64],
        cond: &[f64],
        batch: usize,
        z_out: &mut [f64],
        log_det_out: &mut [f64],
    ) {
        let d = self.dim;
        log_det_out[..batch].fill(0.0);
        if batch == 0 {
            return;
        }
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        let mut cur_x = x[..batch * d].to_vec();
        let mut next_x = vec![0.0; batch * d];
        let mut made_in = vec![0.0; batch * in_dim];
        let mut raw = vec![0.0; batch * out_dim];
        let mut mlp_ws = ResMlpBatchWorkspace::new();

        for blk in &self.blocks {
            for b in 0..batch {
                let cx = &cur_x[b * d..(b + 1) * d];
                let mi = &mut made_in[b * in_dim..(b + 1) * in_dim];
                for k in 0..d {
                    mi[k] = cx[blk.perm[k]];
                }
                mi[d..in_dim]
                    .copy_from_slice(&cond[b * self.cond_dim..(b + 1) * self.cond_dim]);
            }
            blk.net
                .forward_batch_blocked(&made_in, batch, &mut raw, &mut mlp_ws);
            for b in 0..batch {
                let mi = &made_in[b * in_dim..(b + 1) * in_dim];
                let nx = &mut next_x[b * d..(b + 1) * d];
                let raw_row = &raw[b * out_dim..(b + 1) * out_dim];
                let mut ld_b = 0.0;
                for k in 0..d {
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (y, ld) = rqs_forward_1d(mi[k], slice, self.n_bins, self.bound);
                    nx[k] = y;
                    ld_b += ld;
                }
                log_det_out[b] += ld_b;
            }
            core::mem::swap(&mut cur_x, &mut next_x);
        }
        z_out[..batch * d].copy_from_slice(&cur_x[..batch * d]);
    }

    /// Batched forward transform when all `batch` points share a fixed `cond_single`.
    pub(crate) fn forward_batch_const_cond(
        &self,
        x: &[f64],
        cond_single: &[f64],
        batch: usize,
        z_out: &mut [f64],
        log_det_out: &mut [f64],
    ) {
        let d = self.dim;
        log_det_out[..batch].fill(0.0);
        if batch == 0 {
            return;
        }
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        let mut cur_x = x[..batch * d].to_vec();
        let mut next_x = vec![0.0; batch * d];
        let mut made_in = vec![0.0; batch * in_dim];
        let mut raw = vec![0.0; batch * out_dim];
        let mut mlp_ws = ResMlpBatchWorkspace::new();

        for blk in &self.blocks {
            for b in 0..batch {
                let cx = &cur_x[b * d..(b + 1) * d];
                let mi = &mut made_in[b * in_dim..(b + 1) * in_dim];
                for k in 0..d {
                    mi[k] = cx[blk.perm[k]];
                }
                mi[d..in_dim].copy_from_slice(cond_single);
            }
            blk.net
                .forward_batch_blocked(&made_in, batch, &mut raw, &mut mlp_ws);
            for b in 0..batch {
                let mi = &made_in[b * in_dim..(b + 1) * in_dim];
                let nx = &mut next_x[b * d..(b + 1) * d];
                let raw_row = &raw[b * out_dim..(b + 1) * out_dim];
                let mut ld_b = 0.0;
                for k in 0..d {
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (y, ld) = rqs_forward_1d(mi[k], slice, self.n_bins, self.bound);
                    nx[k] = y;
                    ld_b += ld;
                }
                log_det_out[b] += ld_b;
            }
            core::mem::swap(&mut cur_x, &mut next_x);
        }
        z_out[..batch * d].copy_from_slice(&cur_x[..batch * d]);
    }

    /// Batched exact inverse `z -> (x, log |det dx/dz|)` when all `batch` points share `cond_single`.
    pub(crate) fn inverse_batch_const_cond(
        &self,
        z: &[f64],
        cond_single: &[f64],
        batch: usize,
        x_out: &mut [f64],
        log_det_out: &mut [f64],
    ) {
        let d = self.dim;
        log_det_out[..batch].fill(0.0);
        if batch == 0 {
            return;
        }
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        let mut cur = z[..batch * d].to_vec();
        let mut prev = vec![0.0; batch * d];
        let mut made_in = vec![0.0; batch * in_dim];
        let mut raw = vec![0.0; batch * out_dim];
        let mut mlp_ws = ResMlpBatchWorkspace::new();

        for blk in self.blocks.iter().rev() {
            for b in 0..batch {
                let mi = &mut made_in[b * in_dim..(b + 1) * in_dim];
                mi[..d].fill(0.0);
                mi[d..in_dim].copy_from_slice(cond_single);
            }
            for k in 0..d {
                blk.net
                    .forward_batch_blocked(&made_in, batch, &mut raw, &mut mlp_ws);
                for b in 0..batch {
                    let raw_row = &raw[b * out_dim..(b + 1) * out_dim];
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (x_val, ld_inv) =
                        rqs_inverse_1d(cur[b * d + k], slice, self.n_bins, self.bound);
                    made_in[b * in_dim + k] = x_val;
                    log_det_out[b] += ld_inv;
                }
            }
            for b in 0..batch {
                let mi = &made_in[b * in_dim..(b + 1) * in_dim];
                let pr = &mut prev[b * d..(b + 1) * d];
                for k in 0..d {
                    pr[blk.perm[k]] = mi[k];
                }
            }
            core::mem::swap(&mut cur, &mut prev);
        }
        x_out[..batch * d].copy_from_slice(&cur[..batch * d]);
    }

    /// Batched forward pass caching activations for backward (`x: [B, d]`, `cond: [B, cond_dim]`).
    pub(crate) fn forward_batch_cached(
        &self,
        x: &[f64],
        cond: &[f64],
        batch: usize,
        z_out: &mut [f64],
        log_det_out: &mut [f64],
        ws: &mut MafRqsStackWorkspace,
    ) {
        let d = self.dim;
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        log_det_out[..batch].fill(0.0);
        if batch == 0 {
            return;
        }
        if ws.cur_x.len() < batch * d {
            ws.cur_x.resize(batch * d, 0.0);
            ws.next_x.resize(batch * d, 0.0);
        }
        ws.cur_x[..batch * d].copy_from_slice(&x[..batch * d]);

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let cache = &mut ws.blocks[blk_idx];
            if cache.x_perm.len() < batch * d {
                cache.x_perm.resize(batch * d, 0.0);
            }
            if cache.made_in.len() < batch * in_dim {
                cache.made_in.resize(batch * in_dim, 0.0);
            }
            if cache.raw.len() < batch * out_dim {
                cache.raw.resize(batch * out_dim, 0.0);
            }

            for b in 0..batch {
                let cx = &ws.cur_x[b * d..(b + 1) * d];
                let xp = &mut cache.x_perm[b * d..(b + 1) * d];
                let mi = &mut cache.made_in[b * in_dim..(b + 1) * in_dim];
                for k in 0..d {
                    let v = cx[blk.perm[k]];
                    xp[k] = v;
                    mi[k] = v;
                }
                mi[d..in_dim]
                    .copy_from_slice(&cond[b * self.cond_dim..(b + 1) * self.cond_dim]);
            }

            blk.net.forward_batch_cached(
                &cache.made_in[..batch * in_dim],
                batch,
                &mut cache.raw[..batch * out_dim],
                &mut cache.mlp_ws,
            );

            for b in 0..batch {
                let xp = &cache.x_perm[b * d..(b + 1) * d];
                let nx = &mut ws.next_x[b * d..(b + 1) * d];
                let raw_row = &cache.raw[b * out_dim..(b + 1) * out_dim];
                let mut ld_b = 0.0;
                for k in 0..d {
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (y, ld) = rqs_forward_1d(xp[k], slice, self.n_bins, self.bound);
                    nx[k] = y;
                    ld_b += ld;
                }
                log_det_out[b] += ld_b;
            }
            core::mem::swap(&mut ws.cur_x, &mut ws.next_x);
        }

        z_out[..batch * d].copy_from_slice(&ws.cur_x[..batch * d]);
    }

    /// Batched backward pass accumulating masked parameter gradients into `grads`, writing
    /// `d_x_out = dL/dx`, and optionally accumulating `dL/d(cond)` into `d_cond_out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_batch_accum(
        &self,
        d_z: &[f64],
        d_log_det: &[f64],
        batch: usize,
        masks: &MadeMasks,
        ws: &mut MafRqsStackWorkspace,
        grads: &mut MafRqsStackGrads,
        d_x_out: &mut [f64],
        mut d_cond_out: Option<&mut [f64]>,
    ) {
        if batch == 0 {
            return;
        }
        let d = self.dim;
        let in_dim = d + self.cond_dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let out_dim = d * per_dim;
        if ws.d_y.len() < batch * d {
            ws.d_y.resize(batch * d, 0.0);
            ws.d_x_perm.resize(batch * d, 0.0);
        }
        if ws.d_raw.len() < batch * out_dim {
            ws.d_raw.resize(batch * out_dim, 0.0);
        }
        if ws.d_made_in.len() < batch * in_dim {
            ws.d_made_in.resize(batch * in_dim, 0.0);
        }
        ws.d_y[..batch * d].copy_from_slice(&d_z[..batch * d]);

        for blk_idx in (0..self.blocks.len()).rev() {
            let blk = &self.blocks[blk_idx];
            let cache = &mut ws.blocks[blk_idx];

            for b in 0..batch {
                let xp = &cache.x_perm[b * d..(b + 1) * d];
                let dy_row = &ws.d_y[b * d..(b + 1) * d];
                let dxp = &mut ws.d_x_perm[b * d..(b + 1) * d];
                let raw_row = &cache.raw[b * out_dim..(b + 1) * out_dim];
                let d_raw_row = &mut ws.d_raw[b * out_dim..(b + 1) * out_dim];
                let d_ld = d_log_det[b];
                for k in 0..d {
                    let raw_slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let d_raw_slice = &mut d_raw_row[k * per_dim..(k + 1) * per_dim];
                    dxp[k] = rqs_backward_1d(
                        xp[k],
                        raw_slice,
                        self.n_bins,
                        self.bound,
                        dy_row[k],
                        d_ld,
                        d_raw_slice,
                    );
                }
            }

            blk.net.backward_batch_accum(
                &cache.made_in[..batch * in_dim],
                &ws.d_raw[..batch * out_dim],
                batch,
                &mut cache.mlp_ws,
                &mut grads.blocks[blk_idx],
                &mut ws.d_made_in[..batch * in_dim],
            );
            masks.apply_to_grads(&mut grads.blocks[blk_idx]);

            for b in 0..batch {
                let dmi = &ws.d_made_in[b * in_dim..(b + 1) * in_dim];
                let dxp = &mut ws.d_x_perm[b * d..(b + 1) * d];
                for k in 0..d {
                    dxp[k] += dmi[k];
                }
                if let Some(ref mut dc_all) = d_cond_out {
                    let dc = &mut dc_all[b * self.cond_dim..(b + 1) * self.cond_dim];
                    for c in 0..self.cond_dim {
                        dc[c] += dmi[d + c];
                    }
                }
                let dy_next = &mut ws.d_y[b * d..(b + 1) * d];
                for k in 0..d {
                    dy_next[blk.perm[k]] = dxp[k];
                }
            }
        }

        d_x_out[..batch * d].copy_from_slice(&ws.d_y[..batch * d]);
    }
}

/// Configuration for [`MaskedAutoregressiveRqs`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaskedAutoregressiveRqsConfig {
    /// Number of alternating MADE-RQS blocks (`>= 2`, recommended `4..=6`).
    pub n_blocks: usize,
    /// Number of RQS spline bins per coordinate (`2..=16`, recommended `12`).
    pub n_bins: usize,
    /// Spline domain bound `[-bound, bound]` (`default = 5.0`).
    pub bound: f64,
    /// Optional Student-$t$ base degrees of freedom (`None` = standard normal; ignored when `n_base_components >= 2`).
    pub base_df: Option<f64>,
    /// Number of latent base mixture components (`1` = unimodal Normal/Student-$t$, `2..=12` = conditional diagonal GMM base).
    pub n_base_components: usize,
    /// Hidden width of each MADE `ResMlp` (floored to `>= 4 * dim`).
    pub hidden_dim: usize,
    /// Maximum training epochs.
    pub max_epochs: usize,
    /// Mini-batch size.
    pub batch_size: usize,
    /// Peak `AdamW` learning rate.
    pub learning_rate: f64,
    /// Weight decay coefficient.
    pub weight_decay: f64,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for MaskedAutoregressiveRqsConfig {
    fn default() -> Self {
        Self {
            n_blocks: 4,
            n_bins: 12,
            bound: 5.0,
            base_df: Some(7.0),
            n_base_components: 1,
            hidden_dim: 64,
            max_epochs: 115,
            batch_size: 64,
            learning_rate: 3e-3,
            weight_decay: 5e-3,
            seed: 42,
        }
    }
}

/// Masked Autoregressive Rational-Quadratic Spline Flow (`MAF-RQS`) density head in whitened
/// `u`-space (`NormalizedPosterior`: exact tractable `log_prob_u` and exact inverse `sample_u`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaskedAutoregressiveRqs {
    summary_dim: usize,
    dim: usize,
    base_df: Option<f64>,
    #[serde(default)]
    base_gmm: Option<ConditionalGmmBase>,
    flow: MafRqsStack,
}

impl MaskedAutoregressiveRqs {
    /// Construct an untrained [`MaskedAutoregressiveRqs`] (useful for Jacobian & unit checks).
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] on invalid dimensions or hyperparameters.
    pub fn new(
        summary_dim: usize,
        dim: usize,
        cfg: &MaskedAutoregressiveRqsConfig,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if let Some(df) = cfg.base_df
            && (!df.is_finite() || df <= 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "MaskedAutoregressiveRqs base_df must be finite > 0, got {df}"
                ),
            });
        }
        let base_gmm = if cfg.n_base_components >= 2 {
            let gmm_h = (cfg.hidden_dim / 2).clamp(24, 48);
            Some(ConditionalGmmBase::new(
                summary_dim,
                dim,
                cfg.n_base_components,
                gmm_h,
                cfg.base_df,
                rng,
            )?)
        } else {
            None
        };
        let flow = MafRqsStack::new(
            dim,
            summary_dim,
            cfg.n_blocks,
            cfg.n_bins,
            cfg.bound,
            cfg.hidden_dim,
            rng,
        )?;
        Ok(Self {
            summary_dim,
            dim,
            base_df: cfg.base_df,
            base_gmm,
            flow,
        })
    }

    /// Whether this flow uses a conditional diagonal-GMM latent base (`K >= 2`).
    #[must_use]
    pub const fn has_gmm_base(&self) -> bool {
        self.base_gmm.is_some()
    }

    /// Fit a [`MaskedAutoregressiveRqs`] by exact maximum likelihood on `(train_s, train_u)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions/hyperparameters are invalid or excessive optimizer steps
    /// are skipped due to non-finite gradients (`> 1%` skip guard).
    #[allow(clippy::too_many_lines)]
    pub fn fit(
        train_s: &[f64],
        train_u: &[f64],
        n_train: usize,
        summary_dim: usize,
        dim: usize,
        cfg: &MaskedAutoregressiveRqsConfig,
    ) -> Result<Self, SbiError> {
        if n_train < 2 {
            return Err(SbiError::InsufficientData {
                detail: "MaskedAutoregressiveRqs requires n_train >= 2".to_owned(),
            });
        }
        if train_s.len() != n_train * summary_dim || train_u.len() != n_train * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * dim,
                actual: train_u.len(),
            });
        }

        let mut rng = Substream::new(cfg.seed, PhaseDomain::Pilot, 0x4D41_4652, 0);
        let mut model = Self::new(summary_dim, dim, cfg, &mut rng)?;
        let masks = model.flow.masks();

        let (mut tr_idx, es_idx) = build_internal_split(n_train, &mut rng);
        let batch_size = cfg.batch_size.clamp(8, tr_idx.len().max(1));
        let max_epochs = cfg.max_epochs.max(1);
        let patience = (max_epochs / 5).clamp(10, 24);
        let reg_epochs = (max_epochs / 4).max(1);

        let gmm_param_cnt = model
            .base_gmm
            .as_ref()
            .map_or(0, ConditionalGmmBase::param_count);
        let total_params = gmm_param_cnt + model.flow.param_count();
        let mut adam = AdamState::new(total_params);
        let mut gmm_grads = model
            .base_gmm
            .as_ref()
            .map(ConditionalGmmGrads::zeros_like);
        let mut gmm_ws = ConditionalGmmWorkspace::default();
        let mut grads = MafRqsStackGrads::zeros_like(&model.flow);
        let mut ws = MafRqsStackWorkspace::new(&model.flow);
        let mut s_batch = vec![0.0; batch_size * summary_dim];
        let mut u_batch = vec![0.0; batch_size * dim];
        let mut z_batch = vec![0.0; batch_size * dim];
        let mut ld_batch = vec![0.0; batch_size];
        let mut d_z_batch = vec![0.0; batch_size * dim];
        let mut d_ld_batch = vec![0.0; batch_size];
        let mut d_u_unused = vec![0.0; batch_size * dim];

        let mut best_params = Vec::with_capacity(total_params);
        if let Some(g) = &model.base_gmm {
            g.append_params(&mut best_params);
        }
        model.flow.append_params(&mut best_params);
        let mut best_es_nll = if es_idx.is_empty() {
            f64::INFINITY
        } else {
            model.mean_nll_subset(train_s, train_u, &es_idx)
        };
        let mut epochs_no_improve = 0_usize;
        let mut total_steps = 0_usize;
        let mut skipped_steps = 0_usize;

        for epoch in 0..max_epochs {
            shuffle_indices(&mut tr_idx, &mut rng);
            let lr = warmup_cosine_lr(epoch, max_epochs, cfg.learning_rate);
            let usage_beta = if epoch < reg_epochs {
                GMM_USAGE_REG_INIT * (1.0 - (epoch as f64) / (reg_epochs as f64))
            } else {
                0.0
            };

            for chunk in tr_idx.chunks(batch_size) {
                let b_len = chunk.len();
                for (b, &idx) in chunk.iter().enumerate() {
                    s_batch[b * summary_dim..(b + 1) * summary_dim]
                        .copy_from_slice(&train_s[idx * summary_dim..(idx + 1) * summary_dim]);
                    u_batch[b * dim..(b + 1) * dim]
                        .copy_from_slice(&train_u[idx * dim..(idx + 1) * dim]);
                }

                model.flow.forward_batch_cached(
                    &u_batch[..b_len * dim],
                    &s_batch[..b_len * summary_dim],
                    b_len,
                    &mut z_batch[..b_len * dim],
                    &mut ld_batch[..b_len],
                    &mut ws,
                );

                let inv_b = 1.0 / (b_len as f64);
                for b in 0..b_len {
                    d_ld_batch[b] = -inv_b;
                }

                if let (Some(gmm), Some(gg)) = (&model.base_gmm, &mut gmm_grads) {
                    gg.zero();
                    let _ = gmm.forward_backward_batch_accum(
                        &z_batch[..b_len * dim],
                        &s_batch[..b_len * summary_dim],
                        b_len,
                        usage_beta,
                        &mut gmm_ws,
                        gg,
                        &mut d_z_batch[..b_len * dim],
                        None,
                    );
                } else {
                    let d_f = dim as f64;
                    for b in 0..b_len {
                        let z = &z_batch[b * dim..(b + 1) * dim];
                        let dz = &mut d_z_batch[b * dim..(b + 1) * dim];
                        let coeff = match model.base_df {
                            Some(df) => {
                                let sq: f64 = z.iter().map(|&v| v * v).sum();
                                inv_b * (df + d_f) / (df + sq)
                            }
                            None => inv_b,
                        };
                        for j in 0..dim {
                            dz[j] = coeff * z[j];
                        }
                    }
                }

                grads.zero();
                model.flow.backward_batch_accum(
                    &d_z_batch[..b_len * dim],
                    &d_ld_batch[..b_len],
                    b_len,
                    &masks,
                    &mut ws,
                    &mut grads,
                    &mut d_u_unused[..b_len * dim],
                    None,
                );

                total_steps += 1;
                let g_sq = grads.grad_sq_norm()
                    + gmm_grads
                        .as_ref()
                        .map_or(0.0, ConditionalGmmGrads::grad_sq_norm);
                if let Some(step) = adam.begin_step(g_sq, lr, cfg.weight_decay, 5.0) {
                    let mut off = 0;
                    if let (Some(gmm), Some(gg)) = (&mut model.base_gmm, &gmm_grads) {
                        gmm.adam_step(gg, &mut adam, &mut off, step);
                    }
                    model
                        .flow
                        .adam_step(&grads, &mut adam, &mut off, step, &masks);
                } else {
                    skipped_steps += 1;
                }
            }

            if !es_idx.is_empty() {
                let nll = model.mean_nll_subset(train_s, train_u, &es_idx);
                if nll.is_finite() && nll < best_es_nll - 1e-5 {
                    best_es_nll = nll;
                    best_params.clear();
                    if let Some(g) = &model.base_gmm {
                        g.append_params(&mut best_params);
                    }
                    model.flow.append_params(&mut best_params);
                    epochs_no_improve = 0;
                } else {
                    epochs_no_improve += 1;
                    if epochs_no_improve >= patience {
                        break;
                    }
                }
            }
        }

        if total_steps > 0 && skipped_steps * 100 > total_steps {
            return Err(SbiError::NumericalFailure {
                detail: format!(
                    "MaskedAutoregressiveRqs skipped {skipped_steps}/{total_steps} (>1%) Adam steps"
                ),
            });
        }

        if !es_idx.is_empty() {
            let mut off = 0;
            if let Some(g) = &mut model.base_gmm {
                g.load_params(&best_params, &mut off);
            }
            model.flow.load_params(&best_params, &mut off);
        }
        Ok(model)
    }

    fn base_log_prob_unimodal(&self, z: &[f64]) -> f64 {
        match self.base_df {
            Some(df) => log_pdf_standard_t(z, df),
            None => log_pdf_standard_normal(z),
        }
    }

    fn mean_nll_subset(&self, all_s: &[f64], all_u: &[f64], indices: &[usize]) -> f64 {
        let n = indices.len();
        if n == 0 {
            return f64::INFINITY;
        }
        let sd = self.summary_dim;
        let d = self.dim;
        let mut s_buf = vec![0.0; n * sd];
        let mut u_buf = vec![0.0; n * d];
        for (i, &idx) in indices.iter().enumerate() {
            s_buf[i * sd..(i + 1) * sd].copy_from_slice(&all_s[idx * sd..(idx + 1) * sd]);
            u_buf[i * d..(i + 1) * d].copy_from_slice(&all_u[idx * d..(idx + 1) * d]);
        }
        let mut lps = vec![0.0; n];
        self.log_prob_u_pairs_batch(&u_buf, &s_buf, n, &mut lps);
        let nll: f64 = lps.iter().map(|&lp| -lp).sum();
        nll / (n as f64)
    }

    /// Precompute raw conditional GMM base parameters for a single conditioning summary (if GMM base).
    pub(crate) fn eval_base_raw(&self, summary: &[f64]) -> Option<Vec<f64>> {
        self.base_gmm.as_ref().map(|g| g.eval_raw_single(summary))
    }

    /// Batched exact normalized `log q_u(u_i | s_i)` across `n` paired `(u_i, s_i)` rows.
    pub(crate) fn log_prob_u_pairs_batch(&self, us: &[f64], ss: &[f64], n: usize, out: &mut [f64]) {
        if n == 0 {
            return;
        }
        let d = self.dim;
        let mut zs = vec![0.0; n * d];
        let mut lds = vec![0.0; n];
        self.flow.forward_batch(us, ss, n, &mut zs, &mut lds);
        if let Some(gmm) = &self.base_gmm {
            let mut base_lps = vec![0.0; n];
            gmm.log_prob_pairs_batch(&zs, ss, n, &mut base_lps);
            for i in 0..n {
                out[i] = base_lps[i] + lds[i];
            }
        } else {
            for i in 0..n {
                out[i] = self.base_log_prob_unimodal(&zs[i * d..(i + 1) * d]) + lds[i];
            }
        }
    }

    /// Batched exact normalized `log q_u(u_i | summary)` for `n` points sharing a fixed `summary`.
    pub fn log_prob_u_batch(&self, us: &[f64], summary: &[f64], n: usize, out: &mut [f64]) {
        if n == 0 {
            return;
        }
        let d = self.dim;
        let mut zs = vec![0.0; n * d];
        let mut lds = vec![0.0; n];
        self.flow
            .forward_batch_const_cond(us, summary, n, &mut zs, &mut lds);
        if let Some(gmm) = &self.base_gmm {
            let raw = gmm.eval_raw_single(summary);
            for i in 0..n {
                out[i] = gmm.log_prob_from_raw(&zs[i * d..(i + 1) * d], &raw) + lds[i];
            }
        } else {
            for i in 0..n {
                out[i] = self.base_log_prob_unimodal(&zs[i * d..(i + 1) * d]) + lds[i];
            }
        }
    }

    /// Draw a single base noise vector `z` in deterministic RNG order (using precomputed `base_raw`
    /// when `base_gmm` is active).
    pub(crate) fn sample_base_z_with_raw(
        &self,
        base_raw: Option<&[f64]>,
        rng: &mut Substream,
        out: &mut [f64],
    ) {
        if let (Some(gmm), Some(raw)) = (&self.base_gmm, base_raw) {
            gmm.sample_z_from_raw(raw, rng, out);
        } else {
            match self.base_df {
                Some(df) => sample_standard_t(df, rng, out),
                None => {
                    for zi in out.iter_mut() {
                        *zi = rng.normal_f64();
                    }
                }
            }
        }
    }

    /// Batched inverse transform `z_i -> u_i` for `n` base draws sharing a fixed `summary`.
    pub(crate) fn sample_u_batch_from_z(
        &self,
        zs: &[f64],
        summary: &[f64],
        n: usize,
        u_out: &mut [f64],
    ) {
        if n == 0 {
            return;
        }
        let mut lds = vec![0.0; n];
        self.flow
            .inverse_batch_const_cond(zs, summary, n, u_out, &mut lds);
    }

    /// Exact normalized `log q_u(u | summary)` in whitened `u`-space.
    #[must_use]
    pub fn log_prob_u(&self, u: &[f64], summary: &[f64]) -> f64 {
        let mut z = vec![0.0; self.dim];
        let ld = self.flow.forward_single(u, summary, &mut z);
        let base_lp = if let Some(gmm) = &self.base_gmm {
            let raw = gmm.eval_raw_single(summary);
            gmm.log_prob_from_raw(&z, &raw)
        } else {
            self.base_log_prob_unimodal(&z)
        };
        base_lp + ld
    }

    /// Exact single-pass sample `u ~ q_u(. | summary)`.
    #[must_use]
    pub fn sample_u(&self, summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let mut z = vec![0.0; self.dim];
        let raw = self.eval_base_raw(summary);
        self.sample_base_z_with_raw(raw.as_deref(), rng, &mut z);
        let mut u = vec![0.0; self.dim];
        let _ = self.flow.inverse_single(&z, summary, &mut u);
        u
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn maf_rqs_strict_lower_triangular_summary_cond_roundtrip_and_fd_grads() {
        let dim = 5;
        let cond_dim = 4;
        let n_bins = 12;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4D41_4601, 0);
        let mut stack = MafRqsStack::new(dim, cond_dim, 4, n_bins, 5.0, 32, &mut rng).expect("new");
        // Populate non-zero masked output weights so spline is non-trivial.
        let masks = stack.masks();
        for blk in &mut stack.blocks {
            for w in &mut blk.net.l2.w {
                *w = 0.25 * rng.normal_f64();
            }
            for b in &mut blk.net.l2.b {
                *b = 0.1 * rng.normal_f64();
            }
            masks.apply_to_net(&mut blk.net);
        }

        let per_dim = rqs_params_per_dim(n_bins);
        let x0 = vec![0.3, -0.7, 1.1, -0.2, 0.5];
        let s0 = vec![0.4, -0.5, 0.8, -0.1];
        let raw0 = stack.eval_block_raw(0, &x0, &s0);

        // 1. Strict lower-triangular Jacobian: perturbing x_j must NOT affect params_k for j >= k!
        for j in 0..dim {
            let mut x_pert = x0.clone();
            x_pert[j] += 1.5;
            let raw_p = stack.eval_block_raw(0, &x_pert, &s0);
            for k in 0..=j {
                for p in 0..per_dim {
                    let diff = (raw_p[k * per_dim + p] - raw0[k * per_dim + p]).abs();
                    assert!(
                        diff < 1e-12,
                        "autoregressive mask violation: d(params_{k})/d(x_{j}) = {diff}"
                    );
                }
            }
        }

        // 2. Non-zero summary conditioning on coordinate k = 0!
        let s1 = vec![-1.2, 0.9, -0.4, 1.3];
        let raw_s1 = stack.eval_block_raw(0, &x0, &s1);
        let max_k0_diff = (0..per_dim)
            .map(|p| (raw_s1[p] - raw0[p]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_k0_diff > 1e-3,
            "coordinate k=0 must have non-trivial summary conditioning, got {max_k0_diff}"
        );

        // 3. Exact roundtrip forward(inverse(z)) == z and log_det_fwd + log_det_inv == 0.
        let mut z = vec![0.0; dim];
        let ld_fwd = stack.forward_single(&x0, &s0, &mut z);
        let mut x_rt = vec![0.0; dim];
        let ld_inv = stack.inverse_single(&z, &s0, &mut x_rt);
        for j in 0..dim {
            assert!(
                (x0[j] - x_rt[j]).abs() < 1e-10,
                "roundtrip mismatch dim {j}: {} vs {}",
                x0[j],
                x_rt[j]
            );
        }
        assert!(
            (ld_fwd + ld_inv).abs() < 1e-10,
            "log-det cancellation failed: {ld_fwd} + {ld_inv}"
        );

        // 4. Batched forward & inverse match single-point to < 1e-12.
        let batch = 6;
        let mut xs_b = vec![0.0; batch * dim];
        for v in &mut xs_b {
            *v = 0.8 * rng.normal_f64();
        }
        let mut zs_b = vec![0.0; batch * dim];
        let mut lds_b = vec![0.0; batch];
        stack.forward_batch_const_cond(&xs_b, &s0, batch, &mut zs_b, &mut lds_b);
        let mut xs_rt_b = vec![0.0; batch * dim];
        let mut lds_inv_b = vec![0.0; batch];
        stack.inverse_batch_const_cond(&zs_b, &s0, batch, &mut xs_rt_b, &mut lds_inv_b);
        for i in 0..batch {
            assert!((lds_b[i] + lds_inv_b[i]).abs() < 1e-10);
            for j in 0..dim {
                assert!((xs_b[i * dim + j] - xs_rt_b[i * dim + j]).abs() < 1e-10);
            }
        }

        // 5. Finite-difference gradient check wrt BOTH x AND cond (dL/dx and dL/ds)!
        let mut ws = MafRqsStackWorkspace::new(&stack);
        let mut grads = MafRqsStackGrads::zeros_like(&stack);
        let mut z_c = vec![0.0; dim];
        let mut ld_c = vec![0.0; 1];
        stack.forward_batch_cached(&x0, &s0, 1, &mut z_c, &mut ld_c, &mut ws);
        // Loss L = 0.5 * ||z||^2 - log_det
        let d_z = z_c.clone();
        let d_ld = vec![-1.0];
        let mut d_x = vec![0.0; dim];
        let mut d_s = vec![0.0; cond_dim];
        stack.backward_batch_accum(
            &d_z,
            &d_ld,
            1,
            &masks,
            &mut ws,
            &mut grads,
            &mut d_x,
            Some(&mut d_s),
        );
        let eval_loss = |xv: &[f64], sv: &[f64]| -> f64 {
            let mut zv = vec![0.0; dim];
            let ld = stack.forward_single(xv, sv, &mut zv);
            0.5 * zv.iter().map(|&v| v * v).sum::<f64>() - ld
        };
        let eps = 1e-6;
        for j in 0..dim {
            let mut xp = x0.clone();
            let mut xm = x0.clone();
            xp[j] += eps;
            xm[j] -= eps;
            let fd = (eval_loss(&xp, &s0) - eval_loss(&xm, &s0)) / (2.0 * eps);
            assert!(
                (fd - d_x[j]).abs() < 1e-5,
                "dL/dx[{j}] mismatch: analytic={} fd={fd}",
                d_x[j]
            );
        }
        for c in 0..cond_dim {
            let mut sp = s0.clone();
            let mut sm = s0.clone();
            sp[c] += eps;
            sm[c] -= eps;
            let fd = (eval_loss(&x0, &sp) - eval_loss(&x0, &sm)) / (2.0 * eps);
            assert!(
                (fd - d_s[c]).abs() < 1e-5,
                "dL/ds[{c}] mismatch: analytic={} fd={fd}",
                d_s[c]
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn conditional_gmm_base_fd_grads_with_usage_reg_and_2d_normalization() {
        let cond_dim = 4;
        let dim = 3;
        let k_n = 4;
        let batch = 5;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x474D_4D01, 0);
        let zs: Vec<f64> = (0..batch * dim).map(|_| 0.9 * rng.normal_f64()).collect();
        let conds: Vec<f64> = (0..batch * cond_dim)
            .map(|_| 0.7 * rng.normal_f64())
            .collect();

        // Check exact reverse-mode grads wrt z, cond, AND all GMM params for Gaussian AND Student-t(7),
        // with BOTH beta=0 and beta=0.05!
        for base_df in [None, Some(7.0)] {
            let gmm =
                ConditionalGmmBase::new(cond_dim, dim, k_n, 16, base_df, &mut rng).expect("gmm");
            for beta in [0.0_f64, 0.05_f64] {
                let mut ws = ConditionalGmmWorkspace::default();
                let mut grads = ConditionalGmmGrads::zeros_like(&gmm);
                let mut d_z = vec![0.0; batch * dim];
                let mut d_c = vec![0.0; batch * cond_dim];
                let _ = gmm.forward_backward_batch_accum(
                    &zs,
                    &conds,
                    batch,
                    beta,
                    &mut ws,
                    &mut grads,
                    &mut d_z,
                    Some(&mut d_c),
                );

                let eval_loss = |g: &ConditionalGmmBase, zv: &[f64], cv: &[f64]| -> f64 {
                    let mut w2 = ConditionalGmmWorkspace::default();
                    let mut g2 = ConditionalGmmGrads::zeros_like(g);
                    let mut dz2 = vec![0.0; batch * dim];
                    g.forward_backward_batch_accum(
                        zv, cv, batch, beta, &mut w2, &mut g2, &mut dz2, None,
                    )
                };
                let eps = 1e-6;
                for idx in 0..zs.len() {
                    let mut zp = zs.clone();
                    let mut zm = zs.clone();
                    zp[idx] += eps;
                    zm[idx] -= eps;
                    let fd = (eval_loss(&gmm, &zp, &conds) - eval_loss(&gmm, &zm, &conds))
                        / (2.0 * eps);
                    assert!(
                        (fd - d_z[idx]).abs() < 1e-5,
                        "df={base_df:?} beta={beta} dL/dz[{idx}] mismatch: analytic={} fd={fd}",
                        d_z[idx]
                    );
                }
                for idx in 0..conds.len() {
                    let mut cp = conds.clone();
                    let mut cm = conds.clone();
                    cp[idx] += eps;
                    cm[idx] -= eps;
                    let fd = (eval_loss(&gmm, &zs, &cp) - eval_loss(&gmm, &zs, &cm)) / (2.0 * eps);
                    assert!(
                        (fd - d_c[idx]).abs() < 1e-5,
                        "df={base_df:?} beta={beta} dL/dcond[{idx}] mismatch: analytic={} fd={fd}",
                        d_c[idx]
                    );
                }
                let mut analytic_p = Vec::new();
                for s in [&grads.gw0, &grads.gb0, &grads.gw1, &grads.gb1] {
                    analytic_p.extend_from_slice(s);
                }
                let mut params = Vec::new();
                gmm.append_params(&mut params);
                for idx in (0..params.len()).step_by(9) {
                    let mut pp = params.clone();
                    let mut pm = params.clone();
                    pp[idx] += eps;
                    pm[idx] -= eps;
                    let mut gp = gmm.clone();
                    let mut gm = gmm.clone();
                    let (mut op, mut om) = (0, 0);
                    gp.load_params(&pp, &mut op);
                    gm.load_params(&pm, &mut om);
                    let fd = (eval_loss(&gp, &zs, &conds) - eval_loss(&gm, &zs, &conds))
                        / (2.0 * eps);
                    assert!(
                        (fd - analytic_p[idx]).abs() < 1e-5,
                        "df={base_df:?} beta={beta} param grad[{idx}] mismatch: analytic={} fd={fd}",
                        analytic_p[idx]
                    );
                }
            }
        }

        // Exact 2D normalization integral check for Student-t(7) MixtureBaseMafRqs (`integral == 1.0`).
        let cfg = MaskedAutoregressiveRqsConfig {
            n_blocks: 2,
            n_bins: 8,
            bound: 4.5,
            base_df: Some(7.0),
            n_base_components: 4,
            hidden_dim: 16,
            ..MaskedAutoregressiveRqsConfig::default()
        };
        let mut model = MaskedAutoregressiveRqs::new(3, 2, &cfg, &mut rng).expect("gmm maf");
        let masks = model.flow.masks();
        for blk in &mut model.flow.blocks {
            for w in &mut blk.net.l2.w {
                *w = 0.15 * rng.normal_f64();
            }
            masks.apply_to_net(&mut blk.net);
        }
        let s = [0.5, -0.3, 0.2];
        let n_grid = 160_usize;
        let lo = -12.0_f64;
        let hi = 12.0_f64;
        let dx = (hi - lo) / (n_grid as f64);
        let mut integral = 0.0;
        for ix in 0..n_grid {
            let x = lo + (ix as f64 + 0.5) * dx;
            for iy in 0..n_grid {
                let y = lo + (iy as f64 + 0.5) * dx;
                integral += model.log_prob_u(&[x, y], &s).exp() * dx * dx;
            }
        }
        assert!(
            (integral - 1.0).abs() < 0.025,
            "2D Student-t(7) ConditionalGmmBase MAF-RQS must integrate to 1.0, got {integral}"
        );
    }
}
