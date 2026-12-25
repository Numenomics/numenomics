//! Regime A: Compositional Amortised Block Proposals (`CAP`, Harlequin #17).
//!
//! Amortizes small 2--4D atomic factor conditionals `q_psi(theta_block | s(data_block), phi)`
//! with:
//! - Permutation-invariant [`DeepSetEncoder`] (elementwise MLP + mean / scaled-sum / max pooling)
//!   for variable trial count `M` and compositional scaling to arbitrary plate size `N`.
//! - Exact analytically normalized, exactly samplable density heads (NO ODE flow matching):
//!   - [`StudentTMixtureHead`]: Conditional Multivariate Student-$t_\nu$ Mixture with full
//!     lower-triangular Cholesky precision factors.
//!   - [`RqsCouplingHead`]: Exact-Jacobian Conditional Rational-Quadratic Spline coupling flow.
//! - Exact backprop + Adam training on NLL warm-start AND the sampler-cost $\chi^2$ objective
//!   `log E_pi[pi / q_def]` with defensive prior/Student-$t$ component weight `lambda`.
//! - Exact Block Conditional SIR (`block_csir_step`) with Rao-Blackwellized expectations,
//!   unbiased block evidence `Z_hat`, the Square-Root Allocation Law `K_i*`, and online
//!   self-distillation (`distill_exact_draws`).

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::PI;

use numenomics_core::oracle::EvalOutcome;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::{lgamma, log_add_exp, log_sum_exp};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::adapter::{
    DefensiveComponent, ExternalProposalAdapter, PriorDefensiveProposal, ProposalContext,
    ProposalScope, SampleAndLogProbBatch, StudentTDefensiveProposal,
};
use crate::nn::{
    AdamState, AdamStep, Linear, RQS_MAX_BINS, ResMlp, ResMlpBatchWorkspace, ResMlpCache,
    ResMlpGrads, log_pdf_standard_normal, log_pdf_standard_t, rqs_backward_1d, rqs_forward_1d,
    rqs_inverse_1d, rqs_params_per_dim, sample_categorical, sample_chi2, sample_standard_t,
    shuffle_indices, silu, silu_deriv,
};

/// Clamping range for log-diagonal precision entries `a_{k,i}` (`P_k[i,i] = exp(a_{k,i})`).
const LOG_DIAG_CLAMP: f64 = 3.5;

/// Zero-allocation scalar `ResMlp` forward pass bit-identical to `ResMlp::forward`.
#[inline]
fn res_mlp_forward_scratch(
    net: &ResMlp,
    x: &[f64],
    out: &mut [f64],
    z0: &mut [f64],
    h0: &mut [f64],
    z1: &mut [f64],
    h1: &mut [f64],
) {
    let h = net.hidden_dim;
    net.l0.forward(x, &mut z0[..h]);
    for i in 0..h {
        h0[i] = silu(z0[i]);
    }
    net.l1.forward(&h0[..h], &mut z1[..h]);
    for i in 0..h {
        h1[i] = h0[i] + silu(z1[i]);
    }
    net.l2.forward(&h1[..h], out);
}

/// 4x4 register-blocked pure-Rust batched linear forward (`out = x * W^T + b`).
/// Bit-identical to `Linear::forward` per row (identical left-to-right summation order).
fn linear_forward_batch_blocked(layer: &Linear, x: &[f64], batch: usize, out: &mut [f64]) {
    let in_d = layer.in_dim;
    let out_d = layer.out_dim;
    let mut b = 0;
    while b + 4 <= batch {
        let x0 = &x[b * in_d..(b + 1) * in_d];
        let x1 = &x[(b + 1) * in_d..(b + 2) * in_d];
        let x2 = &x[(b + 2) * in_d..(b + 3) * in_d];
        let x3 = &x[(b + 3) * in_d..(b + 4) * in_d];
        let mut o = 0;
        while o + 4 <= out_d {
            let w0 = &layer.w[o * in_d..(o + 1) * in_d];
            let w1 = &layer.w[(o + 1) * in_d..(o + 2) * in_d];
            let w2 = &layer.w[(o + 2) * in_d..(o + 3) * in_d];
            let w3 = &layer.w[(o + 3) * in_d..(o + 4) * in_d];
            let (b0, b1, b2, b3) = (layer.b[o], layer.b[o + 1], layer.b[o + 2], layer.b[o + 3]);
            let (mut c00, mut c01, mut c02, mut c03) = (b0, b1, b2, b3);
            let (mut c10, mut c11, mut c12, mut c13) = (b0, b1, b2, b3);
            let (mut c20, mut c21, mut c22, mut c23) = (b0, b1, b2, b3);
            let (mut c30, mut c31, mut c32, mut c33) = (b0, b1, b2, b3);
            for i in 0..in_d {
                let (v0, v1, v2, v3) = (x0[i], x1[i], x2[i], x3[i]);
                let (r0, r1, r2, r3) = (w0[i], w1[i], w2[i], w3[i]);
                c00 += r0 * v0;
                c01 += r1 * v0;
                c02 += r2 * v0;
                c03 += r3 * v0;
                c10 += r0 * v1;
                c11 += r1 * v1;
                c12 += r2 * v1;
                c13 += r3 * v1;
                c20 += r0 * v2;
                c21 += r1 * v2;
                c22 += r2 * v2;
                c23 += r3 * v2;
                c30 += r0 * v3;
                c31 += r1 * v3;
                c32 += r2 * v3;
                c33 += r3 * v3;
            }
            let r0 = &mut out[b * out_d + o..b * out_d + o + 4];
            r0[0] = c00;
            r0[1] = c01;
            r0[2] = c02;
            r0[3] = c03;
            let r1 = &mut out[(b + 1) * out_d + o..(b + 1) * out_d + o + 4];
            r1[0] = c10;
            r1[1] = c11;
            r1[2] = c12;
            r1[3] = c13;
            let r2 = &mut out[(b + 2) * out_d + o..(b + 2) * out_d + o + 4];
            r2[0] = c20;
            r2[1] = c21;
            r2[2] = c22;
            r2[3] = c23;
            let r3 = &mut out[(b + 3) * out_d + o..(b + 3) * out_d + o + 4];
            r3[0] = c30;
            r3[1] = c31;
            r3[2] = c32;
            r3[3] = c33;
            o += 4;
        }
        while o < out_d {
            let row = &layer.w[o * in_d..(o + 1) * in_d];
            let bias = layer.b[o];
            let (mut a0, mut a1, mut a2, mut a3) = (bias, bias, bias, bias);
            for i in 0..in_d {
                let w = row[i];
                a0 += w * x0[i];
                a1 += w * x1[i];
                a2 += w * x2[i];
                a3 += w * x3[i];
            }
            out[b * out_d + o] = a0;
            out[(b + 1) * out_d + o] = a1;
            out[(b + 2) * out_d + o] = a2;
            out[(b + 3) * out_d + o] = a3;
            o += 1;
        }
        b += 4;
    }
    while b < batch {
        layer.forward(
            &x[b * in_d..(b + 1) * in_d],
            &mut out[b * out_d..(b + 1) * out_d],
        );
        b += 1;
    }
}

/// Bit-exact 4x4 register-blocked batched `ResMlp` forward pass.
fn res_mlp_forward_batch_blocked(
    net: &ResMlp,
    x: &[f64],
    batch: usize,
    out: &mut [f64],
    ws: &mut ResMlpBatchWorkspace,
) {
    if batch == 0 {
        return;
    }
    let h = net.hidden_dim;
    let n = batch * h;
    ws.ensure_forward(batch, h);
    let z0 = &mut ws.z0[..n];
    let h0 = &mut ws.h0[..n];
    let z1 = &mut ws.z1[..n];
    let h1 = &mut ws.h1[..n];
    linear_forward_batch_blocked(&net.l0, x, batch, z0);
    for i in 0..n {
        h0[i] = silu(z0[i]);
    }
    linear_forward_batch_blocked(&net.l1, h0, batch, z1);
    for i in 0..n {
        h1[i] = h0[i] + silu(z1[i]);
    }
    linear_forward_batch_blocked(&net.l2, h1, batch, out);
}

// ============================================================================
// Equivariant Permutation-Invariant DeepSet Encoder
// ============================================================================

/// Permutation-invariant `DeepSets` encoder for variable trial count `M`:
///
/// Maps `items: &[Vec<f64>]` (each in `R^{item_dim}`) and global hyperparameters `phi`
/// (in `R^{hyper_dim}`) via:
/// `e_m = phi_elem(x_m)` -> `[mean(e), sum(e)/sqrt(M), max(e), phi]` -> `rho(.)` in `R^{summary_dim}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeepSetEncoder {
    item_dim: usize,
    hyper_dim: usize,
    elem_hidden: usize,
    summary_dim: usize,
    elem_l0: Linear,
    elem_l1: Linear,
    post_mlp: ResMlp,
}

#[derive(Clone, Debug)]
pub(crate) struct DeepSetCache {
    n_items: usize,
    packed_items: Vec<f64>,
    z0: Vec<f64>,
    h0: Vec<f64>,
    z1: Vec<f64>,
    argmax: Vec<usize>,
    pooled_input: Vec<f64>,
    post_cache: ResMlpCache,
}

#[derive(Clone, Debug)]
pub(crate) struct DeepSetGrads {
    pub(crate) gw0: Vec<f64>,
    pub(crate) gb0: Vec<f64>,
    pub(crate) gw1: Vec<f64>,
    pub(crate) gb1: Vec<f64>,
    pub(crate) post: ResMlpGrads,
}

impl DeepSetGrads {
    pub(crate) fn zeros_like(enc: &DeepSetEncoder) -> Self {
        Self {
            gw0: vec![0.0; enc.elem_l0.w.len()],
            gb0: vec![0.0; enc.elem_l0.b.len()],
            gw1: vec![0.0; enc.elem_l1.w.len()],
            gb1: vec![0.0; enc.elem_l1.b.len()],
            post: ResMlpGrads::zeros_like(&enc.post_mlp),
        }
    }

    pub(crate) fn zero(&mut self) {
        self.gw0.fill(0.0);
        self.gb0.fill(0.0);
        self.gw1.fill(0.0);
        self.gb1.fill(0.0);
        self.post.zero();
    }

    #[allow(dead_code)]
    pub(crate) fn append_to(&self, dst: &mut Vec<f64>) {
        dst.extend_from_slice(&self.gw0);
        dst.extend_from_slice(&self.gb0);
        dst.extend_from_slice(&self.gw1);
        dst.extend_from_slice(&self.gb1);
        self.post.append_to(dst);
    }

    pub(crate) fn grad_sq_norm(&self) -> f64 {
        let mut sq = self.post.grad_sq_norm();
        for slice in [
            self.gw0.as_slice(),
            self.gb0.as_slice(),
            self.gw1.as_slice(),
            self.gb1.as_slice(),
        ] {
            for &g in slice {
                sq += g * g;
            }
        }
        sq
    }

    #[cfg(feature = "parallel")]
    fn add_assign(&mut self, other: &Self) {
        for (dst, &src) in self.gw0.iter_mut().zip(other.gw0.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.gb0.iter_mut().zip(other.gb0.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.gw1.iter_mut().zip(other.gw1.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.gb1.iter_mut().zip(other.gb1.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.post.gw0.iter_mut().zip(other.post.gw0.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.post.gb0.iter_mut().zip(other.post.gb0.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.post.gw1.iter_mut().zip(other.post.gw1.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.post.gb1.iter_mut().zip(other.post.gb1.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.post.gw2.iter_mut().zip(other.post.gw2.iter()) {
            *dst += src;
        }
        for (dst, &src) in self.post.gb2.iter_mut().zip(other.post.gb2.iter()) {
            *dst += src;
        }
    }
}

impl DeepSetEncoder {
    /// Construct a new permutation-invariant [`DeepSetEncoder`].
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `item_dim`, `elem_hidden`, or `summary_dim` is 0.
    pub fn new(
        item_dim: usize,
        hyper_dim: usize,
        elem_hidden: usize,
        summary_dim: usize,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if item_dim == 0 || elem_hidden == 0 || summary_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "DeepSetEncoder dimensions must be positive".to_owned(),
            });
        }
        let elem_l0 = Linear::new_xavier(item_dim, elem_hidden, 1.0, rng);
        let elem_l1 = Linear::new_xavier(elem_hidden, elem_hidden, 0.7, rng);
        let post_in = 3 * elem_hidden + hyper_dim;
        let post_mlp = ResMlp::new(post_in, elem_hidden.max(summary_dim), summary_dim, 0.7, rng);
        Ok(Self {
            item_dim,
            hyper_dim,
            elem_hidden,
            summary_dim,
            elem_l0,
            elem_l1,
            post_mlp,
        })
    }

    /// Output summary dimension.
    #[must_use]
    pub const fn summary_dim(&self) -> usize {
        self.summary_dim
    }

    /// Expected per-item dimension.
    #[must_use]
    pub const fn item_dim(&self) -> usize {
        self.item_dim
    }

    /// Expected hyperparameter dimension.
    #[must_use]
    pub const fn hyper_dim(&self) -> usize {
        self.hyper_dim
    }

    pub(crate) fn param_count(&self) -> usize {
        self.elem_l0.param_count() + self.elem_l1.param_count() + self.post_mlp.param_count()
    }

    #[allow(dead_code)]
    pub(crate) fn append_params(&self, dst: &mut Vec<f64>) {
        self.elem_l0.append_params(dst);
        self.elem_l1.append_params(dst);
        self.post_mlp.append_params(dst);
    }

    #[allow(dead_code)]
    pub(crate) fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        self.elem_l0.load_params(src, offset);
        self.elem_l1.load_params(src, offset);
        self.post_mlp.load_params(src, offset);
    }

    pub(crate) fn adam_step(
        &mut self,
        grads: &DeepSetGrads,
        adam: &mut AdamState,
        offset: &mut usize,
        step: AdamStep,
    ) {
        self.elem_l0
            .adam_step(&grads.gw0, &grads.gb0, adam, offset, step);
        self.elem_l1
            .adam_step(&grads.gw1, &grads.gb1, adam, offset, step);
        self.post_mlp.adam_step(&grads.post, adam, offset, step);
    }

    /// Encode a variable-length set of `items` and global `hyperparams` into `R^{summary_dim}`.
    ///
    /// Strictly invariant to any permutation of `items`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `items` is empty or dimensions mismatch.
    pub fn encode(&self, items: &[Vec<f64>], hyperparams: &[f64]) -> Result<Vec<f64>, SbiError> {
        let mut out = vec![0.0; self.summary_dim];
        let _ = self.forward_cached(items, hyperparams, &mut out)?;
        Ok(out)
    }

    /// Encode a flat packed slice of `M` items (`packed_items.len() == M * item_dim`) without
    /// allocating an intermediate `Vec<Vec<f64>>`. Bit-identical to [`Self::encode`].
    fn encode_flat(&self, packed_items: &[f64], hyperparams: &[f64]) -> Result<Vec<f64>, SbiError> {
        if self.item_dim == 0
            || packed_items.is_empty()
            || !packed_items.len().is_multiple_of(self.item_dim)
        {
            return Err(SbiError::DimensionMismatch {
                expected: self.item_dim,
                actual: packed_items.len(),
            });
        }
        if hyperparams.len() != self.hyper_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.hyper_dim,
                actual: hyperparams.len(),
            });
        }
        let m = packed_items.len() / self.item_dim;
        let eh = self.elem_hidden;
        let mut z0 = vec![0.0; m * eh];
        let mut h0 = vec![0.0; m * eh];
        let mut z1 = vec![0.0; m * eh];
        linear_forward_batch_blocked(&self.elem_l0, packed_items, m, &mut z0);
        for i in 0..(m * eh) {
            h0[i] = silu(z0[i]);
        }
        linear_forward_batch_blocked(&self.elem_l1, &h0, m, &mut z1);

        let mut sum = vec![0.0; eh];
        let mut max_v = vec![f64::NEG_INFINITY; eh];
        for idx in 0..m {
            let row = &z1[idx * eh..(idx + 1) * eh];
            for j in 0..eh {
                let v = silu(row[j]);
                sum[j] += v;
                if v > max_v[j] {
                    max_v[j] = v;
                }
            }
        }

        let m_f = m as f64;
        let inv_m = 1.0 / m_f;
        let inv_sqrt_m = 1.0 / m_f.sqrt();

        let mut pooled_input = Vec::with_capacity(3 * eh + self.hyper_dim);
        for j in 0..eh {
            pooled_input.push(sum[j] * inv_m);
        }
        for j in 0..eh {
            pooled_input.push(sum[j] * inv_sqrt_m);
        }
        for j in 0..eh {
            pooled_input.push(max_v[j]);
        }
        pooled_input.extend_from_slice(hyperparams);

        let mut out = vec![0.0; self.summary_dim];
        self.post_mlp.forward(&pooled_input, &mut out);
        Ok(out)
    }

    pub(crate) fn forward_cached(
        &self,
        items: &[Vec<f64>],
        hyperparams: &[f64],
        out: &mut [f64],
    ) -> Result<DeepSetCache, SbiError> {
        let m = items.len();
        if m == 0 {
            return Err(SbiError::InsufficientData {
                detail: "DeepSetEncoder requires at least 1 observation item".to_owned(),
            });
        }
        if hyperparams.len() != self.hyper_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.hyper_dim,
                actual: hyperparams.len(),
            });
        }
        let eh = self.elem_hidden;
        let mut packed_items = Vec::with_capacity(m * self.item_dim);
        for item in items {
            if item.len() != self.item_dim {
                return Err(SbiError::DimensionMismatch {
                    expected: self.item_dim,
                    actual: item.len(),
                });
            }
            packed_items.extend_from_slice(item);
        }

        let mut z0 = vec![0.0; m * eh];
        let mut h0 = vec![0.0; m * eh];
        let mut z1 = vec![0.0; m * eh];
        linear_forward_batch_blocked(&self.elem_l0, &packed_items, m, &mut z0);
        for i in 0..(m * eh) {
            h0[i] = silu(z0[i]);
        }
        linear_forward_batch_blocked(&self.elem_l1, &h0, m, &mut z1);

        let mut sum = vec![0.0; eh];
        let mut max_v = vec![f64::NEG_INFINITY; eh];
        let mut argmax = vec![0_usize; eh];

        for idx in 0..m {
            let row = &z1[idx * eh..(idx + 1) * eh];
            for j in 0..eh {
                let v = silu(row[j]);
                sum[j] += v;
                if v > max_v[j] {
                    max_v[j] = v;
                    argmax[j] = idx;
                }
            }
        }

        let m_f = m as f64;
        let inv_m = 1.0 / m_f;
        let inv_sqrt_m = 1.0 / m_f.sqrt();

        let mut pooled_input = Vec::with_capacity(3 * eh + self.hyper_dim);
        for j in 0..eh {
            pooled_input.push(sum[j] * inv_m);
        }
        for j in 0..eh {
            pooled_input.push(sum[j] * inv_sqrt_m);
        }
        for j in 0..eh {
            pooled_input.push(max_v[j]);
        }
        pooled_input.extend_from_slice(hyperparams);

        let post_cache = self.post_mlp.forward_cached(&pooled_input, out);
        Ok(DeepSetCache {
            n_items: m,
            packed_items,
            z0,
            h0,
            z1,
            argmax,
            pooled_input,
            post_cache,
        })
    }

    pub(crate) fn backward_accum(
        &self,
        d_summary: &[f64],
        cache: &DeepSetCache,
        grads: &mut DeepSetGrads,
    ) {
        let m = cache.n_items;
        let eh = self.elem_hidden;
        let mut d_pooled = vec![0.0; 3 * eh + self.hyper_dim];
        self.post_mlp.backward_accum(
            &cache.pooled_input,
            d_summary,
            &cache.post_cache,
            &mut grads.post,
            &mut d_pooled,
        );

        let m_f = m as f64;
        let inv_m = 1.0 / m_f;
        let inv_sqrt_m = 1.0 / m_f.sqrt();

        let mut dz1 = vec![0.0; m * eh];
        for idx in 0..m {
            let off = idx * eh;
            for j in 0..eh {
                let mut g = d_pooled[j] * inv_m + d_pooled[eh + j] * inv_sqrt_m;
                if cache.argmax[j] == idx {
                    g += d_pooled[2 * eh + j];
                }
                dz1[off + j] = g * silu_deriv(cache.z1[off + j]);
            }
        }
        let mut dh0 = vec![0.0; m * eh];
        self.elem_l1
            .backward_batch(&cache.h0, &dz1, m, &mut grads.gw1, &mut grads.gb1, &mut dh0);
        let mut dz0 = vec![0.0; m * eh];
        for i in 0..(m * eh) {
            dz0[i] = dh0[i] * silu_deriv(cache.z0[i]);
        }
        let mut dx = vec![0.0; m * self.item_dim];
        self.elem_l0.backward_batch(
            &cache.packed_items,
            &dz0,
            m,
            &mut grads.gw0,
            &mut grads.gb0,
            &mut dx,
        );
    }
}

// ============================================================================
// Head 1: Conditional Multivariate Student-t Mixture (Exact Normalized Density)
// ============================================================================

/// Exact analytically normalized Conditional Multivariate Student-$t_\nu$ Mixture density head.
///
/// Each component `k` predicts a mixture logit `alpha_k`, mean `mu_k`, and lower-triangular
/// Cholesky precision factor `P_k` (`P_k[i,i] = exp(clamp(a_{k,i}))`) such that
/// `u_k = P_k (theta - mu_k) ~ t_nu(0, I_d)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudentTMixtureHead {
    dim: usize,
    n_components: usize,
    df: f64,
    net: ResMlp,
}

impl StudentTMixtureHead {
    /// Construct a new Conditional Multivariate Student-$t_\nu$ Mixture head.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `dim == 0`, `n_components == 0`, or `df <= 0`.
    pub fn new(
        summary_dim: usize,
        dim: usize,
        n_components: usize,
        df: f64,
        hidden_dim: usize,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if dim == 0 || n_components == 0 || summary_dim == 0 || hidden_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "StudentTMixtureHead dimensions and n_components must be positive"
                    .to_owned(),
            });
        }
        if !df.is_finite() || df <= 0.0 {
            return Err(SbiError::InvalidConfig {
                detail: format!("StudentTMixtureHead df must be finite and > 0, got {df}"),
            });
        }
        let out_dim = Self::raw_out_dim(dim, n_components);
        let net = ResMlp::new(summary_dim, hidden_dim, out_dim, 0.25, rng);
        Ok(Self {
            dim,
            n_components,
            df,
            net,
        })
    }

    #[inline]
    const fn tril_count(dim: usize) -> usize {
        dim * (dim + 1) / 2
    }

    #[inline]
    const fn raw_out_dim(dim: usize, n_components: usize) -> usize {
        n_components * (1 + dim + Self::tril_count(dim))
    }

    #[inline]
    fn comp_offsets(&self, k: usize) -> (usize, usize, usize) {
        let d = self.dim;
        let tril = Self::tril_count(d);
        let logit_idx = k;
        let mu_off = self.n_components + k * d;
        let p_off = self.n_components * (1 + d) + k * tril;
        (logit_idx, mu_off, p_off)
    }

    fn param_count(&self) -> usize {
        self.net.param_count()
    }

    /// Evaluate exact normalized `log q(theta | summary)`.
    #[must_use]
    pub fn log_prob(&self, theta: &[f64], summary: &[f64]) -> f64 {
        let mut raw = vec![0.0; Self::raw_out_dim(self.dim, self.n_components)];
        self.net.forward(summary, &mut raw);
        self.log_prob_from_raw(theta, &raw)
    }

    fn eval_raw_and_probs(&self, summary: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let k_n = self.n_components;
        let mut raw = vec![0.0; Self::raw_out_dim(self.dim, k_n)];
        self.net.forward(summary, &mut raw);
        let logits = &raw[0..k_n];
        let lse = log_sum_exp(logits);
        let probs: Vec<f64> = logits.iter().map(|&l| (l - lse).exp()).collect();
        (raw, probs)
    }

    fn log_prob_from_raw(&self, theta: &[f64], raw: &[f64]) -> f64 {
        let mut comp_lps = Vec::with_capacity(self.n_components);
        let mut u = vec![0.0; self.dim];
        self.log_prob_from_raw_scratch(theta, raw, &mut comp_lps, &mut u)
    }

    fn log_prob_from_raw_scratch(
        &self,
        theta: &[f64],
        raw: &[f64],
        comp_lps: &mut Vec<f64>,
        u: &mut [f64],
    ) -> f64 {
        let d = self.dim;
        let d_f = d as f64;
        let k_n = self.n_components;
        let logits = &raw[0..k_n];
        let lse_logits = log_sum_exp(logits);
        let base_const = lgamma(f64::midpoint(self.df, d_f))
            - lgamma(0.5 * self.df)
            - 0.5 * d_f * (self.df * PI).ln();

        comp_lps.clear();
        for k in 0..k_n {
            let (logit_idx, mu_off, p_off) = self.comp_offsets(k);
            let log_pi = raw[logit_idx] - lse_logits;
            let mu = &raw[mu_off..mu_off + d];
            let p_raw = &raw[p_off..p_off + Self::tril_count(d)];

            let mut log_det = 0.0;
            let mut sq_norm = 0.0;
            let mut p_idx = 0;
            for i in 0..d {
                let mut acc = 0.0;
                for j in 0..i {
                    acc += p_raw[p_idx] * (theta[j] - mu[j]);
                    p_idx += 1;
                }
                let a_ii = p_raw[p_idx].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                p_idx += 1;
                let diag = a_ii.exp();
                acc += diag * (theta[i] - mu[i]);
                u[i] = acc;
                log_det += a_ii;
                sq_norm += acc * acc;
            }
            let lp_k = log_pi + base_const + log_det
                - f64::midpoint(self.df, d_f) * (sq_norm / self.df).ln_1p();
            comp_lps.push(lp_k);
        }
        log_sum_exp(comp_lps)
    }

    fn sample_one_from_raw(&self, raw: &[f64], probs: &[f64], rng: &mut Substream) -> Vec<f64> {
        let d = self.dim;
        let k = sample_categorical(probs, rng);

        let (_, mu_off, p_off) = self.comp_offsets(k);
        let mu = &raw[mu_off..mu_off + d];
        let p_raw = &raw[p_off..p_off + Self::tril_count(d)];

        // Draw u ~ t_df(0, I_d), then solve P_k * delta = u via forward substitution.
        let chi2 = sample_chi2(self.df, rng);
        let t_scale = (self.df / chi2).sqrt();
        let mut delta = vec![0.0; d];
        let mut p_idx = 0;
        for i in 0..d {
            let ui = rng.normal_f64() * t_scale;
            let mut rhs = ui;
            for j in 0..i {
                rhs -= p_raw[p_idx] * delta[j];
                p_idx += 1;
            }
            let a_ii = p_raw[p_idx].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
            p_idx += 1;
            delta[i] = rhs / a_ii.exp();
        }
        let mut theta = vec![0.0; d];
        for i in 0..d {
            theta[i] = mu[i] + delta[i];
        }
        theta
    }

    /// Exact sample `theta ~ q(. | summary)` matching [`Self::log_prob`] to machine precision.
    #[must_use]
    pub fn sample_one(&self, summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let (raw, probs) = self.eval_raw_and_probs(summary);
        self.sample_one_from_raw(&raw, &probs, rng)
    }

    /// Evaluate batched `raw_batch` `[b_len, raw_out_dim]` using `faer` GEMM and compute
    /// per-example `log q(theta_j | summary_j)` into `lp_out`, caching `raw_batch` for backward.
    fn forward_batch_log_probs(
        &self,
        thetas: &[f64],
        summaries: &[f64],
        b_len: usize,
        ws: &mut ResMlpBatchWorkspace,
        raw_out: &mut [f64],
        lp_out: &mut [f64],
    ) {
        self.net.forward_batch_cached(summaries, b_len, raw_out, ws);
        let d = self.dim;
        let out_dim = Self::raw_out_dim(d, self.n_components);
        for j in 0..b_len {
            let th = &thetas[j * d..(j + 1) * d];
            let raw = &raw_out[j * out_dim..(j + 1) * out_dim];
            lp_out[j] = self.log_prob_from_raw(th, raw);
        }
    }

    /// Backpropagate per-example weights `weights[j]` through cached `raw_batch` using `faer` GEMM.
    #[allow(clippy::too_many_arguments)]
    fn backward_batch_from_raw(
        &self,
        thetas: &[f64],
        summaries: &[f64],
        raw_batch: &[f64],
        weights: &[f64],
        b_len: usize,
        ws: &mut ResMlpBatchWorkspace,
        grads: &mut ResMlpGrads,
        d_raw_batch: &mut [f64],
        d_summaries_out: &mut [f64],
    ) {
        let d = self.dim;
        let d_f = d as f64;
        let k_n = self.n_components;
        let out_dim = Self::raw_out_dim(d, k_n);
        let tril = Self::tril_count(d);
        let base_const = lgamma(f64::midpoint(self.df, d_f))
            - lgamma(0.5 * self.df)
            - 0.5 * d_f * (self.df * PI).ln();

        d_raw_batch.fill(0.0);
        let mut comp_lps = vec![0.0; k_n];
        let mut pi_probs = vec![0.0; k_n];
        let mut us = vec![0.0; k_n * d];
        let mut sq_norms = vec![0.0; k_n];

        for b in 0..b_len {
            let th = &thetas[b * d..(b + 1) * d];
            let raw = &raw_batch[b * out_dim..(b + 1) * out_dim];
            let d_raw = &mut d_raw_batch[b * out_dim..(b + 1) * out_dim];
            let weight = weights[b];

            let logits = &raw[0..k_n];
            let lse_logits = log_sum_exp(logits);
            for k in 0..k_n {
                pi_probs[k] = (logits[k] - lse_logits).exp();
            }

            for k in 0..k_n {
                let (logit_idx, mu_off, p_off) = self.comp_offsets(k);
                let log_pi = raw[logit_idx] - lse_logits;
                let mu = &raw[mu_off..mu_off + d];
                let p_raw = &raw[p_off..p_off + tril];

                let mut log_det = 0.0;
                let mut sq_norm = 0.0;
                let mut p_idx = 0;
                for i in 0..d {
                    let mut acc = 0.0;
                    for j in 0..i {
                        acc += p_raw[p_idx] * (th[j] - mu[j]);
                        p_idx += 1;
                    }
                    let a_ii = p_raw[p_idx].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                    p_idx += 1;
                    let diag = a_ii.exp();
                    acc += diag * (th[i] - mu[i]);
                    us[k * d + i] = acc;
                    log_det += a_ii;
                    sq_norm += acc * acc;
                }
                sq_norms[k] = sq_norm;
                comp_lps[k] = log_pi + base_const + log_det
                    - f64::midpoint(self.df, d_f) * (sq_norm / self.df).ln_1p();
            }

            let log_q = log_sum_exp(&comp_lps);
            for k in 0..k_n {
                let resp = (comp_lps[k] - log_q).exp();
                let w_k = weight * resp;
                let (logit_idx, mu_off, p_off) = self.comp_offsets(k);

                d_raw[logit_idx] = weight * (resp - pi_probs[k]);
                let coeff = -(self.df + d_f) / (self.df + sq_norms[k]);
                let mu = &raw[mu_off..mu_off + d];
                let p_raw = &raw[p_off..p_off + tril];

                let mut p_idx = 0;
                for i in 0..d {
                    let du_i = w_k * coeff * us[k * d + i];
                    for j in 0..i {
                        let diff_j = th[j] - mu[j];
                        d_raw[p_off + p_idx] += du_i * diff_j;
                        d_raw[mu_off + j] -= du_i * p_raw[p_idx];
                        p_idx += 1;
                    }
                    let raw_a = p_raw[p_idx];
                    let a_ii = raw_a.clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
                    let diag = a_ii.exp();
                    let diff_i = th[i] - mu[i];
                    d_raw[mu_off + i] -= du_i * diag;
                    if raw_a > -LOG_DIAG_CLAMP && raw_a < LOG_DIAG_CLAMP {
                        d_raw[p_off + p_idx] += w_k + du_i * diag * diff_i;
                    }
                    p_idx += 1;
                }
            }
        }

        self.net
            .backward_batch_accum(summaries, d_raw_batch, b_len, ws, grads, d_summaries_out);
    }
}

// ============================================================================
// Head 2: Exact-Jacobian Conditional Rational-Quadratic Spline Coupling Head
// ============================================================================

/// Single conditional RQS coupling layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct RqsCouplingLayer {
    dim: usize,
    active_dims: Vec<usize>,
    passive_dims: Vec<usize>,
    cond_net: ResMlp,
}

/// Exact analytically normalized, exact-Jacobian Conditional RQS Coupling flow head.
///
/// Composes `n_layers` alternating-mask monotonic Rational-Quadratic Spline coupling layers
/// over an exact normal or isotropic Student-$t_\nu$ base distribution (NO ODE solver).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RqsCouplingHead {
    dim: usize,
    n_bins: usize,
    bound: f64,
    base_df: Option<f64>,
    layers: Vec<RqsCouplingLayer>,
}

impl RqsCouplingHead {
    /// Construct a new Conditional RQS Coupling head.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if dimensions, `n_bins`, `bound`, or `base_df` are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        summary_dim: usize,
        dim: usize,
        n_layers: usize,
        n_bins: usize,
        bound: f64,
        base_df: Option<f64>,
        hidden_dim: usize,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if dim == 0 || n_layers == 0 || summary_dim == 0 || hidden_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "RqsCouplingHead dimensions and n_layers must be positive".to_owned(),
            });
        }
        if !(2..=RQS_MAX_BINS).contains(&n_bins) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "RqsCouplingHead n_bins must be in 2..={RQS_MAX_BINS}, got {n_bins}"
                ),
            });
        }
        if !bound.is_finite() || bound <= 0.5 {
            return Err(SbiError::InvalidConfig {
                detail: format!("RqsCouplingHead bound must be finite > 0.5, got {bound}"),
            });
        }
        if let Some(df) = base_df
            && (!df.is_finite() || df <= 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("RqsCouplingHead base_df must be finite > 0, got {df}"),
            });
        }

        let per_dim = rqs_params_per_dim(n_bins);
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let (active_dims, passive_dims) = if dim == 1 {
                (vec![0], Vec::new())
            } else {
                let mut act = Vec::new();
                let mut pas = Vec::new();
                for i in 0..dim {
                    if (i % 2) == (l % 2) {
                        act.push(i);
                    } else {
                        pas.push(i);
                    }
                }
                (act, pas)
            };
            let in_dim = passive_dims.len() + summary_dim;
            let out_dim = active_dims.len() * per_dim;
            // Zero-init output layer so the initial flow is the exact identity!
            let cond_net = ResMlp::new(in_dim, hidden_dim, out_dim, 0.0, rng);
            layers.push(RqsCouplingLayer {
                dim,
                active_dims,
                passive_dims,
                cond_net,
            });
        }
        Ok(Self {
            dim,
            n_bins,
            bound,
            base_df,
            layers,
        })
    }

    fn param_count(&self) -> usize {
        self.layers.iter().map(|l| l.cond_net.param_count()).sum()
    }

    fn base_log_prob(&self, z: &[f64]) -> f64 {
        match self.base_df {
            Some(df) => log_pdf_standard_t(z, df),
            None => log_pdf_standard_normal(z),
        }
    }

    fn base_log_prob_grad(&self, z: &[f64], dz_out: &mut [f64]) {
        match self.base_df {
            Some(df) => {
                let d_f = z.len() as f64;
                let sq: f64 = z.iter().map(|v| v * v).sum();
                let coeff = -(df + d_f) / (df + sq);
                for i in 0..z.len() {
                    dz_out[i] = coeff * z[i];
                }
            }
            None => {
                for i in 0..z.len() {
                    dz_out[i] = -z[i];
                }
            }
        }
    }

    /// Exact normalized `log q(theta | summary) = log p_0(z) + sum_l log |det J_l|`.
    #[must_use]
    pub fn log_prob(&self, theta: &[f64], summary: &[f64]) -> f64 {
        let mut scratch = RqsEvalScratch::new(self, summary.len());
        self.log_prob_with_scratch(theta, summary, &mut scratch)
    }

    fn log_prob_with_scratch(
        &self,
        theta: &[f64],
        summary: &[f64],
        scratch: &mut RqsEvalScratch,
    ) -> f64 {
        let per_dim = rqs_params_per_dim(self.n_bins);
        scratch.x.clear();
        scratch.x.extend_from_slice(theta);
        let mut total_log_det = 0.0;
        for layer in &self.layers {
            scratch.cond_in.clear();
            for &p in &layer.passive_dims {
                scratch.cond_in.push(scratch.x[p]);
            }
            scratch.cond_in.extend_from_slice(summary);
            let raw_len = layer.active_dims.len() * per_dim;
            res_mlp_forward_scratch(
                &layer.cond_net,
                &scratch.cond_in,
                &mut scratch.raw[..raw_len],
                &mut scratch.z0,
                &mut scratch.h0,
                &mut scratch.z1,
                &mut scratch.h1,
            );
            for (a_idx, &dim_idx) in layer.active_dims.iter().enumerate() {
                let raw_slice = &scratch.raw[a_idx * per_dim..(a_idx + 1) * per_dim];
                let (y, ld) =
                    rqs_forward_1d(scratch.x[dim_idx], raw_slice, self.n_bins, self.bound);
                scratch.x[dim_idx] = y;
                total_log_det += ld;
            }
        }
        self.base_log_prob(&scratch.x) + total_log_det
    }

    /// Exact sample `theta ~ q(. | summary)` by drawing `z ~ p_0` and applying exact analytical
    /// inverse RQS coupling layers.
    #[must_use]
    pub fn sample_one(&self, summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let mut scratch = RqsEvalScratch::new(self, summary.len());
        self.sample_one_with_scratch(summary, rng, &mut scratch)
    }

    fn sample_one_with_scratch(
        &self,
        summary: &[f64],
        rng: &mut Substream,
        scratch: &mut RqsEvalScratch,
    ) -> Vec<f64> {
        let per_dim = rqs_params_per_dim(self.n_bins);
        let mut x = vec![0.0; self.dim];
        match self.base_df {
            Some(df) => sample_standard_t(df, rng, &mut x),
            None => rng.fill_normal_f64(&mut x),
        }
        for layer in self.layers.iter().rev() {
            scratch.cond_in.clear();
            for &p in &layer.passive_dims {
                scratch.cond_in.push(x[p]);
            }
            scratch.cond_in.extend_from_slice(summary);
            let raw_len = layer.active_dims.len() * per_dim;
            res_mlp_forward_scratch(
                &layer.cond_net,
                &scratch.cond_in,
                &mut scratch.raw[..raw_len],
                &mut scratch.z0,
                &mut scratch.h0,
                &mut scratch.z1,
                &mut scratch.h1,
            );
            for (a_idx, &dim_idx) in layer.active_dims.iter().enumerate() {
                let raw_slice = &scratch.raw[a_idx * per_dim..(a_idx + 1) * per_dim];
                let (prev_x, _) = rqs_inverse_1d(x[dim_idx], raw_slice, self.n_bins, self.bound);
                x[dim_idx] = prev_x;
            }
        }
        x
    }

    /// Bit-exact batched `log_prob` for `thetas` sharing a single cached `summary`.
    fn log_prob_batch_shared_summary(&self, thetas: &[Vec<f64>], summary: &[f64], out: &mut [f64]) {
        let b_len = thetas.len();
        if b_len == 0 {
            return;
        }
        let d = self.dim;
        let sd = summary.len();
        let per_dim = rqs_params_per_dim(self.n_bins);
        let mut xs = Vec::with_capacity(b_len * d);
        for th in thetas {
            xs.extend_from_slice(th);
        }
        out[..b_len].fill(0.0);
        let mut cond_in = Vec::new();
        let mut raws = Vec::new();
        let mut ws = ResMlpBatchWorkspace::new();

        for layer in &self.layers {
            let pas_d = layer.passive_dims.len();
            let cond_dim = pas_d + sd;
            let raw_dim = layer.active_dims.len() * per_dim;
            cond_in.resize(b_len * cond_dim, 0.0);
            raws.resize(b_len * raw_dim, 0.0);

            for b in 0..b_len {
                let xb = &xs[b * d..(b + 1) * d];
                let cb = &mut cond_in[b * cond_dim..(b + 1) * cond_dim];
                for (pi, &p_idx) in layer.passive_dims.iter().enumerate() {
                    cb[pi] = xb[p_idx];
                }
                cb[pas_d..].copy_from_slice(summary);
            }

            res_mlp_forward_batch_blocked(
                &layer.cond_net,
                &cond_in[..b_len * cond_dim],
                b_len,
                &mut raws[..b_len * raw_dim],
                &mut ws,
            );

            for b in 0..b_len {
                let xb = &mut xs[b * d..(b + 1) * d];
                let raw_b = &raws[b * raw_dim..(b + 1) * raw_dim];
                for (a_idx, &dim_idx) in layer.active_dims.iter().enumerate() {
                    let raw_slice = &raw_b[a_idx * per_dim..(a_idx + 1) * per_dim];
                    let (y, ld) = rqs_forward_1d(xb[dim_idx], raw_slice, self.n_bins, self.bound);
                    xb[dim_idx] = y;
                    out[b] += ld;
                }
            }
        }
        for b in 0..b_len {
            out[b] += self.base_log_prob(&xs[b * d..(b + 1) * d]);
        }
    }

    /// Bit-exact batched inverse transform for pre-drawn base samples `zs: [b_len * d]` sharing `summary`.
    fn invert_batch_shared_summary(&self, zs: &mut [f64], b_len: usize, summary: &[f64]) {
        if b_len == 0 {
            return;
        }
        let d = self.dim;
        let sd = summary.len();
        let per_dim = rqs_params_per_dim(self.n_bins);
        let mut cond_in = Vec::new();
        let mut raws = Vec::new();
        let mut ws = ResMlpBatchWorkspace::new();

        for layer in self.layers.iter().rev() {
            let pas_d = layer.passive_dims.len();
            let cond_dim = pas_d + sd;
            let raw_dim = layer.active_dims.len() * per_dim;
            cond_in.resize(b_len * cond_dim, 0.0);
            raws.resize(b_len * raw_dim, 0.0);

            for b in 0..b_len {
                let xb = &zs[b * d..(b + 1) * d];
                let cb = &mut cond_in[b * cond_dim..(b + 1) * cond_dim];
                for (pi, &p_idx) in layer.passive_dims.iter().enumerate() {
                    cb[pi] = xb[p_idx];
                }
                cb[pas_d..].copy_from_slice(summary);
            }

            res_mlp_forward_batch_blocked(
                &layer.cond_net,
                &cond_in[..b_len * cond_dim],
                b_len,
                &mut raws[..b_len * raw_dim],
                &mut ws,
            );

            for b in 0..b_len {
                let xb = &mut zs[b * d..(b + 1) * d];
                let raw_b = &raws[b * raw_dim..(b + 1) * raw_dim];
                for (a_idx, &dim_idx) in layer.active_dims.iter().enumerate() {
                    let raw_slice = &raw_b[a_idx * per_dim..(a_idx + 1) * per_dim];
                    let (prev_x, _) =
                        rqs_inverse_1d(xb[dim_idx], raw_slice, self.n_bins, self.bound);
                    xb[dim_idx] = prev_x;
                }
            }
        }
    }

    fn sample_base_into(&self, rng: &mut Substream, out: &mut [f64]) {
        match self.base_df {
            Some(df) => sample_standard_t(df, rng, out),
            None => rng.fill_normal_f64(out),
        }
    }

    /// Batched forward pass across `b_len` examples using `faer` GEMM per coupling layer.
    /// Populates `lp_out[..b_len]` and caches layer inputs/outputs for [`Self::backward_batch_from_cache`].
    #[allow(clippy::too_many_arguments)]
    fn forward_batch_cached(
        &self,
        thetas: &[f64],
        summaries: &[f64],
        summary_dim: usize,
        b_len: usize,
        layer_ws: &mut [ResMlpBatchWorkspace],
        xs_cache: &mut [Vec<f64>],
        cond_ins_cache: &mut [Vec<f64>],
        raws_cache: &mut [Vec<f64>],
        lp_out: &mut [f64],
    ) {
        let per_dim = rqs_params_per_dim(self.n_bins);
        let d = self.dim;
        let n_l = self.layers.len();
        xs_cache[0].resize(b_len * d, 0.0);
        xs_cache[0][..b_len * d].copy_from_slice(&thetas[..b_len * d]);
        lp_out[..b_len].fill(0.0);

        for l in 0..n_l {
            let layer = &self.layers[l];
            let pas_d = layer.passive_dims.len();
            let act_d = layer.active_dims.len();
            let cond_dim = pas_d + summary_dim;
            let raw_dim = act_d * per_dim;

            cond_ins_cache[l].resize(b_len * cond_dim, 0.0);
            raws_cache[l].resize(b_len * raw_dim, 0.0);
            xs_cache[l + 1].resize(b_len * d, 0.0);

            {
                let (x_prev, x_next_rest) = xs_cache.split_at_mut(l + 1);
                let x_in = &x_prev[l];
                let x_next = &mut x_next_rest[0];
                x_next[..b_len * d].copy_from_slice(&x_in[..b_len * d]);

                let cond_in = &mut cond_ins_cache[l][..b_len * cond_dim];
                for b in 0..b_len {
                    let xb = &x_in[b * d..(b + 1) * d];
                    let sb = &summaries[b * summary_dim..(b + 1) * summary_dim];
                    let cb = &mut cond_in[b * cond_dim..(b + 1) * cond_dim];
                    for (pi, &p_idx) in layer.passive_dims.iter().enumerate() {
                        cb[pi] = xb[p_idx];
                    }
                    cb[pas_d..].copy_from_slice(sb);
                }

                layer.cond_net.forward_batch_cached(
                    cond_in,
                    b_len,
                    &mut raws_cache[l][..b_len * raw_dim],
                    &mut layer_ws[l],
                );

                let raws = &raws_cache[l][..b_len * raw_dim];
                for b in 0..b_len {
                    let xb_next = &mut x_next[b * d..(b + 1) * d];
                    let raw_b = &raws[b * raw_dim..(b + 1) * raw_dim];
                    for (a_idx, &dim_idx) in layer.active_dims.iter().enumerate() {
                        let raw_slice = &raw_b[a_idx * per_dim..(a_idx + 1) * per_dim];
                        let (y, ld) =
                            rqs_forward_1d(xb_next[dim_idx], raw_slice, self.n_bins, self.bound);
                        xb_next[dim_idx] = y;
                        lp_out[b] += ld;
                    }
                }
            }
        }

        let z_final = &xs_cache[n_l][..b_len * d];
        for b in 0..b_len {
            lp_out[b] += self.base_log_prob(&z_final[b * d..(b + 1) * d]);
        }
    }

    /// Batched backward pass across `b_len` examples using `faer` GEMM per coupling layer.
    #[allow(clippy::too_many_arguments)]
    fn backward_batch_from_cache(
        &self,
        weights: &[f64],
        summary_dim: usize,
        b_len: usize,
        layer_ws: &mut [ResMlpBatchWorkspace],
        xs_cache: &[Vec<f64>],
        cond_ins_cache: &[Vec<f64>],
        raws_cache: &[Vec<f64>],
        layer_grads: &mut [ResMlpGrads],
        d_summaries_out: &mut [f64],
    ) {
        let per_dim = rqs_params_per_dim(self.n_bins);
        let d = self.dim;
        let n_l = self.layers.len();

        let mut dx = vec![0.0; b_len * d];
        let mut dx_prev = vec![0.0; b_len * d];
        let z_final = &xs_cache[n_l][..b_len * d];
        for b in 0..b_len {
            let w = weights[b];
            let zb = &z_final[b * d..(b + 1) * d];
            let dxb = &mut dx[b * d..(b + 1) * d];
            self.base_log_prob_grad(zb, dxb);
            for v in dxb.iter_mut() {
                *v *= w;
            }
        }
        d_summaries_out[..b_len * summary_dim].fill(0.0);

        let mut d_raw = Vec::new();
        let mut d_cond_in = Vec::new();

        for l in (0..n_l).rev() {
            let layer = &self.layers[l];
            let pas_d = layer.passive_dims.len();
            let act_d = layer.active_dims.len();
            let cond_dim = pas_d + summary_dim;
            let raw_dim = act_d * per_dim;

            d_raw.resize(b_len * raw_dim, 0.0);
            d_cond_in.resize(b_len * cond_dim, 0.0);
            dx_prev.copy_from_slice(&dx);

            let x_in = &xs_cache[l][..b_len * d];
            let raws = &raws_cache[l][..b_len * raw_dim];
            for b in 0..b_len {
                let w = weights[b];
                let x_in_b = &x_in[b * d..(b + 1) * d];
                let raw_b = &raws[b * raw_dim..(b + 1) * raw_dim];
                let dx_b = &dx[b * d..(b + 1) * d];
                let dx_prev_b = &mut dx_prev[b * d..(b + 1) * d];
                let d_raw_b = &mut d_raw[b * raw_dim..(b + 1) * raw_dim];

                for (a_idx, &dim_idx) in layer.active_dims.iter().enumerate() {
                    let raw_slice = &raw_b[a_idx * per_dim..(a_idx + 1) * per_dim];
                    let d_raw_slice = &mut d_raw_b[a_idx * per_dim..(a_idx + 1) * per_dim];
                    let dx_a = rqs_backward_1d(
                        x_in_b[dim_idx],
                        raw_slice,
                        self.n_bins,
                        self.bound,
                        dx_b[dim_idx],
                        w,
                        d_raw_slice,
                    );
                    dx_prev_b[dim_idx] = dx_a;
                }
            }

            layer.cond_net.backward_batch_accum(
                &cond_ins_cache[l][..b_len * cond_dim],
                &d_raw[..b_len * raw_dim],
                b_len,
                &mut layer_ws[l],
                &mut layer_grads[l],
                &mut d_cond_in[..b_len * cond_dim],
            );

            for b in 0..b_len {
                let d_cb = &d_cond_in[b * cond_dim..(b + 1) * cond_dim];
                let dx_prev_b = &mut dx_prev[b * d..(b + 1) * d];
                for (p_idx, &dim_idx) in layer.passive_dims.iter().enumerate() {
                    dx_prev_b[dim_idx] += d_cb[p_idx];
                }
                let d_sb = &mut d_summaries_out[b * summary_dim..(b + 1) * summary_dim];
                for j in 0..summary_dim {
                    d_sb[j] += d_cb[pas_d + j];
                }
            }
            core::mem::swap(&mut dx, &mut dx_prev);
        }
    }
}

struct RqsEvalScratch {
    x: Vec<f64>,
    cond_in: Vec<f64>,
    raw: Vec<f64>,
    z0: Vec<f64>,
    h0: Vec<f64>,
    z1: Vec<f64>,
    h1: Vec<f64>,
}

impl RqsEvalScratch {
    fn new(head: &RqsCouplingHead, summary_dim: usize) -> Self {
        let per_dim = rqs_params_per_dim(head.n_bins);
        let max_pas = head
            .layers
            .iter()
            .map(|l| l.passive_dims.len())
            .max()
            .unwrap_or(0);
        let max_act = head
            .layers
            .iter()
            .map(|l| l.active_dims.len())
            .max()
            .unwrap_or(0);
        let max_h = head
            .layers
            .iter()
            .map(|l| l.cond_net.hidden_dim)
            .max()
            .unwrap_or(0);
        Self {
            x: Vec::with_capacity(head.dim),
            cond_in: Vec::with_capacity(max_pas + summary_dim),
            raw: vec![0.0; max_act * per_dim],
            z0: vec![0.0; max_h],
            h0: vec![0.0; max_h],
            z1: vec![0.0; max_h],
            h1: vec![0.0; max_h],
        }
    }
}

struct CachedCapContext {
    summary: Vec<f64>,
    st_cache: Option<(Vec<f64>, Vec<f64>)>,
}

// ============================================================================
// CAP Block Proposal & Training (NLL + Chi-Squared Objective + Self-Distillation)
// ============================================================================

/// Exact normalized density head architecture for [`CapBlockProposal`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CapHeadKind {
    /// Conditional Multivariate Student-$t_\nu$ Mixture.
    StudentTMixture {
        /// Number of mixture components `K`.
        n_components: usize,
        /// Student-$t$ degrees of freedom `nu`.
        df: f64,
    },
    /// Exact-Jacobian Conditional Rational-Quadratic Spline Coupling flow.
    RqsCoupling {
        /// Number of alternating coupling layers.
        n_layers: usize,
        /// Number of monotonic RQS bins per layer (`2..=16`).
        n_bins: usize,
        /// Spline support boundary `B` (`[-B, B]` with identity tails outside).
        bound: f64,
        /// Optional Student-$t$ base degrees of freedom (`None` = standard normal base).
        base_df: Option<f64>,
    },
}

/// Hyperparameters for [`CapBlockProposal`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapConfig {
    /// Per-item observation dimension `d_x` in a block's observation set.
    pub item_dim: usize,
    /// Global hyperparameter dimension `d_phi` conditioning the block (0 if none).
    pub hyper_dim: usize,
    /// Block parameter dimension `d_theta` (typically 1--4).
    pub param_dim: usize,
    /// Elementwise `DeepSets` hidden width.
    pub elem_hidden: usize,
    /// Pooled summary embedding dimension `d_s`.
    pub summary_dim: usize,
    /// Density head hidden width.
    pub head_hidden: usize,
    /// Exact density head choice.
    pub head_kind: CapHeadKind,
    /// Defensive Student-$t$ mixture weight `lambda in (0, 1)`.
    pub defensive_lambda: f64,
    /// Scale of the defensive isotropic Student-$t$ component.
    pub defensive_scale: f64,
    /// Degrees of freedom of the defensive Student-$t$ component.
    pub defensive_df: f64,
    /// NLL warm-start epochs.
    pub nll_epochs: usize,
    /// Sampler-cost $\chi^2$ fine-tuning epochs (`log E_pi[pi / q_def]`).
    pub chi2_epochs: usize,
    /// Mini-batch size.
    pub batch_size: usize,
    /// Adam learning rate.
    pub learning_rate: f64,
    /// L2 weight decay.
    pub weight_decay: f64,
    /// Deterministic Philox root seed.
    pub seed: u64,
}

impl Default for CapConfig {
    fn default() -> Self {
        Self {
            item_dim: 1,
            hyper_dim: 0,
            param_dim: 2,
            elem_hidden: 24,
            summary_dim: 16,
            head_hidden: 24,
            head_kind: CapHeadKind::StudentTMixture {
                n_components: 3,
                df: 6.0,
            },
            defensive_lambda: 0.05,
            defensive_scale: 3.0,
            defensive_df: 5.0,
            nll_epochs: 40,
            chi2_epochs: 20,
            batch_size: 32,
            learning_rate: 5e-3,
            weight_decay: 1e-4,
            seed: 42,
        }
    }
}

/// Training summary returned by [`CapBlockProposal::fit`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapTrainingSummary {
    /// Number of training block datasets.
    pub n_train: usize,
    /// Mean NLL before training.
    pub initial_nll: f64,
    /// Mean NLL after NLL warm-start.
    pub post_nll_stage: f64,
    /// Final mean NLL after $\chi^2$ stage.
    pub final_nll: f64,
    /// Final $\log \mathbb{E}[\pi / q_{\text{def}}]$ proxy (if target log-densities were supplied).
    pub final_log_chi2_loss: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum CapHead {
    StudentTMixture(StudentTMixtureHead),
    RqsCoupling(RqsCouplingHead),
}

impl CapHead {
    fn adam_step(
        &mut self,
        grads: &CapHeadGrads,
        adam: &mut AdamState,
        offset: &mut usize,
        step: AdamStep,
    ) {
        match (self, grads) {
            (Self::StudentTMixture(h), CapHeadGrads::StudentTMixture(g)) => {
                h.net.adam_step(g, adam, offset, step);
            }
            (Self::RqsCoupling(h), CapHeadGrads::RqsCoupling(gs)) => {
                for (layer, g) in h.layers.iter_mut().zip(gs.iter()) {
                    layer.cond_net.adam_step(g, adam, offset, step);
                }
            }
            _ => unreachable!(),
        }
    }
}

enum CapHeadGrads {
    StudentTMixture(ResMlpGrads),
    RqsCoupling(Vec<ResMlpGrads>),
}

impl CapHeadGrads {
    fn zeros_like(head: &CapHead) -> Self {
        match head {
            CapHead::StudentTMixture(h) => Self::StudentTMixture(ResMlpGrads::zeros_like(&h.net)),
            CapHead::RqsCoupling(h) => Self::RqsCoupling(
                h.layers
                    .iter()
                    .map(|l| ResMlpGrads::zeros_like(&l.cond_net))
                    .collect(),
            ),
        }
    }

    fn zero(&mut self) {
        match self {
            Self::StudentTMixture(g) => g.zero(),
            Self::RqsCoupling(gs) => {
                for g in gs {
                    g.zero();
                }
            }
        }
    }

    fn grad_sq_norm(&self) -> f64 {
        match self {
            Self::StudentTMixture(g) => g.grad_sq_norm(),
            Self::RqsCoupling(gs) => gs.iter().map(ResMlpGrads::grad_sq_norm).sum(),
        }
    }
}

fn validate_defensive_lambda(defensive_lambda: f64) -> Result<(), SbiError> {
    if !defensive_lambda.is_finite() || defensive_lambda <= 0.0 || defensive_lambda >= 1.0 {
        return Err(SbiError::InvalidConfig {
            detail: format!("defensive_lambda must be strictly in (0, 1), got {defensive_lambda}"),
        });
    }
    Ok(())
}

/// Compositional Amortised Block Proposal (`CAP`) combining a permutation-invariant
/// [`DeepSetEncoder`], an exact normalized density head ([`StudentTMixtureHead`] or
/// [`RqsCouplingHead`]), and a full-support defensive mixture component (either heavy-tailed
/// Student-$t$ or the exact block prior [`PriorDefensiveProposal`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapBlockProposal {
    config: CapConfig,
    encoder: DeepSetEncoder,
    head: CapHead,
    defensive: DefensiveComponent,
    block_id: usize,
}

/// Single training block example `(items, hyperparams, theta, optional log_target_density)`.
#[derive(Clone, Debug)]
pub struct CapBlockExample<'a> {
    /// Variable-length block observations `[M][item_dim]`.
    pub items: &'a [Vec<f64>],
    /// Global hyperparameters `phi` (`[hyper_dim]`).
    pub hyperparams: &'a [f64],
    /// Block parameter draw `theta_block` (`[param_dim]`).
    pub theta: &'a [f64],
    /// Optional unnormalized target log-density `log pi(theta_block | items, phi)` for exact
    /// $\chi^2$ sampler-cost training.
    pub target_log_prob: Option<f64>,
}

impl CapBlockProposal {
    /// Construct an untrained [`CapBlockProposal`] from `config` using the default isotropic
    /// [`StudentTDefensiveProposal`] defensive component.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `defensive_lambda` is not strictly in `(0, 1)`
    /// (`F-4`: required for the Lean-proved `C / lambda` finite-variance bound) or any other
    /// configuration parameter is invalid.
    pub fn new(config: CapConfig, block_id: usize) -> Result<Self, SbiError> {
        validate_defensive_lambda(config.defensive_lambda)?;
        let defensive = StudentTDefensiveProposal::isotropic(
            config.param_dim,
            config.defensive_scale,
            config.defensive_df,
            ProposalScope::Block {
                block_id,
                dim: config.param_dim,
            },
        )?;
        Self::with_defensive(config, block_id, DefensiveComponent::StudentT(defensive))
    }

    /// Construct an untrained [`CapBlockProposal`] using the exact IR block prior as its
    /// defensive component (`F-4`), unlocking Lean's `cap_weight_bounded_likelihood`
    /// (`w <= L_max / lambda`) and eliminating out-of-support defensive draws.
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] or [`SbiError::DimensionMismatch`] if `config` or
    /// `prior` is invalid.
    pub fn with_prior_defensive(
        config: CapConfig,
        block_id: usize,
        prior: PriorDefensiveProposal,
    ) -> Result<Self, SbiError> {
        Self::with_defensive(config, block_id, DefensiveComponent::Prior(prior))
    }

    /// Construct an untrained [`CapBlockProposal`] with an explicit [`DefensiveComponent`].
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] if `defensive_lambda` is not strictly in `(0, 1)`,
    /// or [`SbiError::DimensionMismatch`] if `defensive.dim() != config.param_dim`.
    pub fn with_defensive(
        config: CapConfig,
        block_id: usize,
        defensive: DefensiveComponent,
    ) -> Result<Self, SbiError> {
        validate_defensive_lambda(config.defensive_lambda)?;
        if defensive.dim() != config.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: config.param_dim,
                actual: defensive.dim(),
            });
        }
        let mut rng = Substream::new(config.seed, PhaseDomain::Pilot, 0, 0);
        let encoder = DeepSetEncoder::new(
            config.item_dim,
            config.hyper_dim,
            config.elem_hidden,
            config.summary_dim,
            &mut rng,
        )?;
        let head = match config.head_kind {
            CapHeadKind::StudentTMixture { n_components, df } => {
                CapHead::StudentTMixture(StudentTMixtureHead::new(
                    config.summary_dim,
                    config.param_dim,
                    n_components,
                    df,
                    config.head_hidden,
                    &mut rng,
                )?)
            }
            CapHeadKind::RqsCoupling {
                n_layers,
                n_bins,
                bound,
                base_df,
            } => CapHead::RqsCoupling(RqsCouplingHead::new(
                config.summary_dim,
                config.param_dim,
                n_layers,
                n_bins,
                bound,
                base_df,
                config.head_hidden,
                &mut rng,
            )?),
        };
        Ok(Self {
            config,
            encoder,
            head,
            defensive,
            block_id,
        })
    }

    /// Reference to the defensive mixture component (`StudentT` or `Prior`).
    #[must_use]
    pub const fn defensive(&self) -> &DefensiveComponent {
        &self.defensive
    }

    /// Reference to the underlying [`DeepSetEncoder`].
    #[must_use]
    pub const fn encoder(&self) -> &DeepSetEncoder {
        &self.encoder
    }

    /// Configuration of this CAP proposal.
    #[must_use]
    pub const fn config(&self) -> &CapConfig {
        &self.config
    }

    fn total_params(&self) -> usize {
        self.encoder.param_count()
            + match &self.head {
                CapHead::StudentTMixture(h) => h.param_count(),
                CapHead::RqsCoupling(h) => h.param_count(),
            }
    }

    /// Exact normalized neural component log-density `log q_psi(theta | items, hyperparams)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch.
    pub fn log_prob_neural(
        &self,
        theta: &[f64],
        items: &[Vec<f64>],
        hyperparams: &[f64],
    ) -> Result<f64, SbiError> {
        if theta.len() != self.config.param_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.config.param_dim,
                actual: theta.len(),
            });
        }
        let summary = self.encoder.encode(items, hyperparams)?;
        Ok(match &self.head {
            CapHead::StudentTMixture(h) => h.log_prob(theta, &summary),
            CapHead::RqsCoupling(h) => h.log_prob(theta, &summary),
        })
    }

    /// Exact normalized defensive mixture log-density
    /// `log((1 - lambda) q_psi(theta | s) + lambda q_def(theta))`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch.
    pub fn log_prob_block(
        &self,
        theta: &[f64],
        items: &[Vec<f64>],
        hyperparams: &[f64],
    ) -> Result<f64, SbiError> {
        let lp_neural = self.log_prob_neural(theta, items, hyperparams)?;
        let lam = self.config.defensive_lambda;
        let lp_def =
            self.defensive
                .eval_log_prob(theta)
                .ok_or_else(|| SbiError::NumericalFailure {
                    detail: "defensive component evaluation failed".to_owned(),
                })?;
        Ok(log_add_exp((1.0 - lam).ln() + lp_neural, lam.ln() + lp_def))
    }

    fn prepare_context_from_summary(&self, summary: Vec<f64>) -> CachedCapContext {
        let st_cache = match &self.head {
            CapHead::StudentTMixture(h) => Some(h.eval_raw_and_probs(&summary)),
            CapHead::RqsCoupling(_) => None,
        };
        CachedCapContext { summary, st_cache }
    }

    fn prepare_context_flat(
        &self,
        flat_items: &[f64],
        hyperparams: &[f64],
    ) -> Result<CachedCapContext, SbiError> {
        let summary = self.encoder.encode_flat(flat_items, hyperparams)?;
        Ok(self.prepare_context_from_summary(summary))
    }

    fn sample_from_cached(
        &self,
        n: usize,
        cached: &CachedCapContext,
        hyperparams: &[f64],
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let lam = self.config.defensive_lambda;
        let d = self.config.param_dim;
        let dummy_ctx = ProposalContext::block(self.block_id, &[], hyperparams);
        match (&self.head, &cached.st_cache) {
            (CapHead::StudentTMixture(h), Some((raw, probs))) => {
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    if lam > 0.0 && rng.uniform_f64() < lam {
                        let mut draw = self.defensive.sample(1, dummy_ctx, rng)?;
                        out.push(draw.pop().unwrap_or_default());
                    } else {
                        out.push(h.sample_one_from_raw(raw, probs, rng));
                    }
                }
                Ok(out)
            }
            (CapHead::RqsCoupling(h), _) => {
                // Draw all random numbers in exact sequential order, then batch-invert RQS draws.
                let mut out: Vec<Vec<f64>> = vec![Vec::new(); n];
                let mut rqs_positions = Vec::with_capacity(n);
                let mut rqs_zs = Vec::with_capacity(n * d);
                let mut z_tmp = vec![0.0; d];
                for slot in &mut out {
                    if lam > 0.0 && rng.uniform_f64() < lam {
                        let mut draw = self.defensive.sample(1, dummy_ctx, rng)?;
                        *slot = draw.pop().unwrap_or_default();
                    } else {
                        h.sample_base_into(rng, &mut z_tmp);
                        rqs_zs.extend_from_slice(&z_tmp);
                        rqs_positions.push(usize::MAX);
                    }
                }
                if !rqs_positions.is_empty() {
                    let count = rqs_positions.len();
                    h.invert_batch_shared_summary(&mut rqs_zs, count, &cached.summary);
                    let mut pos = 0;
                    for slot in &mut out {
                        if slot.is_empty() {
                            *slot = rqs_zs[pos * d..(pos + 1) * d].to_vec();
                            pos += 1;
                        }
                    }
                }
                Ok(out)
            }
            _ => unreachable!(),
        }
    }

    fn log_prob_batch_from_cached(
        &self,
        thetas: &[Vec<f64>],
        cached: &CachedCapContext,
    ) -> Option<Vec<f64>> {
        let d = self.config.param_dim;
        let lam = self.config.defensive_lambda;
        let log_1m_lam = (1.0 - lam).ln();
        let log_lam = lam.ln();
        let mut out = Vec::with_capacity(thetas.len());
        match (&self.head, &cached.st_cache) {
            (CapHead::StudentTMixture(h), Some((raw, _))) => {
                let mut comp_lps = Vec::with_capacity(h.n_components);
                let mut u = vec![0.0; d];
                for th in thetas {
                    if th.len() != d {
                        return None;
                    }
                    let lp_neural = h.log_prob_from_raw_scratch(th, raw, &mut comp_lps, &mut u);
                    let lp_def = self.defensive.eval_log_prob(th)?;
                    out.push(log_add_exp(log_1m_lam + lp_neural, log_lam + lp_def));
                }
            }
            (CapHead::RqsCoupling(h), _) => {
                for th in thetas {
                    if th.len() != d {
                        return None;
                    }
                }
                let mut lp_neurals = vec![0.0; thetas.len()];
                h.log_prob_batch_shared_summary(thetas, &cached.summary, &mut lp_neurals);
                for (th, lp_neural) in thetas.iter().zip(lp_neurals) {
                    let lp_def = self.defensive.eval_log_prob(th)?;
                    out.push(log_add_exp(log_1m_lam + lp_neural, log_lam + lp_def));
                }
            }
            _ => unreachable!(),
        }
        Some(out)
    }

    /// Sample `n` exact draws from the defensive mixture `q_def(theta | items, hyperparams)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch.
    pub fn sample_block(
        &self,
        n: usize,
        items: &[Vec<f64>],
        hyperparams: &[f64],
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let summary = self.encoder.encode(items, hyperparams)?;
        let cached = self.prepare_context_from_summary(summary);
        self.sample_from_cached(n, &cached, hyperparams, rng)
    }

    /// Train this [`CapBlockProposal`] with Adam on NLL warm-start followed by the sampler-cost
    /// $\chi^2$ objective `log E_pi[pi / q_def]`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `examples` is empty or dimensions mismatch.
    pub fn fit(
        &mut self,
        examples: &[CapBlockExample<'_>],
    ) -> Result<CapTrainingSummary, SbiError> {
        if examples.is_empty() {
            return Err(SbiError::InsufficientData {
                detail: "CAP training requires at least 1 block example".to_owned(),
            });
        }
        let initial_nll = self.mean_nll(examples)?;
        let mut adam = AdamState::new(self.total_params());
        let mut rng = Substream::new(self.config.seed, PhaseDomain::Pilot, 1, 0);

        // Stage 1: NLL warm-start
        self.run_epochs(
            examples,
            self.config.nll_epochs,
            false,
            self.config.learning_rate,
            &mut adam,
            &mut rng,
        )?;
        let post_nll_stage = self.mean_nll(examples)?;

        // Stage 2: Sampler-cost chi^2 objective (when target_log_prob is available, uses exact
        // importance-weighted chi^2 gradient; otherwise uses defensive-weighted NLL).
        let has_target_lp = examples.iter().all(|e| e.target_log_prob.is_some());
        if self.config.chi2_epochs > 0 {
            self.run_epochs(
                examples,
                self.config.chi2_epochs,
                has_target_lp,
                self.config.learning_rate * 0.4,
                &mut adam,
                &mut rng,
            )?;
        }
        let final_nll = self.mean_nll(examples)?;
        let final_log_chi2_loss = if has_target_lp {
            Some(self.mean_log_chi2(examples)?)
        } else {
            None
        };

        Ok(CapTrainingSummary {
            n_train: examples.len(),
            initial_nll,
            post_nll_stage,
            final_nll,
            final_log_chi2_loss,
        })
    }

    /// Online self-distillation: update `q_psi` directly from exact posterior draws produced by
    /// Block CSIR (or exact MCMC) to strictly reduce `chi^2` across sequential datasets.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `exact_examples` is empty or dimensions mismatch.
    pub fn distill_exact_draws(
        &mut self,
        exact_examples: &[CapBlockExample<'_>],
        epochs: usize,
        learning_rate: f64,
        seed: u64,
    ) -> Result<f64, SbiError> {
        if exact_examples.is_empty() {
            return Err(SbiError::InsufficientData {
                detail: "distill_exact_draws requires at least 1 exact posterior draw".to_owned(),
            });
        }
        let mut adam = AdamState::new(self.total_params());
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 7, 0);
        let has_target_lp = exact_examples.iter().all(|e| e.target_log_prob.is_some());
        self.run_epochs(
            exact_examples,
            epochs,
            has_target_lp,
            learning_rate,
            &mut adam,
            &mut rng,
        )?;
        self.mean_nll(exact_examples)
    }

    fn mean_nll(&self, examples: &[CapBlockExample<'_>]) -> Result<f64, SbiError> {
        let mut sum = 0.0;
        for ex in examples {
            sum -= self.log_prob_block(ex.theta, ex.items, ex.hyperparams)?;
        }
        Ok(sum / (examples.len() as f64))
    }

    fn mean_log_chi2(&self, examples: &[CapBlockExample<'_>]) -> Result<f64, SbiError> {
        let mut log_ratios = Vec::with_capacity(examples.len());
        for ex in examples {
            let lp_t = ex.target_log_prob.unwrap_or(0.0);
            let lp_q = self.log_prob_block(ex.theta, ex.items, ex.hyperparams)?;
            log_ratios.push(lp_t - lp_q);
        }
        Ok(log_sum_exp(&log_ratios) - (examples.len() as f64).ln())
    }

    #[allow(clippy::too_many_lines)]
    fn run_epochs(
        &mut self,
        examples: &[CapBlockExample<'_>],
        epochs: usize,
        use_chi2_objective: bool,
        base_lr: f64,
        adam: &mut AdamState,
        rng: &mut Substream,
    ) -> Result<(), SbiError> {
        let n = examples.len();
        let bs = self.config.batch_size.clamp(1, n);
        let d = self.config.param_dim;
        let sd = self.config.summary_dim;
        let lam = self.config.defensive_lambda;
        let log_1m_lam = (1.0 - lam).ln();
        let log_lam = lam.ln();

        let mut order: Vec<usize> = (0..n).collect();
        let mut enc_grads = DeepSetGrads::zeros_like(&self.encoder);
        let mut head_grads = CapHeadGrads::zeros_like(&self.head);

        let mut summaries = vec![0.0; bs * sd];
        let mut d_summaries = vec![0.0; bs * sd];
        let mut thetas_batch = vec![0.0; bs * d];
        let mut lp_neural = vec![0.0; bs];
        let mut lp_def = vec![0.0; bs];
        let mut lp_block = vec![0.0; bs];
        let mut log_r = vec![0.0; bs];
        let mut eff_weights = vec![0.0; bs];

        // Reusable head workspaces (zero per-batch reallocation).
        let mut st_ws = ResMlpBatchWorkspace::new();
        let mut st_raw = Vec::new();
        let mut st_d_raw = Vec::new();
        let n_rqs_layers = match &self.head {
            CapHead::RqsCoupling(h) => h.layers.len(),
            CapHead::StudentTMixture(_) => 0,
        };
        let mut rqs_ws = vec![ResMlpBatchWorkspace::new(); n_rqs_layers];
        let mut rqs_xs = vec![Vec::new(); n_rqs_layers + 1];
        let mut rqs_cond_ins = vec![Vec::new(); n_rqs_layers];
        let mut rqs_raws = vec![Vec::new(); n_rqs_layers];

        for ep in 0..epochs {
            shuffle_indices(&mut order, rng);
            let prog = (ep as f64) / (epochs.max(1) as f64);
            let lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (PI * prog).cos()));

            let mut start = 0;
            while start < n {
                let end = (start + bs).min(n);
                let batch = &order[start..end];
                let b_len = batch.len();

                for (j, &idx) in batch.iter().enumerate() {
                    let th = examples[idx].theta;
                    if th.len() != d {
                        return Err(SbiError::DimensionMismatch {
                            expected: d,
                            actual: th.len(),
                        });
                    }
                    thetas_batch[j * d..(j + 1) * d].copy_from_slice(th);
                    lp_def[j] = self.defensive.eval_log_prob(th).unwrap_or(-1e6);
                }

                // 1. Encode all examples in the minibatch (parallel with `rayon` feature).
                #[cfg(feature = "parallel")]
                let enc_caches: Vec<DeepSetCache> = {
                    let results: Vec<Result<(DeepSetCache, Vec<f64>), SbiError>> = batch
                        .par_iter()
                        .map(|&idx| {
                            let ex = &examples[idx];
                            let mut s = vec![0.0; sd];
                            let cache =
                                self.encoder
                                    .forward_cached(ex.items, ex.hyperparams, &mut s)?;
                            Ok((cache, s))
                        })
                        .collect();
                    let mut caches = Vec::with_capacity(b_len);
                    for (j, res) in results.into_iter().enumerate() {
                        let (cache, s) = res?;
                        summaries[j * sd..(j + 1) * sd].copy_from_slice(&s);
                        caches.push(cache);
                    }
                    caches
                };
                #[cfg(not(feature = "parallel"))]
                let enc_caches: Vec<DeepSetCache> = {
                    let mut caches = Vec::with_capacity(b_len);
                    for (j, &idx) in batch.iter().enumerate() {
                        let ex = &examples[idx];
                        let cache = self.encoder.forward_cached(
                            ex.items,
                            ex.hyperparams,
                            &mut summaries[j * sd..(j + 1) * sd],
                        )?;
                        caches.push(cache);
                    }
                    caches
                };

                // 2. Batched `faer` GEMM head forward (single pass serves both NLL and chi^2).
                match &self.head {
                    CapHead::StudentTMixture(h) => {
                        let out_dim = StudentTMixtureHead::raw_out_dim(d, h.n_components);
                        st_raw.resize(b_len * out_dim, 0.0);
                        st_d_raw.resize(b_len * out_dim, 0.0);
                        h.forward_batch_log_probs(
                            &thetas_batch[..b_len * d],
                            &summaries[..b_len * sd],
                            b_len,
                            &mut st_ws,
                            &mut st_raw[..b_len * out_dim],
                            &mut lp_neural[..b_len],
                        );
                    }
                    CapHead::RqsCoupling(h) => {
                        h.forward_batch_cached(
                            &thetas_batch[..b_len * d],
                            &summaries[..b_len * sd],
                            sd,
                            b_len,
                            &mut rqs_ws,
                            &mut rqs_xs,
                            &mut rqs_cond_ins,
                            &mut rqs_raws,
                            &mut lp_neural[..b_len],
                        );
                    }
                }

                // 3. Compute exact importance weights (chi^2 or uniform) and defensive chain rule.
                if use_chi2_objective {
                    for (j, &idx) in batch.iter().enumerate() {
                        let lp_q = log_add_exp(log_1m_lam + lp_neural[j], log_lam + lp_def[j]);
                        lp_block[j] = lp_q;
                        log_r[j] = examples[idx].target_log_prob.unwrap_or(0.0) - lp_q;
                    }
                    let lse = log_sum_exp(&log_r[..b_len]);
                    for j in 0..b_len {
                        let sw = (log_r[j] - lse).exp();
                        let resp = (log_1m_lam + lp_neural[j] - lp_block[j]).exp();
                        eff_weights[j] = -sw * resp;
                    }
                } else {
                    let inv_b = 1.0 / (b_len as f64);
                    for j in 0..b_len {
                        let lp_q = log_add_exp(log_1m_lam + lp_neural[j], log_lam + lp_def[j]);
                        let resp = (log_1m_lam + lp_neural[j] - lp_q).exp();
                        eff_weights[j] = -inv_b * resp;
                    }
                }

                // 4. Batched `faer` GEMM head backward.
                enc_grads.zero();
                head_grads.zero();
                match (&self.head, &mut head_grads) {
                    (CapHead::StudentTMixture(h), CapHeadGrads::StudentTMixture(g)) => {
                        let out_dim = StudentTMixtureHead::raw_out_dim(d, h.n_components);
                        h.backward_batch_from_raw(
                            &thetas_batch[..b_len * d],
                            &summaries[..b_len * sd],
                            &st_raw[..b_len * out_dim],
                            &eff_weights[..b_len],
                            b_len,
                            &mut st_ws,
                            g,
                            &mut st_d_raw[..b_len * out_dim],
                            &mut d_summaries[..b_len * sd],
                        );
                    }
                    (CapHead::RqsCoupling(h), CapHeadGrads::RqsCoupling(gs)) => {
                        h.backward_batch_from_cache(
                            &eff_weights[..b_len],
                            sd,
                            b_len,
                            &mut rqs_ws,
                            &rqs_xs,
                            &rqs_cond_ins,
                            &rqs_raws,
                            gs,
                            &mut d_summaries[..b_len * sd],
                        );
                    }
                    _ => unreachable!(),
                }

                // 5. Encoder backward (parallel per-example gradient computation + deterministic sum).
                #[cfg(feature = "parallel")]
                {
                    let per_ex_grads: Vec<DeepSetGrads> = (0..b_len)
                        .into_par_iter()
                        .map(|j| {
                            let mut g = DeepSetGrads::zeros_like(&self.encoder);
                            self.encoder.backward_accum(
                                &d_summaries[j * sd..(j + 1) * sd],
                                &enc_caches[j],
                                &mut g,
                            );
                            g
                        })
                        .collect();
                    for g in &per_ex_grads {
                        enc_grads.add_assign(g);
                    }
                }
                #[cfg(not(feature = "parallel"))]
                {
                    for j in 0..b_len {
                        self.encoder.backward_accum(
                            &d_summaries[j * sd..(j + 1) * sd],
                            &enc_caches[j],
                            &mut enc_grads,
                        );
                    }
                }

                // 6. Zero-allocation in-place AdamW step.
                let grad_sq = enc_grads.grad_sq_norm() + head_grads.grad_sq_norm();
                if let Some(step) = adam.begin_step(grad_sq, lr, self.config.weight_decay, 5.0) {
                    let mut offset = 0;
                    self.encoder.adam_step(&enc_grads, adam, &mut offset, step);
                    self.head.adam_step(&head_grads, adam, &mut offset, step);
                }

                start = end;
            }
        }
        Ok(())
    }
}

impl ExternalProposalAdapter for CapBlockProposal {
    fn dim(&self) -> usize {
        self.config.param_dim
    }

    fn scope(&self) -> ProposalScope {
        ProposalScope::Block {
            block_id: self.block_id,
            dim: self.config.param_dim,
        }
    }

    fn sample(
        &self,
        n: usize,
        context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, SbiError> {
        let cached = self.prepare_context_flat(context.data, context.hyperparams)?;
        self.sample_from_cached(n, &cached, context.hyperparams, rng)
    }

    fn log_prob(&self, theta: &[f64], context: ProposalContext<'_>) -> Option<f64> {
        if theta.len() != self.config.param_dim {
            return None;
        }
        let cached = self
            .prepare_context_flat(context.data, context.hyperparams)
            .ok()?;
        let lp_neural = match (&self.head, &cached.st_cache) {
            (CapHead::StudentTMixture(h), Some((raw, _))) => h.log_prob_from_raw(theta, raw),
            (CapHead::RqsCoupling(h), _) => h.log_prob(theta, &cached.summary),
            _ => unreachable!(),
        };
        let lam = self.config.defensive_lambda;
        let lp_def = self.defensive.eval_log_prob(theta)?;
        Some(log_add_exp((1.0 - lam).ln() + lp_neural, lam.ln() + lp_def))
    }

    fn log_prob_batch(
        &self,
        thetas: &[Vec<f64>],
        context: ProposalContext<'_>,
    ) -> Option<Vec<f64>> {
        let cached = self
            .prepare_context_flat(context.data, context.hyperparams)
            .ok()?;
        self.log_prob_batch_from_cached(thetas, &cached)
    }

    fn sample_and_log_prob_with_incumbent(
        &self,
        incumbent: &[f64],
        n_fresh: usize,
        context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<SampleAndLogProbBatch, SbiError> {
        let cached = self.prepare_context_flat(context.data, context.hyperparams)?;
        let fresh = self.sample_from_cached(n_fresh, &cached, context.hyperparams, rng)?;
        let mut candidates = Vec::with_capacity(1 + fresh.len());
        candidates.push(incumbent.to_vec());
        candidates.extend(fresh);
        let log_probs = self.log_prob_batch_from_cached(&candidates, &cached);
        Ok((candidates, log_probs))
    }

    fn trained_prior_log_prob(&self, theta: &[f64]) -> Option<f64> {
        self.defensive.eval_log_prob(theta)
    }
}

// ============================================================================
// Exact Block Conditional SIR + Square-Root Allocation Law
// ============================================================================

/// Exact discrete **Square-Root Allocation Law** for Block Conditional SIR (`F-1`,
/// Lean theorem `SbiCalibration.sqrt_alloc_integer_step`):
///
/// Minimizes `(a + m) * (1 + 2 * (1 + chi2) / m)` over integer fresh-candidate counts `m >= 1`,
/// where `a = c_ratio` when the incumbent target log-density is cached (`incumbent_cached = true`)
/// and `a = c_ratio + 1` when the incumbent must be re-evaluated (`incumbent_cached = false`).
///
/// Going from `m` to `m + 1` fresh candidates improves total cost×IAT iff `ab > m * (m + 1)`
/// with `ab = 2 * (1 + chi2) * a`. Always returns `K = 1 + m >= 2`.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn sqrt_alloc_integer_step(chi2_hat: f64, c_ratio: f64, incumbent_cached: bool) -> usize {
    if !chi2_hat.is_finite() || !c_ratio.is_finite() || c_ratio < 0.0 {
        return 2;
    }
    let a_cost = if incumbent_cached {
        c_ratio
    } else {
        c_ratio + 1.0
    };
    if a_cost <= 0.0 {
        return 2;
    }
    let chi2 = chi2_hat.max(0.0);
    let ab = 2.0 * (1.0 + chi2) * a_cost;
    if !ab.is_finite() {
        return usize::MAX;
    }
    let mut m = ab.sqrt().floor().max(1.0) as usize;
    if m < usize::MAX && ab > (m as f64) * ((m.saturating_add(1)) as f64) {
        m = m.saturating_add(1);
    }
    1_usize.saturating_add(m)
}

/// Zero-magic-number **Square-Root Allocation Law** for Block Conditional SIR
/// (cached-incumbent exact discrete optimum via [`sqrt_alloc_integer_step`]).
///
/// `c_ratio = c_phi / (N * c_{block,i})`. Always returns at least `2` so at least 1 fresh
/// candidate competes with the incumbent.
#[must_use]
pub fn square_root_allocation_k(chi2_hat: f64, c_ratio: f64) -> usize {
    sqrt_alloc_integer_step(chi2_hat, c_ratio, true)
}

/// Output of one exact $\pi$-invariant Block Conditional SIR step ([`block_csir_step`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockCsirResult {
    /// Next block state `theta_next` drawn from the exact Conditional SIR kernel.
    pub next_state: Vec<f64>,
    /// Exact unnormalized target log-density `log pi(next_state)` of the chosen candidate,
    /// ready to be passed as `incumbent_log_target` on the next CSIR step if global `phi` is
    /// unchanged (`F-1` incumbent caching).
    pub next_log_target: Option<f64>,
    /// Rao-Blackwellized first-moment expectation `sum_{k=1}^K w_bar_k * theta^{(k)}`.
    pub rb_mean: Vec<f64>,
    /// Rao-Blackwellized second-moment expectation `sum_{k=1}^K w_bar_k * (theta^{(k)})^2`.
    pub rb_second_moment: Vec<f64>,
    /// Unbiased block log-evidence estimate `log Z_hat_i` computed strictly from the `K - 1`
    /// fresh independent proposals (independent of the incumbent).
    pub log_evidence_est: f64,
    /// Estimated importance-weight $\hat{\chi}_i^2$ discrepancy from the `K - 1` fresh proposals.
    pub chi2_hat: f64,
    /// Kish effective sample size across all `K` candidates.
    pub ess: f64,
    /// `true` iff one of the `K - 1` fresh proposals replaced the incumbent.
    pub accepted_fresh: bool,
}

/// Execute one exact $\pi$-invariant **Block Conditional SIR** update:
///
/// Competes the incumbent `incumbent` against `k_candidates - 1` fresh draws from `proposal`,
/// evaluates exact unnormalized target log-densities via `log_target`, returns the next state,
/// its cached target log-density (`next_log_target`), Rao-Blackwellized moments, unbiased block
/// evidence `log Z_hat_i` (strictly from fresh draws), and estimated `chi2_hat`.
///
/// When `incumbent_log_target` is `Some(lp_inc)` (e.g., global hyperparameters `phi` did not
/// change since the previous CSIR step), `log_target` is NOT re-evaluated on `incumbent`,
/// reducing target evaluations from `K` to `K - 1` (`F-1`).
///
/// # Errors
/// Returns [`SbiError`] if `k_candidates < 2`, dimensions mismatch, or proposal lacks `log_prob`.
#[allow(clippy::too_many_lines)]
pub fn block_csir_step<P, F>(
    incumbent: &[f64],
    incumbent_log_target: Option<f64>,
    k_candidates: usize,
    proposal: &P,
    context: ProposalContext<'_>,
    mut log_target: F,
    rng: &mut Substream,
) -> Result<BlockCsirResult, SbiError>
where
    P: ExternalProposalAdapter,
    F: FnMut(&[f64]) -> Result<EvalOutcome<f64>, SbiError>,
{
    if k_candidates < 2 {
        return Err(SbiError::InvalidConfig {
            detail: format!("block_csir_step requires k_candidates >= 2, got {k_candidates}"),
        });
    }
    let d = proposal.dim();
    if incumbent.len() != d {
        return Err(SbiError::DimensionMismatch {
            expected: d,
            actual: incumbent.len(),
        });
    }

    let n_fresh = k_candidates - 1;
    let (candidates, cand_log_qs) =
        proposal.sample_and_log_prob_with_incumbent(incumbent, n_fresh, context, rng)?;
    let cand_log_qs = cand_log_qs.ok_or_else(|| SbiError::InvalidConfig {
        detail: "block_csir_step requires a proposal with exact log_prob".to_owned(),
    })?;
    if cand_log_qs.len() != candidates.len() {
        return Err(SbiError::DimensionMismatch {
            expected: candidates.len(),
            actual: cand_log_qs.len(),
        });
    }

    let mut log_weights = Vec::with_capacity(k_candidates);
    let mut cand_log_targets: Vec<Option<f64>> = Vec::with_capacity(k_candidates);
    for (idx, (cand, lp_q)) in candidates.iter().zip(cand_log_qs).enumerate() {
        let target_outcome = if idx == 0 {
            if let Some(lp_cached) = incumbent_log_target {
                if lp_cached.is_finite() {
                    EvalOutcome::Finite(lp_cached)
                } else {
                    EvalOutcome::OutsideSupport
                }
            } else {
                log_target(cand)?
            }
        } else {
            log_target(cand)?
        };
        let (lw, cached_lp) = match target_outcome {
            EvalOutcome::Finite(lp_t) => (lp_t - lp_q, Some(lp_t)),
            EvalOutcome::OutsideSupport => (f64::NEG_INFINITY, None),
        };
        log_weights.push(lw);
        cand_log_targets.push(cached_lp);
    }

    // Unbiased evidence Z_hat = (1 / n_fresh) * sum_{k=1..K} exp(lw_k) using ONLY fresh draws!
    let fresh_lws = &log_weights[1..];
    let lse_fresh = log_sum_exp(fresh_lws);
    let log_evidence_est = lse_fresh - (n_fresh as f64).ln();

    // Estimate chi^2 = (n_fresh * sum w_k^2) / (sum w_k)^2 - 1 on fresh draws.
    let chi2_hat = if lse_fresh.is_finite() {
        let sum_sq: f64 = fresh_lws
            .iter()
            .filter(|lw| lw.is_finite())
            .map(|&lw| {
                let wn = (lw - lse_fresh).exp();
                wn * wn
            })
            .sum();
        ((n_fresh as f64) * sum_sq - 1.0).max(0.0)
    } else {
        f64::INFINITY
    };

    // Normalized Conditional SIR weights across all K candidates (incumbent + fresh).
    let lse_all = log_sum_exp(&log_weights);
    if !lse_all.is_finite() {
        return Err(SbiError::NumericalFailure {
            detail: "all Block CSIR candidates had zero weight (-inf)".to_owned(),
        });
    }
    let mut probs = Vec::with_capacity(k_candidates);
    let mut sum_sq_all = 0.0;
    for &lw in &log_weights {
        let w = if lw.is_finite() {
            (lw - lse_all).exp()
        } else {
            0.0
        };
        probs.push(w);
        sum_sq_all += w * w;
    }
    let ess = if sum_sq_all > 0.0 {
        1.0 / sum_sq_all
    } else {
        0.0
    };

    let chosen = sample_categorical(&probs, rng);
    let mut rb_mean = vec![0.0; d];
    let mut rb_second_moment = vec![0.0; d];
    for (k, cand) in candidates.iter().enumerate() {
        let wk = probs[k];
        for j in 0..d {
            rb_mean[j] += wk * cand[j];
            rb_second_moment[j] += wk * cand[j] * cand[j];
        }
    }

    Ok(BlockCsirResult {
        next_state: candidates[chosen].clone(),
        next_log_target: cand_log_targets[chosen],
        rb_mean,
        rb_second_moment,
        log_evidence_est,
        chi2_hat,
        ess,
        accepted_fresh: chosen != 0,
    })
}
