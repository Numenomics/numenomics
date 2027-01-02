//! Neural conditional density heads in whitened `u`-space:
//! - [`PrismMdn`]: $K$-component full-Cholesky conditional Gaussian/Student-$t$ mixture.
//! - [`PrismHaarRqs`]: Multi-block Haar-orthogonal Rational-Quadratic Spline coupling flow.
//! - [`ChartMixtureRqs`]: Prism's signature 2-stage warm-started Conditional Chart-Mixture RQS
//!   (`CM-RQS`) combining $K$ full-Cholesky charts with a conditional Haar-RQS residual flow.
//!
//! All linear layers execute via batched `faer` GEMM (`ResMlp`), zero OS threads by default,
//! WASM-clean, and strictly deterministic under `Substream`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::PI;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::cholesky::llt::solve::solve_in_place as llt_solve_in_place;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Spec};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_sum_exp};
use serde::{Deserialize, Serialize};

use crate::SbiError;
use crate::nn::{
    AdamState, Linear, RQS_MAX_BINS, ResMlp, ResMlpBatchWorkspace, ResMlpGrads,
    log_pdf_standard_normal, log_pdf_standard_t, rqs_backward_1d, rqs_forward_1d, rqs_inverse_1d,
    rqs_params_per_dim, sample_categorical, sample_chi2, sample_standard_t, shuffle_indices, silu,
};

/// Clamping range for log-diagonal Cholesky precision entries `a_{k,i}` (`L_k[i,i] = exp(a_{k,i})`).
const LOG_DIAG_CLAMP: f64 = 4.0;
/// Maximum supported mixture components / charts `K`.
pub const PRISM_MAX_CHARTS: usize = 8;
/// Default RQS spline domain bound `[-B, B]` in whitened `u`-space.
const DEFAULT_RQS_BOUND: f64 = 4.5;

#[inline]
const fn tril_count(dim: usize) -> usize {
    dim * (dim + 1) / 2
}

#[inline]
const fn tril_idx(row: usize, col: usize) -> usize {
    row * (row + 1) / 2 + col
}

#[inline]
const fn chart_raw_dim(dim: usize, n_charts: usize) -> usize {
    n_charts * (1 + dim + tril_count(dim))
}

#[inline]
const fn chart_offsets(dim: usize, n_charts: usize, k: usize) -> (usize, usize, usize) {
    let tril = tril_count(dim);
    let logit_idx = k;
    let mu_off = n_charts + k * dim;
    let l_off = n_charts * (1 + dim) + k * tril;
    (logit_idx, mu_off, l_off)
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

/// Generate a deterministic Haar-random orthogonal matrix `Q in O(d)` (row-major `[d, d]`)
/// via double-pass Modified Gram-Schmidt on i.i.d. `N(0, 1)` columns.
fn sample_haar_orthogonal(d: usize, rng: &mut Substream) -> Vec<f64> {
    if d <= 1 {
        return Vec::new();
    }
    let mut cols = vec![vec![0.0; d]; d];
    for j in 0..d {
        loop {
            for i in 0..d {
                cols[j][i] = rng.normal_f64();
            }
            for _pass in 0..2 {
                for k in 0..j {
                    let dot: f64 = (0..d).map(|i| cols[k][i] * cols[j][i]).sum();
                    for i in 0..d {
                        cols[j][i] -= dot * cols[k][i];
                    }
                }
            }
            let norm = cols[j].iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm > 1e-10 && norm.is_finite() {
                let inv = 1.0 / norm;
                for v in &mut cols[j] {
                    *v *= inv;
                }
                break;
            }
        }
    }
    let mut rot = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            rot[i * d + j] = cols[j][i];
        }
    }
    rot
}

#[inline]
fn apply_rot_single(rot: &[f64], d: usize, inp: &[f64], out: &mut [f64]) {
    if rot.is_empty() {
        out.copy_from_slice(inp);
        return;
    }
    for i in 0..d {
        let row = &rot[i * d..(i + 1) * d];
        let mut acc = 0.0;
        for j in 0..d {
            acc += row[j] * inp[j];
        }
        out[i] = acc;
    }
}

#[inline]
fn apply_rot_t_single(rot: &[f64], d: usize, inp: &[f64], out: &mut [f64]) {
    if rot.is_empty() {
        out.copy_from_slice(inp);
        return;
    }
    out.fill(0.0);
    for i in 0..d {
        let row = &rot[i * d..(i + 1) * d];
        let v = inp[i];
        for j in 0..d {
            out[j] += row[j] * v;
        }
    }
}

/// Batched `out = X * Q^T` (`X, out: [batch, d]`, `Q: [d, d]`).
fn apply_rot_batch(rot: &[f64], d: usize, x: &[f64], batch: usize, out: &mut [f64]) {
    if batch == 0 {
        return;
    }
    if rot.is_empty() {
        out[..batch * d].copy_from_slice(&x[..batch * d]);
        return;
    }
    let x_mat = MatRef::from_row_major_slice(&x[..batch * d], batch, d);
    let q_mat = MatRef::from_row_major_slice(rot, d, d);
    let out_mat = MatMut::from_row_major_slice_mut(&mut out[..batch * d], batch, d);
    faer::linalg::matmul::matmul(
        out_mat,
        Accum::Replace,
        x_mat,
        q_mat.transpose(),
        1.0,
        Par::Seq,
    );
    numenomics_core::simd::vzeroupper();
}

/// Batched `out = X * Q` (transpose rotation for backward pass `dX = dX_rot * Q`).
fn apply_rot_t_batch(rot: &[f64], d: usize, x: &[f64], batch: usize, out: &mut [f64]) {
    if batch == 0 {
        return;
    }
    if rot.is_empty() {
        out[..batch * d].copy_from_slice(&x[..batch * d]);
        return;
    }
    let x_mat = MatRef::from_row_major_slice(&x[..batch * d], batch, d);
    let q_mat = MatRef::from_row_major_slice(rot, d, d);
    let out_mat = MatMut::from_row_major_slice_mut(&mut out[..batch * d], batch, d);
    faer::linalg::matmul::matmul(out_mat, Accum::Replace, x_mat, q_mat, 1.0, Par::Seq);
    numenomics_core::simd::vzeroupper();
}

/// Compute `v = L^T (u - mu)` and `log_det_L = sum_i a_i` for lower-triangular `L` packed in `l_raw`.
#[inline]
fn chart_whiten(u: &[f64], mu: &[f64], l_raw: &[f64], v_out: &mut [f64]) -> f64 {
    let d = u.len();
    let mut log_det = 0.0;
    for i in 0..d {
        let a_i = l_raw[tril_idx(i, i)].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
        log_det += a_i;
        let mut acc = a_i.exp() * (u[i] - mu[i]);
        for j in (i + 1)..d {
            acc += l_raw[tril_idx(j, i)] * (u[j] - mu[j]);
        }
        v_out[i] = acc;
    }
    log_det
}

/// Solve `L^T delta = v` via back-substitution and write `u_out = mu + delta`.
#[inline]
fn chart_unwhiten(v: &[f64], mu: &[f64], l_raw: &[f64], u_out: &mut [f64]) {
    let d = v.len();
    for i in (0..d).rev() {
        let mut rhs = v[i];
        for j in (i + 1)..d {
            rhs -= l_raw[tril_idx(j, i)] * (u_out[j] - mu[j]);
        }
        let a_i = l_raw[tril_idx(i, i)].clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
        u_out[i] = mu[i] + rhs * (-a_i).exp();
    }
}

/// Backpropagate `(d_v, d_log_det)` through `v = L^T (u - mu)` into `(d_mu, d_l_raw)`.
#[inline]
fn chart_whiten_backward(
    u: &[f64],
    mu: &[f64],
    l_raw: &[f64],
    d_v: &[f64],
    d_log_det: f64,
    d_mu: &mut [f64],
    d_l_raw: &mut [f64],
) {
    let d = u.len();
    for i in 0..d {
        let dvi = d_v[i];
        let idx_ii = tril_idx(i, i);
        let raw_a = l_raw[idx_ii];
        let a_i = raw_a.clamp(-LOG_DIAG_CLAMP, LOG_DIAG_CLAMP);
        let diag_i = a_i.exp();
        let diff_i = u[i] - mu[i];
        d_mu[i] -= dvi * diag_i;
        if raw_a > -LOG_DIAG_CLAMP && raw_a < LOG_DIAG_CLAMP {
            d_l_raw[idx_ii] += d_log_det + dvi * diag_i * diff_i;
        }
        for j in (i + 1)..d {
            let idx_ji = tril_idx(j, i);
            let diff_j = u[j] - mu[j];
            d_l_raw[idx_ji] += dvi * diff_j;
            d_mu[j] -= dvi * l_raw[idx_ji];
        }
    }
}

/// Break initial symmetry among `K` chart centers in `chart_net`'s output bias.
fn init_chart_center_biases(net: &mut ResMlp, dim: usize, n_charts: usize, rng: &mut Substream) {
    if n_charts <= 1 {
        return;
    }
    for k in 0..n_charts {
        let (_, mu_off, _) = chart_offsets(dim, n_charts, k);
        for j in 0..dim {
            net.l2.b[mu_off + j] = 0.35 * rng.normal_f64();
        }
    }
}

/// Warm-start `K` chart centers, mixture log-weights, and log-precision diagonals in `net.l2.b`
/// via deterministic `K`-means++ on training-only `train_u[tr_idx]`.
#[allow(clippy::too_many_lines)]
fn warm_start_chart_biases_from_data(
    net: &mut ResMlp,
    train_u: &[f64],
    tr_idx: &[usize],
    dim: usize,
    n_charts: usize,
    rng: &mut Substream,
) {
    if n_charts <= 1 || tr_idx.len() < n_charts * 2 || dim == 0 {
        return;
    }
    let n = tr_idx.len();
    let mut centers = vec![0.0; n_charts * dim];

    // 1. K-means++ seeding on `train_u[tr_idx]`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let first_pick = ((rng.uniform_f64() * (n as f64)).floor() as usize).min(n - 1);
    let first_row = tr_idx[first_pick];
    centers[..dim].copy_from_slice(&train_u[first_row * dim..(first_row + 1) * dim]);

    let mut min_sq = vec![f64::INFINITY; n];
    for c_idx in 1..n_charts {
        let prev_c = &centers[(c_idx - 1) * dim..c_idx * dim];
        let mut sum_sq = 0.0;
        for (i, &row) in tr_idx.iter().enumerate() {
            let u = &train_u[row * dim..(row + 1) * dim];
            let mut sq = 0.0;
            for j in 0..dim {
                let d = u[j] - prev_c[j];
                sq += d * d;
            }
            if sq < min_sq[i] {
                min_sq[i] = sq;
            }
            sum_sq += min_sq[i];
        }
        let picked_i = if sum_sq > 1e-12 && sum_sq.is_finite() {
            let target = rng.uniform_f64() * sum_sq;
            let mut acc = 0.0;
            let mut chosen = n - 1;
            for (i, &d2) in min_sq.iter().enumerate() {
                acc += d2;
                if acc >= target {
                    chosen = i;
                    break;
                }
            }
            chosen
        } else {
            (c_idx * n) / n_charts
        };
        let row = tr_idx[picked_i];
        centers[c_idx * dim..(c_idx + 1) * dim]
            .copy_from_slice(&train_u[row * dim..(row + 1) * dim]);
    }

    // 2. 10 Lloyd iterations to settle centers & cluster variances.
    let mut assign = vec![0_usize; n];
    let mut counts = vec![0_usize; n_charts];
    let mut sums = vec![0.0; n_charts * dim];
    for _iter in 0..10 {
        counts.fill(0);
        sums.fill(0.0);
        for (i, &row) in tr_idx.iter().enumerate() {
            let u = &train_u[row * dim..(row + 1) * dim];
            let mut best_k = 0;
            let mut best_d2 = f64::INFINITY;
            for k in 0..n_charts {
                let ck = &centers[k * dim..(k + 1) * dim];
                let mut d2 = 0.0;
                for j in 0..dim {
                    let d = u[j] - ck[j];
                    d2 += d * d;
                }
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_k = k;
                }
            }
            assign[i] = best_k;
            counts[best_k] += 1;
            let sk = &mut sums[best_k * dim..(best_k + 1) * dim];
            for j in 0..dim {
                sk[j] += u[j];
            }
        }
        for k in 0..n_charts {
            if counts[k] > 0 {
                let inv_c = 1.0 / (counts[k] as f64);
                for j in 0..dim {
                    centers[k * dim + j] = sums[k * dim + j] * inv_c;
                }
            }
        }
    }

    let mut vars = vec![0.0; n_charts * dim];
    for (i, &row) in tr_idx.iter().enumerate() {
        let k = assign[i];
        let u = &train_u[row * dim..(row + 1) * dim];
        let ck = &centers[k * dim..(k + 1) * dim];
        let vk = &mut vars[k * dim..(k + 1) * dim];
        for j in 0..dim {
            let d = u[j] - ck[j];
            vk[j] += d * d;
        }
    }

    let n_f = n as f64;
    for k in 0..n_charts {
        let (logit_idx, mu_off, l_off) = chart_offsets(dim, n_charts, k);
        let frac = ((counts[k] as f64) / n_f).clamp(0.02, 0.98);
        net.l2.b[logit_idx] = frac.ln();
        for j in 0..dim {
            net.l2.b[mu_off + j] = centers[k * dim + j];
            let v_kj = if counts[k] >= 2 {
                (vars[k * dim + j] / (counts[k] as f64)).clamp(0.06, 2.25)
            } else {
                0.5
            };
            // L_k[j, j] = exp(a_{k,j}) ~ 1 / sd_{k,j} => a_{k,j} = -0.5 * ln(var_{k,j}).
            net.l2.b[l_off + tril_idx(j, j)] = (-0.5 * v_kj.ln()).clamp(-1.0, 1.5);
        }
    }
}

// ============================================================================
// Reusable Multi-Block Haar-Orthogonal RQS Stack
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct HaarRqsBlock {
    rot: Vec<f64>,
    active_dims: Vec<usize>,
    passive_dims: Vec<usize>,
    cond_net: ResMlp,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct HaarRqsStack {
    dim: usize,
    cond_dim: usize,
    n_bins: usize,
    bound: f64,
    blocks: Vec<HaarRqsBlock>,
}

struct HaarRqsBlockCache {
    x_rot: Vec<f64>,
    cond_in: Vec<f64>,
    raw: Vec<f64>,
    ws: ResMlpBatchWorkspace,
}

pub(crate) struct HaarRqsStackWorkspace {
    blocks: Vec<HaarRqsBlockCache>,
    cur_x: Vec<f64>,
    next_x: Vec<f64>,
    d_y: Vec<f64>,
    d_x_rot: Vec<f64>,
    d_raw: Vec<f64>,
    d_cond_in: Vec<f64>,
}

pub(crate) struct HaarRqsStackGrads {
    blocks: Vec<ResMlpGrads>,
}

impl HaarRqsStackGrads {
    pub(crate) fn zeros_like(stack: &HaarRqsStack) -> Self {
        Self {
            blocks: stack
                .blocks
                .iter()
                .map(|b| ResMlpGrads::zeros_like(&b.cond_net))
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

impl HaarRqsStackWorkspace {
    pub(crate) fn new(stack: &HaarRqsStack) -> Self {
        let blocks = stack
            .blocks
            .iter()
            .map(|_| HaarRqsBlockCache {
                x_rot: Vec::new(),
                cond_in: Vec::new(),
                raw: Vec::new(),
                ws: ResMlpBatchWorkspace::new(),
            })
            .collect();
        Self {
            blocks,
            cur_x: Vec::new(),
            next_x: Vec::new(),
            d_y: Vec::new(),
            d_x_rot: Vec::new(),
            d_raw: Vec::new(),
            d_cond_in: Vec::new(),
        }
    }
}

/// 4x4 register-blocked batched linear forward for `HaarRqsStack` inference (`out = x * W^T + b`).
#[allow(clippy::too_many_lines)]
fn linear_forward_batch_blocked(layer: &Linear, x: &[f64], batch: usize, out: &mut [f64]) {
    let in_d = layer.in_dim;
    let out_d = layer.out_dim;
    if batch == 0 || out_d == 0 {
        return;
    }
    if in_d > 128 || out_d > 128 {
        layer.forward_batch(x, batch, out);
        return;
    }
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

fn apply_rot_batch_fast(rot: &[f64], d: usize, x: &[f64], batch: usize, out: &mut [f64]) {
    if batch == 0 {
        return;
    }
    if rot.is_empty() {
        out[..batch * d].copy_from_slice(&x[..batch * d]);
        return;
    }
    if d > 32 {
        apply_rot_batch(rot, d, x, batch, out);
        return;
    }
    for b in 0..batch {
        apply_rot_single(rot, d, &x[b * d..(b + 1) * d], &mut out[b * d..(b + 1) * d]);
    }
}

fn apply_rot_t_batch_fast(rot: &[f64], d: usize, x: &[f64], batch: usize, out: &mut [f64]) {
    if batch == 0 {
        return;
    }
    if rot.is_empty() {
        out[..batch * d].copy_from_slice(&x[..batch * d]);
        return;
    }
    if d > 32 {
        apply_rot_t_batch(rot, d, x, batch, out);
        return;
    }
    for b in 0..batch {
        apply_rot_t_single(rot, d, &x[b * d..(b + 1) * d], &mut out[b * d..(b + 1) * d]);
    }
}

impl HaarRqsStack {
    pub(crate) fn new(
        dim: usize,
        cond_dim: usize,
        n_blocks: usize,
        n_bins: usize,
        bound: f64,
        hidden_dim: usize,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if dim == 0 || n_blocks == 0 || cond_dim == 0 || hidden_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "HaarRqsStack dimensions and n_blocks must be positive".to_owned(),
            });
        }
        if !(2..=RQS_MAX_BINS).contains(&n_bins) {
            return Err(SbiError::InvalidConfig {
                detail: format!("HaarRqsStack n_bins must be in 2..={RQS_MAX_BINS}, got {n_bins}"),
            });
        }
        if !bound.is_finite() || bound <= 0.5 {
            return Err(SbiError::InvalidConfig {
                detail: format!("HaarRqsStack bound must be finite > 0.5, got {bound}"),
            });
        }

        let per_dim = rqs_params_per_dim(n_bins);
        let mut blocks = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let rot = sample_haar_orthogonal(dim, rng);
            let (active_dims, passive_dims) = if dim == 1 {
                (vec![0], Vec::new())
            } else {
                let mut act = Vec::new();
                let mut pas = Vec::new();
                for i in 0..dim {
                    if (i % 2) == (b % 2) {
                        act.push(i);
                    } else {
                        pas.push(i);
                    }
                }
                (act, pas)
            };
            let in_dim = passive_dims.len() + cond_dim;
            let out_dim = active_dims.len() * per_dim;
            // Zero-init output layer so every block begins as exact orthogonal identity!
            let cond_net = ResMlp::new(in_dim, hidden_dim, out_dim, 0.0, rng);
            blocks.push(HaarRqsBlock {
                rot,
                active_dims,
                passive_dims,
                cond_net,
            });
        }

        Ok(Self {
            dim,
            cond_dim,
            n_bins,
            bound,
            blocks,
        })
    }

    pub(crate) fn param_count(&self) -> usize {
        self.blocks.iter().map(|b| b.cond_net.param_count()).sum()
    }

    pub(crate) fn append_params(&self, dst: &mut Vec<f64>) {
        for b in &self.blocks {
            b.cond_net.append_params(dst);
        }
    }

    pub(crate) fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        for b in &mut self.blocks {
            b.cond_net.load_params(src, offset);
        }
    }

    pub(crate) fn adam_step(
        &mut self,
        grads: &HaarRqsStackGrads,
        adam: &mut AdamState,
        offset: &mut usize,
        step: crate::nn::AdamStep,
    ) {
        for (b, g) in self.blocks.iter_mut().zip(grads.blocks.iter()) {
            b.cond_net.adam_step(g, adam, offset, step);
        }
    }

    /// Single-point forward `x -> (z, log |det dz/dx|)`.
    pub(crate) fn forward_single(&self, x: &[f64], cond: &[f64], z_out: &mut [f64]) -> f64 {
        let d = self.dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let mut cur = x.to_vec();
        let mut x_rot = vec![0.0; d];
        let mut next = vec![0.0; d];
        let mut cond_in = Vec::with_capacity(d + self.cond_dim);
        let mut raw = Vec::new();
        let mut total_ld = 0.0;

        for blk in &self.blocks {
            apply_rot_single(&blk.rot, d, &cur, &mut x_rot);
            cond_in.clear();
            for &p in &blk.passive_dims {
                cond_in.push(x_rot[p]);
            }
            cond_in.extend_from_slice(cond);
            raw.resize(blk.active_dims.len() * per_dim, 0.0);
            blk.cond_net.forward(&cond_in, &mut raw);

            for &p in &blk.passive_dims {
                next[p] = x_rot[p];
            }
            for (k, &a) in blk.active_dims.iter().enumerate() {
                let slice = &raw[k * per_dim..(k + 1) * per_dim];
                let (y, ld) = rqs_forward_1d(x_rot[a], slice, self.n_bins, self.bound);
                next[a] = y;
                total_ld += ld;
            }
            cur.copy_from_slice(&next);
        }
        z_out.copy_from_slice(&cur);
        total_ld
    }

    /// Single-point exact inverse `z -> (x, log |det dx/dz|)`.
    pub(crate) fn inverse_single(&self, z: &[f64], cond: &[f64], x_out: &mut [f64]) -> f64 {
        let d = self.dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        let mut cur = z.to_vec();
        let mut x_rot = vec![0.0; d];
        let mut prev = vec![0.0; d];
        let mut cond_in = Vec::with_capacity(d + self.cond_dim);
        let mut raw = Vec::new();
        let mut total_ld = 0.0;

        for blk in self.blocks.iter().rev() {
            cond_in.clear();
            for &p in &blk.passive_dims {
                cond_in.push(cur[p]);
            }
            cond_in.extend_from_slice(cond);
            raw.resize(blk.active_dims.len() * per_dim, 0.0);
            blk.cond_net.forward(&cond_in, &mut raw);

            for &p in &blk.passive_dims {
                x_rot[p] = cur[p];
            }
            for (k, &a) in blk.active_dims.iter().enumerate() {
                let slice = &raw[k * per_dim..(k + 1) * per_dim];
                let (x_val, ld_inv) = rqs_inverse_1d(cur[a], slice, self.n_bins, self.bound);
                x_rot[a] = x_val;
                total_ld += ld_inv;
            }
            apply_rot_t_single(&blk.rot, d, &x_rot, &mut prev);
            cur.copy_from_slice(&prev);
        }
        x_out.copy_from_slice(&cur);
        total_ld
    }

    /// Batched forward pass without backward caching (`x: [batch, d]`, `cond: [batch, cond_dim]`).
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
        let per_dim = rqs_params_per_dim(self.n_bins);
        let mut cur_x = x[..batch * d].to_vec();
        let mut x_rot = vec![0.0; batch * d];
        let mut next_x = vec![0.0; batch * d];
        let mut cond_in = Vec::new();
        let mut raw = Vec::new();
        let mut mlp_ws = ResMlpBatchWorkspace::new();

        for blk in &self.blocks {
            apply_rot_batch_fast(&blk.rot, d, &cur_x, batch, &mut x_rot);

            let np = blk.passive_dims.len();
            let in_dim = np + self.cond_dim;
            let out_dim = blk.active_dims.len() * per_dim;
            cond_in.resize(batch * in_dim, 0.0);
            raw.resize(batch * out_dim, 0.0);

            for b in 0..batch {
                let xr = &x_rot[b * d..(b + 1) * d];
                let ci = &mut cond_in[b * in_dim..(b + 1) * in_dim];
                for (k, &p) in blk.passive_dims.iter().enumerate() {
                    ci[k] = xr[p];
                }
                ci[np..in_dim].copy_from_slice(&cond[b * self.cond_dim..(b + 1) * self.cond_dim]);
            }

            res_mlp_forward_batch_blocked(
                &blk.cond_net,
                &cond_in[..batch * in_dim],
                batch,
                &mut raw[..batch * out_dim],
                &mut mlp_ws,
            );

            for b in 0..batch {
                let xr = &x_rot[b * d..(b + 1) * d];
                let nx = &mut next_x[b * d..(b + 1) * d];
                let raw_row = &raw[b * out_dim..(b + 1) * out_dim];
                for &p in &blk.passive_dims {
                    nx[p] = xr[p];
                }
                let mut ld_b = 0.0;
                for (k, &a) in blk.active_dims.iter().enumerate() {
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (y, ld) = rqs_forward_1d(xr[a], slice, self.n_bins, self.bound);
                    nx[a] = y;
                    ld_b += ld;
                }
                log_det_out[b] += ld_b;
            }
            core::mem::swap(&mut cur_x, &mut next_x);
        }

        z_out[..batch * d].copy_from_slice(&cur_x[..batch * d]);
    }

    /// Batched forward pass when all `batch` points share a single conditioning vector `cond_single`.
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
        let per_dim = rqs_params_per_dim(self.n_bins);
        let mut cur_x = x[..batch * d].to_vec();
        let mut x_rot = vec![0.0; batch * d];
        let mut next_x = vec![0.0; batch * d];
        let mut cond_in = Vec::new();
        let mut raw = Vec::new();
        let mut mlp_ws = ResMlpBatchWorkspace::new();

        for blk in &self.blocks {
            apply_rot_batch_fast(&blk.rot, d, &cur_x, batch, &mut x_rot);

            let np = blk.passive_dims.len();
            let in_dim = np + self.cond_dim;
            let out_dim = blk.active_dims.len() * per_dim;
            cond_in.resize(batch * in_dim, 0.0);
            raw.resize(batch * out_dim, 0.0);

            for b in 0..batch {
                let xr = &x_rot[b * d..(b + 1) * d];
                let ci = &mut cond_in[b * in_dim..(b + 1) * in_dim];
                for (k, &p) in blk.passive_dims.iter().enumerate() {
                    ci[k] = xr[p];
                }
                ci[np..in_dim].copy_from_slice(cond_single);
            }

            res_mlp_forward_batch_blocked(
                &blk.cond_net,
                &cond_in[..batch * in_dim],
                batch,
                &mut raw[..batch * out_dim],
                &mut mlp_ws,
            );

            for b in 0..batch {
                let xr = &x_rot[b * d..(b + 1) * d];
                let nx = &mut next_x[b * d..(b + 1) * d];
                let raw_row = &raw[b * out_dim..(b + 1) * out_dim];
                for &p in &blk.passive_dims {
                    nx[p] = xr[p];
                }
                let mut ld_b = 0.0;
                for (k, &a) in blk.active_dims.iter().enumerate() {
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (y, ld) = rqs_forward_1d(xr[a], slice, self.n_bins, self.bound);
                    nx[a] = y;
                    ld_b += ld;
                }
                log_det_out[b] += ld_b;
            }
            core::mem::swap(&mut cur_x, &mut next_x);
        }

        z_out[..batch * d].copy_from_slice(&cur_x[..batch * d]);
    }

    /// Batched exact inverse `z -> (x, log |det dx/dz|)` (`z: [batch, d]`, `cond: [batch, cond_dim]`).
    pub(crate) fn inverse_batch(
        &self,
        z: &[f64],
        cond: &[f64],
        batch: usize,
        x_out: &mut [f64],
        log_det_out: &mut [f64],
    ) {
        let d = self.dim;
        log_det_out[..batch].fill(0.0);
        if batch == 0 {
            return;
        }
        let per_dim = rqs_params_per_dim(self.n_bins);
        let mut cur = z[..batch * d].to_vec();
        let mut x_rot = vec![0.0; batch * d];
        let mut prev = vec![0.0; batch * d];
        let mut cond_in = Vec::new();
        let mut raw = Vec::new();
        let mut mlp_ws = ResMlpBatchWorkspace::new();

        for blk in self.blocks.iter().rev() {
            let np = blk.passive_dims.len();
            let in_dim = np + self.cond_dim;
            let out_dim = blk.active_dims.len() * per_dim;
            cond_in.resize(batch * in_dim, 0.0);
            raw.resize(batch * out_dim, 0.0);

            for b in 0..batch {
                let cr = &cur[b * d..(b + 1) * d];
                let ci = &mut cond_in[b * in_dim..(b + 1) * in_dim];
                for (k, &p) in blk.passive_dims.iter().enumerate() {
                    ci[k] = cr[p];
                }
                ci[np..in_dim].copy_from_slice(&cond[b * self.cond_dim..(b + 1) * self.cond_dim]);
            }

            res_mlp_forward_batch_blocked(
                &blk.cond_net,
                &cond_in[..batch * in_dim],
                batch,
                &mut raw[..batch * out_dim],
                &mut mlp_ws,
            );

            for b in 0..batch {
                let cr = &cur[b * d..(b + 1) * d];
                let xr = &mut x_rot[b * d..(b + 1) * d];
                let raw_row = &raw[b * out_dim..(b + 1) * out_dim];
                for &p in &blk.passive_dims {
                    xr[p] = cr[p];
                }
                let mut ld_b = 0.0;
                for (k, &a) in blk.active_dims.iter().enumerate() {
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (x_val, ld_inv) = rqs_inverse_1d(cr[a], slice, self.n_bins, self.bound);
                    xr[a] = x_val;
                    ld_b += ld_inv;
                }
                log_det_out[b] += ld_b;
            }
            apply_rot_t_batch_fast(&blk.rot, d, &x_rot, batch, &mut prev);
            core::mem::swap(&mut cur, &mut prev);
        }

        x_out[..batch * d].copy_from_slice(&cur[..batch * d]);
    }

    /// Batched exact inverse when all `batch` points share a single conditioning vector `cond_single`.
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
        let per_dim = rqs_params_per_dim(self.n_bins);
        let mut cur = z[..batch * d].to_vec();
        let mut x_rot = vec![0.0; batch * d];
        let mut prev = vec![0.0; batch * d];
        let mut cond_in = Vec::new();
        let mut raw = Vec::new();
        let mut mlp_ws = ResMlpBatchWorkspace::new();

        for blk in self.blocks.iter().rev() {
            let np = blk.passive_dims.len();
            let in_dim = np + self.cond_dim;
            let out_dim = blk.active_dims.len() * per_dim;
            cond_in.resize(batch * in_dim, 0.0);
            raw.resize(batch * out_dim, 0.0);

            for b in 0..batch {
                let cr = &cur[b * d..(b + 1) * d];
                let ci = &mut cond_in[b * in_dim..(b + 1) * in_dim];
                for (k, &p) in blk.passive_dims.iter().enumerate() {
                    ci[k] = cr[p];
                }
                ci[np..in_dim].copy_from_slice(cond_single);
            }

            res_mlp_forward_batch_blocked(
                &blk.cond_net,
                &cond_in[..batch * in_dim],
                batch,
                &mut raw[..batch * out_dim],
                &mut mlp_ws,
            );

            for b in 0..batch {
                let cr = &cur[b * d..(b + 1) * d];
                let xr = &mut x_rot[b * d..(b + 1) * d];
                let raw_row = &raw[b * out_dim..(b + 1) * out_dim];
                for &p in &blk.passive_dims {
                    xr[p] = cr[p];
                }
                let mut ld_b = 0.0;
                for (k, &a) in blk.active_dims.iter().enumerate() {
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (x_val, ld_inv) = rqs_inverse_1d(cr[a], slice, self.n_bins, self.bound);
                    xr[a] = x_val;
                    ld_b += ld_inv;
                }
                log_det_out[b] += ld_b;
            }
            apply_rot_t_batch_fast(&blk.rot, d, &x_rot, batch, &mut prev);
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
        ws: &mut HaarRqsStackWorkspace,
    ) {
        let d = self.dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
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
            if cache.x_rot.len() < batch * d {
                cache.x_rot.resize(batch * d, 0.0);
            }
            apply_rot_batch(&blk.rot, d, &ws.cur_x, batch, &mut cache.x_rot);

            let in_dim = blk.passive_dims.len() + self.cond_dim;
            let out_dim = blk.active_dims.len() * per_dim;
            if cache.cond_in.len() < batch * in_dim {
                cache.cond_in.resize(batch * in_dim, 0.0);
            }
            if cache.raw.len() < batch * out_dim {
                cache.raw.resize(batch * out_dim, 0.0);
            }

            let np = blk.passive_dims.len();
            for b in 0..batch {
                let xr = &cache.x_rot[b * d..(b + 1) * d];
                let ci = &mut cache.cond_in[b * in_dim..(b + 1) * in_dim];
                for (k, &p) in blk.passive_dims.iter().enumerate() {
                    ci[k] = xr[p];
                }
                ci[np..in_dim].copy_from_slice(&cond[b * self.cond_dim..(b + 1) * self.cond_dim]);
            }

            blk.cond_net.forward_batch_cached(
                &cache.cond_in[..batch * in_dim],
                batch,
                &mut cache.raw[..batch * out_dim],
                &mut cache.ws,
            );

            for b in 0..batch {
                let xr = &cache.x_rot[b * d..(b + 1) * d];
                let nx = &mut ws.next_x[b * d..(b + 1) * d];
                let raw_row = &cache.raw[b * out_dim..(b + 1) * out_dim];
                for &p in &blk.passive_dims {
                    nx[p] = xr[p];
                }
                let mut ld_b = 0.0;
                for (k, &a) in blk.active_dims.iter().enumerate() {
                    let slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let (y, ld) = rqs_forward_1d(xr[a], slice, self.n_bins, self.bound);
                    nx[a] = y;
                    ld_b += ld;
                }
                log_det_out[b] += ld_b;
            }
            core::mem::swap(&mut ws.cur_x, &mut ws.next_x);
        }

        z_out[..batch * d].copy_from_slice(&ws.cur_x[..batch * d]);
    }

    /// Batched backward pass accumulating gradients into `grads` and writing `d_x_out = dL/dx`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_batch_accum(
        &self,
        d_z: &[f64],
        d_log_det: &[f64],
        batch: usize,
        ws: &mut HaarRqsStackWorkspace,
        grads: &mut HaarRqsStackGrads,
        d_x_out: &mut [f64],
    ) {
        if batch == 0 {
            return;
        }
        let d = self.dim;
        let per_dim = rqs_params_per_dim(self.n_bins);
        if ws.d_y.len() < batch * d {
            ws.d_y.resize(batch * d, 0.0);
            ws.d_x_rot.resize(batch * d, 0.0);
        }
        ws.d_y[..batch * d].copy_from_slice(&d_z[..batch * d]);

        for blk_idx in (0..self.blocks.len()).rev() {
            let blk = &self.blocks[blk_idx];
            let cache = &mut ws.blocks[blk_idx];
            let in_dim = blk.passive_dims.len() + self.cond_dim;
            let out_dim = blk.active_dims.len() * per_dim;
            if ws.d_raw.len() < batch * out_dim {
                ws.d_raw.resize(batch * out_dim, 0.0);
            }
            if ws.d_cond_in.len() < batch * in_dim {
                ws.d_cond_in.resize(batch * in_dim, 0.0);
            }

            for b in 0..batch {
                let xr = &cache.x_rot[b * d..(b + 1) * d];
                let dy_row = &ws.d_y[b * d..(b + 1) * d];
                let dxr = &mut ws.d_x_rot[b * d..(b + 1) * d];
                let raw_row = &cache.raw[b * out_dim..(b + 1) * out_dim];
                let d_raw_row = &mut ws.d_raw[b * out_dim..(b + 1) * out_dim];
                let d_ld = d_log_det[b];

                for &p in &blk.passive_dims {
                    dxr[p] = dy_row[p];
                }
                for (k, &a) in blk.active_dims.iter().enumerate() {
                    let raw_slice = &raw_row[k * per_dim..(k + 1) * per_dim];
                    let d_raw_slice = &mut d_raw_row[k * per_dim..(k + 1) * per_dim];
                    dxr[a] = rqs_backward_1d(
                        xr[a],
                        raw_slice,
                        self.n_bins,
                        self.bound,
                        dy_row[a],
                        d_ld,
                        d_raw_slice,
                    );
                }
            }

            blk.cond_net.backward_batch_accum(
                &cache.cond_in[..batch * in_dim],
                &ws.d_raw[..batch * out_dim],
                batch,
                &mut cache.ws,
                &mut grads.blocks[blk_idx],
                &mut ws.d_cond_in[..batch * in_dim],
            );

            for b in 0..batch {
                let dxr = &mut ws.d_x_rot[b * d..(b + 1) * d];
                let dci = &ws.d_cond_in[b * in_dim..(b + 1) * in_dim];
                for (k, &p) in blk.passive_dims.iter().enumerate() {
                    dxr[p] += dci[k];
                }
            }

            apply_rot_t_batch(&blk.rot, d, &ws.d_x_rot, batch, &mut ws.d_y);
        }

        d_x_out[..batch * d].copy_from_slice(&ws.d_y[..batch * d]);
    }
}

// ============================================================================
// Head 1: PrismMdn (Full-Cholesky Conditional Gaussian / Student-t Mixture)
// ============================================================================

/// Configuration for [`PrismMdn`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrismMdnConfig {
    /// Number of mixture components `K` (`1..=8`).
    pub n_components: usize,
    /// Optional Student-$t$ degrees of freedom (`None` = Gaussian mixture).
    pub df: Option<f64>,
    /// Hidden width of the residual MLP.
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

/// Full-Cholesky conditional Gaussian or Student-$t$ mixture in whitened `u`-space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrismMdn {
    summary_dim: usize,
    dim: usize,
    n_components: usize,
    df: Option<f64>,
    net: ResMlp,
}

impl PrismMdn {
    /// Fit a [`PrismMdn`] on whitened `(train_s, train_u)` rows strictly from the train split.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions or hyperparameters are invalid.
    #[allow(clippy::too_many_lines)]
    pub fn fit(
        train_s: &[f64],
        train_u: &[f64],
        n_train: usize,
        summary_dim: usize,
        dim: usize,
        cfg: &PrismMdnConfig,
    ) -> Result<Self, SbiError> {
        if dim == 0 || summary_dim == 0 || cfg.hidden_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "PrismMdn dimensions must be positive".to_owned(),
            });
        }
        if !(1..=PRISM_MAX_CHARTS).contains(&cfg.n_components) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "PrismMdn n_components must be in 1..={PRISM_MAX_CHARTS}, got {}",
                    cfg.n_components
                ),
            });
        }
        if let Some(df) = cfg.df
            && (!df.is_finite() || df <= 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("PrismMdn df must be finite > 0, got {df}"),
            });
        }
        if n_train < 2 {
            return Err(SbiError::InsufficientData {
                detail: "PrismMdn requires n_train >= 2".to_owned(),
            });
        }
        if train_s.len() != n_train * summary_dim || train_u.len() != n_train * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * dim,
                actual: train_u.len(),
            });
        }

        let mut rng = Substream::new(cfg.seed, PhaseDomain::Pilot, 0x504D_444E, 0);
        let out_dim = chart_raw_dim(dim, cfg.n_components);
        let mut net = ResMlp::new(summary_dim, cfg.hidden_dim, out_dim, 0.2, &mut rng);
        init_chart_center_biases(&mut net, dim, cfg.n_components, &mut rng);

        let mut model = Self {
            summary_dim,
            dim,
            n_components: cfg.n_components,
            df: cfg.df,
            net,
        };

        let (mut tr_idx, es_idx) = build_internal_split(n_train, &mut rng);
        warm_start_chart_biases_from_data(
            &mut model.net,
            train_u,
            &tr_idx,
            dim,
            cfg.n_components,
            &mut rng,
        );
        let batch_size = cfg.batch_size.clamp(8, tr_idx.len().max(1));
        let max_epochs = cfg.max_epochs.max(1);
        let patience = (max_epochs / 5).clamp(10, 24);

        let mut adam = AdamState::new(model.net.param_count());
        let mut grads = ResMlpGrads::zeros_like(&model.net);
        let mut ws = ResMlpBatchWorkspace::new();
        let mut s_batch = vec![0.0; batch_size * summary_dim];
        let mut u_batch = vec![0.0; batch_size * dim];
        let mut raw_batch = vec![0.0; batch_size * out_dim];
        let mut d_raw_batch = vec![0.0; batch_size * out_dim];
        let mut d_s_unused = vec![0.0; batch_size * summary_dim];
        let mut best_params = Vec::with_capacity(model.net.param_count());
        model.net.append_params(&mut best_params);
        let mut best_es_nll = if es_idx.is_empty() {
            f64::INFINITY
        } else {
            model.mean_nll_subset(train_s, train_u, &es_idx)
        };
        let mut epochs_no_improve = 0_usize;

        let mut comp_lps = vec![0.0; cfg.n_components];
        let mut pi_probs = vec![0.0; cfg.n_components];
        let mut vs = vec![0.0; cfg.n_components * dim];
        let mut sq_norms = vec![0.0; cfg.n_components];
        let mut d_v = vec![0.0; dim];

        for epoch in 0..max_epochs {
            shuffle_indices(&mut tr_idx, &mut rng);
            let lr = warmup_cosine_lr(epoch, max_epochs, cfg.learning_rate);

            for chunk in tr_idx.chunks(batch_size) {
                let b_len = chunk.len();
                for (b, &idx) in chunk.iter().enumerate() {
                    s_batch[b * summary_dim..(b + 1) * summary_dim]
                        .copy_from_slice(&train_s[idx * summary_dim..(idx + 1) * summary_dim]);
                    u_batch[b * dim..(b + 1) * dim]
                        .copy_from_slice(&train_u[idx * dim..(idx + 1) * dim]);
                }

                model.net.forward_batch_cached(
                    &s_batch[..b_len * summary_dim],
                    b_len,
                    &mut raw_batch[..b_len * out_dim],
                    &mut ws,
                );
                d_raw_batch[..b_len * out_dim].fill(0.0);
                let inv_b = 1.0 / (b_len as f64);

                for b in 0..b_len {
                    let u = &u_batch[b * dim..(b + 1) * dim];
                    let raw = &raw_batch[b * out_dim..(b + 1) * out_dim];
                    let d_raw = &mut d_raw_batch[b * out_dim..(b + 1) * out_dim];
                    model.accumulate_single_grad(
                        u,
                        raw,
                        inv_b,
                        &mut comp_lps,
                        &mut pi_probs,
                        &mut vs,
                        &mut sq_norms,
                        &mut d_v,
                        d_raw,
                    );
                }

                grads.zero();
                model.net.backward_batch_accum(
                    &s_batch[..b_len * summary_dim],
                    &d_raw_batch[..b_len * out_dim],
                    b_len,
                    &mut ws,
                    &mut grads,
                    &mut d_s_unused[..b_len * summary_dim],
                );

                let g_sq = grads.grad_sq_norm();
                if let Some(step) = adam.begin_step(g_sq, lr, cfg.weight_decay, 5.0) {
                    let mut off = 0;
                    model.net.adam_step(&grads, &mut adam, &mut off, step);
                }
            }

            if !es_idx.is_empty() {
                let nll = model.mean_nll_subset(train_s, train_u, &es_idx);
                if nll.is_finite() && nll < best_es_nll - 1e-5 {
                    best_es_nll = nll;
                    best_params.clear();
                    model.net.append_params(&mut best_params);
                    epochs_no_improve = 0;
                } else {
                    epochs_no_improve += 1;
                    if epochs_no_improve >= patience {
                        break;
                    }
                }
            }
        }

        if !es_idx.is_empty() {
            let mut off = 0;
            model.net.load_params(&best_params, &mut off);
        }
        Ok(model)
    }

    #[inline]
    fn base_const(&self) -> f64 {
        let d_f = self.dim as f64;
        match self.df {
            Some(df) => {
                lgamma(f64::midpoint(df, d_f)) - lgamma(0.5 * df) - 0.5 * d_f * (df * PI).ln()
            }
            None => -d_f * HALF_LN_2PI,
        }
    }

    fn log_prob_from_raw(&self, u: &[f64], raw: &[f64]) -> f64 {
        let d = self.dim;
        let d_f = d as f64;
        let k_n = self.n_components;
        let logits = &raw[0..k_n];
        let lse_logits = log_sum_exp(logits);
        let base_c = self.base_const();

        let mut comp_lps = [f64::NEG_INFINITY; PRISM_MAX_CHARTS];
        let mut v = vec![0.0; d];
        for k in 0..k_n {
            let (logit_idx, mu_off, l_off) = chart_offsets(d, k_n, k);
            let log_pi = raw[logit_idx] - lse_logits;
            let mu = &raw[mu_off..mu_off + d];
            let l_raw = &raw[l_off..l_off + tril_count(d)];
            let log_det = chart_whiten(u, mu, l_raw, &mut v);
            let sq_norm: f64 = v.iter().map(|&x| x * x).sum();
            let quad_term = match self.df {
                Some(df) => -f64::midpoint(df, d_f) * (sq_norm / df).ln_1p(),
                None => -0.5 * sq_norm,
            };
            comp_lps[k] = log_pi + base_c + log_det + quad_term;
        }
        log_sum_exp(&comp_lps[..k_n])
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_single_grad(
        &self,
        u: &[f64],
        raw: &[f64],
        scale: f64,
        comp_lps: &mut [f64],
        pi_probs: &mut [f64],
        vs: &mut [f64],
        sq_norms: &mut [f64],
        d_v: &mut [f64],
        d_raw: &mut [f64],
    ) {
        let d = self.dim;
        let d_f = d as f64;
        let k_n = self.n_components;
        let tril = tril_count(d);
        let logits = &raw[0..k_n];
        let lse_logits = log_sum_exp(logits);
        for k in 0..k_n {
            pi_probs[k] = (logits[k] - lse_logits).exp();
        }
        let base_c = self.base_const();

        for k in 0..k_n {
            let (logit_idx, mu_off, l_off) = chart_offsets(d, k_n, k);
            let log_pi = raw[logit_idx] - lse_logits;
            let mu = &raw[mu_off..mu_off + d];
            let l_raw = &raw[l_off..l_off + tril];
            let v_slice = &mut vs[k * d..(k + 1) * d];
            let log_det = chart_whiten(u, mu, l_raw, v_slice);
            let sq_norm: f64 = v_slice.iter().map(|&x| x * x).sum();
            sq_norms[k] = sq_norm;
            let quad_term = match self.df {
                Some(df) => -f64::midpoint(df, d_f) * (sq_norm / df).ln_1p(),
                None => -0.5 * sq_norm,
            };
            comp_lps[k] = log_pi + base_c + log_det + quad_term;
        }

        let log_q = log_sum_exp(&comp_lps[..k_n]);
        for k in 0..k_n {
            let resp = (comp_lps[k] - log_q).exp();
            let (logit_idx, mu_off, l_off) = chart_offsets(d, k_n, k);
            // Minimizing NLL = -log_q
            d_raw[logit_idx] = -scale * (resp - pi_probs[k]);
            let d_ld = -scale * resp;
            let coeff = match self.df {
                Some(df) => scale * resp * (df + d_f) / (df + sq_norms[k]),
                None => scale * resp,
            };
            let v_slice = &vs[k * d..(k + 1) * d];
            for i in 0..d {
                d_v[i] = coeff * v_slice[i];
            }
            let mu = &raw[mu_off..mu_off + d];
            let l_raw = &raw[l_off..l_off + tril];
            let (before_l, l_and_after) = d_raw.split_at_mut(l_off);
            let d_mu = &mut before_l[mu_off..mu_off + d];
            let d_l = &mut l_and_after[..tril];
            chart_whiten_backward(u, mu, l_raw, d_v, d_ld, d_mu, d_l);
        }
    }

    fn mean_nll_subset(&self, all_s: &[f64], all_u: &[f64], indices: &[usize]) -> f64 {
        let n = indices.len();
        if n == 0 {
            return f64::INFINITY;
        }
        let sd = self.summary_dim;
        let d = self.dim;
        let out_dim = chart_raw_dim(d, self.n_components);
        let mut s_buf = vec![0.0; n * sd];
        for (i, &idx) in indices.iter().enumerate() {
            s_buf[i * sd..(i + 1) * sd].copy_from_slice(&all_s[idx * sd..(idx + 1) * sd]);
        }
        let mut raw_buf = vec![0.0; n * out_dim];
        let mut ws = ResMlpBatchWorkspace::new();
        res_mlp_forward_batch_blocked(&self.net, &s_buf, n, &mut raw_buf, &mut ws);
        let mut nll = 0.0;
        for (i, &idx) in indices.iter().enumerate() {
            let u = &all_u[idx * d..(idx + 1) * d];
            let raw = &raw_buf[i * out_dim..(i + 1) * out_dim];
            nll -= self.log_prob_from_raw(u, raw);
        }
        nll / (n as f64)
    }

    pub(crate) fn log_prob_u_pairs_batch(&self, us: &[f64], ss: &[f64], n: usize, out: &mut [f64]) {
        if n == 0 {
            return;
        }
        let out_dim = chart_raw_dim(self.dim, self.n_components);
        let mut raw_buf = vec![0.0; n * out_dim];
        let mut ws = ResMlpBatchWorkspace::new();
        res_mlp_forward_batch_blocked(&self.net, ss, n, &mut raw_buf, &mut ws);
        for i in 0..n {
            out[i] = self.log_prob_from_raw(
                &us[i * self.dim..(i + 1) * self.dim],
                &raw_buf[i * out_dim..(i + 1) * out_dim],
            );
        }
    }

    /// Pre-evaluate raw MDN head parameters for a fixed summary `s`.
    #[must_use]
    pub(crate) fn eval_raw(&self, summary: &[f64]) -> Vec<f64> {
        let mut raw = vec![0.0; chart_raw_dim(self.dim, self.n_components)];
        self.net.forward(summary, &mut raw);
        raw
    }

    /// Exact normalized `log q_u(u | summary)` using pre-evaluated raw MDN parameters.
    #[must_use]
    pub(crate) fn log_prob_u_from_raw(&self, u: &[f64], raw: &[f64]) -> f64 {
        self.log_prob_from_raw(u, raw)
    }

    /// Exact single-pass sample `u ~ q_u(. | summary)` using pre-evaluated raw MDN parameters.
    #[must_use]
    pub(crate) fn sample_u_from_raw(&self, raw: &[f64], rng: &mut Substream) -> Vec<f64> {
        let d = self.dim;
        let k_n = self.n_components;
        let logits = &raw[0..k_n];
        let lse = log_sum_exp(logits);
        let mut probs = [0.0; PRISM_MAX_CHARTS];
        for k in 0..k_n {
            probs[k] = (logits[k] - lse).exp();
        }
        let k = sample_categorical(&probs[..k_n], rng);

        let (_, mu_off, l_off) = chart_offsets(d, k_n, k);
        let mu = &raw[mu_off..mu_off + d];
        let l_raw = &raw[l_off..l_off + tril_count(d)];

        let mut v = vec![0.0; d];
        match self.df {
            Some(df) => {
                let chi2 = sample_chi2(df, rng);
                let sc = (df / chi2).sqrt();
                for vi in &mut v {
                    *vi = rng.normal_f64() * sc;
                }
            }
            None => {
                for vi in &mut v {
                    *vi = rng.normal_f64();
                }
            }
        }
        let mut u = vec![0.0; d];
        chart_unwhiten(&v, mu, l_raw, &mut u);
        u
    }

    /// Exact normalized `log q_u(u | summary)` in whitened `u`-space.
    #[must_use]
    pub fn log_prob_u(&self, u: &[f64], summary: &[f64]) -> f64 {
        let raw = self.eval_raw(summary);
        self.log_prob_u_from_raw(u, &raw)
    }

    /// Exact single-pass sample `u ~ q_u(. | summary)`.
    #[must_use]
    pub fn sample_u(&self, summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let raw = self.eval_raw(summary);
        self.sample_u_from_raw(&raw, rng)
    }
}

// ============================================================================
// Head 2: PrismHaarRqs (Multi-Block Haar-Orthogonal RQS Conditional Flow)
// ============================================================================

/// Configuration for [`PrismHaarRqs`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrismHaarRqsConfig {
    /// Number of Haar-orthogonal RQS coupling blocks (e.g. 4–6).
    pub n_blocks: usize,
    /// Number of spline bins per coordinate (`2..=16`).
    pub n_bins: usize,
    /// Spline domain bound `[-bound, bound]` (`default = 4.0`).
    pub bound: f64,
    /// Optional Student-$t$ base degrees of freedom (`None` = standard normal).
    pub base_df: Option<f64>,
    /// Hidden width of each block's conditioner `ResMlp`.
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

impl Default for PrismHaarRqsConfig {
    fn default() -> Self {
        Self {
            n_blocks: 6,
            n_bins: 8,
            bound: DEFAULT_RQS_BOUND,
            base_df: None,
            hidden_dim: 64,
            max_epochs: 60,
            batch_size: 64,
            learning_rate: 3e-3,
            weight_decay: 1e-3,
            seed: 42,
        }
    }
}

/// Multi-block Haar-orthogonal Rational-Quadratic Spline conditional normalizing flow in `u`-space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrismHaarRqs {
    summary_dim: usize,
    dim: usize,
    base_df: Option<f64>,
    flow: HaarRqsStack,
}

impl PrismHaarRqs {
    /// Fit a [`PrismHaarRqs`] on whitened `(train_s, train_u)` rows strictly from the train split.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions or hyperparameters are invalid.
    #[allow(clippy::too_many_lines)]
    pub fn fit(
        train_s: &[f64],
        train_u: &[f64],
        n_train: usize,
        summary_dim: usize,
        dim: usize,
        cfg: &PrismHaarRqsConfig,
    ) -> Result<Self, SbiError> {
        if n_train < 2 {
            return Err(SbiError::InsufficientData {
                detail: "PrismHaarRqs requires n_train >= 2".to_owned(),
            });
        }
        if train_s.len() != n_train * summary_dim || train_u.len() != n_train * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * dim,
                actual: train_u.len(),
            });
        }
        if let Some(df) = cfg.base_df
            && (!df.is_finite() || df <= 0.0)
        {
            return Err(SbiError::InvalidConfig {
                detail: format!("PrismHaarRqs base_df must be finite > 0, got {df}"),
            });
        }

        let mut rng = Substream::new(cfg.seed, PhaseDomain::Pilot, 0x5048_5251, 0);
        let flow = HaarRqsStack::new(
            dim,
            summary_dim,
            cfg.n_blocks,
            cfg.n_bins,
            cfg.bound,
            cfg.hidden_dim,
            &mut rng,
        )?;
        let mut model = Self {
            summary_dim,
            dim,
            base_df: cfg.base_df,
            flow,
        };

        let (mut tr_idx, es_idx) = build_internal_split(n_train, &mut rng);
        let batch_size = cfg.batch_size.clamp(8, tr_idx.len().max(1));
        let max_epochs = cfg.max_epochs.max(1);
        let patience = (max_epochs / 5).clamp(10, 24);

        let mut adam = AdamState::new(model.flow.param_count());
        let mut grads = HaarRqsStackGrads::zeros_like(&model.flow);
        let mut ws = HaarRqsStackWorkspace::new(&model.flow);
        let mut s_batch = vec![0.0; batch_size * summary_dim];
        let mut u_batch = vec![0.0; batch_size * dim];
        let mut z_batch = vec![0.0; batch_size * dim];
        let mut ld_batch = vec![0.0; batch_size];
        let mut d_z_batch = vec![0.0; batch_size * dim];
        let mut d_ld_batch = vec![0.0; batch_size];
        let mut d_u_unused = vec![0.0; batch_size * dim];

        let mut best_params = Vec::with_capacity(model.flow.param_count());
        model.flow.append_params(&mut best_params);
        let mut best_es_nll = if es_idx.is_empty() {
            f64::INFINITY
        } else {
            model.mean_nll_subset(train_s, train_u, &es_idx)
        };
        let mut epochs_no_improve = 0_usize;

        for epoch in 0..max_epochs {
            shuffle_indices(&mut tr_idx, &mut rng);
            let lr = warmup_cosine_lr(epoch, max_epochs, cfg.learning_rate);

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
                    d_ld_batch[b] = -inv_b;
                }

                grads.zero();
                model.flow.backward_batch_accum(
                    &d_z_batch[..b_len * dim],
                    &d_ld_batch[..b_len],
                    b_len,
                    &mut ws,
                    &mut grads,
                    &mut d_u_unused[..b_len * dim],
                );

                let g_sq = grads.grad_sq_norm();
                if let Some(step) = adam.begin_step(g_sq, lr, cfg.weight_decay, 5.0) {
                    let mut off = 0;
                    model.flow.adam_step(&grads, &mut adam, &mut off, step);
                }
            }

            if !es_idx.is_empty() {
                let nll = model.mean_nll_subset(train_s, train_u, &es_idx);
                if nll.is_finite() && nll < best_es_nll - 1e-5 {
                    best_es_nll = nll;
                    best_params.clear();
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

        if !es_idx.is_empty() {
            let mut off = 0;
            model.flow.load_params(&best_params, &mut off);
        }
        Ok(model)
    }

    fn base_log_prob(&self, z: &[f64]) -> f64 {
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

    /// Batched exact normalized `log q_u(u_i | s_i)` across `n` paired `(u_i, s_i)` rows.
    pub(crate) fn log_prob_u_pairs_batch(&self, us: &[f64], ss: &[f64], n: usize, out: &mut [f64]) {
        if n == 0 {
            return;
        }
        let d = self.dim;
        let mut zs = vec![0.0; n * d];
        let mut lds = vec![0.0; n];
        self.flow.forward_batch(us, ss, n, &mut zs, &mut lds);
        for i in 0..n {
            out[i] = self.base_log_prob(&zs[i * d..(i + 1) * d]) + lds[i];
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
        for i in 0..n {
            out[i] = self.base_log_prob(&zs[i * d..(i + 1) * d]) + lds[i];
        }
    }

    /// Draw `n` base noise vectors `z` in deterministic RNG order (for batched inverse sampling).
    pub(crate) fn sample_base_z(&self, rng: &mut Substream, out: &mut [f64]) {
        match self.base_df {
            Some(df) => sample_standard_t(df, rng, out),
            None => {
                for zi in out.iter_mut() {
                    *zi = rng.normal_f64();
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

    /// Batched exact single-pass sampling `u_i ~ q_u(. | summary)` for `n` draws.
    #[must_use]
    pub fn sample_u_batch(&self, summary: &[f64], n: usize, rng: &mut Substream) -> Vec<f64> {
        let d = self.dim;
        let mut zs = vec![0.0; n * d];
        for i in 0..n {
            self.sample_base_z(rng, &mut zs[i * d..(i + 1) * d]);
        }
        let mut us = vec![0.0; n * d];
        self.sample_u_batch_from_z(&zs, summary, n, &mut us);
        us
    }

    /// Exact normalized `log q_u(u | summary)` in whitened `u`-space.
    #[must_use]
    pub fn log_prob_u(&self, u: &[f64], summary: &[f64]) -> f64 {
        let mut z = vec![0.0; self.dim];
        let ld = self.flow.forward_single(u, summary, &mut z);
        self.base_log_prob(&z) + ld
    }

    /// Exact single-pass sample `u ~ q_u(. | summary)`.
    #[must_use]
    pub fn sample_u(&self, summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let mut z = vec![0.0; self.dim];
        match self.base_df {
            Some(df) => sample_standard_t(df, rng, &mut z),
            None => {
                for zi in &mut z {
                    *zi = rng.normal_f64();
                }
            }
        }
        let mut u = vec![0.0; self.dim];
        let _ = self.flow.inverse_single(&z, summary, &mut u);
        u
    }
}

// ============================================================================
// Head 3: ChartMixtureRqs (CM-RQS — Prism's Signature Multimodal Head)
// ============================================================================

/// Configuration for [`ChartMixtureRqs`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChartMixtureRqsConfig {
    /// Number of mixture charts `K` (`1..=8`).
    pub n_charts: usize,
    /// Number of residual Haar-RQS coupling blocks `Psi` (default `2`).
    pub n_residual_blocks: usize,
    /// Number of RQS spline bins per coordinate (`2..=16`).
    pub n_bins: usize,
    /// Spline domain bound `[-bound, bound]` (`default = 4.0`).
    pub bound: f64,
    /// Hidden width of the chart backbone `ResMlp`.
    pub chart_hidden_dim: usize,
    /// Hidden width of the residual flow conditioner `ResMlp`.
    pub flow_hidden_dim: usize,
    /// Total epochs (Stage A uses ~40%, Stage B uses ~60%).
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

impl Default for ChartMixtureRqsConfig {
    fn default() -> Self {
        Self {
            n_charts: 6,
            n_residual_blocks: 2,
            n_bins: 8,
            bound: DEFAULT_RQS_BOUND,
            chart_hidden_dim: 64,
            flow_hidden_dim: 48,
            max_epochs: 60,
            batch_size: 64,
            learning_rate: 3e-3,
            weight_decay: 1e-3,
            seed: 42,
        }
    }
}

/// Conditional Chart-Mixture RQS (`CM-RQS`) density head in whitened `u`-space:
///
/// `q_u(u | s) = sum_{k=1}^K pi_k(s) * N(Psi(L_k(s)^T (u - mu_k(s)); [s, e_k]); 0, I) * |det DPsi| * |det L_k(s)|`.
///
/// Trained via 2-stage warm-started exact mixture NLL:
/// - Stage A (~40% epochs): chart-only MDN warm start (`Psi = Id`) so charts cleanly separate onto modes.
/// - Stage B (~60% epochs): joint exact mixture NLL training of charts + Haar-RQS residual flow.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChartMixtureRqs {
    summary_dim: usize,
    dim: usize,
    n_charts: usize,
    chart_net: ResMlp,
    residual_flow: HaarRqsStack,
}

impl ChartMixtureRqs {
    /// Construct an untrained [`ChartMixtureRqs`] (useful for gradient & normalization checks).
    ///
    /// # Errors
    /// Returns [`SbiError::InvalidConfig`] on invalid dimensions or hyperparameters.
    pub fn new(
        summary_dim: usize,
        dim: usize,
        cfg: &ChartMixtureRqsConfig,
        rng: &mut Substream,
    ) -> Result<Self, SbiError> {
        if dim == 0 || summary_dim == 0 || cfg.chart_hidden_dim == 0 || cfg.flow_hidden_dim == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "ChartMixtureRqs dimensions must be positive".to_owned(),
            });
        }
        if !(1..=PRISM_MAX_CHARTS).contains(&cfg.n_charts) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "ChartMixtureRqs n_charts must be in 1..={PRISM_MAX_CHARTS}, got {}",
                    cfg.n_charts
                ),
            });
        }
        let raw_dim = chart_raw_dim(dim, cfg.n_charts);
        let mut chart_net = ResMlp::new(summary_dim, cfg.chart_hidden_dim, raw_dim, 0.2, rng);
        init_chart_center_biases(&mut chart_net, dim, cfg.n_charts, rng);
        let residual_flow = HaarRqsStack::new(
            dim,
            summary_dim + cfg.n_charts,
            cfg.n_residual_blocks,
            cfg.n_bins,
            cfg.bound,
            cfg.flow_hidden_dim,
            rng,
        )?;
        Ok(Self {
            summary_dim,
            dim,
            n_charts: cfg.n_charts,
            chart_net,
            residual_flow,
        })
    }

    /// Fit a [`ChartMixtureRqs`] via 2-stage warm-started exact mixture NLL on `(train_s, train_u)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions or hyperparameters are invalid.
    #[allow(clippy::too_many_lines)]
    pub fn fit(
        train_s: &[f64],
        train_u: &[f64],
        n_train: usize,
        summary_dim: usize,
        dim: usize,
        cfg: &ChartMixtureRqsConfig,
    ) -> Result<Self, SbiError> {
        if n_train < 2 {
            return Err(SbiError::InsufficientData {
                detail: "ChartMixtureRqs requires n_train >= 2".to_owned(),
            });
        }
        if train_s.len() != n_train * summary_dim || train_u.len() != n_train * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * dim,
                actual: train_u.len(),
            });
        }

        let mut rng = Substream::new(cfg.seed, PhaseDomain::Pilot, 0x434D_5251, 0);
        let mut model = Self::new(summary_dim, dim, cfg, &mut rng)?;
        let (mut tr_idx, es_idx) = build_internal_split(n_train, &mut rng);
        warm_start_chart_biases_from_data(
            &mut model.chart_net,
            train_u,
            &tr_idx,
            dim,
            cfg.n_charts,
            &mut rng,
        );

        let k_n = cfg.n_charts;
        let raw_dim = chart_raw_dim(dim, k_n);
        let cond_dim = summary_dim + k_n;
        let batch_size = cfg.batch_size.clamp(8, tr_idx.len().max(1));
        let total_epochs = cfg.max_epochs.max(2);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let stage_a_epochs = (((total_epochs as f64) * 0.4).round() as usize)
            .clamp(1, total_epochs.saturating_sub(1).max(1));
        let stage_b_epochs = total_epochs.saturating_sub(stage_a_epochs).max(1);

        let mut s_batch = vec![0.0; batch_size * summary_dim];
        let mut u_batch = vec![0.0; batch_size * dim];
        let mut raw_batch = vec![0.0; batch_size * raw_dim];
        let mut d_raw_batch = vec![0.0; batch_size * raw_dim];
        let mut d_s_unused = vec![0.0; batch_size * summary_dim];
        let mut chart_ws = ResMlpBatchWorkspace::new();
        let mut chart_grads = ResMlpGrads::zeros_like(&model.chart_net);

        // ====================================================================
        // Stage A: Warm-start chart backbone (Psi = Id) so charts separate modes
        // ====================================================================
        {
            let mut adam_a = AdamState::new(model.chart_net.param_count());
            let mut best_a_params = Vec::with_capacity(model.chart_net.param_count());
            model.chart_net.append_params(&mut best_a_params);
            let mut best_a_nll = if es_idx.is_empty() {
                f64::INFINITY
            } else {
                model.mean_chart_only_nll_subset(train_s, train_u, &es_idx)
            };
            let mut comp_lps = vec![0.0; k_n];
            let mut pi_probs = vec![0.0; k_n];
            let mut vs = vec![0.0; k_n * dim];
            let mut d_v = vec![0.0; dim];
            let tril = tril_count(dim);
            let base_c = -(dim as f64) * HALF_LN_2PI;

            for epoch in 0..stage_a_epochs {
                shuffle_indices(&mut tr_idx, &mut rng);
                let lr = warmup_cosine_lr(epoch, stage_a_epochs, cfg.learning_rate);

                for chunk in tr_idx.chunks(batch_size) {
                    let b_len = chunk.len();
                    for (b, &idx) in chunk.iter().enumerate() {
                        s_batch[b * summary_dim..(b + 1) * summary_dim]
                            .copy_from_slice(&train_s[idx * summary_dim..(idx + 1) * summary_dim]);
                        u_batch[b * dim..(b + 1) * dim]
                            .copy_from_slice(&train_u[idx * dim..(idx + 1) * dim]);
                    }
                    model.chart_net.forward_batch_cached(
                        &s_batch[..b_len * summary_dim],
                        b_len,
                        &mut raw_batch[..b_len * raw_dim],
                        &mut chart_ws,
                    );
                    d_raw_batch[..b_len * raw_dim].fill(0.0);
                    let inv_b = 1.0 / (b_len as f64);

                    for b in 0..b_len {
                        let u = &u_batch[b * dim..(b + 1) * dim];
                        let raw = &raw_batch[b * raw_dim..(b + 1) * raw_dim];
                        let d_raw = &mut d_raw_batch[b * raw_dim..(b + 1) * raw_dim];
                        let logits = &raw[0..k_n];
                        let lse_l = log_sum_exp(logits);
                        for k in 0..k_n {
                            pi_probs[k] = (logits[k] - lse_l).exp();
                            let (logit_idx, mu_off, l_off) = chart_offsets(dim, k_n, k);
                            let mu = &raw[mu_off..mu_off + dim];
                            let l_raw = &raw[l_off..l_off + tril];
                            let v_slice = &mut vs[k * dim..(k + 1) * dim];
                            let ld = chart_whiten(u, mu, l_raw, v_slice);
                            let sq: f64 = v_slice.iter().map(|&x| x * x).sum();
                            comp_lps[k] = (raw[logit_idx] - lse_l) + base_c + ld - 0.5 * sq;
                        }
                        let log_q = log_sum_exp(&comp_lps);
                        for k in 0..k_n {
                            let resp = (comp_lps[k] - log_q).exp();
                            let (logit_idx, mu_off, l_off) = chart_offsets(dim, k_n, k);
                            d_raw[logit_idx] = -inv_b * (resp - pi_probs[k]);
                            let d_ld = -inv_b * resp;
                            let v_slice = &vs[k * dim..(k + 1) * dim];
                            for j in 0..dim {
                                d_v[j] = inv_b * resp * v_slice[j];
                            }
                            let mu = &raw[mu_off..mu_off + dim];
                            let l_raw = &raw[l_off..l_off + tril];
                            let (before_l, l_and_after) = d_raw.split_at_mut(l_off);
                            let d_mu = &mut before_l[mu_off..mu_off + dim];
                            let d_l = &mut l_and_after[..tril];
                            chart_whiten_backward(u, mu, l_raw, &d_v, d_ld, d_mu, d_l);
                            for j in 0..dim {
                                let diag_idx = tril_idx(j, j);
                                d_l[diag_idx] += inv_b * resp * 2e-4 * l_raw[diag_idx];
                            }
                        }
                    }

                    chart_grads.zero();
                    model.chart_net.backward_batch_accum(
                        &s_batch[..b_len * summary_dim],
                        &d_raw_batch[..b_len * raw_dim],
                        b_len,
                        &mut chart_ws,
                        &mut chart_grads,
                        &mut d_s_unused[..b_len * summary_dim],
                    );

                    let g_sq = chart_grads.grad_sq_norm();
                    if let Some(step) = adam_a.begin_step(g_sq, lr, cfg.weight_decay, 5.0) {
                        let mut off = 0;
                        model
                            .chart_net
                            .adam_step(&chart_grads, &mut adam_a, &mut off, step);
                    }
                }

                if !es_idx.is_empty() {
                    let a_nll = model.mean_chart_only_nll_subset(train_s, train_u, &es_idx);
                    if a_nll.is_finite() && a_nll < best_a_nll - 1e-5 {
                        best_a_nll = a_nll;
                        best_a_params.clear();
                        model.chart_net.append_params(&mut best_a_params);
                    }
                }
            }

            if !es_idx.is_empty() {
                let mut off = 0;
                model.chart_net.load_params(&best_a_params, &mut off);
            }
        }

        // ====================================================================
        // Stage B: Joint exact mixture NLL training (chart_net + residual_flow)
        // ====================================================================
        let total_params = model.chart_net.param_count() + model.residual_flow.param_count();
        let mut adam_b = AdamState::new(total_params);
        let mut flow_grads = HaarRqsStackGrads::zeros_like(&model.residual_flow);
        let mut flow_ws = HaarRqsStackWorkspace::new(&model.residual_flow);

        let max_bk = batch_size * k_n;
        let mut v_bk = vec![0.0; max_bk * dim];
        let mut cond_bk = vec![0.0; max_bk * cond_dim];
        let mut z_bk = vec![0.0; max_bk * dim];
        let mut ld_psi_bk = vec![0.0; max_bk];
        let mut ld_l_bk = vec![0.0; max_bk];
        let mut d_z_bk = vec![0.0; max_bk * dim];
        let mut d_ld_psi_bk = vec![0.0; max_bk];
        let mut d_v_bk = vec![0.0; max_bk * dim];
        let mut comp_lps = vec![0.0; k_n];
        let mut pi_probs = vec![0.0; k_n];
        let tril = tril_count(dim);

        let mut best_params = Vec::with_capacity(total_params);
        model.append_params(&mut best_params);
        let mut best_es_nll = if es_idx.is_empty() {
            f64::INFINITY
        } else {
            model.mean_nll_subset(train_s, train_u, &es_idx)
        };
        let patience = (total_epochs / 5).clamp(10, 24);
        let mut epochs_no_improve = 0_usize;

        for epoch in 0..stage_b_epochs {
            shuffle_indices(&mut tr_idx, &mut rng);
            let lr = warmup_cosine_lr(epoch, stage_b_epochs, 0.75 * cfg.learning_rate);

            for chunk in tr_idx.chunks(batch_size) {
                let b_len = chunk.len();
                let bk_len = b_len * k_n;
                for (b, &idx) in chunk.iter().enumerate() {
                    s_batch[b * summary_dim..(b + 1) * summary_dim]
                        .copy_from_slice(&train_s[idx * summary_dim..(idx + 1) * summary_dim]);
                    u_batch[b * dim..(b + 1) * dim]
                        .copy_from_slice(&train_u[idx * dim..(idx + 1) * dim]);
                }

                // 1. Forward chart backbone
                model.chart_net.forward_batch_cached(
                    &s_batch[..b_len * summary_dim],
                    b_len,
                    &mut raw_batch[..b_len * raw_dim],
                    &mut chart_ws,
                );

                // 2. Build (B * K) super-batch of chart-whitened residuals v_{b,k} & cond [s_b, e_k]
                for b in 0..b_len {
                    let s = &s_batch[b * summary_dim..(b + 1) * summary_dim];
                    let u = &u_batch[b * dim..(b + 1) * dim];
                    let raw = &raw_batch[b * raw_dim..(b + 1) * raw_dim];
                    for k in 0..k_n {
                        let bk = b * k_n + k;
                        let (_, mu_off, l_off) = chart_offsets(dim, k_n, k);
                        let mu = &raw[mu_off..mu_off + dim];
                        let l_raw = &raw[l_off..l_off + tril];
                        ld_l_bk[bk] =
                            chart_whiten(u, mu, l_raw, &mut v_bk[bk * dim..(bk + 1) * dim]);
                        let c_row = &mut cond_bk[bk * cond_dim..(bk + 1) * cond_dim];
                        c_row[..summary_dim].copy_from_slice(s);
                        c_row[summary_dim..cond_dim].fill(0.0);
                        c_row[summary_dim + k] = 1.0;
                    }
                }

                // 3. Single batched residual flow forward over all B * K pairs
                model.residual_flow.forward_batch_cached(
                    &v_bk[..bk_len * dim],
                    &cond_bk[..bk_len * cond_dim],
                    bk_len,
                    &mut z_bk[..bk_len * dim],
                    &mut ld_psi_bk[..bk_len],
                    &mut flow_ws,
                );

                // 4. Exact mixture responsibilities & upstream gradients
                d_raw_batch[..b_len * raw_dim].fill(0.0);
                let inv_b = 1.0 / (b_len as f64);
                for b in 0..b_len {
                    let raw = &raw_batch[b * raw_dim..(b + 1) * raw_dim];
                    let d_raw = &mut d_raw_batch[b * raw_dim..(b + 1) * raw_dim];
                    let logits = &raw[0..k_n];
                    let lse_l = log_sum_exp(logits);
                    for k in 0..k_n {
                        let bk = b * k_n + k;
                        pi_probs[k] = (logits[k] - lse_l).exp();
                        let z = &z_bk[bk * dim..(bk + 1) * dim];
                        comp_lps[k] = (logits[k] - lse_l)
                            + log_pdf_standard_normal(z)
                            + ld_psi_bk[bk]
                            + ld_l_bk[bk];
                    }
                    let log_q = log_sum_exp(&comp_lps);
                    for k in 0..k_n {
                        let bk = b * k_n + k;
                        let resp = (comp_lps[k] - log_q).exp();
                        let w_k = inv_b * resp;
                        d_raw[k] = -inv_b * (resp - pi_probs[k]);
                        d_ld_psi_bk[bk] = -w_k;
                        let z = &z_bk[bk * dim..(bk + 1) * dim];
                        let dz = &mut d_z_bk[bk * dim..(bk + 1) * dim];
                        for j in 0..dim {
                            dz[j] = w_k * z[j];
                        }
                    }
                }

                // 5. Backprop through residual flow -> flow_grads & d_v_bk
                flow_grads.zero();
                model.residual_flow.backward_batch_accum(
                    &d_z_bk[..bk_len * dim],
                    &d_ld_psi_bk[..bk_len],
                    bk_len,
                    &mut flow_ws,
                    &mut flow_grads,
                    &mut d_v_bk[..bk_len * dim],
                );

                // 6. Backprop d_v_bk and d_ld_l (= d_ld_psi_bk) into chart_net
                for b in 0..b_len {
                    let u = &u_batch[b * dim..(b + 1) * dim];
                    let raw = &raw_batch[b * raw_dim..(b + 1) * raw_dim];
                    let d_raw = &mut d_raw_batch[b * raw_dim..(b + 1) * raw_dim];
                    for k in 0..k_n {
                        let bk = b * k_n + k;
                        let (_, mu_off, l_off) = chart_offsets(dim, k_n, k);
                        let mu = &raw[mu_off..mu_off + dim];
                        let l_raw = &raw[l_off..l_off + tril];
                        let dv = &d_v_bk[bk * dim..(bk + 1) * dim];
                        let d_ld = d_ld_psi_bk[bk]; // = -inv_b * resp
                        let (before_l, l_and_after) = d_raw.split_at_mut(l_off);
                        let d_mu = &mut before_l[mu_off..mu_off + dim];
                        let d_l = &mut l_and_after[..tril];
                        chart_whiten_backward(u, mu, l_raw, dv, d_ld, d_mu, d_l);
                    }
                }

                chart_grads.zero();
                model.chart_net.backward_batch_accum(
                    &s_batch[..b_len * summary_dim],
                    &d_raw_batch[..b_len * raw_dim],
                    b_len,
                    &mut chart_ws,
                    &mut chart_grads,
                    &mut d_s_unused[..b_len * summary_dim],
                );

                // 7. Joint global-norm-clipped AdamW step
                let g_sq = chart_grads.grad_sq_norm() + flow_grads.grad_sq_norm();
                if let Some(step) = adam_b.begin_step(g_sq, lr, cfg.weight_decay, 5.0) {
                    let mut off = 0;
                    model
                        .chart_net
                        .adam_step(&chart_grads, &mut adam_b, &mut off, step);
                    model
                        .residual_flow
                        .adam_step(&flow_grads, &mut adam_b, &mut off, step);
                }
            }

            if !es_idx.is_empty() {
                let nll = model.mean_nll_subset(train_s, train_u, &es_idx);
                if nll.is_finite() && nll < best_es_nll - 1e-5 {
                    best_es_nll = nll;
                    best_params.clear();
                    model.append_params(&mut best_params);
                    epochs_no_improve = 0;
                } else {
                    epochs_no_improve += 1;
                    if epochs_no_improve >= patience {
                        break;
                    }
                }
            }
        }

        if !es_idx.is_empty() {
            let mut off = 0;
            model.load_params(&best_params, &mut off);
        }
        Ok(model)
    }

    fn append_params(&self, dst: &mut Vec<f64>) {
        self.chart_net.append_params(dst);
        self.residual_flow.append_params(dst);
    }

    fn load_params(&mut self, src: &[f64], offset: &mut usize) {
        self.chart_net.load_params(src, offset);
        self.residual_flow.load_params(src, offset);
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

    fn mean_chart_only_nll_subset(&self, all_s: &[f64], all_u: &[f64], indices: &[usize]) -> f64 {
        let n = indices.len();
        if n == 0 {
            return f64::INFINITY;
        }
        let sd = self.summary_dim;
        let d = self.dim;
        let k_n = self.n_charts;
        let tril = tril_count(d);
        let raw_dim = chart_raw_dim(d, k_n);
        let base_c = -(d as f64) * HALF_LN_2PI;
        let mut s_buf = vec![0.0; n * sd];
        for (i, &idx) in indices.iter().enumerate() {
            s_buf[i * sd..(i + 1) * sd].copy_from_slice(&all_s[idx * sd..(idx + 1) * sd]);
        }
        let mut raw_buf = vec![0.0; n * raw_dim];
        let mut ws = ResMlpBatchWorkspace::new();
        res_mlp_forward_batch_blocked(&self.chart_net, &s_buf, n, &mut raw_buf, &mut ws);

        let mut v = vec![0.0; d];
        let mut comp_lps = [f64::NEG_INFINITY; PRISM_MAX_CHARTS];
        let mut nll = 0.0;
        for (i, &idx) in indices.iter().enumerate() {
            let u = &all_u[idx * d..(idx + 1) * d];
            let raw = &raw_buf[i * raw_dim..(i + 1) * raw_dim];
            let logits = &raw[0..k_n];
            let lse = log_sum_exp(logits);
            for k in 0..k_n {
                let (logit_idx, mu_off, l_off) = chart_offsets(d, k_n, k);
                let ld = chart_whiten(
                    u,
                    &raw[mu_off..mu_off + d],
                    &raw[l_off..l_off + tril],
                    &mut v,
                );
                let sq: f64 = v.iter().map(|&x| x * x).sum();
                comp_lps[k] = (raw[logit_idx] - lse) + base_c + ld - 0.5 * sq;
            }
            nll -= log_sum_exp(&comp_lps[..k_n]);
        }
        nll / (n as f64)
    }

    /// Batched exact normalized `log q_u(u_i | s_i)` across `n` paired `(u_i, s_i)` rows.
    /// Processes inputs in bounded chunks so peak scratch memory stays small even for large `n`.
    pub(crate) fn log_prob_u_pairs_batch(&self, us: &[f64], ss: &[f64], n: usize, out: &mut [f64]) {
        const MAX_FLOW_ROWS: usize = 2048;
        if n == 0 {
            return;
        }
        let d = self.dim;
        let sd = self.summary_dim;
        let k_n = self.n_charts;
        let tril = tril_count(d);
        let raw_dim = chart_raw_dim(d, k_n);
        let cond_dim = sd + k_n;
        let chunk_n = (MAX_FLOW_ROWS / k_n).max(1).min(n);
        let chunk_nk_cap = chunk_n * k_n;

        let mut raw_buf = vec![0.0; chunk_n * raw_dim];
        let mut ws = ResMlpBatchWorkspace::new();
        let mut v_nk = vec![0.0; chunk_nk_cap * d];
        let mut cond_nk = vec![0.0; chunk_nk_cap * cond_dim];
        let mut ld_l_nk = vec![0.0; chunk_nk_cap];
        let mut z_nk = vec![0.0; chunk_nk_cap * d];
        let mut ld_psi_nk = vec![0.0; chunk_nk_cap];
        let mut comp_lps = [f64::NEG_INFINITY; PRISM_MAX_CHARTS];

        for start in (0..n).step_by(chunk_n) {
            let count = (n - start).min(chunk_n);
            let nk = count * k_n;
            let raw_slice = &mut raw_buf[..count * raw_dim];
            res_mlp_forward_batch_blocked(
                &self.chart_net,
                &ss[start * sd..(start + count) * sd],
                count,
                raw_slice,
                &mut ws,
            );
            cond_nk[..nk * cond_dim].fill(0.0);
            for i in 0..count {
                let gi = start + i;
                let s = &ss[gi * sd..(gi + 1) * sd];
                let u = &us[gi * d..(gi + 1) * d];
                let raw = &raw_slice[i * raw_dim..(i + 1) * raw_dim];
                for k in 0..k_n {
                    let ik = i * k_n + k;
                    let (_, mu_off, l_off) = chart_offsets(d, k_n, k);
                    ld_l_nk[ik] = chart_whiten(
                        u,
                        &raw[mu_off..mu_off + d],
                        &raw[l_off..l_off + tril],
                        &mut v_nk[ik * d..(ik + 1) * d],
                    );
                    let c_row = &mut cond_nk[ik * cond_dim..(ik + 1) * cond_dim];
                    c_row[..sd].copy_from_slice(s);
                    c_row[sd + k] = 1.0;
                }
            }

            self.residual_flow.forward_batch(
                &v_nk[..nk * d],
                &cond_nk[..nk * cond_dim],
                nk,
                &mut z_nk[..nk * d],
                &mut ld_psi_nk[..nk],
            );

            for i in 0..count {
                let raw = &raw_slice[i * raw_dim..(i + 1) * raw_dim];
                let logits = &raw[0..k_n];
                let lse_logits = log_sum_exp(logits);
                for k in 0..k_n {
                    let ik = i * k_n + k;
                    let z = &z_nk[ik * d..(ik + 1) * d];
                    comp_lps[k] = (logits[k] - lse_logits)
                        + log_pdf_standard_normal(z)
                        + ld_psi_nk[ik]
                        + ld_l_nk[ik];
                }
                out[start + i] = log_sum_exp(&comp_lps[..k_n]);
            }
        }
    }

    /// Batched exact normalized `log q_u(u_i | summary)` for `n` points sharing pre-evaluated `raw`.
    /// Processes inputs in bounded chunks so peak scratch memory stays small even for large `n`.
    pub(crate) fn log_prob_u_batch_from_raw(
        &self,
        us: &[f64],
        summary: &[f64],
        raw: &[f64],
        n: usize,
        out: &mut [f64],
    ) {
        const MAX_FLOW_ROWS: usize = 2048;
        if n == 0 {
            return;
        }
        let d = self.dim;
        let sd = self.summary_dim;
        let k_n = self.n_charts;
        let tril = tril_count(d);
        let cond_dim = sd + k_n;
        let logits = &raw[0..k_n];
        let lse_logits = log_sum_exp(logits);

        let chunk_n = (MAX_FLOW_ROWS / k_n).max(1).min(n);
        let chunk_nk_cap = chunk_n * k_n;
        let mut v_nk = vec![0.0; chunk_nk_cap * d];
        let mut cond_nk = vec![0.0; chunk_nk_cap * cond_dim];
        let mut ld_l_nk = vec![0.0; chunk_nk_cap];
        let mut z_nk = vec![0.0; chunk_nk_cap * d];
        let mut ld_psi_nk = vec![0.0; chunk_nk_cap];
        // Pre-populate constant conditioning rows once and reuse across chunks.
        for i in 0..chunk_n {
            for k in 0..k_n {
                let ik = i * k_n + k;
                let c_row = &mut cond_nk[ik * cond_dim..(ik + 1) * cond_dim];
                c_row[..sd].copy_from_slice(summary);
                c_row[sd + k] = 1.0;
            }
        }
        let mut comp_lps = [f64::NEG_INFINITY; PRISM_MAX_CHARTS];

        for start in (0..n).step_by(chunk_n) {
            let count = (n - start).min(chunk_n);
            let nk = count * k_n;
            for i in 0..count {
                let u = &us[(start + i) * d..(start + i + 1) * d];
                for k in 0..k_n {
                    let ik = i * k_n + k;
                    let (_, mu_off, l_off) = chart_offsets(d, k_n, k);
                    ld_l_nk[ik] = chart_whiten(
                        u,
                        &raw[mu_off..mu_off + d],
                        &raw[l_off..l_off + tril],
                        &mut v_nk[ik * d..(ik + 1) * d],
                    );
                }
            }

            self.residual_flow.forward_batch(
                &v_nk[..nk * d],
                &cond_nk[..nk * cond_dim],
                nk,
                &mut z_nk[..nk * d],
                &mut ld_psi_nk[..nk],
            );

            for i in 0..count {
                for k in 0..k_n {
                    let ik = i * k_n + k;
                    let z = &z_nk[ik * d..(ik + 1) * d];
                    comp_lps[k] = (logits[k] - lse_logits)
                        + log_pdf_standard_normal(z)
                        + ld_psi_nk[ik]
                        + ld_l_nk[ik];
                }
                out[start + i] = log_sum_exp(&comp_lps[..k_n]);
            }
        }
    }

    /// Batched exact normalized `log q_u(u_i | summary)` for `n` points sharing a fixed `summary`.
    pub fn log_prob_u_batch(&self, us: &[f64], summary: &[f64], n: usize, out: &mut [f64]) {
        if n == 0 {
            return;
        }
        let raw = self.eval_chart_raw(summary);
        self.log_prob_u_batch_from_raw(us, summary, &raw, n, out);
    }

    pub(crate) fn chart_probs_from_raw(&self, raw: &[f64]) -> ([f64; PRISM_MAX_CHARTS], usize) {
        let k_n = self.n_charts;
        let logits = &raw[0..k_n];
        let lse = log_sum_exp(logits);
        let mut probs = [0.0; PRISM_MAX_CHARTS];
        for k in 0..k_n {
            probs[k] = (logits[k] - lse).exp();
        }
        (probs, k_n)
    }

    /// Batched inverse transform `(k_i, z_i) -> u_i` using bounded-chunk `HaarRqsStack::inverse_batch`.
    pub(crate) fn sample_u_batch_from_kz(
        &self,
        ks: &[usize],
        zs: &[f64],
        summary: &[f64],
        raw: &[f64],
        u_out: &mut [f64],
    ) {
        const MAX_FLOW_ROWS: usize = 2048;
        let n = ks.len();
        if n == 0 {
            return;
        }
        let d = self.dim;
        let sd = self.summary_dim;
        let k_n = self.n_charts;
        let tril = tril_count(d);
        let cond_dim = sd + k_n;
        let chunk_n = MAX_FLOW_ROWS.min(n);

        let mut conds = vec![0.0; chunk_n * cond_dim];
        let mut vs = vec![0.0; chunk_n * d];
        let mut lds = vec![0.0; chunk_n];

        for start in (0..n).step_by(chunk_n) {
            let count = (n - start).min(chunk_n);
            let cond_slice = &mut conds[..count * cond_dim];
            cond_slice.fill(0.0);
            for (i, &k) in ks[start..start + count].iter().enumerate() {
                let row = &mut cond_slice[i * cond_dim..(i + 1) * cond_dim];
                row[..sd].copy_from_slice(summary);
                row[sd + k] = 1.0;
            }
            self.residual_flow.inverse_batch(
                &zs[start * d..(start + count) * d],
                cond_slice,
                count,
                &mut vs[..count * d],
                &mut lds[..count],
            );

            for (i, &k) in ks[start..start + count].iter().enumerate() {
                let (_, mu_off, l_off) = chart_offsets(d, k_n, k);
                chart_unwhiten(
                    &vs[i * d..(i + 1) * d],
                    &raw[mu_off..mu_off + d],
                    &raw[l_off..l_off + tril],
                    &mut u_out[(start + i) * d..(start + i + 1) * d],
                );
            }
        }
    }

    /// Pre-evaluate raw chart backbone parameters for a fixed summary `s`.
    #[must_use]
    pub(crate) fn eval_chart_raw(&self, summary: &[f64]) -> Vec<f64> {
        let mut raw = vec![0.0; chart_raw_dim(self.dim, self.n_charts)];
        self.chart_net.forward(summary, &mut raw);
        raw
    }

    /// Exact normalized `log q_u(u | summary)` using pre-evaluated chart backbone parameters.
    #[must_use]
    pub(crate) fn log_prob_u_from_raw(&self, u: &[f64], summary: &[f64], raw: &[f64]) -> f64 {
        let d = self.dim;
        let k_n = self.n_charts;
        let tril = tril_count(d);

        let logits = &raw[0..k_n];
        let lse_logits = log_sum_exp(logits);
        let mut cond = vec![0.0; self.summary_dim + k_n];
        cond[..self.summary_dim].copy_from_slice(summary);

        let mut v = vec![0.0; d];
        let mut z = vec![0.0; d];
        let mut comp_lps = [f64::NEG_INFINITY; PRISM_MAX_CHARTS];

        for k in 0..k_n {
            let (logit_idx, mu_off, l_off) = chart_offsets(d, k_n, k);
            let mu = &raw[mu_off..mu_off + d];
            let l_raw = &raw[l_off..l_off + tril];
            let ld_l = chart_whiten(u, mu, l_raw, &mut v);

            cond[self.summary_dim..self.summary_dim + k_n].fill(0.0);
            cond[self.summary_dim + k] = 1.0;
            let ld_psi = self.residual_flow.forward_single(&v, &cond, &mut z);

            comp_lps[k] =
                (raw[logit_idx] - lse_logits) + log_pdf_standard_normal(&z) + ld_psi + ld_l;
        }
        log_sum_exp(&comp_lps[..k_n])
    }

    /// Exact `O(1)`-branch sample `u ~ q_u(. | summary)` using pre-evaluated chart parameters.
    #[must_use]
    pub(crate) fn sample_u_from_raw(
        &self,
        summary: &[f64],
        raw: &[f64],
        rng: &mut Substream,
    ) -> Vec<f64> {
        let d = self.dim;
        let k_n = self.n_charts;
        let tril = tril_count(d);

        let logits = &raw[0..k_n];
        let lse = log_sum_exp(logits);
        let mut probs = [0.0; PRISM_MAX_CHARTS];
        for k in 0..k_n {
            probs[k] = (logits[k] - lse).exp();
        }
        let k = sample_categorical(&probs[..k_n], rng);

        let mut cond = vec![0.0; self.summary_dim + k_n];
        cond[..self.summary_dim].copy_from_slice(summary);
        cond[self.summary_dim + k] = 1.0;

        let mut z = vec![0.0; d];
        for zi in &mut z {
            *zi = rng.normal_f64();
        }
        let mut v = vec![0.0; d];
        let _ = self.residual_flow.inverse_single(&z, &cond, &mut v);

        let (_, mu_off, l_off) = chart_offsets(d, k_n, k);
        let mu = &raw[mu_off..mu_off + d];
        let l_raw = &raw[l_off..l_off + tril];
        let mut u = vec![0.0; d];
        chart_unwhiten(&v, mu, l_raw, &mut u);
        u
    }

    /// Exact normalized `log q_u(u | summary)` in whitened `u`-space, evaluating all `K`
    /// chart-flow branches and combining via `log_sum_exp`.
    #[must_use]
    pub fn log_prob_u(&self, u: &[f64], summary: &[f64]) -> f64 {
        let raw = self.eval_chart_raw(summary);
        self.log_prob_u_from_raw(u, summary, &raw)
    }

    /// Exact `O(1)`-branch sample `u ~ q_u(. | summary)`.
    #[must_use]
    pub fn sample_u(&self, summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let raw = self.eval_chart_raw(summary);
        self.sample_u_from_raw(summary, &raw, rng)
    }
}

// ============================================================================
// Head 4: PrismLinearGaussian (Fast Bayes-Optimal Conditional Linear-Gaussian)
// ============================================================================

/// Fast closed-form Bayes-optimal conditional linear-Gaussian head in whitened `u`-space:
///
/// `u | s ~ N(W * s + b, L_cov * L_cov^T)`
///
/// Fitted via 5-fold cross-validated ridge regression `s -> u` with shrinkage Cholesky
/// covariance estimated from strict out-of-fold residuals.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrismLinearGaussian {
    summary_dim: usize,
    dim: usize,
    /// Row-major regression weight matrix `W` (`[dim, summary_dim]`).
    w: Vec<f64>,
    /// Intercept vector `b` (`[dim]`).
    b: Vec<f64>,
    /// Row-major lower-triangular Cholesky factor `L_cov` (`[dim, dim]`) with positive diagonal.
    chol_l: Vec<f64>,
    /// Precomputed `-d/2 * ln(2*pi) - sum_j ln(L_cov[j, j])`.
    log_norm_const: f64,
}

impl PrismLinearGaussian {
    /// Fit a [`PrismLinearGaussian`] strictly on the training split `(train_s, train_u)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions are invalid, mismatched, or `n_train < 2`.
    pub fn fit(
        train_s: &[f64],
        train_u: &[f64],
        n_train: usize,
        summary_dim: usize,
        dim: usize,
    ) -> Result<Self, SbiError> {
        Self::fit_prefix(train_s, train_u, n_train, summary_dim, summary_dim, dim)
    }

    /// Fit a [`PrismLinearGaussian`] restricted to the leading `active_prefix_dim` summary
    /// coordinates (`1..=summary_dim`), padding inactive regression columns with `0.0`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if dimensions are invalid, mismatched, or `n_train < 2`.
    #[allow(clippy::too_many_lines)]
    pub fn fit_prefix(
        train_s: &[f64],
        train_u: &[f64],
        n_train: usize,
        summary_dim: usize,
        active_prefix_dim: usize,
        dim: usize,
    ) -> Result<Self, SbiError> {
        const LAMBDAS: [f64; 14] = [
            1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 100.0,
        ];
        if dim == 0 || summary_dim == 0 || active_prefix_dim == 0 || active_prefix_dim > summary_dim
        {
            return Err(SbiError::InvalidConfig {
                detail: "PrismLinearGaussian dimensions must be positive and prefix <= summary_dim"
                    .to_owned(),
            });
        }
        if n_train < 2 {
            return Err(SbiError::InsufficientData {
                detail: format!("PrismLinearGaussian requires n_train >= 2, got {n_train}"),
            });
        }
        if train_s.len() != n_train * summary_dim || train_u.len() != n_train * dim {
            return Err(SbiError::DimensionMismatch {
                expected: n_train * dim,
                actual: train_u.len(),
            });
        }

        let p = active_prefix_dim;
        let q = dim;
        let inv_n = 1.0 / (n_train as f64);

        let mut s_mean = vec![0.0; p];
        let mut u_mean = vec![0.0; q];
        for i in 0..n_train {
            let sr = &train_s[i * summary_dim..i * summary_dim + p];
            for j in 0..p {
                s_mean[j] += sr[j];
            }
            let ur = &train_u[i * q..(i + 1) * q];
            for j in 0..q {
                u_mean[j] += ur[j];
            }
        }
        for v in &mut s_mean {
            *v *= inv_n;
        }
        for v in &mut u_mean {
            *v *= inv_n;
        }

        let mut s_centered = vec![0.0; n_train * p];
        let mut u_centered = vec![0.0; n_train * q];
        for i in 0..n_train {
            let sr = &train_s[i * summary_dim..i * summary_dim + p];
            for j in 0..p {
                s_centered[i * p + j] = sr[j] - s_mean[j];
            }
            for j in 0..q {
                u_centered[i * q + j] = train_u[i * q + j] - u_mean[j];
            }
        }

        let solve_ridge = |sts: &Mat<f64>, stu: &Mat<f64>, reg: f64| -> Mat<f64> {
            let mut a = sts.clone();
            for j in 0..p {
                a[(j, j)] += reg;
            }
            let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
                p,
                Par::Seq,
                Spec::default(),
            ));
            let chol_ok = cholesky_in_place(
                a.as_mut(),
                LltRegularization::default(),
                Par::Seq,
                MemStack::new(&mut mem),
                Spec::default(),
            )
            .is_ok();
            let factored = if chol_ok {
                true
            } else {
                a = sts.clone();
                for j in 0..p {
                    a[(j, j)] += reg + 1.0;
                }
                cholesky_in_place(
                    a.as_mut(),
                    LltRegularization::default(),
                    Par::Seq,
                    MemStack::new(&mut mem),
                    Spec::default(),
                )
                .is_ok()
            };
            if !factored {
                return Mat::zeros(p, q);
            }
            let mut rhs = stu.clone();
            llt_solve_in_place(a.as_ref(), rhs.as_mut(), Par::Seq, MemStack::new(&mut []));
            rhs
        };

        let s_all = MatRef::from_row_major_slice(&s_centered, n_train, p);
        let u_all = MatRef::from_row_major_slice(&u_centered, n_train, q);
        let mut sts_full = Mat::<f64>::zeros(p, p);
        let mut stu_full = Mat::<f64>::zeros(p, q);
        matmul(
            sts_full.as_mut(),
            Accum::Replace,
            s_all.transpose(),
            s_all,
            1.0,
            Par::Seq,
        );
        matmul(
            stu_full.as_mut(),
            Accum::Replace,
            s_all.transpose(),
            u_all,
            1.0,
            Par::Seq,
        );
        numenomics_core::simd::vzeroupper();

        let n_folds = if n_train >= 25 { 5 } else { 2 };
        let mut best_lam_idx = vec![10_usize; q]; // default 1.0
        let mut best_mse_col = vec![f64::INFINITY; q];
        let mut oof_preds = vec![0.0; n_train * q];

        if n_train >= 8 {
            let mut fold_tr_sts = Vec::with_capacity(n_folds);
            let mut fold_tr_stu = Vec::with_capacity(n_folds);
            let mut fold_du_tr = Vec::with_capacity(n_folds);
            let mut fold_sf_shifted = Vec::with_capacity(n_folds);
            let mut fold_ranges = Vec::with_capacity(n_folds);

            for f in 0..n_folds {
                let start = (f * n_train) / n_folds;
                let end = ((f + 1) * n_train) / n_folds;
                let nf = end - start;
                let n_tr = (n_train - nf).max(1) as f64;
                fold_ranges.push((start, end));

                let sf = MatRef::from_row_major_slice(&s_centered[start * p..end * p], nf, p);
                let uf = MatRef::from_row_major_slice(&u_centered[start * q..end * q], nf, q);
                let mut fsts = Mat::<f64>::zeros(p, p);
                let mut fstu = Mat::<f64>::zeros(p, q);
                matmul(
                    fsts.as_mut(),
                    Accum::Replace,
                    sf.transpose(),
                    sf,
                    1.0,
                    Par::Seq,
                );
                matmul(
                    fstu.as_mut(),
                    Accum::Replace,
                    sf.transpose(),
                    uf,
                    1.0,
                    Par::Seq,
                );
                numenomics_core::simd::vzeroupper();

                let mut ds_tr = vec![0.0; p];
                let mut du_tr = vec![0.0; q];
                for i in start..end {
                    let sr = &s_centered[i * p..(i + 1) * p];
                    for j in 0..p {
                        ds_tr[j] -= sr[j];
                    }
                    let ur = &u_centered[i * q..(i + 1) * q];
                    for c in 0..q {
                        du_tr[c] -= ur[c];
                    }
                }
                for v in &mut ds_tr {
                    *v /= n_tr;
                }
                for v in &mut du_tr {
                    *v /= n_tr;
                }

                let mut tr_sts = sts_full.clone();
                let mut tr_stu = stu_full.clone();
                for r in 0..p {
                    let n_ds_r = n_tr * ds_tr[r];
                    for c in 0..p {
                        tr_sts[(r, c)] -= fsts[(r, c)] + n_ds_r * ds_tr[c];
                    }
                    for c in 0..q {
                        tr_stu[(r, c)] -= fstu[(r, c)] + n_ds_r * du_tr[c];
                    }
                }

                let mut sf_shift = vec![0.0; nf * p];
                for i in 0..nf {
                    let src = &s_centered[(start + i) * p..(start + i + 1) * p];
                    let dst = &mut sf_shift[i * p..(i + 1) * p];
                    for j in 0..p {
                        dst[j] = src[j] - ds_tr[j];
                    }
                }

                fold_tr_sts.push(tr_sts);
                fold_tr_stu.push(tr_stu);
                fold_du_tr.push(du_tr);
                fold_sf_shifted.push(sf_shift);
            }

            let mut mse_col = vec![0.0; q];
            for (l_idx, &lam) in LAMBDAS.iter().enumerate() {
                mse_col.fill(0.0);
                for f in 0..n_folds {
                    let (start, end) = fold_ranges[f];
                    let nf = end - start;
                    let n_tr = (n_train - nf).max(1) as f64;
                    let beta = solve_ridge(&fold_tr_sts[f], &fold_tr_stu[f], lam * n_tr);
                    let sf = MatRef::from_row_major_slice(&fold_sf_shifted[f], nf, p);
                    let mut pred = Mat::<f64>::zeros(nf, q);
                    matmul(
                        pred.as_mut(),
                        Accum::Replace,
                        sf,
                        beta.as_ref(),
                        1.0,
                        Par::Seq,
                    );
                    numenomics_core::simd::vzeroupper();
                    let du_tr = &fold_du_tr[f];
                    for i in 0..nf {
                        let ur = &u_centered[(start + i) * q..(start + i + 1) * q];
                        for c in 0..q {
                            let diff = (du_tr[c] + pred[(i, c)]) - ur[c];
                            mse_col[c] += diff * diff;
                        }
                    }
                }
                for c in 0..q {
                    if mse_col[c].is_finite() && mse_col[c] < best_mse_col[c] {
                        best_mse_col[c] = mse_col[c];
                        best_lam_idx[c] = l_idx;
                    }
                }
            }

            for (l_idx, &lam) in LAMBDAS.iter().enumerate() {
                if !best_lam_idx.contains(&l_idx) {
                    continue;
                }
                for f in 0..n_folds {
                    let (start, end) = fold_ranges[f];
                    let nf = end - start;
                    let n_tr = (n_train - nf).max(1) as f64;
                    let beta = solve_ridge(&fold_tr_sts[f], &fold_tr_stu[f], lam * n_tr);
                    let sf = MatRef::from_row_major_slice(&fold_sf_shifted[f], nf, p);
                    let mut pred = Mat::<f64>::zeros(nf, q);
                    matmul(
                        pred.as_mut(),
                        Accum::Replace,
                        sf,
                        beta.as_ref(),
                        1.0,
                        Par::Seq,
                    );
                    numenomics_core::simd::vzeroupper();
                    let du_tr = &fold_du_tr[f];
                    for i in 0..nf {
                        let dst = &mut oof_preds[(start + i) * q..(start + i + 1) * q];
                        for c in 0..q {
                            if best_lam_idx[c] == l_idx {
                                dst[c] = u_mean[c] + du_tr[c] + pred[(i, c)];
                            }
                        }
                    }
                }
            }
        }

        // Fit full-train (W [q, summary_dim], b [q]) using per-column optimal lambdas.
        let mut beta_full = Mat::<f64>::zeros(p, q);
        for (l_idx, &lam) in LAMBDAS.iter().enumerate() {
            if !best_lam_idx.contains(&l_idx) {
                continue;
            }
            let beta_l = solve_ridge(&sts_full, &stu_full, lam * (n_train as f64));
            for c in 0..q {
                if best_lam_idx[c] == l_idx {
                    for j in 0..p {
                        beta_full[(j, c)] = beta_l[(j, c)];
                    }
                }
            }
        }

        let mut w = vec![0.0; q * summary_dim];
        let mut b = vec![0.0; q];
        for o in 0..q {
            let mut dot = 0.0;
            for j in 0..p {
                let v = beta_full[(j, o)];
                w[o * summary_dim + j] = v;
                dot += v * s_mean[j];
            }
            b[o] = u_mean[o] - dot;
        }

        if n_train < 8 {
            for i in 0..n_train {
                let sr = &train_s[i * summary_dim..(i + 1) * summary_dim];
                let dst = &mut oof_preds[i * q..(i + 1) * q];
                for o in 0..q {
                    let row = &w[o * summary_dim..o * summary_dim + p];
                    let mut acc = b[o];
                    for j in 0..p {
                        acc += row[j] * sr[j];
                    }
                    dst[o] = acc;
                }
            }
        }

        // Empirical covariance S_res of out-of-fold residuals r_i = u_i - hat_u_oof_i.
        let mut s_res = vec![0.0; q * q];
        let mut r_buf = vec![0.0; q];
        for i in 0..n_train {
            let ur = &train_u[i * q..(i + 1) * q];
            let pr = &oof_preds[i * q..(i + 1) * q];
            for a in 0..q {
                r_buf[a] = ur[a] - pr[a];
            }
            for a in 0..q {
                for c in 0..=a {
                    s_res[a * q + c] += r_buf[a] * r_buf[c];
                }
            }
        }
        for a in 0..q {
            for c in 0..=a {
                let v = s_res[a * q + c] * inv_n;
                s_res[a * q + c] = v;
                s_res[c * q + a] = v;
            }
        }

        // Shrinkage covariance: (1 - gamma) * S_res + gamma * diag(S_res) + 1e-6 * I.
        let gamma = ((q + 2) as f64) / ((n_train + q + 2) as f64);
        let mut sigma = Mat::<f64>::zeros(q, q);
        for a in 0..q {
            for c in 0..=a {
                let v = if a == c {
                    s_res[a * q + a].max(0.0) + 1e-6
                } else {
                    (1.0 - gamma) * s_res[a * q + c]
                };
                sigma[(a, c)] = v;
                sigma[(c, a)] = v;
            }
        }

        let mut chol_l = vec![0.0; q * q];
        let mut log_det_l = 0.0;
        let mut chol_mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
            q,
            Par::Seq,
            Spec::default(),
        ));
        let chol_ok = if cholesky_in_place(
            sigma.as_mut(),
            LltRegularization::default(),
            Par::Seq,
            MemStack::new(&mut chol_mem),
            Spec::default(),
        )
        .is_ok()
        {
            let l_ref = sigma.as_ref();
            let mut valid = true;
            for i in 0..q {
                let diag = l_ref[(i, i)];
                if !diag.is_finite() || diag <= 1e-12 {
                    valid = false;
                    break;
                }
                log_det_l += diag.ln();
                for j in 0..=i {
                    let val = l_ref[(i, j)];
                    if !val.is_finite() {
                        valid = false;
                        break;
                    }
                    chol_l[i * q + j] = val;
                }
                if !valid {
                    break;
                }
            }
            valid
        } else {
            false
        };

        if !chol_ok {
            chol_l.fill(0.0);
            log_det_l = 0.0;
            for i in 0..q {
                let sd = (s_res[i * q + i].max(0.0) + 1e-6).sqrt();
                chol_l[i * q + i] = sd;
                log_det_l += sd.ln();
            }
        }
        let log_norm_const = -(q as f64) * HALF_LN_2PI - log_det_l;

        Ok(Self {
            summary_dim,
            dim,
            w,
            b,
            chol_l,
            log_norm_const,
        })
    }

    /// Compute the conditional Gaussian mean `mu(s) = W * s + b` in whitened `u`-space.
    #[must_use]
    pub fn predict_mean(&self, summary: &[f64]) -> Vec<f64> {
        let p = self.summary_dim;
        let q = self.dim;
        let mut mean = vec![0.0; q];
        for o in 0..q {
            let row = &self.w[o * p..(o + 1) * p];
            let mut acc = self.b[o];
            for j in 0..p {
                acc += row[j] * summary[j];
            }
            mean[o] = acc;
        }
        mean
    }

    /// Exact normalized `log q_u(u | summary)` using a precomputed conditional mean `mean`.
    #[must_use]
    pub fn log_prob_u_with_mean(&self, u: &[f64], mean: &[f64]) -> f64 {
        let d = self.dim;
        let mut z = vec![0.0; d];
        let mut sq = 0.0;
        for i in 0..d {
            let mut rhs = u[i] - mean[i];
            let row_off = i * d;
            for j in 0..i {
                rhs -= self.chol_l[row_off + j] * z[j];
            }
            let zi = rhs / self.chol_l[row_off + i];
            z[i] = zi;
            sq += zi * zi;
        }
        self.log_norm_const - 0.5 * sq
    }

    /// Exact single-pass sample `u ~ q_u(. | summary)` using a precomputed conditional mean `mean`.
    #[must_use]
    pub fn sample_u_with_mean(&self, mean: &[f64], rng: &mut Substream) -> Vec<f64> {
        let d = self.dim;
        let mut z = vec![0.0; d];
        for zi in &mut z {
            *zi = rng.normal_f64();
        }
        let mut u = vec![0.0; d];
        for i in 0..d {
            let row_off = i * d;
            let mut acc = mean[i];
            for j in 0..=i {
                acc += self.chol_l[row_off + j] * z[j];
            }
            u[i] = acc;
        }
        u
    }

    /// Exact normalized `log q_u(u | summary)` in whitened `u`-space.
    #[must_use]
    pub fn log_prob_u(&self, u: &[f64], summary: &[f64]) -> f64 {
        let mean = self.predict_mean(summary);
        self.log_prob_u_with_mean(u, &mean)
    }

    /// Exact single-pass sample `u ~ q_u(. | summary)`.
    #[must_use]
    pub fn sample_u(&self, summary: &[f64], rng: &mut Substream) -> Vec<f64> {
        let mean = self.predict_mean(summary);
        self.sample_u_with_mean(&mean, rng)
    }

    /// Exact log-Jacobian determinant `-sum_j ln L_0[j, j]` of the Stage-0 whitening map
    /// `u -> z_0 = L_0^{-1} (u - mu(summary))`.
    #[must_use]
    pub fn log_det_whiten(&self) -> f64 {
        self.log_norm_const + (self.dim as f64) * HALF_LN_2PI
    }

    /// Stage-0 exact-Jacobian whitening `u -> (z_0 = L_0^{-1}(u - mu(summary)), log_det_whiten)`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite inputs.
    pub fn whiten_residual(&self, u: &[f64], summary: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
        if u.len() != self.dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.dim,
                actual: u.len(),
            });
        }
        if summary.len() != self.summary_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.summary_dim,
                actual: summary.len(),
            });
        }
        if !u.iter().all(|v| v.is_finite()) || !summary.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite input in PrismLinearGaussian::whiten_residual".to_owned(),
            });
        }
        let mean = self.predict_mean(summary);
        let d = self.dim;
        let mut z0 = vec![0.0; d];
        for i in 0..d {
            let mut rhs = u[i] - mean[i];
            let row_off = i * d;
            for j in 0..i {
                rhs -= self.chol_l[row_off + j] * z0[j];
            }
            let zi = rhs / self.chol_l[row_off + i];
            if !zi.is_finite() {
                return Err(SbiError::NumericalFailure {
                    detail: "non-finite whitened residual in PrismLinearGaussian::whiten_residual"
                        .to_owned(),
                });
            }
            z0[i] = zi;
        }
        Ok((z0, self.log_det_whiten()))
    }

    /// Exact inverse of [`Self::whiten_residual`]: `z_0 -> u = mu(summary) + L_0 z_0`.
    ///
    /// # Errors
    /// Returns [`SbiError`] on dimension mismatch or non-finite inputs.
    pub fn unwhiten_residual(&self, z0: &[f64], summary: &[f64]) -> Result<Vec<f64>, SbiError> {
        if z0.len() != self.dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.dim,
                actual: z0.len(),
            });
        }
        if summary.len() != self.summary_dim {
            return Err(SbiError::DimensionMismatch {
                expected: self.summary_dim,
                actual: summary.len(),
            });
        }
        if !z0.iter().all(|v| v.is_finite()) || !summary.iter().all(|v| v.is_finite()) {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite input in PrismLinearGaussian::unwhiten_residual".to_owned(),
            });
        }
        let mean = self.predict_mean(summary);
        let d = self.dim;
        let mut u = vec![0.0; d];
        for i in 0..d {
            let row_off = i * d;
            let mut acc = mean[i];
            for j in 0..=i {
                acc += self.chol_l[row_off + j] * z0[j];
            }
            if !acc.is_finite() {
                return Err(SbiError::NumericalFailure {
                    detail:
                        "non-finite unwhitened output in PrismLinearGaussian::unwhiten_residual"
                            .to_owned(),
                });
            }
            u[i] = acc;
        }
        Ok(u)
    }
}

#[cfg(test)]
mod fast_runtime_tests {
    use super::*;

    #[test]
    fn haar_rqs_stack_forward_and_inverse_batch_parity_and_roundtrip() {
        let d = 4;
        let cond_dim = 6;
        let mut rng = Substream::new(2026, PhaseDomain::Pilot, 0, 0);
        let mut stack = HaarRqsStack::new(d, cond_dim, 4, 8, 4.5, 24, &mut rng).unwrap();
        // Perturb output layers so every block performs a nontrivial nonlinear spline transform
        for blk in &mut stack.blocks {
            for w in &mut blk.cond_net.l2.w {
                *w = 0.15 * rng.normal_f64();
            }
            for b in &mut blk.cond_net.l2.b {
                *b = 0.1 * rng.normal_f64();
            }
        }

        for &n in &[0_usize, 1, 7, 64] {
            let mut xs = Vec::with_capacity(n * d);
            let mut conds = Vec::with_capacity(n * cond_dim);
            for i in 0..n {
                for j in 0..d {
                    // Include extreme tail points outside the [-4.5, 4.5] spline knot box
                    let val = if i == 0 && n > 1 && j == 0 {
                        50.0
                    } else if i == 0 && n > 1 && j == 1 {
                        -50.0
                    } else {
                        2.0 * rng.normal_f64()
                    };
                    xs.push(val);
                }
                for _ in 0..cond_dim {
                    conds.push(rng.normal_f64());
                }
            }

            let mut z_batch = vec![0.0; n * d];
            let mut ld_batch = vec![0.0; n];
            stack.forward_batch(&xs, &conds, n, &mut z_batch, &mut ld_batch);

            let mut x_rec = vec![0.0; n * d];
            let mut ld_inv = vec![0.0; n];
            stack.inverse_batch(&z_batch, &conds, n, &mut x_rec, &mut ld_inv);

            for i in 0..n {
                let x_i = &xs[i * d..(i + 1) * d];
                let c_i = &conds[i * cond_dim..(i + 1) * cond_dim];
                let mut z_s = vec![0.0; d];
                let ld_s = stack.forward_single(x_i, c_i, &mut z_s);
                let mut x_s = vec![0.0; d];
                let ld_inv_s = stack.inverse_single(&z_s, c_i, &mut x_s);

                for j in 0..d {
                    assert!(
                        (z_batch[i * d + j] - z_s[j]).abs() < 1e-12,
                        "forward_batch mismatch n={n} i={i} j={j}"
                    );
                    assert!(
                        (x_rec[i * d + j] - x_s[j]).abs() < 1e-12,
                        "inverse_batch mismatch n={n} i={i} j={j}"
                    );
                    assert!(
                        (x_rec[i * d + j] - x_i[j]).abs() < 1e-9,
                        "roundtrip mismatch n={n} i={i} j={j}: {} vs {}",
                        x_rec[i * d + j],
                        x_i[j]
                    );
                }
                assert!(
                    (ld_batch[i] - ld_s).abs() < 1e-12,
                    "log_det forward mismatch n={n} i={i}"
                );
                assert!(
                    (ld_inv[i] - ld_inv_s).abs() < 1e-12,
                    "log_det inverse mismatch n={n} i={i}"
                );
                assert!(
                    (ld_batch[i] + ld_inv[i]).abs() < 1e-9,
                    "log_det roundtrip mismatch n={n} i={i}: {}",
                    ld_batch[i] + ld_inv[i]
                );
            }

            // Also verify const-cond variants match
            let c_single: Vec<f64> = (0..cond_dim).map(|_| rng.normal_f64()).collect();
            let mut z_cc = vec![0.0; n * d];
            let mut ld_cc = vec![0.0; n];
            stack.forward_batch_const_cond(&xs, &c_single, n, &mut z_cc, &mut ld_cc);
            let mut x_cc = vec![0.0; n * d];
            let mut ld_cc_inv = vec![0.0; n];
            stack.inverse_batch_const_cond(&z_cc, &c_single, n, &mut x_cc, &mut ld_cc_inv);
            for i in 0..n {
                let mut z_s = vec![0.0; d];
                let ld_s = stack.forward_single(&xs[i * d..(i + 1) * d], &c_single, &mut z_s);
                for j in 0..d {
                    assert!((z_cc[i * d + j] - z_s[j]).abs() < 1e-12);
                    assert!((x_cc[i * d + j] - xs[i * d + j]).abs() < 1e-9);
                }
                assert!((ld_cc[i] - ld_s).abs() < 1e-12);
                assert!((ld_cc[i] + ld_cc_inv[i]).abs() < 1e-9);
            }
        }
    }
}
