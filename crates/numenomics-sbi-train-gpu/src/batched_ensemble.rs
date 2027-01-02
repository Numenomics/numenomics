//! Portable high-D `M`-member batched `bmm` compact `DualCoupling` ensemble,
//! isotropic RMS observation standardizer, unbounded `shifted_softplus(arcsinh(s))`
//! scale transform, and inner-validation log-score stacking (`NormalizedPosterior`).
//!
//! Directly graduates the empirically validated RTX 5090 Wave 2/3 high-D scaling wins
//! (`10D–64D`, `127–620 MiB` VRAM, portable across `ndarray`, `wgpu`, and `cuda`):
//! 1. [`IsotropicRmsScaler`]: preserves physical sensor SNR ratios (`35.35x` boundary vs
//!    interior pressure on `frontier_porous_darcy_32d`) via global RMS scaling, automatically
//!    falling back to floored per-coordinate scaling only when heavy-tailed/mixed-unit
//!    outliers exceed `100x` max-to-median std ratio.
//! 2. [`shifted_softplus_arcsinh_burn`]: unbounded smooth positive scale transform with
//!    `f(0) = 1` and `~1/s` tail gradient (avoiding `tanh` saturation on sharp high-D modes).
//! 3. [`BatchedDualCouplingEnsemble`]: executes `M` diverse-permutation compact `(128, 128)`
//!    `HardSiLU` `DualCoupling` flows in a single portable 3D batched `Tensor::matmul`
//!    (`[M, B, in] @ [M, in, out]`), saturating GPU SMs without extra kernel launches.
//! 4. [`fit_log_score_stacking_weights_f64`]: convex EM simplex stacking on inner validation
//!    log-densities preserving exact [`ArtifactCapability::NormalizedPosterior`] normalization.

use std::f32::consts::PI;

use burn::module::Param;
use burn::prelude::*;
use burn::tensor::Int;
use burn::tensor::activation::softplus;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_sbi::prism::artifact_v1::ArtifactCapability;
use serde::{Deserialize, Serialize};

use crate::conformal_mobius::hard_silu;

const SHIFTED_SP_OFFSET: f32 = 0.541_324_85_f32; // ln(e - 1)

/// Train-only isotropic RMS observation standardizer with automatic heavy-tail/mixed-unit fallback.
///
/// When `max(std_j) / median(std_j) <= outlier_ratio_threshold` (default `100.0`), scales all
/// observation coordinates by the single global RMS `sqrt(mean_j var_j)` so low-variance pure-noise
/// sensors are never amplified relative to high-SNR sensors. Otherwise falls back to
/// `max(std_j, 0.1 * median(std))` per coordinate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IsotropicRmsScaler {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
    pub used_isotropic: bool,
    pub max_to_median_std_ratio: f64,
}

impl IsotropicRmsScaler {
    /// Fit strictly on training observations `[N, D_y]`.
    pub fn fit_train_only(y_train: &[Vec<f64>], outlier_ratio_threshold: f64) -> Self {
        assert!(!y_train.is_empty(), "y_train must be non-empty");
        let n = y_train.len();
        let d = y_train[0].len();
        assert!(d >= 1, "observation dim must be >= 1");
        assert!(
            outlier_ratio_threshold > 1.0 && outlier_ratio_threshold.is_finite(),
            "outlier_ratio_threshold must be finite and > 1.0"
        );

        let mut mean = vec![0.0_f64; d];
        for row in y_train {
            assert_eq!(row.len(), d, "inconsistent observation dimension");
            for (j, &val) in row.iter().enumerate() {
                assert!(val.is_finite(), "y_train must contain only finite values");
                mean[j] += val;
            }
        }
        for m in &mut mean {
            *m /= n as f64;
        }

        let mut var = vec![0.0_f64; d];
        for row in y_train {
            for (j, &val) in row.iter().enumerate() {
                let diff = val - mean[j];
                var[j] += diff * diff;
            }
        }
        for v in &mut var {
            *v /= n as f64;
        }

        let std_coord: Vec<f64> = var.iter().map(|v| v.sqrt().max(1e-6)).collect();
        let rms_global = (var.iter().sum::<f64>() / d as f64).sqrt().max(1e-6);

        let mut sorted = std_coord.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med_std = if d % 2 == 1 {
            sorted[d / 2]
        } else {
            0.5 * (sorted[d / 2 - 1] + sorted[d / 2])
        }
        .max(1e-6);
        let max_std = *sorted.last().unwrap_or(&1.0);
        let ratio = max_std / med_std;

        let (scale, used_isotropic) = if ratio > outlier_ratio_threshold {
            let floor = 0.1 * med_std;
            (std_coord.iter().map(|&s| s.max(floor)).collect(), false)
        } else {
            (vec![rms_global; d], true)
        };

        Self {
            mean,
            scale,
            used_isotropic,
            max_to_median_std_ratio: ratio,
        }
    }

    /// Transform a single observation vector.
    pub fn transform_row(&self, row: &[f64]) -> Vec<f64> {
        assert_eq!(row.len(), self.mean.len(), "observation dimension mismatch");
        row.iter()
            .enumerate()
            .map(|(j, &v)| (v - self.mean[j]) / self.scale[j])
            .collect()
    }

    /// Transform a batch of observations into a flat row-major `Vec<f32>` for GPU upload.
    pub fn transform_batch_f32(&self, rows: &[Vec<f64>]) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows.len() * self.mean.len());
        for row in rows {
            assert_eq!(row.len(), self.mean.len(), "observation dimension mismatch");
            for (j, &v) in row.iter().enumerate() {
                out.push(((v - self.mean[j]) / self.scale[j]) as f32);
            }
        }
        out
    }
}

/// Cancellation-free, `abs`-free `arcsinh(x)` followed by Burn's smooth shifted softplus
/// `softplus(asinh(x) + ln(e - 1))`, satisfying `f(0) = 1.0` and exact nonzero derivative
/// `f'(0) = sigmoid(ln(e - 1)) = (e - 1) / e ≈ 0.63212` so zero-initialized scale heads train
/// cleanly from step 0.
pub fn shifted_softplus_arcsinh_burn<const D: usize>(raw: Tensor<D>) -> Tensor<D> {
    let x = raw.clamp(-1.0e8, 1.0e8);
    let sq = (x.clone() * x.clone() + 1.0).sqrt();
    // Both branches avoid `abs()` so backward at x == 0 uses the exact smooth pos_branch derivative 1.0!
    let pos_branch = (x.clone() + sq.clone()).clamp_min(1e-7).log();
    let neg_branch = (x.clone().neg() + sq).clamp_min(1e-7).log().neg();
    let asinh_x = pos_branch.mask_where(x.lower_elem(0.0), neg_branch);
    let z = asinh_x + SHIFTED_SP_OFFSET;
    softplus(z, 1.0).clamp_min(1e-5)
}

/// Straight-through `1/M` gradient scaling for a shared observation encoder context `[B, D_ctx]`
/// feeding an `M`-member batched `bmm` flow ensemble whose training loss sums per-member NLLs
/// (`-sum_m mean_b log_prob_m`).
///
/// Uses `detached + (ctx - detached) * (1 / M)` so finite forward outputs are bit-identical to
/// `ctx` for every `M >= 1` (including non-power-of-two `M` and subnormal values), while backward
/// gradients flowing into the shared encoder are multiplied by `1 / M` so both the shared encoder
/// and each flow member update at exact `1.0x` gradient scale.
#[must_use]
pub fn scale_shared_context_grad(ctx: Tensor<2>, m_members: usize) -> Tensor<2> {
    assert!(m_members >= 1, "m_members must be >= 1");
    if m_members == 1 {
        return ctx;
    }
    let scale = 1.0_f32 / (m_members as f32);
    let detached = ctx.clone().detach();
    detached.clone() + (ctx - detached).mul_scalar(scale)
}

/// Exact convex EM log-score stacking over inner validation log-densities `[M][N_val]`.
///
/// Applies a `1e-4` floor before final simplex renormalization (so all weights are strictly
/// positive and sum to `1.0`) maximizing `mean_n logsumexp_m(log w_m + val_log_q[m][n])`.
/// When `n_iters == 0`, returns exact uniform weights `1 / M`.
pub fn fit_log_score_stacking_weights_f64(
    val_log_q_members: &[Vec<f64>],
    n_iters: usize,
) -> Vec<f64> {
    let m = val_log_q_members.len();
    assert!(m >= 1, "at least one member required");
    let n = val_log_q_members[0].len();
    assert!(n >= 1, "validation set must be non-empty");
    for row in val_log_q_members {
        assert_eq!(row.len(), n, "member validation length mismatch");
        assert!(
            row.iter().all(|v| v.is_finite()),
            "val_log_q_members must contain only finite values"
        );
    }
    if m == 1 || n_iters == 0 {
        return vec![1.0 / (m as f64); m];
    }

    let mut w = vec![1.0 / (m as f64); m];
    let mut log_w = vec![0.0_f64; m];
    for _ in 0..n_iters {
        for (lw, &wi) in log_w.iter_mut().zip(w.iter()) {
            *lw = wi.max(1e-12).ln();
        }
        let mut next_w = vec![0.0_f64; m];
        for i in 0..n {
            let mut lmax = f64::NEG_INFINITY;
            for mi in 0..m {
                let v = log_w[mi] + val_log_q_members[mi][i];
                if v > lmax {
                    lmax = v;
                }
            }
            let mut denom = 0.0_f64;
            for mi in 0..m {
                denom += (log_w[mi] + val_log_q_members[mi][i] - lmax).exp();
            }
            for mi in 0..m {
                next_w[mi] += (log_w[mi] + val_log_q_members[mi][i] - lmax).exp() / denom;
            }
        }
        let mut sum = 0.0_f64;
        for nw in &mut next_w {
            *nw = (*nw / (n as f64)).max(1e-4);
            sum += *nw;
        }
        for (wi, &nw) in w.iter_mut().zip(next_w.iter()) {
            *wi = nw / sum;
        }
    }
    w
}

/// Configuration for [`BatchedDualCouplingEnsemble`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchedDualCouplingConfig {
    /// Number of parallel ensemble members `M >= 1` (recommended `4` for SM saturation under <=8GB).
    pub num_members: usize,
    /// Target parameter dimension `d_theta >= 2`.
    pub dim: usize,
    /// Conditioning vector dimension `d_ctx >= 1`.
    pub cond_dim: usize,
    /// Number of ActNorm + RandomPermutation + DualCoupling blocks (default `6`).
    pub depth: usize,
    /// Compact two-layer MLP hidden width (default `128`).
    pub hidden_dim: usize,
    /// Deterministic seed for per-member weight initialization and coordinate permutations.
    pub seed: u64,
}

impl Default for BatchedDualCouplingConfig {
    fn default() -> Self {
        Self {
            num_members: 4,
            dim: 32,
            cond_dim: 64,
            depth: 6,
            hidden_dim: 128,
            seed: 20261231,
        }
    }
}

fn deterministic_normals(seed: u64, stream_id: u64, count: usize, std_dev: f32) -> Vec<f32> {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x424D_4D45, stream_id);
    (0..count)
        .map(|_| (rng.normal_f64() as f32) * std_dev)
        .collect()
}

fn deterministic_permutation(seed: u64, stream_id: u64, dim: usize) -> Vec<usize> {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x5045_524D, stream_id);
    let mut p: Vec<usize> = (0..dim).collect();
    for i in (1..dim).rev() {
        let u = rng.uniform_f64().clamp(0.0, 1.0 - 1e-12);
        let j = (u * ((i + 1) as f64)) as usize;
        p.swap(i, j);
    }
    p
}

/// `M` independent linear layers fused into one portable 3D batched `Tensor::matmul`.
#[derive(Module, Debug)]
struct BatchedLinear3d {
    weight: Param<Tensor<3>>, // [M, in_f, out_f]
    bias: Param<Tensor<3>>,   // [M, 1, out_f]
}

impl BatchedLinear3d {
    fn new(
        m: usize,
        in_f: usize,
        out_f: usize,
        zero_init: bool,
        seed: u64,
        stream_id: u64,
        device: &Device,
    ) -> Self {
        let w = if zero_init {
            Tensor::<3>::zeros([m, in_f, out_f], device)
        } else {
            let std_dev = (2.0 / (in_f + out_f) as f32).sqrt();
            let vals = deterministic_normals(seed, stream_id, m * in_f * out_f, std_dev);
            Tensor::<1>::from_floats(vals.as_slice(), device).reshape([m, in_f, out_f])
        };
        let b = Tensor::<3>::zeros([m, 1, out_f], device);
        Self {
            weight: Param::from_tensor(w),
            bias: Param::from_tensor(b),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [m, batch, _] = x.dims();
        let [_, _, out_f] = self.weight.val().dims();
        x.matmul(self.weight.val()) + self.bias.val().expand([m, batch, out_f])
    }
}

/// Compact two-layer `(hidden, hidden)` `HardSiLU` MLP with zero-init output head.
#[derive(Module, Debug)]
struct BatchedCompactMlp {
    fc1: BatchedLinear3d,
    fc2: BatchedLinear3d,
    out: BatchedLinear3d,
}

impl BatchedCompactMlp {
    fn new(
        m: usize,
        in_f: usize,
        out_f: usize,
        hidden: usize,
        seed: u64,
        stream_base: u64,
        device: &Device,
    ) -> Self {
        Self {
            fc1: BatchedLinear3d::new(m, in_f, hidden, false, seed, stream_base, device),
            fc2: BatchedLinear3d::new(m, hidden, hidden, false, seed, stream_base + 1, device),
            out: BatchedLinear3d::new(m, hidden, out_f, true, seed, stream_base + 2, device),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = hard_silu(self.fc1.forward(x));
        let h = hard_silu(self.fc2.forward(h));
        self.out.forward(h)
    }
}

/// Per-member learnable ActNorm parameterized by bounded `log_scale in [-3, 3]` and `bias`.
///
/// Guarantees strictly positive scale, exact forward/inverse invertibility, and exact `log_det`
/// for all parameter values (matching `ActNorm1d` in `ortho_affine.rs`).
#[derive(Module, Debug)]
struct BatchedActNorm {
    log_scale: Param<Tensor<3>>, // [M, 1, D]
    bias: Param<Tensor<3>>,      // [M, 1, D]
}

impl BatchedActNorm {
    fn new(m: usize, dim: usize, device: &Device) -> Self {
        Self {
            log_scale: Param::from_tensor(Tensor::<3>::zeros([m, 1, dim], device)),
            bias: Param::from_tensor(Tensor::<3>::zeros([m, 1, dim], device)),
        }
    }

    fn forward(&self, x: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let [m, batch, dim] = x.dims();
        let ls = self.log_scale.val().clamp(-3.0, 3.0);
        let b = self.bias.val();
        let scale = ls.clone().exp().expand([m, batch, dim]);
        let y = x * scale + b.expand([m, batch, dim]);
        let ld = ls.sum_dim(2).reshape([m, 1]).expand([m, batch]);
        (y, ld)
    }

    fn inverse(&self, y: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let [m, batch, dim] = y.dims();
        let ls = self.log_scale.val().clamp(-3.0, 3.0);
        let b = self.bias.val();
        let inv_scale = ls.clone().neg().exp().expand([m, batch, dim]);
        let x = (y - b.expand([m, batch, dim])) * inv_scale;
        let ld = ls.neg().sum_dim(2).reshape([m, 1]).expand([m, batch]);
        (x, ld)
    }
}

/// Independent fixed coordinate permutation per ensemble member `m in 0..M`.
#[derive(Module, Debug)]
struct BatchedRandomPermutation {
    fwd_idx: Tensor<2, Int>, // [M, D]
    inv_idx: Tensor<2, Int>, // [M, D]
}

impl BatchedRandomPermutation {
    fn new(m: usize, dim: usize, seed: u64, layer_idx: u64, device: &Device) -> Self {
        let mut fwd = Vec::with_capacity(m * dim);
        let mut inv = vec![0i32; m * dim];
        for mi in 0..m {
            let perm = deterministic_permutation(seed, layer_idx * 1024 + mi as u64, dim);
            for (pos, &src) in perm.iter().enumerate() {
                fwd.push(src as i32);
                inv[mi * dim + src] = pos as i32;
            }
        }
        let fwd_idx = Tensor::<2, Int>::from_data(TensorData::new(fwd, [m, dim]), device);
        let inv_idx = Tensor::<2, Int>::from_data(TensorData::new(inv, [m, dim]), device);
        Self { fwd_idx, inv_idx }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [m, batch, dim] = x.dims();
        let idx = self
            .fwd_idx
            .clone()
            .unsqueeze_dim::<3>(1)
            .expand([m, batch, dim]);
        x.gather(2, idx)
    }

    fn inverse(&self, y: Tensor<3>) -> Tensor<3> {
        let [m, batch, dim] = y.dims();
        let idx = self
            .inv_idx
            .clone()
            .unsqueeze_dim::<3>(1)
            .expand([m, batch, dim]);
        y.gather(2, idx)
    }
}

/// One batched `DualCoupling` block transforming both halves with `shifted_softplus(arcsinh(s))`.
#[derive(Module, Debug)]
struct BatchedDualCouplingBlock {
    net1: BatchedCompactMlp,
    net2: BatchedCompactMlp,
    d1: usize,
    d2: usize,
}

impl BatchedDualCouplingBlock {
    fn new(
        m: usize,
        dim: usize,
        cond_dim: usize,
        hidden: usize,
        seed: u64,
        layer_idx: u64,
        device: &Device,
    ) -> Self {
        let d1 = dim / 2;
        let d2 = dim - d1;
        Self {
            net1: BatchedCompactMlp::new(
                m,
                d1 + cond_dim,
                2 * d2,
                hidden,
                seed,
                layer_idx * 16,
                device,
            ),
            net2: BatchedCompactMlp::new(
                m,
                d2 + cond_dim,
                2 * d1,
                hidden,
                seed,
                layer_idx * 16 + 8,
                device,
            ),
            d1,
            d2,
        }
    }

    fn forward(&self, x: Tensor<3>, ctx: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let [m, batch, _] = x.dims();
        let x1 = x.clone().slice([0..m, 0..batch, 0..self.d1]);
        let x2 = x.slice([0..m, 0..batch, self.d1..(self.d1 + self.d2)]);

        let p1 = self
            .net1
            .forward(Tensor::cat(vec![x1.clone(), ctx.clone()], 2));
        let s1_raw = p1.clone().slice([0..m, 0..batch, 0..self.d2]);
        let t1 = p1.slice([0..m, 0..batch, self.d2..(2 * self.d2)]);
        let s1 = shifted_softplus_arcsinh_burn(s1_raw);
        let z2 = x2 * s1.clone() + t1;
        let ld1 = s1.log().sum_dim(2).reshape([m, batch]);

        let p2 = self.net2.forward(Tensor::cat(vec![z2.clone(), ctx], 2));
        let s2_raw = p2.clone().slice([0..m, 0..batch, 0..self.d1]);
        let t2 = p2.slice([0..m, 0..batch, self.d1..(2 * self.d1)]);
        let s2 = shifted_softplus_arcsinh_burn(s2_raw);
        let z1 = x1 * s2.clone() + t2;
        let ld2 = s2.log().sum_dim(2).reshape([m, batch]);

        (Tensor::cat(vec![z1, z2], 2), ld1 + ld2)
    }

    fn inverse(&self, z: Tensor<3>, ctx: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let [m, batch, _] = z.dims();
        let z1 = z.clone().slice([0..m, 0..batch, 0..self.d1]);
        let z2 = z.slice([0..m, 0..batch, self.d1..(self.d1 + self.d2)]);

        let p2 = self
            .net2
            .forward(Tensor::cat(vec![z2.clone(), ctx.clone()], 2));
        let s2_raw = p2.clone().slice([0..m, 0..batch, 0..self.d1]);
        let t2 = p2.slice([0..m, 0..batch, self.d1..(2 * self.d1)]);
        let s2 = shifted_softplus_arcsinh_burn(s2_raw);
        let x1 = (z1 - t2) / s2.clone();
        let ld2 = s2.log().neg().sum_dim(2).reshape([m, batch]);

        let p1 = self.net1.forward(Tensor::cat(vec![x1.clone(), ctx], 2));
        let s1_raw = p1.clone().slice([0..m, 0..batch, 0..self.d2]);
        let t1 = p1.slice([0..m, 0..batch, self.d2..(2 * self.d2)]);
        let s1 = shifted_softplus_arcsinh_burn(s1_raw);
        let x2 = (z2 - t1) / s1.clone();
        let ld1 = s1.log().neg().sum_dim(2).reshape([m, batch]);

        (Tensor::cat(vec![x1, x2], 2), ld1 + ld2)
    }
}

/// `M` diverse-permutation compact `DualCoupling` flows fused into a single batched Burn module.
#[derive(Module, Debug)]
pub struct BatchedDualCouplingEnsemble {
    acts: Vec<BatchedActNorm>,
    perms: Vec<BatchedRandomPermutation>,
    couplings: Vec<BatchedDualCouplingBlock>,
    num_members: usize,
    dim: usize,
}

impl BatchedDualCouplingEnsemble {
    /// Initialize `M` independent ensemble flows on `device`.
    pub fn new(cfg: &BatchedDualCouplingConfig, device: &Device) -> Self {
        assert!(cfg.num_members >= 1, "num_members must be >= 1");
        assert!(
            cfg.dim >= 2,
            "BatchedDualCouplingEnsemble requires dim >= 2"
        );
        assert!(cfg.cond_dim >= 1, "cond_dim must be >= 1");
        assert!(cfg.depth >= 1, "depth must be >= 1");

        let mut acts = Vec::with_capacity(cfg.depth);
        let mut perms = Vec::with_capacity(cfg.depth);
        let mut couplings = Vec::with_capacity(cfg.depth);
        for l in 0..cfg.depth {
            acts.push(BatchedActNorm::new(cfg.num_members, cfg.dim, device));
            perms.push(BatchedRandomPermutation::new(
                cfg.num_members,
                cfg.dim,
                cfg.seed,
                l as u64,
                device,
            ));
            couplings.push(BatchedDualCouplingBlock::new(
                cfg.num_members,
                cfg.dim,
                cfg.cond_dim,
                cfg.hidden_dim,
                cfg.seed,
                l as u64,
                device,
            ));
        }
        Self {
            acts,
            perms,
            couplings,
            num_members: cfg.num_members,
            dim: cfg.dim,
        }
    }

    /// Strict artifact capability (`NormalizedPosterior`).
    pub const fn capability() -> ArtifactCapability {
        ArtifactCapability::NormalizedPosterior
    }

    /// Forward transform `z: [M, B, D] -> (eps: [M, B, D], log_det: [M, B])`.
    pub fn forward_members(&self, z: Tensor<3>, ctx: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let [m, batch, _] = z.dims();
        let mut h = z;
        let mut ld = Tensor::<2>::zeros([m, batch], &h.device());
        for ((act, perm), cpl) in self
            .acts
            .iter()
            .zip(self.perms.iter())
            .zip(self.couplings.iter())
        {
            let (h1, ld1) = act.forward(h);
            let h2 = perm.forward(h1);
            let (h3, ld2) = cpl.forward(h2, ctx.clone());
            h = h3;
            ld = ld + ld1 + ld2;
        }
        (h, ld)
    }

    /// Exact inverse transform `eps: [M, B, D] -> (z: [M, B, D], log_det: [M, B])`.
    pub fn inverse_members(&self, eps: Tensor<3>, ctx: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let [m, batch, _] = eps.dims();
        let mut h = eps;
        let mut ld = Tensor::<2>::zeros([m, batch], &h.device());
        for ((act, perm), cpl) in self
            .acts
            .iter()
            .rev()
            .zip(self.perms.iter().rev())
            .zip(self.couplings.iter().rev())
        {
            let (h1, ld2) = cpl.inverse(h, ctx.clone());
            let h2 = perm.inverse(h1);
            let (h3, ld1) = act.inverse(h2);
            h = h3;
            ld = ld + ld1 + ld2;
        }
        (h, ld)
    }

    /// Exact per-member `log_prob`: `z: [M, B, D]`, `ctx: [M, B, d_ctx]` -> `[M, B]`.
    pub fn log_prob_members(&self, z: Tensor<3>, ctx: Tensor<3>) -> Tensor<2> {
        let [m, batch, _] = z.dims();
        let (eps, ld) = self.forward_members(z, ctx);
        let log_2pi = (2.0 * PI).ln();
        let log_base = ((eps.clone() * eps + log_2pi).sum_dim(2) * (-0.5_f32)).reshape([m, batch]);
        log_base + ld
    }

    /// Exact stacked mixture `log_prob` for non-negative finite weights `weights` (`len == M`).
    ///
    /// Automatically normalizes `weights` onto the probability simplex so the returned density
    /// is always strictly normalized.
    pub fn log_prob_stacked(&self, z: Tensor<2>, ctx: Tensor<2>, weights: &[f32]) -> Tensor<1> {
        assert_eq!(
            weights.len(),
            self.num_members,
            "weights length must match M"
        );
        assert!(
            weights.iter().all(|w| w.is_finite() && *w >= 0.0),
            "stacking weights must be finite and non-negative"
        );
        let w_sum: f32 = weights.iter().sum();
        assert!(
            w_sum > 0.0 && w_sum.is_finite(),
            "stacking weights must sum to > 0"
        );
        let [batch, dim] = z.dims();
        let [ctx_batch, cond_dim] = ctx.dims();
        assert_eq!(batch, ctx_batch, "z and ctx batch sizes must match");
        let device = z.device();
        let z_m = z
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, dim]);
        let ctx_m = ctx
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, cond_dim]);
        let lp_m = self.log_prob_members(z_m, ctx_m); // [M, B]
        let log_w: Vec<f32> = weights
            .iter()
            .map(|&w| {
                if w == 0.0 {
                    f32::NEG_INFINITY
                } else {
                    (w / w_sum).ln()
                }
            })
            .collect();
        let log_w_t = Tensor::<1>::from_floats(log_w.as_slice(), &device)
            .reshape([self.num_members, 1])
            .expand([self.num_members, batch]);
        let shifted = lp_m + log_w_t;
        let lmax = shifted.clone().max_dim(0); // [1, B]
        let lse = (shifted - lmax.clone().expand([self.num_members, batch]))
            .exp()
            .sum_dim(0)
            .log()
            + lmax;
        lse.reshape([batch])
    }
}

#[cfg(test)]
mod tests {
    use burn::optim::{AdamWConfig, GradientsParams};

    use super::*;

    #[test]
    fn isotropic_rms_scaler_preserves_darcy_snr_and_guards_outliers() {
        let mut darcy_y = Vec::new();
        for i in 0..200 {
            let s = ((i as f64) * 0.37).sin();
            darcy_y.push(vec![0.008 * s, 0.28 * s, 0.05 * ((i as f64) * 0.71).cos()]);
        }
        let sc = IsotropicRmsScaler::fit_train_only(&darcy_y, 100.0);
        assert!(sc.used_isotropic, "35x sensor ratio must remain isotropic");
        assert!((sc.scale[0] - sc.scale[1]).abs() < 1e-12);
        assert!(sc.max_to_median_std_ratio < 100.0);

        let mut outlier_y = Vec::new();
        for i in 0..200 {
            let s = ((i as f64) * 0.37).sin();
            outlier_y.push(vec![1.0 * s, 1.0 * ((i as f64) * 0.71).cos(), 500.0 * s]);
        }
        let sc_out = IsotropicRmsScaler::fit_train_only(&outlier_y, 100.0);
        assert!(
            !sc_out.used_isotropic,
            "500x ratio must trigger robust per-coord fallback"
        );
        assert!(sc_out.scale[2] > 100.0 * sc_out.scale[0]);
    }

    #[test]
    fn shifted_softplus_arcsinh_is_exact_at_zero_nonzero_grad_and_stable_at_extremes() {
        let dev = Device::default().autodiff();
        let xs = [-100.0_f32, -10.0, -1.0, 0.0, 1.0, 10.0, 100.0];
        let t = Tensor::<1>::from_floats(xs.as_slice(), &dev).require_grad();
        let out = shifted_softplus_arcsinh_burn(t.clone());
        let y: Vec<f32> = out.clone().into_data().try_to_vec().unwrap();
        assert!(
            (y[3] - 1.0).abs() < 1e-5,
            "f(0) must equal 1.0, got {}",
            y[3]
        );
        for &v in &y {
            assert!(v.is_finite() && v >= 1e-5, "invalid scale: {v}");
        }
        for w in y.windows(2) {
            assert!(w[1] > w[0], "must be strictly increasing: {:?}", y);
        }
        let grads = out.sum().backward();
        let g: Vec<f32> = t
            .grad(&grads)
            .expect("grad wrt raw")
            .into_data()
            .try_to_vec()
            .unwrap();
        let expected_g0 = (std::f32::consts::E - 1.0) / std::f32::consts::E;
        assert!(
            (g[3] - expected_g0).abs() < 1e-4,
            "gradient at raw=0 must be {expected_g0}, got {}",
            g[3]
        );
        assert!(g.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn batched_actnorm_bounded_log_scale_is_exact_at_extremes() {
        let dev = Device::default();
        let mut act = BatchedActNorm::new(2, 4, &dev);
        let extreme = Tensor::<1>::from_floats(
            [0.0_f32, -10.0, 10.0, 1.5, -10.0, 0.0, 1.5, 10.0].as_slice(),
            &dev,
        )
        .reshape([2, 1, 4]);
        act.log_scale = Param::from_tensor(extreme);
        let x = Tensor::<1>::from_floats(
            (0..24)
                .map(|i| (i as f32 * 0.37).sin())
                .collect::<Vec<_>>()
                .as_slice(),
            &dev,
        )
        .reshape([2, 3, 4]);
        let (y, ld_fwd) = act.forward(x.clone());
        let (x_rec, ld_inv) = act.inverse(y);
        let err: f32 = (x_rec - x)
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let ld_err: f32 = (ld_fwd + ld_inv)
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(err < 1e-4, "actnorm roundtrip err={err}");
        assert!(ld_err < 1e-5, "actnorm log_det err={ld_err}");
    }

    #[test]
    fn stacking_weights_recover_dominant_member_on_simplex() {
        let val = vec![
            vec![-10.0, -10.0, -10.0, -10.0],
            vec![-1.0, -1.2, -0.8, -1.1],
            vec![-8.0, -8.5, -9.0, -8.2],
        ];
        let w = fit_log_score_stacking_weights_f64(&val, 80);
        assert_eq!(w.len(), 3);
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(w[1] > 0.99, "dominant weight should approach 1.0: {:?}", w);
    }

    #[test]
    fn batched_dual_coupling_ensemble_roundtrip_trains_and_inverts() {
        assert_eq!(
            BatchedDualCouplingEnsemble::capability(),
            ArtifactCapability::NormalizedPosterior
        );
        let dev = Device::default().autodiff();
        let cfg = BatchedDualCouplingConfig {
            num_members: 4,
            dim: 8,
            cond_dim: 6,
            depth: 3,
            hidden_dim: 32,
            seed: 42,
        };
        let mut ens = BatchedDualCouplingEnsemble::new(&cfg, &dev);
        let mut optim = AdamWConfig::new().with_weight_decay(1e-3).init();

        let batch = 8usize;
        let z_vals: Vec<f32> = (0..(cfg.num_members * batch * cfg.dim))
            .map(|i| ((i as f32 + 1.0) * 0.29).sin() * 1.5)
            .collect();
        let c_vals: Vec<f32> = (0..(cfg.num_members * batch * cfg.cond_dim))
            .map(|i| ((i as f32 + 1.0) * 0.53).cos())
            .collect();
        let z = Tensor::<1>::from_floats(z_vals.as_slice(), &dev).reshape([
            cfg.num_members,
            batch,
            cfg.dim,
        ]);
        let ctx = Tensor::<1>::from_floats(c_vals.as_slice(), &dev).reshape([
            cfg.num_members,
            batch,
            cfg.cond_dim,
        ]);

        // Train 5 steps so output heads are non-zero before testing exact invertibility!
        let mut init_nll = 0.0_f32;
        let mut final_nll = 0.0_f32;
        for step in 0..5 {
            let loss = ens.log_prob_members(z.clone(), ctx.clone()).mean().neg();
            let lv = loss.clone().into_data().try_to_vec::<f32>().unwrap()[0];
            if step == 0 {
                init_nll = lv;
            }
            final_nll = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &ens);
            ens = optim.step(2e-3, ens, grads);
        }
        assert!(
            final_nll < init_nll,
            "ensemble NLL should decrease: init={init_nll}, final={final_nll}"
        );
        // P0 regression check: verify zero-initialized coupling scale rows actually moved!
        let d2 = ens.couplings[0].d2;
        let out_w = ens.couplings[0].net1.out.weight.val();
        let [m_w, in_w, _] = out_w.dims();
        let scale_w_max: f32 = out_w
            .slice([0..m_w, 0..in_w, 0..d2])
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(
            scale_w_max > 1e-4,
            "zero-init coupling scale weights stayed frozen at {scale_w_max}"
        );

        let (eps, ld_fwd) = ens.forward_members(z.clone(), ctx.clone());
        let (z_rec, ld_inv) = ens.inverse_members(eps, ctx);
        let inv_err: f32 = (z_rec - z)
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let ld_err: f32 = (ld_fwd + ld_inv)
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let tol = if cfg!(feature = "cuda") { 2e-3 } else { 1e-4 };
        assert!(inv_err < tol, "roundtrip error too large: {inv_err}");
        assert!(ld_err < tol, "log-det inverse error too large: {ld_err}");

        let z2 =
            Tensor::<1>::from_floats(&z_vals[..batch * cfg.dim], &dev).reshape([batch, cfg.dim]);
        let c2 = Tensor::<2>::ones([batch, cfg.cond_dim], &dev);
        let lp = ens.log_prob_stacked(z2.clone(), c2.clone(), &[0.25, 0.25, 0.25, 0.25]);
        let lp_vals: Vec<f32> = lp.into_data().try_to_vec().unwrap();
        assert!(lp_vals.iter().all(|v| v.is_finite()));

        // P2 regression check: exact zero-weight members contribute strictly 0.0 (via -inf in log space)
        let lp_m0_stacked: Vec<f32> = ens
            .log_prob_stacked(z2.clone(), c2.clone(), &[1.0, 0.0, 0.0, 0.0])
            .into_data()
            .try_to_vec()
            .unwrap();
        let lp_all_m = ens.log_prob_members(
            z2.unsqueeze_dim::<3>(0)
                .expand([cfg.num_members, batch, cfg.dim]),
            c2.unsqueeze_dim::<3>(0)
                .expand([cfg.num_members, batch, cfg.cond_dim]),
        );
        let lp_m0_direct: Vec<f32> = lp_all_m
            .slice([0..1, 0..batch])
            .reshape([batch])
            .into_data()
            .try_to_vec()
            .unwrap();
        for (a, b) in lp_m0_stacked.iter().zip(lp_m0_direct.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "zero-weight member leaked: stacked={a}, direct={b}"
            );
        }
    }

    #[test]
    fn scale_shared_context_grad_preserves_forward_and_scales_backward_by_inv_m() {
        let dev = Device::default().autodiff();
        // Includes exact 1-ulp counterexample for M=3 (0x3f800001) and subnormal for M=2
        let vals = [
            f32::from_bits(0x3f80_0001),
            f32::from_bits(0x0047_1111), // odd subnormal f32 (fails x*0.5+x*0.5 bit-identity)
            0.7,
            2.3,
            -0.5,
            1.1,
        ];
        let w =
            Tensor::<1>::from_floats([1.5_f32, -0.8, 2.0, 0.3, 1.1, -1.7], &dev).reshape([2, 3]);

        for m in [1_usize, 2, 3, 4] {
            let x_raw = Tensor::<1>::from_floats(vals.as_slice(), &dev)
                .reshape([2, 3])
                .require_grad();
            let x_scaled = Tensor::<1>::from_floats(vals.as_slice(), &dev)
                .reshape([2, 3])
                .require_grad();

            let y_raw = x_raw.clone();
            let y_scaled = scale_shared_context_grad(x_scaled.clone(), m);

            let f_raw: Vec<f32> = y_raw.clone().into_data().try_to_vec().unwrap();
            let f_scaled: Vec<f32> = y_scaled.clone().into_data().try_to_vec().unwrap();
            for (idx, (&a, &b)) in f_raw.iter().zip(f_scaled.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "forward value at idx={idx} for M={m} must be bit-identical: raw={a:?} ({:#x}), scaled={b:?} ({:#x})",
                    a.to_bits(),
                    b.to_bits()
                );
            }

            let g_raw_map = (y_raw * w.clone()).sum().backward();
            let g_scaled_map = (y_scaled * w.clone()).sum().backward();
            let g_raw: Vec<f32> = x_raw
                .grad(&g_raw_map)
                .unwrap()
                .into_data()
                .try_to_vec()
                .unwrap();
            let g_scaled: Vec<f32> = x_scaled
                .grad(&g_scaled_map)
                .unwrap()
                .into_data()
                .try_to_vec()
                .unwrap();
            let inv_m = 1.0_f32 / (m as f32);
            for (idx, (&a, &b)) in g_raw.iter().zip(g_scaled.iter()).enumerate() {
                assert!(
                    (b - inv_m * a).abs() < 1e-6,
                    "grad[{idx}] for M={m} expected exact 1/{m} scaling: raw={a}, scaled={b}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "m_members must be >= 1")]
    fn scale_shared_context_grad_rejects_zero_members() {
        let dev = Device::default();
        let x = Tensor::<2>::zeros([2, 3], &dev);
        let _ = scale_shared_context_grad(x, 0);
    }
}
