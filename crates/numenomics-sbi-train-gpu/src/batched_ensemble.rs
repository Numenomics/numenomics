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
use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
use numenomics_sbi::prism::artifact_v1::{ArtifactCapability, CouplingVisitSpec, NamedTensorBlob};
use serde::{Deserialize, Serialize};

use crate::conformal_mobius::{
    conformal_mobius_forward_f32, conformal_mobius_forward_f64, conformal_mobius_inverse_f64,
    hard_silu,
};
use crate::low_rank_base::{
    MAX_DIAG_PREC, MIN_DIAG_PREC, batched_small_spd_logdet, low_rank_diag_log_prob_f64,
    low_rank_diag_sample_f64,
};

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

fn default_mobius_ball_norm() -> f32 {
    0.85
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
    /// Attach a member-batched exact $O(D)$ `Spin+(D, 1)` Conformal Möbius bijection after the
    /// coupling stack (default `false` in `Default`; enabled by [`crate::arch_router`]).
    #[serde(default)]
    pub use_conformal_mobius: bool,
    /// Strict open-ball radius cap `0 < mobius_max_ball_norm < 0.99` (default `0.85`).
    #[serde(default = "default_mobius_ball_norm")]
    pub mobius_max_ball_norm: f32,
    /// Low-rank precision factor `r` for the conditional Woodbury Gaussian base (`0` = standard
    /// normal `N(0, I)`, `1 <= r <= dim` = `Lambda(c) = diag(d) + U U^T`).
    #[serde(default)]
    pub low_rank_dim: usize,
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
            use_conformal_mobius: false,
            mobius_max_ball_norm: default_mobius_ball_norm(),
            low_rank_dim: 0,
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

/// Member-batched cancellation-free `Spin+(D, 1)` Conformal Möbius bijection (`[M, B, D]`).
///
/// Zero-initialized output head starts at exact identity (`a(ctx) = 0`, `log|det| = 0`), couples
/// all `D` coordinates globally in $O(D)$ via elementwise dot products (zero TF32 `matmul`), and
/// inverts analytically via `a -> -a`.
#[derive(Module, Debug)]
struct BatchedConformalMobius {
    mlp: BatchedCompactMlp,
    dim: usize,
    max_ball_norm: f32,
}

fn conformal_mobius_forward_burn_3d(u: Tensor<3>, a: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
    let [m, batch, dim] = u.dims();
    let r2 = (u.clone() * u.clone()).sum_dim(2); // [M, B, 1]
    let one_p_r2 = r2.clone() + 1.0;
    let s = one_p_r2.clone().sqrt();
    let x = u / s.clone().expand([m, batch, dim]);
    let x2 = r2 / one_p_r2;

    let a2 = (a.clone() * a.clone()).sum_dim(2); // [M, B, 1]
    let ax = (a.clone() * x.clone()).sum_dim(2); // [M, B, 1]
    let denom = (ax.clone() * 2.0 + 1.0 + a2.clone() * x2.clone()).clamp_min(1e-6);
    let one_m_a2 = (a2.neg() + 1.0).clamp_min(1e-6);

    let c_a = (ax * 2.0 + 1.0 + x2).expand([m, batch, dim]);
    let num = c_a * a + one_m_a2.clone().expand([m, batch, dim]) * x;
    let inv_sqrt = (one_m_a2.clone() * denom.clone()).sqrt().recip();
    let scale = (s * inv_sqrt).expand([m, batch, dim]);
    let v = num * scale;

    let factor = 0.5_f32 * (dim as f32 - 2.0);
    let ld = ((one_m_a2.log() - denom.log()) * factor).reshape([m, batch]);
    (v, ld)
}

impl BatchedConformalMobius {
    #[allow(clippy::too_many_arguments)]
    fn new(
        m: usize,
        dim: usize,
        cond_dim: usize,
        hidden: usize,
        max_ball_norm: f32,
        seed: u64,
        stream_base: u64,
        device: &Device,
    ) -> Self {
        assert!(
            max_ball_norm > 0.0 && max_ball_norm < 0.99,
            "mobius_max_ball_norm must be in (0, 0.99)"
        );
        Self {
            mlp: BatchedCompactMlp::new(m, cond_dim, dim, hidden, seed, stream_base, device),
            dim,
            max_ball_norm,
        }
    }

    fn ball_vector(&self, ctx: Tensor<3>) -> Tensor<3> {
        let [m, batch, _] = ctx.dims();
        let raw = self.mlp.forward(ctx);
        let n2 = (raw.clone() * raw.clone()).sum_dim(2);
        let inv_scale = (n2 + 1.0).sqrt().recip() * self.max_ball_norm;
        raw * inv_scale.expand([m, batch, self.dim])
    }

    fn forward(&self, u: Tensor<3>, ctx: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let a = self.ball_vector(ctx);
        conformal_mobius_forward_burn_3d(u, a)
    }

    fn inverse(&self, v: Tensor<3>, ctx: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let a = self.ball_vector(ctx);
        conformal_mobius_forward_burn_3d(v, a.neg())
    }
}

/// Member-batched conditional Low-Rank + Diagonal precision Gaussian base (`[M, B, D]`).
///
/// Output heads are zero-initialized so the base starts at exact `N(0, I)`.
#[derive(Module, Debug)]
struct BatchedLowRankDiagBase {
    fc1: BatchedLinear3d,
    out_mu: BatchedLinear3d,
    out_log_d: BatchedLinear3d,
    out_u: BatchedLinear3d,
    dim: usize,
    rank: usize,
}

impl BatchedLowRankDiagBase {
    #[allow(clippy::too_many_arguments)]
    fn new(
        m: usize,
        dim: usize,
        cond_dim: usize,
        rank: usize,
        hidden: usize,
        seed: u64,
        stream_base: u64,
        device: &Device,
    ) -> Self {
        assert!(rank >= 1 && rank <= dim, "low_rank_dim must be in 1..=dim");
        let h = hidden.max(8);
        Self {
            fc1: BatchedLinear3d::new(m, cond_dim, h, false, seed, stream_base, device),
            out_mu: BatchedLinear3d::new(m, h, dim, true, seed, stream_base + 1, device),
            out_log_d: BatchedLinear3d::new(m, h, dim, true, seed, stream_base + 2, device),
            out_u: BatchedLinear3d::new(m, h, dim * rank, true, seed, stream_base + 3, device),
            dim,
            rank,
        }
    }

    fn log_prob(&self, eps: Tensor<3>, ctx: Tensor<3>) -> Tensor<2> {
        let [m, batch, d] = eps.dims();
        assert_eq!(d, self.dim, "BatchedLowRankDiagBase dim mismatch");
        let mb = m * batch;
        let dev = eps.device();

        let h = burn::tensor::activation::silu(self.fc1.forward(ctx));
        let mu = self.out_mu.forward(h.clone()).reshape([mb, d]);
        let log_d = self
            .out_log_d
            .forward(h.clone())
            .clamp(MIN_DIAG_PREC.ln() as f32, MAX_DIAG_PREC.ln() as f32);
        let diag_prec = log_d.exp().reshape([mb, d]);
        let u_mat = self.out_u.forward(h).reshape([mb, d, self.rank]);

        let diff = eps.reshape([mb, d]) - mu;
        let quad_d = (diff.clone() * diff.clone() * diag_prec.clone())
            .sum_dim(1)
            .squeeze_dim::<1>(1);
        let ut = u_mat.clone().swap_dims(1, 2); // [mb, r, d]
        let ut_diff = ut
            .clone()
            .matmul(diff.unsqueeze_dim::<3>(2))
            .squeeze_dim::<2>(2);
        let quad_u = (ut_diff.clone() * ut_diff).sum_dim(1).squeeze_dim::<1>(1);

        let inv_d = diag_prec.clone().recip().unsqueeze_dim::<3>(2);
        let d_inv_u = u_mat * inv_d;
        let eye = Tensor::<2>::eye(self.rank, &dev)
            .unsqueeze_dim::<3>(0)
            .expand([mb, self.rank, self.rank]);
        let m_cap = eye + ut.matmul(d_inv_u);

        let log_det_cap = batched_small_spd_logdet(m_cap, self.rank);
        let log_det_d = diag_prec.log().sum_dim(1).squeeze_dim::<1>(1);
        let log_det_lambda = log_det_d + log_det_cap;
        let const_term = (self.dim as f32) * (2.0 * PI).ln();
        ((quad_d + quad_u - log_det_lambda + const_term) * (-0.5_f32)).reshape([m, batch])
    }
}

/// `M` diverse-permutation compact `DualCoupling` flows fused into a single batched Burn module,
/// with optional member-batched `Spin+(D, 1)` Conformal Möbius layer and conditional Low-Rank +
/// Diagonal Woodbury Gaussian base.
#[derive(Module, Debug)]
pub struct BatchedDualCouplingEnsemble {
    acts: Vec<BatchedActNorm>,
    perms: Vec<BatchedRandomPermutation>,
    couplings: Vec<BatchedDualCouplingBlock>,
    mobius: Option<BatchedConformalMobius>,
    low_rank_base: Option<BatchedLowRankDiagBase>,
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
        assert!(
            cfg.low_rank_dim <= cfg.dim,
            "low_rank_dim ({}) must be <= dim ({})",
            cfg.low_rank_dim,
            cfg.dim
        );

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
        let mobius = if cfg.use_conformal_mobius {
            let mob_hidden = (cfg.hidden_dim * 3 / 4).clamp(32, 96);
            Some(BatchedConformalMobius::new(
                cfg.num_members,
                cfg.dim,
                cfg.cond_dim,
                mob_hidden,
                cfg.mobius_max_ball_norm,
                cfg.seed,
                (cfg.depth as u64) * 32 + 1000,
                device,
            ))
        } else {
            None
        };
        let low_rank_base = if cfg.low_rank_dim > 0 {
            let base_hidden = (cfg.hidden_dim / 2).clamp(32, 64);
            Some(BatchedLowRankDiagBase::new(
                cfg.num_members,
                cfg.dim,
                cfg.cond_dim,
                cfg.low_rank_dim,
                base_hidden,
                cfg.seed,
                (cfg.depth as u64) * 32 + 2000,
                device,
            ))
        } else {
            None
        };
        Self {
            acts,
            perms,
            couplings,
            mobius,
            low_rank_base,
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
        if let Some(mob) = &self.mobius {
            let (hm, ldm) = mob.forward(h, ctx);
            h = hm;
            ld = ld + ldm;
        }
        (h, ld)
    }

    /// Exact inverse transform `eps: [M, B, D] -> (z: [M, B, D], log_det: [M, B])`.
    pub fn inverse_members(&self, eps: Tensor<3>, ctx: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let [m, batch, _] = eps.dims();
        let mut h = eps;
        let mut ld = Tensor::<2>::zeros([m, batch], &h.device());
        if let Some(mob) = &self.mobius {
            let (hm, ldm) = mob.inverse(h, ctx.clone());
            h = hm;
            ld = ld + ldm;
        }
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
        let (eps, ld) = self.forward_members(z, ctx.clone());
        let log_base = match &self.low_rank_base {
            Some(base) => base.log_prob(eps, ctx),
            None => {
                let log_2pi = (2.0 * PI).ln();
                ((eps.clone() * eps + log_2pi).sum_dim(2) * (-0.5_f32)).reshape([m, batch])
            }
        };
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

    /// Extract exact Burn autodiff gradient of `acts[0].bias` (`[M * D]`) from `grads`
    /// for training-time parameter VJP parity verification (`GradParityReceipt`).
    #[must_use]
    pub fn first_actnorm_bias_grad_f64(&self, grads: &burn::tensor::Gradients) -> Option<Vec<f64>> {
        let g = self.acts.first()?.bias.grad(grads)?;
        let vals: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(vals.into_iter().map(f64::from).collect())
    }

    /// Extract exact Burn autodiff gradient of `mobius.mlp.out.bias` (`[M * D]`) when enabled.
    #[must_use]
    pub fn mobius_out_bias_grad_f64(&self, grads: &burn::tensor::Gradients) -> Option<Vec<f64>> {
        let g = self.mobius.as_ref()?.mlp.out.bias.grad(grads)?;
        let vals: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(vals.into_iter().map(f64::from).collect())
    }

    /// Extract exact Burn autodiff gradient of `low_rank_base.out_mu.bias` (`[M * D]`) when enabled.
    #[must_use]
    pub fn low_rank_mu_bias_grad_f64(&self, grads: &burn::tensor::Gradients) -> Option<Vec<f64>> {
        let g = self.low_rank_base.as_ref()?.out_mu.bias.grad(grads)?;
        let vals: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(vals.into_iter().map(f64::from).collect())
    }

    /// Export backend-free CPU `f64` snapshot of all `M` ensemble members with simplex weights.
    #[must_use]
    pub fn to_cpu_snapshot(&self, stack_weights: Vec<f64>) -> CpuDualCouplingEnsembleSnapshot {
        assert_eq!(
            stack_weights.len(),
            self.num_members,
            "stack_weights length must match num_members"
        );
        let depth = self.acts.len();
        let m = self.num_members;
        let d = self.dim;

        // Pre-extract per-layer batched tensors onto host once
        struct LayerHost {
            ls: Vec<f64>,
            bias: Vec<f64>,
            fwd_idx: Vec<usize>,
            inv_idx: Vec<usize>,
            d1: usize,
            d2: usize,
            net1_fc1: (usize, usize, Vec<f64>, Vec<f64>),
            net1_fc2: (usize, usize, Vec<f64>, Vec<f64>),
            net1_out: (usize, usize, Vec<f64>, Vec<f64>),
            net2_fc1: (usize, usize, Vec<f64>, Vec<f64>),
            net2_fc2: (usize, usize, Vec<f64>, Vec<f64>),
            net2_out: (usize, usize, Vec<f64>, Vec<f64>),
        }

        fn extract_lin3(lin: &BatchedLinear3d) -> (usize, usize, Vec<f64>, Vec<f64>) {
            let [_, in_f, out_f] = lin.weight.val().dims();
            let w: Vec<f32> = lin.weight.val().into_data().try_to_vec().unwrap();
            let b: Vec<f32> = lin.bias.val().into_data().try_to_vec().unwrap();
            (
                in_f,
                out_f,
                w.into_iter().map(f64::from).collect(),
                b.into_iter().map(f64::from).collect(),
            )
        }

        let mut layers_host = Vec::with_capacity(depth);
        for l in 0..depth {
            let ls_f32: Vec<f32> = self.acts[l]
                .log_scale
                .val()
                .clamp(-3.0, 3.0)
                .into_data()
                .try_to_vec()
                .unwrap();
            let b_f32: Vec<f32> = self.acts[l].bias.val().into_data().try_to_vec().unwrap();
            let fwd_i64: Vec<i64> = self.perms[l]
                .fwd_idx
                .clone()
                .into_data()
                .convert::<i64>()
                .try_to_vec()
                .unwrap();
            let inv_i64: Vec<i64> = self.perms[l]
                .inv_idx
                .clone()
                .into_data()
                .convert::<i64>()
                .try_to_vec()
                .unwrap();
            let cpl = &self.couplings[l];
            layers_host.push(LayerHost {
                ls: ls_f32.into_iter().map(f64::from).collect(),
                bias: b_f32.into_iter().map(f64::from).collect(),
                fwd_idx: fwd_i64.into_iter().map(|v| v as usize).collect(),
                inv_idx: inv_i64.into_iter().map(|v| v as usize).collect(),
                d1: cpl.d1,
                d2: cpl.d2,
                net1_fc1: extract_lin3(&cpl.net1.fc1),
                net1_fc2: extract_lin3(&cpl.net1.fc2),
                net1_out: extract_lin3(&cpl.net1.out),
                net2_fc1: extract_lin3(&cpl.net2.fc1),
                net2_fc2: extract_lin3(&cpl.net2.fc2),
                net2_out: extract_lin3(&cpl.net2.out),
            });
        }

        let slice_lin = |src: &(usize, usize, Vec<f64>, Vec<f64>), mi: usize| -> CpuLinearMember {
            let (in_f, out_f, w_all, b_all) = src;
            let w_sz = in_f * out_f;
            CpuLinearMember {
                in_dim: *in_f,
                out_dim: *out_f,
                weight: w_all[mi * w_sz..(mi + 1) * w_sz].to_vec(),
                bias: b_all[mi * out_f..(mi + 1) * out_f].to_vec(),
            }
        };

        let mob_host = self.mobius.as_ref().map(|mob| {
            (
                extract_lin3(&mob.mlp.fc1),
                extract_lin3(&mob.mlp.fc2),
                extract_lin3(&mob.mlp.out),
                f64::from(mob.max_ball_norm),
            )
        });
        let base_host = self.low_rank_base.as_ref().map(|b| {
            (
                extract_lin3(&b.fc1),
                extract_lin3(&b.out_mu),
                extract_lin3(&b.out_log_d),
                extract_lin3(&b.out_u),
                b.dim,
                b.rank,
            )
        });

        let cond_dim = layers_host[0].net1_fc1.0 - layers_host[0].d1;
        let mut members = Vec::with_capacity(m);
        for mi in 0..m {
            let mut blocks = Vec::with_capacity(depth);
            for lh in &layers_host {
                blocks.push(CpuDualCouplingBlockMember {
                    act_log_scale: lh.ls[mi * d..(mi + 1) * d].to_vec(),
                    act_bias: lh.bias[mi * d..(mi + 1) * d].to_vec(),
                    perm_fwd: lh.fwd_idx[mi * d..(mi + 1) * d].to_vec(),
                    perm_inv: lh.inv_idx[mi * d..(mi + 1) * d].to_vec(),
                    d1: lh.d1,
                    d2: lh.d2,
                    net1: CpuCompactMlpMember {
                        fc1: slice_lin(&lh.net1_fc1, mi),
                        fc2: slice_lin(&lh.net1_fc2, mi),
                        out: slice_lin(&lh.net1_out, mi),
                    },
                    net2: CpuCompactMlpMember {
                        fc1: slice_lin(&lh.net2_fc1, mi),
                        fc2: slice_lin(&lh.net2_fc2, mi),
                        out: slice_lin(&lh.net2_out, mi),
                    },
                });
            }
            let mobius = mob_host
                .as_ref()
                .map(|(fc1, fc2, out, max_r)| CpuMobiusMember {
                    mlp: CpuCompactMlpMember {
                        fc1: slice_lin(fc1, mi),
                        fc2: slice_lin(fc2, mi),
                        out: slice_lin(out, mi),
                    },
                    max_ball_norm: *max_r,
                });
            let low_rank_base = base_host
                .as_ref()
                .map(|(fc1, mu, log_d, u, dim_b, rank_b)| CpuLowRankBaseMember {
                    fc1: slice_lin(fc1, mi),
                    out_mu: slice_lin(mu, mi),
                    out_log_d: slice_lin(log_d, mi),
                    out_u: slice_lin(u, mi),
                    dim: *dim_b,
                    rank: *rank_b,
                });
            members.push(CpuDualCouplingMemberSnapshot {
                blocks,
                mobius,
                low_rank_base,
            });
        }

        CpuDualCouplingEnsembleSnapshot {
            dim: d,
            cond_dim,
            stack_weights,
            members,
        }
    }
}

/// Plain backend-free linear layer snapshot (`y = x W + b`, row-major `[in_dim, out_dim]`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuLinearMember {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
}

impl CpuLinearMember {
    fn forward_f64(&self, x: &[f64]) -> Vec<f64> {
        let mut out = self.bias.clone();
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for (o, &w) in row.iter().enumerate() {
                out[o] += xi * w;
            }
        }
        out
    }

    fn forward_f32(&self, x: &[f32]) -> Vec<f32> {
        let mut out: Vec<f32> = self.bias.iter().map(|&v| v as f32).collect();
        for (i, &xi) in x.iter().enumerate() {
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for (o, &w) in row.iter().enumerate() {
                out[o] += xi * (w as f32);
            }
        }
        out
    }
}

/// Plain backend-free two-layer `HardSiLU` MLP snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuCompactMlpMember {
    pub fc1: CpuLinearMember,
    pub fc2: CpuLinearMember,
    pub out: CpuLinearMember,
}

#[inline]
fn hard_silu_f64(x: f64) -> f64 {
    x * (x + 3.0).clamp(0.0, 6.0) / 6.0
}

#[inline]
fn hard_silu_f32(x: f32) -> f32 {
    x * (x + 3.0).clamp(0.0, 6.0) / 6.0
}

#[inline]
fn shifted_softplus_arcsinh_f64(raw: f64) -> f64 {
    let x = raw.clamp(-1.0e18, 1.0e18);
    let z = x.asinh() + f64::from(SHIFTED_SP_OFFSET);
    let sp = if z > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    };
    sp.max(1e-5)
}

#[inline]
fn shifted_softplus_arcsinh_f32(raw: f32) -> f32 {
    let x = raw.clamp(-1.0e18, 1.0e18);
    let z = x.asinh() + SHIFTED_SP_OFFSET;
    let sp = if z > 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    };
    sp.max(1e-5)
}

impl CpuCompactMlpMember {
    fn forward_f64(&self, x: &[f64]) -> Vec<f64> {
        let h1: Vec<f64> = self
            .fc1
            .forward_f64(x)
            .into_iter()
            .map(hard_silu_f64)
            .collect();
        let h2: Vec<f64> = self
            .fc2
            .forward_f64(&h1)
            .into_iter()
            .map(hard_silu_f64)
            .collect();
        self.out.forward_f64(&h2)
    }

    fn forward_f32(&self, x: &[f32]) -> Vec<f32> {
        let h1: Vec<f32> = self
            .fc1
            .forward_f32(x)
            .into_iter()
            .map(hard_silu_f32)
            .collect();
        let h2: Vec<f32> = self
            .fc2
            .forward_f32(&h1)
            .into_iter()
            .map(hard_silu_f32)
            .collect();
        self.out.forward_f32(&h2)
    }
}

/// Plain backend-free ActNorm + Permutation + `DualCoupling` block snapshot for one member.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuDualCouplingBlockMember {
    pub act_log_scale: Vec<f64>,
    pub act_bias: Vec<f64>,
    pub perm_fwd: Vec<usize>,
    pub perm_inv: Vec<usize>,
    pub d1: usize,
    pub d2: usize,
    pub net1: CpuCompactMlpMember,
    pub net2: CpuCompactMlpMember,
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Plain backend-free `Spin+(D, 1)` Conformal Möbius snapshot for one ensemble member.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuMobiusMember {
    pub mlp: CpuCompactMlpMember,
    pub max_ball_norm: f64,
}

impl CpuMobiusMember {
    fn ball_vector_f64(&self, cond: &[f64]) -> Vec<f64> {
        let raw = self.mlp.forward_f64(cond);
        let n2: f64 = raw.iter().map(|&v| v * v).sum();
        let scale = self.max_ball_norm / (1.0 + n2).sqrt();
        raw.into_iter().map(|v| v * scale).collect()
    }

    fn ball_vector_f32(&self, cond: &[f32]) -> Vec<f32> {
        let raw = self.mlp.forward_f32(cond);
        let n2: f32 = raw.iter().map(|&v| v * v).sum();
        let scale = (self.max_ball_norm as f32) / (1.0_f32 + n2).sqrt();
        raw.into_iter().map(|v| v * scale).collect()
    }

    fn forward_f64(&self, u: &[f64], cond: &[f64]) -> (Vec<f64>, f64) {
        let a = self.ball_vector_f64(cond);
        conformal_mobius_forward_f64(u, &a)
    }

    fn forward_f32(&self, u: &[f32], cond: &[f32]) -> (Vec<f32>, f32) {
        let a = self.ball_vector_f32(cond);
        conformal_mobius_forward_f32(u, &a)
    }

    fn inverse_f64(&self, v: &[f64], cond: &[f64]) -> (Vec<f64>, f64) {
        let a = self.ball_vector_f64(cond);
        conformal_mobius_inverse_f64(v, &a)
    }
}

/// Plain backend-free conditional Low-Rank + Diagonal precision Gaussian base snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuLowRankBaseMember {
    pub fc1: CpuLinearMember,
    pub out_mu: CpuLinearMember,
    pub out_log_d: CpuLinearMember,
    pub out_u: CpuLinearMember,
    pub dim: usize,
    pub rank: usize,
}

impl CpuLowRankBaseMember {
    fn predict_f64(&self, cond: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let h: Vec<f64> = self
            .fc1
            .forward_f64(cond)
            .into_iter()
            .map(silu_f64)
            .collect();
        let mu = self.out_mu.forward_f64(&h);
        let lo = MIN_DIAG_PREC.ln();
        let hi = MAX_DIAG_PREC.ln();
        let diag_prec: Vec<f64> = self
            .out_log_d
            .forward_f64(&h)
            .into_iter()
            .map(|v| v.clamp(lo, hi).exp())
            .collect();
        let u_mat = self.out_u.forward_f64(&h);
        (mu, diag_prec, u_mat)
    }

    fn log_prob_f64(&self, eps: &[f64], cond: &[f64]) -> f64 {
        let (mu, diag_prec, u_mat) = self.predict_f64(cond);
        low_rank_diag_log_prob_f64(eps, &mu, &diag_prec, &u_mat, self.rank)
            .unwrap_or(f64::NEG_INFINITY)
    }

    fn log_prob_cpu_f32(&self, eps: &[f32], cond: &[f32]) -> f64 {
        let h: Vec<f32> = self
            .fc1
            .forward_f32(cond)
            .into_iter()
            .map(silu_f32)
            .collect();
        let mu: Vec<f64> = self
            .out_mu
            .forward_f32(&h)
            .into_iter()
            .map(f64::from)
            .collect();
        let lo = MIN_DIAG_PREC.ln() as f32;
        let hi = MAX_DIAG_PREC.ln() as f32;
        let diag_prec: Vec<f64> = self
            .out_log_d
            .forward_f32(&h)
            .into_iter()
            .map(|v| f64::from(v.clamp(lo, hi).exp()))
            .collect();
        let u_mat: Vec<f64> = self
            .out_u
            .forward_f32(&h)
            .into_iter()
            .map(f64::from)
            .collect();
        let eps64: Vec<f64> = eps.iter().map(|&v| f64::from(v)).collect();
        low_rank_diag_log_prob_f64(&eps64, &mu, &diag_prec, &u_mat, self.rank)
            .unwrap_or(f64::NEG_INFINITY)
    }

    fn sample_f64(&self, cond: &[f64], rng: &mut Substream) -> Vec<f64> {
        let (mu, diag_prec, u_mat) = self.predict_f64(cond);
        let xi: Vec<f64> = (0..self.dim).map(|_| rng.normal_f64()).collect();
        let eta: Vec<f64> = (0..self.rank).map(|_| rng.normal_f64()).collect();
        low_rank_diag_sample_f64(&mu, &diag_prec, &u_mat, self.rank, &xi, &eta)
            .expect("Woodbury sample from valid LowRankDiagGaussianBase failed")
    }
}

/// One member flow inside [`CpuDualCouplingEnsembleSnapshot`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuDualCouplingMemberSnapshot {
    pub blocks: Vec<CpuDualCouplingBlockMember>,
    #[serde(default)]
    pub mobius: Option<CpuMobiusMember>,
    #[serde(default)]
    pub low_rank_base: Option<CpuLowRankBaseMember>,
}

impl CpuDualCouplingMemberSnapshot {
    fn log_prob_z_f64(&self, z: &[f64], cond: &[f64]) -> f64 {
        let d = z.len();
        let mut h = z.to_vec();
        let mut ld = 0.0_f64;
        for blk in &self.blocks {
            // ActNorm
            for j in 0..d {
                let ls = blk.act_log_scale[j].clamp(-3.0, 3.0);
                h[j] = h[j] * ls.exp() + blk.act_bias[j];
                ld += ls;
            }
            // Permutation
            let p: Vec<f64> = blk.perm_fwd.iter().map(|&idx| h[idx]).collect();
            let x1 = &p[..blk.d1];
            let x2 = &p[blk.d1..];

            let mut in1 = Vec::with_capacity(blk.d1 + cond.len());
            in1.extend_from_slice(x1);
            in1.extend_from_slice(cond);
            let p1 = blk.net1.forward_f64(&in1);
            let mut z2 = vec![0.0_f64; blk.d2];
            for j in 0..blk.d2 {
                let s = shifted_softplus_arcsinh_f64(p1[j]);
                z2[j] = x2[j] * s + p1[blk.d2 + j];
                ld += s.ln();
            }

            let mut in2 = Vec::with_capacity(blk.d2 + cond.len());
            in2.extend_from_slice(&z2);
            in2.extend_from_slice(cond);
            let p2 = blk.net2.forward_f64(&in2);
            let mut z1 = vec![0.0_f64; blk.d1];
            for j in 0..blk.d1 {
                let s = shifted_softplus_arcsinh_f64(p2[j]);
                z1[j] = x1[j] * s + p2[blk.d1 + j];
                ld += s.ln();
            }

            h.clear();
            h.extend_from_slice(&z1);
            h.extend_from_slice(&z2);
        }
        if let Some(mob) = &self.mobius {
            let (hm, ldm) = mob.forward_f64(&h, cond);
            h = hm;
            ld += ldm;
        }
        let log_base = match &self.low_rank_base {
            Some(base) => base.log_prob_f64(&h, cond),
            None => {
                let quad: f64 = h.iter().map(|&v| v * v).sum();
                -0.5 * quad - (d as f64) * HALF_LN_2PI
            }
        };
        log_base + ld
    }

    fn log_prob_z_cpu_f32(&self, z: &[f32], cond: &[f32]) -> f64 {
        let d = z.len();
        let mut h = z.to_vec();
        let mut ld = 0.0_f32;
        for blk in &self.blocks {
            for j in 0..d {
                let ls = (blk.act_log_scale[j] as f32).clamp(-3.0, 3.0);
                h[j] = h[j] * ls.exp() + (blk.act_bias[j] as f32);
                ld += ls;
            }
            let p: Vec<f32> = blk.perm_fwd.iter().map(|&idx| h[idx]).collect();
            let x1 = &p[..blk.d1];
            let x2 = &p[blk.d1..];

            let mut in1 = Vec::with_capacity(blk.d1 + cond.len());
            in1.extend_from_slice(x1);
            in1.extend_from_slice(cond);
            let p1 = blk.net1.forward_f32(&in1);
            let mut z2 = vec![0.0_f32; blk.d2];
            for j in 0..blk.d2 {
                let s = shifted_softplus_arcsinh_f32(p1[j]);
                z2[j] = x2[j] * s + p1[blk.d2 + j];
                ld += s.ln();
            }

            let mut in2 = Vec::with_capacity(blk.d2 + cond.len());
            in2.extend_from_slice(&z2);
            in2.extend_from_slice(cond);
            let p2 = blk.net2.forward_f32(&in2);
            let mut z1 = vec![0.0_f32; blk.d1];
            for j in 0..blk.d1 {
                let s = shifted_softplus_arcsinh_f32(p2[j]);
                z1[j] = x1[j] * s + p2[blk.d1 + j];
                ld += s.ln();
            }

            h.clear();
            h.extend_from_slice(&z1);
            h.extend_from_slice(&z2);
        }
        if let Some(mob) = &self.mobius {
            let (hm, ldm) = mob.forward_f32(&h, cond);
            h = hm;
            ld += ldm;
        }
        let log_base = match &self.low_rank_base {
            Some(base) => base.log_prob_cpu_f32(&h, cond),
            None => {
                let quad: f32 = h.iter().map(|&v| v * v).sum();
                f64::from(-0.5 * quad - (d as f32) * (HALF_LN_2PI as f32))
            }
        };
        log_base + f64::from(ld)
    }

    fn sample_z_f64(&self, cond: &[f64], dim: usize, rng: &mut Substream) -> Vec<f64> {
        let mut h: Vec<f64> = match &self.low_rank_base {
            Some(base) => base.sample_f64(cond, rng),
            None => (0..dim).map(|_| rng.normal_f64()).collect(),
        };
        if let Some(mob) = &self.mobius {
            let (hm, _) = mob.inverse_f64(&h, cond);
            h = hm;
        }
        for blk in self.blocks.iter().rev() {
            let z1 = &h[..blk.d1];
            let z2 = &h[blk.d1..];

            let mut in2 = Vec::with_capacity(blk.d2 + cond.len());
            in2.extend_from_slice(z2);
            in2.extend_from_slice(cond);
            let p2 = blk.net2.forward_f64(&in2);
            let mut x1 = vec![0.0_f64; blk.d1];
            for j in 0..blk.d1 {
                let s = shifted_softplus_arcsinh_f64(p2[j]);
                x1[j] = (z1[j] - p2[blk.d1 + j]) / s;
            }

            let mut in1 = Vec::with_capacity(blk.d1 + cond.len());
            in1.extend_from_slice(&x1);
            in1.extend_from_slice(cond);
            let p1 = blk.net1.forward_f64(&in1);
            let mut x2 = vec![0.0_f64; blk.d2];
            for j in 0..blk.d2 {
                let s = shifted_softplus_arcsinh_f64(p1[j]);
                x2[j] = (z2[j] - p1[blk.d2 + j]) / s;
            }

            let mut p = Vec::with_capacity(dim);
            p.extend_from_slice(&x1);
            p.extend_from_slice(&x2);
            let mut unperm: Vec<f64> = blk.perm_inv.iter().map(|&idx| p[idx]).collect();
            for j in 0..dim {
                let ls = blk.act_log_scale[j].clamp(-3.0, 3.0);
                unperm[j] = (unperm[j] - blk.act_bias[j]) * (-ls).exp();
            }
            h = unperm;
        }
        h
    }
}

/// Complete backend-free CPU `f64` snapshot of a stacked `M`-member [`BatchedDualCouplingEnsemble`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuDualCouplingEnsembleSnapshot {
    pub dim: usize,
    pub cond_dim: usize,
    pub stack_weights: Vec<f64>,
    pub members: Vec<CpuDualCouplingMemberSnapshot>,
}

impl CpuDualCouplingEnsembleSnapshot {
    /// Exact pure-Rust CPU `f64` stacked mixture `log q(z | cond)`.
    #[must_use]
    pub fn log_prob_z_f64(&self, z: &[f64], cond: &[f64]) -> f64 {
        let w_sum: f64 = self.stack_weights.iter().sum();
        let terms: Vec<f64> = self
            .members
            .iter()
            .zip(self.stack_weights.iter())
            .map(|(mem, &w)| {
                if w == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    (w / w_sum).ln() + mem.log_prob_z_f64(z, cond)
                }
            })
            .collect();
        log_sum_exp(&terms)
    }

    /// Intrinsic CPU `f32` stacked mixture `log q(z | cond)` for `ParityEvidence` calibration.
    #[must_use]
    pub fn log_prob_z_cpu_f32(&self, z: &[f32], cond: &[f32]) -> f64 {
        let w_sum: f32 = self.stack_weights.iter().map(|&w| w as f32).sum();
        let terms: Vec<f32> = self
            .members
            .iter()
            .zip(self.stack_weights.iter())
            .map(|(mem, &w)| {
                let wf = w as f32;
                if wf == 0.0 {
                    f32::NEG_INFINITY
                } else {
                    (wf / w_sum).ln() + (mem.log_prob_z_cpu_f32(z, cond) as f32)
                }
            })
            .collect();
        let m = terms.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !m.is_finite() {
            return f64::from(m);
        }
        let s: f32 = terms.iter().map(|&v| (v - m).exp()).sum();
        f64::from(m + s.ln())
    }

    /// Exact pure-Rust CPU `f64` draw from the stacked `M`-member ensemble.
    #[must_use]
    pub fn sample_z_f64(&self, cond: &[f64], rng: &mut Substream) -> Vec<f64> {
        let w_sum: f64 = self.stack_weights.iter().sum();
        let u = rng.uniform_f64() * w_sum;
        let mut cdf = 0.0_f64;
        let mut chosen = self.members.len() - 1;
        for (mi, &w) in self.stack_weights.iter().enumerate() {
            cdf += w;
            if u <= cdf {
                chosen = mi;
                break;
            }
        }
        self.members[chosen].sample_z_f64(cond, self.dim, rng)
    }

    /// Build `SbiDagFlowRef`-compliant bipartite coupling visits covering all `dim` coordinates.
    #[must_use]
    pub fn coupling_visits(&self) -> Vec<CouplingVisitSpec> {
        let d1 = self.dim / 2;
        let mut mask_b = vec![false; self.dim];
        for m in &mut mask_b[d1..] {
            *m = true;
        }
        let mut mask_a = vec![false; self.dim];
        for m in &mut mask_a[..d1] {
            *m = true;
        }
        let make_visit = |mask: Vec<bool>| {
            let mut edges = Vec::new();
            for (src, &st) in mask.iter().enumerate() {
                if !st {
                    for (dst, &dt) in mask.iter().enumerate() {
                        if dt {
                            edges.push((src, dst));
                        }
                    }
                }
            }
            CouplingVisitSpec { mask, edges }
        };
        let depth = self.members.first().map_or(1, |m| m.blocks.len());
        let mut visits = Vec::with_capacity(depth * 2);
        for _ in 0..depth {
            visits.push(make_visit(mask_b.clone()));
            visits.push(make_visit(mask_a.clone()));
        }
        visits
    }

    /// Serialize all ensemble weights into backend-agnostic `f64` [`NamedTensorBlob`]s for `.numsbi/v1`.
    #[must_use]
    pub fn to_named_tensor_blobs(&self) -> Vec<NamedTensorBlob> {
        let mut blobs = Vec::new();
        blobs.push(NamedTensorBlob {
            name: "ensemble.stack_weights".to_owned(),
            shape: vec![self.stack_weights.len()],
            data: self.stack_weights.clone(),
        });
        for (mi, mem) in self.members.iter().enumerate() {
            for (bi, blk) in mem.blocks.iter().enumerate() {
                blobs.push(NamedTensorBlob {
                    name: format!("m{mi}.b{bi}.act.log_scale"),
                    shape: vec![self.dim],
                    data: blk.act_log_scale.clone(),
                });
                blobs.push(NamedTensorBlob {
                    name: format!("m{mi}.b{bi}.act.bias"),
                    shape: vec![self.dim],
                    data: blk.act_bias.clone(),
                });
                blobs.push(NamedTensorBlob {
                    name: format!("m{mi}.b{bi}.perm_fwd"),
                    shape: vec![self.dim],
                    data: blk.perm_fwd.iter().map(|&v| v as f64).collect(),
                });
                for (nt, net) in [("net1", &blk.net1), ("net2", &blk.net2)] {
                    for (lt, lin) in [("fc1", &net.fc1), ("fc2", &net.fc2), ("out", &net.out)] {
                        blobs.push(NamedTensorBlob {
                            name: format!("m{mi}.b{bi}.{nt}.{lt}.weight"),
                            shape: vec![lin.in_dim, lin.out_dim],
                            data: lin.weight.clone(),
                        });
                        blobs.push(NamedTensorBlob {
                            name: format!("m{mi}.b{bi}.{nt}.{lt}.bias"),
                            shape: vec![lin.out_dim],
                            data: lin.bias.clone(),
                        });
                    }
                }
            }
            if let Some(mob) = &mem.mobius {
                for (lt, lin) in [
                    ("fc1", &mob.mlp.fc1),
                    ("fc2", &mob.mlp.fc2),
                    ("out", &mob.mlp.out),
                ] {
                    blobs.push(NamedTensorBlob {
                        name: format!("m{mi}.mobius.{lt}.weight"),
                        shape: vec![lin.in_dim, lin.out_dim],
                        data: lin.weight.clone(),
                    });
                    blobs.push(NamedTensorBlob {
                        name: format!("m{mi}.mobius.{lt}.bias"),
                        shape: vec![lin.out_dim],
                        data: lin.bias.clone(),
                    });
                }
            }
            if let Some(base) = &mem.low_rank_base {
                for (lt, lin) in [
                    ("fc1", &base.fc1),
                    ("out_mu", &base.out_mu),
                    ("out_log_d", &base.out_log_d),
                    ("out_u", &base.out_u),
                ] {
                    blobs.push(NamedTensorBlob {
                        name: format!("m{mi}.low_rank_base.{lt}.weight"),
                        shape: vec![lin.in_dim, lin.out_dim],
                        data: lin.weight.clone(),
                    });
                    blobs.push(NamedTensorBlob {
                        name: format!("m{mi}.low_rank_base.{lt}.bias"),
                        shape: vec![lin.out_dim],
                        data: lin.bias.clone(),
                    });
                }
            }
        }
        blobs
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
            ..Default::default()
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

    #[test]
    fn batched_dual_coupling_with_mobius_and_low_rank_base_trains_inverts_and_matches_cpu_f64() {
        let dev = Device::default().autodiff();
        let cfg = BatchedDualCouplingConfig {
            num_members: 2,
            dim: 8,
            cond_dim: 6,
            depth: 2,
            hidden_dim: 24,
            seed: 2027_0102,
            use_conformal_mobius: true,
            mobius_max_ball_norm: 0.85,
            low_rank_dim: 2,
        };
        let mut ens = BatchedDualCouplingEnsemble::new(&cfg, &dev);
        let mut optim = AdamWConfig::new()
            .with_weight_decay(1e-3)
            .with_cautious_weight_decay(true)
            .init();

        let batch = 16;
        let z_vals: Vec<f32> = (0..(batch * cfg.dim))
            .map(|i| ((i as f32 + 1.0) * 0.37).sin())
            .collect();
        let c_vals: Vec<f32> = (0..(batch * cfg.cond_dim))
            .map(|i| ((i as f32 + 2.0) * 0.53).cos())
            .collect();
        let z_m = Tensor::<1>::from_floats(z_vals.as_slice(), &dev)
            .reshape([1, batch, cfg.dim])
            .expand([cfg.num_members, batch, cfg.dim]);
        let c_m = Tensor::<1>::from_floats(c_vals.as_slice(), &dev)
            .reshape([1, batch, cfg.cond_dim])
            .expand([cfg.num_members, batch, cfg.cond_dim]);

        let loss0: f32 = ens
            .log_prob_members(z_m.clone(), c_m.clone())
            .mean_dim(1)
            .sum()
            .neg()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        for _ in 0..8 {
            let loss = ens
                .log_prob_members(z_m.clone(), c_m.clone())
                .mean_dim(1)
                .sum()
                .neg();
            let grads = GradientsParams::from_grads(loss.backward(), &ens);
            ens = optim.step(2e-3, ens, grads);
        }
        let loss1: f32 = ens
            .log_prob_members(z_m.clone(), c_m.clone())
            .mean_dim(1)
            .sum()
            .neg()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(
            loss1 < loss0,
            "expected NLL decrease with Mobius+LowRankBase: {loss0} -> {loss1}"
        );

        // Exact forward/inverse roundtrip including ConformalMobius
        let (eps, ld_f) = ens.forward_members(z_m.clone(), c_m.clone());
        let (z_rec, ld_i) = ens.inverse_members(eps, c_m.clone());
        let z_orig: Vec<f32> = z_m.into_data().try_to_vec().unwrap();
        let z_rt: Vec<f32> = z_rec.into_data().try_to_vec().unwrap();
        let ld_sum: Vec<f32> = (ld_f + ld_i).into_data().try_to_vec().unwrap();
        let max_rt = z_orig
            .iter()
            .zip(z_rt.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_ld = ld_sum.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(max_rt < 5e-4, "roundtrip err too large: {max_rt}");
        assert!(max_ld < 5e-4, "log_det roundtrip err too large: {max_ld}");

        // Burn stacked log_prob vs CPU f64 snapshot parity + Woodbury sampling
        let weights = vec![0.35_f64, 0.65_f64];
        let weights_f32 = [0.35_f32, 0.65_f32];
        let snap = ens.to_cpu_snapshot(weights);
        let z2 = Tensor::<1>::from_floats(z_vals.as_slice(), &dev).reshape([batch, cfg.dim]);
        let c2 = Tensor::<1>::from_floats(c_vals.as_slice(), &dev).reshape([batch, cfg.cond_dim]);
        let burn_lp: Vec<f32> = ens
            .log_prob_stacked(z2, c2, &weights_f32)
            .into_data()
            .try_to_vec()
            .unwrap();
        for b in 0..batch {
            let zb: Vec<f64> = z_vals[b * cfg.dim..(b + 1) * cfg.dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let cb: Vec<f64> = c_vals[b * cfg.cond_dim..(b + 1) * cfg.cond_dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let cpu_lp = snap.log_prob_z_f64(&zb, &cb);
            assert!(
                (f64::from(burn_lp[b]) - cpu_lp).abs() < 2e-3,
                "row {b}: burn={} cpu64={}",
                burn_lp[b],
                cpu_lp
            );
        }
        let mut rng = Substream::new(42, PhaseDomain::Pilot, 0x4D4F_4242, 0);
        let c0: Vec<f64> = c_vals[..cfg.cond_dim]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let draw = snap.sample_z_f64(&c0, &mut rng);
        assert_eq!(draw.len(), cfg.dim);
        assert!(draw.iter().all(|v| v.is_finite()));
    }
}
