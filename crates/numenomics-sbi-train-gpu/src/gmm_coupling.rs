//! GPU-native conditional GMM/Student-$t$ base + Rational-Quadratic Spline Coupling Flow
//! (`GmmCouplingFlow`) in Burn 0.22 supporting arbitrary `d_theta = 2..100+` with $O(1)$ parallel
//! forward density evaluation and $O(1)$ parallel inverse sampling.
//!
//! Runs identically on `Device::default().autodiff()`, `Device::vulkan(..).autodiff()`, or
//! `Device::cuda(0).autodiff()` with optional Cautious Weight Decay (`arXiv:2510.12402`), and
//! exports plain CPU `f64` weights ([`CpuCouplingFlowSnapshot`]) with zero Burn/CubeCL runtime
//! types for `.numsbi/v1` parity verification.

use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, silu, tanh};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_sum_exp};
use numenomics_sbi::prism::artifact_v1::{CouplingVisitSpec, NamedTensorBlob};
use numenomics_sbi::rqs_ref::{rqs_forward_1d, rqs_inverse_1d};
use serde::{Deserialize, Serialize};

use crate::rqs::{rqs_forward_1d_f32, rqs_forward_burn, rqs_inverse_burn, rqs_params_per_dim};

const GMM_LOG_STD_MID: f32 = -0.25;
const GMM_LOG_STD_HALF: f32 = 2.25;

/// Hyperparameters for [`GmmCouplingFlow`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GmmCouplingConfig {
    /// Parameter dimension `d_theta >= 2`.
    pub dim: usize,
    /// Conditioning summary dimension `s_dim >= 1`.
    pub cond_dim: usize,
    /// Number of alternating RQS coupling blocks (`>= 2`).
    pub n_blocks: usize,
    /// Number of spline bins per transformed coordinate (`4..=16`).
    pub n_bins: usize,
    /// Spline domain half-width `[-bound, bound]` (`> 0`).
    pub bound: f32,
    /// Hidden width of each block conditioner MLP.
    pub hidden_dim: usize,
    /// Number of conditional diagonal mixture components (`>= 1`).
    pub n_components: usize,
    /// Optional Student-$t$ degrees of freedom (`Some(7.0)` recommended).
    pub base_df: Option<f32>,
    /// Number of training epochs.
    pub epochs: usize,
    /// Mini-batch size.
    pub batch_size: usize,
    /// Peak `AdamW` learning rate.
    pub learning_rate: f64,
    /// Weight decay coefficient.
    pub weight_decay: f32,
    /// Enable Cautious Weight Decay (`arXiv:2510.12402`).
    pub cautious_weight_decay: bool,
}

impl Default for GmmCouplingConfig {
    fn default() -> Self {
        Self {
            dim: 4,
            cond_dim: 8,
            n_blocks: 4,
            n_bins: 8,
            bound: 5.0,
            hidden_dim: 64,
            n_components: 4,
            base_df: Some(7.0),
            epochs: 40,
            batch_size: 128,
            learning_rate: 3e-3,
            weight_decay: 1e-3,
            cautious_weight_decay: true,
        }
    }
}

/// One alternating-mask RQS coupling block.
#[derive(Module, Debug)]
pub struct CouplingRqsBlock {
    l0: Linear,
    l1: Linear,
    l2: Linear,
    dim_a: usize,
    dim_b: usize,
    n_bins: usize,
    bound: f32,
    swap: bool,
}

fn deterministic_linear(
    in_dim: usize,
    out_dim: usize,
    seed: u64,
    stream_id: u64,
    device: &Device,
) -> Linear {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x474D_4D4C, stream_id);
    let std_dev = (2.0 / ((in_dim + out_dim) as f64)).sqrt();
    let w_vals: Vec<f32> = (0..(in_dim * out_dim))
        .map(|_| (rng.normal_f64() * std_dev) as f32)
        .collect();
    let mut lin = LinearConfig::new(in_dim, out_dim).init(device);
    lin.weight = Param::from_tensor(
        Tensor::<1>::from_floats(w_vals.as_slice(), device).reshape([in_dim, out_dim]),
    );
    lin.bias = Some(Param::from_tensor(Tensor::<1>::zeros([out_dim], device)));
    lin
}

impl CouplingRqsBlock {
    /// Construct a new coupling block (splits `dim` into `[dim_a, dim_b]`, alternating `swap`).
    pub fn new(
        dim: usize,
        cond_dim: usize,
        hidden_dim: usize,
        n_bins: usize,
        bound: f32,
        swap: bool,
        device: &Device,
    ) -> Self {
        let dim_a = dim / 2;
        let dim_b = dim - dim_a;
        let (in_part, out_part) = if swap { (dim_b, dim_a) } else { (dim_a, dim_b) };
        let in_dim = in_part + cond_dim;
        let out_dim = out_part * rqs_params_per_dim(n_bins);
        Self {
            l0: LinearConfig::new(in_dim, hidden_dim).init(device),
            l1: LinearConfig::new(hidden_dim, hidden_dim).init(device),
            l2: LinearConfig::new(hidden_dim, out_dim).init(device),
            dim_a,
            dim_b,
            n_bins,
            bound,
            swap,
        }
    }

    /// Construct a deterministically seeded coupling block for diverse `M`-member RQS ensembles.
    #[allow(clippy::too_many_arguments)]
    pub fn new_seeded(
        dim: usize,
        cond_dim: usize,
        hidden_dim: usize,
        n_bins: usize,
        bound: f32,
        swap: bool,
        seed: u64,
        stream_base: u64,
        device: &Device,
    ) -> Self {
        let dim_a = dim / 2;
        let dim_b = dim - dim_a;
        let (in_part, out_part) = if swap { (dim_b, dim_a) } else { (dim_a, dim_b) };
        let in_dim = in_part + cond_dim;
        let out_dim = out_part * rqs_params_per_dim(n_bins);
        Self {
            l0: deterministic_linear(in_dim, hidden_dim, seed, stream_base, device),
            l1: deterministic_linear(hidden_dim, hidden_dim, seed, stream_base + 1, device),
            l2: deterministic_linear(hidden_dim, out_dim, seed, stream_base + 2, device),
            dim_a,
            dim_b,
            n_bins,
            bound,
            swap,
        }
    }

    /// Forward transform `(u, cond) -> (z, log_det_sum: [B])`.
    pub fn forward(&self, u: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, dim] = u.dims();
        let u_a = u.clone().slice([0..batch, 0..self.dim_a]);
        let u_b = u.slice([0..batch, self.dim_a..dim]);
        let (keep, trans) = if self.swap { (u_b, u_a) } else { (u_a, u_b) };
        let out_part = trans.dims()[1];

        let inp = Tensor::cat(vec![keep.clone(), cond], 1);
        let h0 = silu(self.l0.forward(inp));
        let h1 = silu(self.l1.forward(h0.clone())) + h0;
        let raw = self.l2.forward(h1).mul_scalar(0.1).reshape([
            batch,
            out_part,
            rqs_params_per_dim(self.n_bins),
        ]);

        let (y_trans, ld) = rqs_forward_burn(trans, raw, self.n_bins, self.bound);
        let out = if self.swap {
            Tensor::cat(vec![y_trans, keep], 1)
        } else {
            Tensor::cat(vec![keep, y_trans], 1)
        };
        let ld_sum = ld.sum_dim(1).squeeze_dim::<1>(1);
        (out, ld_sum)
    }

    /// Exact inverse transform `(z, cond) -> (u, log_det_inv_sum: [B])`.
    pub fn inverse(&self, z: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, dim] = z.dims();
        let z_a = z.clone().slice([0..batch, 0..self.dim_a]);
        let z_b = z.slice([0..batch, self.dim_a..dim]);
        let (keep, trans) = if self.swap { (z_b, z_a) } else { (z_a, z_b) };
        let out_part = trans.dims()[1];

        let inp = Tensor::cat(vec![keep.clone(), cond], 1);
        let h0 = silu(self.l0.forward(inp));
        let h1 = silu(self.l1.forward(h0.clone())) + h0;
        let raw = self.l2.forward(h1).mul_scalar(0.1).reshape([
            batch,
            out_part,
            rqs_params_per_dim(self.n_bins),
        ]);

        let (u_trans, ld_inv) = rqs_inverse_burn(trans, raw, self.n_bins, self.bound);
        let out = if self.swap {
            Tensor::cat(vec![u_trans, keep], 1)
        } else {
            Tensor::cat(vec![keep, u_trans], 1)
        };
        let ld_sum = ld_inv.sum_dim(1).squeeze_dim::<1>(1);
        (out, ld_sum)
    }
}

/// Conditional $K$-component diagonal Gaussian / Student-$t(\nu)$ mixture base.
#[derive(Module, Debug)]
pub struct ConditionalBaseHead {
    l0: Linear,
    l1: Linear,
    dim: usize,
    n_components: usize,
    base_df: Option<f32>,
}

impl ConditionalBaseHead {
    /// Construct a conditional diagonal mixture base head.
    pub fn new(
        cond_dim: usize,
        dim: usize,
        n_components: usize,
        hidden_dim: usize,
        base_df: Option<f32>,
        device: &Device,
    ) -> Self {
        let out_dim = n_components * (1 + 2 * dim);
        Self {
            l0: LinearConfig::new(cond_dim, hidden_dim).init(device),
            l1: LinearConfig::new(hidden_dim, out_dim).init(device),
            dim,
            n_components,
            base_df,
        }
    }

    /// Construct a deterministically seeded conditional diagonal mixture base head.
    #[allow(clippy::too_many_arguments)]
    pub fn new_seeded(
        cond_dim: usize,
        dim: usize,
        n_components: usize,
        hidden_dim: usize,
        base_df: Option<f32>,
        seed: u64,
        stream_base: u64,
        device: &Device,
    ) -> Self {
        let out_dim = n_components * (1 + 2 * dim);
        Self {
            l0: deterministic_linear(cond_dim, hidden_dim, seed, stream_base, device),
            l1: deterministic_linear(hidden_dim, out_dim, seed, stream_base + 1, device),
            dim,
            n_components,
            base_df,
        }
    }

    /// Evaluate exact normalized `log p_Z(z | cond)` for a batch `[B, D]` -> `[B]`.
    pub fn log_prob(&self, z: Tensor<2>, cond: Tensor<2>) -> Tensor<1> {
        let [batch, dim] = z.dims();
        let k = self.n_components;
        let h = silu(self.l0.forward(cond));
        let raw = self.l1.forward(h);

        let logits = raw.clone().slice([0..batch, 0..k]);
        let log_pi = log_softmax(logits, 1);

        let mu = raw
            .clone()
            .slice([0..batch, k..(k + k * dim)])
            .reshape([batch, k, dim]);
        let raw_ls = raw
            .slice([0..batch, (k + k * dim)..(k + 2 * k * dim)])
            .reshape([batch, k, dim]);
        let log_std = tanh(raw_ls.div_scalar(GMM_LOG_STD_HALF))
            .mul_scalar(GMM_LOG_STD_HALF)
            .add_scalar(GMM_LOG_STD_MID);

        let z3 = z.unsqueeze_dim::<3>(1).expand([batch, k, dim]);
        let inv_std = log_std.clone().neg().exp();
        let e = (z3 - mu) * inv_std;
        let q = (e.clone() * e).sum_dim(2).squeeze_dim::<2>(2);
        let sum_ls = log_std.sum_dim(2).squeeze_dim::<2>(2);

        let d_f = dim as f64;
        let (const_term, kernel) = match self.base_df {
            Some(df) => {
                let df64 = f64::from(df);
                let c = (lgamma(f64::midpoint(df64, d_f))
                    - lgamma(0.5 * df64)
                    - 0.5 * d_f * (df64 * core::f64::consts::PI).ln())
                    as f32;
                let kern = (q.div_scalar(df).add_scalar(1.0))
                    .log()
                    .mul_scalar(-0.5 * (df + dim as f32));
                (c, kern)
            }
            None => (-(d_f * HALF_LN_2PI) as f32, q.mul_scalar(-0.5)),
        };

        let log_comp = log_pi + kernel - sum_ls + const_term;
        let max_c = log_comp.clone().max_dim(1);
        let shifted = log_comp - max_c.clone().expand([batch, k]);
        let lse = shifted.exp().sum_dim(1).log() + max_c;
        lse.squeeze_dim::<1>(1)
    }
}

/// Complete GPU-native conditional GMM/Student-$t$ base + RQS Coupling Flow (`d_theta = 2..100+`).
#[derive(Module, Debug)]
pub struct GmmCouplingFlow {
    blocks: Vec<CouplingRqsBlock>,
    base: ConditionalBaseHead,
    dim: usize,
    cond_dim: usize,
}

impl GmmCouplingFlow {
    /// Construct a new [`GmmCouplingFlow`] on `device`.
    pub fn new(cfg: &GmmCouplingConfig, device: &Device) -> Self {
        assert!(cfg.dim >= 2, "GmmCouplingFlow requires dim >= 2");
        assert!(cfg.n_blocks >= 1, "GmmCouplingFlow requires n_blocks >= 1");
        let blocks = (0..cfg.n_blocks)
            .map(|i| {
                CouplingRqsBlock::new(
                    cfg.dim,
                    cfg.cond_dim,
                    cfg.hidden_dim,
                    cfg.n_bins,
                    cfg.bound,
                    i % 2 == 1,
                    device,
                )
            })
            .collect();
        let base_h = (cfg.hidden_dim / 2).clamp(16, 128);
        let base = ConditionalBaseHead::new(
            cfg.cond_dim,
            cfg.dim,
            cfg.n_components.max(1),
            base_h,
            cfg.base_df,
            device,
        );
        Self {
            blocks,
            base,
            dim: cfg.dim,
            cond_dim: cfg.cond_dim,
        }
    }

    /// Construct a deterministically seeded [`GmmCouplingFlow`] with configurable initial swap
    /// parity (`swap_offset`) for diverse `M`-member RQS ensembles across all backends.
    pub fn new_seeded(
        cfg: &GmmCouplingConfig,
        seed: u64,
        swap_offset: usize,
        device: &Device,
    ) -> Self {
        assert!(cfg.dim >= 2, "GmmCouplingFlow requires dim >= 2");
        assert!(cfg.n_blocks >= 1, "GmmCouplingFlow requires n_blocks >= 1");
        let blocks = (0..cfg.n_blocks)
            .map(|i| {
                CouplingRqsBlock::new_seeded(
                    cfg.dim,
                    cfg.cond_dim,
                    cfg.hidden_dim,
                    cfg.n_bins,
                    cfg.bound,
                    (i + swap_offset) % 2 == 1,
                    seed,
                    (i as u64) * 16 + 1,
                    device,
                )
            })
            .collect();
        let base_h = (cfg.hidden_dim / 2).clamp(16, 128);
        let base = ConditionalBaseHead::new_seeded(
            cfg.cond_dim,
            cfg.dim,
            cfg.n_components.max(1),
            base_h,
            cfg.base_df,
            seed,
            (cfg.n_blocks as u64) * 16 + 100,
            device,
        );
        Self {
            blocks,
            base,
            dim: cfg.dim,
            cond_dim: cfg.cond_dim,
        }
    }

    /// Forward flow `(u, cond) -> (z, total_log_det: [B])`.
    pub fn forward_flow(&self, u: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, _] = u.dims();
        let mut x = u;
        let mut total_ld = Tensor::<1>::zeros([batch], &x.device());
        for blk in &self.blocks {
            let (next_x, ld) = blk.forward(x, cond.clone());
            x = next_x;
            total_ld = total_ld + ld;
        }
        (x, total_ld)
    }

    /// Exact inverse flow `(z, cond) -> (u, total_log_det_inv: [B])`.
    pub fn inverse_flow(&self, z: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, _] = z.dims();
        let mut x = z;
        let mut total_ld = Tensor::<1>::zeros([batch], &x.device());
        for blk in self.blocks.iter().rev() {
            let (next_x, ld) = blk.inverse(x, cond.clone());
            x = next_x;
            total_ld = total_ld + ld;
        }
        (x, total_ld)
    }

    /// Exact normalized `log q(u | cond)` for a batch `[B, D]`.
    pub fn log_prob_u(&self, u: Tensor<2>, cond: Tensor<2>) -> Tensor<1> {
        let (z, ld) = self.forward_flow(u, cond.clone());
        self.base.log_prob(z, cond) + ld
    }

    /// Mean negative log-likelihood loss over a mini-batch.
    pub fn nll_loss(&self, u: Tensor<2>, cond: Tensor<2>) -> Tensor<1> {
        self.log_prob_u(u, cond).neg().mean()
    }

    /// Extract exact Burn autodiff gradient of `blocks[0].l2.bias` from `grads`
    /// for training-time parameter VJP parity verification (`GradParityReceipt`).
    #[must_use]
    pub fn first_block_l2_bias_grad_f64(
        &self,
        grads: &burn::tensor::Gradients,
    ) -> Option<Vec<f64>> {
        let g = self.blocks.first()?.l2.bias.as_ref()?.grad(grads)?;
        let vals: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(vals.into_iter().map(f64::from).collect())
    }

    /// Extract exact Burn autodiff gradient of `base.l1.bias` from `grads`
    /// for training-time parameter VJP parity verification (`GradParityReceipt`).
    #[must_use]
    pub fn base_l1_bias_grad_f64(&self, grads: &burn::tensor::Gradients) -> Option<Vec<f64>> {
        let g = self.base.l1.bias.as_ref()?.grad(grads)?;
        let vals: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(vals.into_iter().map(f64::from).collect())
    }

    /// Export plain backend-independent CPU `f64` weights for `.numsbi/v1` parity and deployment.
    pub fn export_cpu_snapshot(&self) -> CpuCouplingFlowSnapshot {
        let blocks = self
            .blocks
            .iter()
            .map(|b| CpuCouplingBlockSnapshot {
                l0: extract_linear(&b.l0),
                l1: extract_linear(&b.l1),
                l2: extract_linear(&b.l2),
                dim_a: b.dim_a,
                dim_b: b.dim_b,
                n_bins: b.n_bins,
                bound: f64::from(b.bound),
                swap: b.swap,
            })
            .collect();
        CpuCouplingFlowSnapshot {
            dim: self.dim,
            cond_dim: self.cond_dim,
            blocks,
            base_l0: extract_linear(&self.base.l0),
            base_l1: extract_linear(&self.base.l1),
            n_components: self.base.n_components,
            base_df: self.base.base_df.map(f64::from),
        }
    }
}

/// `M` independent linear layers fused into one portable 3D batched `Tensor::matmul` for RQS
/// ensemble coupling (`[M, B, in_f] @ [M, in_f, out_f] + [M, 1, out_f]`).
#[derive(Module, Debug)]
struct BatchedRqsLinear3d {
    weight: Param<Tensor<3>>, // [M, in_f, out_f]
    bias: Param<Tensor<3>>,   // [M, 1, out_f]
}

impl BatchedRqsLinear3d {
    fn new(
        m: usize,
        in_f: usize,
        out_f: usize,
        seed: u64,
        stream_id: u64,
        device: &Device,
    ) -> Self {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x4252_5153, stream_id);
        let std_dev = (2.0 / ((in_f + out_f) as f64)).sqrt();
        let w_vals: Vec<f32> = (0..(m * in_f * out_f))
            .map(|_| (rng.normal_f64() * std_dev) as f32)
            .collect();
        let weight = Param::from_tensor(
            Tensor::<1>::from_floats(w_vals.as_slice(), device).reshape([m, in_f, out_f]),
        );
        let bias = Param::from_tensor(Tensor::<3>::zeros([m, 1, out_f], device));
        Self { weight, bias }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [m, batch, _] = x.dims();
        let [_, _, out_f] = self.weight.val().dims();
        x.matmul(self.weight.val()) + self.bias.val().expand([m, batch, out_f])
    }

    fn extract_all_f64(&self) -> (usize, usize, Vec<f64>, Vec<f64>) {
        let [_, in_f, out_f] = self.weight.val().dims();
        let w: Vec<f32> = self.weight.val().into_data().try_to_vec().unwrap();
        let b: Vec<f32> = self.bias.val().into_data().try_to_vec().unwrap();
        (
            in_f,
            out_f,
            w.into_iter().map(f64::from).collect(),
            b.into_iter().map(f64::from).collect(),
        )
    }
}

#[derive(Module, Debug)]
struct BatchedRqsCouplingBlock {
    l0: BatchedRqsLinear3d,
    l1: BatchedRqsLinear3d,
    l2: BatchedRqsLinear3d,
    dim_a: usize,
    dim_b: usize,
    n_bins: usize,
    bound: f32,
    swap: bool,
}

impl BatchedRqsCouplingBlock {
    #[allow(clippy::too_many_arguments)]
    fn new(
        m: usize,
        dim: usize,
        cond_dim: usize,
        hidden_dim: usize,
        n_bins: usize,
        bound: f32,
        swap: bool,
        seed: u64,
        stream_base: u64,
        device: &Device,
    ) -> Self {
        let dim_a = dim / 2;
        let dim_b = dim - dim_a;
        let (in_part, out_part) = if swap { (dim_b, dim_a) } else { (dim_a, dim_b) };
        let in_dim = in_part + cond_dim;
        let out_dim = out_part * rqs_params_per_dim(n_bins);
        Self {
            l0: BatchedRqsLinear3d::new(m, in_dim, hidden_dim, seed, stream_base, device),
            l1: BatchedRqsLinear3d::new(m, hidden_dim, hidden_dim, seed, stream_base + 1, device),
            l2: BatchedRqsLinear3d::new(m, hidden_dim, out_dim, seed, stream_base + 2, device),
            dim_a,
            dim_b,
            n_bins,
            bound,
            swap,
        }
    }

    fn forward(&self, u: Tensor<3>, cond: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let [m, batch, dim] = u.dims();
        let u_a = u.clone().slice([0..m, 0..batch, 0..self.dim_a]);
        let u_b = u.slice([0..m, 0..batch, self.dim_a..dim]);
        let (keep, trans) = if self.swap { (u_b, u_a) } else { (u_a, u_b) };
        let out_part = trans.dims()[2];
        let p_dim = rqs_params_per_dim(self.n_bins);

        let inp = Tensor::cat(vec![keep.clone(), cond], 2);
        let h0 = silu(self.l0.forward(inp));
        let h1 = silu(self.l1.forward(h0.clone())) + h0;
        let raw = self
            .l2
            .forward(h1)
            .mul_scalar(0.1)
            .reshape([m * batch, out_part, p_dim]);

        let (y_2d, ld_2d) = rqs_forward_burn(
            trans.reshape([m * batch, out_part]),
            raw,
            self.n_bins,
            self.bound,
        );
        let y_trans = y_2d.reshape([m, batch, out_part]);
        let out = if self.swap {
            Tensor::cat(vec![y_trans, keep], 2)
        } else {
            Tensor::cat(vec![keep, y_trans], 2)
        };
        let ld_sum = ld_2d.sum_dim(1).reshape([m, batch]);
        (out, ld_sum)
    }

    fn inverse(&self, z: Tensor<3>, cond: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let [m, batch, dim] = z.dims();
        let z_a = z.clone().slice([0..m, 0..batch, 0..self.dim_a]);
        let z_b = z.slice([0..m, 0..batch, self.dim_a..dim]);
        let (keep, trans) = if self.swap { (z_b, z_a) } else { (z_a, z_b) };
        let out_part = trans.dims()[2];
        let p_dim = rqs_params_per_dim(self.n_bins);

        let inp = Tensor::cat(vec![keep.clone(), cond], 2);
        let h0 = silu(self.l0.forward(inp));
        let h1 = silu(self.l1.forward(h0.clone())) + h0;
        let raw = self
            .l2
            .forward(h1)
            .mul_scalar(0.1)
            .reshape([m * batch, out_part, p_dim]);

        let (x_2d, ld_2d) = rqs_inverse_burn(
            trans.reshape([m * batch, out_part]),
            raw,
            self.n_bins,
            self.bound,
        );
        let x_trans = x_2d.reshape([m, batch, out_part]);
        let out = if self.swap {
            Tensor::cat(vec![x_trans, keep], 2)
        } else {
            Tensor::cat(vec![keep, x_trans], 2)
        };
        let ld_sum = ld_2d.sum_dim(1).reshape([m, batch]);
        (out, ld_sum)
    }
}

#[derive(Module, Debug)]
struct BatchedConditionalBaseHead {
    l0: BatchedRqsLinear3d,
    l1: BatchedRqsLinear3d,
    dim: usize,
    n_components: usize,
    base_df: Option<f32>,
}

impl BatchedConditionalBaseHead {
    #[allow(clippy::too_many_arguments)]
    fn new(
        m: usize,
        cond_dim: usize,
        dim: usize,
        n_components: usize,
        hidden_dim: usize,
        base_df: Option<f32>,
        seed: u64,
        stream_base: u64,
        device: &Device,
    ) -> Self {
        let out_dim = n_components * (1 + 2 * dim);
        Self {
            l0: BatchedRqsLinear3d::new(m, cond_dim, hidden_dim, seed, stream_base, device),
            l1: BatchedRqsLinear3d::new(m, hidden_dim, out_dim, seed, stream_base + 1, device),
            dim,
            n_components,
            base_df,
        }
    }

    fn log_prob(&self, z: Tensor<3>, cond: Tensor<3>) -> Tensor<2> {
        let [m, batch, dim] = z.dims();
        let mb = m * batch;
        let k = self.n_components;
        let out_dim = k * (1 + 2 * dim);
        let h = silu(self.l0.forward(cond));
        let raw = self.l1.forward(h).reshape([mb, out_dim]);

        let logits = raw.clone().slice([0..mb, 0..k]);
        let log_pi = log_softmax(logits, 1);

        let mu = raw
            .clone()
            .slice([0..mb, k..(k + k * dim)])
            .reshape([mb, k, dim]);
        let raw_ls = raw
            .slice([0..mb, (k + k * dim)..(k + 2 * k * dim)])
            .reshape([mb, k, dim]);
        let log_std = tanh(raw_ls.div_scalar(GMM_LOG_STD_HALF))
            .mul_scalar(GMM_LOG_STD_HALF)
            .add_scalar(GMM_LOG_STD_MID);

        let z3 = z.reshape([mb, 1, dim]).expand([mb, k, dim]);
        let inv_std = log_std.clone().neg().exp();
        let e = (z3 - mu) * inv_std;
        let q = (e.clone() * e).sum_dim(2).squeeze_dim::<2>(2);
        let sum_ls = log_std.sum_dim(2).squeeze_dim::<2>(2);

        let d_f = dim as f64;
        let (const_term, kernel) = match self.base_df {
            Some(df) => {
                let df64 = f64::from(df);
                let c = (lgamma(f64::midpoint(df64, d_f))
                    - lgamma(0.5 * df64)
                    - 0.5 * d_f * (df64 * core::f64::consts::PI).ln())
                    as f32;
                let kern = (q.div_scalar(df).add_scalar(1.0))
                    .log()
                    .mul_scalar(-0.5 * (df + dim as f32));
                (c, kern)
            }
            None => (-(d_f * HALF_LN_2PI) as f32, q.mul_scalar(-0.5)),
        };

        let log_comp = log_pi + kernel - sum_ls + const_term;
        let max_c = log_comp.clone().max_dim(1);
        let shifted = log_comp - max_c.clone().expand([mb, k]);
        let lse = shifted.exp().sum_dim(1).log() + max_c;
        lse.reshape([m, batch])
    }
}

/// `M` independent RQS + conditional Student-$t$/GMM coupling flows fused into ONE batched Burn
/// module (`[M, B, D]`), cutting host dispatch / CubeCL kernel launches by `M x` while exporting
/// exact member-sliced [`CpuCouplingFlowSnapshot`]s.
#[derive(Module, Debug)]
pub struct BatchedRqsCouplingEnsemble {
    blocks: Vec<BatchedRqsCouplingBlock>,
    base: BatchedConditionalBaseHead,
    num_members: usize,
    dim: usize,
    cond_dim: usize,
}

impl BatchedRqsCouplingEnsemble {
    /// Construct `num_members` independent deterministically seeded RQS coupling flows fused on `device`.
    pub fn new(cfg: &GmmCouplingConfig, num_members: usize, seed: u64, device: &Device) -> Self {
        assert!(num_members >= 1, "num_members must be >= 1");
        assert!(cfg.dim >= 2, "BatchedRqsCouplingEnsemble requires dim >= 2");
        assert!(
            cfg.n_blocks >= 1,
            "BatchedRqsCouplingEnsemble requires n_blocks >= 1"
        );
        let blocks = (0..cfg.n_blocks)
            .map(|i| {
                BatchedRqsCouplingBlock::new(
                    num_members,
                    cfg.dim,
                    cfg.cond_dim,
                    cfg.hidden_dim,
                    cfg.n_bins,
                    cfg.bound,
                    i % 2 == 1,
                    seed,
                    (i as u64) * 16 + 1,
                    device,
                )
            })
            .collect();
        let base_h = (cfg.hidden_dim / 2).clamp(16, 128);
        let base = BatchedConditionalBaseHead::new(
            num_members,
            cfg.cond_dim,
            cfg.dim,
            cfg.n_components.max(1),
            base_h,
            cfg.base_df,
            seed,
            (cfg.n_blocks as u64) * 16 + 100,
            device,
        );
        Self {
            blocks,
            base,
            num_members,
            dim: cfg.dim,
            cond_dim: cfg.cond_dim,
        }
    }

    /// Forward batched flow `(u: [M, B, D], cond: [M, B, d_ctx]) -> (z: [M, B, D], ld: [M, B])`.
    pub fn forward_members(&self, u: Tensor<3>, cond: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let [m, batch, _] = u.dims();
        let mut x = u;
        let mut total_ld = Tensor::<2>::zeros([m, batch], &x.device());
        for blk in &self.blocks {
            let (next_x, ld) = blk.forward(x, cond.clone());
            x = next_x;
            total_ld = total_ld + ld;
        }
        (x, total_ld)
    }

    /// Exact inverse batched flow `(z: [M, B, D], cond: [M, B, d_ctx]) -> (u: [M, B, D], ld: [M, B])`.
    pub fn inverse_members(&self, z: Tensor<3>, cond: Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let [m, batch, _] = z.dims();
        let mut x = z;
        let mut total_ld = Tensor::<2>::zeros([m, batch], &x.device());
        for blk in self.blocks.iter().rev() {
            let (next_x, ld) = blk.inverse(x, cond.clone());
            x = next_x;
            total_ld = total_ld + ld;
        }
        (x, total_ld)
    }

    /// Per-member normalized `log q_m(u | cond)` (`[M, B]`).
    pub fn log_prob_members(&self, u: Tensor<3>, cond: Tensor<3>) -> Tensor<2> {
        let (z, ld) = self.forward_members(u, cond.clone());
        self.base.log_prob(z, cond) + ld
    }

    /// Exact stacked mixture `log q(u | cond)` (`[B]`) over simplex weights `weights`.
    pub fn log_prob_stacked(&self, u: Tensor<2>, cond: Tensor<2>, weights: &[f32]) -> Tensor<1> {
        assert_eq!(weights.len(), self.num_members);
        assert!(weights.iter().all(|w| w.is_finite() && *w >= 0.0));
        let w_sum: f32 = weights.iter().sum();
        assert!(w_sum > 0.0 && w_sum.is_finite());
        let [batch, dim] = u.dims();
        let [c_batch, cond_dim] = cond.dims();
        assert_eq!(batch, c_batch);
        let device = u.device();
        let u_m = u
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, dim]);
        let c_m = cond
            .unsqueeze_dim::<3>(0)
            .expand([self.num_members, batch, cond_dim]);
        let lp_m = self.log_prob_members(u_m, c_m);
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
        let lmax = shifted.clone().max_dim(0);
        let lse = (shifted - lmax.clone().expand([self.num_members, batch]))
            .exp()
            .sum_dim(0)
            .log()
            + lmax;
        lse.reshape([batch])
    }

    /// Extract flattened `[M * out_dim]` gradient of `blocks[0].l2.bias` for VJP parity receipts.
    #[must_use]
    pub fn first_block_l2_bias_grad_f64(
        &self,
        grads: &burn::tensor::Gradients,
    ) -> Option<Vec<f64>> {
        let g = self.blocks.first()?.l2.bias.grad(grads)?;
        let vals: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(vals.into_iter().map(f64::from).collect())
    }

    /// Extract flattened `[M * base_out_dim]` gradient of `base.l1.bias` for VJP parity receipts.
    #[must_use]
    pub fn base_l1_bias_grad_f64(&self, grads: &burn::tensor::Gradients) -> Option<Vec<f64>> {
        let g = self.base.l1.bias.grad(grads)?;
        let vals: Vec<f32> = g.into_data().try_to_vec().ok()?;
        Some(vals.into_iter().map(f64::from).collect())
    }

    /// Export backend-free per-member [`CpuCouplingFlowSnapshot`]s for `.numsbi/v1`.
    #[must_use]
    pub fn export_cpu_snapshots(&self) -> Vec<CpuCouplingFlowSnapshot> {
        let m = self.num_members;
        let slice_lin =
            |src: &(usize, usize, Vec<f64>, Vec<f64>), mi: usize| -> CpuLinearSnapshot {
                let (in_f, out_f, w_all, b_all) = src;
                let w_sz = in_f * out_f;
                CpuLinearSnapshot {
                    in_dim: *in_f,
                    out_dim: *out_f,
                    weight: w_all[mi * w_sz..(mi + 1) * w_sz].to_vec(),
                    bias: b_all[mi * out_f..(mi + 1) * out_f].to_vec(),
                }
            };
        let blk_hosts: Vec<_> = self
            .blocks
            .iter()
            .map(|b| {
                (
                    b.l0.extract_all_f64(),
                    b.l1.extract_all_f64(),
                    b.l2.extract_all_f64(),
                    b.dim_a,
                    b.dim_b,
                    b.n_bins,
                    f64::from(b.bound),
                    b.swap,
                )
            })
            .collect();
        let base_l0_all = self.base.l0.extract_all_f64();
        let base_l1_all = self.base.l1.extract_all_f64();

        (0..m)
            .map(|mi| {
                let blocks = blk_hosts
                    .iter()
                    .map(|(l0, l1, l2, dim_a, dim_b, n_bins, bound, swap)| {
                        CpuCouplingBlockSnapshot {
                            l0: slice_lin(l0, mi),
                            l1: slice_lin(l1, mi),
                            l2: slice_lin(l2, mi),
                            dim_a: *dim_a,
                            dim_b: *dim_b,
                            n_bins: *n_bins,
                            bound: *bound,
                            swap: *swap,
                        }
                    })
                    .collect();
                CpuCouplingFlowSnapshot {
                    dim: self.dim,
                    cond_dim: self.cond_dim,
                    blocks,
                    base_l0: slice_lin(&base_l0_all, mi),
                    base_l1: slice_lin(&base_l1_all, mi),
                    n_components: self.base.n_components,
                    base_df: self.base.base_df.map(f64::from),
                }
            })
            .collect()
    }
}

/// Training summary returned by [`fit_gmm_coupling_flow`].
#[derive(Clone, Debug)]
pub struct GmmCouplingTrainReport {
    /// Initial epoch mean NLL.
    pub initial_nll: f64,
    /// Final epoch mean NLL.
    pub final_nll: f64,
    /// Total optimizer steps completed.
    pub steps: usize,
}

/// Train a [`GmmCouplingFlow`] with `AdamW` (optionally Cautious Weight Decay) + cosine LR decay.
pub fn fit_gmm_coupling_flow(
    cfg: &GmmCouplingConfig,
    train_u: &[f32],
    train_s: &[f32],
    n_train: usize,
    device: &Device,
) -> (GmmCouplingFlow, GmmCouplingTrainReport) {
    assert_eq!(train_u.len(), n_train * cfg.dim);
    assert_eq!(train_s.len(), n_train * cfg.cond_dim);
    let ad_dev = device.clone().autodiff();
    let mut model = GmmCouplingFlow::new(cfg, &ad_dev);
    let mut optim = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .with_cautious_weight_decay(cfg.cautious_weight_decay)
        .init();

    let batch_size = cfg.batch_size.clamp(1, n_train);
    let mut initial_nll = f64::NAN;
    let mut final_nll = f64::NAN;
    let mut steps = 0_usize;

    for epoch in 0..cfg.epochs.max(1) {
        let progress = (epoch as f64) / (cfg.epochs.max(1) as f64);
        let lr = cfg.learning_rate
            * (0.05 + 0.95 * 0.5 * (1.0 + (core::f64::consts::PI * progress).cos()));
        let mut epoch_loss = 0.0_f64;
        let mut n_batches = 0_usize;

        let mut start = 0;
        while start < n_train {
            let end = (start + batch_size).min(n_train);
            let bs = end - start;
            let u_b = Tensor::<1>::from_floats(&train_u[start * cfg.dim..end * cfg.dim], &ad_dev)
                .reshape([bs, cfg.dim]);
            let s_b = Tensor::<1>::from_floats(
                &train_s[start * cfg.cond_dim..end * cfg.cond_dim],
                &ad_dev,
            )
            .reshape([bs, cfg.cond_dim]);

            let loss = model.nll_loss(u_b, s_b);
            let loss_val = f64::from(loss.clone().into_data().try_to_vec::<f32>().unwrap()[0]);
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(lr, model, grads);

            epoch_loss += loss_val;
            n_batches += 1;
            steps += 1;
            start = end;
        }
        let mean_loss = epoch_loss / (n_batches.max(1) as f64);
        if epoch == 0 {
            initial_nll = mean_loss;
        }
        final_nll = mean_loss;
    }

    (
        model,
        GmmCouplingTrainReport {
            initial_nll,
            final_nll,
            steps,
        },
    )
}

/// Plain backend-free linear layer weights (`weight: [in_dim, out_dim]` matching Burn layout).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuLinearSnapshot {
    /// Input feature dimension.
    pub in_dim: usize,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Flattened weight matrix `[in_dim, out_dim]` in row-major order.
    pub weight: Vec<f64>,
    /// Bias vector `[out_dim]`.
    pub bias: Vec<f64>,
}

impl CpuLinearSnapshot {
    fn forward_f64(&self, x: &[f64]) -> Vec<f64> {
        let mut out = if self.bias.len() == self.out_dim {
            self.bias.clone()
        } else {
            vec![0.0; self.out_dim]
        };
        for i in 0..self.in_dim {
            let xi = x[i];
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for o in 0..self.out_dim {
                out[o] += xi * row[o];
            }
        }
        out
    }

    fn forward_f32(&self, x: &[f32]) -> Vec<f32> {
        let mut out: Vec<f32> = if self.bias.len() == self.out_dim {
            self.bias.iter().map(|&v| v as f32).collect()
        } else {
            vec![0.0_f32; self.out_dim]
        };
        for i in 0..self.in_dim {
            let xi = x[i];
            let row = &self.weight[i * self.out_dim..(i + 1) * self.out_dim];
            for o in 0..self.out_dim {
                out[o] += xi * (row[o] as f32);
            }
        }
        out
    }
}

fn extract_linear(layer: &Linear) -> CpuLinearSnapshot {
    let [in_dim, out_dim] = layer.weight.dims();
    let w_f32: Vec<f32> = layer.weight.val().into_data().try_to_vec().unwrap();
    let b_f32: Vec<f32> = match &layer.bias {
        Some(b) => b.val().into_data().try_to_vec().unwrap(),
        None => vec![0.0_f32; out_dim],
    };
    CpuLinearSnapshot {
        in_dim,
        out_dim,
        weight: w_f32.into_iter().map(f64::from).collect(),
        bias: b_f32.into_iter().map(f64::from).collect(),
    }
}

/// Plain backend-free coupling block snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuCouplingBlockSnapshot {
    /// First MLP layer.
    pub l0: CpuLinearSnapshot,
    /// Second residual MLP layer.
    pub l1: CpuLinearSnapshot,
    /// Output RQS conditioner layer.
    pub l2: CpuLinearSnapshot,
    /// Leading split width.
    pub dim_a: usize,
    /// Trailing split width.
    pub dim_b: usize,
    /// Number of spline bins.
    pub n_bins: usize,
    /// Spline bound.
    pub bound: f64,
    /// Whether this block swaps conditioning/transformed partitions.
    pub swap: bool,
}

/// Plain backend-free CPU `f64` snapshot of [`GmmCouplingFlow`] for portable `.numsbi/v1` export.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CpuCouplingFlowSnapshot {
    /// Parameter dimension.
    pub dim: usize,
    /// Conditioning summary dimension.
    pub cond_dim: usize,
    /// Coupling blocks.
    pub blocks: Vec<CpuCouplingBlockSnapshot>,
    /// Base mixture MLP layer 0.
    pub base_l0: CpuLinearSnapshot,
    /// Base mixture MLP layer 1.
    pub base_l1: CpuLinearSnapshot,
    /// Number of mixture components.
    pub n_components: usize,
    /// Optional Student-$t$ degrees of freedom.
    pub base_df: Option<f64>,
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl CpuCouplingFlowSnapshot {
    /// Verify every exported weight and bias is finite.
    #[must_use]
    pub fn all_weights_finite(&self) -> bool {
        let chk = |l: &CpuLinearSnapshot| {
            l.weight.iter().all(|v| v.is_finite()) && l.bias.iter().all(|v| v.is_finite())
        };
        chk(&self.base_l0)
            && chk(&self.base_l1)
            && self
                .blocks
                .iter()
                .all(|b| chk(&b.l0) && chk(&b.l1) && chk(&b.l2))
    }

    /// Exact pure-CPU `f64` normalized `log q(u | cond)`.
    #[must_use]
    pub fn log_prob_u_f64(&self, u: &[f64], cond: &[f64]) -> f64 {
        let mut x = u.to_vec();
        let mut total_ld = 0.0_f64;

        for blk in &self.blocks {
            let (keep, trans) = if blk.swap {
                (&x[blk.dim_a..], &x[..blk.dim_a])
            } else {
                (&x[..blk.dim_a], &x[blk.dim_a..])
            };
            let mut inp = Vec::with_capacity(keep.len() + cond.len());
            inp.extend_from_slice(keep);
            inp.extend_from_slice(cond);
            let h0: Vec<f64> = blk.l0.forward_f64(&inp).into_iter().map(silu_f64).collect();
            let h1_pre = blk.l1.forward_f64(&h0);
            let h1: Vec<f64> = h1_pre
                .iter()
                .zip(h0.iter())
                .map(|(&a, &b)| silu_f64(a) + b)
                .collect();
            let raw_all: Vec<f64> = blk
                .l2
                .forward_f64(&h1)
                .into_iter()
                .map(|v| 0.1 * v)
                .collect();
            let p = rqs_params_per_dim(blk.n_bins);

            let mut y_trans = vec![0.0_f64; trans.len()];
            for j in 0..trans.len() {
                let (yj, ldj) = rqs_forward_1d(
                    trans[j],
                    &raw_all[j * p..(j + 1) * p],
                    blk.n_bins,
                    blk.bound,
                );
                y_trans[j] = yj;
                total_ld += ldj;
            }
            let mut next_x = Vec::with_capacity(self.dim);
            if blk.swap {
                next_x.extend_from_slice(&y_trans);
                next_x.extend_from_slice(keep);
            } else {
                next_x.extend_from_slice(keep);
                next_x.extend_from_slice(&y_trans);
            }
            x = next_x;
        }

        let h: Vec<f64> = self
            .base_l0
            .forward_f64(cond)
            .into_iter()
            .map(silu_f64)
            .collect();
        let raw = self.base_l1.forward_f64(&h);
        let k = self.n_components;
        let d = self.dim;
        let logits = &raw[..k];
        let lse_pi = log_sum_exp(logits);
        let d_f = d as f64;
        let const_term = match self.base_df {
            Some(df) => {
                lgamma(f64::midpoint(df, d_f))
                    - lgamma(0.5 * df)
                    - 0.5 * d_f * (df * core::f64::consts::PI).ln()
            }
            None => -d_f * HALF_LN_2PI,
        };
        let mut log_c = Vec::with_capacity(k);
        for c in 0..k {
            let mu = &raw[k + c * d..k + (c + 1) * d];
            let rls = &raw[k + k * d + c * d..k + k * d + (c + 1) * d];
            let mut sum_ls = 0.0;
            let mut q = 0.0;
            for j in 0..d {
                let ls = f64::from(GMM_LOG_STD_MID)
                    + f64::from(GMM_LOG_STD_HALF) * (rls[j] / f64::from(GMM_LOG_STD_HALF)).tanh();
                let e = (x[j] - mu[j]) * (-ls).exp();
                sum_ls += ls;
                q += e * e;
            }
            let kern = match self.base_df {
                Some(df) => -0.5 * (df + d_f) * (1.0 + q / df).ln(),
                None => -0.5 * q,
            };
            log_c.push((logits[c] - lse_pi) + const_term - sum_ls + kern);
        }
        log_sum_exp(&log_c) + total_ld
    }

    /// CPU `f32` intrinsic reference `log q(u | cond)` used to calibrate `3 * |CPU32 - CPU64|` parity tolerance.
    #[must_use]
    pub fn log_prob_u_cpu_f32(&self, u: &[f32], cond: &[f32]) -> f64 {
        let mut x = u.to_vec();
        let mut total_ld = 0.0_f32;
        for blk in &self.blocks {
            let (keep, trans) = if blk.swap {
                (&x[blk.dim_a..], &x[..blk.dim_a])
            } else {
                (&x[..blk.dim_a], &x[blk.dim_a..])
            };
            let mut inp = Vec::with_capacity(keep.len() + cond.len());
            inp.extend_from_slice(keep);
            inp.extend_from_slice(cond);
            let h0: Vec<f32> = blk.l0.forward_f32(&inp).into_iter().map(silu_f32).collect();
            let h1_pre = blk.l1.forward_f32(&h0);
            let h1: Vec<f32> = h1_pre
                .iter()
                .zip(h0.iter())
                .map(|(&a, &b)| silu_f32(a) + b)
                .collect();
            let raw_all: Vec<f32> = blk
                .l2
                .forward_f32(&h1)
                .into_iter()
                .map(|v| 0.1 * v)
                .collect();
            let p = rqs_params_per_dim(blk.n_bins);
            let mut y_trans = vec![0.0_f32; trans.len()];
            for j in 0..trans.len() {
                let raw_slice = &raw_all[j * p..(j + 1) * p];
                let (yj, ldj) =
                    rqs_forward_1d_f32(trans[j], raw_slice, blk.n_bins, blk.bound as f32);
                y_trans[j] = yj;
                total_ld += ldj;
            }
            let mut next_x = Vec::with_capacity(self.dim);
            if blk.swap {
                next_x.extend_from_slice(&y_trans);
                next_x.extend_from_slice(keep);
            } else {
                next_x.extend_from_slice(keep);
                next_x.extend_from_slice(&y_trans);
            }
            x = next_x;
        }
        let h: Vec<f32> = self
            .base_l0
            .forward_f32(cond)
            .into_iter()
            .map(silu_f32)
            .collect();
        let raw = self.base_l1.forward_f32(&h);
        let k = self.n_components;
        let d = self.dim;
        let lse_f32 = |xs: &[f32]| -> f32 {
            let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if !m.is_finite() {
                return m;
            }
            let sum: f32 = xs.iter().map(|&v| (v - m).exp()).sum();
            m + sum.ln()
        };
        let lse_pi = lse_f32(&raw[..k]);
        let d_f = d as f64;
        let const_term = match self.base_df {
            Some(df) => {
                (lgamma(f64::midpoint(df, d_f))
                    - lgamma(0.5 * df)
                    - 0.5 * d_f * (df * core::f64::consts::PI).ln()) as f32
            }
            None => -(d_f * HALF_LN_2PI) as f32,
        };
        let mut log_c = Vec::with_capacity(k);
        for c in 0..k {
            let mu = &raw[k + c * d..k + (c + 1) * d];
            let rls = &raw[k + k * d + c * d..k + k * d + (c + 1) * d];
            let mut sum_ls = 0.0_f32;
            let mut q = 0.0_f32;
            for j in 0..d {
                let ls = GMM_LOG_STD_MID + GMM_LOG_STD_HALF * (rls[j] / GMM_LOG_STD_HALF).tanh();
                let e = (x[j] - mu[j]) * (-ls).exp();
                sum_ls += ls;
                q += e * e;
            }
            let kern = match self.base_df {
                Some(df) => -0.5 * (df as f32 + d as f32) * (1.0 + q / (df as f32)).ln(),
                None => -0.5 * q,
            };
            log_c.push((raw[c] - lse_pi) + const_term - sum_ls + kern);
        }
        f64::from(lse_f32(&log_c) + total_ld)
    }

    /// Exact pure-Rust CPU `f64` inverse draw `u ~ q(u | cond)` via `rqs_inverse_1d`.
    #[must_use]
    pub fn sample_u_f64(&self, cond: &[f64], rng: &mut Substream) -> Vec<f64> {
        let h: Vec<f64> = self
            .base_l0
            .forward_f64(cond)
            .into_iter()
            .map(silu_f64)
            .collect();
        let raw = self.base_l1.forward_f64(&h);
        let k = self.n_components;
        let d = self.dim;
        let logits = &raw[..k];
        let lse_pi = log_sum_exp(logits);

        // Categorical draw over mixture components
        let u_cat = rng.uniform_f64();
        let mut cdf = 0.0_f64;
        let mut comp = k - 1;
        for (c, &lg) in logits.iter().enumerate() {
            cdf += (lg - lse_pi).exp();
            if u_cat <= cdf {
                comp = c;
                break;
            }
        }

        let mu = &raw[k + comp * d..k + (comp + 1) * d];
        let rls = &raw[k + k * d + comp * d..k + k * d + (comp + 1) * d];
        let scale_t = match self.base_df {
            Some(df) => {
                let chi2 = sample_chi2_f64(df, rng).max(1e-12);
                (df / chi2).sqrt()
            }
            None => 1.0_f64,
        };
        let mut x = vec![0.0_f64; d];
        for j in 0..d {
            let ls = f64::from(GMM_LOG_STD_MID)
                + f64::from(GMM_LOG_STD_HALF) * (rls[j] / f64::from(GMM_LOG_STD_HALF)).tanh();
            x[j] = mu[j] + ls.exp() * scale_t * rng.normal_f64();
        }

        // Exact inverse pass through coupling blocks in reverse order
        for blk in self.blocks.iter().rev() {
            let (keep, trans) = if blk.swap {
                (&x[blk.dim_a..], &x[..blk.dim_a])
            } else {
                (&x[..blk.dim_a], &x[blk.dim_a..])
            };
            let mut inp = Vec::with_capacity(keep.len() + cond.len());
            inp.extend_from_slice(keep);
            inp.extend_from_slice(cond);
            let h0: Vec<f64> = blk.l0.forward_f64(&inp).into_iter().map(silu_f64).collect();
            let h1_pre = blk.l1.forward_f64(&h0);
            let h1: Vec<f64> = h1_pre
                .iter()
                .zip(h0.iter())
                .map(|(&a, &b)| silu_f64(a) + b)
                .collect();
            let raw_all: Vec<f64> = blk
                .l2
                .forward_f64(&h1)
                .into_iter()
                .map(|v| 0.1 * v)
                .collect();
            let p = rqs_params_per_dim(blk.n_bins);
            let mut u_trans = vec![0.0_f64; trans.len()];
            for j in 0..trans.len() {
                let (uj, _) = rqs_inverse_1d(
                    trans[j],
                    &raw_all[j * p..(j + 1) * p],
                    blk.n_bins,
                    blk.bound,
                );
                u_trans[j] = uj;
            }
            let mut prev_x = Vec::with_capacity(self.dim);
            if blk.swap {
                prev_x.extend_from_slice(&u_trans);
                prev_x.extend_from_slice(keep);
            } else {
                prev_x.extend_from_slice(keep);
                prev_x.extend_from_slice(&u_trans);
            }
            x = prev_x;
        }
        x
    }

    /// Build `SbiDagFlowRef`-compliant bipartite coupling visit descriptors for `.numsbi/v1`.
    #[must_use]
    pub fn coupling_visits(&self) -> Vec<CouplingVisitSpec> {
        self.blocks
            .iter()
            .map(|blk| {
                let mut mask = vec![false; self.dim];
                if blk.swap {
                    for m in &mut mask[..blk.dim_a] {
                        *m = true;
                    }
                } else {
                    for m in &mut mask[blk.dim_a..] {
                        *m = true;
                    }
                }
                let mut edges = Vec::new();
                for (src, &src_trans) in mask.iter().enumerate() {
                    if !src_trans {
                        for (dst, &dst_trans) in mask.iter().enumerate() {
                            if dst_trans {
                                edges.push((src, dst));
                            }
                        }
                    }
                }
                CouplingVisitSpec { mask, edges }
            })
            .collect()
    }

    /// Serialize all flow weights into backend-agnostic `f64` [`NamedTensorBlob`]s for `.numsbi/v1`.
    #[must_use]
    pub fn to_named_tensor_blobs(&self) -> Vec<NamedTensorBlob> {
        let mut blobs = Vec::with_capacity(self.blocks.len() * 6 + 4);
        for (i, blk) in self.blocks.iter().enumerate() {
            for (tag, lin) in [("l0", &blk.l0), ("l1", &blk.l1), ("l2", &blk.l2)] {
                blobs.push(NamedTensorBlob {
                    name: format!("blocks.{i}.{tag}.weight"),
                    shape: vec![lin.in_dim, lin.out_dim],
                    data: lin.weight.clone(),
                });
                blobs.push(NamedTensorBlob {
                    name: format!("blocks.{i}.{tag}.bias"),
                    shape: vec![lin.out_dim],
                    data: lin.bias.clone(),
                });
            }
        }
        for (tag, lin) in [("l0", &self.base_l0), ("l1", &self.base_l1)] {
            blobs.push(NamedTensorBlob {
                name: format!("base.{tag}.weight"),
                shape: vec![lin.in_dim, lin.out_dim],
                data: lin.weight.clone(),
            });
            blobs.push(NamedTensorBlob {
                name: format!("base.{tag}.bias"),
                shape: vec![lin.out_dim],
                data: lin.bias.clone(),
            });
        }
        blobs
    }
}

/// Exact Marsaglia-Tsang `Chi2(df) = 2 * Gamma(df / 2, 1)` sampler for any `df > 0`.
fn sample_chi2_f64(df: f64, rng: &mut Substream) -> f64 {
    let alpha = 0.5 * df.max(1e-6);
    2.0 * sample_gamma_unit_f64(alpha, rng)
}

fn sample_gamma_unit_f64(alpha: f64, rng: &mut Substream) -> f64 {
    if alpha < 1.0 {
        let g = sample_gamma_unit_f64(alpha + 1.0, rng);
        let u = rng.uniform_f64().clamp(1e-15, 1.0);
        return g * u.powf(1.0 / alpha);
    }
    let d = alpha - 1.0 / 3.0;
    let c = (1.0 / (9.0 * d)).sqrt();
    loop {
        let z = rng.normal_f64();
        let v_cbrt = 1.0 + c * z;
        if v_cbrt <= 0.0 {
            continue;
        }
        let v = v_cbrt * v_cbrt * v_cbrt;
        let u = rng.uniform_f64().clamp(1e-15, 1.0);
        if u < 1.0 - 0.0331 * z * z * z * z {
            return d * v;
        }
        if u.ln() < 0.5 * z * z + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};
    use numenomics_sbi::prism::artifact_v1::{ArtifactCapability, TrainBackendKind};
    use numenomics_sbi::rqs_ref::rqs_backward_1d;

    use super::*;
    use crate::parity::{
        build_grad_parity_receipt, build_log_density_parity_evidence, receipts_pass_contract,
    };

    /// Measure per-operation VJP parity on `ad_dev` for both RQS spline transform and dense matmul
    /// against exact CPU `f64` reference gradients.
    fn measure_op_family_vjp_parity(ad_dev: &Device) -> (Vec<f64>, Vec<f64>) {
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4F50_564A, 0);
        let n_bins = 6_usize;
        let bound = 5.0_f32;
        let p = rqs_params_per_dim(n_bins);
        let batch = 4_usize;
        let dim = 2_usize;

        let x_v: Vec<f32> = (0..batch * dim)
            .map(|_| (1.5 * rng.normal_f64()).clamp(-4.2, 4.2) as f32)
            .collect();
        let raw_v: Vec<f32> = (0..batch * dim * p)
            .map(|_| (0.35 * rng.normal_f64()) as f32)
            .collect();

        let x_t = Tensor::<1>::from_floats(x_v.as_slice(), ad_dev)
            .reshape([batch, dim])
            .require_grad();
        let raw_t = Tensor::<1>::from_floats(raw_v.as_slice(), ad_dev)
            .reshape([batch, dim, p])
            .require_grad();
        let (y_t, ld_t) = rqs_forward_burn(x_t.clone(), raw_t.clone(), n_bins, bound);
        let loss = (y_t.mul_scalar(0.7) - ld_t.mul_scalar(1.3)).sum();
        let grads = loss.backward();
        let gx: Vec<f32> = x_t.grad(&grads).unwrap().into_data().try_to_vec().unwrap();
        let graw: Vec<f32> = raw_t
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();

        let mut gpu_grads = Vec::with_capacity(gx.len() + graw.len() + 16);
        let mut ref_grads = Vec::with_capacity(gx.len() + graw.len() + 16);
        let mut graw_ref = vec![0.0_f64; p];
        for idx in 0..(batch * dim) {
            let raw64: Vec<f64> = raw_v[idx * p..(idx + 1) * p]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let gx_ref = rqs_backward_1d(
                f64::from(x_v[idx]),
                &raw64,
                n_bins,
                f64::from(bound),
                0.7,
                -1.3,
                &mut graw_ref,
            );
            gpu_grads.push(f64::from(gx[idx]));
            ref_grads.push(gx_ref);
            for k in 0..p {
                gpu_grads.push(f64::from(graw[idx * p + k]));
                ref_grads.push(graw_ref[k]);
            }
        }

        // Dense matmul VJP check (`d sum((A @ B) * C) / dA = C @ B^T`)
        let a_v: Vec<f32> = (0..16).map(|_| rng.normal_f64() as f32).collect();
        let b_v: Vec<f32> = (0..16).map(|_| rng.normal_f64() as f32).collect();
        let c_v: Vec<f32> = (0..16).map(|_| rng.normal_f64() as f32).collect();
        let a_t = Tensor::<1>::from_floats(a_v.as_slice(), ad_dev)
            .reshape([4, 4])
            .require_grad();
        let b_t = Tensor::<1>::from_floats(b_v.as_slice(), ad_dev).reshape([4, 4]);
        let c_t = Tensor::<1>::from_floats(c_v.as_slice(), ad_dev).reshape([4, 4]);
        let mm_loss = (a_t.clone().matmul(b_t) * c_t).sum();
        let mm_grads = mm_loss.backward();
        let ga: Vec<f32> = a_t
            .grad(&mm_grads)
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();
        for i in 0..4 {
            for k in 0..4 {
                let mut ref_ik = 0.0_f64;
                for j in 0..4 {
                    ref_ik += f64::from(c_v[i * 4 + j]) * f64::from(b_v[k * 4 + j]);
                }
                gpu_grads.push(f64::from(ga[i * 4 + k]));
                ref_grads.push(ref_ik);
            }
        }
        (gpu_grads, ref_grads)
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn gmm_coupling_flow_trains_inverts_and_passes_numsbi_v1_parity_contract() {
        let dim = 4_usize;
        let cond_dim = 4_usize;
        let n_train = 192_usize;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4743_4601, 0);

        let mut train_u = Vec::with_capacity(n_train * dim);
        let mut train_s = Vec::with_capacity(n_train * cond_dim);
        for _ in 0..n_train {
            let s0 = rng.normal_f64();
            let s1 = rng.normal_f64();
            let s2 = rng.normal_f64();
            let s3 = rng.normal_f64();
            train_s.extend_from_slice(&[s0 as f32, s1 as f32, s2 as f32, s3 as f32]);
            let sign = if rng.normal_f64() >= 0.0 { 1.0 } else { -1.0 };
            let u0 = sign * (1.2 + 0.3 * s0) + 0.25 * rng.normal_f64();
            let u1 = sign * (0.8 - 0.2 * s1) + 0.25 * rng.normal_f64();
            let u2 = 0.6 * s2 + 0.4 * rng.normal_f64();
            let u3 = -0.5 * s3 + 0.3 * u2 + 0.35 * rng.normal_f64();
            train_u.extend_from_slice(&[u0 as f32, u1 as f32, u2 as f32, u3 as f32]);
        }

        let cfg = GmmCouplingConfig {
            dim,
            cond_dim,
            n_blocks: 4,
            n_bins: 8,
            bound: 5.0,
            hidden_dim: 32,
            n_components: 4,
            base_df: Some(7.0),
            epochs: 12,
            batch_size: 64,
            learning_rate: 5e-3,
            weight_decay: 1e-3,
            cautious_weight_decay: true,
        };
        #[allow(deprecated)]
        let device = Device::ndarray();
        let (model, report) = fit_gmm_coupling_flow(&cfg, &train_u, &train_s, n_train, &device);
        assert!(
            report.final_nll < report.initial_nll,
            "expected NLL decrease: init={} final={}",
            report.initial_nll,
            report.final_nll
        );

        let n_probe = 64_usize;
        let ad_dev = device.clone().autodiff();
        let u_probe =
            Tensor::<1>::from_floats(&train_u[..n_probe * dim], &ad_dev).reshape([n_probe, dim]);
        let s_probe = Tensor::<1>::from_floats(&train_s[..n_probe * cond_dim], &ad_dev)
            .reshape([n_probe, cond_dim]);
        let (z_p, ld_fwd) = model.forward_flow(u_probe.clone(), s_probe.clone());
        let (u_rt, ld_inv) = model.inverse_flow(z_p, s_probe.clone());
        let u_rt_v: Vec<f32> = u_rt.into_data().try_to_vec().unwrap();
        let ld_sum: Vec<f32> = (ld_fwd + ld_inv).into_data().try_to_vec().unwrap();
        for i in 0..(n_probe * dim) {
            assert!(
                (u_rt_v[i] - train_u[i]).abs() < 2e-3,
                "roundtrip u[{i}] mismatch: {} vs {}",
                u_rt_v[i],
                train_u[i]
            );
        }
        for (i, &s) in ld_sum.iter().enumerate() {
            assert!(s.abs() < 2e-3, "log_det roundtrip[{i}]={s}");
        }

        let snap = model.export_cpu_snapshot();
        assert!(snap.all_weights_finite());

        let burn_lp: Vec<f64> = model
            .log_prob_u(u_probe, s_probe)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        let mut cpu64_lp = Vec::with_capacity(n_probe);
        let mut cpu32_lp = Vec::with_capacity(n_probe);
        for i in 0..n_probe {
            let ui64: Vec<f64> = train_u[i * dim..(i + 1) * dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let si64: Vec<f64> = train_s[i * cond_dim..(i + 1) * cond_dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            cpu64_lp.push(snap.log_prob_u_f64(&ui64, &si64));
            cpu32_lp.push(snap.log_prob_u_cpu_f32(
                &train_u[i * dim..(i + 1) * dim],
                &train_s[i * cond_dim..(i + 1) * cond_dim],
            ));
        }

        let parity = build_log_density_parity_evidence(&burn_lp, &cpu32_lp, &cpu64_lp);

        let u0_t = Tensor::<1>::from_floats(&train_u[..dim], &ad_dev)
            .reshape([1, dim])
            .require_grad();
        let s0_t = Tensor::<1>::from_floats(&train_s[..cond_dim], &ad_dev).reshape([1, cond_dim]);
        let lp0 = model.log_prob_u(u0_t.clone(), s0_t).sum();
        let g = lp0.backward();
        let burn_du: Vec<f64> = u0_t
            .grad(&g)
            .expect("u0 grad")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        let u0_64: Vec<f64> = train_u[..dim].iter().map(|&v| f64::from(v)).collect();
        let s0_64: Vec<f64> = train_s[..cond_dim].iter().map(|&v| f64::from(v)).collect();
        let eps = 1e-5;
        let mut fd_du = Vec::with_capacity(dim);
        for j in 0..dim {
            let mut up = u0_64.clone();
            let mut um = u0_64.clone();
            up[j] += eps;
            um[j] -= eps;
            fd_du.push(
                (snap.log_prob_u_f64(&up, &s0_64) - snap.log_prob_u_f64(&um, &s0_64)) / (2.0 * eps),
            );
        }
        let (op_gpu, op_ref) = measure_op_family_vjp_parity(&ad_dev);
        let grad_rec = build_grad_parity_receipt(
            "burn-ndarray-0.22.1",
            &op_gpu,
            &op_ref,
            &burn_du,
            &fd_du,
            5e-3,
        );

        assert!(
            receipts_pass_contract(
                TrainBackendKind::BurnNdarrayF32,
                ArtifactCapability::NormalizedPosterior,
                &parity,
                &grad_rec,
            ),
            "parity={parity:?} grad_rec={grad_rec:?}"
        );
    }

    #[cfg(any(feature = "wgpu", feature = "cuda"))]
    fn run_gmm_coupling_gpu_parity_test(
        device: Device,
        backend_kind: TrainBackendKind,
        driver_label: &str,
    ) {
        let dim = 4_usize;
        let cond_dim = 4_usize;
        let n_train = 128_usize;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x5747_5055, 0);
        let mut train_u = Vec::with_capacity(n_train * dim);
        let mut train_s = Vec::with_capacity(n_train * cond_dim);
        for _ in 0..n_train {
            let s0 = rng.normal_f64();
            let s1 = rng.normal_f64();
            let s2 = rng.normal_f64();
            let s3 = rng.normal_f64();
            train_s.extend_from_slice(&[s0 as f32, s1 as f32, s2 as f32, s3 as f32]);
            let sign = if rng.normal_f64() >= 0.0 { 1.0 } else { -1.0 };
            train_u.extend_from_slice(&[
                (sign * (1.1 + 0.3 * s0) + 0.25 * rng.normal_f64()) as f32,
                (sign * (0.7 - 0.2 * s1) + 0.25 * rng.normal_f64()) as f32,
                (0.5 * s2 + 0.35 * rng.normal_f64()) as f32,
                (-0.4 * s3 + 0.35 * rng.normal_f64()) as f32,
            ]);
        }

        let cfg = GmmCouplingConfig {
            dim,
            cond_dim,
            n_blocks: 2,
            n_bins: 6,
            bound: 5.0,
            hidden_dim: 24,
            n_components: 4,
            base_df: Some(7.0),
            epochs: 6,
            batch_size: 64,
            learning_rate: 5e-3,
            weight_decay: 1e-3,
            cautious_weight_decay: true,
        };
        let (model, report) = fit_gmm_coupling_flow(&cfg, &train_u, &train_s, n_train, &device);
        assert!(report.final_nll.is_finite() && report.final_nll <= report.initial_nll + 0.1);

        let n_probe = 64_usize;
        let ad_dev = device.clone().autodiff();
        let u_probe =
            Tensor::<1>::from_floats(&train_u[..n_probe * dim], &ad_dev).reshape([n_probe, dim]);
        let s_probe = Tensor::<1>::from_floats(&train_s[..n_probe * cond_dim], &ad_dev)
            .reshape([n_probe, cond_dim]);
        let snap = model.export_cpu_snapshot();
        assert!(snap.all_weights_finite());

        let gpu_lp: Vec<f64> = model
            .log_prob_u(u_probe, s_probe)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        let mut cpu64_lp = Vec::with_capacity(n_probe);
        let mut cpu32_lp = Vec::with_capacity(n_probe);
        for i in 0..n_probe {
            let ui64: Vec<f64> = train_u[i * dim..(i + 1) * dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let si64: Vec<f64> = train_s[i * cond_dim..(i + 1) * cond_dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            cpu64_lp.push(snap.log_prob_u_f64(&ui64, &si64));
            cpu32_lp.push(snap.log_prob_u_cpu_f32(
                &train_u[i * dim..(i + 1) * dim],
                &train_s[i * cond_dim..(i + 1) * cond_dim],
            ));
        }
        let parity = build_log_density_parity_evidence(&gpu_lp, &cpu32_lp, &cpu64_lp);

        // Measure genuine backward gradient parity (`d(-log q)/du` GPU autodiff vs CPU f64 FD)
        // on a mini-batch so backend matmul/spline gradient regressions (e.g. TF32 drift) are caught.
        let n_grad = 8_usize;
        let u_grad_in = Tensor::<1>::from_floats(&train_u[..n_grad * dim], &ad_dev)
            .reshape([n_grad, dim])
            .require_grad();
        let s_grad_in = Tensor::<1>::from_floats(&train_s[..n_grad * cond_dim], &ad_dev)
            .reshape([n_grad, cond_dim]);
        let loss_g = model.log_prob_u(u_grad_in.clone(), s_grad_in).neg().sum();
        let grads = loss_g.backward();
        let gpu_du: Vec<f64> = u_grad_in
            .grad(&grads)
            .expect("missing dL/du gradient")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        let eps = 1e-5_f64;
        let mut cpu64_du = Vec::with_capacity(n_grad * dim);
        for i in 0..n_grad {
            let mut ui64: Vec<f64> = train_u[i * dim..(i + 1) * dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let si64: Vec<f64> = train_s[i * cond_dim..(i + 1) * cond_dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            for j in 0..dim {
                let orig = ui64[j];
                ui64[j] = orig + eps;
                let lp_p = snap.log_prob_u_f64(&ui64, &si64);
                ui64[j] = orig - eps;
                let lp_m = snap.log_prob_u_f64(&ui64, &si64);
                ui64[j] = orig;
                cpu64_du.push(-(lp_p - lp_m) / (2.0 * eps));
            }
        }
        let (op_gpu, op_ref) = measure_op_family_vjp_parity(&ad_dev);
        let grad_rec =
            build_grad_parity_receipt(driver_label, &op_gpu, &op_ref, &gpu_du, &cpu64_du, 1e-2);
        assert!(
            receipts_pass_contract(
                backend_kind,
                ArtifactCapability::NormalizedPosterior,
                &parity,
                &grad_rec,
            ),
            "{driver_label} parity failed: parity={parity:?} grad_rec={grad_rec:?}"
        );
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn gmm_coupling_flow_trains_and_passes_parity_on_wgpu_vulkan() {
        run_gmm_coupling_gpu_parity_test(
            Device::wgpu(Default::default()),
            TrainBackendKind::BurnWgpuVulkan,
            "burn-wgpu-0.22.1",
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gmm_coupling_flow_trains_and_passes_parity_on_cuda() {
        run_gmm_coupling_gpu_parity_test(
            Device::cuda(0),
            TrainBackendKind::BurnCuda,
            "burn-cuda-0.22.1",
        );
    }

    #[test]
    fn batched_rqs_coupling_ensemble_roundtrips_trains_and_matches_cpu_f64() {
        let dev = Device::default().autodiff();
        let cfg = GmmCouplingConfig {
            dim: 4,
            cond_dim: 4,
            n_blocks: 2,
            n_bins: 6,
            bound: 5.0,
            hidden_dim: 24,
            n_components: 3,
            base_df: Some(7.0),
            epochs: 4,
            batch_size: 16,
            learning_rate: 3e-3,
            weight_decay: 1e-3,
            cautious_weight_decay: true,
        };
        let m = 2usize;
        let batch = 8usize;
        let mut ens = BatchedRqsCouplingEnsemble::new(&cfg, m, 2027_0102, &dev);
        let mut optim = AdamWConfig::new()
            .with_weight_decay(1e-3)
            .with_cautious_weight_decay(true)
            .init();

        let u_vals: Vec<f32> = (0..(batch * cfg.dim))
            .map(|i| ((i as f32 + 1.0) * 0.43).sin())
            .collect();
        let c_vals: Vec<f32> = (0..(batch * cfg.cond_dim))
            .map(|i| ((i as f32 + 2.0) * 0.61).cos())
            .collect();
        let u_m = Tensor::<1>::from_floats(u_vals.as_slice(), &dev)
            .reshape([1, batch, cfg.dim])
            .expand([m, batch, cfg.dim]);
        let c_m = Tensor::<1>::from_floats(c_vals.as_slice(), &dev)
            .reshape([1, batch, cfg.cond_dim])
            .expand([m, batch, cfg.cond_dim]);

        let loss0: f32 = ens
            .log_prob_members(u_m.clone(), c_m.clone())
            .mean_dim(1)
            .sum()
            .neg()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        for _ in 0..6 {
            let loss = ens
                .log_prob_members(u_m.clone(), c_m.clone())
                .mean_dim(1)
                .sum()
                .neg();
            let grads = GradientsParams::from_grads(loss.backward(), &ens);
            ens = optim.step(3e-3, ens, grads);
        }
        let loss1: f32 = ens
            .log_prob_members(u_m.clone(), c_m.clone())
            .mean_dim(1)
            .sum()
            .neg()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(loss1 < loss0, "expected NLL decrease: {loss0} -> {loss1}");

        // Exact forward/inverse roundtrip across all M members
        let (z_m, ld_f) = ens.forward_members(u_m.clone(), c_m.clone());
        let (u_rt, ld_i) = ens.inverse_members(z_m, c_m);
        let u_orig: Vec<f32> = u_m.into_data().try_to_vec().unwrap();
        let u_rec: Vec<f32> = u_rt.into_data().try_to_vec().unwrap();
        let ld_sum: Vec<f32> = (ld_f + ld_i).into_data().try_to_vec().unwrap();
        let max_rt = u_orig
            .iter()
            .zip(u_rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_ld = ld_sum.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(max_rt < 2e-3, "RQS ensemble roundtrip err: {max_rt}");
        assert!(max_ld < 2e-3, "RQS ensemble ld roundtrip err: {max_ld}");

        // Exact Burn stacked vs CPU f64 parity (including exact zero-weight member exclusion)
        let snaps = ens.export_cpu_snapshots();
        let u2 = Tensor::<1>::from_floats(u_vals.as_slice(), &dev).reshape([batch, cfg.dim]);
        let c2 = Tensor::<1>::from_floats(c_vals.as_slice(), &dev).reshape([batch, cfg.cond_dim]);
        let burn_lp: Vec<f32> = ens
            .log_prob_stacked(u2, c2, &[1.0_f32, 0.0_f32])
            .into_data()
            .try_to_vec()
            .unwrap();
        for b in 0..batch {
            let ub: Vec<f64> = u_vals[b * cfg.dim..(b + 1) * cfg.dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let cb: Vec<f64> = c_vals[b * cfg.cond_dim..(b + 1) * cfg.cond_dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let cpu0 = snaps[0].log_prob_u_f64(&ub, &cb);
            assert!(
                (f64::from(burn_lp[b]) - cpu0).abs() < 2e-3,
                "zero-weight member leaked or parity drifted at row {b}: burn={} cpu0={cpu0}",
                burn_lp[b]
            );
        }
    }
}
