//! Weight-tied Huginn Prelude-Core-Coda Looped Affine Coupling Flow (`HuginnRecurrentFlow`)
//! and Abelian Gilbert-Damped RoPE (`GilbertDampedRope`, `Loxo-Rel` locus).
//!
//! Mirrors `NumenomicsPlan.SbiSpinorNonFmRef` and `NumenomicsPlan.SbiDagFlowRef`:
//! - `HuginnRecurrentFlow` (`ArtifactCapability::NormalizedPosterior`) ties a single residual
//!   core block across `r_depth >= 1` iterations with a post-prelude Zeeman anchor skip
//!   `h <- h + core(h + h_pre)` and `shifted_softplus(asinh(s))` scale conditioning (wide
//!   `[1e-4, 1e3]` safety clamp instead of `tanh`'s tight saturation). Evaluation uses a fixed
//!   configured `eval_depth` (or an optional deterministic caller-supplied depth override) so
//!   sampling and `log_prob` execute the exact same bijection.
//! - `GilbertDampedRope` computes monotonic frequency-dependent decay rates
//!   `lambda_{h,r} = gamma_0[h] + 2 * alpha_g[h] * omega[h,r]` with `n_nope_heads` zero-frequency
//!   heads, and fails closed (`NUMSBI_MODALITY_VIOLATION`) if applied to unordered set modalities
//!   (`ExchangeableSet` / `NestedSet`).

use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu, softplus};
use numenomics_sbi::SbiError;
use numenomics_sbi::prism::ObservationSchema;
use numenomics_sbi::prism::artifact_v1::ArtifactCapability;
use serde::{Deserialize, Serialize};

/// Smooth positive scale `shifted_softplus(asinh(s))` with a wide `[1e-4, 1e3]` safety clamp.
///
/// Maps `s = 0 -> scale = 1.0`, stays strictly positive (`>= 1e-4`), and avoids `tanh`'s tight
/// `[0.135, 7.39]` saturation ceiling while remaining numerically bounded in `f32`.
///
/// Evaluates `asinh(s)` with three branch-safe regimes so both forward values and autodiff
/// backward gradients stay finite (no cancellation at large negative `s`, no `s^2` overflow for
/// `|s| > 1e19`, and smooth non-zero derivative at `s = 0`):
/// - `|s| <= 10`: direct `ln(s + sqrt(s^2 + 1))` (smooth through `s = 0`, exact derivative `1`)
/// - `10 < |s| <= 1000`: `sign(s) * ln(|s| + sqrt(s^2 + 1))`
/// - `|s| > 1000`: `sign(s) * (ln(|s|) + ln(2))`
fn shifted_softplus_asinh(s: Tensor<2>) -> Tensor<2> {
    let abs_s = s.clone().abs();
    let mid_mask = abs_s.clone().lower_equal_elem(10.0_f32);
    let hi_mask = abs_s.clone().greater_elem(1_000.0_f32);

    // Smooth central branch around s = 0 (no abs kink at 0, zero cancellation for |s| <= 10).
    let s_mid = s.clone().clamp(-10.0_f32, 10.0_f32);
    let val_mid = (s_mid.clone() + (s_mid.clone() * s_mid + 1.0_f32).sqrt()).log();

    // Moderate tail branch (10 < |s| <= 1000): strictly positive argument to sqrt/log.
    let abs_med = abs_s.clone().clamp(10.0_f32, 1_000.0_f32);
    let mag_med = (abs_med.clone() + (abs_med.clone() * abs_med + 1.0_f32).sqrt()).log();

    // Extreme tail branch (|s| > 1000): avoids s^2 overflow in f32 (matches asinh to ~2e-7).
    let abs_hi = abs_s.clamp_min(1_000.0_f32);
    let mag_hi = abs_hi.log() + std::f32::consts::LN_2;

    let tail_mag = mag_med.mask_where(hi_mask, mag_hi);
    let is_neg = s.lower_elem(0.0_f32);
    let tail_signed = tail_mag.clone().mask_where(is_neg, tail_mag.neg());
    let asinh_s = tail_signed.mask_where(mid_mask, val_mid);

    // softplus(0) = ln(2); shift by +ln(exp(1)-1) so softplus(0 + shift) = 1.0
    let shift = (1.0_f32.exp() - 1.0_f32).ln();
    softplus(asinh_s + shift, 1.0).clamp(1e-4, 1e3)
}

/// Configuration for [`HuginnRecurrentFlow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HuginnFlowConfig {
    /// Target parameter dimension `D >= 2`.
    pub dim: usize,
    /// Conditioning context dimension `d_ctx >= 1`.
    pub cond_dim: usize,
    /// Weight-tied core hidden width.
    pub hidden_dim: usize,
    /// Number of alternating coupling stages (`>= 2`).
    pub num_stages: usize,
    /// Default deterministic recurrent core depth executed at eval (`>= 1`; callers may supply
    /// a deterministic observation-dependent override via `forward_with_depth`/`inverse_with_depth`).
    pub eval_depth: usize,
}

impl Default for HuginnFlowConfig {
    fn default() -> Self {
        Self {
            dim: 24,
            cond_dim: 32,
            hidden_dim: 128,
            num_stages: 4,
            eval_depth: 3,
        }
    }
}

/// Single alternating affine coupling stage backed by a weight-tied Huginn Prelude-Core-Coda net.
#[derive(Module, Debug)]
struct HuginnCouplingStage {
    prelude: Linear,
    core_fc1: Linear,
    core_fc2: Linear,
    coda_head: Linear,
    skip_cond_head: Linear,
    dim: usize,
    split: usize,
    swap: bool,
}

impl HuginnCouplingStage {
    fn new(dim: usize, cond_dim: usize, hidden: usize, swap: bool, device: &Device) -> Self {
        let split = dim / 2;
        let in_unchanged = if swap { dim - split } else { split };
        let out_transformed = dim - in_unchanged;
        let prelude = LinearConfig::new(in_unchanged + cond_dim, hidden).init(device);
        let core_fc1 = LinearConfig::new(hidden, hidden).init(device);
        let core_fc2 = LinearConfig::new(hidden, hidden)
            .with_initializer(Initializer::Normal {
                mean: 0.0,
                std: 0.02,
            })
            .init(device);
        let coda_head = LinearConfig::new(hidden, 2 * out_transformed)
            .with_initializer(Initializer::Zeros)
            .init(device);
        let skip_cond_head = LinearConfig::new(cond_dim, out_transformed)
            .with_initializer(Initializer::Zeros)
            .init(device);
        Self {
            prelude,
            core_fc1,
            core_fc2,
            coda_head,
            skip_cond_head,
            dim,
            split,
            swap,
        }
    }

    fn compute_scale_shift(
        &self,
        x_keep: Tensor<2>,
        cond: Tensor<2>,
        depth: usize,
    ) -> (Tensor<2>, Tensor<2>) {
        let [batch, _] = x_keep.dims();
        let out_dim = if self.swap {
            self.split
        } else {
            self.dim - self.split
        };
        let inp = Tensor::cat(vec![x_keep, cond.clone()], 1);
        let h_pre = silu(self.prelude.forward(inp));
        let mut h = h_pre.clone();
        for _ in 0..depth.max(1) {
            // Post-prelude Zeeman anchor injection prevents vanishing state across recurrent depth
            let step = self
                .core_fc2
                .forward(silu(self.core_fc1.forward(h.clone() + h_pre.clone())));
            h = h + step;
        }
        let raw = self.coda_head.forward(h);
        let s_raw = raw.clone().slice([0..batch, 0..out_dim]);
        let t_raw = raw.slice([0..batch, out_dim..2 * out_dim]);
        let t_skip = self.skip_cond_head.forward(cond);
        (shifted_softplus_asinh(s_raw), t_raw + t_skip)
    }

    fn forward(&self, x: Tensor<2>, cond: Tensor<2>, depth: usize) -> (Tensor<2>, Tensor<1>) {
        let [batch, _] = x.dims();
        let x0 = x.clone().slice([0..batch, 0..self.split]);
        let x1 = x.slice([0..batch, self.split..self.dim]);
        if !self.swap {
            let (scale, shift) = self.compute_scale_shift(x0.clone(), cond, depth);
            let y1 = x1 * scale.clone() + shift;
            let ld = scale.log().sum_dim(1).squeeze_dim::<1>(1);
            (Tensor::cat(vec![x0, y1], 1), ld)
        } else {
            let (scale, shift) = self.compute_scale_shift(x1.clone(), cond, depth);
            let y0 = x0 * scale.clone() + shift;
            let ld = scale.log().sum_dim(1).squeeze_dim::<1>(1);
            (Tensor::cat(vec![y0, x1], 1), ld)
        }
    }

    fn inverse(&self, y: Tensor<2>, cond: Tensor<2>, depth: usize) -> (Tensor<2>, Tensor<1>) {
        let [batch, _] = y.dims();
        let y0 = y.clone().slice([0..batch, 0..self.split]);
        let y1 = y.slice([0..batch, self.split..self.dim]);
        if !self.swap {
            let (scale, shift) = self.compute_scale_shift(y0.clone(), cond, depth);
            let x1 = (y1 - shift) / scale.clone();
            let ld = scale.log().neg().sum_dim(1).squeeze_dim::<1>(1);
            (Tensor::cat(vec![y0, x1], 1), ld)
        } else {
            let (scale, shift) = self.compute_scale_shift(y1.clone(), cond, depth);
            let x0 = (y0 - shift) / scale.clone();
            let ld = scale.log().neg().sum_dim(1).squeeze_dim::<1>(1);
            (Tensor::cat(vec![x0, y1], 1), ld)
        }
    }
}

/// Weight-tied Huginn Prelude-Core-Coda Looped Affine Coupling Flow (`NormalizedPosterior`).
#[derive(Module, Debug)]
pub struct HuginnRecurrentFlow {
    stages: Vec<HuginnCouplingStage>,
    dim: usize,
    eval_depth: usize,
}

impl HuginnRecurrentFlow {
    /// Construct a new [`HuginnRecurrentFlow`] initialized to the identity map.
    ///
    /// # Panics
    /// Panics if `cfg.dim < 2`, `cfg.cond_dim == 0`, `cfg.num_stages < 2`, or `cfg.eval_depth == 0`.
    #[must_use]
    pub fn new(cfg: &HuginnFlowConfig, device: &Device) -> Self {
        assert!(cfg.dim >= 2, "HuginnRecurrentFlow requires dim >= 2");
        assert!(cfg.cond_dim >= 1, "cond_dim must be >= 1");
        assert!(cfg.num_stages >= 2, "num_stages must be >= 2");
        assert!(cfg.eval_depth >= 1, "eval_depth must be >= 1");
        let h = cfg.hidden_dim.max(8);
        let stages = (0..cfg.num_stages)
            .map(|idx| HuginnCouplingStage::new(cfg.dim, cfg.cond_dim, h, idx % 2 == 1, device))
            .collect();
        Self {
            stages,
            dim: cfg.dim,
            eval_depth: cfg.eval_depth,
        }
    }

    /// Declared capability (`NormalizedPosterior`).
    #[must_use]
    pub const fn capability(&self) -> ArtifactCapability {
        ArtifactCapability::NormalizedPosterior
    }

    /// Forward mapping `x -> z` with deterministic depth `depth_override.unwrap_or(self.eval_depth)`.
    #[must_use]
    pub fn forward_with_depth(
        &self,
        x: Tensor<2>,
        cond: Tensor<2>,
        depth_override: Option<usize>,
    ) -> (Tensor<2>, Tensor<1>) {
        let [batch, d] = x.dims();
        assert_eq!(d, self.dim, "HuginnRecurrentFlow dim mismatch");
        let depth = depth_override.unwrap_or(self.eval_depth).max(1);
        let mut h = x;
        let mut total_ld = Tensor::<1>::zeros([batch], &h.device());
        for stage in &self.stages {
            let (next, ld) = stage.forward(h, cond.clone(), depth);
            h = next;
            total_ld = total_ld + ld;
        }
        (h, total_ld)
    }

    /// Exact inverse mapping `z -> x` using the deterministic eval depth (or explicit matching depth).
    #[must_use]
    pub fn inverse_with_depth(
        &self,
        z: Tensor<2>,
        cond: Tensor<2>,
        depth_override: Option<usize>,
    ) -> (Tensor<2>, Tensor<1>) {
        let [batch, d] = z.dims();
        assert_eq!(d, self.dim, "HuginnRecurrentFlow dim mismatch");
        let depth = depth_override.unwrap_or(self.eval_depth).max(1);
        let mut h = z;
        let mut total_ld = Tensor::<1>::zeros([batch], &h.device());
        for stage in self.stages.iter().rev() {
            let (next, ld) = stage.inverse(h, cond.clone(), depth);
            h = next;
            total_ld = total_ld + ld;
        }
        (h, total_ld)
    }

    /// Exact normalized `log q(x | cond)` under standard Gaussian base `N(0, I_D)` at `eval_depth`.
    #[must_use]
    pub fn log_prob(&self, x: Tensor<2>, cond: Tensor<2>) -> Tensor<1> {
        let (z, ld) = self.forward_with_depth(x, cond, None);
        let quad = (z.clone() * z).sum_dim(1).squeeze_dim::<1>(1);
        let c = (self.dim as f32) * (2.0 * std::f32::consts::PI).ln();
        (quad + c) * (-0.5) + ld
    }
}

/// Configuration for Abelian Gilbert-Damped RoPE (`Loxo-Rel` locus) strictly for `Sequence1D`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GilbertDampedRopeConfig {
    /// Total number of attention heads `H >= 1`.
    pub num_heads: usize,
    /// Number of leading zero-frequency NoPE heads (`0 <= n_nope_heads <= num_heads`).
    pub n_nope_heads: usize,
    /// Base damping `Gamma_0 >= 0` applied across damped heads.
    pub gamma_0: f64,
    /// Gilbert damping coefficient `alpha_G >= 0` coupling decay to rotary frequency `Omega_{h,r}`.
    pub alpha_gilbert: f64,
    /// Representative frequency scale `Omega_base > 0`.
    pub omega_base: f64,
}

impl Default for GilbertDampedRopeConfig {
    fn default() -> Self {
        Self {
            num_heads: 4,
            n_nope_heads: 1,
            gamma_0: 0.02,
            alpha_gilbert: 0.10,
            omega_base: 1.0,
        }
    }
}

/// Abelian Gilbert-Damped RoPE relative-distance bias matrix builder (`Sequence1D`-only).
#[derive(Clone, Debug, PartialEq)]
pub struct GilbertDampedRope {
    /// Per-head decay rates `lambda_h = gamma_0 + 2 * alpha_G * omega_h` (`0.0` on NoPE heads).
    pub head_lambdas: Vec<f64>,
    /// Per-head representative frequencies `omega_h` (`0.0` on NoPE heads).
    pub head_omegas: Vec<f64>,
}

impl GilbertDampedRope {
    /// Validate config and construct monotonic `Loxo-Rel` decay rates `lambda_h >= 0`.
    ///
    /// # Errors
    /// Returns [`SbiError`] if `num_heads == 0`, `n_nope_heads > num_heads`, or parameters are
    /// negative/non-finite.
    pub fn new(cfg: &GilbertDampedRopeConfig) -> Result<Self, SbiError> {
        if cfg.num_heads == 0 || cfg.n_nope_heads > cfg.num_heads {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "invalid GilbertDampedRopeConfig (num_heads={}, n_nope_heads={})",
                    cfg.num_heads, cfg.n_nope_heads
                ),
            });
        }
        if !cfg.gamma_0.is_finite()
            || cfg.gamma_0 < 0.0
            || !cfg.alpha_gilbert.is_finite()
            || cfg.alpha_gilbert < 0.0
            || !cfg.omega_base.is_finite()
            || cfg.omega_base <= 0.0
        {
            return Err(SbiError::InvalidConfig {
                detail: "GilbertDampedRope requires finite gamma_0 >= 0, alpha_gilbert >= 0, omega_base > 0".to_owned(),
            });
        }

        let mut head_omegas = Vec::with_capacity(cfg.num_heads);
        let mut head_lambdas = Vec::with_capacity(cfg.num_heads);
        let n_damped = cfg.num_heads - cfg.n_nope_heads;
        for h in 0..cfg.num_heads {
            if h < cfg.n_nope_heads {
                head_omegas.push(0.0);
                head_lambdas.push(0.0);
            } else {
                let rank = (h - cfg.n_nope_heads) as f64;
                let frac = (rank + 1.0) / (n_damped.max(1) as f64);
                let omega = cfg.omega_base * frac;
                let lambda = cfg.gamma_0 + 2.0 * cfg.alpha_gilbert * omega;
                head_omegas.push(omega);
                head_lambdas.push(lambda);
            }
        }
        Ok(Self {
            head_lambdas,
            head_omegas,
        })
    }

    /// Build the `[num_heads, seq_len, seq_len]` negative decay bias tensor `-lambda_h * |i - j|`
    /// strictly guarded to [`ObservationSchema::Sequence1D`].
    ///
    /// # Errors
    /// Returns [`SbiError`] with `NUMSBI_MODALITY_VIOLATION` if called on `ExchangeableSet`,
    /// `NestedSet`, or `DenseVector` (matching `SbiSpinorNonFmRef.setModalityPositionalGuard`).
    pub fn build_bias_for_schema(
        &self,
        schema: &ObservationSchema,
        seq_len: usize,
        device: &Device,
    ) -> Result<Tensor<3>, SbiError> {
        if !matches!(schema, ObservationSchema::Sequence1D { .. }) {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_MODALITY_VIOLATION: GilbertDampedRope positional decay is restricted to Sequence1D, got {schema:?}"
                ),
            });
        }
        if seq_len == 0 {
            return Err(SbiError::InvalidConfig {
                detail: "seq_len must be >= 1".to_owned(),
            });
        }
        let nh = self.head_lambdas.len();
        let mut flat = Vec::with_capacity(nh * seq_len * seq_len);
        for &lam in &self.head_lambdas {
            for i in 0..seq_len {
                for j in 0..seq_len {
                    let dist = i.abs_diff(j) as f64;
                    flat.push((-lam * dist) as f32);
                }
            }
        }
        Ok(Tensor::<1>::from_floats(flat.as_slice(), device).reshape([nh, seq_len, seq_len]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huginn_recurrent_flow_identity_init_and_exact_roundtrip() {
        let dev = Device::default();
        let cfg = HuginnFlowConfig {
            dim: 10,
            cond_dim: 6,
            hidden_dim: 24,
            num_stages: 4,
            eval_depth: 3,
        };
        let flow = HuginnRecurrentFlow::new(&cfg, &dev);
        assert_eq!(flow.capability(), ArtifactCapability::NormalizedPosterior);

        let x_raw: Vec<f32> = (0..40).map(|i| ((i as f32) - 20.0) * 0.1).collect();
        let c_raw: Vec<f32> = (0..24).map(|i| ((i as f32) - 12.0) * 0.05).collect();
        let x = Tensor::<1>::from_floats(x_raw.as_slice(), &dev).reshape([4, 10]);
        let c = Tensor::<1>::from_floats(c_raw.as_slice(), &dev).reshape([4, 6]);

        let (z, ld_fwd) = flow.forward_with_depth(x.clone(), c.clone(), None);
        let (x_rec, ld_inv) = flow.inverse_with_depth(z, c.clone(), None);
        let rec_v: Vec<f32> = x_rec.into_data().try_to_vec().unwrap();
        let fwd_ld: Vec<f32> = ld_fwd.into_data().try_to_vec().unwrap();
        let inv_ld: Vec<f32> = ld_inv.into_data().try_to_vec().unwrap();
        for (a, b) in x_raw.iter().zip(rec_v.iter()) {
            assert!((a - b).abs() < 1e-4, "round-trip error: {a} vs {b}");
        }
        for (a, b) in fwd_ld.iter().zip(inv_ld.iter()) {
            assert!((a + b).abs() < 1e-4, "log-det cancellation: {a} + {b}");
        }
        let lp: Vec<f32> = flow.log_prob(x, c).into_data().try_to_vec().unwrap();
        assert!(lp.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn shifted_softplus_asinh_is_stable_and_has_finite_autodiff_gradients() {
        let dev = Device::default().autodiff();
        let probes = [
            -1.0e25_f32,
            -1.0e5_f32,
            -500.0_f32,
            -5.0_f32,
            0.0_f32,
            5.0_f32,
            500.0_f32,
            1.0e5_f32,
            1.0e25_f32,
        ];
        let s = Tensor::<1>::from_floats(probes.as_slice(), &dev)
            .reshape([1, probes.len()])
            .require_grad();
        let y = shifted_softplus_asinh(s.clone());
        let y_vals: Vec<f32> = y.clone().into_data().try_to_vec().unwrap();
        let grads = y.sum().backward();
        let g_vals: Vec<f32> = s.grad(&grads).unwrap().into_data().try_to_vec().unwrap();

        let shift = (1.0_f64.exp() - 1.0_f64).ln();
        for (idx, (&p, (&yv, &gv))) in probes
            .iter()
            .zip(y_vals.iter().zip(g_vals.iter()))
            .enumerate()
        {
            assert!(
                yv.is_finite(),
                "non-finite output at probe[{idx}]={p}: {yv}"
            );
            assert!(
                gv.is_finite(),
                "non-finite autodiff gradient at probe[{idx}]={p}: {gv}"
            );
            let ref_arg = f64::from(p).asinh() + shift;
            let ref_sp = if ref_arg > 40.0 {
                ref_arg
            } else if ref_arg < -40.0 {
                ref_arg.exp()
            } else {
                ref_arg.exp().ln_1p()
            };
            let ref_clamped = ref_sp.clamp(1e-4, 1e3);
            assert!(
                (f64::from(yv) - ref_clamped).abs() <= 1e-3 * ref_clamped.max(1.0),
                "probe[{idx}]={p}: got {yv}, expected {ref_clamped}"
            );
        }
        // Smooth exact identity point at s = 0: scale = 1.0, d(scale)/ds = 1 - e^{-1} ~= 0.6321
        assert!((y_vals[4] - 1.0).abs() < 1e-5, "y(0)={}", y_vals[4]);
        let expected_g0 = 1.0 - (-1.0_f32).exp();
        assert!(
            (g_vals[4] - expected_g0).abs() < 1e-4,
            "dy/ds(0)={}, expected {expected_g0}",
            g_vals[4]
        );
    }

    #[test]
    fn gilbert_damped_rope_monotonic_and_rejects_set_modalities() {
        let dev = Device::default();
        let rope = GilbertDampedRope::new(&GilbertDampedRopeConfig::default()).unwrap();
        assert_eq!(rope.head_lambdas[0], 0.0); // NoPE head
        for w in rope.head_lambdas.windows(2) {
            assert!(
                w[1] >= w[0],
                "decay rates must be monotonically non-decreasing"
            );
        }
        // Sequence1D succeeds
        let bias = rope
            .build_bias_for_schema(&ObservationSchema::Sequence1D { channels: 2 }, 6, &dev)
            .unwrap();
        assert_eq!(bias.dims(), [4, 6, 6]);
        // ExchangeableSet & NestedSet fail closed with NUMSBI_MODALITY_VIOLATION
        for bad in [
            ObservationSchema::ExchangeableSet { item_dim: 2 },
            ObservationSchema::NestedSet { item_dim: 2 },
            ObservationSchema::DenseVector { dim: 6 },
        ] {
            let err = rope.build_bias_for_schema(&bad, 6, &dev).unwrap_err();
            assert!(err.to_string().contains("NUMSBI_MODALITY_VIOLATION"));
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn huginn_and_gilbert_rope_run_on_wgpu() {
        let dev = Device::default();
        let flow = HuginnRecurrentFlow::new(
            &HuginnFlowConfig {
                dim: 8,
                cond_dim: 4,
                hidden_dim: 16,
                num_stages: 2,
                eval_depth: 2,
            },
            &dev,
        );
        let x = Tensor::<2>::zeros([3, 8], &dev);
        let c = Tensor::<2>::ones([3, 4], &dev);
        let lp: Vec<f32> = flow.log_prob(x, c).into_data().try_to_vec().unwrap();
        assert!(lp.iter().all(|v| v.is_finite()));

        let rope = GilbertDampedRope::new(&GilbertDampedRopeConfig::default()).unwrap();
        let bias = rope
            .build_bias_for_schema(&ObservationSchema::Sequence1D { channels: 1 }, 5, &dev)
            .unwrap();
        let b_v: Vec<f32> = bias.into_data().try_to_vec().unwrap();
        assert!(b_v.iter().all(|v| v.is_finite() && *v <= 0.0));
    }
}
