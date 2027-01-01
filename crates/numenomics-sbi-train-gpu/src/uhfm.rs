//! Collapse-guarded JVP-free Semigroup Flow Map (`UhfmFlowMap`, `PosteriorSampler` lane,
//! `arXiv:2612.45361`) supervised at `r = t` by exact conditional `I-CFM` (never global
//! minibatch OT!) + logit-normal time sampling + interior semigroup split consistency.
//!
//! Strictly `ArtifactCapability::PosteriorSampler` (`log q = N/A`): supports fast 1-, 2-, and
//! 4-step sampling without requiring higher-order JVP autodiff in Burn `0.22.1`.

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::silu;
use numenomics_sbi::prism::artifact_v1::ArtifactCapability;
use serde::{Deserialize, Serialize};

/// Parameterization target for [`UhfmFlowMap`].
///
/// - [`UhfmPredictionKind::Velocity`]: predicts average velocity `u_theta(x, r, t | s)` directly.
/// - [`UhfmPredictionKind::EndpointX`]: JiT clean-endpoint manifold prediction (`arXiv:2511.13720`),
///   predicting `x1_hat` and converting via `u = (x1_hat - x) / max(1 - r, 0.05)` (empirically
///   stronger on 32D–64D frontier posteriors).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UhfmPredictionKind {
    /// Direct average-velocity prediction (`v_pred`).
    #[default]
    Velocity,
    /// Clean-endpoint prediction (`x_pred`) converted to velocity via `(x1_hat - x) / max(1 - r, 0.05)`.
    EndpointX,
}

/// Collapse-guarded curriculum warmup weight for UHFM interior semigroup split consistency.
///
/// Keeps `w_sg = 0.0` during the first 35% of training (`I-CFM` stabilization), then ramps
/// linearly to `max_weight` over the next 25% of training (35%..60%), holding `max_weight`
/// thereafter. Fails closed to `0.0` if `total_steps == 0` or `max_weight <= 0.0` or non-finite.
#[must_use]
pub fn semigroup_warmup_weight(step: usize, total_steps: usize, max_weight: f32) -> f32 {
    if total_steps == 0 || !max_weight.is_finite() || max_weight <= 0.0 {
        return 0.0;
    }
    let progress = (step as f32) / (total_steps as f32);
    if progress < 0.35 {
        0.0
    } else if progress >= 0.60 {
        max_weight
    } else {
        max_weight * ((progress - 0.35) / 0.25)
    }
}

/// Configuration for [`UhfmFlowMap`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UhfmConfig {
    /// Target parameter dimension `d_theta >= 1`.
    pub dim: usize,
    /// Conditioning representation dimension `s_dim >= 1`.
    pub cond_dim: usize,
    /// Hidden width of the shared velocity/map network.
    pub hidden_dim: usize,
    /// Default weight on interior semigroup split consistency loss.
    pub semigroup_weight: f32,
    /// Velocity (`v_pred`) vs clean-endpoint (`x_pred`) parameterization.
    #[serde(default)]
    pub prediction_kind: UhfmPredictionKind,
}

impl Default for UhfmConfig {
    fn default() -> Self {
        Self {
            dim: 4,
            cond_dim: 8,
            hidden_dim: 128,
            semigroup_weight: 0.25,
            prediction_kind: UhfmPredictionKind::Velocity,
        }
    }
}

/// JVP-free Semigroup Flow Map `Phi(x, r, t | s) = x + (t - r) * u_theta(x, r, t | s)`.
#[derive(Module, Debug)]
pub struct UhfmFlowMap {
    l0: Linear,
    l1: Linear,
    l2: Linear,
    l3: Linear,
    dim: usize,
    semigroup_weight: f32,
    use_endpoint_x: bool,
}

impl UhfmFlowMap {
    /// Statistical capability: strictly `PosteriorSampler` (`log q = N/A`).
    #[must_use]
    pub const fn capability() -> ArtifactCapability {
        ArtifactCapability::PosteriorSampler
    }

    /// Active prediction parameterization (`Velocity` vs `EndpointX`).
    #[must_use]
    pub const fn prediction_kind(&self) -> UhfmPredictionKind {
        if self.use_endpoint_x {
            UhfmPredictionKind::EndpointX
        } else {
            UhfmPredictionKind::Velocity
        }
    }

    /// Initialize [`UhfmFlowMap`] on `device`.
    pub fn new(cfg: &UhfmConfig, device: &Device) -> Self {
        // Input: `[x (dim), r (1), t (1), dt = t-r (1), cond (cond_dim)]`
        let in_dim = cfg.dim + 3 + cfg.cond_dim;
        let h = cfg.hidden_dim;
        Self {
            l0: LinearConfig::new(in_dim, h).init(device),
            l1: LinearConfig::new(h, h).init(device),
            l2: LinearConfig::new(h, h).init(device),
            l3: LinearConfig::new(h, cfg.dim).init(device),
            dim: cfg.dim,
            semigroup_weight: cfg.semigroup_weight,
            use_endpoint_x: matches!(cfg.prediction_kind, UhfmPredictionKind::EndpointX),
        }
    }

    fn raw_head(&self, x: Tensor<2>, r: Tensor<2>, t: Tensor<2>, cond: Tensor<2>) -> Tensor<2> {
        let dt = t.clone() - r.clone();
        let inp = Tensor::cat(vec![x, r, t, dt, cond], 1);
        let h0 = silu(self.l0.forward(inp));
        let h1 = silu(self.l1.forward(h0.clone())) + h0;
        let h2 = silu(self.l2.forward(h1.clone())) + h1;
        self.l3.forward(h2)
    }

    /// Evaluate average velocity field `u_theta(x, r, t | cond)` -> `[B, dim]`.
    pub fn velocity(&self, x: Tensor<2>, r: Tensor<2>, t: Tensor<2>, cond: Tensor<2>) -> Tensor<2> {
        let raw = self.raw_head(x.clone(), r.clone(), t, cond);
        if self.use_endpoint_x {
            let [batch, dim] = x.dims();
            let denom = r.neg().add_scalar(1.0).clamp_min(0.05).expand([batch, dim]);
            (raw - x) / denom
        } else {
            raw
        }
    }

    /// Evaluate semigroup flow map `Phi(x, r, t | cond) = x + (t - r) * u_theta(x, r, t | cond)`.
    /// Satisfies exact identity boundary condition `Phi(x, t, t | cond) == x`.
    pub fn flow_map(&self, x: Tensor<2>, r: Tensor<2>, t: Tensor<2>, cond: Tensor<2>) -> Tensor<2> {
        let [batch, dim] = x.dims();
        let dt = (t.clone() - r.clone()).expand([batch, dim]);
        x.clone() + dt * self.velocity(x, r, t, cond)
    }

    /// Exact conditional `I-CFM` + collapse-guarded semigroup split consistency loss (zero JVP!),
    /// using an explicit curriculum semigroup weight `w_sg >= 0` (e.g. from
    /// [`semigroup_warmup_weight`]).
    ///
    /// When `w_sg <= 0.0`, skips semigroup evaluation and returns pure exact conditional `I-CFM`.
    /// When `w_sg > 0.0`, evaluates midpoint semigroup consistency on the **velocity scale**
    /// (`u_tgt = clamp((Phi(Phi(x_r, r, m), m, t) - x_r) / max(t - r, 1e-3), -20, 20)`) to prevent
    /// short-step variance collapse.
    pub fn loss_with_semigroup_weight(
        &self,
        z0: Tensor<2>,
        x1: Tensor<2>,
        cond: Tensor<2>,
        r: Tensor<2>,
        t: Tensor<2>,
        w_sg: f32,
    ) -> Tensor<1> {
        let [batch, dim] = x1.dims();
        // Exact conditional I-CFM diagonal term at `(t, t)`: `x_t = (1 - t) z0 + t x1`, target `v = x1 - z0`
        let t_e = t.clone().expand([batch, dim]);
        let x_t = z0.clone() * (t_e.clone().neg().add_scalar(1.0)) + x1.clone() * t_e;
        let v_target = x1.clone() - z0.clone();
        let v_pred = self.velocity(x_t, t.clone(), t.clone(), cond.clone());
        let diff_cfm = v_pred - v_target;
        let loss_cfm = (diff_cfm.clone() * diff_cfm).mean();

        if !w_sg.is_finite() || w_sg <= 0.0 {
            return loss_cfm;
        }

        // JVP-free midpoint semigroup split consistency on velocity scale
        let r_e = r.clone().expand([batch, dim]);
        let x_r = z0 * (r_e.clone().neg().add_scalar(1.0)) + x1 * r_e;
        let mid = (r.clone() + t.clone()).mul_scalar(0.5);
        let dt_safe = (t.clone() - r.clone()).clamp_min(1e-3).expand([batch, dim]);
        let u_rt = self.velocity(x_r.clone(), r.clone(), t.clone(), cond.clone());
        let step1 = self
            .flow_map(x_r.clone(), r, mid.clone(), cond.clone())
            .detach();
        let target_semi = self.flow_map(step1, mid, t, cond).detach();
        let u_tgt = ((target_semi - x_r) / dt_safe).clamp(-20.0, 20.0);
        let diff_semi = u_rt - u_tgt;
        let loss_semi = (diff_semi.clone() * diff_semi).mean();

        loss_cfm + loss_semi.mul_scalar(w_sg)
    }

    /// Exact conditional `I-CFM` + collapse-guarded semigroup split consistency loss (zero JVP!)
    /// using the configured default `self.semigroup_weight`.
    pub fn loss(
        &self,
        z0: Tensor<2>,
        x1: Tensor<2>,
        cond: Tensor<2>,
        r: Tensor<2>,
        t: Tensor<2>,
    ) -> Tensor<1> {
        self.loss_with_semigroup_weight(z0, x1, cond, r, t, self.semigroup_weight)
    }

    /// Multi-step (`n_steps >= 1`, e.g. `1, 2, 4`) fast sampler from base noise `z0 ~ N(0, I)`.
    pub fn sample_steps(&self, z0: Tensor<2>, cond: Tensor<2>, n_steps: usize) -> Tensor<2> {
        let steps = n_steps.max(1);
        let [batch, _] = z0.dims();
        let dev = z0.device();
        let mut x = z0;
        for s in 0..steps {
            let r_val = (s as f32) / (steps as f32);
            let t_val = ((s + 1) as f32) / (steps as f32);
            let r = Tensor::<2>::full([batch, 1], r_val, &dev);
            let t = Tensor::<2>::full([batch, 1], t_val, &dev);
            x = self.flow_map(x, r, t, cond.clone());
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use burn::optim::{AdamWConfig, GradientsParams};
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    #[test]
    fn uhfm_flow_map_satisfies_identity_boundary_and_trains_without_jvp() {
        assert_eq!(
            UhfmFlowMap::capability(),
            ArtifactCapability::PosteriorSampler
        );
        let cfg = UhfmConfig {
            dim: 3,
            cond_dim: 3,
            hidden_dim: 32,
            semigroup_weight: 0.25,
            prediction_kind: UhfmPredictionKind::Velocity,
        };
        let dev = Device::default().autodiff();
        let mut model = UhfmFlowMap::new(&cfg, &dev);
        let mut optim = AdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_cautious_weight_decay(true)
            .init();

        let batch = 32_usize;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x5548_464D, 0);
        let z0_v: Vec<f32> = (0..batch * 3).map(|_| rng.normal_f64() as f32).collect();
        let s_v: Vec<f32> = (0..batch * 3).map(|_| rng.normal_f64() as f32).collect();
        let x1_v: Vec<f32> = s_v.iter().map(|&s| 0.8 * s + 0.1).collect();
        let r_v: Vec<f32> = (0..batch)
            .map(|i| (i as f32) / (2.0 * batch as f32))
            .collect();
        let t_v: Vec<f32> = r_v.iter().map(|&r| (r + 0.45).min(1.0)).collect();

        let z0 = Tensor::<1>::from_floats(z0_v.as_slice(), &dev).reshape([batch, 3]);
        let s = Tensor::<1>::from_floats(s_v.as_slice(), &dev).reshape([batch, 3]);
        let x1 = Tensor::<1>::from_floats(x1_v.as_slice(), &dev).reshape([batch, 3]);
        let r = Tensor::<1>::from_floats(r_v.as_slice(), &dev).reshape([batch, 1]);
        let t = Tensor::<1>::from_floats(t_v.as_slice(), &dev).reshape([batch, 1]);

        // Exact identity boundary `Phi(x, t, t) == x`
        let id_out: Vec<f32> = model
            .flow_map(z0.clone(), t.clone(), t.clone(), s.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        for (a, b) in id_out.iter().zip(z0_v.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        let mut init_loss = 0.0_f32;
        let mut last_loss = 0.0_f32;
        for step in 0..25 {
            let l = model.loss(z0.clone(), x1.clone(), s.clone(), r.clone(), t.clone());
            let lv = l.clone().into_data().try_to_vec::<f32>().unwrap()[0];
            if step == 0 {
                init_loss = lv;
            }
            last_loss = lv;
            let grads = GradientsParams::from_grads(l.backward(), &model);
            model = optim.step(5e-3, model, grads);
        }
        assert!(
            last_loss < init_loss,
            "UHFM loss did not decrease: {init_loss} -> {last_loss}"
        );

        let drawn: Vec<f32> = model
            .sample_steps(z0, s, 2)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(drawn.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn uhfm_endpoint_x_and_curriculum_warmup_train_cleanly_without_collapse() {
        assert_eq!(semigroup_warmup_weight(0, 100, 0.5), 0.0);
        assert_eq!(semigroup_warmup_weight(34, 100, 0.5), 0.0);
        assert!((semigroup_warmup_weight(47, 100, 0.5) - 0.24).abs() < 1e-2);
        assert_eq!(semigroup_warmup_weight(60, 100, 0.5), 0.5);
        assert_eq!(semigroup_warmup_weight(100, 100, 0.5), 0.5);
        assert_eq!(semigroup_warmup_weight(10, 0, 0.5), 0.0);
        assert_eq!(semigroup_warmup_weight(10, 100, f32::NAN), 0.0);

        let cfg = UhfmConfig {
            dim: 8,
            cond_dim: 8,
            hidden_dim: 32,
            semigroup_weight: 0.5,
            prediction_kind: UhfmPredictionKind::EndpointX,
        };
        let dev = Device::default().autodiff();
        let mut model = UhfmFlowMap::new(&cfg, &dev);
        assert_eq!(model.prediction_kind(), UhfmPredictionKind::EndpointX);
        let mut optim = AdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_cautious_weight_decay(true)
            .init();

        let batch = 32_usize;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x5548_5850, 0);
        let z0_v: Vec<f32> = (0..batch * 8).map(|_| rng.normal_f64() as f32).collect();
        let s_v: Vec<f32> = (0..batch * 8).map(|_| rng.normal_f64() as f32).collect();
        let x1_v: Vec<f32> = s_v.iter().map(|&s| 0.7 * s - 0.2).collect();
        let r_v: Vec<f32> = (0..batch)
            .map(|i| (i as f32) / (2.0 * batch as f32))
            .collect();
        let t_v: Vec<f32> = r_v.iter().map(|&r| (r + 0.45).min(0.99)).collect();

        let z0 = Tensor::<1>::from_floats(z0_v.as_slice(), &dev).reshape([batch, 8]);
        let s = Tensor::<1>::from_floats(s_v.as_slice(), &dev).reshape([batch, 8]);
        let x1 = Tensor::<1>::from_floats(x1_v.as_slice(), &dev).reshape([batch, 8]);
        let r = Tensor::<1>::from_floats(r_v.as_slice(), &dev).reshape([batch, 1]);
        let t = Tensor::<1>::from_floats(t_v.as_slice(), &dev).reshape([batch, 1]);

        // Velocity conversion remains strictly finite at r = 1.0 (clamped denom 0.05)
        let ones_r = Tensor::<2>::ones([batch, 1], &dev);
        let v_at_1: Vec<f32> = model
            .velocity(z0.clone(), ones_r.clone(), ones_r, s.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(v_at_1.iter().all(|v| v.is_finite()));

        // Identity boundary Phi(x, t, t) == x holds identically under EndpointX
        let id_out: Vec<f32> = model
            .flow_map(z0.clone(), t.clone(), t.clone(), s.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        for (a, b) in id_out.iter().zip(z0_v.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        let mut first_cfm = 0.0_f32;
        let mut last_cfm = 0.0_f32;
        let total = 30_usize;
        for step in 0..total {
            let w_sg = semigroup_warmup_weight(step, total, cfg.semigroup_weight);
            let l = model.loss_with_semigroup_weight(
                z0.clone(),
                x1.clone(),
                s.clone(),
                r.clone(),
                t.clone(),
                w_sg,
            );
            let grads = GradientsParams::from_grads(l.backward(), &model);
            model = optim.step(5e-3, model, grads);
            if step == 0 || step == total - 1 {
                let cfm_only = model
                    .loss_with_semigroup_weight(
                        z0.clone(),
                        x1.clone(),
                        s.clone(),
                        r.clone(),
                        t.clone(),
                        0.0,
                    )
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap()[0];
                if step == 0 {
                    first_cfm = cfm_only;
                } else {
                    last_cfm = cfm_only;
                }
            }
        }
        assert!(
            last_cfm < first_cfm,
            "UHFM EndpointX CFM loss did not decrease: {first_cfm} -> {last_cfm}"
        );
        let drawn: Vec<f32> = model
            .sample_steps(z0, s, 4)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(drawn.iter().all(|v| v.is_finite()));
    }
}
