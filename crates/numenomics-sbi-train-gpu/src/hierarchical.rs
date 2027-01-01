//! GPU-batched two-level weight-shared hierarchical posterior flow
//! (`HierarchicalFactorizedFlow`) in Burn 0.22.
//!
//! Directly targets multilevel models such as `frontier_hierarchical_ddm_24d`
//! (`pop_dim = 8, local_dim = 2, J = 8`) and scales cleanly to large group counts (`J = 50..500`):
//! `q(psi, theta_{1..J} | Y) = q_pop(psi | s_outer(Y)) * prod_j q_local(theta_j | psi, h_j(Y_j))`.

use burn::prelude::*;
use serde::{Deserialize, Serialize};

use crate::gmm_coupling::{GmmCouplingConfig, GmmCouplingFlow};

/// Configuration for [`HierarchicalFactorizedFlow`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HierarchicalFlowConfig {
    /// Population parameter dimension `D_pop >= 2`.
    pub pop_dim: usize,
    /// Per-group local parameter dimension `D_local >= 2`.
    pub local_dim: usize,
    /// Outer population summary dimension `S_outer >= 1`.
    pub outer_summary_dim: usize,
    /// Per-group local summary dimension `S_local >= 1`.
    pub local_summary_dim: usize,
    /// Coupling blocks for both population and local flows.
    pub n_blocks: usize,
    /// Spline bins per coordinate.
    pub n_bins: usize,
    /// Hidden width of flow conditioners.
    pub hidden_dim: usize,
    /// Mixture components in latent base.
    pub n_components: usize,
    /// Optional Student-$t$ degrees of freedom.
    pub base_df: Option<f32>,
}

/// GPU-batched two-level weight-shared hierarchical normalizing flow.
#[derive(Module, Debug)]
pub struct HierarchicalFactorizedFlow {
    pop_flow: GmmCouplingFlow,
    local_flow: GmmCouplingFlow,
    pop_dim: usize,
    local_dim: usize,
    local_summary_dim: usize,
}

impl HierarchicalFactorizedFlow {
    /// Construct a weight-shared hierarchical factorized flow on `device`.
    pub fn new(cfg: &HierarchicalFlowConfig, device: &Device) -> Self {
        let pop_cfg = GmmCouplingConfig {
            dim: cfg.pop_dim,
            cond_dim: cfg.outer_summary_dim,
            n_blocks: cfg.n_blocks,
            n_bins: cfg.n_bins,
            bound: 5.0,
            hidden_dim: cfg.hidden_dim,
            n_components: cfg.n_components,
            base_df: cfg.base_df,
            ..GmmCouplingConfig::default()
        };
        let local_cfg = GmmCouplingConfig {
            dim: cfg.local_dim,
            cond_dim: cfg.pop_dim + cfg.local_summary_dim,
            n_blocks: cfg.n_blocks,
            n_bins: cfg.n_bins,
            bound: 5.0,
            hidden_dim: cfg.hidden_dim,
            n_components: cfg.n_components,
            base_df: cfg.base_df,
            ..GmmCouplingConfig::default()
        };
        Self {
            pop_flow: GmmCouplingFlow::new(&pop_cfg, device),
            local_flow: GmmCouplingFlow::new(&local_cfg, device),
            pop_dim: cfg.pop_dim,
            local_dim: cfg.local_dim,
            local_summary_dim: cfg.local_summary_dim,
        }
    }

    /// Exact unscaled joint log-density `log q_pop(psi | s_outer) + sum_{j=1}^J log q_local(theta_j | psi, h_j)`.
    pub fn joint_log_prob(
        &self,
        psi: Tensor<2>,
        theta_local: Tensor<3>,
        s_outer: Tensor<2>,
        h_local: Tensor<3>,
        group_mask: Option<Tensor<2>>,
    ) -> Tensor<1> {
        let [batch, n_groups, d_loc] = theta_local.dims();
        debug_assert_eq!(d_loc, self.local_dim);

        let lp_pop = self.pop_flow.log_prob_u(psi.clone(), s_outer);

        let (theta_clean, h_clean, invalid_mask) = match group_mask {
            Some(m) => {
                let invalid = m.lower_equal_scalar(0.0);
                let inv_theta =
                    invalid
                        .clone()
                        .unsqueeze_dim::<3>(2)
                        .expand([batch, n_groups, self.local_dim]);
                let inv_h = invalid.clone().unsqueeze_dim::<3>(2).expand([
                    batch,
                    n_groups,
                    self.local_summary_dim,
                ]);
                let z_theta =
                    Tensor::<3>::zeros([batch, n_groups, self.local_dim], &theta_local.device());
                let z_h = Tensor::<3>::zeros(
                    [batch, n_groups, self.local_summary_dim],
                    &h_local.device(),
                );
                (
                    theta_local.mask_where(inv_theta, z_theta),
                    h_local.mask_where(inv_h, z_h),
                    Some(invalid),
                )
            }
            None => (theta_local, h_local, None),
        };

        let psi_rep = psi
            .unsqueeze_dim::<3>(1)
            .expand([batch, n_groups, self.pop_dim]);
        let local_cond = Tensor::cat(vec![psi_rep, h_clean], 2)
            .reshape([batch * n_groups, self.pop_dim + self.local_summary_dim]);
        let local_theta_flat = theta_clean.reshape([batch * n_groups, self.local_dim]);

        let lp_local_flat = self.local_flow.log_prob_u(local_theta_flat, local_cond);
        let lp_local = lp_local_flat.reshape([batch, n_groups]);
        let lp_local_masked = match invalid_mask {
            Some(invalid) => {
                let zeros = Tensor::<2>::zeros([batch, n_groups], &lp_local.device());
                lp_local.mask_where(invalid, zeros)
            }
            None => lp_local,
        };
        let lp_local_sum = lp_local_masked.sum_dim(1).squeeze_dim::<1>(1);
        lp_pop + lp_local_sum
    }

    /// Exact unscaled joint MLE negative log-likelihood loss.
    pub fn joint_nll_loss(
        &self,
        psi: Tensor<2>,
        theta_local: Tensor<3>,
        s_outer: Tensor<2>,
        h_local: Tensor<3>,
        group_mask: Option<Tensor<2>>,
    ) -> Tensor<1> {
        self.joint_log_prob(psi, theta_local, s_outer, h_local, group_mask)
            .neg()
            .mean()
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    #[test]
    fn hierarchical_factorized_flow_is_group_permutation_invariant_and_unscaled() {
        let cfg = HierarchicalFlowConfig {
            pop_dim: 8,
            local_dim: 2,
            outer_summary_dim: 12,
            local_summary_dim: 6,
            n_blocks: 2,
            n_bins: 6,
            hidden_dim: 24,
            n_components: 2,
            base_df: Some(7.0),
        };
        let device = Device::default();
        let model = HierarchicalFactorizedFlow::new(&cfg, &device);

        let batch = 3_usize;
        let j_n = 8_usize;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4849_4552, 0);
        let psi_v: Vec<f32> = (0..batch * cfg.pop_dim)
            .map(|_| rng.normal_f64() as f32)
            .collect();
        let s_v: Vec<f32> = (0..batch * cfg.outer_summary_dim)
            .map(|_| rng.normal_f64() as f32)
            .collect();
        let th_v: Vec<f32> = (0..batch * j_n * cfg.local_dim)
            .map(|_| rng.normal_f64() as f32)
            .collect();
        let h_v: Vec<f32> = (0..batch * j_n * cfg.local_summary_dim)
            .map(|_| rng.normal_f64() as f32)
            .collect();

        let mut th_perm = vec![0.0_f32; th_v.len()];
        let mut h_perm = vec![0.0_f32; h_v.len()];
        for b in 0..batch {
            for j in 0..j_n {
                let jp = j_n - 1 - j;
                for d in 0..cfg.local_dim {
                    th_perm[(b * j_n + jp) * cfg.local_dim + d] =
                        th_v[(b * j_n + j) * cfg.local_dim + d];
                }
                for s in 0..cfg.local_summary_dim {
                    h_perm[(b * j_n + jp) * cfg.local_summary_dim + s] =
                        h_v[(b * j_n + j) * cfg.local_summary_dim + s];
                }
            }
        }

        let psi = Tensor::<1>::from_floats(psi_v.as_slice(), &device).reshape([batch, cfg.pop_dim]);
        let s_out = Tensor::<1>::from_floats(s_v.as_slice(), &device)
            .reshape([batch, cfg.outer_summary_dim]);
        let th1 =
            Tensor::<1>::from_floats(th_v.as_slice(), &device).reshape([batch, j_n, cfg.local_dim]);
        let h1 = Tensor::<1>::from_floats(h_v.as_slice(), &device).reshape([
            batch,
            j_n,
            cfg.local_summary_dim,
        ]);
        let th2 = Tensor::<1>::from_floats(th_perm.as_slice(), &device).reshape([
            batch,
            j_n,
            cfg.local_dim,
        ]);
        let h2 = Tensor::<1>::from_floats(h_perm.as_slice(), &device).reshape([
            batch,
            j_n,
            cfg.local_summary_dim,
        ]);

        let lp1: Vec<f32> = model
            .joint_log_prob(psi.clone(), th1, s_out.clone(), h1, None)
            .into_data()
            .try_to_vec()
            .unwrap();
        let lp2: Vec<f32> = model
            .joint_log_prob(psi, th2, s_out, h2, None)
            .into_data()
            .try_to_vec()
            .unwrap();
        for b in 0..batch {
            assert!(lp1[b].is_finite());
            assert!(
                (lp1[b] - lp2[b]).abs() < 1e-4,
                "group permutation mismatch at batch {b}: {} vs {}",
                lp1[b],
                lp2[b]
            );
        }

        // Masked-out groups with NaN / 1e30 inputs must not contaminate valid groups.
        let mut mask_v = vec![1.0_f32; batch * j_n];
        let mut th_corrupt = th_v.clone();
        let mut h_corrupt = h_v.clone();
        for b in 0..batch {
            let masked_j = j_n - 1;
            mask_v[b * j_n + masked_j] = 0.0;
            for d in 0..cfg.local_dim {
                th_corrupt[(b * j_n + masked_j) * cfg.local_dim + d] = f32::NAN;
            }
            for s in 0..cfg.local_summary_dim {
                h_corrupt[(b * j_n + masked_j) * cfg.local_summary_dim + s] = 1e30;
            }
        }
        let gmask = Tensor::<1>::from_floats(mask_v.as_slice(), &device).reshape([batch, j_n]);
        let psi_m =
            Tensor::<1>::from_floats(psi_v.as_slice(), &device).reshape([batch, cfg.pop_dim]);
        let s_m = Tensor::<1>::from_floats(s_v.as_slice(), &device)
            .reshape([batch, cfg.outer_summary_dim]);
        let lp_m_clean: Vec<f32> = model
            .joint_log_prob(
                psi_m.clone(),
                Tensor::<1>::from_floats(th_v.as_slice(), &device).reshape([
                    batch,
                    j_n,
                    cfg.local_dim,
                ]),
                s_m.clone(),
                Tensor::<1>::from_floats(h_v.as_slice(), &device).reshape([
                    batch,
                    j_n,
                    cfg.local_summary_dim,
                ]),
                Some(gmask.clone()),
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        let lp_m_corrupt: Vec<f32> = model
            .joint_log_prob(
                psi_m,
                Tensor::<1>::from_floats(th_corrupt.as_slice(), &device).reshape([
                    batch,
                    j_n,
                    cfg.local_dim,
                ]),
                s_m,
                Tensor::<1>::from_floats(h_corrupt.as_slice(), &device).reshape([
                    batch,
                    j_n,
                    cfg.local_summary_dim,
                ]),
                Some(gmask),
            )
            .into_data()
            .try_to_vec()
            .unwrap();
        for b in 0..batch {
            assert!(
                lp_m_clean[b].is_finite() && (lp_m_clean[b] - lp_m_corrupt[b]).abs() < 1e-6,
                "masked group contaminated batch {b}: clean={} corrupt={}",
                lp_m_clean[b],
                lp_m_corrupt[b]
            );
        }
    }
}
