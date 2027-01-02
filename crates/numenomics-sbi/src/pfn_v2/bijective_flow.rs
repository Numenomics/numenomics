//! H3+H7 Bounded-Tail Bijective Conditional Flow + Split-Conformal Calibration (`pfn_kernels::conformal_rank`) + `FrozenPfnV2`.

use super::linalg::{
    LayerNormWeights, LinearWeights, Result, invalid, quantile_sorted, silu, softplus,
    solve_lower_vec,
};
use super::measure_op::HeavyTailMeasureOpEncoder;
use super::mesa_newton::ScoreNewtonMesaFiber;
use super::{PosteriorCapability, PosteriorEstimateV2, VisiblePosteriorContext};
use crate::{SbiError, pfn_kernels};
use numenomics_core::rng::Substream;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

pub const FROZEN_SCHEMA_V2: &str = "numenomics.frozen_pfn.v2";

/// Single coupling layer in `BoundedTailBijectiveFlow`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CouplingLayer {
    /// Binary mask of length `theta_dim` (`1.0` = identity pass-through, `0.0` = transformed).
    pub mask: Vec<f64>,
    /// Fixed row-major orthogonal matrix `Q` of shape `(theta_dim, theta_dim)`.
    pub q_orth: Vec<f64>,
    pub fc0: LinearWeights,
    pub fc1: LinearWeights,
    pub fc2: LinearWeights,
}

impl CouplingLayer {
    pub fn validate(&self, theta_dim: usize) -> Result<()> {
        if self.mask.len() != theta_dim || self.q_orth.len() != theta_dim * theta_dim {
            return Err(invalid(
                "coupling layer mask or orthogonal matrix shape mismatch",
            ));
        }
        self.fc0.validate()?;
        self.fc1.validate()?;
        self.fc2.validate()?;
        Ok(())
    }
}

/// Exact globally bijective coupling + fixed-orthogonal conditional flow with bounded tail extrapolation.
///
/// Matches Python `BoundedTailBijectiveFlow`:
/// - Conditioner input: `[asinh(x * mask), c]`
/// - Scale: `s = 1.2 * tanh(s / 1.2) * (1 - mask)`
/// - Shift: `t = 6.0 * tanh(t / 6.0) * (1 - mask)`
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoundedTailBijectiveFlow {
    pub theta_dim: usize,
    pub d_ctx: usize,
    pub layers: Vec<CouplingLayer>,
}

impl BoundedTailBijectiveFlow {
    pub fn validate(&self) -> Result<()> {
        if self.theta_dim == 0 || self.layers.is_empty() {
            return Err(invalid(
                "bijective flow requires theta_dim >= 1 and >= 1 layer",
            ));
        }
        for l in &self.layers {
            l.validate(self.theta_dim)?;
        }
        Ok(())
    }

    /// Exact bijective forward pass: whitened `z` -> base `u`, plus exact `log|det du/dz|`.
    pub fn forward_to_base(&self, z_in: &[f64], c: &[f64]) -> Result<(Vec<f64>, f64)> {
        let d = self.theta_dim;
        if z_in.len() != d || c.len() != self.d_ctx {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: z_in.len(),
            });
        }
        let mut x = z_in.to_vec();
        let mut x_rot = vec![0.0; d];
        let mut inp = vec![0.0; d + self.d_ctx];
        let mut log_det = 0.0_f64;

        for layer in &self.layers {
            // x_rot = x @ Q (row vector times Q)
            for col in 0..d {
                let mut sum = 0.0;
                for row in 0..d {
                    sum += x[row] * layer.q_orth[row * d + col];
                }
                x_rot[col] = sum;
            }
            for j in 0..d {
                inp[j] = (x_rot[j] * layer.mask[j]).asinh();
            }
            inp[d..].copy_from_slice(c);

            let mut h0 = layer.fc0.forward_vec(&inp);
            for v in &mut h0 {
                *v = silu(*v);
            }
            let mut h1 = layer.fc1.forward_vec(&h0);
            for v in &mut h1 {
                *v = silu(*v);
            }
            let st = layer.fc2.forward_vec(&h1);

            for j in 0..d {
                let m = layer.mask[j];
                let inv_m = 1.0 - m;
                let s = 1.2 * (st[j] / 1.2).tanh() * inv_m;
                let t = 6.0 * (st[d + j] / 6.0).tanh() * inv_m;
                x[j] = x_rot[j] * m + inv_m * (x_rot[j] * s.exp() + t);
                log_det += s;
            }
        }
        Ok((x, log_det))
    }

    /// Exact bijective inverse pass: base `u` -> whitened `z`.
    pub fn inverse_from_base(&self, u_in: &[f64], c: &[f64]) -> Result<Vec<f64>> {
        let d = self.theta_dim;
        if u_in.len() != d || c.len() != self.d_ctx {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: u_in.len(),
            });
        }
        let mut x = u_in.to_vec();
        let mut x_prev = vec![0.0; d];
        let mut inp = vec![0.0; d + self.d_ctx];

        for layer in self.layers.iter().rev() {
            for j in 0..d {
                inp[j] = (x[j] * layer.mask[j]).asinh();
            }
            inp[d..].copy_from_slice(c);

            let mut h0 = layer.fc0.forward_vec(&inp);
            for v in &mut h0 {
                *v = silu(*v);
            }
            let mut h1 = layer.fc1.forward_vec(&h0);
            for v in &mut h1 {
                *v = silu(*v);
            }
            let st = layer.fc2.forward_vec(&h1);

            for j in 0..d {
                let m = layer.mask[j];
                let inv_m = 1.0 - m;
                let s = 1.2 * (st[j] / 1.2).tanh() * inv_m;
                let t = 6.0 * (st[d + j] / 6.0).tanh() * inv_m;
                x_prev[j] = x[j] * m + inv_m * ((x[j] - t) * (-s).exp());
            }
            // x = x_prev @ Q^T
            for row in 0..d {
                let mut sum = 0.0;
                for col in 0..d {
                    sum += x_prev[col] * layer.q_orth[row * d + col];
                }
                x[row] = sum;
            }
        }
        Ok(x)
    }
}

/// H7 Exact 1-DOF Split-Conformal Gaussian Base Temperature wired directly to Lean-verified
/// [`pfn_kernels::conformal_rank`].
///
/// Given held-out calibration base magnitudes `abs_u = {|u_{ij}|}` (length `M = N_cal * d`),
/// computes the exact exchangeable finite-sample `(1 - alpha)` order statistic via
/// `pfn_kernels::conformal_rank(M, a_dyadic)` and blends with the 95%-winsorized RMS,
/// clipped cleanly to `[0.85, 1.45]` (fixing mild overdispersion on large meta-training banks).
pub fn calibrate_split_conformal_tau(abs_u: &[f64], alpha: f64) -> Result<f64> {
    if abs_u.is_empty() {
        return Ok(1.0);
    }
    if !(0.0 < alpha && alpha < 1.0) {
        return Err(invalid("conformal alpha must lie strictly in (0, 1)"));
    }
    let mut sorted: Vec<f64> = abs_u.iter().copied().map(f64::abs).collect();
    if !sorted.iter().all(|v| v.is_finite()) {
        return Err(SbiError::NumericalFailure {
            detail: "non-finite calibration coordinates".into(),
        });
    }
    sorted.sort_by(f64::total_cmp);

    let m = sorted.len();
    // Convert alpha to dyadic numerator in [1, 2^24 - 1] for Anneal/Lean-verified `conformal_rank`!
    let a_dyadic =
        ((alpha * (crate::pfn::DYADIC_M as f64)).round() as u64).clamp(1, crate::pfn::DYADIC_M - 1);
    let rank_1idx = pfn_kernels::conformal_rank(m as u64, a_dyadic);
    if rank_1idx == 0 {
        return Err(invalid("conformal_rank returned sentinel 0"));
    }
    let idx = ((rank_1idx as usize).saturating_sub(1)).min(m - 1);
    let q_conf = sorted[idx];
    // For alpha = 0.10 (90% two-sided normal interval), Phi^{-1}(0.95) = 1.6448536269514722
    let z_crit = 1.644_853_626_951_472_2;
    let tau_q = q_conf / z_crit;

    let q95 = quantile_sorted(&sorted, 0.95);
    let rms_sq: f64 = sorted
        .iter()
        .map(|&v| {
            let vc = v.min(q95);
            vc * vc
        })
        .sum::<f64>()
        / (m as f64);
    let tau_rms = rms_sq.sqrt();
    Ok((0.65 * tau_q + 0.35 * tau_rms).clamp(0.85, 1.45))
}

/// Optional direct-mesa fiber head (used when `y_dim == 1 && x_dim == theta_dim`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DirectMesaHead {
    pub fuse_0: LinearWeights,
    pub fuse_1: LinearWeights,
    pub fuse_ln: LayerNormWeights,
    pub res_mu_0: LinearWeights,
    pub res_mu_1: LinearWeights,
}

/// Optional fallback preconditioner head (used when `x_dim != theta_dim`, e.g., Lotka-Volterra / Funnel).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FallbackPrecondHead {
    pub fuse_0: LinearWeights,
    pub fuse_1: LinearWeights,
    pub fuse_ln: LayerNormWeights,
    pub precond_0: LinearWeights,
    pub precond_1: LinearWeights,
}

/// Complete frozen Track A (`PFN-Param`) v2 model artifact (`numenomics.frozen_pfn.v2`).
///
/// Trains in `PyTorch` on GPU (VMBus-safe CUDA Graphs) and deploys zero-dependency pure Rust!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrozenPfnV2 {
    pub schema: String,
    pub family_id: String,
    pub x_dim: usize,
    pub y_dim: usize,
    pub theta_dim: usize,
    pub has_mask: bool,
    pub has_group: bool,
    pub default_loops: usize,
    pub mesa: Option<ScoreNewtonMesaFiber>,
    pub encoder: HeavyTailMeasureOpEncoder,
    pub direct_head: Option<DirectMesaHead>,
    pub fallback_head: Option<FallbackPrecondHead>,
    pub flow: BoundedTailBijectiveFlow,
    pub theta_mean: Vec<f64>,
    pub theta_std: Vec<f64>,
    pub base_tau: f64,
    pub ood_mu: Vec<f64>,
    pub ood_sd: Vec<f64>,
    #[serde(default)]
    pub weight_checksum: String,
}

/// Precomputed conditioned fiber state `(mu_fiber, chol_fiber, ctx_vec)` for fast repeated `sample`/`log_prob`.
#[derive(Clone, Debug)]
pub struct ConditionedPfnV2<'a> {
    model: &'a FrozenPfnV2,
    pub mu_fiber: Vec<f64>,
    pub chol_fiber: Vec<f64>,
    pub log_det_l: f64,
    pub ctx_vec: Vec<f64>,
    pub loop_residuals: Vec<f64>,
    pub ood_score: f64,
}

impl FrozenPfnV2 {
    pub fn validate(&self) -> Result<()> {
        if self.schema != FROZEN_SCHEMA_V2 {
            return Err(invalid(format!(
                "unsupported FrozenPfnV2 schema '{}', expected '{FROZEN_SCHEMA_V2}'",
                self.schema
            )));
        }
        if self.theta_dim == 0 || self.x_dim == 0 || self.y_dim == 0 {
            return Err(invalid("FrozenPfnV2 dimensions must be positive"));
        }
        if !(self.base_tau > 0.0 && self.base_tau.is_finite()) {
            return Err(invalid("base_tau must be positive and finite"));
        }
        if let Some(m) = &self.mesa {
            m.validate()?;
        }
        self.encoder.validate()?;
        self.flow.validate()?;
        if self.direct_head.is_none() && self.fallback_head.is_none() {
            return Err(invalid(
                "FrozenPfnV2 requires either direct_head or fallback_head",
            ));
        }
        if self.ood_mu.len() != 5 || self.ood_sd.len() != 5 {
            return Err(invalid("FrozenPfnV2 ood_mu/ood_sd must have length 5"));
        }
        Ok(())
    }

    /// Condition on visible context (zero oracle leakage) with configurable test-time loop budget `K`.
    pub fn condition<'a>(
        &'a self,
        ctx: &VisiblePosteriorContext<'_>,
        loop_budget: Option<usize>,
    ) -> Result<ConditionedPfnV2<'a>> {
        if ctx.x_dim != self.x_dim || ctx.y_dim != self.y_dim || ctx.theta_dim != self.theta_dim {
            return Err(invalid("context dimensions do not match FrozenPfnV2"));
        }
        let n = ctx.n_context;
        let loops = loop_budget.unwrap_or(self.default_loops).max(1);

        let mesa_state = if let Some(mesa) = &self.mesa {
            let obs_frac = ctx.context_mask.map(|cm| {
                (0..n)
                    .map(|i| {
                        cm[i * self.x_dim..(i + 1) * self.x_dim].iter().sum::<f64>()
                            / (self.x_dim as f64)
                    })
                    .collect::<Vec<f64>>()
            });
            Some(mesa.solve(
                ctx.context_x,
                ctx.context_y,
                None,
                obs_frac.as_deref(),
                loops,
            )?)
        } else {
            None
        };

        let group_norm: Option<Vec<f64>> = if self.has_group {
            ctx.group_ids.map(|gs| {
                let nf = n.max(1) as f64;
                let mean = gs.iter().map(|&v| v as f64).sum::<f64>() / nf;
                let sd = (gs
                    .iter()
                    .map(|&v| {
                        let d = (v as f64) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / nf)
                    .sqrt()
                    .max(1.0);
                gs.iter().map(|&v| ((v as f64) - mean) / sd).collect()
            })
        } else {
            None
        };

        // Assemble encoder rows: [X, y, resid?, mask?, group?]
        let row_dim = self.encoder.obs_dim;
        let mut rows = Vec::with_capacity(n * row_dim);
        for i in 0..n {
            rows.extend_from_slice(&ctx.context_x[i * self.x_dim..(i + 1) * self.x_dim]);
            rows.extend_from_slice(&ctx.context_y[i * self.y_dim..(i + 1) * self.y_dim]);
            if let Some(ms) = &mesa_state {
                rows.push(ms.resid[i]);
            }
            if self.has_mask {
                if let Some(cm) = ctx.context_mask {
                    rows.extend_from_slice(&cm[i * self.x_dim..(i + 1) * self.x_dim]);
                } else {
                    rows.extend(std::iter::repeat_n(1.0, self.x_dim));
                }
            }
            if self.has_group {
                let g = group_norm.as_ref().map_or(0.0, |gn| gn[i]);
                rows.push(g);
            }
        }
        let c_enc = self.encoder.encode(&rows, n, None)?;

        let (mu_fiber, chol_fiber, ctx_vec) =
            if let (Some(dh), Some(ms)) = (&self.direct_head, &mesa_state) {
                let mut fuse_in = Vec::with_capacity(c_enc.len() + self.theta_dim);
                fuse_in.extend_from_slice(&c_enc);
                fuse_in.extend_from_slice(&ms.w);
                let mut f0 = dh.fuse_0.forward_vec(&fuse_in);
                for v in &mut f0 {
                    *v = silu(*v);
                }
                let mut c = dh.fuse_1.forward_vec(&f0);
                dh.fuse_ln.forward_in_place(&mut c);

                let mut r0 = dh.res_mu_0.forward_vec(&c);
                for v in &mut r0 {
                    *v = silu(*v);
                }
                let r1 = dh.res_mu_1.forward_vec(&r0);
                let d_mu: Vec<f64> = r1.iter().map(|&v| 2.0 * (v / 2.0).tanh()).collect();
                let d = self.theta_dim;
                let mut mu = ms.w.clone();
                for i in 0..d {
                    let mut shift = 0.0;
                    for j in 0..=i {
                        shift += ms.chol_cov[i * d + j] * d_mu[j];
                    }
                    mu[i] += shift;
                }
                (mu, ms.chol_cov.clone(), c)
            } else if let Some(fh) = &self.fallback_head {
                let mut fuse_in = c_enc;
                if let Some(ms) = &mesa_state {
                    let p = self.x_dim;
                    let mut log_diag = Vec::with_capacity(p);
                    let mut log_det = 0.0;
                    for i in 0..p {
                        let ld = ms.chol_cov[i * p + i].max(1e-6).ln();
                        log_diag.push(ld);
                        log_det += ld;
                    }
                    fuse_in.extend_from_slice(&ms.w);
                    fuse_in.extend_from_slice(&log_diag);
                    fuse_in.push(log_det);
                }
                let mut f0 = fh.fuse_0.forward_vec(&fuse_in);
                for v in &mut f0 {
                    *v = silu(*v);
                }
                let mut c = fh.fuse_1.forward_vec(&f0);
                fh.fuse_ln.forward_in_place(&mut c);

                let mut p0 = fh.precond_0.forward_vec(&c);
                for v in &mut p0 {
                    *v = silu(*v);
                }
                let raw = fh.precond_1.forward_vec(&p0);
                let d = self.theta_dim;
                let mut mu = vec![0.0; d];
                for i in 0..d {
                    mu[i] = raw[i] * self.theta_std[i] + self.theta_mean[i];
                }
                // Match PyTorch `torch.tril_indices(d, d)` row-major ordering: i=0..d, j=0..=i
                let mut l_fib = vec![0.0; d * d];
                let mut idx = d;
                for i in 0..d {
                    for j in 0..=i {
                        let v = raw[idx];
                        idx += 1;
                        let val = if i == j {
                            softplus(v + 0.5413) + 1e-3
                        } else {
                            v * 0.25
                        };
                        l_fib[i * d + j] = val * self.theta_std[i];
                    }
                }
                (mu, l_fib, c)
            } else {
                return Err(invalid("inconsistent FrozenPfnV2 head configuration"));
            };

        let d = self.theta_dim;
        let mut log_det_l = 0.0;
        for i in 0..d {
            log_det_l += chol_fiber[i * d + i].max(1e-7).ln();
        }

        // Zero-oracle OOD feature vector matching Python `_ood_feature_vec`
        let loop_residuals = mesa_state
            .as_ref()
            .map_or_else(Vec::new, |ms| ms.loop_deltas.clone());
        let ood_vec = Self::ood_feature_vec(
            ctx.context_y,
            mesa_state.as_ref().map(|ms| ms.resid.as_slice()),
            mesa_state.as_ref().map(|ms| ms.w.as_slice()),
            &loop_residuals,
        );
        let mut ood_sq = 0.0;
        for k in 0..5 {
            let z = (ood_vec[k] - self.ood_mu[k]) / self.ood_sd[k].max(1e-2);
            ood_sq += z * z;
        }
        let ood_score = ood_sq / 5.0;

        Ok(ConditionedPfnV2 {
            model: self,
            mu_fiber,
            chol_fiber,
            log_det_l,
            ctx_vec,
            loop_residuals,
            ood_score,
        })
    }

    fn ood_feature_vec(
        y: &[f64],
        resid: Option<&[f64]>,
        w_mesa: Option<&[f64]>,
        loop_deltas: &[f64],
    ) -> [f64; 5] {
        let arr = resid.unwrap_or(y);
        let n = arr.len().max(1) as f64;
        let mean = arr.iter().sum::<f64>() / n;
        let sd = (arr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
        let mut abs_s: Vec<f64> = arr.iter().map(|v| v.abs()).collect();
        abs_s.sort_by(f64::total_cmp);
        let med = quantile_sorted(&abs_s, 0.50).max(1e-4);
        let q95 = quantile_sorted(&abs_s, 0.95);
        let rmax = abs_s.last().copied().unwrap_or(0.0);
        let w_norm = w_mesa.map_or_else(
            || {
                let ny = y.len().max(1) as f64;
                let my = y.iter().sum::<f64>() / ny;
                (y.iter().map(|&v| (v - my) * (v - my)).sum::<f64>() / ny).sqrt()
            },
            |w| w.iter().map(|&v| v * v).sum::<f64>().sqrt(),
        );
        let ld_last = loop_deltas.last().copied().unwrap_or(0.0);
        [sd, q95 / med, rmax / med, w_norm, ld_last]
    }
    /// Evaluate exact log-density from detached conditioned state (convenient for owned LRU session caches).
    pub fn log_prob_detached(
        &self,
        theta: &[f64],
        mu_fiber: &[f64],
        chol_fiber: &[f64],
        log_det_l: f64,
        ctx_vec: &[f64],
    ) -> Result<f64> {
        let d = self.theta_dim;
        if theta.len() != d {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: theta.len(),
            });
        }
        let diff: Vec<f64> = (0..d).map(|i| theta[i] - mu_fiber[i]).collect();
        let z = solve_lower_vec(chol_fiber, d, &diff);
        let (u, log_det_flow) = self.flow.forward_to_base(&z, ctx_vec)?;
        let tau = self.base_tau;
        let u2: f64 = u.iter().map(|&v| v * v).sum();
        let log_base =
            -0.5 * ((d as f64) * (2.0 * PI).ln() + u2 / (tau * tau)) - (d as f64) * tau.ln();
        Ok(log_base + log_det_flow - log_det_l)
    }
}

impl ConditionedPfnV2<'_> {
    /// Exact normalized posterior log-density `log q(theta | D)` (`integral == 1.000`).
    pub fn log_prob(&self, theta: &[f64]) -> Result<f64> {
        self.model.log_prob_detached(
            theta,
            &self.mu_fiber,
            &self.chol_fiber,
            self.log_det_l,
            &self.ctx_vec,
        )
    }

    /// Draw `n_draws` independent posterior samples using deterministic `Substream`.
    pub fn sample(&self, n_draws: usize, rng: &mut Substream) -> Result<PosteriorEstimateV2> {
        let d = self.model.theta_dim;
        let tau = self.model.base_tau;
        let mut draws = Vec::with_capacity(n_draws * d);
        let mut u = vec![0.0; d];
        for _ in 0..n_draws {
            for uj in &mut u {
                *uj = rng.normal_f64() * tau;
            }
            let z = self.model.flow.inverse_from_base(&u, &self.ctx_vec)?;
            for i in 0..d {
                let mut val = self.mu_fiber[i];
                for j in 0..=i {
                    val += self.chol_fiber[i * d + j] * z[j];
                }
                draws.push(val);
            }
        }
        Ok(PosteriorEstimateV2 {
            draws,
            n_draws,
            theta_dim: d,
            capability: PosteriorCapability::NormalizedPosterior,
            ood_score: Some(self.ood_score),
            loop_residuals: self.loop_residuals.clone(),
        })
    }
}
