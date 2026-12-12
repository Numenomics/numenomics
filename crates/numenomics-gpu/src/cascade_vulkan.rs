//! Vendor-neutral Vulkan (`wgpu` `SHADER_F64`) Batched GPU Cascade engine with
//! bit-verified FP64 CPU reference fallback.
//!
//! Strictly vendor-neutral (zero CUDA): uses `wgpu::Backends::VULKAN` + `wgpu::Features::SHADER_F64`
//! behind `#[cfg(feature = "vulkan")]`, falling back transparently to deterministic FP64 CPU
//! execution when the `vulkan` feature is disabled or no `SHADER_F64`-capable Vulkan ICD is
//! present on the host.
//!
//! Implements:
//! - Batched 5-component defensive mixture proposal generation (`[N, t_7(1.15), t_3(1.5),
//!   t_1^ell(2.0), t_1^prod(2.0)]`) into row-major `[M, d]` [`BatchedDeviceBuffer`] slabs using
//!   exact deterministic `Philox-4x32-10` substreams.
//! - Batched `f64` target log-density & gradient evaluation for quadratic/Gaussian, affine
//!   Gaussian, multimodal/bimodal, and Bayesian Logistic Regression (BLR) posteriors.
//! - GPU-resident batched leapfrog HMC stage (`[n_chains, dim]`) executing all `n_leapfrog` steps
//!   in a single command submission with **one host readback per stage** (never per leapfrog step).
//! - Importance weight reduction (`log_evidence`, `ess`, `posterior_mean`, `posterior_var`).

use core::f64::consts::PI;

use numenomics_core::plan::ExecutionDevice;
use numenomics_core::rng::{PhaseDomain, Substream};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::device::{
    BatchedDeviceBuffer, BufferDtype, GpuError, VulkanProbeReport, probe_vulkan_adapter,
};

/// Canonical 5-component defensive mixture weights:
/// `[N(0, I), t_7(1.15), t_3(1.50), t_1^ell(2.00), t_1^prod(2.00)]`.
pub const DEFENSIVE_MIX_WEIGHTS: [f64; 5] = [0.50, 0.25, 0.15, 0.05, 0.05];

const HALF_LN_2PI: f64 = crate::vnext_soa::HALF_LN_2PI;
const ELLIPTICAL_T_SPECS: [(usize, f64, f64); 3] = [(1, 7.0, 1.15), (2, 3.0, 1.50), (3, 1.0, 2.00)];
const PROD_CAUCHY_SCALE: f64 = 2.0;

// ============================================================================
// Configuration, Target Models, Defensive Proposal & Result Types
// ============================================================================

/// Configuration for [`VulkanCascadeEngine`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VulkanCascadeConfig {
    /// Number of importance-sampling particles `M` for the batched defensive IS stage.
    pub n_particles: usize,
    /// Number of parallel HMC chains for the GPU-resident batched leapfrog stage.
    pub n_chains: usize,
    /// Number of HMC transitions per chain (`0` skips the HMC stage).
    pub n_hmc_steps: usize,
    /// Number of leapfrog steps per HMC transition (executed on GPU-resident buffers with
    /// a single host readback per transition stage).
    pub n_leapfrog: usize,
    /// Leapfrog integration step size `epsilon > 0`.
    pub step_size: f64,
    /// Root `Philox-4x32-10` seed for deterministic particle and HMC substreams.
    pub seed: u64,
    /// Prefer Vulkan `SHADER_F64` when available; automatically falls back to CPU FP64 when
    /// no `SHADER_F64` Vulkan ICD is present or the `vulkan` feature is disabled.
    pub prefer_vulkan: bool,
    /// Optional explicit Vulkan adapter index (`None` selects the best `SHADER_F64` adapter).
    pub adapter_index: Option<usize>,
}

impl Default for VulkanCascadeConfig {
    fn default() -> Self {
        Self {
            n_particles: 2048,
            n_chains: 16,
            n_hmc_steps: 0,
            n_leapfrog: 8,
            step_size: 0.15,
            seed: 42,
            prefer_vulkan: true,
            adapter_index: None,
        }
    }
}

/// Analytical / statistical target models supported natively by [`VulkanCascadeEngine`]
/// on both Vulkan `SHADER_F64` and CPU FP64 reference backends.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VulkanCascadeTarget {
    /// Diagonal (isotropic or anisotropic) multivariate Gaussian:
    /// `log p(x) = -0.5 * sum_j inv_diag_var[j] * (x[j] - mean[j])^2 + log_norm`.
    Gaussian {
        /// Mean vector `mu` of length `dim`.
        mean: Vec<f64>,
        /// Diagonal precision (inverse variance) vector `1 / sigma_j^2 > 0` of length `dim`.
        inv_diag_var: Vec<f64>,
    },
    /// Dense affine-transformed Gaussian with lower-triangular precision factor `L`:
    /// `log p(x) = -0.5 * ||L^T (x - mean)||^2 + sum_j ln(L[j, j]) - (d/2) ln(2 pi)`.
    AffineGaussian {
        /// Mean vector `mu` of length `dim`.
        mean: Vec<f64>,
        /// Row-major `dim x dim` lower-triangular precision Cholesky factor `L` (`L[i, i] > 0`).
        precision_chol_lower: Vec<f64>,
        /// Parameter dimension `dim`.
        dim: usize,
    },
    /// Multimodal two-component spherical Gaussian mixture:
    /// `p(x) = weight_a * N(x | mode_a, sigma_a^2 I) + (1 - weight_a) * N(x | mode_b, sigma_b^2 I)`.
    BimodalMixture {
        /// First mode center of length `dim`.
        mode_a: Vec<f64>,
        /// Second mode center of length `dim`.
        mode_b: Vec<f64>,
        /// Isotropic standard deviation of component A (`> 0`).
        sigma_a: f64,
        /// Isotropic standard deviation of component B (`> 0`).
        sigma_b: f64,
        /// Mixture weight of component A in `(0, 1)`.
        weight_a: f64,
    },
    /// Bayesian Logistic Regression posterior with isotropic Gaussian prior:
    /// `log p(beta | X, y) = sum_n [ y_n * (x_n . beta) - log(1 + exp(x_n . beta)) ]
    ///                       - 0.5 * prior_precision * ||beta||^2 - (d/2) ln(2 pi / prior_precision)`.
    BayesianLogisticRegression {
        /// Row-major `[n_obs, dim]` design matrix `X`.
        x_flat: Vec<f64>,
        /// Binary response vector `y` of length `n_obs` (`0.0` or `1.0`).
        y: Vec<f64>,
        /// Number of observations `n_obs`.
        n_obs: usize,
        /// Parameter dimension `dim`.
        dim: usize,
        /// Isotropic Gaussian prior precision `tau > 0`.
        prior_precision: f64,
    },
}

impl VulkanCascadeTarget {
    /// Parameter dimension of this target model.
    #[must_use]
    pub const fn dim(&self) -> usize {
        match self {
            Self::Gaussian { mean, .. } => mean.len(),
            Self::AffineGaussian { dim, .. } | Self::BayesianLogisticRegression { dim, .. } => *dim,
            Self::BimodalMixture { mode_a, .. } => mode_a.len(),
        }
    }

    /// Whether this target has a native Vulkan `SHADER_F64` compute kernel.
    ///
    /// Targets returning `false` (such as [`VulkanCascadeTarget::AffineGaussian`])
    /// execute their target log-density / gradient / HMC stages on CPU FP64 even
    /// when Vulkan is active for the defensive proposal kernel.
    #[must_use]
    pub const fn supports_vulkan_kernel(&self) -> bool {
        !matches!(self, Self::AffineGaussian { .. })
    }

    /// Validate target dimensions and positivity constraints.
    ///
    /// # Errors
    /// Returns [`GpuError::ZeroSizedBuffer`] or [`GpuError::ShapeMismatch`] /
    /// [`GpuError::InvalidLaunchShape`] on invalid parameters.
    #[allow(clippy::too_many_lines)]
    pub fn validate(&self) -> Result<(), GpuError> {
        let d = self.dim();
        if d == 0 {
            return Err(GpuError::ZeroSizedBuffer {
                batch_size: 1,
                dim: 0,
            });
        }
        match self {
            Self::Gaussian { mean, inv_diag_var } => {
                if inv_diag_var.len() != mean.len() {
                    return Err(GpuError::ShapeMismatch {
                        expected: mean.len(),
                        actual: inv_diag_var.len(),
                    });
                }
                if inv_diag_var.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                    return Err(GpuError::InvalidLaunchShape(
                        "Gaussian inv_diag_var entries must be finite and > 0".to_owned(),
                    ));
                }
            }
            Self::AffineGaussian {
                mean,
                precision_chol_lower,
                dim,
            } => {
                if mean.len() != *dim {
                    return Err(GpuError::ShapeMismatch {
                        expected: *dim,
                        actual: mean.len(),
                    });
                }
                let expected = dim.checked_mul(*dim).ok_or(GpuError::ShapeMismatch {
                    expected: usize::MAX,
                    actual: precision_chol_lower.len(),
                })?;
                if precision_chol_lower.len() != expected {
                    return Err(GpuError::ShapeMismatch {
                        expected,
                        actual: precision_chol_lower.len(),
                    });
                }
                for i in 0..*dim {
                    let diag = precision_chol_lower[i * (*dim) + i];
                    if !diag.is_finite() || diag <= 0.0 {
                        return Err(GpuError::InvalidLaunchShape(format!(
                            "AffineGaussian precision_chol_lower diagonal [{i},{i}] must be > 0"
                        )));
                    }
                }
            }
            Self::BimodalMixture {
                mode_a,
                mode_b,
                sigma_a,
                sigma_b,
                weight_a,
            } => {
                if mode_b.len() != mode_a.len() {
                    return Err(GpuError::ShapeMismatch {
                        expected: mode_a.len(),
                        actual: mode_b.len(),
                    });
                }
                if !sigma_a.is_finite()
                    || *sigma_a <= 0.0
                    || !sigma_b.is_finite()
                    || *sigma_b <= 0.0
                {
                    return Err(GpuError::InvalidLaunchShape(
                        "BimodalMixture sigmas must be finite and > 0".to_owned(),
                    ));
                }
                if !weight_a.is_finite() || *weight_a <= 0.0 || *weight_a >= 1.0 {
                    return Err(GpuError::InvalidLaunchShape(
                        "BimodalMixture weight_a must be in (0, 1)".to_owned(),
                    ));
                }
            }
            Self::BayesianLogisticRegression {
                x_flat,
                y,
                n_obs,
                dim,
                prior_precision,
            } => {
                if *n_obs == 0 {
                    return Err(GpuError::ZeroSizedBuffer {
                        batch_size: 0,
                        dim: *dim,
                    });
                }
                let expected_x = n_obs.checked_mul(*dim).ok_or(GpuError::ShapeMismatch {
                    expected: usize::MAX,
                    actual: x_flat.len(),
                })?;
                if x_flat.len() != expected_x {
                    return Err(GpuError::ShapeMismatch {
                        expected: expected_x,
                        actual: x_flat.len(),
                    });
                }
                if y.len() != *n_obs {
                    return Err(GpuError::ShapeMismatch {
                        expected: *n_obs,
                        actual: y.len(),
                    });
                }
                if !prior_precision.is_finite() || *prior_precision <= 0.0 {
                    return Err(GpuError::InvalidLaunchShape(
                        "BLR prior_precision must be finite and > 0".to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// A single chart `(weight, center, diag_scale, chol_lower)` in a multi-chart 5-component
/// defensive proposal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DefensiveProposalChart {
    /// Positive chart mixture weight (normalized across all charts in [`DefensiveProposal`]).
    pub weight: f64,
    /// Chart center `mu_k` of length `dim`.
    pub center: Vec<f64>,
    /// Positive diagonal scale `s_k` of length `dim` (used when `chol_lower` is `None`;
    /// may be omitted/empty in JSON when `chol_lower` is provided).
    #[serde(default)]
    pub diag_scale: Vec<f64>,
    /// Optional row-major `[dim * dim]` lower-triangular Cholesky factor `L` with strictly
    /// positive diagonal (`L[i, i] > 0`). When `Some`, defines the affine map
    /// `x = center + L * eps` with exact `log_det = sum_i ln(L[i, i])`.
    #[serde(default)]
    pub chol_lower: Option<Vec<f64>>,
}

/// Multi-chart 5-component defensive mixture proposal `q_0(z)` with precomputed log-normalizers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DefensiveProposal {
    dim: usize,
    charts: Vec<DefensiveProposalChart>,
    /// Precomputed `ln(chart.weight)` for each chart.
    log_chart_weights: Vec<f64>,
    /// Precomputed `sum_j ln(scale_j)` (or `sum_i ln(L[i, i])`) for each chart.
    log_det_scales: Vec<f64>,
    /// Precomputed `L^{-1}` (row-major `[dim * dim]` lower-triangular) for each chart that
    /// specifies `chol_lower`.
    #[serde(default)]
    chol_lower_inv: Vec<Option<Vec<f64>>>,
    /// Precomputed `ln(DEFENSIVE_MIX_WEIGHTS[m])` for `m in 0..5`.
    log_mix_weights: [f64; 5],
    /// Precomputed normalizers for `[N, t_7(1.15), t_3(1.50), t_1^ell(2.00)]` (excluding `log_det`).
    comp_log_norms: [f64; 4],
}

/// Invert a row-major `[dim * dim]` lower-triangular matrix `L` with strictly positive diagonal
/// into a row-major lower-triangular matrix `L_inv` such that `L * L_inv = I`.
fn invert_lower_triangular(l_mat: &[f64], dim: usize) -> Result<Vec<f64>, GpuError> {
    let mut inv = vec![0.0_f64; dim * dim];
    for j in 0..dim {
        let diag_j = l_mat[j * dim + j];
        inv[j * dim + j] = 1.0 / diag_j;
        for i in (j + 1)..dim {
            let row_off = i * dim;
            let mut acc = 0.0_f64;
            for k in j..i {
                acc += l_mat[row_off + k] * inv[k * dim + j];
            }
            let val = -acc / l_mat[row_off + i];
            if !val.is_finite() {
                return Err(GpuError::InvalidLaunchShape(format!(
                    "DefensiveProposal chol_lower inversion produced non-finite entry at [{i},{j}]"
                )));
            }
            inv[row_off + j] = val;
        }
    }
    Ok(inv)
}

impl DefensiveProposal {
    /// Construct a validated multi-chart 5-component defensive proposal, precomputing all
    /// `lgamma`, `L^{-1}`, and log-normalizer constants once.
    ///
    /// # Errors
    /// Returns [`GpuError::InvalidLaunchShape`] or [`GpuError::ShapeMismatch`] if charts are
    /// empty, mismatched in dimension, or have non-positive scales/weights/Cholesky diagonals.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn new(charts: Vec<DefensiveProposalChart>) -> Result<Self, GpuError> {
        if charts.is_empty() {
            return Err(GpuError::InvalidLaunchShape(
                "DefensiveProposal requires at least one chart".to_owned(),
            ));
        }
        let dim = charts[0].center.len();
        if dim == 0 {
            return Err(GpuError::ZeroSizedBuffer {
                batch_size: charts.len(),
                dim: 0,
            });
        }
        let expected_mat = dim.checked_mul(dim).ok_or(GpuError::ShapeMismatch {
            expected: usize::MAX,
            actual: 0,
        })?;
        let mut weight_sum = 0.0_f64;
        for ch in &charts {
            if ch.center.len() != dim {
                return Err(GpuError::ShapeMismatch {
                    expected: dim,
                    actual: ch.center.len(),
                });
            }
            if ch.center.iter().any(|&c| !c.is_finite()) {
                return Err(GpuError::InvalidLaunchShape(
                    "DefensiveProposal center entries must be finite".to_owned(),
                ));
            }
            if !ch.weight.is_finite() || ch.weight <= 0.0 {
                return Err(GpuError::InvalidLaunchShape(
                    "DefensiveProposal chart weights must be finite and > 0".to_owned(),
                ));
            }
            if let Some(ref l_mat) = ch.chol_lower {
                if l_mat.len() != expected_mat {
                    return Err(GpuError::ShapeMismatch {
                        expected: expected_mat,
                        actual: l_mat.len(),
                    });
                }
                for i in 0..dim {
                    let row_off = i * dim;
                    for j in 0..=i {
                        if !l_mat[row_off + j].is_finite() {
                            return Err(GpuError::InvalidLaunchShape(format!(
                                "DefensiveProposal chol_lower[{i},{j}] must be finite"
                            )));
                        }
                    }
                    let diag = l_mat[row_off + i];
                    if diag <= 0.0 {
                        return Err(GpuError::InvalidLaunchShape(format!(
                            "DefensiveProposal chol_lower diagonal [{i},{i}] must be > 0"
                        )));
                    }
                }
                if !ch.diag_scale.is_empty() && ch.diag_scale.len() != dim {
                    return Err(GpuError::ShapeMismatch {
                        expected: dim,
                        actual: ch.diag_scale.len(),
                    });
                }
            } else {
                if ch.diag_scale.len() != dim {
                    return Err(GpuError::ShapeMismatch {
                        expected: dim,
                        actual: ch.diag_scale.len(),
                    });
                }
                if ch.diag_scale.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                    return Err(GpuError::InvalidLaunchShape(
                        "DefensiveProposal diag_scale entries must be finite and > 0".to_owned(),
                    ));
                }
            }
            weight_sum += ch.weight;
        }

        let mut normalized = charts;
        let mut log_chart_weights = Vec::with_capacity(normalized.len());
        let mut log_det_scales = Vec::with_capacity(normalized.len());
        let mut chol_lower_inv = Vec::with_capacity(normalized.len());
        for ch in &mut normalized {
            ch.weight /= weight_sum;
            log_chart_weights.push(ch.weight.max(1e-300).ln());
            if let Some(ref l_mat) = ch.chol_lower {
                let mut log_det = 0.0_f64;
                if ch.diag_scale.is_empty() {
                    ch.diag_scale.reserve_exact(dim);
                    for i in 0..dim {
                        let d_ii = l_mat[i * dim + i];
                        ch.diag_scale.push(d_ii);
                        log_det += d_ii.ln();
                    }
                } else {
                    for i in 0..dim {
                        log_det += l_mat[i * dim + i].ln();
                    }
                }
                log_det_scales.push(log_det);
                chol_lower_inv.push(Some(invert_lower_triangular(l_mat, dim)?));
            } else {
                let log_det: f64 = ch.diag_scale.iter().map(|s| s.ln()).sum();
                log_det_scales.push(log_det);
                chol_lower_inv.push(None);
            }
        }

        let d_f = dim as f64;
        let log_mix_weights = [
            DEFENSIVE_MIX_WEIGHTS[0].ln(),
            DEFENSIVE_MIX_WEIGHTS[1].ln(),
            DEFENSIVE_MIX_WEIGHTS[2].ln(),
            DEFENSIVE_MIX_WEIGHTS[3].ln(),
            DEFENSIVE_MIX_WEIGHTS[4].ln(),
        ];
        let mut comp_log_norms = [0.0_f64; 4];
        comp_log_norms[0] = -d_f * HALF_LN_2PI;
        for &(idx, nu, s) in &ELLIPTICAL_T_SPECS {
            let half_nu_d = f64::midpoint(nu, d_f);
            comp_log_norms[idx] = lgamma_pos(half_nu_d)
                - lgamma_pos(0.5 * nu)
                - 0.5 * d_f * (nu * PI).ln()
                - d_f * s.ln();
        }

        Ok(Self {
            dim,
            charts: normalized,
            log_chart_weights,
            log_det_scales,
            chol_lower_inv,
            log_mix_weights,
            comp_log_norms,
        })
    }

    /// Convenience constructor for a single-chart isotropic defensive proposal centered at `center`.
    ///
    /// # Errors
    /// Returns [`GpuError`] if `center` is empty or `scale <= 0`.
    pub fn single_isotropic(center: Vec<f64>, scale: f64) -> Result<Self, GpuError> {
        let dim = center.len();
        Self::new(vec![DefensiveProposalChart {
            weight: 1.0,
            center,
            diag_scale: vec![scale; dim],
            chol_lower: None,
        }])
    }

    /// Whether any chart in this proposal uses a full lower-triangular Cholesky factor `L`.
    #[must_use]
    pub fn has_cholesky(&self) -> bool {
        self.charts.iter().any(|ch| ch.chol_lower.is_some())
    }

    /// Precomputed lower-triangular inverse `L^{-1}` (row-major `[dim * dim]`) for `chart_idx`,
    /// if that chart specifies a Cholesky factor `L`.
    #[must_use]
    pub fn chol_lower_inv(&self, chart_idx: usize) -> Option<&[f64]> {
        self.chol_lower_inv
            .get(chart_idx)
            .and_then(|opt| opt.as_deref())
    }

    /// Parameter dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Normalized charts.
    #[must_use]
    pub fn charts(&self) -> &[DefensiveProposalChart] {
        &self.charts
    }
}

/// Output of a batched GPU-resident HMC stage (`[n_chains, dim]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchedHmcStageResult {
    /// Final chain positions `[n_chains * dim]` row-major.
    pub positions_flat: Vec<f64>,
    /// Final target log-densities `[n_chains]`.
    pub log_densities: Vec<f64>,
    /// Acceptance indicator per chain (`true` if Metropolis-Hastings step accepted).
    pub accepted: Vec<bool>,
    /// Number of host readbacks performed during this stage (always `1` per stage!).
    pub host_readbacks: usize,
}

/// Reduced importance-sampling posterior summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImportanceWeightSummary {
    /// Estimated log marginal likelihood / normalizing constant `log Z = log(mean_i exp(lw_i))`.
    pub log_evidence: f64,
    /// Kish effective sample size `1 / sum_i w_i^2`.
    pub ess: f64,
    /// Maximum normalized importance weight `max_i w_i`.
    pub max_weight: f64,
    /// Posterior mean vector `[dim]`.
    pub posterior_mean: Vec<f64>,
    /// Posterior marginal variance vector `[dim]`.
    pub posterior_var: Vec<f64>,
}

/// End-to-end batched GPU Cascade result returned by [`VulkanCascadeEngine::run_cascade`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VulkanCascadeBatchResult {
    /// Active execution backend (`"Vulkan(SHADER_F64)"`, `"Mixed(Vulkan(SHADER_F64)+CpuTarget(FP64))"`, or `"CpuReference(FP64)"`).
    pub backend_used: String,
    /// Host Vulkan probe report captured when the engine was created.
    pub adapter_report: VulkanProbeReport,
    /// Number of defensive IS particles evaluated.
    pub n_particles: usize,
    /// Parameter dimension `dim`.
    pub dim: usize,
    /// Importance-sampling log-evidence estimate.
    pub log_evidence: f64,
    /// Kish effective sample size of the defensive IS particles.
    pub ess: f64,
    /// Posterior mean estimate `[dim]`.
    pub posterior_mean: Vec<f64>,
    /// Posterior marginal variance estimate `[dim]`.
    pub posterior_var: Vec<f64>,
    /// Mean Metropolis-Hastings acceptance rate across the batched GPU-resident HMC stage.
    pub hmc_accept_rate: f64,
    /// Total host readbacks across all HMC transitions (`== n_hmc_steps`, i.e. 1 per stage).
    pub hmc_stage_readbacks: usize,
    /// Maximum normalized importance weight `max_i w_i`.
    pub max_weight: f64,
    /// Row-major `[n_particles, dim]` defensive IS proposal draws used to compute the summary.
    #[serde(default)]
    pub draws: Vec<f64>,
    /// Unnormalized importance log-weights `log p(z_i) - log q_0(z_i)` of length `n_particles`.
    #[serde(default)]
    pub log_weights: Vec<f64>,
}

// ============================================================================
// Pure FP64 Math Helpers & CPU Reference Implementation
// ============================================================================

/// Lanczos approximation to `ln Gamma(x)` for `x > 0` (accurate to ~15 digits).
#[must_use]
fn lgamma_pos(x: f64) -> f64 {
    const G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        #[allow(clippy::cast_precision_loss)]
        {
            sum += c / (z + i as f64);
        }
    }
    let t = z + G + 0.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Numerically stable `log(sum_i exp(xs[i]))`.
#[must_use]
fn log_sum_exp(xs: &[f64]) -> f64 {
    let mut max_v = f64::NEG_INFINITY;
    for &x in xs {
        if x > max_v {
            max_v = x;
        }
    }
    if !max_v.is_finite() {
        return max_v;
    }
    let sum: f64 = xs.iter().map(|&x| (x - max_v).exp()).sum();
    max_v + sum.ln()
}

/// Numerically stable `log(1 + exp(x))`.
#[inline]
#[must_use]
fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Deterministic `chi^2(df)` variate for integer `df in {1, 3, 7}` via squared standard normals.
#[inline]
fn sample_chi2_int(df_int: usize, rng: &mut Substream) -> f64 {
    let mut acc = 0.0_f64;
    for _ in 0..df_int {
        let z = rng.normal_f64();
        acc += z * z;
    }
    acc.max(1e-30)
}

/// Sample a whitened 5-component defensive mixture vector `eps` of length `out.len()`.
#[inline]
fn sample_whitened_defensive_eps(comp: usize, rng: &mut Substream, out: &mut [f64]) {
    match comp {
        0 => {
            for e in out.iter_mut() {
                *e = rng.normal_f64();
            }
        }
        1..=3 => {
            let (df_int, df_f, scale) = match comp {
                1 => (7_usize, 7.0_f64, 1.15_f64),
                2 => (3_usize, 3.0_f64, 1.50_f64),
                _ => (1_usize, 1.0_f64, 2.00_f64),
            };
            let chi2 = sample_chi2_int(df_int, rng);
            let mult = scale * (df_f / chi2).sqrt();
            for e in out.iter_mut() {
                *e = mult * rng.normal_f64();
            }
        }
        _ => {
            for e in out.iter_mut() {
                let u = rng.uniform_f64();
                *e = PROD_CAUCHY_SCALE * (PI * (u - 0.5)).tan();
            }
        }
    }
}

/// Generate `M` deterministic particles from the 5-component defensive mixture `proposal` into a
/// contiguous row-major `[M, d]` `BufferDtype::Fp64` [`BatchedDeviceBuffer`].
///
/// Uses `Substream::new(seed, PhaseDomain::Production, 0, particle_idx as u64)` so particle `i`
/// is 100% bit-identical regardless of thread count or batching strategy.
///
/// # Errors
/// Returns [`GpuError`] if `n_particles == 0` or buffer allocation fails.
pub fn generate_defensive_proposals_cpu(
    proposal: &DefensiveProposal,
    n_particles: usize,
    seed: u64,
    device: ExecutionDevice,
) -> Result<BatchedDeviceBuffer, GpuError> {
    let dim = proposal.dim;
    let mut buf = BatchedDeviceBuffer::new(device, n_particles, dim, BufferDtype::Fp64)?;
    let slice = buf
        .as_f64_slice_mut()
        .ok_or_else(|| GpuError::VulkanComputeError {
            message: "expected Fp64 backing slice".to_owned(),
        })?;
    let charts = &proposal.charts;
    slice
        .par_chunks_exact_mut(dim)
        .enumerate()
        .for_each(|(p_idx, out_row)| {
            let mut rng = Substream::new(seed, PhaseDomain::Production, 0, p_idx as u64);
            let k_idx = if charts.len() == 1 {
                0
            } else {
                let u = rng.uniform_f64();
                let mut acc = 0.0;
                let mut chosen = charts.len() - 1;
                for (idx, ch) in charts.iter().enumerate() {
                    acc += ch.weight;
                    if u <= acc {
                        chosen = idx;
                        break;
                    }
                }
                chosen
            };
            let chart = &charts[k_idx];

            let u_comp = rng.uniform_f64();
            let comp = if u_comp < 0.50 {
                0
            } else if u_comp < 0.75 {
                1
            } else if u_comp < 0.90 {
                2
            } else if u_comp < 0.95 {
                3
            } else {
                4
            };

            let mut eps = vec![0.0_f64; dim];
            sample_whitened_defensive_eps(comp, &mut rng, &mut eps);

            if let Some(ref l_mat) = chart.chol_lower {
                // Affine transform: x = center + L * eps (lower-triangular matvec)
                for (i, dst) in out_row.iter_mut().enumerate().take(dim) {
                    let row_off = i * dim;
                    let mut acc = 0.0_f64;
                    for (j, &ej) in eps.iter().enumerate().take(i + 1) {
                        acc += l_mat[row_off + j] * ej;
                    }
                    *dst = chart.center[i] + acc;
                }
            } else {
                for (j, dst) in out_row.iter_mut().enumerate().take(dim) {
                    *dst = chart.center[j] + chart.diag_scale[j] * eps[j];
                }
            }
        });
    Ok(buf)
}

/// CPU FP64 reference evaluation of `log q_0(z)` across `[M, d]` particles.
///
/// # Errors
/// Returns [`GpuError::ShapeMismatch`] if `particles_flat.len() != n_particles * proposal.dim()`.
#[allow(clippy::cast_precision_loss)]
pub fn eval_defensive_log_density_cpu(
    proposal: &DefensiveProposal,
    particles_flat: &[f64],
    n_particles: usize,
) -> Result<Vec<f64>, GpuError> {
    let dim = proposal.dim;
    let expected = n_particles
        .checked_mul(dim)
        .ok_or(GpuError::ShapeMismatch {
            expected: usize::MAX,
            actual: particles_flat.len(),
        })?;
    if particles_flat.len() != expected {
        return Err(GpuError::ShapeMismatch {
            expected,
            actual: particles_flat.len(),
        });
    }
    let d_f = dim as f64;
    let log_norm_c = (PI * PROD_CAUCHY_SCALE).ln();
    let inv_s_prod = 1.0 / PROD_CAUCHY_SCALE;
    let n_charts = proposal.charts.len();

    let out: Vec<f64> = particles_flat
        .par_chunks_exact(dim)
        .map(|z| {
            let mut terms = Vec::with_capacity(n_charts * 5);
            for (k, ch) in proposal.charts.iter().enumerate() {
                let log_pi = proposal.log_chart_weights[k];
                let log_det = proposal.log_det_scales[k];
                let mut q = 0.0_f64;
                let mut lp4 = -log_det;
                if let Some(ref l_mat) = ch.chol_lower {
                    // Exact forward-substitution: solve L * y = z - center.
                    let mut y = vec![0.0_f64; dim];
                    for i in 0..dim {
                        let row_off = i * dim;
                        let mut rhs = z[i] - ch.center[i];
                        for (j, &yj) in y.iter().enumerate().take(i) {
                            rhs -= l_mat[row_off + j] * yj;
                        }
                        let eps = rhs / l_mat[row_off + i];
                        y[i] = eps;
                        q += eps * eps;
                        let r = eps * inv_s_prod;
                        lp4 -= log_norm_c + (r * r).ln_1p();
                    }
                } else {
                    for (j, &zj) in z.iter().enumerate().take(dim) {
                        let eps = (zj - ch.center[j]) / ch.diag_scale[j];
                        q += eps * eps;
                        let r = eps * inv_s_prod;
                        lp4 -= log_norm_c + (r * r).ln_1p();
                    }
                }

                // 0: Gaussian
                let lp0 = proposal.comp_log_norms[0] - log_det - 0.5 * q;
                terms.push(log_pi + proposal.log_mix_weights[0] + lp0);

                // 1..=3: Elliptical Student-t
                for &(idx, nu, s) in &ELLIPTICAL_T_SPECS {
                    let half_nu_d = f64::midpoint(nu, d_f);
                    let lp_t = proposal.comp_log_norms[idx]
                        - log_det
                        - half_nu_d * (q / (nu * s * s)).ln_1p();
                    terms.push(log_pi + proposal.log_mix_weights[idx] + lp_t);
                }

                // 4: Independent product Cauchy
                terms.push(log_pi + proposal.log_mix_weights[4] + lp4);
            }
            log_sum_exp(&terms)
        })
        .collect();
    Ok(out)
}

/// CPU FP64 reference evaluation of batched target `(log_density, grad_log_density)` across `[M, d]`.
///
/// # Errors
/// Returns [`GpuError`] if target parameters or `particles_flat` dimensions are invalid.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn eval_target_log_density_and_grad_cpu(
    target: &VulkanCascadeTarget,
    particles_flat: &[f64],
    n_particles: usize,
) -> Result<(Vec<f64>, Vec<f64>), GpuError> {
    target.validate()?;
    let dim = target.dim();
    let expected = n_particles
        .checked_mul(dim)
        .ok_or(GpuError::ShapeMismatch {
            expected: usize::MAX,
            actual: particles_flat.len(),
        })?;
    if particles_flat.len() != expected {
        return Err(GpuError::ShapeMismatch {
            expected,
            actual: particles_flat.len(),
        });
    }

    let mut log_p = vec![0.0_f64; n_particles];
    let mut grads = vec![0.0_f64; expected];

    match target {
        VulkanCascadeTarget::Gaussian { mean, inv_diag_var } => {
            let log_norm: f64 = -0.5
                * inv_diag_var
                    .iter()
                    .map(|&prec| (2.0 * PI / prec).ln())
                    .sum::<f64>();
            log_p
                .par_iter_mut()
                .zip(grads.par_chunks_exact_mut(dim))
                .zip(particles_flat.par_chunks_exact(dim))
                .for_each(|((lp_out, g_out), x)| {
                    let mut quad = 0.0_f64;
                    for j in 0..dim {
                        let diff = x[j] - mean[j];
                        let p_diff = inv_diag_var[j] * diff;
                        quad += diff * p_diff;
                        g_out[j] = -p_diff;
                    }
                    *lp_out = log_norm - 0.5 * quad;
                });
        }
        VulkanCascadeTarget::AffineGaussian {
            mean,
            precision_chol_lower,
            dim: d,
        } => {
            let d = *d;
            let mut log_det = 0.0_f64;
            for i in 0..d {
                log_det += precision_chol_lower[i * d + i].ln();
            }
            let log_norm = log_det - (d as f64) * HALF_LN_2PI;
            log_p
                .par_iter_mut()
                .zip(grads.par_chunks_exact_mut(d))
                .zip(particles_flat.par_chunks_exact(d))
                .for_each(|((lp_out, g_out), x)| {
                    // u = L^T (x - mean), where L is lower triangular (L[r, c] = 0 for c > r).
                    // u[c] = sum_{r >= c} L[r, c] * (x[r] - mean[r])
                    let mut u = vec![0.0_f64; d];
                    let mut quad = 0.0_f64;
                    for c in 0..d {
                        let mut acc = 0.0_f64;
                        for r in c..d {
                            acc += precision_chol_lower[r * d + c] * (x[r] - mean[r]);
                        }
                        u[c] = acc;
                        quad += acc * acc;
                    }
                    // grad = -L * u: grad[r] = -sum_{c <= r} L[r, c] * u[c]
                    for (r, g_slot) in g_out.iter_mut().enumerate().take(d) {
                        let mut acc = 0.0_f64;
                        let row_off = r * d;
                        for (c, &uc) in u.iter().enumerate().take(r + 1) {
                            acc += precision_chol_lower[row_off + c] * uc;
                        }
                        *g_slot = -acc;
                    }
                    *lp_out = log_norm - 0.5 * quad;
                });
        }
        VulkanCascadeTarget::BimodalMixture {
            mode_a,
            mode_b,
            sigma_a,
            sigma_b,
            weight_a,
        } => {
            let d_f = dim as f64;
            let inv_var_first = 1.0 / (sigma_a * sigma_a);
            let inv_var_second = 1.0 / (sigma_b * sigma_b);
            let log_weight_first = weight_a.ln() - d_f * (HALF_LN_2PI + sigma_a.ln());
            let log_weight_second = (1.0 - weight_a).ln() - d_f * (HALF_LN_2PI + sigma_b.ln());

            log_p
                .par_iter_mut()
                .zip(grads.par_chunks_exact_mut(dim))
                .zip(particles_flat.par_chunks_exact(dim))
                .for_each(|((lp_out, g_out), x)| {
                    let mut sq_a = 0.0_f64;
                    let mut sq_b = 0.0_f64;
                    for j in 0..dim {
                        let da = x[j] - mode_a[j];
                        let db = x[j] - mode_b[j];
                        sq_a += da * da;
                        sq_b += db * db;
                    }
                    let la = log_weight_first - 0.5 * inv_var_first * sq_a;
                    let lb = log_weight_second - 0.5 * inv_var_second * sq_b;
                    let m = la.max(lb);
                    let ea = (la - m).exp();
                    let eb = (lb - m).exp();
                    let z = ea + eb;
                    let ra = ea / z;
                    let rb = eb / z;
                    *lp_out = m + z.ln();
                    for j in 0..dim {
                        g_out[j] = -ra * inv_var_first * (x[j] - mode_a[j])
                            - rb * inv_var_second * (x[j] - mode_b[j]);
                    }
                });
        }
        VulkanCascadeTarget::BayesianLogisticRegression {
            x_flat,
            y,
            n_obs,
            dim: d,
            prior_precision,
        } => {
            let d = *d;
            let n_obs = *n_obs;
            let tau = *prior_precision;
            let log_prior_norm = -0.5 * (d as f64) * (2.0 * PI / tau).ln();
            log_p
                .par_iter_mut()
                .zip(grads.par_chunks_exact_mut(d))
                .zip(particles_flat.par_chunks_exact(d))
                .for_each(|((lp_out, g_out), beta)| {
                    for j in 0..d {
                        g_out[j] = -tau * beta[j];
                    }
                    let mut quad = 0.0_f64;
                    for &bj in beta {
                        quad += bj * bj;
                    }
                    let mut ll = log_prior_norm - 0.5 * tau * quad;
                    for n in 0..n_obs {
                        let x_row = &x_flat[n * d..(n + 1) * d];
                        let mut eta = 0.0_f64;
                        for j in 0..d {
                            eta += x_row[j] * beta[j];
                        }
                        ll += y[n] * eta - softplus(eta);
                        let prob = 1.0 / (1.0 + (-eta).exp());
                        let resid = y[n] - prob;
                        for j in 0..d {
                            g_out[j] += resid * x_row[j];
                        }
                    }
                    *lp_out = ll;
                });
        }
    }

    Ok((log_p, grads))
}

/// CPU FP64 reference reduction of importance weights `[M]` and particles `[M, d]` into
/// `log_evidence`, `ess`, `posterior_mean`, and `posterior_var`.
///
/// # Errors
/// Returns [`GpuError::ShapeMismatch`] or [`GpuError::ZeroSizedBuffer`] on invalid shapes.
#[allow(clippy::cast_precision_loss)]
pub fn reduce_importance_weights_cpu(
    log_weights: &[f64],
    particles_flat: &[f64],
    dim: usize,
) -> Result<ImportanceWeightSummary, GpuError> {
    let n = log_weights.len();
    if n == 0 || dim == 0 {
        return Err(GpuError::ZeroSizedBuffer { batch_size: n, dim });
    }
    let expected = n.checked_mul(dim).ok_or(GpuError::ShapeMismatch {
        expected: usize::MAX,
        actual: particles_flat.len(),
    })?;
    if particles_flat.len() != expected {
        return Err(GpuError::ShapeMismatch {
            expected,
            actual: particles_flat.len(),
        });
    }

    let lse = log_sum_exp(log_weights);
    let log_evidence = lse - (n as f64).ln();

    let mut sum_w2 = 0.0_f64;
    let mut max_weight = 0.0_f64;
    let mut mean = vec![0.0_f64; dim];
    let mut second_moment = vec![0.0_f64; dim];

    for (i, &lw) in log_weights.iter().enumerate() {
        let w = if lw.is_finite() && lse.is_finite() {
            (lw - lse).exp()
        } else {
            0.0
        };
        if w > max_weight {
            max_weight = w;
        }
        sum_w2 += w * w;
        let row = &particles_flat[i * dim..(i + 1) * dim];
        for j in 0..dim {
            let x = row[j];
            mean[j] += w * x;
            second_moment[j] += w * x * x;
        }
    }

    let ess = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { 0.0 };
    let mut var = vec![0.0_f64; dim];
    for j in 0..dim {
        var[j] = (second_moment[j] - mean[j] * mean[j]).max(0.0);
    }

    Ok(ImportanceWeightSummary {
        log_evidence,
        ess,
        max_weight,
        posterior_mean: mean,
        posterior_var: var,
    })
}

/// CPU FP64 reference batched HMC stage (`[n_chains, dim]`) with `n_leapfrog` steps.
fn run_batched_hmc_stage_cpu(
    target: &VulkanCascadeTarget,
    init_q: &[f64],
    n_chains: usize,
    n_leapfrog: usize,
    step_size: f64,
    seed: u64,
    step_idx_base: u64,
) -> Result<BatchedHmcStageResult, GpuError> {
    let dim = target.dim();
    let (lp_init, grad_init) = eval_target_log_density_and_grad_cpu(target, init_q, n_chains)?;

    // Sample initial momenta p0 ~ N(0, I) and MH uniforms u ~ U(0, 1) deterministically.
    let mut p0 = vec![0.0_f64; n_chains * dim];
    let mut mh_u = vec![0.0_f64; n_chains];
    for c in 0..n_chains {
        let mut rng = Substream::new(
            seed,
            PhaseDomain::Production,
            u32::try_from(c).unwrap_or(u32::MAX),
            step_idx_base,
        );
        for j in 0..dim {
            p0[c * dim + j] = rng.normal_f64();
        }
        mh_u[c] = rng.uniform_f64();
    }

    let mut q = init_q.to_vec();
    let mut p = p0.clone();
    let mut grad = grad_init;

    // Half momentum step
    for i in 0..q.len() {
        p[i] += 0.5 * step_size * grad[i];
    }

    let mut lp_prop = lp_init.clone();
    for lf in 0..n_leapfrog {
        for i in 0..q.len() {
            q[i] += step_size * p[i];
        }
        let (lp_new, grad_new) = eval_target_log_density_and_grad_cpu(target, &q, n_chains)?;
        lp_prop = lp_new;
        grad = grad_new;
        let mult = if lf + 1 == n_leapfrog { 0.5 } else { 1.0 };
        for i in 0..q.len() {
            p[i] += mult * step_size * grad[i];
        }
    }

    let mut final_q = init_q.to_vec();
    let mut final_lp = lp_init;
    let mut accepted = vec![false; n_chains];

    for c in 0..n_chains {
        let base = c * dim;
        let mut k_init = 0.0_f64;
        let mut k_prop = 0.0_f64;
        for j in 0..dim {
            k_init += 0.5 * p0[base + j] * p0[base + j];
            k_prop += 0.5 * p[base + j] * p[base + j];
        }
        let log_alpha = (lp_prop[c] - k_prop) - (final_lp[c] - k_init);
        if log_alpha.is_finite() && (log_alpha >= 0.0 || mh_u[c].ln() < log_alpha) {
            final_q[base..base + dim].copy_from_slice(&q[base..base + dim]);
            final_lp[c] = lp_prop[c];
            accepted[c] = true;
        }
    }

    Ok(BatchedHmcStageResult {
        positions_flat: final_q,
        log_densities: final_lp,
        accepted,
        host_readbacks: 0,
    })
}

// ============================================================================
// Vulkan SHADER_F64 Batched Cascade Kernels (behind #[cfg(feature = "vulkan")])
// ============================================================================

#[cfg(feature = "vulkan")]
mod vulkan_backend {
    use std::collections::HashMap;
    use std::fmt;
    use std::sync::{Arc, Mutex, OnceLock};

    use super::{
        BatchedHmcStageResult, DefensiveProposal, GpuError, VulkanCascadeTarget,
        eval_target_log_density_and_grad_cpu,
    };
    use crate::device::vulkan::{
        VulkanComputeContext, compile_pipeline, f64_slice_as_ne_bytes, readback_staging_buffer,
    };
    use crate::device::{VULKAN_WORKGROUP_SIZE, validate_vulkan_launch_shape};
    use numenomics_core::rng::{PhaseDomain, Substream};

    /// Portable pure-arithmetic WGSL `SHADER_F64` transcendental helpers (`exp_f64`, `log_f64`).
    ///
    /// SPIR-V `GLSL.std.450` `Exp`/`Log` only support 16-bit and 32-bit floats, so Naga rejects
    /// `exp(f64)` and `log(f64)` in WGSL `SHADER_F64`. These helpers use Cody–Waite range
    /// reduction + pure `f64` power-of-2 scaling + high-order Horner polynomials (< 1e-14 rel. err).
    macro_rules! f64_math_wgsl {
        () => {
            r"
fn exp_f64(x: f64) -> f64 {
    if (x <= -745.0lf) {
        return 0.0lf;
    }
    if (x >= 709.782712893384lf) {
        return 1.7976931348623157e308lf;
    }
    let inv_ln2: f64 = 1.44269504088896340736lf;
    let ln2_hi: f64 = 0.69314718055966295651lf;
    let ln2_lo: f64 = 2.82352905630315771226e-13lf;
    let k_f = floor(x * inv_ln2 + 0.5lf);
    let r = (x - k_f * ln2_hi) - k_f * ln2_lo;
    // Degree-13 Taylor polynomial for exp(r) on |r| <= ln(2)/2 (~0.3466); truncation < 4e-18.
    var p: f64 = 1.6059043836821614599e-10lf;
    p = p * r + 2.0876756987868098979e-9lf;
    p = p * r + 2.5052108385441718775e-8lf;
    p = p * r + 2.7557319223985890653e-7lf;
    p = p * r + 2.7557319223985890653e-6lf;
    p = p * r + 2.4801587301587301587e-5lf;
    p = p * r + 1.9841269841269841270e-4lf;
    p = p * r + 1.3888888888888888889e-3lf;
    p = p * r + 8.3333333333333333333e-3lf;
    p = p * r + 4.1666666666666666667e-2lf;
    p = p * r + 1.6666666666666666667e-1lf;
    p = p * r + 0.5lf;
    p = p * r + 1.0lf;
    p = p * r + 1.0lf;

    var res: f64 = p;
    var n: i32 = i32(k_f);
    if (n > 0) {
        if (n > 512) {
            res = res * 1.3407807929942597e154lf;
            n = n - 512;
        }
        var b: f64 = 2.0lf;
        for (var bit: i32 = 0; bit < 10; bit = bit + 1) {
            if ((n & 1) != 0) {
                res = res * b;
            }
            n = n >> 1;
            if (n == 0) {
                break;
            }
            b = b * b;
        }
    } else if (n < 0) {
        n = -n;
        if (n > 512) {
            res = res * 7.458340731200207e-155lf;
            n = n - 512;
        }
        if (n > 512) {
            res = res * 7.458340731200207e-155lf;
            n = n - 512;
        }
        var b: f64 = 0.5lf;
        for (var bit: i32 = 0; bit < 10; bit = bit + 1) {
            if ((n & 1) != 0) {
                res = res * b;
            }
            n = n >> 1;
            if (n == 0) {
                break;
            }
            b = b * b;
        }
    }
    return res;
}

fn log_f64(x_in: f64) -> f64 {
    if (x_in <= 0.0lf) {
        return -1.0e300lf;
    }
    var m: f64 = x_in;
    var e: i32 = 0;
    if (m >= 1.3407807929942597e154lf) { m = m * 7.458340731200207e-155lf; e = e + 512; }
    if (m < 7.458340731200207e-155lf)  { m = m * 1.3407807929942597e154lf; e = e - 512; }
    if (m < 7.458340731200207e-155lf)  { m = m * 1.3407807929942597e154lf; e = e - 512; }
    if (m >= 1.157920892373162e77lf)   { m = m * 8.636168555094445e-78lf;  e = e + 256; }
    if (m < 8.636168555094445e-78lf)   { m = m * 1.157920892373162e77lf;   e = e - 256; }
    if (m >= 3.402823669209385e38lf)   { m = m * 2.9387358770557188e-39lf; e = e + 128; }
    if (m < 2.9387358770557188e-39lf)  { m = m * 3.402823669209385e38lf;   e = e - 128; }
    if (m >= 1.8446744073709552e19lf)  { m = m * 5.421010862427522e-20lf;  e = e + 64;  }
    if (m < 5.421010862427522e-20lf)   { m = m * 1.8446744073709552e19lf;  e = e - 64;  }
    if (m >= 4294967296.0lf)           { m = m * 2.3283064365386963e-10lf; e = e + 32;  }
    if (m < 2.3283064365386963e-10lf)  { m = m * 4294967296.0lf;           e = e - 32;  }
    if (m >= 65536.0lf)                { m = m * 1.52587890625e-5lf;       e = e + 16;  }
    if (m < 1.52587890625e-5lf)        { m = m * 65536.0lf;                e = e - 16;  }
    if (m >= 256.0lf)                  { m = m * 0.00390625lf;             e = e + 8;   }
    if (m < 0.00390625lf)              { m = m * 256.0lf;                  e = e - 8;   }
    if (m >= 16.0lf)                   { m = m * 0.0625lf;                 e = e + 4;   }
    if (m < 0.0625lf)                  { m = m * 16.0lf;                   e = e - 4;   }
    if (m >= 4.0lf)                    { m = m * 0.25lf;                   e = e + 2;   }
    if (m < 0.25lf)                    { m = m * 4.0lf;                    e = e - 2;   }
    if (m >= 2.0lf)                    { m = m * 0.5lf;                    e = e + 1;   }
    if (m < 0.5lf)                     { m = m * 2.0lf;                    e = e - 1;   }
    if (m > 1.4142135623730951lf) {
        m = m * 0.5lf;
        e = e + 1;
    } else if (m < 0.7071067811865476lf) {
        m = m * 2.0lf;
        e = e - 1;
    }
    let u = (m - 1.0lf) / (m + 1.0lf);
    let u2 = u * u;
    let poly = 1.0lf + u2 * (
        0.33333333333333333333lf + u2 * (
        0.2lf + u2 * (
        0.14285714285714285714lf + u2 * (
        0.11111111111111111111lf + u2 * (
        0.09090909090909090909lf + u2 * (
        0.07692307692307692308lf + u2 * (
        0.06666666666666666667lf + u2 *
        0.05882352941176470588lf)))))));
    return f64(e) * 0.69314718055994530942lf + 2.0lf * u * poly;
}
"
        };
    }

    /// WGSL `SHADER_F64` batched 5-component defensive mixture `log q_0(z)` kernel.
    pub(super) const DEFENSIVE_LOGP_F64_WGSL: &str = concat!(
        "enable wgpu_f64;\n",
        f64_math_wgsl!(),
        r"

struct Params {
    n_particles: u32,
    dim: u32,
    n_charts: u32,
    has_chol: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> particles: array<f64>;
// Packed chart_meta:
// [0..4]: comp_log_norms[0..4]
// [4..9]: log_mix_weights[0..5]
// [9..9 + n_charts]: log_chart_weights
// [9 + n_charts..9 + 2*n_charts]: log_det_scales
@group(0) @binding(2) var<storage, read> chart_meta: array<f64>;
// Packed chart_geom:
// If has_chol == 0: centers [n_charts * dim] followed by diag_scales [n_charts * dim]
// If has_chol == 1: centers [n_charts * dim] followed by row-major lower-triangular L_inv [n_charts * dim * dim]
@group(0) @binding(3) var<storage, read> chart_geom: array<f64>;
@group(0) @binding(4) var<storage, read_write> out_logq: array<f64>;

@compute @workgroup_size(64)
fn defensive_logp_f64(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n_particles) {
        return;
    }
    let dim = params.dim;
    let d_f = f64(dim);
    let n_charts = params.n_charts;
    let base = idx * dim;
    let geom_scale_off = n_charts * dim;

    let log_norm_c: f64 = 1.83787706640934548356lf; // ln(2 * pi)
    let inv_s_prod: f64 = 0.5lf;

    // Single-pass online log-sum-exp without dynamic array allocation (halves global memory reads).
    var max_term: f64 = -1.0e300lf;
    var sum_exp: f64 = 0.0lf;
    for (var k: u32 = 0u; k < n_charts; k = k + 1u) {
        let log_pi = chart_meta[9u + k];
        let log_det = chart_meta[9u + n_charts + k];
        let c_off = k * dim;
        var q: f64 = 0.0lf;
        var lp4: f64 = -log_det;
        if (params.has_chol == 0u) {
            for (var j: u32 = 0u; j < dim; j = j + 1u) {
                let eps = (particles[base + j] - chart_geom[c_off + j]) / chart_geom[geom_scale_off + c_off + j];
                q = q + eps * eps;
                let r = eps * inv_s_prod;
                lp4 = lp4 - (log_norm_c + log_f64(1.0lf + r * r));
            }
        } else {
            let mat_off = geom_scale_off + k * dim * dim;
            for (var i: u32 = 0u; i < dim; i = i + 1u) {
                let row_off = mat_off + i * dim;
                var eps: f64 = 0.0lf;
                for (var j: u32 = 0u; j <= i; j = j + 1u) {
                    eps = eps + chart_geom[row_off + j] * (particles[base + j] - chart_geom[c_off + j]);
                }
                q = q + eps * eps;
                let r = eps * inv_s_prod;
                lp4 = lp4 - (log_norm_c + log_f64(1.0lf + r * r));
            }
        }

        let t0 = log_pi + chart_meta[4u] + chart_meta[0u] - log_det - 0.5lf * q;
        let t1 = log_pi + chart_meta[5u] + chart_meta[1u] - log_det - 0.5lf * (7.0lf + d_f) * log_f64(1.0lf + q / (7.0lf * 1.15lf * 1.15lf));
        let t2 = log_pi + chart_meta[6u] + chart_meta[2u] - log_det - 0.5lf * (3.0lf + d_f) * log_f64(1.0lf + q / (3.0lf * 1.50lf * 1.50lf));
        let t3 = log_pi + chart_meta[7u] + chart_meta[3u] - log_det - 0.5lf * (1.0lf + d_f) * log_f64(1.0lf + q / 4.0lf);
        let t4 = log_pi + chart_meta[8u] + lp4;

        let chart_max = max(t0, max(t1, max(t2, max(t3, t4))));
        let new_max = max(max_term, chart_max);
        if (k > 0u) {
            sum_exp = sum_exp * exp_f64(max_term - new_max);
        }
        max_term = new_max;
        sum_exp = sum_exp + exp_f64(t0 - max_term) + exp_f64(t1 - max_term) + exp_f64(t2 - max_term) + exp_f64(t3 - max_term) + exp_f64(t4 - max_term);
    }

    out_logq[idx] = max_term + log_f64(sum_exp);
}
"
    );

    /// WGSL `SHADER_F64` batched diagonal Gaussian log-density & gradient kernel.
    pub(super) const TARGET_GAUSSIAN_F64_WGSL: &str = r"
enable wgpu_f64;

struct Params {
    n_particles: u32,
    dim: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> states: array<f64>;
// Packed model: [0] = log_norm, [1..1+dim] = mean, [1+dim..1+2*dim] = inv_diag_var
@group(0) @binding(2) var<storage, read> model: array<f64>;
@group(0) @binding(3) var<storage, read_write> out_lp: array<f64>;
@group(0) @binding(4) var<storage, read_write> out_grad: array<f64>;

@compute @workgroup_size(64)
fn target_gaussian_f64(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n_particles) {
        return;
    }
    let dim = params.dim;
    let base = idx * dim;
    let log_norm = model[0u];
    var quad: f64 = 0.0lf;
    for (var j: u32 = 0u; j < dim; j = j + 1u) {
        let diff = states[base + j] - model[1u + j];
        let p_diff = model[1u + dim + j] * diff;
        quad = quad + diff * p_diff;
        out_grad[base + j] = -p_diff;
    }
    out_lp[idx] = log_norm - 0.5lf * quad;
}
";

    /// WGSL `SHADER_F64` batched bimodal spherical Gaussian mixture log-density & gradient kernel.
    pub(super) const TARGET_BIMODAL_F64_WGSL: &str = concat!(
        "enable wgpu_f64;\n",
        f64_math_wgsl!(),
        r"

struct Params {
    n_particles: u32,
    dim: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> states: array<f64>;
// Packed model: [0]=log_wa, [1]=log_wb, [2]=inv_va, [3]=inv_vb,
// [4..4+dim]=mode_a, [4+dim..4+2*dim]=mode_b
@group(0) @binding(2) var<storage, read> model: array<f64>;
@group(0) @binding(3) var<storage, read_write> out_lp: array<f64>;
@group(0) @binding(4) var<storage, read_write> out_grad: array<f64>;

@compute @workgroup_size(64)
fn target_bimodal_f64(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n_particles) {
        return;
    }
    let dim = params.dim;
    let base = idx * dim;
    let log_wa = model[0u];
    let log_wb = model[1u];
    let inv_va = model[2u];
    let inv_vb = model[3u];

    var sq_a: f64 = 0.0lf;
    var sq_b: f64 = 0.0lf;
    for (var j: u32 = 0u; j < dim; j = j + 1u) {
        let x = states[base + j];
        let da = x - model[4u + j];
        let db = x - model[4u + dim + j];
        sq_a = sq_a + da * da;
        sq_b = sq_b + db * db;
    }
    let la = log_wa - 0.5lf * inv_va * sq_a;
    let lb = log_wb - 0.5lf * inv_vb * sq_b;
    let m = max(la, lb);
    let ea = exp_f64(la - m);
    let eb = exp_f64(lb - m);
    let z = ea + eb;
    let ra = ea / z;
    let rb = eb / z;
    out_lp[idx] = m + log_f64(z);
    for (var j: u32 = 0u; j < dim; j = j + 1u) {
        let x = states[base + j];
        out_grad[base + j] = -ra * inv_va * (x - model[4u + j]) - rb * inv_vb * (x - model[4u + dim + j]);
    }
}
"
    );

    /// WGSL `SHADER_F64` batched Bayesian Logistic Regression (BLR) log-density & gradient kernel.
    pub(super) const TARGET_BLR_F64_WGSL: &str = concat!(
        "enable wgpu_f64;\n",
        f64_math_wgsl!(),
        r"

struct Params {
    n_particles: u32,
    dim: u32,
    n_obs: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> states: array<f64>;
// Packed model: [0]=tau, [1]=log_prior_norm, [2..2+n_obs]=y, [2+n_obs..2+n_obs+n_obs*dim]=x_flat
@group(0) @binding(2) var<storage, read> model: array<f64>;
@group(0) @binding(3) var<storage, read_write> out_lp: array<f64>;
@group(0) @binding(4) var<storage, read_write> out_grad: array<f64>;

@compute @workgroup_size(64)
fn target_blr_f64(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n_particles) {
        return;
    }
    let dim = params.dim;
    let n_obs = params.n_obs;
    let base = idx * dim;
    let tau = model[0u];
    let log_prior_norm = model[1u];
    let x_off = 2u + n_obs;

    var quad: f64 = 0.0lf;
    for (var j: u32 = 0u; j < dim; j = j + 1u) {
        let b = states[base + j];
        quad = quad + b * b;
        out_grad[base + j] = -tau * b;
    }
    var ll: f64 = log_prior_norm - 0.5lf * tau * quad;

    for (var n: u32 = 0u; n < n_obs; n = n + 1u) {
        let row_off = x_off + n * dim;
        var eta: f64 = 0.0lf;
        for (var j: u32 = 0u; j < dim; j = j + 1u) {
            eta = eta + model[row_off + j] * states[base + j];
        }
        var sp: f64 = 0.0lf;
        var prob: f64 = 0.0lf;
        if (eta >= 0.0lf) {
            let e = exp_f64(-eta);
            sp = eta + log_f64(1.0lf + e);
            prob = 1.0lf / (1.0lf + e);
        } else {
            let e = exp_f64(eta);
            sp = log_f64(1.0lf + e);
            prob = e / (1.0lf + e);
        }
        let yn = model[2u + n];
        ll = ll + yn * eta - sp;
        let resid = yn - prob;
        for (var j: u32 = 0u; j < dim; j = j + 1u) {
            out_grad[base + j] = out_grad[base + j] + resid * model[row_off + j];
        }
    }
    out_lp[idx] = ll;
}
"
    );

    /// WGSL `SHADER_F64` GPU-resident leapfrog `axpy` update (`dst[i] = dst[i] + alpha * src[i]`).
    /// Used to keep `[n_chains, dim]` positions `q` and momenta `p` resident on the GPU across
    /// all `n_leapfrog` steps with a single host readback per HMC stage.
    pub(super) const LEAPFROG_AXPY_F64_WGSL: &str = r"
enable wgpu_f64;

struct AxpyParams {
    len: u32,
    _pad0: u32,
    alpha_lo: u32,
    alpha_hi: u32,
}

@group(0) @binding(0) var<uniform> params: AxpyParams;
@group(0) @binding(1) var<storage, read> src: array<f64>;
@group(0) @binding(2) var<storage, read_write> dst: array<f64>;
@group(0) @binding(3) var<storage, read> alpha_buf: array<f64>;

@compute @workgroup_size(64)
fn leapfrog_axpy_f64(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.len) {
        return;
    }
    dst[i] = dst[i] + alpha_buf[0u] * src[i];
}
";

    /// Monotonically-growing GPU & staging buffer pool reused across Vulkan Cascade dispatches.
    #[derive(Default)]
    struct CascadeScratchPool {
        states: Option<(u64, wgpu::Buffer)>,
        lp_out: Option<(u64, wgpu::Buffer)>,
        lp_staging: Option<(u64, wgpu::Buffer)>,
        grad_out: Option<(u64, wgpu::Buffer)>,
        grad_staging: Option<(u64, wgpu::Buffer)>,
        logq_out: Option<(u64, wgpu::Buffer)>,
        logq_staging: Option<(u64, wgpu::Buffer)>,
        hmc_target_params: Option<(u64, wgpu::Buffer)>,
        hmc_axpy_params: Option<(u64, wgpu::Buffer)>,
        hmc_half_eps: Option<(u64, wgpu::Buffer)>,
        hmc_full_eps: Option<(u64, wgpu::Buffer)>,
        hmc_model: Option<(u64, wgpu::Buffer)>,
        hmc_q: Option<(u64, wgpu::Buffer)>,
        hmc_p: Option<(u64, wgpu::Buffer)>,
        hmc_lp_init: Option<(u64, wgpu::Buffer)>,
        hmc_lp_prop: Option<(u64, wgpu::Buffer)>,
        hmc_grad: Option<(u64, wgpu::Buffer)>,
        hmc_staging: Option<(u64, wgpu::Buffer)>,
    }

    impl CascadeScratchPool {
        fn ensure_buf<'a>(
            slot: &'a mut Option<(u64, wgpu::Buffer)>,
            dev: &wgpu::Device,
            label: &str,
            min_bytes: u64,
            usage: wgpu::BufferUsages,
        ) -> &'a wgpu::Buffer {
            let need = min_bytes.max(16);
            let realloc = slot.as_ref().is_none_or(|(cap, _)| *cap < need);
            if realloc {
                let buf = dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: need,
                    usage,
                    mapped_at_creation: false,
                });
                *slot = Some((need, buf));
            }
            &slot.as_ref().expect("buffer just allocated").1
        }
    }

    /// Global cache of compiled `VulkanCascadePipelines` keyed by Vulkan adapter index.
    static PIPELINE_CACHE: OnceLock<Mutex<HashMap<usize, Arc<VulkanCascadePipelines>>>> =
        OnceLock::new();

    pub(super) struct VulkanCascadePipelines {
        ctx: Arc<VulkanComputeContext>,
        defensive_logp: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
        target_gaussian: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
        target_bimodal: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
        target_blr: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
        leapfrog_axpy: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
        scratch_pool: Mutex<CascadeScratchPool>,
    }

    impl fmt::Debug for VulkanCascadePipelines {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("VulkanCascadePipelines")
                .field("adapter", &self.ctx.adapter_info().name)
                .finish_non_exhaustive()
        }
    }

    impl VulkanCascadePipelines {
        pub(super) fn get_or_init(
            adapter_idx: usize,
            ctx: Arc<VulkanComputeContext>,
        ) -> Result<Arc<Self>, GpuError> {
            let cache = PIPELINE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
            if let Ok(guard) = cache.lock()
                && let Some(existing) = guard.get(&adapter_idx)
            {
                return Ok(Arc::clone(existing));
            }
            let built = Arc::new(Self::new(ctx)?);
            if let Ok(mut guard) = cache.lock() {
                let entry = guard
                    .entry(adapter_idx)
                    .or_insert_with(|| Arc::clone(&built));
                return Ok(Arc::clone(entry));
            }
            Ok(built)
        }

        pub(super) fn new(ctx: Arc<VulkanComputeContext>) -> Result<Self, GpuError> {
            if !ctx.supports_shader_f64() {
                return Err(GpuError::Fp64UnsupportedOnVulkan);
            }
            let dev = ctx.device();
            let defensive_logp = compile_pipeline(
                dev,
                "numenomics-cascade-defensive-logp-f64",
                "numenomics-cascade-defensive-logp-f64-pipe",
                DEFENSIVE_LOGP_F64_WGSL,
                "defensive_logp_f64",
            );
            let target_gaussian = compile_pipeline(
                dev,
                "numenomics-cascade-gaussian-f64",
                "numenomics-cascade-gaussian-f64-pipe",
                TARGET_GAUSSIAN_F64_WGSL,
                "target_gaussian_f64",
            );
            let target_bimodal = compile_pipeline(
                dev,
                "numenomics-cascade-bimodal-f64",
                "numenomics-cascade-bimodal-f64-pipe",
                TARGET_BIMODAL_F64_WGSL,
                "target_bimodal_f64",
            );
            let target_blr = compile_pipeline(
                dev,
                "numenomics-cascade-blr-f64",
                "numenomics-cascade-blr-f64-pipe",
                TARGET_BLR_F64_WGSL,
                "target_blr_f64",
            );
            let leapfrog_axpy = compile_pipeline(
                dev,
                "numenomics-cascade-leapfrog-axpy-f64",
                "numenomics-cascade-leapfrog-axpy-f64-pipe",
                LEAPFROG_AXPY_F64_WGSL,
                "leapfrog_axpy_f64",
            );
            Ok(Self {
                ctx,
                defensive_logp,
                target_gaussian,
                target_bimodal,
                target_blr,
                leapfrog_axpy,
                scratch_pool: Mutex::new(CascadeScratchPool::default()),
            })
        }

        fn create_upload_storage(&self, label: &str, data: &[f64]) -> wgpu::Buffer {
            let bytes = f64_slice_as_ne_bytes(data);
            let buf = self.ctx.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (bytes.len() as u64).max(16),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.ctx.queue().write_buffer(&buf, 0, bytes);
            buf
        }

        fn create_uniform(&self, label: &str, words: [u32; 4]) -> wgpu::Buffer {
            let mut raw = [0_u8; 16];
            for (i, w) in words.iter().enumerate() {
                raw[i * 4..(i + 1) * 4].copy_from_slice(&w.to_ne_bytes());
            }
            let buf = self.ctx.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.ctx.queue().write_buffer(&buf, 0, &raw);
            buf
        }

        #[allow(clippy::too_many_lines)]
        pub(super) fn eval_defensive_log_density(
            &self,
            proposal: &DefensiveProposal,
            particles_flat: &[f64],
            n_particles: usize,
        ) -> Result<Vec<f64>, GpuError> {
            let dim = proposal.dim;
            let (n_u32, dim_u32, _) =
                validate_vulkan_launch_shape(n_particles, dim, particles_flat.len())?;
            let n_charts_u32 = u32::try_from(proposal.charts.len()).map_err(|_| {
                GpuError::LaunchDimensionOverflow {
                    detail: "n_charts exceeds u32::MAX".to_owned(),
                }
            })?;
            let wg = n_u32.div_ceil(VULKAN_WORKGROUP_SIZE);
            if wg > self.ctx.limits().max_compute_workgroups_per_dimension {
                return Err(GpuError::InvalidLaunchShape(format!(
                    "defensive_logp workgroups {wg} exceeds limit"
                )));
            }

            let mut chart_meta = Vec::with_capacity(9 + 2 * proposal.charts.len());
            chart_meta.extend_from_slice(&proposal.comp_log_norms);
            chart_meta.extend_from_slice(&proposal.log_mix_weights);
            chart_meta.extend_from_slice(&proposal.log_chart_weights);
            chart_meta.extend_from_slice(&proposal.log_det_scales);

            let has_chol = proposal.has_cholesky();
            let has_chol_u32 = u32::from(has_chol);
            let mut chart_geom = if has_chol {
                Vec::with_capacity(proposal.charts.len() * (dim + dim * dim))
            } else {
                Vec::with_capacity(2 * proposal.charts.len() * dim)
            };
            for ch in &proposal.charts {
                chart_geom.extend_from_slice(&ch.center);
            }
            if has_chol {
                for (k, ch) in proposal.charts.iter().enumerate() {
                    if let Some(ref l_inv) = proposal.chol_lower_inv[k] {
                        chart_geom.extend_from_slice(l_inv);
                    } else {
                        let start = chart_geom.len();
                        chart_geom.resize(start + dim * dim, 0.0);
                        for i in 0..dim {
                            chart_geom[start + i * dim + i] = 1.0 / ch.diag_scale[i];
                        }
                    }
                }
            } else {
                for ch in &proposal.charts {
                    chart_geom.extend_from_slice(&ch.diag_scale);
                }
            }

            let params_buf = self.create_uniform(
                "cascade-defensive-params",
                [n_u32, dim_u32, n_charts_u32, has_chol_u32],
            );
            let meta_buf = self.create_upload_storage("cascade-chart-meta", &chart_meta);
            let geom_buf = self.create_upload_storage("cascade-chart-geom", &chart_geom);

            let out_bytes = (n_particles as u64) * 8;
            let p_bytes = (particles_flat.len() as u64) * 8;
            let dev = self.ctx.device();
            let mut pool_guard = self.scratch_pool.lock().map_err(|_| {
                GpuError::InvalidLaunchShape("scratch pool mutex poisoned".to_owned())
            })?;
            let pool = &mut *pool_guard;
            let p_buf = CascadeScratchPool::ensure_buf(
                &mut pool.states,
                dev,
                "cascade-particles-pool",
                p_bytes,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            );
            self.ctx
                .queue()
                .write_buffer(p_buf, 0, f64_slice_as_ne_bytes(particles_flat));
            let out_buf = CascadeScratchPool::ensure_buf(
                &mut pool.logq_out,
                dev,
                "cascade-defensive-out-pool",
                out_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let staging_buf = CascadeScratchPool::ensure_buf(
                &mut pool.logq_staging,
                dev,
                "cascade-defensive-staging-pool",
                out_bytes,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );

            let (pipe, layout) = &self.defensive_logp;
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cascade-defensive-bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: geom_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cascade-defensive-enc"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cascade-defensive-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg, 1, 1);
            }
            encoder.copy_buffer_to_buffer(out_buf, 0, staging_buf, 0, out_bytes);
            self.ctx.queue().submit(Some(encoder.finish()));

            readback_staging_buffer(dev, staging_buf, out_bytes, |raw| {
                raw.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| f64::from_ne_bytes(c))
                    .collect()
            })
        }

        #[allow(clippy::cast_precision_loss)]
        fn pack_target_model(
            target: &VulkanCascadeTarget,
        ) -> Option<(&'static str, Vec<f64>, u32)> {
            let dim = target.dim();
            match target {
                VulkanCascadeTarget::Gaussian { mean, inv_diag_var } => {
                    let log_norm: f64 = -0.5
                        * inv_diag_var
                            .iter()
                            .map(|&p| (2.0 * core::f64::consts::PI / p).ln())
                            .sum::<f64>();
                    let mut m = Vec::with_capacity(1 + 2 * dim);
                    m.push(log_norm);
                    m.extend_from_slice(mean);
                    m.extend_from_slice(inv_diag_var);
                    Some(("gaussian", m, 0))
                }
                VulkanCascadeTarget::BimodalMixture {
                    mode_a,
                    mode_b,
                    sigma_a,
                    sigma_b,
                    weight_a,
                } => {
                    let d_f = dim as f64;
                    let inv_var_first = 1.0 / (sigma_a * sigma_a);
                    let inv_var_second = 1.0 / (sigma_b * sigma_b);
                    let log_weight_first =
                        weight_a.ln() - d_f * (super::HALF_LN_2PI + sigma_a.ln());
                    let log_weight_second =
                        (1.0 - weight_a).ln() - d_f * (super::HALF_LN_2PI + sigma_b.ln());
                    let mut m = Vec::with_capacity(4 + 2 * dim);
                    m.extend_from_slice(&[
                        log_weight_first,
                        log_weight_second,
                        inv_var_first,
                        inv_var_second,
                    ]);
                    m.extend_from_slice(mode_a);
                    m.extend_from_slice(mode_b);
                    Some(("bimodal", m, 0))
                }
                VulkanCascadeTarget::BayesianLogisticRegression {
                    x_flat,
                    y,
                    n_obs,
                    dim: d,
                    prior_precision,
                } => {
                    let n_obs_u32 = u32::try_from(*n_obs).ok()?;
                    let log_prior_norm =
                        -0.5 * (*d as f64) * (2.0 * core::f64::consts::PI / prior_precision).ln();
                    let mut m = Vec::with_capacity(2 + y.len() + x_flat.len());
                    m.push(*prior_precision);
                    m.push(log_prior_norm);
                    m.extend_from_slice(y);
                    m.extend_from_slice(x_flat);
                    Some(("blr", m, n_obs_u32))
                }
                VulkanCascadeTarget::AffineGaussian { .. } => None,
            }
        }

        fn select_target_pipeline(
            &self,
            kind: &str,
        ) -> &(wgpu::ComputePipeline, wgpu::BindGroupLayout) {
            match kind {
                "bimodal" => &self.target_bimodal,
                "blr" => &self.target_blr,
                _ => &self.target_gaussian,
            }
        }

        #[allow(clippy::too_many_lines)]
        pub(super) fn eval_target_log_density_and_grad(
            &self,
            target: &VulkanCascadeTarget,
            particles_flat: &[f64],
            n_particles: usize,
        ) -> Result<(Vec<f64>, Vec<f64>), GpuError> {
            self.eval_target_dispatch(target, particles_flat, n_particles, true)
        }

        /// Evaluate target `log_density` only, skipping `grad_staging` allocation and
        /// `[M, d]` `PCIe` gradient readback.
        pub(super) fn eval_target_log_density_only(
            &self,
            target: &VulkanCascadeTarget,
            particles_flat: &[f64],
            n_particles: usize,
        ) -> Result<Vec<f64>, GpuError> {
            let (lp, _empty_grad) =
                self.eval_target_dispatch(target, particles_flat, n_particles, false)?;
            Ok(lp)
        }

        #[allow(clippy::too_many_lines)]
        fn eval_target_dispatch(
            &self,
            target: &VulkanCascadeTarget,
            particles_flat: &[f64],
            n_particles: usize,
            readback_grad: bool,
        ) -> Result<(Vec<f64>, Vec<f64>), GpuError> {
            target.validate()?;
            let dim = target.dim();
            let Some((kind, model_vec, extra_u32)) = Self::pack_target_model(target) else {
                return eval_target_log_density_and_grad_cpu(target, particles_flat, n_particles);
            };
            let (n_u32, dim_u32, _) =
                validate_vulkan_launch_shape(n_particles, dim, particles_flat.len())?;
            let wg = n_u32.div_ceil(VULKAN_WORKGROUP_SIZE);
            if wg > self.ctx.limits().max_compute_workgroups_per_dimension {
                return Err(GpuError::InvalidLaunchShape(format!(
                    "target workgroups {wg} exceeds limit"
                )));
            }

            let dev = self.ctx.device();
            let params_buf =
                self.create_uniform("cascade-target-params", [n_u32, dim_u32, extra_u32, 0]);
            let model_buf = self.create_upload_storage("cascade-target-model", &model_vec);

            let lp_bytes = (n_particles as u64) * 8;
            let grad_bytes = (particles_flat.len() as u64) * 8;
            let mut pool_guard = self.scratch_pool.lock().map_err(|_| {
                GpuError::InvalidLaunchShape("scratch pool mutex poisoned".to_owned())
            })?;
            let pool = &mut *pool_guard;
            let states_buf = CascadeScratchPool::ensure_buf(
                &mut pool.states,
                dev,
                "cascade-target-states-pool",
                grad_bytes,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            );
            self.ctx
                .queue()
                .write_buffer(states_buf, 0, f64_slice_as_ne_bytes(particles_flat));
            let lp_buf = CascadeScratchPool::ensure_buf(
                &mut pool.lp_out,
                dev,
                "cascade-target-lp-pool",
                lp_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let grad_buf = CascadeScratchPool::ensure_buf(
                &mut pool.grad_out,
                dev,
                "cascade-target-grad-pool",
                grad_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let lp_staging = CascadeScratchPool::ensure_buf(
                &mut pool.lp_staging,
                dev,
                "cascade-target-lp-staging-pool",
                lp_bytes,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );

            let (pipe, layout) = self.select_target_pipeline(kind);
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cascade-target-bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: states_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: model_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: lp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: grad_buf.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cascade-target-enc"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cascade-target-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg, 1, 1);
            }
            encoder.copy_buffer_to_buffer(lp_buf, 0, lp_staging, 0, lp_bytes);
            if readback_grad {
                let grad_staging = CascadeScratchPool::ensure_buf(
                    &mut pool.grad_staging,
                    dev,
                    "cascade-target-grad-staging-pool",
                    grad_bytes,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                );
                encoder.copy_buffer_to_buffer(grad_buf, 0, grad_staging, 0, grad_bytes);
            }
            self.ctx.queue().submit(Some(encoder.finish()));

            let lp = readback_staging_buffer(dev, lp_staging, lp_bytes, |raw| {
                raw.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| f64::from_ne_bytes(c))
                    .collect()
            })?;
            let grad = if readback_grad {
                let grad_staging = &pool
                    .grad_staging
                    .as_ref()
                    .expect("grad_staging allocated")
                    .1;
                readback_staging_buffer(dev, grad_staging, grad_bytes, |raw| {
                    raw.as_chunks::<8>()
                        .0
                        .iter()
                        .map(|&c| f64::from_ne_bytes(c))
                        .collect()
                })?
            } else {
                Vec::new()
            };
            Ok((lp, grad))
        }

        /// Execute all `n_leapfrog` steps of a batched `[n_chains, dim]` HMC transition on
        /// GPU-resident buffers inside ONE command encoder submission, performing a **single
        /// host readback** at the end of the stage.
        #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
        pub(super) fn run_batched_hmc_stage(
            &self,
            target: &VulkanCascadeTarget,
            init_q: &[f64],
            n_chains: usize,
            n_leapfrog: usize,
            step_size: f64,
            seed: u64,
            step_idx_base: u64,
        ) -> Result<BatchedHmcStageResult, GpuError> {
            let dim = target.dim();
            let Some((kind, model_vec, extra_u32)) = Self::pack_target_model(target) else {
                return super::run_batched_hmc_stage_cpu(
                    target,
                    init_q,
                    n_chains,
                    n_leapfrog,
                    step_size,
                    seed,
                    step_idx_base,
                );
            };
            let (n_u32, dim_u32, _) = validate_vulkan_launch_shape(n_chains, dim, init_q.len())?;
            let total_elems_u32 =
                u32::try_from(init_q.len()).map_err(|_| GpuError::LaunchDimensionOverflow {
                    detail: "n_chains * dim exceeds u32::MAX".to_owned(),
                })?;
            let wg_chains = n_u32.div_ceil(VULKAN_WORKGROUP_SIZE);
            let wg_elems = total_elems_u32.div_ceil(VULKAN_WORKGROUP_SIZE);
            let max_wg = self.ctx.limits().max_compute_workgroups_per_dimension;
            if wg_chains > max_wg || wg_elems > max_wg {
                return Err(GpuError::InvalidLaunchShape(format!(
                    "HMC workgroups ({wg_chains}, {wg_elems}) exceed limit {max_wg}"
                )));
            }

            let mut p0 = vec![0.0_f64; init_q.len()];
            let mut mh_u = vec![0.0_f64; n_chains];
            for c in 0..n_chains {
                let mut rng = Substream::new(
                    seed,
                    PhaseDomain::Production,
                    u32::try_from(c).unwrap_or(u32::MAX),
                    step_idx_base,
                );
                for j in 0..dim {
                    p0[c * dim + j] = rng.normal_f64();
                }
                mh_u[c] = rng.uniform_f64();
            }

            let dev = self.ctx.device();
            let queue = self.ctx.queue();
            let lp_bytes = (n_chains as u64) * 8;
            let state_bytes = (init_q.len() as u64) * 8;
            let model_bytes = (model_vec.len() as u64) * 8;
            let total_readback_bytes = state_bytes * 2 + lp_bytes * 2;

            let mut pool_guard = self.scratch_pool.lock().map_err(|_| {
                GpuError::InvalidLaunchShape("scratch pool mutex poisoned".to_owned())
            })?;
            let pool = &mut *pool_guard;

            let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
            let storage_rw_usage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC;

            let target_params_buf = CascadeScratchPool::ensure_buf(
                &mut pool.hmc_target_params,
                dev,
                "hmc-target-params-pool",
                16,
                uniform_usage,
            );
            let mut target_params_raw = [0_u8; 16];
            for (i, w) in [n_u32, dim_u32, extra_u32, 0_u32].iter().enumerate() {
                target_params_raw[i * 4..(i + 1) * 4].copy_from_slice(&w.to_ne_bytes());
            }
            queue.write_buffer(target_params_buf, 0, &target_params_raw);

            let axpy_params_buf = CascadeScratchPool::ensure_buf(
                &mut pool.hmc_axpy_params,
                dev,
                "hmc-axpy-params-pool",
                16,
                uniform_usage,
            );
            let mut axpy_params_raw = [0_u8; 16];
            for (i, w) in [total_elems_u32, 0_u32, 0_u32, 0_u32].iter().enumerate() {
                axpy_params_raw[i * 4..(i + 1) * 4].copy_from_slice(&w.to_ne_bytes());
            }
            queue.write_buffer(axpy_params_buf, 0, &axpy_params_raw);

            let half_eps_buf = CascadeScratchPool::ensure_buf(
                &mut pool.hmc_half_eps,
                dev,
                "hmc-half-eps-pool",
                8,
                storage_rw_usage,
            );
            queue.write_buffer(half_eps_buf, 0, f64_slice_as_ne_bytes(&[0.5 * step_size]));

            let full_eps_buf = CascadeScratchPool::ensure_buf(
                &mut pool.hmc_full_eps,
                dev,
                "hmc-full-eps-pool",
                8,
                storage_rw_usage,
            );
            queue.write_buffer(full_eps_buf, 0, f64_slice_as_ne_bytes(&[step_size]));

            let model_buf = CascadeScratchPool::ensure_buf(
                &mut pool.hmc_model,
                dev,
                "hmc-model-pool",
                model_bytes,
                storage_rw_usage,
            );
            queue.write_buffer(model_buf, 0, f64_slice_as_ne_bytes(&model_vec));

            let q_buf = CascadeScratchPool::ensure_buf(
                &mut pool.hmc_q,
                dev,
                "hmc-q-pool",
                state_bytes,
                storage_rw_usage,
            );
            queue.write_buffer(q_buf, 0, f64_slice_as_ne_bytes(init_q));

            let p_buf = CascadeScratchPool::ensure_buf(
                &mut pool.hmc_p,
                dev,
                "hmc-p-pool",
                state_bytes,
                storage_rw_usage,
            );
            queue.write_buffer(p_buf, 0, f64_slice_as_ne_bytes(&p0));

            let lp_init_buf = CascadeScratchPool::ensure_buf(
                &mut pool.hmc_lp_init,
                dev,
                "hmc-lp-init-pool",
                lp_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let lp_prop_buf = CascadeScratchPool::ensure_buf(
                &mut pool.hmc_lp_prop,
                dev,
                "hmc-lp-prop-pool",
                lp_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let grad_buf = CascadeScratchPool::ensure_buf(
                &mut pool.hmc_grad,
                dev,
                "hmc-grad-pool",
                state_bytes,
                wgpu::BufferUsages::STORAGE,
            );

            // Pack [q_prop | p_prop | lp_init | lp_prop] into ONE pooled staging buffer for a single readback!
            let staging_buf = CascadeScratchPool::ensure_buf(
                &mut pool.hmc_staging,
                dev,
                "hmc-stage-single-readback-pool",
                total_readback_bytes,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );

            let (target_pipe, target_layout) = self.select_target_pipeline(kind);
            let (axpy_pipe, axpy_layout) = &self.leapfrog_axpy;

            let bg_target_init = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hmc-target-init-bg"),
                layout: target_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: target_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: q_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: model_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: lp_init_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: grad_buf.as_entire_binding(),
                    },
                ],
            });
            let bg_target_prop = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hmc-target-prop-bg"),
                layout: target_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: target_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: q_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: model_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: lp_prop_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: grad_buf.as_entire_binding(),
                    },
                ],
            });
            let bg_p_half = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hmc-p-half-bg"),
                layout: axpy_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: axpy_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: grad_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: half_eps_buf.as_entire_binding(),
                    },
                ],
            });
            let bg_p_full = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hmc-p-full-bg"),
                layout: axpy_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: axpy_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: grad_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: full_eps_buf.as_entire_binding(),
                    },
                ],
            });
            let bg_position_step = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hmc-q-full-bg"),
                layout: axpy_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: axpy_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: q_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: full_eps_buf.as_entire_binding(),
                    },
                ],
            });

            // Record entire leapfrog trajectory in a single command encoder!
            let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hmc-stage-encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hmc-stage-compute-pass"),
                    timestamp_writes: None,
                });
                // 1. Evaluate initial log_p & grad
                pass.set_pipeline(target_pipe);
                pass.set_bind_group(0, &bg_target_init, &[]);
                pass.dispatch_workgroups(wg_chains, 1, 1);

                // 2. Initial half momentum step: p += 0.5 * eps * grad
                pass.set_pipeline(axpy_pipe);
                pass.set_bind_group(0, &bg_p_half, &[]);
                pass.dispatch_workgroups(wg_elems, 1, 1);

                // 3. n_leapfrog position + target + momentum steps on GPU-resident buffers
                for lf in 0..n_leapfrog {
                    pass.set_pipeline(axpy_pipe);
                    pass.set_bind_group(0, &bg_position_step, &[]);
                    pass.dispatch_workgroups(wg_elems, 1, 1);

                    pass.set_pipeline(target_pipe);
                    pass.set_bind_group(0, &bg_target_prop, &[]);
                    pass.dispatch_workgroups(wg_chains, 1, 1);

                    pass.set_pipeline(axpy_pipe);
                    if lf + 1 == n_leapfrog {
                        pass.set_bind_group(0, &bg_p_half, &[]);
                    } else {
                        pass.set_bind_group(0, &bg_p_full, &[]);
                    }
                    pass.dispatch_workgroups(wg_elems, 1, 1);
                }
            }
            // Copy all stage outputs into a single staging buffer for 1 host readback.
            encoder.copy_buffer_to_buffer(q_buf, 0, staging_buf, 0, state_bytes);
            encoder.copy_buffer_to_buffer(p_buf, 0, staging_buf, state_bytes, state_bytes);
            encoder.copy_buffer_to_buffer(lp_init_buf, 0, staging_buf, state_bytes * 2, lp_bytes);
            encoder.copy_buffer_to_buffer(
                lp_prop_buf,
                0,
                staging_buf,
                state_bytes * 2 + lp_bytes,
                lp_bytes,
            );
            queue.submit(Some(encoder.finish()));

            let total_f64 = init_q.len() * 2 + n_chains * 2;
            let packed = readback_staging_buffer(dev, staging_buf, total_readback_bytes, |raw| {
                let mut v = Vec::with_capacity(total_f64);
                for &chunk in raw.as_chunks::<8>().0 {
                    v.push(f64::from_ne_bytes(chunk));
                }
                v
            })?;

            let n_state = init_q.len();
            let q_prop = &packed[0..n_state];
            let p_prop = &packed[n_state..2 * n_state];
            let lp_init = &packed[2 * n_state..2 * n_state + n_chains];
            let lp_prop = &packed[2 * n_state + n_chains..2 * n_state + 2 * n_chains];

            let mut final_q = init_q.to_vec();
            let mut final_lp = lp_init.to_vec();
            let mut accepted = vec![false; n_chains];

            for c in 0..n_chains {
                let base = c * dim;
                let mut k_init = 0.0_f64;
                let mut k_prop = 0.0_f64;
                for j in 0..dim {
                    k_init += 0.5 * p0[base + j] * p0[base + j];
                    k_prop += 0.5 * p_prop[base + j] * p_prop[base + j];
                }
                let log_alpha = (lp_prop[c] - k_prop) - (lp_init[c] - k_init);
                if log_alpha.is_finite() && (log_alpha >= 0.0 || mh_u[c].ln() < log_alpha) {
                    final_q[base..base + dim].copy_from_slice(&q_prop[base..base + dim]);
                    final_lp[c] = lp_prop[c];
                    accepted[c] = true;
                }
            }

            Ok(BatchedHmcStageResult {
                positions_flat: final_q,
                log_densities: final_lp,
                accepted,
                host_readbacks: 1,
            })
        }
    }
}

// ============================================================================
// Public Engine: VulkanCascadeEngine
// ============================================================================

/// Vendor-neutral Vulkan (`SHADER_F64`) Batched GPU Cascade engine with automatic
/// bit-verified FP64 CPU reference fallback.
#[derive(Debug)]
pub struct VulkanCascadeEngine {
    config: VulkanCascadeConfig,
    adapter_report: VulkanProbeReport,
    execution_device: ExecutionDevice,
    #[cfg(feature = "vulkan")]
    vulkan_pipelines: Option<std::sync::Arc<vulkan_backend::VulkanCascadePipelines>>,
}

/// Returns `(name, wgsl_source, requires_f64)` for every WGSL compute shader in `cascade_vulkan`.
/// Used by host-side Naga + SPIR-V validation tests.
#[cfg(feature = "vulkan")]
#[doc(hidden)]
#[must_use]
pub const fn wgsl_shader_sources() -> &'static [(&'static str, &'static str, bool)] {
    &[
        (
            "DEFENSIVE_LOGP_F64_WGSL",
            vulkan_backend::DEFENSIVE_LOGP_F64_WGSL,
            true,
        ),
        (
            "TARGET_GAUSSIAN_F64_WGSL",
            vulkan_backend::TARGET_GAUSSIAN_F64_WGSL,
            true,
        ),
        (
            "TARGET_BIMODAL_F64_WGSL",
            vulkan_backend::TARGET_BIMODAL_F64_WGSL,
            true,
        ),
        (
            "TARGET_BLR_F64_WGSL",
            vulkan_backend::TARGET_BLR_F64_WGSL,
            true,
        ),
        (
            "LEAPFROG_AXPY_F64_WGSL",
            vulkan_backend::LEAPFROG_AXPY_F64_WGSL,
            true,
        ),
    ]
}

impl VulkanCascadeEngine {
    /// Construct a new [`VulkanCascadeEngine`].
    ///
    /// When `config.prefer_vulkan == true`, the `vulkan` crate feature is enabled, and a
    /// `SHADER_F64`-capable Vulkan ICD is present on the host, initializes compiled `f64`
    /// Vulkan compute pipelines. Otherwise falls back cleanly to deterministic FP64 CPU
    /// reference execution without panicking.
    ///
    /// # Errors
    /// Returns [`GpuError::InvalidLaunchShape`] if `config` parameters are invalid (e.g.
    /// `n_particles == 0`, `step_size <= 0`).
    pub fn new(config: VulkanCascadeConfig) -> Result<Self, GpuError> {
        if config.n_particles == 0 {
            return Err(GpuError::InvalidLaunchShape(
                "VulkanCascadeConfig::n_particles must be >= 1".to_owned(),
            ));
        }
        if !config.step_size.is_finite() || config.step_size <= 0.0 {
            return Err(GpuError::InvalidLaunchShape(
                "VulkanCascadeConfig::step_size must be finite and > 0".to_owned(),
            ));
        }
        if config.n_hmc_steps > 0 && (config.n_chains == 0 || config.n_leapfrog == 0) {
            return Err(GpuError::InvalidLaunchShape(
                "n_chains and n_leapfrog must be >= 1 when n_hmc_steps > 0".to_owned(),
            ));
        }

        let adapter_report = probe_vulkan_adapter();

        #[cfg(feature = "vulkan")]
        {
            let vulkan_pipelines = if config.prefer_vulkan && adapter_report.shader_f64 {
                let adapter_idx = match config.adapter_index {
                    Some(idx) => Some(idx),
                    None => crate::device::vulkan::probe_vulkan_adapter()
                        .ok()
                        .map(|info| info.adapter_index),
                };
                adapter_idx.and_then(|idx| {
                    let ctx = crate::device::vulkan::get_or_init_vulkan_context(idx).ok()?;
                    vulkan_backend::VulkanCascadePipelines::get_or_init(idx, ctx).ok()
                })
            } else {
                None
            };
            let execution_device = if vulkan_pipelines.is_some() {
                ExecutionDevice::gpu_vulkan(true, false)
            } else {
                ExecutionDevice::cpu()
            };
            Ok(Self {
                config,
                adapter_report,
                execution_device,
                vulkan_pipelines,
            })
        }

        #[cfg(not(feature = "vulkan"))]
        {
            Ok(Self {
                config,
                adapter_report,
                execution_device: ExecutionDevice::cpu(),
            })
        }
    }

    /// Active configuration.
    #[must_use]
    pub const fn config(&self) -> &VulkanCascadeConfig {
        &self.config
    }

    /// Probed Vulkan adapter report captured at construction.
    #[must_use]
    pub const fn probe_report(&self) -> &VulkanProbeReport {
        &self.adapter_report
    }

    /// Whether real Vulkan `SHADER_F64` pipelines are active (vs. CPU FP64 reference fallback).
    #[must_use]
    pub const fn is_vulkan_active(&self) -> bool {
        #[cfg(feature = "vulkan")]
        {
            self.vulkan_pipelines.is_some()
        }
        #[cfg(not(feature = "vulkan"))]
        {
            false
        }
    }

    /// Human-readable backend identifier.
    #[must_use]
    pub const fn backend_label(&self) -> &'static str {
        if self.is_vulkan_active() {
            "Vulkan(SHADER_F64)"
        } else {
            "CpuReference(FP64)"
        }
    }

    /// Human-readable backend identifier for a specific target, reporting mixed
    /// execution honestly when a target (e.g. `AffineGaussian`) executes on CPU FP64
    /// while Vulkan is active for the defensive proposal kernel.
    #[must_use]
    pub const fn backend_label_for_target(&self, target: &VulkanCascadeTarget) -> &'static str {
        if self.is_vulkan_active() {
            if target.supports_vulkan_kernel() {
                "Vulkan(SHADER_F64)"
            } else {
                "Mixed(Vulkan(SHADER_F64)+CpuTarget(FP64))"
            }
        } else {
            "CpuReference(FP64)"
        }
    }

    /// Generate `config.n_particles` deterministic 5-component defensive mixture proposals
    /// into a row-major `[M, d]` `Fp64` [`BatchedDeviceBuffer`].
    ///
    /// # Errors
    /// Returns [`GpuError`] if buffer creation fails.
    pub fn generate_defensive_proposals(
        &self,
        proposal: &DefensiveProposal,
    ) -> Result<BatchedDeviceBuffer, GpuError> {
        generate_defensive_proposals_cpu(
            proposal,
            self.config.n_particles,
            self.config.seed,
            self.execution_device,
        )
    }

    /// Evaluate `log q_0(z)` across all particles in `particles` using Vulkan `SHADER_F64`
    /// when active, or bit-verified CPU FP64 fallback.
    ///
    /// # Errors
    /// Returns [`GpuError`] on buffer dtype/shape mismatch or Vulkan compute error.
    pub fn eval_defensive_log_density(
        &self,
        proposal: &DefensiveProposal,
        particles: &BatchedDeviceBuffer,
    ) -> Result<Vec<f64>, GpuError> {
        let slice = particles.as_f64_slice().ok_or_else(|| {
            GpuError::InvalidLaunchShape("particles buffer must be Fp64".to_owned())
        })?;
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan_pipelines {
            return vk.eval_defensive_log_density(proposal, slice, particles.batch_size());
        }
        eval_defensive_log_density_cpu(proposal, slice, particles.batch_size())
    }

    /// Evaluate batched target `(log_density, grad_log_density)` across all particles in
    /// `particles` using Vulkan `SHADER_F64` when active, or CPU FP64 fallback.
    ///
    /// # Errors
    /// Returns [`GpuError`] on shape mismatch or Vulkan compute error.
    pub fn eval_target_log_density_and_grad(
        &self,
        target: &VulkanCascadeTarget,
        particles: &BatchedDeviceBuffer,
    ) -> Result<(Vec<f64>, Vec<f64>), GpuError> {
        let slice = particles.as_f64_slice().ok_or_else(|| {
            GpuError::InvalidLaunchShape("particles buffer must be Fp64".to_owned())
        })?;
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan_pipelines {
            return vk.eval_target_log_density_and_grad(target, slice, particles.batch_size());
        }
        eval_target_log_density_and_grad_cpu(target, slice, particles.batch_size())
    }

    /// Evaluate batched target `log_density` across all particles in `particles`.
    ///
    /// # Errors
    /// Returns [`GpuError`] on shape mismatch or Vulkan compute error.
    pub fn eval_target_log_density(
        &self,
        target: &VulkanCascadeTarget,
        particles: &BatchedDeviceBuffer,
    ) -> Result<Vec<f64>, GpuError> {
        let slice = particles.as_f64_slice().ok_or_else(|| {
            GpuError::InvalidLaunchShape("particles buffer must be Fp64".to_owned())
        })?;
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan_pipelines {
            return vk.eval_target_log_density_only(target, slice, particles.batch_size());
        }
        let (lp, _grad) =
            eval_target_log_density_and_grad_cpu(target, slice, particles.batch_size())?;
        Ok(lp)
    }

    /// Execute one batched `[n_chains, dim]` GPU-resident HMC stage (`config.n_leapfrog` steps)
    /// with a single host readback at the end of the stage.
    ///
    /// # Errors
    /// Returns [`GpuError`] on shape mismatch or Vulkan compute error.
    pub fn run_batched_hmc_stage(
        &self,
        target: &VulkanCascadeTarget,
        init_q: &BatchedDeviceBuffer,
        step_idx_base: u64,
    ) -> Result<BatchedHmcStageResult, GpuError> {
        target.validate()?;
        let slice = init_q
            .as_f64_slice()
            .ok_or_else(|| GpuError::InvalidLaunchShape("init_q buffer must be Fp64".to_owned()))?;
        #[cfg(feature = "vulkan")]
        if let Some(ref vk) = self.vulkan_pipelines {
            return vk.run_batched_hmc_stage(
                target,
                slice,
                init_q.batch_size(),
                self.config.n_leapfrog,
                self.config.step_size,
                self.config.seed,
                step_idx_base,
            );
        }
        run_batched_hmc_stage_cpu(
            target,
            slice,
            init_q.batch_size(),
            self.config.n_leapfrog,
            self.config.step_size,
            self.config.seed,
            step_idx_base,
        )
    }

    /// Run the complete batched GPU Cascade pipeline:
    /// 1. Generate `M` 5-component defensive mixture proposals (`[M, d]` `BatchedDeviceBuffer`).
    /// 2. Evaluate batched `log q_0(z)` and target `log p(z)` on Vulkan `SHADER_F64` (or CPU FP64).
    /// 3. Reduce importance weights -> `log_evidence`, `ess`, `posterior_mean`, `posterior_var`.
    /// 4. If `config.n_hmc_steps > 0`, seed `n_chains` chains via systematic importance resampling
    ///    and execute `n_hmc_steps` batched GPU-resident leapfrog HMC stages (1 readback/stage).
    ///
    /// # Errors
    /// Returns [`GpuError`] on dimension mismatch or compute failure.
    #[allow(clippy::cast_precision_loss)]
    pub fn run_cascade(
        &self,
        target: &VulkanCascadeTarget,
        proposal: &DefensiveProposal,
    ) -> Result<VulkanCascadeBatchResult, GpuError> {
        target.validate()?;
        if target.dim() != proposal.dim() {
            return Err(GpuError::ShapeMismatch {
                expected: target.dim(),
                actual: proposal.dim(),
            });
        }

        let particles = self.generate_defensive_proposals(proposal)?;
        let log_q = self.eval_defensive_log_density(proposal, &particles)?;
        let log_p = self.eval_target_log_density(target, &particles)?;

        let log_weights: Vec<f64> = log_p
            .iter()
            .zip(log_q.iter())
            .map(|(&lp, &lq)| lp - lq)
            .collect();

        let particles_slice = particles.as_f64_slice().ok_or_else(|| {
            GpuError::InvalidLaunchShape("particles buffer must be Fp64".to_owned())
        })?;
        let summary = reduce_importance_weights_cpu(&log_weights, particles_slice, target.dim())?;

        let mut hmc_accept_rate = 0.0_f64;
        let mut hmc_stage_readbacks = 0_usize;

        if self.config.n_hmc_steps > 0 {
            let n_chains = self.config.n_chains;
            let dim = target.dim();
            let lse = log_sum_exp(&log_weights);
            let mut cdf = Vec::with_capacity(log_weights.len());
            let mut acc = 0.0_f64;
            if lse.is_finite() {
                for &lw in &log_weights {
                    if lw.is_finite() {
                        acc += (lw - lse).exp();
                    }
                    cdf.push(acc);
                }
            } else {
                let inv_n = 1.0 / (log_weights.len() as f64);
                for i in 0..log_weights.len() {
                    cdf.push((i + 1) as f64 * inv_n);
                }
            }
            if let Some(last) = cdf.last_mut() {
                *last = 1.0;
            }

            let mut rng = Substream::new(self.config.seed, PhaseDomain::Resampling, 0, 0);
            let u0 = rng.uniform_f64() / (n_chains as f64);
            let mut chain_buf =
                BatchedDeviceBuffer::new(self.execution_device, n_chains, dim, BufferDtype::Fp64)?;
            let mut idx = 0_usize;
            for c in 0..n_chains {
                let threshold = u0 + (c as f64) / (n_chains as f64);
                while idx + 1 < cdf.len() && cdf[idx] < threshold {
                    idx += 1;
                }
                chain_buf.write_row_f64(c, &particles_slice[idx * dim..(idx + 1) * dim])?;
            }

            let mut total_accepted = 0_usize;
            for step in 0..self.config.n_hmc_steps {
                let stage =
                    self.run_batched_hmc_stage(target, &chain_buf, 1_000_000 + step as u64)?;
                hmc_stage_readbacks += stage.host_readbacks;
                total_accepted += stage.accepted.iter().filter(|&&a| a).count();
                if let Some(dst) = chain_buf.as_f64_slice_mut() {
                    dst.copy_from_slice(&stage.positions_flat);
                }
            }
            hmc_accept_rate =
                (total_accepted as f64) / ((self.config.n_hmc_steps * n_chains) as f64);
        }

        Ok(VulkanCascadeBatchResult {
            backend_used: self.backend_label_for_target(target).to_owned(),
            adapter_report: self.adapter_report.clone(),
            n_particles: self.config.n_particles,
            dim: target.dim(),
            log_evidence: summary.log_evidence,
            ess: summary.ess,
            posterior_mean: summary.posterior_mean,
            posterior_var: summary.posterior_var,
            hmc_accept_rate,
            hmc_stage_readbacks,
            max_weight: summary.max_weight,
            draws: particles_slice.to_vec(),
            log_weights,
        })
    }
}
