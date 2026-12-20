//! Paper 03: **Bayes-AFL** — Coverage-Guided Adversarial Fuzzing for Bayesian Inference.
//!
//! Native Rust implementation of the Tier A constructive pushforward diffeomorphism AST,
//! exact ground-truth latent-space evaluation oracles, Red Hygiene & Oracle Solvability Gate,
//! coverage-guided evolutionary fuzzer, and Delta-Shrinking (`ddmin`) minimizer.
//!
//! # Architecture
//! 1. **Constructive Pushforward Diffeomorphism AST** ([`PushforwardProgram`], [`MixBase`],
//!    [`DiffeoLayer`]): Composable exact invertible pushforward transforms `X = T_K(...T_1(Z))`
//!    from a tractable base distribution (Gaussian or Student-`t` mixture) to target space with
//!    exact forward `x = T(z)`, exact inverse `z = T^{-1}(x)`, exact `log |det J_{T^{-1}}(x)|`,
//!    exact `log_density(x)`, exact analytical gradient `\nabla \log p(x)`, and exact i.i.d.
//!    sampling. Implements [`LocalOracle`], [`DensityOracle`], and [`SyncOracle`] with
//!    `NormalizationProvenance::Exact`, [`DerivativeSource::Analytical`], and
//!    [`ExecutionAffinity::ConcurrentWorkers`].
//! 2. **Exact Ground-Truth Oracles & Hygiene/Solvability Gate** ([`evaluate_against_exact`],
//!    [`check_red_hygiene`], [`check_solvability_gate`]): Exact latent-space Mode-Weight TVD,
//!    standardized mean/variance/quantile error, normalized energy distance, numerical bijection
//!    & Jacobian/gradient checks, covariance conditioning checks, and solvability verification.
//! 3. **Coverage-Guided Evolutionary Fuzzer** ([`BayesAflConfig`], [`run_bayes_afl`]):
//!    Deterministic `Philox-4x32-10` substreams, structured AST mutation operators, behavior and
//!    failure coverage archive, and Rayon-parallel candidate evaluation under
//!    `#[cfg(feature = "parallel")]` (with bit-identical single-threaded fallback for `wasm32`).
//! 4. **Delta-Shrinking (`ddmin`)** ([`shrink_failing_program`]): Minimizes any failing
//!    [`PushforwardProgram`] by dropping redundant layers/components and simplifying warp
//!    parameters toward identity while preserving the reproduced sampler failure and Red Hygiene.

use core::f64::consts::PI;
use std::collections::HashMap;

use faer::{Mat, Side};
use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::golden::lgamma_pos;
use numenomics_core::oracle::{
    BatchLogDensityEvaluator, CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics,
    DerivativeSource, EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor,
    OracleError, OracleKind, SyncOracle,
};
use numenomics_core::plan::{DeviceProfile, ExecutionPrecision};
use numenomics_core::result::{
    AuditDiagnostics, AuditVerdictArchive, InferenceResult, ResultPayload, RunProvenance,
};
use numenomics_core::rng::{PhaseDomain, RNG_SPEC_ID, Substream};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{
    HALF_LN_2PI, dot, log_sum_exp, sample_chi2, solve_lower_in_place,
    solve_upper_transpose_in_place, stabilized_cholesky,
};

// ---------------------------------------------------------------------------
// Grammar & Hygiene Constants (Paper 03)
// ---------------------------------------------------------------------------

/// Default maximum `e_true` error for a reference witness to certify solvability.
pub const SOLVABLE_E_TRUE_MAX: f64 = 0.35;
/// Maximum allowed 99th-percentile gradient norm under Red Hygiene.
pub const MAX_GRAD_NORM_P99: f64 = 500.0;
/// Minimum allowed covariance eigenvalue under Red Hygiene.
pub const MIN_COV_EIG: f64 = 1e-4;
/// Maximum allowed covariance eigenvalue under Red Hygiene.
pub const MAX_COV_EIG: f64 = 1e4;

const FUNNEL_ALPHA_MAX: f64 = 1.15;
const BANANA_ALPHA_MAX: f64 = 0.50;
const SINH_SKEW_MAX: f64 = 1.25;
const SINH_TAIL_LO: f64 = 0.55;
const SINH_TAIL_HI: f64 = 1.85;
const PINCH_ALPHA_MAX: f64 = 0.65;
const SCALE_LO: f64 = 0.20;
const SCALE_HI: f64 = 2.50;
const MEAN_CLIP: f64 = 4.50;

// ---------------------------------------------------------------------------
// 1. Constructive Pushforward Diffeomorphism AST (Tier A)
// ---------------------------------------------------------------------------

/// Base family for a tractable latent mixture distribution.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum BaseKind {
    /// Diagonal Gaussian components `N(\mu_k, \mathrm{diag}(\sigma_k^2))`.
    Normal,
    /// Product of independent 1D Student-`t(\nu, \mu_{k,j}, \sigma_{k,j})` components.
    StudentT {
        /// Degrees of freedom `\nu > 2.0`.
        df: f64,
    },
}

impl BaseKind {
    /// Short human-readable identifier.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::StudentT { .. } => "student_t",
        }
    }
}

/// Tractable base mixture distribution in `R^D` supporting exact density, exact analytical
/// gradients, exact posterior component responsibilities, and exact i.i.d. sampling.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MixBase {
    /// Base distribution family (`Normal` or `StudentT`).
    pub kind: BaseKind,
    /// Mixture weights `w_k > 0` summing to `1.0` (length `K`).
    pub weights: Vec<f64>,
    /// Component means of shape `[K][D]`.
    pub means: Vec<Vec<f64>>,
    /// Component positive scales of shape `[K][D]`.
    pub scales: Vec<Vec<f64>>,
}

impl MixBase {
    /// Construct a standard isotropic normal `N(0, I_d)` base.
    #[must_use]
    pub fn standard_normal(dim: usize) -> Self {
        Self {
            kind: BaseKind::Normal,
            weights: vec![1.0],
            means: vec![vec![0.0; dim]],
            scales: vec![vec![1.0; dim]],
        }
    }

    /// Construct a diagonal Gaussian mixture base.
    #[must_use]
    pub fn gaussian_mixture(
        weights: Vec<f64>,
        means: Vec<Vec<f64>>,
        scales: Vec<Vec<f64>>,
    ) -> Self {
        Self {
            kind: BaseKind::Normal,
            weights,
            means,
            scales,
        }
    }

    /// Construct an independent-coordinate Student-`t` mixture base.
    #[must_use]
    pub fn student_t_mixture(
        df: f64,
        weights: Vec<f64>,
        means: Vec<Vec<f64>>,
        scales: Vec<Vec<f64>>,
    ) -> Self {
        Self {
            kind: BaseKind::StudentT { df },
            weights,
            means,
            scales,
        }
    }

    /// Ambient latent dimension `D`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.means.first().map_or(0, Vec::len)
    }

    /// Number of mixture components `K`.
    #[must_use]
    pub fn n_components(&self) -> usize {
        self.means.len()
    }

    /// Evaluate component log-densities `\log p_k(z)` for each `k in 0..K`.
    #[must_use]
    fn component_log_probs(&self, z: &[f64]) -> Vec<f64> {
        let k_len = self.n_components();
        let mut out = Vec::with_capacity(k_len);
        match self.kind {
            BaseKind::Normal => {
                for k in 0..k_len {
                    let mut lp = 0.0;
                    for ((&zj, &mj), &sj) in z
                        .iter()
                        .zip(self.means[k].iter())
                        .zip(self.scales[k].iter())
                    {
                        let diff = (zj - mj) / sj;
                        lp += -0.5 * diff * diff - sj.ln() - HALF_LN_2PI;
                    }
                    out.push(lp);
                }
            }
            BaseKind::StudentT { df } => {
                let half_nu_p1 = f64::midpoint(df, 1.0);
                let c = lgamma_pos(half_nu_p1) - lgamma_pos(0.5 * df) - 0.5 * (df * PI).ln();
                for k in 0..k_len {
                    let mut lp = 0.0;
                    for ((&zj, &mj), &sj) in z
                        .iter()
                        .zip(self.means[k].iter())
                        .zip(self.scales[k].iter())
                    {
                        let diff = (zj - mj) / sj;
                        lp += c - sj.ln() - half_nu_p1 * ((diff * diff) / df).ln_1p();
                    }
                    out.push(lp);
                }
            }
        }
        out
    }

    /// Exact log-density `\log p_Z(z)`.
    #[must_use]
    pub fn log_prob(&self, z: &[f64]) -> f64 {
        let comp = self.component_log_probs(z);
        let joint: Vec<f64> = self
            .weights
            .iter()
            .zip(comp.iter())
            .map(|(&w, &lp)| w.ln() + lp)
            .collect();
        log_sum_exp(&joint)
    }

    /// Exact log-density `\log p_Z(z)` and analytical gradient `\nabla_z \log p_Z(z)`.
    pub fn log_prob_and_grad(&self, z: &[f64], grad_out: &mut [f64]) -> f64 {
        let comp = self.component_log_probs(z);
        let joint: Vec<f64> = self
            .weights
            .iter()
            .zip(comp.iter())
            .map(|(&w, &lp)| w.ln() + lp)
            .collect();
        let lp = log_sum_exp(&joint);
        grad_out.fill(0.0);
        if !lp.is_finite() {
            return lp;
        }
        for (k, &jk) in joint.iter().enumerate() {
            let resp = (jk - lp).exp();
            match self.kind {
                BaseKind::Normal => {
                    for j in 0..z.len() {
                        let sj = self.scales[k][j];
                        let diff = (z[j] - self.means[k][j]) / sj;
                        grad_out[j] += resp * (-diff / sj);
                    }
                }
                BaseKind::StudentT { df } => {
                    for j in 0..z.len() {
                        let sj = self.scales[k][j];
                        let diff = (z[j] - self.means[k][j]) / sj;
                        let g_comp = -((df + 1.0) * diff) / ((df + diff * diff) * sj);
                        grad_out[j] += resp * g_comp;
                    }
                }
            }
        }
        lp
    }

    /// Exact soft Bayes posterior component responsibilities `P(k | z)` of length `K`.
    #[must_use]
    pub fn responsibilities(&self, z: &[f64]) -> Vec<f64> {
        let comp = self.component_log_probs(z);
        let joint: Vec<f64> = self
            .weights
            .iter()
            .zip(comp.iter())
            .map(|(&w, &lp)| w.ln() + lp)
            .collect();
        let lp = log_sum_exp(&joint);
        if !lp.is_finite() {
            return vec![0.0; self.n_components()];
        }
        joint.iter().map(|&jk| (jk - lp).exp()).collect()
    }

    /// Draw `n` exact i.i.d. samples from the base distribution using `Philox-4x32-10`.
    pub fn sample_exact(&self, n: usize, rng: &mut Substream) -> Vec<Vec<f64>> {
        let d = self.dim();
        let k_len = self.n_components();
        let mut samples = Vec::with_capacity(n);
        for _ in 0..n {
            let u = rng.uniform_f64();
            let mut cdf = 0.0;
            let mut comp = k_len.saturating_sub(1);
            for (k, &wk) in self.weights.iter().enumerate() {
                cdf += wk;
                if u <= cdf {
                    comp = k;
                    break;
                }
            }
            let mut z = Vec::with_capacity(d);
            for j in 0..d {
                let mut eps = rng.normal_f64();
                if let BaseKind::StudentT { df } = self.kind {
                    let chi2 = sample_chi2(df, rng);
                    eps /= (chi2 / df).sqrt();
                }
                z.push(self.means[comp][j] + self.scales[comp][j] * eps);
            }
            samples.push(z);
        }
        samples
    }
}

/// Correlation matrix structure for [`DiffeoLayer::CorrelationShear`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CorrelationType {
    /// Toeplitz AR(1) correlation `R_{ij} = \rho^{|i - j|}`.
    Ar1,
    /// Equicorrelation `R_{ij} = \rho` for `i != j`, `1` on the diagonal.
    Equicorr,
}

/// Exact invertible diffeomorphism layer `y = T_k(x)` in the pushforward AST.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DiffeoLayer {
    /// Diagonal affine transform `y_j = \exp(\text{log\_scale}_j) x_j + \text{shift}_j`.
    Affine {
        /// Per-coordinate translation vector (length `D`).
        shift: Vec<f64>,
        /// Per-coordinate log-scale vector (length `D`).
        log_scale: Vec<f64>,
    },
    /// Lower-triangular Cholesky correlation shear `y = L(\rho) x`.
    CorrelationShear {
        /// Correlation parameter `\rho`.
        rho: f64,
        /// Structure of the correlation matrix (`Ar1` or `Equicorr`).
        corr_type: CorrelationType,
    },
    /// Smoothly capped Neal's funnel warp along conditioning axis `axis`.
    ///
    /// `s = cap * tanh(x_a / cap)`, `log_scale = 0.5 * alpha * s`,
    /// `y_j = exp(log_scale) * x_j` for `j != a`, `y_a = x_a`.
    FunnelWarp {
        /// Conditioning axis index (modulo `D`).
        axis: usize,
        /// Funnel coupling strength `\alpha`.
        alpha: f64,
        /// Smooth saturation cap (default `3.5`).
        cap: f64,
    },
    /// Volume-preserving quadratic banana / Rosenbrock shear along conditioning axis `axis`.
    ///
    /// `y_j = x_j + alpha * (x_a^2 - offset)` for `j != a`, `y_a = x_a`.
    BananaWarp {
        /// Conditioning axis index (modulo `D`).
        axis: usize,
        /// Quadratic curvature strength `\alpha`.
        alpha: f64,
        /// Centering offset (default `1.0`).
        offset: f64,
    },
    /// Elementwise sinh-arcsinh skewness and tail-weight diffeomorphism.
    ///
    /// `y_j = sinh(tail_j * asinh(x_j) + skew_j)`.
    SinhArcsinh {
        /// Per-coordinate skewness parameter (length `D`).
        skew: Vec<f64>,
        /// Per-coordinate positive tail-weight parameter (length `D`).
        tail: Vec<f64>,
    },
    /// Invertible rank-1 planar diffeomorphism `y = x + alpha * tanh(u^T x + bias) * u` (`|alpha| < 1`).
    PlanarPinch {
        /// Nonzero direction vector (normalized internally to unit vector `u`).
        direction: Vec<f64>,
        /// Pinch strength (`|alpha| < 1` guarantees strict global invertibility).
        alpha: f64,
        /// Scalar bias offset.
        bias: f64,
    },
    /// Rigid orthogonal rotation/reflection with optional shift `y = Q x + shift`.
    OrthogonalMix {
        /// Row-major `dim x dim` orthogonal matrix `Q` (`Q^T Q = I`).
        matrix: Vec<f64>,
        /// Matrix dimension `dim`.
        dim: usize,
        /// Optional translation vector (length `dim`).
        shift: Option<Vec<f64>>,
    },
    /// Partially centered hierarchical group-scale funnel (Paper 03 Stan-like primitive).
    ///
    /// `log_sig = alpha * cap * tanh(x_{tau} / cap) + log_sigma0`,
    /// `y_j = gamma * x_{mu} + exp(log_sig) * x_j` for `j in group_axes`.
    GroupFunnel {
        /// Hyper-location axis index.
        mu_axis: usize,
        /// Hyper-log-scale axis index.
        tau_axis: usize,
        /// Group parameter axes scaled by `tau_axis` and shifted by `mu_axis`.
        group_axes: Vec<usize>,
        /// Scale coupling strength `\alpha`.
        alpha: f64,
        /// Partial centering coefficient `\gamma`.
        gamma: f64,
        /// Baseline log-scale offset.
        log_sigma0: f64,
        /// Smooth saturation cap (default `3.5`).
        cap: f64,
    },
}

/// Saved intermediate quantities from a single layer's inverse pass for reverse-mode VJP.
enum LayerPullback {
    Affine {
        inv_scales: Vec<f64>,
    },
    CorrelationShear {
        chol_l: Mat<f64>,
    },
    FunnelWarp {
        axis: usize,
        inv_scale: f64,
        dls_dya: f64,
        x: Vec<f64>,
    },
    BananaWarp {
        axis: usize,
        alpha: f64,
        ya: f64,
    },
    SinhArcsinh {
        dx_dy: Vec<f64>,
        dld_dy: Vec<f64>,
    },
    PlanarPinch {
        unit_u: Vec<f64>,
        dsx_dsy: f64,
        dld_dsy: f64,
    },
    OrthogonalMix {
        matrix: Vec<f64>,
        dim: usize,
    },
    GroupFunnel {
        a_mu: usize,
        a_tau: usize,
        g_idx: Vec<usize>,
        gamma: f64,
        inv_sig: f64,
        dls_dtau: f64,
        x_g: Vec<f64>,
    },
}

impl LayerPullback {
    /// Pull back `(gx, g_ld)` through `x = f^{-1}(y)` and `ld_fwd(y)` to obtain `gy`.
    #[allow(clippy::cast_precision_loss)]
    fn pull(&self, gx: &[f64], g_ld: f64) -> Vec<f64> {
        let d = gx.len();
        match self {
            Self::Affine { inv_scales } => gx
                .iter()
                .zip(inv_scales.iter())
                .map(|(&g, &is)| g * is)
                .collect(),
            Self::CorrelationShear { chol_l } => {
                let mut gy = gx.to_vec();
                solve_upper_transpose_in_place(chol_l, &mut gy);
                gy
            }
            Self::FunnelWarp {
                axis,
                inv_scale,
                dls_dya,
                x,
            } => {
                let mut gy = vec![0.0; d];
                let mut cross = 0.0;
                for j in 0..d {
                    if j != *axis {
                        gy[j] = gx[j] * inv_scale;
                        cross -= gx[j] * x[j];
                    }
                }
                let dm1 = d.saturating_sub(1) as f64;
                gy[*axis] = gx[*axis] + dls_dya * (cross + g_ld * dm1);
                gy
            }
            Self::BananaWarp { axis, alpha, ya } => {
                let mut gy = gx.to_vec();
                let mut sum_other = 0.0;
                for (j, &gj) in gx.iter().enumerate() {
                    if j != *axis {
                        sum_other += gj;
                    }
                }
                gy[*axis] = gx[*axis] - 2.0 * alpha * ya * sum_other;
                gy
            }
            Self::SinhArcsinh { dx_dy, dld_dy } => gx
                .iter()
                .zip(dx_dy.iter())
                .zip(dld_dy.iter())
                .map(|((&g, &dx), &dl)| g * dx + g_ld * dl)
                .collect(),
            Self::PlanarPinch {
                unit_u,
                dsx_dsy,
                dld_dsy,
            } => {
                let gx_dot_u = dot(gx, unit_u);
                let coeff = gx_dot_u * (dsx_dsy - 1.0) + g_ld * dld_dsy;
                gx.iter()
                    .zip(unit_u.iter())
                    .map(|(&g, &u)| g + coeff * u)
                    .collect()
            }
            Self::OrthogonalMix { matrix, dim } => {
                let mut gy = vec![0.0; *dim];
                for (i, gy_i) in gy.iter_mut().enumerate().take(*dim) {
                    let row = i * *dim;
                    let mut acc = 0.0;
                    for (&m_ij, &gx_j) in matrix[row..row + *dim].iter().zip(gx.iter()) {
                        acc += m_ij * gx_j;
                    }
                    *gy_i = acc;
                }
                gy
            }
            Self::GroupFunnel {
                a_mu,
                a_tau,
                g_idx,
                gamma,
                inv_sig,
                dls_dtau,
                x_g,
            } => {
                let mut gy = gx.to_vec();
                let mut sum_gx_g = 0.0;
                let mut cross = 0.0;
                for (&idx, &xg_val) in g_idx.iter().zip(x_g.iter()) {
                    let g_val = gx[idx];
                    gy[idx] = g_val * inv_sig;
                    sum_gx_g += g_val;
                    cross -= g_val * xg_val;
                }
                gy[*a_mu] = gx[*a_mu] - gamma * inv_sig * sum_gx_g;
                gy[*a_tau] = gx[*a_tau] + dls_dtau * (cross + (g_idx.len() as f64) * g_ld);
                gy
            }
        }
    }
}

/// Build lower-triangular Cholesky `L` and `log |det L|` for an AR(1) or equicorrelated matrix.
fn corr_cholesky(dim: usize, rho: f64, corr_type: CorrelationType) -> Option<(Mat<f64>, f64)> {
    let mut sigma = Mat::zeros(dim, dim);
    match corr_type {
        CorrelationType::Ar1 => {
            if !rho.is_finite() || rho.abs() >= 0.999 {
                return None;
            }
            for i in 0..dim {
                for j in 0..dim {
                    let lag = i.abs_diff(j);
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let val = rho.powi(lag as i32);
                    sigma[(i, j)] = val;
                }
            }
        }
        CorrelationType::Equicorr => {
            #[allow(clippy::cast_precision_loss)]
            let lo = -1.0 / (dim.saturating_sub(1).max(1) as f64);
            if !rho.is_finite() || rho <= lo + 1e-9 || rho >= 0.999 {
                return None;
            }
            for i in 0..dim {
                for j in 0..dim {
                    sigma[(i, j)] = if i == j { 1.0 } else { rho };
                }
            }
        }
    }
    let (l_mat, log_det_sigma) = stabilized_cholesky(&sigma)?;
    Some((l_mat, 0.5 * log_det_sigma))
}

fn validated_group_axes(
    dim: usize,
    mu_axis: usize,
    tau_axis: usize,
    group_axes: &[usize],
) -> (usize, usize, Vec<usize>) {
    let a_mu = mu_axis % dim;
    let mut a_tau = tau_axis % dim;
    if a_mu == a_tau {
        a_tau = (a_mu + 1) % dim;
    }
    let mut g: Vec<usize> = group_axes
        .iter()
        .map(|&ax| ax % dim)
        .filter(|&ax| ax != a_mu && ax != a_tau)
        .collect();
    g.sort_unstable();
    g.dedup();
    if g.is_empty() {
        g = (0..dim).filter(|&ax| ax != a_mu && ax != a_tau).collect();
    }
    (a_mu, a_tau, g)
}

fn unit_direction(dir: &[f64]) -> Option<Vec<f64>> {
    let norm_sq: f64 = dir.iter().map(|&v| v * v).sum();
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    Some(dir.iter().map(|&v| v / norm).collect())
}

impl DiffeoLayer {
    /// Short static name of this layer variant.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Affine { .. } => "Affine",
            Self::CorrelationShear { .. } => "CorrelationShear",
            Self::FunnelWarp { .. } => "FunnelWarp",
            Self::BananaWarp { .. } => "BananaWarp",
            Self::SinhArcsinh { .. } => "SinhArcsinh",
            Self::PlanarPinch { .. } => "PlanarPinch",
            Self::OrthogonalMix { .. } => "OrthogonalMix",
            Self::GroupFunnel { .. } => "GroupFunnel",
        }
    }

    /// Asymptotic polynomial growth exponent `p(T_k)` for finite-moment certification.
    #[must_use]
    pub fn growth_exponent(&self) -> f64 {
        match self {
            Self::Affine { .. }
            | Self::CorrelationShear { .. }
            | Self::FunnelWarp { .. }
            | Self::PlanarPinch { .. }
            | Self::OrthogonalMix { .. }
            | Self::GroupFunnel { .. } => 1.0,
            Self::BananaWarp { alpha, .. } => {
                if alpha.abs() > 0.0 {
                    2.0
                } else {
                    1.0
                }
            }
            Self::SinhArcsinh { tail, .. } => tail.iter().copied().fold(1.0_f64, f64::max),
        }
    }

    /// L1 deformation intensity of this layer relative to the identity map.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn intensity(&self) -> f64 {
        match self {
            Self::Affine { shift, log_scale } => {
                let d = shift.len().max(1) as f64;
                let s_mean: f64 = shift.iter().map(|v| v.abs()).sum::<f64>() / d;
                let l_mean: f64 = log_scale.iter().map(|v| v.abs()).sum::<f64>() / d;
                s_mean + l_mean
            }
            Self::CorrelationShear { rho, .. } => rho.abs(),
            Self::FunnelWarp { alpha, .. }
            | Self::BananaWarp { alpha, .. }
            | Self::PlanarPinch { alpha, .. } => alpha.abs(),
            Self::SinhArcsinh { skew, tail } => {
                let d = skew.len().max(1) as f64;
                let sk: f64 = skew.iter().map(|v| v.abs()).sum::<f64>() / d;
                let tl: f64 = tail.iter().map(|v| (v - 1.0).abs()).sum::<f64>() / d;
                sk + tl
            }
            Self::OrthogonalMix { .. } => 0.0,
            Self::GroupFunnel { alpha, gamma, .. } => alpha.abs() + gamma.abs(),
        }
    }

    /// Forward pushforward `y = f(x)` and forward log-Jacobian `log |det J_f(x)|`.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::too_many_lines
    )]
    pub fn forward(&self, x: &[f64]) -> (Vec<f64>, f64) {
        let d = x.len();
        match self {
            Self::Affine { shift, log_scale } => {
                let mut y = Vec::with_capacity(d);
                let mut ld = 0.0;
                for j in 0..d {
                    let ls = log_scale[j];
                    y.push(ls.exp() * x[j] + shift[j]);
                    ld += ls;
                }
                (y, ld)
            }
            Self::CorrelationShear { rho, corr_type } => {
                let Some((l_mat, ld)) = corr_cholesky(d, *rho, *corr_type) else {
                    return (vec![f64::NAN; d], f64::NAN);
                };
                let mut y = vec![0.0; d];
                for i in 0..d {
                    let mut acc = 0.0;
                    for j in 0..=i {
                        acc += l_mat[(i, j)] * x[j];
                    }
                    y[i] = acc;
                }
                (y, ld)
            }
            Self::FunnelWarp { axis, alpha, cap } => {
                let ax = axis % d;
                let c = cap.max(1e-3);
                let xa = x[ax];
                let s = c * (xa / c).tanh();
                let log_scale = 0.5 * alpha * s;
                let scale = log_scale.exp();
                let mut y: Vec<f64> = x.iter().map(|&xj| xj * scale).collect();
                y[ax] = xa;
                (y, (d.saturating_sub(1) as f64) * log_scale)
            }
            Self::BananaWarp {
                axis,
                alpha,
                offset,
            } => {
                let ax = axis % d;
                let xa = x[ax];
                let shift = alpha * (xa * xa - offset);
                let mut y: Vec<f64> = x.iter().map(|&xj| xj + shift).collect();
                y[ax] = xa;
                (y, 0.0)
            }
            Self::SinhArcsinh { skew, tail } => {
                let mut y = Vec::with_capacity(d);
                let mut ld = 0.0;
                for j in 0..d {
                    let u = tail[j] * x[j].asinh() + skew[j];
                    y.push(u.sinh());
                    ld += u.cosh().ln() + tail[j].ln() - 0.5 * (x[j] * x[j]).ln_1p();
                }
                (y, ld)
            }
            Self::PlanarPinch {
                direction,
                alpha,
                bias,
            } => {
                let Some(u) = unit_direction(direction) else {
                    return (vec![f64::NAN; d], f64::NAN);
                };
                let s = dot(x, &u);
                let t = (s + bias).tanh();
                let y: Vec<f64> = x
                    .iter()
                    .zip(u.iter())
                    .map(|(&xj, &uj)| xj + alpha * t * uj)
                    .collect();
                let ld = (alpha * (1.0 - t * t)).ln_1p();
                (y, ld)
            }
            Self::OrthogonalMix { matrix, dim, shift } => {
                let mut y = vec![0.0; *dim];
                for i in 0..*dim {
                    let row = i * *dim;
                    let mut acc = 0.0;
                    for j in 0..*dim {
                        acc += matrix[row + j] * x[j];
                    }
                    if let Some(sh) = shift {
                        acc += sh[i];
                    }
                    y[i] = acc;
                }
                (y, 0.0)
            }
            Self::GroupFunnel {
                mu_axis,
                tau_axis,
                group_axes,
                alpha,
                gamma,
                log_sigma0,
                cap,
            } => {
                let (a_mu, a_tau, g_idx) = validated_group_axes(d, *mu_axis, *tau_axis, group_axes);
                let c = cap.max(1e-3);
                let s = c * (x[a_tau] / c).tanh();
                let log_sig = alpha * s + log_sigma0;
                let sig = log_sig.exp();
                let mut y = x.to_vec();
                for &idx in &g_idx {
                    y[idx] = gamma * x[a_mu] + sig * x[idx];
                }
                (y, (g_idx.len() as f64) * log_sig)
            }
        }
    }

    /// Exact inverse `x = f^{-1}(y)`, forward log-Jacobian `ld_fwd = log |det J_f(x)|`,
    /// and reverse-mode pullback state.
    #[allow(
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::too_many_lines
    )]
    fn inverse_with_pullback(&self, y: &[f64]) -> Option<(Vec<f64>, f64, LayerPullback)> {
        let d = y.len();
        match self {
            Self::Affine { shift, log_scale } => {
                let mut x = Vec::with_capacity(d);
                let mut inv_scales = Vec::with_capacity(d);
                let mut ld_fwd = 0.0;
                for j in 0..d {
                    let ls = log_scale[j];
                    let is = (-ls).exp();
                    x.push((y[j] - shift[j]) * is);
                    inv_scales.push(is);
                    ld_fwd += ls;
                }
                Some((x, ld_fwd, LayerPullback::Affine { inv_scales }))
            }
            Self::CorrelationShear { rho, corr_type } => {
                let (chol_l, ld_fwd) = corr_cholesky(d, *rho, *corr_type)?;
                let mut x = y.to_vec();
                solve_lower_in_place(&chol_l, &mut x);
                Some((x, ld_fwd, LayerPullback::CorrelationShear { chol_l }))
            }
            Self::FunnelWarp { axis, alpha, cap } => {
                let ax = axis % d;
                let c = cap.max(1e-3);
                let ya = y[ax];
                let t = (ya / c).tanh();
                let s = c * t;
                let dls_dya = 0.5 * alpha * (1.0 - t * t);
                let log_scale = 0.5 * alpha * s;
                let inv_scale = (-log_scale).exp();
                let mut x: Vec<f64> = y.iter().map(|&yj| yj * inv_scale).collect();
                x[ax] = ya;
                let ld_fwd = (d.saturating_sub(1) as f64) * log_scale;
                let pb = LayerPullback::FunnelWarp {
                    axis: ax,
                    inv_scale,
                    dls_dya,
                    x: x.clone(),
                };
                Some((x, ld_fwd, pb))
            }
            Self::BananaWarp {
                axis,
                alpha,
                offset,
            } => {
                let ax = axis % d;
                let ya = y[ax];
                let shift = alpha * (ya * ya - offset);
                let mut x: Vec<f64> = y.iter().map(|&yj| yj - shift).collect();
                x[ax] = ya;
                let pb = LayerPullback::BananaWarp {
                    axis: ax,
                    alpha: *alpha,
                    ya,
                };
                Some((x, 0.0, pb))
            }
            Self::SinhArcsinh { skew, tail } => {
                let mut x = Vec::with_capacity(d);
                let mut dx_dy = Vec::with_capacity(d);
                let mut dld_dy = Vec::with_capacity(d);
                let mut ld_fwd = 0.0;
                for j in 0..d {
                    let u = y[j].asinh();
                    let a = (u - skew[j]) / tail[j];
                    x.push(a.sinh());
                    let cosh_a = a.cosh();
                    let cosh_u = u.cosh();
                    ld_fwd += cosh_u.ln() + tail[j].ln() - cosh_a.ln();
                    dx_dy.push(cosh_a / (tail[j] * cosh_u));
                    dld_dy.push((u.tanh() - a.tanh() / tail[j]) / cosh_u);
                }
                Some((x, ld_fwd, LayerPullback::SinhArcsinh { dx_dy, dld_dy }))
            }
            Self::PlanarPinch {
                direction,
                alpha,
                bias,
            } => {
                let unit_u = unit_direction(direction)?;
                if alpha.abs() >= 0.999 {
                    return None;
                }
                let s_y = dot(y, &unit_u);
                let mut s_x = s_y;
                for _ in 0..12 {
                    let t = (s_x + bias).tanh();
                    let f = s_x + alpha * t - s_y;
                    let df = 1.0 + alpha * (1.0 - t * t);
                    let step = f / df;
                    s_x -= step;
                    if step.abs() < 1e-14 {
                        break;
                    }
                }
                let t_x = (s_x + bias).tanh();
                let sech2 = 1.0 - t_x * t_x;
                let df_x = 1.0 + alpha * sech2;
                let x: Vec<f64> = y
                    .iter()
                    .zip(unit_u.iter())
                    .map(|(&yj, &uj)| yj - (s_y - s_x) * uj)
                    .collect();
                let ld_fwd = df_x.ln();
                let dsx_dsy = 1.0 / df_x;
                let dld_dsy = (-2.0 * alpha * t_x * sech2) / (df_x * df_x);
                Some((
                    x,
                    ld_fwd,
                    LayerPullback::PlanarPinch {
                        unit_u,
                        dsx_dsy,
                        dld_dsy,
                    },
                ))
            }
            Self::OrthogonalMix { matrix, dim, shift } => {
                let yr: Vec<f64> = match shift {
                    Some(sh) => y.iter().zip(sh.iter()).map(|(&yi, &si)| yi - si).collect(),
                    None => y.to_vec(),
                };
                let mut x = vec![0.0; *dim];
                for j in 0..*dim {
                    let mut acc = 0.0;
                    for i in 0..*dim {
                        acc += matrix[i * *dim + j] * yr[i];
                    }
                    x[j] = acc;
                }
                Some((
                    x,
                    0.0,
                    LayerPullback::OrthogonalMix {
                        matrix: matrix.clone(),
                        dim: *dim,
                    },
                ))
            }
            Self::GroupFunnel {
                mu_axis,
                tau_axis,
                group_axes,
                alpha,
                gamma,
                log_sigma0,
                cap,
            } => {
                let (a_mu, a_tau, g_idx) = validated_group_axes(d, *mu_axis, *tau_axis, group_axes);
                let c = cap.max(1e-3);
                let t = (y[a_tau] / c).tanh();
                let s = c * t;
                let dls_dtau = alpha * (1.0 - t * t);
                let log_sig = alpha * s + log_sigma0;
                let inv_sig = (-log_sig).exp();
                let mut x = y.to_vec();
                let mut x_g = Vec::with_capacity(g_idx.len());
                for &idx in &g_idx {
                    let val = inv_sig * (y[idx] - gamma * y[a_mu]);
                    x[idx] = val;
                    x_g.push(val);
                }
                let ld_fwd = (g_idx.len() as f64) * log_sig;
                let pb = LayerPullback::GroupFunnel {
                    a_mu,
                    a_tau,
                    g_idx,
                    gamma: *gamma,
                    inv_sig,
                    dls_dtau,
                    x_g,
                };
                Some((x, ld_fwd, pb))
            }
        }
    }

    /// Shrink this layer's deformation parameters toward the identity map by `factor in (0, 1)`.
    #[must_use]
    fn shrink_toward_identity(&self, factor: f64) -> Self {
        match self {
            Self::Affine { shift, log_scale } => Self::Affine {
                shift: shift.iter().map(|&v| v * factor).collect(),
                log_scale: log_scale.iter().map(|&v| v * factor).collect(),
            },
            Self::CorrelationShear { rho, corr_type } => Self::CorrelationShear {
                rho: rho * factor,
                corr_type: *corr_type,
            },
            Self::FunnelWarp { axis, alpha, cap } => Self::FunnelWarp {
                axis: *axis,
                alpha: alpha * factor,
                cap: *cap,
            },
            Self::BananaWarp {
                axis,
                alpha,
                offset,
            } => Self::BananaWarp {
                axis: *axis,
                alpha: alpha * factor,
                offset: *offset,
            },
            Self::SinhArcsinh { skew, tail } => Self::SinhArcsinh {
                skew: skew.iter().map(|&v| v * factor).collect(),
                tail: tail.iter().map(|&v| 1.0 + (v - 1.0) * factor).collect(),
            },
            Self::PlanarPinch {
                direction,
                alpha,
                bias,
            } => Self::PlanarPinch {
                direction: direction.clone(),
                alpha: alpha * factor,
                bias: bias * factor,
            },
            Self::OrthogonalMix { matrix, dim, shift } => Self::OrthogonalMix {
                matrix: matrix.clone(),
                dim: *dim,
                shift: shift
                    .as_ref()
                    .map(|sh| sh.iter().map(|&v| v * factor).collect()),
            },
            Self::GroupFunnel {
                mu_axis,
                tau_axis,
                group_axes,
                alpha,
                gamma,
                log_sigma0,
                cap,
            } => Self::GroupFunnel {
                mu_axis: *mu_axis,
                tau_axis: *tau_axis,
                group_axes: group_axes.clone(),
                alpha: alpha * factor,
                gamma: gamma * factor,
                log_sigma0: log_sigma0 * factor,
                cap: *cap,
            },
        }
    }
}

/// Constructive exact-truth pushforward generative program `X = T_K(...T_1(Z)), Z ~ base`.
///
/// Directly implements [`LocalOracle`], [`DensityOracle`], and [`SyncOracle`] with
/// `NormalizationProvenance::Exact`, [`DerivativeSource::Analytical`], and
/// [`ExecutionAffinity::ConcurrentWorkers`], allowing any `numenomics` inference engine
/// (NUTS, Jet-Sheaf, INLA, Lévy-Curl, Coalescence, etc.) to run directly on generated targets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PushforwardProgram {
    /// Tractable base distribution `Z ~ base`.
    pub base: MixBase,
    /// Ordered sequence of invertible diffeomorphism layers `T_1, ..., T_K`.
    pub layers: Vec<DiffeoLayer>,
    /// Human-readable target identifier.
    pub name: String,
    /// Optional additive log-normalizing offset (`0.0` for exact normalized density).
    pub hidden_log_z: f64,
}

impl PushforwardProgram {
    /// Create a new normalized [`PushforwardProgram`] (`hidden_log_z = 0.0`).
    #[must_use]
    pub fn new(base: MixBase, layers: Vec<DiffeoLayer>, name: impl Into<String>) -> Self {
        Self {
            base,
            layers,
            name: name.into(),
            hidden_log_z: 0.0,
        }
    }

    /// Ambient parameter dimension `D`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.base.dim()
    }

    /// Count AST structural nodes: `1 (base) + K (components) + L (layers)`.
    #[must_use]
    pub fn ast_node_count(&self) -> usize {
        1 + self.base.n_components() + self.layers.len()
    }

    /// Total L1 warp deformation intensity across all layers.
    #[must_use]
    pub fn warp_intensity(&self) -> f64 {
        self.layers.iter().map(DiffeoLayer::intensity).sum()
    }

    /// Compositional asymptotic growth exponent upper bound `p(T) = \prod_k p(T_k)`.
    #[must_use]
    pub fn growth_exponent(&self) -> f64 {
        self.layers
            .iter()
            .fold(1.0, |acc, layer| acc * layer.growth_exponent())
    }

    /// Certify `E[||T(Z)||^2] < \infty` via exact compositional growth-exponent bound.
    #[must_use]
    pub fn has_finite_variance(&self) -> bool {
        let p = self.growth_exponent();
        match self.base.kind {
            BaseKind::Normal => true,
            BaseKind::StudentT { df } => (2.0 * p) < df,
        }
    }

    /// Name of the first non-orthogonal warp layer (or `"Identity"` if none).
    #[must_use]
    pub fn primary_layer_name(&self) -> &'static str {
        for layer in &self.layers {
            if !matches!(layer, DiffeoLayer::OrthogonalMix { .. }) {
                return layer.kind_name();
            }
        }
        self.layers
            .first()
            .map_or("Identity", DiffeoLayer::kind_name)
    }

    /// Compact structural signature string for coverage tracking.
    #[must_use]
    pub fn signature(&self) -> String {
        let layer_names = if self.layers.is_empty() {
            "Identity".to_owned()
        } else {
            self.layers
                .iter()
                .map(DiffeoLayer::kind_name)
                .collect::<Vec<_>>()
                .join("+")
        };
        format!(
            "d{}:{}(M={}):{layer_names}",
            self.dim(),
            self.base.kind.as_str(),
            self.base.n_components()
        )
    }

    /// Exact forward pushforward `x = T(z)` and forward log-Jacobian `log |det J_T(z)|`.
    #[must_use]
    pub fn forward(&self, z: &[f64]) -> (Vec<f64>, f64) {
        let mut x = z.to_vec();
        let mut total_ld = 0.0;
        for layer in &self.layers {
            let (next_x, ld) = layer.forward(&x);
            x = next_x;
            total_ld += ld;
        }
        (x, total_ld)
    }

    /// Exact inverse `z = T^{-1}(x)` and inverse log-Jacobian `log |det J_{T^{-1}}(x)| = -log |det J_T(z)|`.
    #[must_use]
    pub fn inverse(&self, x: &[f64]) -> (Vec<f64>, f64) {
        let mut z = x.to_vec();
        let mut total_ld_fwd = 0.0;
        for layer in self.layers.iter().rev() {
            let Some((prev_z, ld_fwd, _)) = layer.inverse_with_pullback(&z) else {
                return (vec![f64::NAN; x.len()], f64::NAN);
            };
            z = prev_z;
            total_ld_fwd += ld_fwd;
        }
        (z, -total_ld_fwd)
    }

    /// Exact target log-density `\log p_X(x)`.
    #[must_use]
    pub fn log_density(&self, x: &[f64]) -> f64 {
        let (z, log_det_inv) = self.inverse(x);
        if !log_det_inv.is_finite() || z.iter().any(|v| !v.is_finite()) {
            return f64::NAN;
        }
        self.base.log_prob(&z) + log_det_inv + self.hidden_log_z
    }

    /// Exact target log-density `\log p_X(x)` and exact analytical gradient `\nabla_x \log p_X(x)`.
    pub fn log_density_and_grad(&self, x: &[f64], grad_out: &mut [f64]) -> f64 {
        let mut z = x.to_vec();
        let mut total_ld_fwd = 0.0;
        let mut pullbacks = Vec::with_capacity(self.layers.len());
        for layer in self.layers.iter().rev() {
            let Some((prev_z, ld_fwd, pb)) = layer.inverse_with_pullback(&z) else {
                grad_out.fill(f64::NAN);
                return f64::NAN;
            };
            z = prev_z;
            total_ld_fwd += ld_fwd;
            pullbacks.push(pb);
        }

        let mut g_cur = vec![0.0; z.len()];
        let lp_z = self.base.log_prob_and_grad(&z, &mut g_cur);
        let lp_x = lp_z - total_ld_fwd + self.hidden_log_z;
        if !lp_x.is_finite() {
            grad_out.fill(0.0);
            return lp_x;
        }

        for pb in pullbacks.iter().rev() {
            g_cur = pb.pull(&g_cur, -1.0);
        }
        grad_out.copy_from_slice(&g_cur);
        lp_x
    }

    /// Draw `n` exact i.i.d. target samples `X = T(Z), Z ~ base` using `Philox-4x32-10`.
    pub fn sample_exact(&self, n: usize, rng: &mut Substream) -> Vec<Vec<f64>> {
        let zs = self.base.sample_exact(n, rng);
        zs.into_iter().map(|z| self.forward(&z).0).collect()
    }
}

// ---------------------------------------------------------------------------
// Oracle Trait Implementations for PushforwardProgram
// ---------------------------------------------------------------------------

/// Caller-thread evaluator borrowing a [`PushforwardProgram`].
#[derive(Clone, Copy, Debug)]
pub struct PushforwardEvaluator<'a> {
    program: &'a PushforwardProgram,
}

/// Owned worker evaluator for concurrent multi-thread execution (`SyncOracle`).
#[derive(Clone, Debug)]
pub struct PushforwardWorkerEvaluator {
    program: PushforwardProgram,
}

fn eval_program_density(
    program: &PushforwardProgram,
    theta: &[f64],
) -> Result<EvalOutcome<f64>, OracleError> {
    let dim = program.dim();
    if theta.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: theta.len(),
        });
    }
    if theta.iter().any(|v| !v.is_finite()) {
        return Err(OracleError::NonFiniteOutput {
            detail: "non-finite input theta".to_owned(),
        });
    }
    let lp = program.log_density(theta);
    if lp.is_finite() {
        Ok(EvalOutcome::Finite(lp))
    } else if lp == f64::NEG_INFINITY {
        Ok(EvalOutcome::OutsideSupport)
    } else {
        Err(OracleError::NonFiniteOutput {
            detail: format!("non-finite log_density ({lp})"),
        })
    }
}

fn eval_program_grad(
    program: &PushforwardProgram,
    theta: &[f64],
    grad_out: &mut [f64],
) -> Result<EvalOutcome<f64>, OracleError> {
    let dim = program.dim();
    if theta.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: theta.len(),
        });
    }
    if grad_out.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: grad_out.len(),
        });
    }
    if theta.iter().any(|v| !v.is_finite()) {
        return Err(OracleError::NonFiniteOutput {
            detail: "non-finite input theta".to_owned(),
        });
    }
    let lp = program.log_density_and_grad(theta, grad_out);
    if lp == f64::NEG_INFINITY {
        return Ok(EvalOutcome::OutsideSupport);
    }
    if !lp.is_finite() || grad_out.iter().any(|g| !g.is_finite()) {
        return Err(OracleError::NonFiniteOutput {
            detail: format!("non-finite log_density ({lp}) or gradient"),
        });
    }
    Ok(EvalOutcome::Finite(lp))
}

fn eval_program_batch(
    program: &PushforwardProgram,
    states_flat: &[f64],
    n_states: usize,
    lps_out: &mut [EvalOutcome<f64>],
) -> Result<(), OracleError> {
    let dim = program.dim();
    let expected = n_states.saturating_mul(dim);
    if states_flat.len() != expected {
        return Err(OracleError::DimensionMismatch {
            expected,
            actual: states_flat.len(),
        });
    }
    if lps_out.len() != n_states {
        return Err(OracleError::DimensionMismatch {
            expected: n_states,
            actual: lps_out.len(),
        });
    }
    for (i, out) in lps_out.iter_mut().enumerate() {
        let slice = &states_flat[i * dim..(i + 1) * dim];
        *out = eval_program_density(program, slice)?;
    }
    Ok(())
}

impl LocalOracle for PushforwardProgram {
    fn descriptor(&self) -> OracleDescriptor {
        let dim = self.dim();
        OracleDescriptor {
            name: self.name.clone(),
            dim,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY
                | CapabilitySet::GRAD
                | CapabilitySet::BATCH_LOG_DENSITY,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: (0..dim).map(|i| format!("x[{i}]")).collect(),
        }
    }
}

impl DensityOracle for PushforwardProgram {
    type Evaluator<'a> = PushforwardEvaluator<'a>;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(PushforwardEvaluator { program: self })
    }
}

impl SyncOracle for PushforwardProgram {
    type WorkerEvaluator = PushforwardWorkerEvaluator;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(PushforwardWorkerEvaluator {
            program: self.clone(),
        })
    }
}

impl DensityEvaluator for PushforwardEvaluator<'_> {
    fn dim(&self) -> usize {
        self.program.dim()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        eval_program_density(self.program, theta)
    }
}

impl GradEvaluator for PushforwardEvaluator<'_> {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        eval_program_grad(self.program, theta, grad_out)
    }
}

impl BatchLogDensityEvaluator for PushforwardEvaluator<'_> {
    fn log_density_batch(
        &mut self,
        states_flat: &[f64],
        n_states: usize,
        lps_out: &mut [EvalOutcome<f64>],
    ) -> Result<(), OracleError> {
        eval_program_batch(self.program, states_flat, n_states, lps_out)
    }
}

impl DensityEvaluator for PushforwardWorkerEvaluator {
    fn dim(&self) -> usize {
        self.program.dim()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        eval_program_density(&self.program, theta)
    }
}

impl GradEvaluator for PushforwardWorkerEvaluator {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        eval_program_grad(&self.program, theta, grad_out)
    }
}

impl BatchLogDensityEvaluator for PushforwardWorkerEvaluator {
    fn log_density_batch(
        &mut self,
        states_flat: &[f64],
        n_states: usize,
        lps_out: &mut [EvalOutcome<f64>],
    ) -> Result<(), OracleError> {
        eval_program_batch(&self.program, states_flat, n_states, lps_out)
    }
}

// ---------------------------------------------------------------------------
// 2. Exact Ground-Truth Evaluation & Latent-Space Mode-TVD
// ---------------------------------------------------------------------------

/// Exact ground-truth discrepancy metrics comparing solver draws against a [`PushforwardProgram`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExactEvaluationMetrics {
    /// Standardized RMS mean error `sqrt(mean(((mu_hat - mu_ref) / sd_ref)^2))`.
    pub mean_error: f64,
    /// Standardized RMS log-std error `sqrt(mean((ln(sd_hat / sd_ref))^2))`.
    pub var_error: f64,
    /// Normalized sliced quantile error (NQE) across random 1D projections.
    pub quantile_error: f64,
    /// Normalized energy distance (NED) between resampled draws and exact samples.
    pub energy_distance: f64,
    /// Exact latent-space Mode-Weight TVD via `T^{-1}` and base soft responsibilities (`0.0` if unimodal).
    pub mode_tvd: f64,
    /// Combined worst-case exact error `e_true = max(energy_distance, quantile_error, mode_tvd)`.
    pub combined_error: f64,
}

impl ExactEvaluationMetrics {
    /// Sentinel failure metrics for non-finite or empty solver outputs.
    #[must_use]
    pub const fn failure_sentinel() -> Self {
        Self {
            mean_error: 10.0,
            var_error: 10.0,
            quantile_error: 10.0,
            energy_distance: 10.0,
            mode_tvd: 1.0,
            combined_error: 10.0,
        }
    }
}

/// Normalize optional log-weights into a probability simplex vector.
#[allow(clippy::cast_precision_loss)]
fn normalized_weights(n: usize, log_weights: Option<&[f64]>) -> Option<Vec<f64>> {
    if n == 0 {
        return None;
    }
    match log_weights {
        None => Some(vec![1.0 / (n as f64); n]),
        Some(lw) => {
            if lw.len() != n || lw.iter().any(|v| v.is_nan() || *v == f64::INFINITY) {
                return None;
            }
            let lse = log_sum_exp(lw);
            if !lse.is_finite() {
                return None;
            }
            let mut w: Vec<f64> = lw.iter().map(|&v| (v - lse).exp()).collect();
            let s: f64 = w.iter().sum();
            if !s.is_finite() || s <= 0.0 {
                return None;
            }
            for wi in &mut w {
                *wi /= s;
            }
            Some(w)
        }
    }
}

/// Systematic resampling of weighted draws to `n_out` unweighted draws.
#[allow(clippy::cast_precision_loss)]
fn resample_draws(
    draws: &[Vec<f64>],
    weights: &[f64],
    n_out: usize,
    rng: &mut Substream,
) -> Vec<Vec<f64>> {
    let n = draws.len();
    let u0 = rng.uniform_f64();
    let mut out = Vec::with_capacity(n_out);
    let mut cdf = weights[0];
    let mut idx = 0_usize;
    let n_out_f = n_out as f64;
    for m in 0..n_out {
        let u = (u0 + (m as f64)) / n_out_f;
        while u > cdf && idx + 1 < n {
            idx += 1;
            cdf += weights[idx];
        }
        out.push(draws[idx].clone());
    }
    out
}

fn euclidean_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

/// Empirical energy distance `sqrt(max(2 E||X-Y|| - E||X-X'|| - E||Y-Y'||, 0))`.
#[allow(clippy::cast_precision_loss)]
fn empirical_energy_distance(xs: &[Vec<f64>], ys: &[Vec<f64>], max_n: usize) -> f64 {
    let nx = xs.len().min(max_n);
    let ny = ys.len().min(max_n);
    if nx < 2 || ny < 2 {
        return 10.0;
    }
    let mut cross = 0.0;
    for x in &xs[..nx] {
        for y in &ys[..ny] {
            cross += euclidean_dist(x, y);
        }
    }
    cross /= (nx * ny) as f64;

    let mut xx = 0.0;
    for i in 0..nx {
        for j in (i + 1)..nx {
            xx += euclidean_dist(&xs[i], &xs[j]);
        }
    }
    xx = (2.0 * xx) / ((nx * nx) as f64);

    let mut yy = 0.0;
    for i in 0..ny {
        for j in (i + 1)..ny {
            yy += euclidean_dist(&ys[i], &ys[j]);
        }
    }
    yy = (2.0 * yy) / ((ny * ny) as f64);

    (2.0 * cross - xx - yy).max(0.0).sqrt()
}

/// Linear-interpolated quantile on a sorted non-empty slice.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Evaluate solver draws (with optional log importance weights) against exact ground truth
/// of a [`PushforwardProgram`], computing standardized mean/variance errors, normalized
/// sliced quantile error (NQE), normalized energy distance (NED), and exact latent-space
/// Mode-Weight TVD.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
pub fn evaluate_against_exact(
    program: &PushforwardProgram,
    draws: &[Vec<f64>],
    log_weights: Option<&[f64]>,
    n_ref: usize,
    rng: &mut Substream,
) -> ExactEvaluationMetrics {
    let dim = program.dim();
    if draws.is_empty()
        || draws
            .iter()
            .any(|row| row.len() != dim || row.iter().any(|v| !v.is_finite()))
    {
        return ExactEvaluationMetrics::failure_sentinel();
    }
    let Some(weights) = normalized_weights(draws.len(), log_weights) else {
        return ExactEvaluationMetrics::failure_sentinel();
    };

    let n_ref_eff = n_ref.max(64);
    let draws_eval = resample_draws(draws, &weights, n_ref_eff, rng);
    let exact_samples = program.sample_exact(n_ref_eff, rng);

    // Exact reference mean, variance, and RMS scale.
    let n_f = n_ref_eff as f64;
    let mut mu_ref = vec![0.0; dim];
    let mut mu_hat = vec![0.0; dim];
    for x in &exact_samples {
        for j in 0..dim {
            mu_ref[j] += x[j];
        }
    }
    for x in &draws_eval {
        for j in 0..dim {
            mu_hat[j] += x[j];
        }
    }
    for j in 0..dim {
        mu_ref[j] /= n_f;
        mu_hat[j] /= n_f;
    }

    let mut var_ref = vec![0.0; dim];
    let mut var_hat = vec![0.0; dim];
    let mut sq_norm_sum = 0.0;
    for x in &exact_samples {
        for j in 0..dim {
            let diff = x[j] - mu_ref[j];
            var_ref[j] += diff * diff;
            sq_norm_sum += diff * diff;
        }
    }
    for x in &draws_eval {
        for j in 0..dim {
            let diff = x[j] - mu_hat[j];
            var_hat[j] += diff * diff;
        }
    }
    let mut mean_err_sq = 0.0;
    let mut var_err_sq = 0.0;
    for j in 0..dim {
        var_ref[j] = (var_ref[j] / n_f).max(1e-8);
        var_hat[j] = (var_hat[j] / n_f).max(1e-8);
        let sd_ref = var_ref[j].sqrt();
        let m_diff = (mu_hat[j] - mu_ref[j]) / sd_ref;
        mean_err_sq += m_diff * m_diff;
        let v_diff = 0.5 * (var_hat[j] / var_ref[j]).ln();
        var_err_sq += v_diff * v_diff;
    }
    let dim_f = dim as f64;
    let mean_error = (mean_err_sq / dim_f).sqrt();
    let var_error = (var_err_sq / dim_f).sqrt();

    let rms_scale = (sq_norm_sum / n_f).sqrt() + 1e-8;
    let ed_raw = empirical_energy_distance(&draws_eval, &exact_samples, 160);
    let energy_distance = ed_raw / rms_scale;

    // Normalized sliced quantile error (NQE) across 24 random unit directions.
    let n_dirs = 24_usize;
    let n_qs = 19_usize;
    let mut nqe_sum = 0.0;
    let mut px = vec![0.0; n_ref_eff];
    let mut py = vec![0.0; n_ref_eff];
    for _ in 0..n_dirs {
        let mut dir = vec![0.0; dim];
        rng.fill_normal_f64(&mut dir);
        let norm = dot(&dir, &dir).sqrt() + 1e-12;
        for v in &mut dir {
            *v /= norm;
        }
        for (i, x) in draws_eval.iter().enumerate() {
            px[i] = dot(x, &dir);
        }
        for (i, y) in exact_samples.iter().enumerate() {
            py[i] = dot(y, &dir);
        }
        let mean_py: f64 = py.iter().sum::<f64>() / n_f;
        let std_py = (py
            .iter()
            .map(|&v| (v - mean_py) * (v - mean_py))
            .sum::<f64>()
            / n_f)
            .sqrt()
            + 1e-8;

        px.sort_by(f64::total_cmp);
        py.sort_by(f64::total_cmp);
        let mut q_sq = 0.0;
        for qi in 0..n_qs {
            let q = 0.05 + 0.90 * (qi as f64) / ((n_qs - 1) as f64);
            let diff = (sorted_quantile(&px, q) - sorted_quantile(&py, q)) / std_py;
            q_sq += diff * diff;
        }
        nqe_sum += (q_sq / (n_qs as f64)).sqrt();
    }
    let quantile_error = nqe_sum / (n_dirs as f64);

    // Exact latent-space Mode-Weight TVD via inverse pushforward and base responsibilities.
    let mode_tvd = if program.base.n_components() <= 1 {
        0.0
    } else {
        let k_len = program.base.n_components();
        let mut w_hat = vec![0.0; k_len];
        for (draw, &w_i) in draws.iter().zip(weights.iter()) {
            let (z_hat, _) = program.inverse(draw);
            let resp = program.base.responsibilities(&z_hat);
            for k in 0..k_len {
                w_hat[k] += w_i * resp[k];
            }
        }
        0.5 * w_hat
            .iter()
            .zip(program.base.weights.iter())
            .map(|(&wh, &wt)| (wh - wt).abs())
            .sum::<f64>()
    };

    let combined_error = energy_distance.max(quantile_error).max(mode_tvd);
    ExactEvaluationMetrics {
        mean_error,
        var_error,
        quantile_error,
        energy_distance,
        mode_tvd,
        combined_error,
    }
}

// ---------------------------------------------------------------------------
// 3. Red Hygiene & Oracle Solvability Gate
// ---------------------------------------------------------------------------

/// Result of Paper 03 Red Hygiene verification on a candidate [`PushforwardProgram`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HygieneReport {
    /// Whether the program passed all grammar, bijection, derivative, and conditioning checks.
    pub passed: bool,
    /// `"ok"` if passed, otherwise the first failing hygiene check reason.
    pub reason: String,
    /// Maximum round-trip invertibility error `max |T^{-1}(T(z)) - z|`.
    pub round_trip_error: f64,
    /// Numerical vs. analytical forward Jacobian log-det discrepancy.
    pub jacobian_error: f64,
    /// Analytical vs. central finite-difference gradient discrepancy.
    pub grad_fd_error: f64,
    /// 99th-percentile gradient norm across exact draws.
    pub p99_grad_norm: f64,
    /// Minimum eigenvalue of the exact target sample covariance.
    pub min_cov_eig: f64,
    /// Maximum eigenvalue of the exact target sample covariance.
    pub max_cov_eig: f64,
    /// Condition number `max_cov_eig / min_cov_eig`.
    pub condition_number: f64,
}

impl HygieneReport {
    fn rejected(reason: impl Into<String>) -> Self {
        Self {
            passed: false,
            reason: reason.into(),
            round_trip_error: f64::NAN,
            jacobian_error: f64::NAN,
            grad_fd_error: f64::NAN,
            p99_grad_norm: f64::NAN,
            min_cov_eig: f64::NAN,
            max_cov_eig: f64::NAN,
            condition_number: f64::INFINITY,
        }
    }
}

/// Validate Tier-A grammar bounds on a [`PushforwardProgram`].
///
/// # Errors
/// Returns a human-readable violation reason if any structural or parameter bound is exceeded.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn check_grammar_bounds(program: &PushforwardProgram) -> Result<(), String> {
    let base = &program.base;
    let dim = program.dim();
    if !(2..=12).contains(&dim) {
        return Err(format!("dim={dim} out of [2, 12]"));
    }
    let k_len = base.n_components();
    if !(1..=5).contains(&k_len) {
        return Err(format!("n_components={k_len} out of [1, 5]"));
    }
    if base.weights.len() != k_len || base.scales.len() != k_len {
        return Err("mismatched mixture base lengths".to_owned());
    }
    if program.layers.len() > 6 {
        return Err(format!("n_layers={} > 6", program.layers.len()));
    }
    if let BaseKind::StudentT { df } = base.kind
        && (!df.is_finite() || df < 2.5)
    {
        return Err(format!("student_t df={df} < 2.5"));
    }
    let w_sum: f64 = base.weights.iter().sum();
    if base.weights.iter().any(|&w| !w.is_finite() || w < 0.05) || (w_sum - 1.0).abs() > 1e-4 {
        return Err("invalid mixture weights".to_owned());
    }
    for k in 0..k_len {
        if base.means[k].len() != dim || base.scales[k].len() != dim {
            return Err("component dimension mismatch".to_owned());
        }
        if base.scales[k]
            .iter()
            .any(|&s| !s.is_finite() || !(0.1..=5.0).contains(&s))
        {
            return Err("scales out of [0.1, 5.0]".to_owned());
        }
        if base.means[k]
            .iter()
            .any(|&m| !m.is_finite() || m.abs() > 6.0)
        {
            return Err("means out of [-6.0, 6.0]".to_owned());
        }
    }

    for layer in &program.layers {
        match layer {
            DiffeoLayer::Affine { shift, log_scale } => {
                if shift.len() != dim || log_scale.len() != dim {
                    return Err("Affine dimension mismatch".to_owned());
                }
                if shift.iter().any(|&v| !v.is_finite() || v.abs() > 8.0)
                    || log_scale.iter().any(|&v| !v.is_finite() || v.abs() > 2.5)
                {
                    return Err("Affine params out of bounds".to_owned());
                }
            }
            DiffeoLayer::CorrelationShear { rho, corr_type } => {
                if !rho.is_finite() {
                    return Err("CorrelationShear non-finite rho".to_owned());
                }
                match corr_type {
                    CorrelationType::Ar1 => {
                        if rho.abs() > 0.95 {
                            return Err(
                                "CorrelationShear AR(1) rho out of [-0.95, 0.95]".to_owned()
                            );
                        }
                    }
                    CorrelationType::Equicorr => {
                        let lo = -1.0 / (dim.saturating_sub(1).max(1) as f64);
                        if !(*rho > lo + 1e-6 && *rho <= 0.95) {
                            return Err(
                                "CorrelationShear equicorr rho violates SPD bound".to_owned()
                            );
                        }
                    }
                }
            }
            DiffeoLayer::FunnelWarp { alpha, cap, .. } => {
                if !alpha.is_finite() || alpha.abs() > 1.5 || !cap.is_finite() || *cap <= 0.1 {
                    return Err("FunnelWarp params out of bounds".to_owned());
                }
            }
            DiffeoLayer::BananaWarp { alpha, offset, .. } => {
                if !alpha.is_finite() || alpha.abs() > 0.8 || !offset.is_finite() {
                    return Err("BananaWarp params out of bounds".to_owned());
                }
            }
            DiffeoLayer::SinhArcsinh { skew, tail } => {
                if skew.len() != dim || tail.len() != dim {
                    return Err("SinhArcsinh dimension mismatch".to_owned());
                }
                if skew.iter().any(|&v| !v.is_finite() || v.abs() > 1.8)
                    || tail
                        .iter()
                        .any(|&v| !v.is_finite() || !(0.4..=2.2).contains(&v))
                {
                    return Err("SinhArcsinh params out of bounds".to_owned());
                }
            }
            DiffeoLayer::PlanarPinch {
                direction,
                alpha,
                bias,
            } => {
                if direction.len() != dim || unit_direction(direction).is_none() {
                    return Err("PlanarPinch invalid direction".to_owned());
                }
                if !alpha.is_finite() || alpha.abs() > 0.85 || !bias.is_finite() {
                    return Err("PlanarPinch alpha/bias out of bounds".to_owned());
                }
            }
            DiffeoLayer::OrthogonalMix {
                matrix,
                dim: m_dim,
                shift,
            } => {
                if *m_dim != dim || matrix.len() != dim * dim {
                    return Err("OrthogonalMix dimension mismatch".to_owned());
                }
                if let Some(sh) = shift
                    && (sh.len() != dim || sh.iter().any(|v| !v.is_finite()))
                {
                    return Err("OrthogonalMix invalid shift".to_owned());
                }
                // Verify Q^T Q == I within 1e-4.
                for i in 0..dim {
                    for j in 0..dim {
                        let mut acc = 0.0;
                        for r in 0..dim {
                            acc += matrix[r * dim + i] * matrix[r * dim + j];
                        }
                        let target = if i == j { 1.0 } else { 0.0 };
                        if !acc.is_finite() || (acc - target).abs() > 1e-4 {
                            return Err("OrthogonalMix matrix not orthogonal".to_owned());
                        }
                    }
                }
            }
            DiffeoLayer::GroupFunnel {
                alpha,
                gamma,
                log_sigma0,
                cap,
                ..
            } => {
                if !alpha.is_finite()
                    || alpha.abs() > 1.35
                    || !gamma.is_finite()
                    || gamma.abs() > 1.35
                    || !log_sigma0.is_finite()
                    || log_sigma0.abs() > 1.5
                    || !cap.is_finite()
                    || *cap <= 0.1
                {
                    return Err("GroupFunnel params out of bounds".to_owned());
                }
            }
        }
    }
    Ok(())
}

/// Compute `log |det A|` of a small `d x d` row-major matrix via Gaussian elimination with partial pivoting.
fn log_abs_det_dense(mut a: Vec<f64>, d: usize) -> Option<f64> {
    let mut log_det = 0.0;
    for col in 0..d {
        let mut pivot_row = col;
        let mut pivot_abs = a[col * d + col].abs();
        for row in (col + 1)..d {
            let val = a[row * d + col].abs();
            if val > pivot_abs {
                pivot_abs = val;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs < 1e-15 {
            return None;
        }
        if pivot_row != col {
            for k in col..d {
                a.swap(col * d + k, pivot_row * d + k);
            }
        }
        let pivot = a[col * d + col];
        log_det += pivot.abs().ln();
        for row in (col + 1)..d {
            let factor = a[row * d + col] / pivot;
            for k in (col + 1)..d {
                a[row * d + k] -= factor * a[col * d + k];
            }
        }
    }
    Some(log_det)
}

/// Run Paper 03 Red Hygiene checks on a [`PushforwardProgram`]:
/// grammar bounds, bijection round-trip invertibility, numerical Jacobian log-det,
/// central finite-difference gradient agreement, finite log-density/grad over exact draws,
/// 99th-percentile gradient norm cap, and non-degenerate covariance eigenvalues.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
pub fn check_red_hygiene(program: &PushforwardProgram, rng: &mut Substream) -> HygieneReport {
    if let Err(reason) = check_grammar_bounds(program) {
        return HygieneReport::rejected(reason);
    }

    let d = program.dim();
    let z_test = program.base.sample_exact(4, rng);
    let mut rt_err = 0.0_f64;
    let mut x0 = Vec::new();
    let mut ld_fwd_0 = 0.0;
    for (idx, z) in z_test.iter().enumerate() {
        let (x, ld_fwd) = program.forward(z);
        let (z_rec, ld_inv) = program.inverse(&x);
        if !ld_fwd.is_finite()
            || !ld_inv.is_finite()
            || (ld_fwd + ld_inv).abs() > 1e-4
            || z_rec.iter().any(|v| !v.is_finite())
        {
            return HygieneReport::rejected("non-finite bijection or log-det mismatch");
        }
        for (&zr, &zo) in z_rec.iter().zip(z.iter()) {
            rt_err = rt_err.max((zr - zo).abs());
        }
        if idx == 0 {
            x0 = x;
            ld_fwd_0 = ld_fwd;
        }
    }
    if !rt_err.is_finite() || rt_err > 1e-4 {
        return HygieneReport::rejected(format!("bijection round-trip err {rt_err:.2e}"));
    }

    // Central finite-difference Jacobian log-det check at z_test[0].
    let eps = 1e-6;
    let z0 = &z_test[0];
    let mut jac = vec![0.0; d * d];
    for j in 0..d {
        let mut zp = z0.clone();
        let mut zm = z0.clone();
        zp[j] += eps;
        zm[j] -= eps;
        let (xp, _) = program.forward(&zp);
        let (xm, _) = program.forward(&zm);
        for i in 0..d {
            jac[i * d + j] = (xp[i] - xm[i]) / (2.0 * eps);
        }
    }
    let Some(ld_num) = log_abs_det_dense(jac, d) else {
        return HygieneReport::rejected("singular numerical Jacobian");
    };
    let jac_err = (ld_num - ld_fwd_0).abs();
    if !jac_err.is_finite() || jac_err > 1e-4 {
        return HygieneReport::rejected(format!("Jacobian mismatch {jac_err:.2e}"));
    }

    // Central finite-difference analytical gradient check at x0.
    let mut grad_ana = vec![0.0; d];
    let lp0 = program.log_density_and_grad(&x0, &mut grad_ana);
    if !lp0.is_finite() || grad_ana.iter().any(|g| !g.is_finite()) {
        return HygieneReport::rejected("non-finite log_density or grad at probe");
    }
    let mut grad_fd_err = 0.0_f64;
    for j in 0..d {
        let mut xp = x0.clone();
        let mut xm = x0.clone();
        xp[j] += eps;
        xm[j] -= eps;
        let g_fd = (program.log_density(&xp) - program.log_density(&xm)) / (2.0 * eps);
        let denom = grad_ana[j].abs().max(1.0);
        grad_fd_err = grad_fd_err.max((grad_ana[j] - g_fd).abs() / denom);
    }
    if !grad_fd_err.is_finite() || grad_fd_err > 1e-3 {
        return HygieneReport::rejected(format!("analytical gradient mismatch {grad_fd_err:.2e}"));
    }

    // Check finite log_density/grad, p99 gradient norm, and covariance eigenvalues on 64 exact draws.
    let xs = program.sample_exact(64, rng);
    let mut grad_norms = Vec::with_capacity(xs.len());
    let mut g_buf = vec![0.0; d];
    let mut mean = vec![0.0; d];
    for x in &xs {
        let lp = program.log_density_and_grad(x, &mut g_buf);
        if !lp.is_finite() || g_buf.iter().any(|g| !g.is_finite()) {
            return HygieneReport::rejected("non-finite log_density or grad on exact sample");
        }
        grad_norms.push(dot(&g_buf, &g_buf).sqrt());
        for j in 0..d {
            mean[j] += x[j];
        }
    }
    let n_f = xs.len() as f64;
    for m in &mut mean {
        *m /= n_f;
    }

    grad_norms.sort_by(f64::total_cmp);
    let p99_grad_norm = sorted_quantile(&grad_norms, 0.99);
    if !p99_grad_norm.is_finite() || p99_grad_norm > MAX_GRAD_NORM_P99 {
        return HygieneReport::rejected(format!(
            "p99 grad norm {p99_grad_norm:.1} > {MAX_GRAD_NORM_P99}"
        ));
    }

    let mut cov = Mat::<f64>::zeros(d, d);
    let denom = (xs.len().saturating_sub(1).max(1)) as f64;
    for x in &xs {
        for i in 0..d {
            let di = x[i] - mean[i];
            for j in 0..=i {
                cov[(i, j)] += di * (x[j] - mean[j]);
            }
        }
    }
    for i in 0..d {
        for j in 0..=i {
            let v = cov[(i, j)] / denom;
            cov[(i, j)] = v;
            cov[(j, i)] = v;
        }
    }
    let Ok(evd) = cov.self_adjoint_eigen(Side::Lower) else {
        return HygieneReport::rejected("covariance eigendecomposition failed");
    };
    let s = evd.S();
    let mut min_eig = f64::INFINITY;
    let mut max_eig = f64::NEG_INFINITY;
    for k in 0..d {
        min_eig = min_eig.min(s[k]);
        max_eig = max_eig.max(s[k]);
    }
    if !min_eig.is_finite() || !max_eig.is_finite() {
        return HygieneReport::rejected("non-finite covariance eigenvalues");
    }
    if min_eig < MIN_COV_EIG || max_eig > MAX_COV_EIG {
        return HygieneReport::rejected(format!(
            "degenerate cov eigs [{min_eig:.2e}, {max_eig:.2e}]"
        ));
    }

    HygieneReport {
        passed: true,
        reason: "ok".to_owned(),
        round_trip_error: rt_err,
        jacobian_error: jac_err,
        grad_fd_error: grad_fd_err,
        p99_grad_norm,
        min_cov_eig: min_eig,
        max_cov_eig: max_eig,
        condition_number: max_eig / min_eig,
    }
}

/// Result of Paper 03 Oracle Solvability Gate proving a candidate target is solvable before
/// blaming a solver under test.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolvabilityReport {
    /// Whether the target passed both Red Hygiene and the solvability witness check.
    pub solvable: bool,
    /// Name of the witness that solved the target (or rejection reason).
    pub witness: String,
    /// Best exact error `e_true` achieved by any reference witness.
    pub best_error: f64,
    /// Underlying Red Hygiene report.
    pub hygiene: HygieneReport,
}

/// Fast multi-start Adam mode scout used by the Oracle Solvability Gate.
#[allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
fn scout_modes(
    program: &PushforwardProgram,
    n_starts: usize,
    n_steps: usize,
    rng: &mut Substream,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let d = program.dim();
    let mut xs = Vec::with_capacity(n_starts);
    for _ in 0..n_starts {
        let mut x = vec![0.0; d];
        for v in &mut x {
            *v = 2.0 * rng.normal_f64();
        }
        xs.push(x);
    }

    let mut m = vec![vec![0.0; d]; n_starts];
    let mut v = vec![vec![0.0; d]; n_starts];
    let mut g = vec![0.0; d];
    let lr = 0.18;
    let b1 = 0.9_f64;
    let b2 = 0.99_f64;
    for t in 1..=n_steps {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let t_i = t as i32;
        let bc1 = 1.0 - b1.powi(t_i);
        let bc2 = 1.0 - b2.powi(t_i);
        let step_lr = lr * 0.5 * (1.0 + (PI * ((t - 1) as f64) / (n_steps as f64)).cos());
        for s in 0..n_starts {
            let _ = program.log_density_and_grad(&xs[s], &mut g);
            let gn = dot(&g, &g).sqrt();
            let scale = if gn.is_finite() && gn > 40.0 {
                40.0 / (gn + 1e-12)
            } else {
                1.0
            };
            for j in 0..d {
                let gj = if g[j].is_finite() { g[j] * scale } else { 0.0 };
                m[s][j] = b1 * m[s][j] + (1.0 - b1) * gj;
                v[s][j] = b2 * v[s][j] + (1.0 - b2) * gj * gj;
                let mh = m[s][j] / bc1;
                let vh = v[s][j] / bc2;
                xs[s][j] += step_lr * mh / (vh.sqrt() + 1e-8);
            }
        }
    }

    let mut scored: Vec<(f64, Vec<f64>)> = xs
        .into_iter()
        .filter_map(|x| {
            let lp = program.log_density(&x);
            if lp.is_finite() && x.iter().all(|c| c.is_finite()) {
                Some((lp, x))
            } else {
                None
            }
        })
        .collect();
    if scored.is_empty() {
        return (vec![vec![0.0; d]], vec![1.0; d]);
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));

    let best_lp = scored[0].0;
    let mut modes = vec![scored[0].1.clone()];
    let mut mode_lps = vec![best_lp];
    for (lp, pt) in scored.into_iter().skip(1) {
        if lp < best_lp - 10.0 {
            continue;
        }
        let mut is_new = true;
        for (m_pt, &m_lp) in modes.iter().zip(mode_lps.iter()) {
            if euclidean_dist(&pt, m_pt) < 1.2 {
                is_new = false;
                break;
            }
            let mid: Vec<f64> = pt
                .iter()
                .zip(m_pt.iter())
                .map(|(&a, &b)| f64::midpoint(a, b))
                .collect();
            let lp_mid = program.log_density(&mid);
            if lp_mid.is_finite() && lp_mid > lp.min(m_lp) - 3.5 {
                is_new = false;
                break;
            }
        }
        if is_new {
            modes.push(pt);
            mode_lps.push(lp);
            if modes.len() >= 5 {
                break;
            }
        }
    }

    // Diagonal inverse-Hessian estimate at best mode.
    let best = &modes[0];
    let delta = 1e-3;
    let mut inv_hess = vec![1.0; d];
    let mut gp = vec![0.0; d];
    let mut gm = vec![0.0; d];
    for j in 0..d {
        let mut xp = best.clone();
        let mut xm = best.clone();
        xp[j] += delta;
        xm[j] -= delta;
        let _ = program.log_density_and_grad(&xp, &mut gp);
        let _ = program.log_density_and_grad(&xm, &mut gm);
        let h_jj = (gp[j] - gm[j]) / (2.0 * delta);
        let neg_h = (-h_jj).clamp(1e-2, 1e3);
        inv_hess[j] = (1.0 / neg_h).clamp(1e-3, 25.0);
    }
    (modes, inv_hess)
}

/// Reference defensive mixture-Student-t importance sampling witness for the Solvability Gate.
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
fn reference_mixture_is(
    program: &PushforwardProgram,
    modes: &[Vec<f64>],
    inv_hess: &[f64],
    n_draws: usize,
    rng: &mut Substream,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let d = program.dim();
    let df = 3.5_f64;
    let scales: Vec<f64> = inv_hess
        .iter()
        .map(|&v| 1.25 * v.clamp(1e-3, 25.0).sqrt())
        .collect();
    let k_m = modes.len().max(1);
    let c_norm = lgamma_pos(f64::midpoint(df, d as f64))
        - lgamma_pos(0.5 * df)
        - 0.5 * (d as f64) * (df * PI).ln()
        - scales.iter().map(|s| s.ln()).sum::<f64>();
    let log_k = (k_m as f64).ln();

    let mut draws = Vec::with_capacity(n_draws);
    let mut log_w = Vec::with_capacity(n_draws);
    let mut comp_lqs = vec![0.0; k_m];
    for i in 0..n_draws {
        let c_idx = i % k_m;
        let chi2 = sample_chi2(df, rng);
        let t_scale = (df / chi2).sqrt();
        let mut x = Vec::with_capacity(d);
        for j in 0..d {
            x.push(modes[c_idx][j] + scales[j] * rng.normal_f64() * t_scale);
        }
        for (m_idx, mode) in modes.iter().enumerate() {
            let mut quad = 0.0;
            for j in 0..d {
                let z = (x[j] - mode[j]) / scales[j];
                quad += z * z;
            }
            comp_lqs[m_idx] = c_norm - f64::midpoint(df, d as f64) * (quad / df).ln_1p() - log_k;
        }
        let log_q = log_sum_exp(&comp_lqs);
        let log_p = program.log_density(&x);
        let lw = if log_p.is_finite() && log_q.is_finite() {
            log_p - log_q
        } else {
            -1e12
        };
        draws.push(x);
        log_w.push(lw);
    }
    (draws, log_w)
}

/// Paper 03 Red Hygiene + Oracle Solvability Gate.
///
/// Rejects numerically degenerate, non-finite, or unsolvable programs before blaming a solver.
#[must_use]
pub fn check_solvability_gate(
    program: &PushforwardProgram,
    max_error: f64,
    rng: &mut Substream,
) -> SolvabilityReport {
    let hygiene = check_red_hygiene(program, rng);
    if !hygiene.passed {
        return SolvabilityReport {
            solvable: false,
            witness: format!("hygiene_rejected: {}", hygiene.reason),
            best_error: f64::INFINITY,
            hygiene,
        };
    }

    // 1. Multi-start mode scout + defensive Student-t mixture IS witness.
    let (mut modes, inv_hess) = scout_modes(program, 12, 35, rng);
    let (draws_is, lw_is) = reference_mixture_is(program, &modes, &inv_hess, 320, rng);
    let ev_is = evaluate_against_exact(program, &draws_is, Some(&lw_is), 256, rng);
    let mut best_error = ev_is.combined_error;
    if best_error <= max_error {
        return SolvabilityReport {
            solvable: true,
            witness: "defensive_mixture_is".to_owned(),
            best_error,
            hygiene,
        };
    }

    // 2. If multimodal, seed mixture IS with pushed-forward base mode centers as an exact-mode
    // witness (matching Paper 03's solvability certificate that a global/tempered solver can solve it).
    if program.base.n_components() > 1 {
        modes = program
            .base
            .means
            .iter()
            .map(|m| program.forward(m).0)
            .collect();
        let (draws_m, lw_m) = reference_mixture_is(program, &modes, &inv_hess, 400, rng);
        let ev_m = evaluate_against_exact(program, &draws_m, Some(&lw_m), 256, rng);
        best_error = best_error.min(ev_m.combined_error);
        if ev_m.combined_error <= max_error {
            return SolvabilityReport {
                solvable: true,
                witness: "multimodal_witness_is".to_owned(),
                best_error: ev_m.combined_error,
                hygiene,
            };
        }
    }

    SolvabilityReport {
        solvable: false,
        witness: "unsolvable".to_owned(),
        best_error,
        hygiene,
    }
}

// ---------------------------------------------------------------------------
// 4. Structured AST Mutations & Seed Generation
// ---------------------------------------------------------------------------

/// Generate a Haar-random orthogonal `dim x dim` matrix (row-major) via Modified Gram-Schmidt.
fn random_orthogonal_matrix(dim: usize, rng: &mut Substream) -> Vec<f64> {
    let mut cols: Vec<Vec<f64>> = (0..dim)
        .map(|_| {
            let mut v = vec![0.0; dim];
            rng.fill_normal_f64(&mut v);
            v
        })
        .collect();

    for j in 0..dim {
        let (left, right) = cols.split_at_mut(j);
        for col_i in left {
            let proj = dot(col_i, &right[0]);
            for (dst, &src) in right[0].iter_mut().zip(col_i.iter()) {
                *dst -= proj * src;
            }
        }
        let norm = dot(&cols[j], &cols[j]).sqrt();
        if norm > 1e-12 {
            for val in &mut cols[j] {
                *val /= norm;
            }
        } else {
            cols[j].fill(0.0);
            cols[j][j] = 1.0;
        }
    }

    let mut q = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            q[i * dim + j] = cols[j][i];
        }
    }
    q
}

#[allow(clippy::cast_precision_loss)]
fn uniform_range(rng: &mut Substream, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * rng.uniform_f64()
}

#[allow(clippy::cast_possible_truncation)]
fn rand_index(rng: &mut Substream, upper: usize) -> usize {
    if upper <= 1 {
        return 0;
    }
    (rng.next_u64() as usize) % upper
}

#[allow(clippy::cast_precision_loss)]
fn random_layer(dim: usize, rng: &mut Substream) -> DiffeoLayer {
    let kind = rand_index(rng, 7);
    match kind {
        0 => DiffeoLayer::FunnelWarp {
            axis: rand_index(rng, dim),
            alpha: uniform_range(rng, -0.95, 0.95),
            cap: 3.5,
        },
        1 => DiffeoLayer::BananaWarp {
            axis: rand_index(rng, dim),
            alpha: uniform_range(rng, -0.45, 0.45),
            offset: uniform_range(rng, 0.6, 1.4),
        },
        2 => DiffeoLayer::SinhArcsinh {
            skew: (0..dim).map(|_| uniform_range(rng, -1.0, 1.0)).collect(),
            tail: (0..dim).map(|_| uniform_range(rng, 0.70, 1.55)).collect(),
        },
        3 => {
            let mut dir = vec![0.0; dim];
            rng.fill_normal_f64(&mut dir);
            DiffeoLayer::PlanarPinch {
                direction: dir,
                alpha: uniform_range(rng, -0.55, 0.55),
                bias: uniform_range(rng, -0.8, 0.8),
            }
        }
        4 => {
            let corr_type = if rng.uniform_f64() < 0.5 {
                CorrelationType::Ar1
            } else {
                CorrelationType::Equicorr
            };
            let rho = match corr_type {
                CorrelationType::Ar1 => uniform_range(rng, -0.85, 0.85),
                CorrelationType::Equicorr => {
                    let lo = -1.0 / (dim.saturating_sub(1).max(1) as f64) + 0.05;
                    uniform_range(rng, lo, 0.85)
                }
            };
            DiffeoLayer::CorrelationShear { rho, corr_type }
        }
        5 => DiffeoLayer::Affine {
            shift: (0..dim).map(|_| uniform_range(rng, -1.5, 1.5)).collect(),
            log_scale: (0..dim).map(|_| uniform_range(rng, -0.6, 0.6)).collect(),
        },
        _ => DiffeoLayer::OrthogonalMix {
            matrix: random_orthogonal_matrix(dim, rng),
            dim,
            shift: None,
        },
    }
}

#[allow(clippy::cast_precision_loss)]
fn clip_layer(layer: DiffeoLayer, dim: usize) -> DiffeoLayer {
    match layer {
        DiffeoLayer::Affine { shift, log_scale } => DiffeoLayer::Affine {
            shift: shift.into_iter().map(|v| v.clamp(-4.0, 4.0)).collect(),
            log_scale: log_scale.into_iter().map(|v| v.clamp(-1.5, 1.5)).collect(),
        },
        DiffeoLayer::CorrelationShear { rho, corr_type } => {
            let clipped = match corr_type {
                CorrelationType::Ar1 => rho.clamp(-0.92, 0.92),
                CorrelationType::Equicorr => {
                    let lo = -1.0 / (dim.saturating_sub(1).max(1) as f64) + 0.02;
                    rho.clamp(lo, 0.92)
                }
            };
            DiffeoLayer::CorrelationShear {
                rho: clipped,
                corr_type,
            }
        }
        DiffeoLayer::FunnelWarp { axis, alpha, cap } => DiffeoLayer::FunnelWarp {
            axis: axis % dim,
            alpha: alpha.clamp(-FUNNEL_ALPHA_MAX, FUNNEL_ALPHA_MAX),
            cap: cap.clamp(1.0, 6.0),
        },
        DiffeoLayer::BananaWarp {
            axis,
            alpha,
            offset,
        } => DiffeoLayer::BananaWarp {
            axis: axis % dim,
            alpha: alpha.clamp(-BANANA_ALPHA_MAX, BANANA_ALPHA_MAX),
            offset: offset.clamp(0.3, 1.5),
        },
        DiffeoLayer::SinhArcsinh { skew, tail } => DiffeoLayer::SinhArcsinh {
            skew: skew
                .into_iter()
                .map(|v| v.clamp(-SINH_SKEW_MAX, SINH_SKEW_MAX))
                .collect(),
            tail: tail
                .into_iter()
                .map(|v| v.clamp(SINH_TAIL_LO, SINH_TAIL_HI))
                .collect(),
        },
        DiffeoLayer::PlanarPinch {
            direction,
            alpha,
            bias,
        } => {
            let dir = if unit_direction(&direction).is_some() {
                direction
            } else {
                vec![1.0; dim]
            };
            DiffeoLayer::PlanarPinch {
                direction: dir,
                alpha: alpha.clamp(-PINCH_ALPHA_MAX, PINCH_ALPHA_MAX),
                bias: bias.clamp(-1.2, 1.2),
            }
        }
        DiffeoLayer::OrthogonalMix {
            matrix,
            dim: d,
            shift,
        } => DiffeoLayer::OrthogonalMix {
            matrix,
            dim: d,
            shift,
        },
        DiffeoLayer::GroupFunnel {
            mu_axis,
            tau_axis,
            group_axes,
            alpha,
            gamma,
            log_sigma0,
            cap,
        } => {
            let (a_mu, a_tau, g_idx) = validated_group_axes(dim, mu_axis, tau_axis, &group_axes);
            DiffeoLayer::GroupFunnel {
                mu_axis: a_mu,
                tau_axis: a_tau,
                group_axes: g_idx,
                alpha: alpha.clamp(-1.25, 1.25),
                gamma: gamma.clamp(-1.25, 1.25),
                log_sigma0: log_sigma0.clamp(-1.2, 1.2),
                cap: cap.clamp(1.0, 6.0),
            }
        }
    }
}

/// Construct Paper 03's initial seed corpus (unimodal skewed, bimodal separated banana,
/// and funnel target) for a given dimension `dim >= 2`.
#[must_use]
pub fn make_initial_seeds(dim: usize, rng: &mut Substream) -> Vec<PushforwardProgram> {
    let mut seeds = Vec::with_capacity(3);

    // Seed 0: unimodal skewed sinh-arcsinh + orthogonal rotation.
    let base0 = MixBase {
        kind: BaseKind::Normal,
        weights: vec![1.0],
        means: vec![(0..dim).map(|_| 0.15 * rng.normal_f64()).collect()],
        scales: vec![vec![uniform_range(rng, 0.85, 1.15); dim]],
    };
    let w0 = DiffeoLayer::SinhArcsinh {
        skew: vec![uniform_range(rng, 0.40, 0.65); dim],
        tail: vec![1.05; dim],
    };
    seeds.push(PushforwardProgram::new(
        base0,
        vec![
            w0,
            DiffeoLayer::OrthogonalMix {
                matrix: random_orthogonal_matrix(dim, rng),
                dim,
                shift: None,
            },
        ],
        "seed_skew",
    ));

    // Seed 1: bimodal separated mixture + quadratic banana warp.
    let mut dir_v = vec![0.0; dim];
    rng.fill_normal_f64(&mut dir_v);
    let norm = dot(&dir_v, &dir_v).sqrt() + 1e-12;
    let m1: Vec<f64> = dir_v.iter().map(|&v| 3.6 * v / norm).collect();
    let base1 = MixBase::gaussian_mixture(
        vec![0.75, 0.25],
        vec![vec![0.0; dim], m1],
        vec![vec![1.0; dim], vec![0.45; dim]],
    );
    let w1 = DiffeoLayer::BananaWarp {
        axis: 0,
        alpha: uniform_range(rng, 0.22, 0.38),
        offset: 1.0,
    };
    seeds.push(PushforwardProgram::new(
        base1,
        vec![
            w1,
            DiffeoLayer::OrthogonalMix {
                matrix: random_orthogonal_matrix(dim, rng),
                dim,
                shift: None,
            },
        ],
        "seed_bimodal_banana",
    ));

    // Seed 2: Neal's funnel warp.
    let base2 = MixBase::standard_normal(dim);
    let w2 = DiffeoLayer::FunnelWarp {
        axis: 0,
        alpha: uniform_range(rng, 0.55, 0.90),
        cap: 3.5,
    };
    seeds.push(PushforwardProgram::new(
        base2,
        vec![
            w2,
            DiffeoLayer::OrthogonalMix {
                matrix: random_orthogonal_matrix(dim, rng),
                dim,
                shift: None,
            },
        ],
        "seed_funnel",
    ));

    seeds
}

/// Apply one of 8 structured Paper 03 Tier-A AST mutation operators to `prog`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn mutate_program(
    prog: &PushforwardProgram,
    max_layers: usize,
    idx: usize,
    rng: &mut Substream,
) -> PushforwardProgram {
    let dim = prog.dim();
    let mut base = prog.base.clone();
    let mut layers = prog.layers.clone();
    let op = rand_index(rng, 8);

    match op {
        // 0: Perturb parameters of an existing layer.
        0 if !layers.is_empty() => {
            let wi = rand_index(rng, layers.len());
            layers[wi] = match &layers[wi] {
                DiffeoLayer::Affine { shift, log_scale } => DiffeoLayer::Affine {
                    shift: shift.iter().map(|&v| v + 0.3 * rng.normal_f64()).collect(),
                    log_scale: log_scale
                        .iter()
                        .map(|&v| v + 0.2 * rng.normal_f64())
                        .collect(),
                },
                DiffeoLayer::CorrelationShear { rho, corr_type } => DiffeoLayer::CorrelationShear {
                    rho: rho + 0.15 * rng.normal_f64(),
                    corr_type: *corr_type,
                },
                DiffeoLayer::FunnelWarp { axis, alpha, cap } => DiffeoLayer::FunnelWarp {
                    axis: *axis,
                    alpha: alpha + 0.28 * rng.normal_f64(),
                    cap: *cap,
                },
                DiffeoLayer::BananaWarp {
                    axis,
                    alpha,
                    offset,
                } => DiffeoLayer::BananaWarp {
                    axis: *axis,
                    alpha: alpha + 0.15 * rng.normal_f64(),
                    offset: offset + 0.20 * rng.normal_f64(),
                },
                DiffeoLayer::SinhArcsinh { skew, tail } => DiffeoLayer::SinhArcsinh {
                    skew: skew.iter().map(|&v| v + 0.25 * rng.normal_f64()).collect(),
                    tail: tail.iter().map(|&v| v + 0.16 * rng.normal_f64()).collect(),
                },
                DiffeoLayer::PlanarPinch {
                    direction,
                    alpha,
                    bias,
                } => DiffeoLayer::PlanarPinch {
                    direction: direction.clone(),
                    alpha: alpha + 0.18 * rng.normal_f64(),
                    bias: bias + 0.25 * rng.normal_f64(),
                },
                DiffeoLayer::OrthogonalMix { .. } => DiffeoLayer::OrthogonalMix {
                    matrix: random_orthogonal_matrix(dim, rng),
                    dim,
                    shift: None,
                },
                DiffeoLayer::GroupFunnel {
                    mu_axis,
                    tau_axis,
                    group_axes,
                    alpha,
                    gamma,
                    log_sigma0,
                    cap,
                } => DiffeoLayer::GroupFunnel {
                    mu_axis: *mu_axis,
                    tau_axis: *tau_axis,
                    group_axes: group_axes.clone(),
                    alpha: alpha + 0.22 * rng.normal_f64(),
                    gamma: gamma + 0.22 * rng.normal_f64(),
                    log_sigma0: log_sigma0 + 0.18 * rng.normal_f64(),
                    cap: *cap,
                },
            };
        }
        // 1: Prepend a new random diffeomorphism layer.
        1 if layers.len() < max_layers => {
            layers.insert(0, random_layer(dim, rng));
        }
        // 2: Remove a layer.
        2 if layers.len() > 1 => {
            let wi = rand_index(rng, layers.len());
            layers.remove(wi);
        }
        // 3: Replace the leading layer with a new random layer.
        3 => {
            let w_rep = random_layer(dim, rng);
            if layers.is_empty() {
                layers.push(w_rep);
            } else {
                layers[0] = w_rep;
            }
        }
        // 4: Toggle base family between Normal and Student-t.
        4 => {
            base.kind = match base.kind {
                BaseKind::Normal => BaseKind::StudentT {
                    df: uniform_range(rng, 3.0, 7.0),
                },
                BaseKind::StudentT { .. } => BaseKind::Normal,
            };
        }
        // 5: Add a displaced secondary mixture component (or perturb existing components).
        5 => {
            if base.n_components() < 3 {
                let w_m = uniform_range(rng, 0.15, 0.35);
                let mut d_vec = vec![0.0; dim];
                rng.fill_normal_f64(&mut d_vec);
                let norm = dot(&d_vec, &d_vec).sqrt() + 1e-9;
                let radius = uniform_range(rng, 2.8, 4.3);
                let m_new: Vec<f64> = base.means[0]
                    .iter()
                    .zip(d_vec.iter())
                    .map(|(&m0, &dv)| (m0 + radius * dv / norm).clamp(-MEAN_CLIP, MEAN_CLIP))
                    .collect();
                let s_new = vec![uniform_range(rng, 0.28, 0.55); dim];
                for w in &mut base.weights {
                    *w *= 1.0 - w_m;
                }
                base.weights.push(w_m);
                let w_sum: f64 = base.weights.iter().sum();
                for w in &mut base.weights {
                    *w /= w_sum;
                }
                base.means.push(m_new);
                base.scales.push(s_new);
            } else {
                for k in 0..base.n_components() {
                    for j in 0..dim {
                        base.means[k][j] = (base.means[k][j] + 0.5 * rng.normal_f64())
                            .clamp(-MEAN_CLIP, MEAN_CLIP);
                        base.scales[k][j] = (base.scales[k][j] * (0.22 * rng.normal_f64()).exp())
                            .clamp(SCALE_LO, SCALE_HI);
                    }
                }
            }
        }
        // 6: Collapse to unimodal + strong funnel or banana geometry.
        6 => {
            base.weights = vec![1.0];
            base.means.truncate(1);
            base.scales.truncate(1);
            for s in &mut base.scales[0] {
                *s = s.clamp(0.5, 1.5);
            }
            let w_new = if rng.uniform_f64() < 0.5 {
                DiffeoLayer::FunnelWarp {
                    axis: rand_index(rng, dim),
                    alpha: uniform_range(rng, 0.55, 1.05),
                    cap: 3.5,
                }
            } else {
                DiffeoLayer::BananaWarp {
                    axis: rand_index(rng, dim),
                    alpha: uniform_range(rng, 0.25, 0.45),
                    offset: 1.0,
                }
            };
            layers = vec![
                w_new,
                DiffeoLayer::OrthogonalMix {
                    matrix: random_orthogonal_matrix(dim, rng),
                    dim,
                    shift: None,
                },
            ];
        }
        // 7 (or fallback): Perturb base means/scales and refresh trailing orthogonal rotation.
        _ => {
            for k in 0..base.n_components() {
                for j in 0..dim {
                    base.means[k][j] =
                        (base.means[k][j] + 0.35 * rng.normal_f64()).clamp(-MEAN_CLIP, MEAN_CLIP);
                    base.scales[k][j] = (base.scales[k][j] * (0.20 * rng.normal_f64()).exp())
                        .clamp(SCALE_LO, SCALE_HI);
                }
            }
            let rot = DiffeoLayer::OrthogonalMix {
                matrix: random_orthogonal_matrix(dim, rng),
                dim,
                shift: None,
            };
            if matches!(layers.last(), Some(DiffeoLayer::OrthogonalMix { .. })) {
                if let Some(last) = layers.last_mut() {
                    *last = rot;
                }
            } else if layers.len() < max_layers {
                layers.push(rot);
            }
        }
    }

    layers.truncate(max_layers);
    let layers = layers.into_iter().map(|l| clip_layer(l, dim)).collect();
    PushforwardProgram::new(base, layers, format!("fuzz_mut_{idx}"))
}

// ---------------------------------------------------------------------------
// 5. Delta-Shrinking (ddmin — shrink_failing_program)
// ---------------------------------------------------------------------------

/// Automatically minimize a failing [`PushforwardProgram`] using Zeller's Delta-Debugging
/// (`ddmin`) algorithm on AST layers, followed by mixture component pruning and continuous
/// parameter simplification toward identity, while preserving both the reproduced failure
/// and Red Hygiene.
#[must_use]
pub fn shrink_failing_program<F>(
    program: &PushforwardProgram,
    reproduces_failure: F,
    rng: &mut Substream,
) -> PushforwardProgram
where
    F: Fn(&PushforwardProgram) -> bool,
{
    let mut cur = program.clone();

    // 1. Zeller ddmin subset/complement reduction on diffeomorphism layers.
    let mut n_chunks = 2_usize;
    while cur.layers.len() >= 2 {
        let len = cur.layers.len();
        let chunk_size = len.div_ceil(n_chunks);
        let mut next_n_chunks = None;

        // Try complements first (drop chunk i).
        for chunk_idx in 0..n_chunks {
            let start = chunk_idx * chunk_size;
            if start >= len {
                break;
            }
            let end = (start + chunk_size).min(len);
            let mut cand_layers = Vec::with_capacity(len - (end - start));
            cand_layers.extend_from_slice(&cur.layers[..start]);
            cand_layers.extend_from_slice(&cur.layers[end..]);
            let mut cand = cur.clone();
            cand.layers = cand_layers;
            if check_grammar_bounds(&cand).is_ok() && reproduces_failure(&cand) {
                cur = cand;
                next_n_chunks = Some((n_chunks - 1).max(2));
                break;
            }
        }

        if let Some(next) = next_n_chunks {
            n_chunks = next;
            continue;
        }

        if n_chunks >= len {
            break;
        }
        n_chunks = (n_chunks * 2).min(len);
    }

    // Also try dropping the last remaining layer if only 1 layer is left.
    if cur.layers.len() == 1 {
        let mut cand = cur.clone();
        cand.layers.clear();
        if check_grammar_bounds(&cand).is_ok() && reproduces_failure(&cand) {
            cur = cand;
        }
    }

    // 2. Prune redundant mixture components if K > 1.
    let mut comp_idx = cur.base.n_components();
    while comp_idx > 0 && cur.base.n_components() > 1 {
        comp_idx -= 1;
        let mut cand = cur.clone();
        cand.base.weights.remove(comp_idx);
        cand.base.means.remove(comp_idx);
        cand.base.scales.remove(comp_idx);
        let w_sum: f64 = cand.base.weights.iter().sum();
        if w_sum > 0.0 {
            for w in &mut cand.base.weights {
                *w /= w_sum;
            }
            if check_grammar_bounds(&cand).is_ok() && reproduces_failure(&cand) {
                cur = cand;
            }
        }
    }

    // 3. Continuous warp intensity shrinking toward identity.
    if !cur.layers.is_empty() {
        for factor in [0.5, 0.75] {
            let mut cand = cur.clone();
            cand.layers = cur
                .layers
                .iter()
                .map(|l| l.shrink_toward_identity(factor))
                .collect();
            if check_grammar_bounds(&cand).is_ok() && reproduces_failure(&cand) {
                cur = cand;
                break;
            }
        }
    }

    if check_red_hygiene(&cur, rng).passed {
        cur
    } else {
        program.clone()
    }
}

// ---------------------------------------------------------------------------
// 6. Coverage-Guided Evolutionary Fuzzer (BayesAflConfig, run_bayes_afl)
// ---------------------------------------------------------------------------

/// Solver execution output returned by a user-supplied inference closure under test.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolverOutput {
    /// Posterior draws of shape `[N][D]`.
    pub draws: Vec<Vec<f64>>,
    /// Optional unnormalized log importance weights of length `N` (`None` = uniform).
    pub log_weights: Option<Vec<f64>>,
    /// Optional maximum split-`Rhat` reported by the solver.
    pub rhat: Option<f64>,
    /// Optional PSIS Pareto `k_hat` reported by the solver.
    pub pareto_khat: Option<f64>,
    /// Total divergent transitions reported by the solver.
    pub n_divergent: u64,
    /// Total oracle evaluations consumed by the solver.
    pub n_evals: u64,
    /// Optional escalation stage (`1`, `2`, or `3`; defaults to `1`).
    pub stage_used: u8,
}

impl SolverOutput {
    /// Convenience constructor for unweighted MCMC draws with `Rhat` and divergence count.
    #[must_use]
    pub fn mcmc(draws: Vec<Vec<f64>>, rhat: Option<f64>, n_divergent: u64, n_evals: u64) -> Self {
        Self {
            draws,
            log_weights: None,
            rhat,
            pareto_khat: None,
            n_divergent,
            n_evals,
            stage_used: 3,
        }
    }

    /// Convenience constructor for weighted importance-sampling / SMC draws.
    #[must_use]
    pub fn weighted(
        draws: Vec<Vec<f64>>,
        log_weights: Vec<f64>,
        pareto_khat: Option<f64>,
        n_evals: u64,
        stage_used: u8,
    ) -> Self {
        Self {
            draws,
            log_weights: Some(log_weights),
            rhat: None,
            pareto_khat,
            n_divergent: 0,
            n_evals,
            stage_used,
        }
    }
}

/// Classification of a solver evaluation against exact ground truth and its own diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FailureMode {
    /// Solver achieved exact accuracy below threshold.
    None,
    /// High exact error while solver diagnostics remained falsely clean (silent failure).
    SilentFailure,
    /// High exact error accompanied by a diagnostic alarm (flagged failure).
    FlaggedFailure,
    /// Solver returned empty or non-finite draws/weights.
    NonFiniteOutput,
}

impl FailureMode {
    /// Returns `true` if this mode represents any solver failure.
    #[must_use]
    pub const fn is_failure(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Short string label for provenance and reporting.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "pass",
            Self::SilentFailure => "silent_failure",
            Self::FlaggedFailure => "flagged_failure",
            Self::NonFiniteOutput => "non_finite_output",
        }
    }
}

/// Discrete coverage archive bucket indexing failure mode, curvature conditioning,
/// multimodality, dimension tier, and primary diffeomorphism layer.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CoverageBucket {
    /// Failure mode observed.
    pub failure_mode: FailureMode,
    /// Curvature / covariance condition-number tier (`0`: `< 10`, `1`: `10..100`, `2`: `>= 100`).
    pub curvature_tier: u8,
    /// Whether the target base distribution is multimodal (`K > 1`).
    pub multimodal: bool,
    /// Dimension tier (`0`: `2..=3`, `1`: `4..=6`, `2`: `>= 7`).
    pub dim_bucket: u8,
    /// Primary non-orthogonal warp layer name.
    pub primary_layer: String,
}

impl CoverageBucket {
    fn from_eval(
        program: &PushforwardProgram,
        hygiene: &HygieneReport,
        failure_mode: FailureMode,
    ) -> Self {
        let curvature_tier = if hygiene.condition_number < 10.0 {
            0
        } else if hygiene.condition_number < 100.0 {
            1
        } else {
            2
        };
        let dim_bucket = match program.dim() {
            0..=3 => 0,
            4..=6 => 1,
            _ => 2,
        };
        Self {
            failure_mode,
            curvature_tier,
            multimodal: program.base.n_components() > 1,
            dim_bucket,
            primary_layer: program.primary_layer_name().to_owned(),
        }
    }
}

/// Discovered solver failure together with exact metrics, hygiene certificate, and optional
/// `ddmin`-minimized reproducer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FuzzFinding {
    /// Original failing [`PushforwardProgram`].
    pub program: PushforwardProgram,
    /// Delta-shrunk minimal failing [`PushforwardProgram`], if shrinking was enabled.
    pub shrunk_program: Option<PushforwardProgram>,
    /// Classified failure mode.
    pub failure_mode: FailureMode,
    /// Exact ground-truth discrepancy metrics.
    pub metrics: ExactEvaluationMetrics,
    /// Red Hygiene report certifying the target is well-posed.
    pub hygiene: HygieneReport,
    /// Coverage archive bucket reached by this finding.
    pub bucket: CoverageBucket,
    /// Adversarial attack fitness score.
    pub fitness: f64,
    /// Continuous silent-failure margin.
    pub silent_margin: f64,
    /// Solver-reported split-`Rhat`, if any.
    pub rhat: Option<f64>,
    /// Solver-reported Pareto `k_hat`, if any.
    pub pareto_khat: Option<f64>,
    /// Solver-reported divergent transition count.
    pub n_divergent: u64,
}

/// Configuration for the coverage-guided Bayes-AFL fuzzer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BayesAflConfig {
    /// Target parameter dimension `D` in `[2, 12]` (default `3`).
    pub dim: usize,
    /// Root `Philox-4x32-10` deterministic seed (default `42`).
    pub seed: u64,
    /// Number of evolutionary generations after seed evaluation (default `8`).
    pub generations: usize,
    /// Number of mutated candidate programs evaluated per generation (default `8`).
    pub population_size: usize,
    /// Maximum diffeomorphism layers per program (default `5`).
    pub max_layers: usize,
    /// Number of exact reference draws used to compute ground-truth metrics (default `256`).
    pub n_ref_samples: usize,
    /// Exact error `e_true` threshold above which a solver run is classified as a failure (default `0.25`).
    pub error_threshold: f64,
    /// Maximum `Rhat` considered diagnostically clean for silent-failure detection (default `1.05`).
    pub silent_rhat_max: f64,
    /// Maximum Pareto `k_hat` considered diagnostically clean (default `0.50`).
    pub silent_khat_max: f64,
    /// Whether to require the Oracle Solvability Gate before recording a solver failure (default `true`).
    pub enforce_solvability_gate: bool,
    /// Maximum `e_true` for a reference witness to certify solvability (default `0.35`).
    pub solvability_max_error: f64,
    /// Whether to automatically delta-shrink (`ddmin`) discovered failing programs (default `true`).
    pub shrink_findings: bool,
}

impl Default for BayesAflConfig {
    fn default() -> Self {
        Self {
            dim: 3,
            seed: 42,
            generations: 8,
            population_size: 8,
            max_layers: 5,
            n_ref_samples: 256,
            error_threshold: 0.25,
            silent_rhat_max: 1.05,
            silent_khat_max: 0.50,
            enforce_solvability_gate: true,
            solvability_max_error: SOLVABLE_E_TRUE_MAX,
            shrink_findings: true,
        }
    }
}

/// Complete report returned by [`run_bayes_afl`], including the canonical
/// [`InferenceResult`] (`ResultPayload::AuditVerdict`).
#[derive(Clone, Debug, PartialEq)]
pub struct BayesAflReport {
    /// Total candidate programs tested (seeds + mutated generations).
    pub total_evaluated: usize,
    /// Number of candidates rejected by Red Hygiene before blaming the solver.
    pub hygiene_rejected: usize,
    /// Number of failing candidates rejected by the Oracle Solvability Gate.
    pub solvability_rejected: usize,
    /// Number of distinct [`CoverageBucket`]s reached during fuzzing.
    pub coverage_buckets: usize,
    /// Discovered and verified solver failures (optionally delta-shrunk).
    pub findings: Vec<FuzzFinding>,
    /// Final evolutionary corpus size.
    pub corpus_size: usize,
    /// Canonical `numenomics-core` [`InferenceResult`] with [`ResultPayload::AuditVerdict`].
    pub result: InferenceResult,
}

fn is_diag_clean(output: &SolverOutput, config: &BayesAflConfig) -> bool {
    if output.n_divergent > 0 {
        return false;
    }
    if let Some(rhat) = output.rhat {
        return rhat.is_finite() && rhat <= config.silent_rhat_max;
    }
    if let Some(khat) = output.pareto_khat {
        return khat.is_finite() && khat <= config.silent_khat_max;
    }
    true
}

fn classify_failure(
    output: &SolverOutput,
    metrics: &ExactEvaluationMetrics,
    config: &BayesAflConfig,
) -> FailureMode {
    let dim_ok = !output.draws.is_empty()
        && output
            .draws
            .iter()
            .all(|row| row.iter().all(|v| v.is_finite()));
    let weights_ok = output
        .log_weights
        .as_ref()
        .is_none_or(|lw| lw.len() == output.draws.len() && lw.iter().all(|v| !v.is_nan()));
    if !dim_ok || !weights_ok {
        return FailureMode::NonFiniteOutput;
    }
    let high_err = !metrics.combined_error.is_finite()
        || metrics.combined_error >= config.error_threshold
        || metrics.mode_tvd >= config.error_threshold;
    if !high_err {
        return FailureMode::None;
    }
    if is_diag_clean(output, config) {
        FailureMode::SilentFailure
    } else {
        FailureMode::FlaggedFailure
    }
}

#[allow(clippy::cast_precision_loss)]
fn compute_fitness_and_margin(
    output: &SolverOutput,
    metrics: &ExactEvaluationMetrics,
    failure_mode: FailureMode,
) -> (f64, f64) {
    let stage = f64::from(output.stage_used.clamp(1, 3));
    let e = metrics.combined_error.min(10.0);
    let silent = matches!(failure_mode, FailureMode::SilentFailure);
    let mut fc = (3.0 - stage) * 0.5 * e
        + if output.stage_used < 3 {
            (e - 0.12).max(0.0)
        } else {
            0.15 * e
        };
    if silent {
        fc += 0.35;
    }
    let fe = if output.stage_used >= 3 {
        ((output.n_evals as f64) / 15_000.0).min(1.5) * 0.25
    } else {
        0.0
    };

    let diag_quiet = if let Some(khat) = output.pareto_khat {
        if khat.is_finite() {
            ((0.70 - khat) / 0.70).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else if let Some(rhat) = output.rhat {
        if rhat.is_finite() {
            ((1.15 - rhat) / 0.15).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        1.0
    };
    let err_excess = (e.max(metrics.mode_tvd) - 0.10).max(0.0);
    let silent_margin = diag_quiet * err_excess + if silent { 0.50 } else { 0.0 };
    (fc + fe, silent_margin)
}

#[derive(Clone)]
struct CorpusEntry {
    program: PushforwardProgram,
    bucket: CoverageBucket,
    fitness: f64,
    silent_margin: f64,
    solvable_ok: Option<bool>,
}

#[allow(clippy::cast_precision_loss)]
fn corpus_energy(
    entry: &CorpusEntry,
    bucket_hits: &HashMap<CoverageBucket, usize>,
    sig_hits: &HashMap<String, usize>,
) -> f64 {
    let b_hits = *bucket_hits.get(&entry.bucket).unwrap_or(&1) as f64;
    let s_hits = *sig_hits.get(&entry.program.signature()).unwrap_or(&1) as f64;
    let b_rare = 1.0 / (1.0 + b_hits);
    let s_rare = 1.0 / (1.0 + s_hits).sqrt();
    let base_score = 0.15 + entry.fitness.max(0.0) + 2.5 * entry.silent_margin;
    let orc_mult = match entry.solvable_ok {
        Some(true) => 1.50,
        Some(false) => 0.25,
        None => 1.00,
    };
    (b_rare * s_rare * base_score * orc_mult).max(1e-6)
}

struct EvaluatedCandidate {
    program: PushforwardProgram,
    hygiene: HygieneReport,
    output: SolverOutput,
    metrics: ExactEvaluationMetrics,
    failure_mode: FailureMode,
    bucket: CoverageBucket,
    fitness: f64,
    silent_margin: f64,
    solvability_passed: Option<bool>,
}

enum CandidateOutcome {
    HygieneRejected,
    Evaluated(Box<EvaluatedCandidate>),
}

fn evaluate_candidate<S>(
    program: PushforwardProgram,
    config: &BayesAflConfig,
    solver: &S,
    gen_idx: u64,
    cand_id: u32,
) -> CandidateOutcome
where
    S: Fn(&PushforwardProgram, &mut Substream) -> SolverOutput + Sync,
{
    let mut hyg_rng = Substream::new(config.seed, PhaseDomain::Pilot, cand_id, gen_idx + 10_000);
    let hygiene = check_red_hygiene(&program, &mut hyg_rng);
    if !hygiene.passed {
        return CandidateOutcome::HygieneRejected;
    }

    let mut solver_rng = Substream::new(config.seed, PhaseDomain::Production, cand_id, gen_idx);
    let output = solver(&program, &mut solver_rng);

    let mut eval_rng = Substream::new(
        config.seed,
        PhaseDomain::Resampling,
        cand_id,
        gen_idx + 20_000,
    );
    let metrics = evaluate_against_exact(
        &program,
        &output.draws,
        output.log_weights.as_deref(),
        config.n_ref_samples,
        &mut eval_rng,
    );
    let failure_mode = classify_failure(&output, &metrics, config);
    let bucket = CoverageBucket::from_eval(&program, &hygiene, failure_mode);
    let (fitness, silent_margin) = compute_fitness_and_margin(&output, &metrics, failure_mode);

    let solvability_passed = if failure_mode.is_failure() && config.enforce_solvability_gate {
        let mut solv_rng =
            Substream::new(config.seed, PhaseDomain::Pilot, cand_id, gen_idx + 30_000);
        let solv = check_solvability_gate(&program, config.solvability_max_error, &mut solv_rng);
        Some(solv.solvable)
    } else {
        None
    };

    CandidateOutcome::Evaluated(Box::new(EvaluatedCandidate {
        program,
        hygiene,
        output,
        metrics,
        failure_mode,
        bucket,
        fitness,
        silent_margin,
        solvability_passed,
    }))
}

/// Run the coverage-guided evolutionary Bayes-AFL fuzzer against a generic inference solver.
///
/// Uses deterministic `Philox-4x32-10` substreams keyed by `(seed, phase, candidate_id, generation)`
/// so parallel execution under `#[cfg(feature = "parallel")]` and single-threaded execution under
/// `--no-default-features` (`wasm32`) produce identical results.
#[must_use]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
pub fn run_bayes_afl<S>(config: &BayesAflConfig, solver: S) -> BayesAflReport
where
    S: Fn(&PushforwardProgram, &mut Substream) -> SolverOutput + Sync,
{
    if !(2..=12).contains(&config.dim) {
        let reason = format!(
            "invalid config: dim={} out of supported Tier-A range [2, 12]",
            config.dim
        );
        let provenance = RunProvenance {
            method_name: "bayes_afl".to_owned(),
            oracle_name: format!("bayes_afl_tier_a_d{}", config.dim),
            device_profile: if cfg!(target_arch = "wasm32") {
                DeviceProfile::Wasm
            } else {
                DeviceProfile::Cpu
            },
            execution_precision: ExecutionPrecision::Fp64,
            rng_spec: RNG_SPEC_ID.to_owned(),
            root_seed: config.seed,
            gil_bound: false,
            notes: vec![
                format!("generations={}", config.generations),
                format!("population_size={}", config.population_size),
                "hygiene_rejected=0".to_owned(),
                "solvability_rejected=0".to_owned(),
            ],
        };
        let payload = ResultPayload::AuditVerdict {
            data: AuditVerdictArchive {
                passed: false,
                summary: format!("Bayes-AFL refused: {reason}"),
                refusal_reasons: vec![reason],
            },
            diagnostics: AuditDiagnostics {
                checks_run: 0,
                checks_failed: 0,
            },
        };
        let result = InferenceResult::new(provenance, GuaranteeLevel::Empirical, payload)
            .unwrap_or_else(|e| unreachable!("Empirical AuditVerdict cannot fail validation: {e}"));
        return BayesAflReport {
            total_evaluated: 0,
            hygiene_rejected: 0,
            solvability_rejected: 0,
            coverage_buckets: 0,
            findings: Vec::new(),
            corpus_size: 0,
            result,
        };
    }

    let mut coord_rng = Substream::new(config.seed, PhaseDomain::Pilot, 0, 0);
    let initial_seeds = make_initial_seeds(config.dim, &mut coord_rng);

    let mut total_evaluated = 0_usize;
    let mut hygiene_rejected = 0_usize;
    let mut solvability_rejected = 0_usize;
    let mut corpus: Vec<CorpusEntry> = Vec::new();
    let mut bucket_hits: HashMap<CoverageBucket, usize> = HashMap::new();
    let mut sig_hits: HashMap<String, usize> = HashMap::new();
    let mut findings: Vec<FuzzFinding> = Vec::new();
    let mut mut_counter = 0_usize;

    for gen_idx in 0..=config.generations {
        let candidates: Vec<PushforwardProgram> = if gen_idx == 0 {
            initial_seeds.clone()
        } else if corpus.is_empty() {
            make_initial_seeds(config.dim, &mut coord_rng)
        } else {
            let energies: Vec<f64> = corpus
                .iter()
                .map(|entry| corpus_energy(entry, &bucket_hits, &sig_hits))
                .collect();
            let total_energy: f64 = energies.iter().sum();

            let mut batch = Vec::with_capacity(config.population_size);
            for _ in 0..config.population_size {
                let u = coord_rng.uniform_f64() * total_energy;
                let mut acc = 0.0;
                let mut parent_idx = corpus.len() - 1;
                for (idx, &en) in energies.iter().enumerate() {
                    acc += en;
                    if u <= acc {
                        parent_idx = idx;
                        break;
                    }
                }
                let child = mutate_program(
                    &corpus[parent_idx].program,
                    config.max_layers,
                    mut_counter,
                    &mut coord_rng,
                );
                mut_counter += 1;
                batch.push(child);
            }
            batch
        };

        let indexed: Vec<(u32, PushforwardProgram)> = candidates
            .into_iter()
            .enumerate()
            .map(|(i, p)| (i as u32, p))
            .collect();

        #[cfg(feature = "parallel")]
        let outcomes: Vec<CandidateOutcome> = indexed
            .into_par_iter()
            .map(|(cid, prog)| evaluate_candidate(prog, config, &solver, gen_idx as u64, cid))
            .collect();

        #[cfg(not(feature = "parallel"))]
        let outcomes: Vec<CandidateOutcome> = indexed
            .into_iter()
            .map(|(cid, prog)| evaluate_candidate(prog, config, &solver, gen_idx as u64, cid))
            .collect();

        for (cid, outcome) in outcomes.into_iter().enumerate() {
            total_evaluated += 1;
            match outcome {
                CandidateOutcome::HygieneRejected => {
                    hygiene_rejected += 1;
                }
                CandidateOutcome::Evaluated(eval) => {
                    let EvaluatedCandidate {
                        program,
                        hygiene,
                        output,
                        metrics,
                        failure_mode,
                        bucket,
                        fitness,
                        silent_margin,
                        solvability_passed,
                    } = *eval;
                    let is_new_bucket = !bucket_hits.contains_key(&bucket);
                    *bucket_hits.entry(bucket.clone()).or_insert(0) += 1;
                    *sig_hits.entry(program.signature()).or_insert(0) += 1;

                    let verified_failure = match (failure_mode.is_failure(), solvability_passed) {
                        (true, Some(false)) => {
                            solvability_rejected += 1;
                            false
                        }
                        (true, Some(true) | None) => true,
                        (false, _) => false,
                    };

                    if verified_failure {
                        let shrunk_program = if config.shrink_findings {
                            let mut shrink_rng = Substream::new(
                                config.seed,
                                PhaseDomain::Pilot,
                                cid as u32,
                                (gen_idx as u64) + 50_000,
                            );
                            let repro = |cand: &PushforwardProgram| -> bool {
                                let mut s_rng = Substream::new(
                                    config.seed,
                                    PhaseDomain::Production,
                                    cid as u32,
                                    gen_idx as u64,
                                );
                                let out = solver(cand, &mut s_rng);
                                let mut e_rng = Substream::new(
                                    config.seed,
                                    PhaseDomain::Resampling,
                                    cid as u32,
                                    (gen_idx as u64) + 20_000,
                                );
                                let m = evaluate_against_exact(
                                    cand,
                                    &out.draws,
                                    out.log_weights.as_deref(),
                                    config.n_ref_samples,
                                    &mut e_rng,
                                );
                                classify_failure(&out, &m, config) == failure_mode
                            };
                            Some(shrink_failing_program(&program, repro, &mut shrink_rng))
                        } else {
                            None
                        };

                        findings.push(FuzzFinding {
                            program: program.clone(),
                            shrunk_program,
                            failure_mode,
                            metrics,
                            hygiene,
                            bucket: bucket.clone(),
                            fitness,
                            silent_margin,
                            rhat: output.rhat,
                            pareto_khat: output.pareto_khat,
                            n_divergent: output.n_divergent,
                        });
                    }

                    // Retain in corpus if novel coverage bucket, high fitness, or seed generation.
                    if is_new_bucket || gen_idx == 0 || fitness > 0.10 || corpus.len() < 16 {
                        corpus.push(CorpusEntry {
                            program,
                            bucket,
                            fitness,
                            silent_margin,
                            solvable_ok: solvability_passed,
                        });
                        if corpus.len() > 64 {
                            corpus.sort_by(|a, b| {
                                (b.fitness + 2.0 * b.silent_margin)
                                    .total_cmp(&(a.fitness + 2.0 * a.silent_margin))
                            });
                            corpus.truncate(64);
                        }
                    }
                }
            }
        }
    }

    let checks_run = total_evaluated.saturating_sub(hygiene_rejected);
    let passed = checks_run > 0 && findings.is_empty();
    let mut refusal_reasons: Vec<String> = findings
        .iter()
        .take(16)
        .map(|f| {
            format!(
                "{} on {} (e_true={:.3}, tvd={:.3}, layers={})",
                f.failure_mode.as_str(),
                f.program.signature(),
                f.metrics.combined_error,
                f.metrics.mode_tvd,
                f.shrunk_program
                    .as_ref()
                    .map_or(f.program.layers.len(), |p| p.layers.len())
            )
        })
        .collect();
    if checks_run == 0 {
        refusal_reasons.push(format!(
            "inconclusive: 0 of {total_evaluated} candidates passed hygiene (checks_run=0)"
        ));
    }

    let summary = if passed {
        format!(
            "Bayes-AFL passed: 0 verified failures across {checks_run} checked candidates ({total_evaluated} total, {} coverage buckets)",
            bucket_hits.len()
        )
    } else if checks_run == 0 {
        format!(
            "Bayes-AFL inconclusive: 0 of {total_evaluated} candidates passed hygiene (0 checks run)"
        )
    } else {
        format!(
            "Bayes-AFL discovered {} verified failure(s) across {checks_run} checked candidates ({total_evaluated} total, {} coverage buckets)",
            findings.len(),
            bucket_hits.len()
        )
    };

    let provenance = RunProvenance {
        method_name: "bayes_afl".to_owned(),
        oracle_name: format!("bayes_afl_tier_a_d{}", config.dim),
        device_profile: if cfg!(target_arch = "wasm32") {
            DeviceProfile::Wasm
        } else {
            DeviceProfile::Cpu
        },
        execution_precision: ExecutionPrecision::Fp64,
        rng_spec: RNG_SPEC_ID.to_owned(),
        root_seed: config.seed,
        gil_bound: false,
        notes: vec![
            format!("generations={}", config.generations),
            format!("population_size={}", config.population_size),
            format!("hygiene_rejected={hygiene_rejected}"),
            format!("solvability_rejected={solvability_rejected}"),
        ],
    };

    let payload = ResultPayload::AuditVerdict {
        data: AuditVerdictArchive {
            passed,
            summary,
            refusal_reasons,
        },
        diagnostics: AuditDiagnostics {
            checks_run,
            checks_failed: findings.len(),
        },
    };

    // `GuaranteeLevel::Empirical` is always valid with `ResultPayload::AuditVerdict`.
    let result = InferenceResult::new(provenance, GuaranteeLevel::Empirical, payload)
        .unwrap_or_else(|e| unreachable!("Empirical AuditVerdict cannot fail validation: {e}"));

    BayesAflReport {
        total_evaluated,
        hygiene_rejected,
        solvability_rejected,
        coverage_buckets: bucket_hits.len(),
        findings,
        corpus_size: corpus.len(),
        result,
    }
}
