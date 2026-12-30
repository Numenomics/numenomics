//! Built-in exact-truth golden `SyncOracle` targets for tests and benchmarks.
//!
//! Includes:
//! - [`StandardNormal`] (exact `log_density`, `grad`, `hvp`, `hessian`, `batch`, `jet4`)
//! - [`CorrelatedGaussian`] (exact multivariate normal with arbitrary precision matrix)
//! - [`StudentT`] (e.g. `df = 6.0` for covariance MCSE, `df = 2.5` for heavy-tail quantile checks)
//! - [`Rosenbrock2D`] (classic curved banana target)
//! - [`NealsFunnel`] (hierarchical funnel geometry)

use core::f64::consts::{LN_2, PI};

use crate::oracle::{
    BatchLogDensityEvaluator, CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics,
    DerivativeSource, EvalOutcome, ExactNormalized, ExecutionAffinity, GradEvaluator,
    HasNormalization, HessianEvaluator, HvpEvaluator, Jet4, LocalOracle, NormalizationProvenance,
    OracleDescriptor, OracleError, OracleKind, SyncOracle, TaylorJet4Evaluator,
};
use crate::special::{HALF_LN_2PI, lgamma};

fn check_dim(expected: usize, actual: usize) -> Result<(), OracleError> {
    if expected == actual {
        Ok(())
    } else {
        Err(OracleError::DimensionMismatch { expected, actual })
    }
}

// ============================================================================
// 1. StandardNormal
// ============================================================================

/// Isotropic standard normal target `N(0, I_d)` with exact normalizing constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandardNormal {
    /// Dimension `d`.
    pub dim: usize,
}

impl StandardNormal {
    /// Create a `d`-dimensional standard normal target.
    #[must_use]
    pub const fn new(dim: usize) -> Self {
        Self { dim }
    }
}

/// Evaluator for [`StandardNormal`].
#[derive(Clone, Copy, Debug)]
pub struct StandardNormalEvaluator {
    dim: usize,
}

impl LocalOracle for StandardNormal {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: format!("StandardNormal(d={})", self.dim),
            dim: self.dim,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY
                | CapabilitySet::GRAD
                | CapabilitySet::HVP
                | CapabilitySet::HESSIAN
                | CapabilitySet::BATCH_LOG_DENSITY
                | CapabilitySet::TAYLOR_JET_AFFINE,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: Some(DerivativeSource::Analytical),
            param_names: (0..self.dim).map(|i| format!("x[{i}]")).collect(),
        }
    }
}

impl DensityOracle for StandardNormal {
    type Evaluator<'a> = StandardNormalEvaluator;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(StandardNormalEvaluator { dim: self.dim })
    }
}

impl SyncOracle for StandardNormal {
    type WorkerEvaluator = StandardNormalEvaluator;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(StandardNormalEvaluator { dim: self.dim })
    }
}

impl DensityEvaluator for StandardNormalEvaluator {
    fn dim(&self) -> usize {
        self.dim
    }

    #[allow(clippy::cast_precision_loss)]
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        check_dim(self.dim, theta.len())?;
        let mut sq = 0.0;
        for &x in theta {
            if !x.is_finite() {
                return Err(OracleError::NonFiniteOutput {
                    detail: "non-finite theta in StandardNormal".to_owned(),
                });
            }
            sq += x * x;
        }
        Ok(EvalOutcome::Finite(
            -(self.dim as f64) * HALF_LN_2PI - 0.5 * sq,
        ))
    }
}

impl GradEvaluator for StandardNormalEvaluator {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        check_dim(self.dim, grad_out.len())?;
        let lp = self.log_density(theta)?;
        for (g, &x) in grad_out.iter_mut().zip(theta.iter()) {
            *g = -x;
        }
        Ok(lp)
    }
}

impl HvpEvaluator for StandardNormalEvaluator {
    fn log_density_hvp(
        &mut self,
        theta: &[f64],
        v: &[f64],
        hvp_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        check_dim(self.dim, v.len())?;
        check_dim(self.dim, hvp_out.len())?;
        let lp = self.log_density(theta)?;
        for (out, &vi) in hvp_out.iter_mut().zip(v.iter()) {
            *out = -vi;
        }
        Ok(lp)
    }
}

impl HessianEvaluator for StandardNormalEvaluator {
    fn log_density_hessian(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
        hessian_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        check_dim(self.dim * self.dim, hessian_out.len())?;
        let lp = self.log_density_grad(theta, grad_out)?;
        hessian_out.fill(0.0);
        for i in 0..self.dim {
            hessian_out[i * self.dim + i] = -1.0;
        }
        Ok(lp)
    }
}

impl BatchLogDensityEvaluator for StandardNormalEvaluator {
    fn log_density_batch(
        &mut self,
        states_flat: &[f64],
        n_states: usize,
        lps_out: &mut [EvalOutcome<f64>],
    ) -> Result<(), OracleError> {
        check_dim(n_states * self.dim, states_flat.len())?;
        check_dim(n_states, lps_out.len())?;
        for i in 0..n_states {
            let slice = &states_flat[i * self.dim..(i + 1) * self.dim];
            lps_out[i] = self.log_density(slice)?;
        }
        Ok(())
    }
}

impl TaylorJet4Evaluator for StandardNormalEvaluator {
    fn log_density_jet4_affine(
        &mut self,
        theta: &[f64],
        dir: &[f64],
        out: &mut Jet4,
    ) -> Result<EvalOutcome<()>, OracleError> {
        check_dim(self.dim, theta.len())?;
        check_dim(self.dim, dir.len())?;
        let EvalOutcome::Finite(lp0) = self.log_density(theta)? else {
            return Ok(EvalOutcome::OutsideSupport);
        };
        let mut dot_theta_dir = 0.0;
        let mut norm_dir_sq = 0.0;
        for (&x, &v) in theta.iter().zip(dir.iter()) {
            dot_theta_dir += x * v;
            norm_dir_sq += v * v;
        }
        // f(theta + t*v) = lp0 - (theta . v) * t - 0.5 * (v . v) * t^2
        *out = [lp0, -dot_theta_dir, -0.5 * norm_dir_sq, 0.0, 0.0];
        Ok(EvalOutcome::Finite(()))
    }
}

// ============================================================================
// 2. CorrelatedGaussian
// ============================================================================

/// Multivariate normal `N(mean, Sigma)` parameterized by its precision matrix `P = Sigma^{-1}`.
#[derive(Clone, Debug, PartialEq)]
pub struct CorrelatedGaussian {
    mean: Vec<f64>,
    /// Row-major symmetric positive-definite precision matrix `P` (`d x d`).
    prec: Vec<f64>,
    /// Exact log normalizing constant `-0.5 * d * ln(2*pi) + 0.5 * ln(det(P))`.
    log_norm_const: f64,
}

impl CorrelatedGaussian {
    /// Construct from `mean`, row-major SPD precision matrix `prec`, and `log_det_prec = ln(det(P))`.
    ///
    /// # Errors
    /// Returns [`OracleError::DimensionMismatch`] if `prec.len() != mean.len()^2`.
    #[allow(clippy::cast_precision_loss)]
    pub fn from_precision(
        mean: Vec<f64>,
        prec: Vec<f64>,
        log_det_prec: f64,
    ) -> Result<Self, OracleError> {
        let d = mean.len();
        check_dim(d * d, prec.len())?;
        let log_norm_const = -(d as f64) * HALF_LN_2PI + 0.5 * log_det_prec;
        Ok(Self {
            mean,
            prec,
            log_norm_const,
        })
    }

    /// Construct a 2D correlated Gaussian with unit variances and correlation `rho` in `(-1, 1)`.
    ///
    /// # Errors
    /// Returns [`OracleError::DomainError`] if `|rho| >= 1.0`.
    pub fn bivariate(mean: [f64; 2], rho: f64) -> Result<Self, OracleError> {
        if !rho.is_finite() || rho.abs() >= 1.0 {
            return Err(OracleError::DomainError {
                message: format!("correlation rho must lie in (-1, 1), got {rho}"),
            });
        }
        let det_cov = 1.0 - rho * rho;
        let inv = 1.0 / det_cov;
        let prec = vec![inv, -rho * inv, -rho * inv, inv];
        Self::from_precision(mean.to_vec(), prec, -det_cov.ln())
    }
}

/// Evaluator for [`CorrelatedGaussian`].
#[derive(Clone, Debug)]
pub struct CorrelatedGaussianEvaluator {
    mean: Vec<f64>,
    prec: Vec<f64>,
    log_norm_const: f64,
    diff_scratch: Vec<f64>,
}

impl LocalOracle for CorrelatedGaussian {
    fn descriptor(&self) -> OracleDescriptor {
        let d = self.mean.len();
        OracleDescriptor {
            name: format!("CorrelatedGaussian(d={d})"),
            dim: d,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY
                | CapabilitySet::GRAD
                | CapabilitySet::HVP
                | CapabilitySet::HESSIAN,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: Some(DerivativeSource::Analytical),
            param_names: (0..d).map(|i| format!("x[{i}]")).collect(),
        }
    }
}

impl DensityOracle for CorrelatedGaussian {
    type Evaluator<'a> = CorrelatedGaussianEvaluator;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(CorrelatedGaussianEvaluator {
            mean: self.mean.clone(),
            prec: self.prec.clone(),
            log_norm_const: self.log_norm_const,
            diff_scratch: vec![0.0; self.mean.len()],
        })
    }
}

impl SyncOracle for CorrelatedGaussian {
    type WorkerEvaluator = CorrelatedGaussianEvaluator;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        self.acquire_evaluator()
    }
}

impl DensityEvaluator for CorrelatedGaussianEvaluator {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let d = self.mean.len();
        check_dim(d, theta.len())?;
        for ((diff, &th), &mu) in self
            .diff_scratch
            .iter_mut()
            .zip(theta.iter())
            .zip(self.mean.iter())
        {
            if !th.is_finite() {
                return Err(OracleError::NonFiniteOutput {
                    detail: "non-finite theta in CorrelatedGaussian".to_owned(),
                });
            }
            *diff = th - mu;
        }
        let mut quad = 0.0;
        for i in 0..d {
            let mut p_i = 0.0;
            for j in 0..d {
                p_i += self.prec[i * d + j] * self.diff_scratch[j];
            }
            quad += self.diff_scratch[i] * p_i;
        }
        Ok(EvalOutcome::Finite(self.log_norm_const - 0.5 * quad))
    }
}

impl GradEvaluator for CorrelatedGaussianEvaluator {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let d = self.mean.len();
        check_dim(d, theta.len())?;
        check_dim(d, grad_out.len())?;
        for ((diff, &th), &mu) in self
            .diff_scratch
            .iter_mut()
            .zip(theta.iter())
            .zip(self.mean.iter())
        {
            *diff = th - mu;
        }
        let mut quad = 0.0;
        for (i, g_out) in grad_out.iter_mut().enumerate().take(d) {
            let mut p_i = 0.0;
            for (j, &dj) in self.diff_scratch.iter().enumerate().take(d) {
                p_i += self.prec[i * d + j] * dj;
            }
            *g_out = -p_i;
            quad += self.diff_scratch[i] * p_i;
        }
        Ok(EvalOutcome::Finite(self.log_norm_const - 0.5 * quad))
    }
}

impl HvpEvaluator for CorrelatedGaussianEvaluator {
    fn log_density_hvp(
        &mut self,
        theta: &[f64],
        v: &[f64],
        hvp_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let d = self.mean.len();
        check_dim(d, v.len())?;
        check_dim(d, hvp_out.len())?;
        let lp = self.log_density(theta)?;
        for (i, out_i) in hvp_out.iter_mut().enumerate().take(d) {
            let mut acc = 0.0;
            for (j, &vj) in v.iter().enumerate().take(d) {
                acc += self.prec[i * d + j] * vj;
            }
            *out_i = -acc;
        }
        Ok(lp)
    }
}

impl HessianEvaluator for CorrelatedGaussianEvaluator {
    fn log_density_hessian(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
        hessian_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let d = self.mean.len();
        check_dim(d * d, hessian_out.len())?;
        let lp = self.log_density_grad(theta, grad_out)?;
        for (h, &p) in hessian_out.iter_mut().zip(self.prec.iter()) {
            *h = -p;
        }
        Ok(lp)
    }
}

// ============================================================================
// 3. StudentT
// ============================================================================

/// Product of `dim` independent standard Student-`t(df)` distributions with exact normalization.
///
/// Use `df = 6.0` for finite 4th-moment covariance MCSE checks and `df = 2.5` for heavy-tailed
/// quantile / CDF checks (finite variance, infinite 4th moment).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudentT {
    /// Dimension `d`.
    pub dim: usize,
    /// Degrees of freedom `nu > 0`.
    pub df: f64,
}

impl StudentT {
    /// Construct an independent `d`-dimensional Student-`t(df)` target.
    ///
    /// # Errors
    /// Returns [`OracleError::DomainError`] if `df <= 0.0` or non-finite.
    pub fn new(dim: usize, df: f64) -> Result<Self, OracleError> {
        if !df.is_finite() || df <= 0.0 {
            return Err(OracleError::DomainError {
                message: format!("StudentT df must be finite and > 0, got {df}"),
            });
        }
        Ok(Self { dim, df })
    }
}

/// Evaluator for [`StudentT`].
#[derive(Clone, Copy, Debug)]
pub struct StudentTEvaluator {
    dim: usize,
    df: f64,
    log_const_1d: f64,
}

impl StudentTEvaluator {
    fn new(dim: usize, df: f64) -> Self {
        let log_const_1d = lgamma(f64::midpoint(df, 1.0)) - lgamma(0.5 * df) - 0.5 * (df * PI).ln();
        Self {
            dim,
            df,
            log_const_1d,
        }
    }
}

impl LocalOracle for StudentT {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: format!("StudentT(d={}, df={})", self.dim, self.df),
            dim: self.dim,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: (0..self.dim).map(|i| format!("t[{i}]")).collect(),
        }
    }
}

impl DensityOracle for StudentT {
    type Evaluator<'a> = StudentTEvaluator;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(StudentTEvaluator::new(self.dim, self.df))
    }
}

impl SyncOracle for StudentT {
    type WorkerEvaluator = StudentTEvaluator;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(StudentTEvaluator::new(self.dim, self.df))
    }
}

impl DensityEvaluator for StudentTEvaluator {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        check_dim(self.dim, theta.len())?;
        let coeff = -0.5 * (self.df + 1.0);
        let mut lp = 0.0;
        for &x in theta {
            if !x.is_finite() {
                return Err(OracleError::NonFiniteOutput {
                    detail: "non-finite theta in StudentT".to_owned(),
                });
            }
            lp += self.log_const_1d + coeff * ((x * x) / self.df).ln_1p();
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

impl GradEvaluator for StudentTEvaluator {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        check_dim(self.dim, theta.len())?;
        check_dim(self.dim, grad_out.len())?;
        let coeff = -0.5 * (self.df + 1.0);
        let mut lp = 0.0;
        for (g, &x) in grad_out.iter_mut().zip(theta.iter()) {
            if !x.is_finite() {
                return Err(OracleError::NonFiniteOutput {
                    detail: "non-finite theta in StudentT".to_owned(),
                });
            }
            let x2 = x * x;
            lp += self.log_const_1d + coeff * (x2 / self.df).ln_1p();
            *g = -(self.df + 1.0) * x / (self.df + x2);
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

// ============================================================================
// 4. Rosenbrock2D
// ============================================================================

/// 2D Rosenbrock banana target: `log_p(x, y) = -(a - x)^2 - b * (y - x^2)^2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rosenbrock2D {
    /// Location parameter `a` (default `1.0`).
    pub a: f64,
    /// Curvature parameter `b` (default `100.0`).
    pub b: f64,
}

impl Default for Rosenbrock2D {
    fn default() -> Self {
        Self { a: 1.0, b: 100.0 }
    }
}

/// Evaluator for [`Rosenbrock2D`].
#[derive(Clone, Copy, Debug)]
pub struct Rosenbrock2DEvaluator {
    a: f64,
    b: f64,
}

impl LocalOracle for Rosenbrock2D {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: format!("Rosenbrock2D(a={}, b={})", self.a, self.b),
            dim: 2,
            kind: OracleKind::Density(DensitySemantics::unnormalized_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD | CapabilitySet::HESSIAN,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: Some(DerivativeSource::Analytical),
            param_names: vec!["x".to_owned(), "y".to_owned()],
        }
    }
}

impl DensityOracle for Rosenbrock2D {
    type Evaluator<'a> = Rosenbrock2DEvaluator;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(Rosenbrock2DEvaluator {
            a: self.a,
            b: self.b,
        })
    }
}

impl SyncOracle for Rosenbrock2D {
    type WorkerEvaluator = Rosenbrock2DEvaluator;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(Rosenbrock2DEvaluator {
            a: self.a,
            b: self.b,
        })
    }
}

impl DensityEvaluator for Rosenbrock2DEvaluator {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        check_dim(2, theta.len())?;
        let x = theta[0];
        let y = theta[1];
        if !x.is_finite() || !y.is_finite() {
            return Err(OracleError::NonFiniteOutput {
                detail: "non-finite theta in Rosenbrock2D".to_owned(),
            });
        }
        let t1 = self.a - x;
        let t2 = y - x * x;
        Ok(EvalOutcome::Finite(-(t1 * t1 + self.b * t2 * t2)))
    }
}

impl GradEvaluator for Rosenbrock2DEvaluator {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        check_dim(2, theta.len())?;
        check_dim(2, grad_out.len())?;
        let x = theta[0];
        let y = theta[1];
        let t1 = self.a - x;
        let t2 = y - x * x;
        grad_out[0] = 2.0 * t1 + 4.0 * self.b * x * t2;
        grad_out[1] = -2.0 * self.b * t2;
        Ok(EvalOutcome::Finite(-(t1 * t1 + self.b * t2 * t2)))
    }
}

impl HessianEvaluator for Rosenbrock2DEvaluator {
    fn log_density_hessian(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
        hessian_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        check_dim(4, hessian_out.len())?;
        let lp = self.log_density_grad(theta, grad_out)?;
        let x = theta[0];
        let y = theta[1];
        hessian_out[0] = -2.0 + 4.0 * self.b * (y - 3.0 * x * x);
        hessian_out[1] = 4.0 * self.b * x;
        hessian_out[2] = 4.0 * self.b * x;
        hessian_out[3] = -2.0 * self.b;
        Ok(lp)
    }
}

// ============================================================================
// 5. NealsFunnel
// ============================================================================

/// Neal's Funnel (`v ~ N(0, 3^2)`, `x_i | v ~ N(0, exp(v))` for `i = 1..dim-1`), exact normalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NealsFunnel {
    /// Total dimension `d >= 2` (`theta[0] = v`, `theta[1..d] = x`).
    pub dim: usize,
}

impl NealsFunnel {
    /// Create Neal's Funnel of total dimension `dim >= 2`.
    ///
    /// # Errors
    /// Returns [`OracleError::DomainError`] if `dim < 2`.
    pub fn new(dim: usize) -> Result<Self, OracleError> {
        if dim < 2 {
            return Err(OracleError::DomainError {
                message: format!("NealsFunnel requires dim >= 2, got {dim}"),
            });
        }
        Ok(Self { dim })
    }
}

/// Evaluator for [`NealsFunnel`].
#[derive(Clone, Copy, Debug)]
pub struct NealsFunnelEvaluator {
    dim: usize,
}

impl LocalOracle for NealsFunnel {
    fn descriptor(&self) -> OracleDescriptor {
        let mut names = Vec::with_capacity(self.dim);
        names.push("v".to_owned());
        for i in 1..self.dim {
            names.push(format!("x[{i}]"));
        }
        OracleDescriptor {
            name: format!("NealsFunnel(d={})", self.dim),
            dim: self.dim,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: names,
        }
    }
}

impl DensityOracle for NealsFunnel {
    type Evaluator<'a> = NealsFunnelEvaluator;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(NealsFunnelEvaluator { dim: self.dim })
    }
}

impl SyncOracle for NealsFunnel {
    type WorkerEvaluator = NealsFunnelEvaluator;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(NealsFunnelEvaluator { dim: self.dim })
    }
}

impl DensityEvaluator for NealsFunnelEvaluator {
    fn dim(&self) -> usize {
        self.dim
    }

    #[allow(clippy::cast_precision_loss)]
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        check_dim(self.dim, theta.len())?;
        let v = theta[0];
        if !v.is_finite() {
            return Err(OracleError::NonFiniteOutput {
                detail: "non-finite v in NealsFunnel".to_owned(),
            });
        }
        // v ~ N(0, 9): -0.5 * ln(2*pi) - ln(3) - v^2 / 18
        let lp_v = -HALF_LN_2PI - 3.0_f64.ln() - (v * v) / 18.0;
        let inv_var = (-v).exp();
        if !inv_var.is_finite() {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let mut sum_sq = 0.0;
        for &x in &theta[1..] {
            if !x.is_finite() {
                return Err(OracleError::NonFiniteOutput {
                    detail: "non-finite x in NealsFunnel".to_owned(),
                });
            }
            sum_sq += x * x;
        }
        let n_x = (self.dim - 1) as f64;
        // Each x_i ~ N(0, exp(v)): -0.5*ln(2*pi) - 0.5*v - 0.5 * x_i^2 * exp(-v)
        let lp_x = -n_x * (HALF_LN_2PI + 0.5 * v) - 0.5 * sum_sq * inv_var;
        let total = lp_v + lp_x;
        if !total.is_finite() {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let _ = LN_2;
        Ok(EvalOutcome::Finite(total))
    }
}

impl GradEvaluator for NealsFunnelEvaluator {
    #[allow(clippy::cast_precision_loss)]
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        check_dim(self.dim, theta.len())?;
        check_dim(self.dim, grad_out.len())?;
        let lp = self.log_density(theta)?;
        if matches!(lp, EvalOutcome::OutsideSupport) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let v = theta[0];
        let inv_var = (-v).exp();
        let mut sum_sq = 0.0;
        for i in 1..self.dim {
            let x = theta[i];
            sum_sq += x * x;
            grad_out[i] = -x * inv_var;
        }
        let n_x = (self.dim - 1) as f64;
        grad_out[0] = -v / 9.0 - 0.5 * n_x + 0.5 * sum_sq * inv_var;
        Ok(lp)
    }
}

// ============================================================================
// Normalization Typestate Provenance
// ============================================================================

impl HasNormalization for StandardNormal {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }
}
impl crate::norm::sealed::ExactNormalizedSealed for StandardNormal {}
impl ExactNormalized for StandardNormal {}

impl HasNormalization for CorrelatedGaussian {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }
}
impl crate::norm::sealed::ExactNormalizedSealed for CorrelatedGaussian {}
impl ExactNormalized for CorrelatedGaussian {}

impl HasNormalization for StudentT {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }
}
impl crate::norm::sealed::ExactNormalizedSealed for StudentT {}
impl ExactNormalized for StudentT {}

impl HasNormalization for NealsFunnel {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }
}
impl crate::norm::sealed::ExactNormalizedSealed for NealsFunnel {}
impl ExactNormalized for NealsFunnel {}

impl HasNormalization for Rosenbrock2D {
    #[inline]
    fn normalization_provenance(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unnormalized
    }
}
