//! Self-Normalized Importance Sampling (SNIS) with Paper 14 `HzPsis` diagnostics
//! and honest normalization-aware log-evidence reporting.
//!
//! 100% WASM-clean (`std` only; zero OS threads, I/O, or `std::time`).

use std::sync::Arc;

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{DensityEvaluator, DensityOracle, EvalOutcome, OracleError};
use numenomics_core::plan::{InferencePlan, PreparedRun};
use numenomics_core::result::{InferenceResult, ResultPayload, WeightedParticlesArchive};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use serde::{Deserialize, Serialize};

use crate::math::{
    can_report_evidence, diag_gaussian_log_density, diag_mvt_log_density, log_sum_exp,
    make_provenance, sample_chi2,
};

/// Proposal distribution for Self-Normalized Importance Sampling.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ProposalDist {
    /// Diagonal multivariate Gaussian `N(mean, diag(scale^2))`.
    Gaussian {
        /// Proposal location vector of length `dim`.
        mean: Vec<f64>,
        /// Proposal per-coordinate standard deviations (must be `> 0`).
        scale: Vec<f64>,
    },
    /// Elliptical multivariate Student-`t(df, mean, diag(scale^2))`.
    StudentT {
        /// Proposal location vector of length `dim`.
        mean: Vec<f64>,
        /// Proposal per-coordinate scale parameters (must be `> 0`).
        scale: Vec<f64>,
        /// Degrees of freedom `nu > 0`.
        df: f64,
    },
}

impl ProposalDist {
    /// Isotropic standard Gaussian `N(0, I_dim)`.
    #[must_use]
    pub fn standard_normal(dim: usize) -> Self {
        Self::Gaussian {
            mean: vec![0.0; dim],
            scale: vec![1.0; dim],
        }
    }

    /// Isotropic Student-`t(df, 0, scale^2 I_dim)`.
    #[must_use]
    pub fn isotropic_student_t(dim: usize, scale: f64, df: f64) -> Self {
        Self::StudentT {
            mean: vec![0.0; dim],
            scale: vec![scale; dim],
            df,
        }
    }

    fn validate(&self, dim: usize) -> Result<(), OracleError> {
        match self {
            Self::Gaussian { mean, scale } => {
                if mean.len() != dim {
                    return Err(OracleError::DimensionMismatch {
                        expected: dim,
                        actual: mean.len(),
                    });
                }
                if scale.len() != dim {
                    return Err(OracleError::DimensionMismatch {
                        expected: dim,
                        actual: scale.len(),
                    });
                }
                if scale.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                    return Err(OracleError::DomainError {
                        message: "Gaussian proposal scales must be finite and > 0".to_owned(),
                    });
                }
            }
            Self::StudentT { mean, scale, df } => {
                if mean.len() != dim {
                    return Err(OracleError::DimensionMismatch {
                        expected: dim,
                        actual: mean.len(),
                    });
                }
                if scale.len() != dim {
                    return Err(OracleError::DimensionMismatch {
                        expected: dim,
                        actual: scale.len(),
                    });
                }
                if scale.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                    return Err(OracleError::DomainError {
                        message: "StudentT proposal scales must be finite and > 0".to_owned(),
                    });
                }
                if !df.is_finite() || *df <= 0.0 {
                    return Err(OracleError::DomainError {
                        message: format!("StudentT proposal df must be finite and > 0, got {df}"),
                    });
                }
            }
        }
        Ok(())
    }

    fn sample_and_log_q(&self, rng: &mut Substream, out: &mut [f64]) -> f64 {
        match self {
            Self::Gaussian { mean, scale } => {
                for i in 0..out.len() {
                    out[i] = mean[i] + scale[i] * rng.normal_f64();
                }
                diag_gaussian_log_density(out, mean, scale)
            }
            Self::StudentT { mean, scale, df } => {
                let chi2 = sample_chi2(*df, rng);
                let inv_sqrt_v = (*df / chi2).sqrt();
                for i in 0..out.len() {
                    out[i] = mean[i] + scale[i] * rng.normal_f64() * inv_sqrt_v;
                }
                diag_mvt_log_density(out, mean, scale, *df)
            }
        }
    }
}

/// Configuration for Self-Normalized Importance Sampling (SNIS).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImportanceConfig {
    /// Proposal distribution `q(theta)`.
    pub proposal: ProposalDist,
    /// Policy for tied importance weights passed to Paper 14 `compute_hz_psis`.
    pub tied_weights_policy: TiedWeightsPolicy,
}

impl ImportanceConfig {
    /// Construct a configuration with the given proposal and Paper 14 default sentinel policy.
    #[must_use]
    pub const fn new(proposal: ProposalDist) -> Self {
        Self {
            proposal,
            tied_weights_policy: TiedWeightsPolicy::Sentinel(-0.5),
        }
    }
}

/// Execute Self-Normalized Importance Sampling locally on the caller thread.
///
/// Computes Paper 14 `HzPsis` diagnostics and reports `log_evidence_est = Some(log Z_hat)`
/// **only** when the Oracle's `NormalizationProvenance` is `Exact` or `KnownRelative`.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch, invalid proposal parameters, or fatal evaluator failure.
#[allow(clippy::cast_precision_loss, clippy::needless_pass_by_value)]
pub fn run_importance_local<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &ImportanceConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: DensityEvaluator,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    config.proposal.validate(dim)?;

    let mut eval = oracle.acquire_evaluator()?;
    let n_particles = plan.n_draws;
    let mut particles = vec![0.0; n_particles * dim];
    let mut log_weights = Vec::with_capacity(n_particles);

    for i in 0..n_particles {
        let mut rng = Substream::new(plan.seed, PhaseDomain::Production, 0, i as u64);
        let slot = &mut particles[i * dim..(i + 1) * dim];
        let log_q = config.proposal.sample_and_log_q(&mut rng, slot);
        let log_w = match eval.log_density(slot) {
            Ok(EvalOutcome::Finite(log_p)) if log_p.is_finite() => log_p - log_q,
            Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. }) => f64::NEG_INFINITY,
            Err(fatal) => return Err(fatal),
        };
        log_weights.push(log_w);
    }

    let hz = compute_hz_psis(&log_weights, config.tied_weights_policy);
    let report_evidence = can_report_evidence(&desc);
    let log_evidence_est = if report_evidence {
        let lse = log_sum_exp(&log_weights);
        if lse.is_finite() {
            Some(lse - (n_particles as f64).ln())
        } else {
            None
        }
    } else {
        None
    };

    let archive = WeightedParticlesArchive {
        n_particles,
        n_params: dim,
        particles: Arc::from(particles),
        log_weights: Arc::from(log_weights),
        log_evidence_est,
    };

    let notes = vec![
        format!("proposal={:?}", config.proposal),
        format!("evidence_reported={report_evidence}"),
    ];
    let provenance = make_provenance(&plan.method_name, &desc, run.device(), plan, notes);

    InferenceResult::new(
        provenance,
        GuaranteeLevel::Empirical,
        ResultPayload::WeightedParticles {
            data: archive,
            diagnostics: hz.to_importance_diagnostics(),
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })
}

/// Convenience SNIS entry point using an isotropic `StudentT(df = 5.0, scale = 1.5)` defensive proposal.
///
/// # Errors
/// Returns [`OracleError`] on evaluator failure.
pub fn run_importance_defensive<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: DensityEvaluator,
{
    let dim = run.oracle().descriptor().dim;
    let config = ImportanceConfig::new(ProposalDist::isotropic_student_t(dim, 1.5, 5.0));
    run_importance_local(run, &config)
}
