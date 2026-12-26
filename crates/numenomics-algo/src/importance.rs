//! Self-Normalized Importance Sampling (SNIS) with Paper 14 `HzPsis` diagnostics
//! and honest normalization-aware log-evidence reporting.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use std::sync::Arc;

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    DensityEvaluator, DensityOracle, EvalOutcome, OracleDescriptor, OracleError, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, PreparedParallelRun, PreparedRun};
use numenomics_core::result::{InferenceResult, ResultPayload, WeightedParticlesArchive};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::log_sum_exp;
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::{
    can_report_evidence, diag_gaussian_log_norm, make_provenance, mvt_log_norm, sample_chi2,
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
}

/// Precomputed proposal parameters avoiding per-particle `ln`, `lgamma`, and scale division.
enum CompiledProposal<'a> {
    Gaussian {
        mean: &'a [f64],
        scale: &'a [f64],
        inv_scale: Vec<f64>,
        log_norm: f64,
    },
    StudentT {
        mean: &'a [f64],
        scale: &'a [f64],
        inv_scale: Vec<f64>,
        df: f64,
        half_df_plus_d: f64,
        inv_df: f64,
        log_norm: f64,
    },
}

impl<'a> CompiledProposal<'a> {
    #[allow(clippy::cast_precision_loss)]
    fn compile(proposal: &'a ProposalDist) -> Self {
        match proposal {
            ProposalDist::Gaussian { mean, scale } => Self::Gaussian {
                mean,
                scale,
                inv_scale: scale.iter().map(|&s| 1.0 / s).collect(),
                log_norm: diag_gaussian_log_norm(scale),
            },
            ProposalDist::StudentT { mean, scale, df } => {
                let d = mean.len();
                let log_det_scale: f64 = scale.iter().map(|&s| s.ln()).sum();
                Self::StudentT {
                    mean,
                    scale,
                    inv_scale: scale.iter().map(|&s| 1.0 / s).collect(),
                    df: *df,
                    half_df_plus_d: f64::midpoint(*df, d as f64),
                    inv_df: 1.0 / *df,
                    log_norm: mvt_log_norm(d, *df, log_det_scale),
                }
            }
        }
    }

    fn sample_and_log_q(&self, rng: &mut Substream, out: &mut [f64]) -> f64 {
        match self {
            Self::Gaussian {
                mean,
                scale,
                inv_scale,
                log_norm,
            } => {
                let mut quad = 0.0;
                for i in 0..out.len() {
                    let xi = mean[i] + scale[i] * rng.normal_f64();
                    out[i] = xi;
                    let z = (xi - mean[i]) * inv_scale[i];
                    quad += z * z;
                }
                log_norm - 0.5 * quad
            }
            Self::StudentT {
                mean,
                scale,
                inv_scale,
                df,
                half_df_plus_d,
                inv_df,
                log_norm,
            } => {
                let chi2 = sample_chi2(*df, rng);
                let inv_sqrt_v = (*df / chi2).sqrt();
                let mut quad = 0.0;
                for i in 0..out.len() {
                    let xi = mean[i] + scale[i] * rng.normal_f64() * inv_sqrt_v;
                    out[i] = xi;
                    let z = (xi - mean[i]) * inv_scale[i];
                    quad += z * z;
                }
                log_norm - half_df_plus_d * (quad * inv_df).ln_1p()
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

/// Assemble final SNIS [`InferenceResult`] from particle draws and importance log-weights.
#[allow(clippy::cast_precision_loss)]
fn assemble_importance_result(
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    config: &ImportanceConfig,
    particles: Vec<f64>,
    log_weights: Vec<f64>,
) -> Result<InferenceResult, OracleError> {
    let dim = desc.dim;
    let n_particles = log_weights.len();
    let hz = compute_hz_psis(&log_weights, config.tied_weights_policy);
    let report_evidence = can_report_evidence(desc);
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
    let provenance = make_provenance(&plan.method_name, desc, &device, plan, notes);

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

/// Evaluate a single importance particle `i` into `slot` and return its log-weight.
fn eval_importance_particle<E: DensityEvaluator>(
    eval: &mut E,
    seed: u64,
    particle_idx: usize,
    proposal: &CompiledProposal<'_>,
    slot: &mut [f64],
) -> Result<f64, OracleError> {
    let mut rng = Substream::new(seed, PhaseDomain::Production, 0, particle_idx as u64);
    let log_q = proposal.sample_and_log_q(&mut rng, slot);
    match eval.log_density(slot) {
        Ok(EvalOutcome::Finite(log_p)) if log_p.is_finite() => Ok(log_p - log_q),
        Ok(EvalOutcome::OutsideSupport | EvalOutcome::Finite(_))
        | Err(OracleError::DomainError { .. }) => Ok(f64::NEG_INFINITY),
        Err(fatal) => Err(fatal),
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
    let compiled = CompiledProposal::compile(&config.proposal);
    let n_particles = plan.n_draws;
    let mut particles = vec![0.0; n_particles * dim];
    let mut log_weights = Vec::with_capacity(n_particles);

    for i in 0..n_particles {
        let slot = &mut particles[i * dim..(i + 1) * dim];
        let log_w = eval_importance_particle(&mut eval, plan.seed, i, &compiled, slot)?;
        log_weights.push(log_w);
    }

    assemble_importance_result(&desc, *run.device(), plan, config, particles, log_weights)
}

/// Execute Self-Normalized Importance Sampling concurrently via `rayon` (when the `parallel`
/// feature is enabled, falling back to deterministic single-threaded execution when disabled)
/// over a validated [`PreparedParallelRun`].
///
/// Produces **bit-identical** particles, log-weights, and diagnostics compared to
/// [`run_importance_local`] regardless of thread count.
///
/// # Errors
/// Returns [`OracleError`] on dimension mismatch, invalid proposal parameters, worker evaluator
/// failure, or fatal evaluation failure.
#[allow(clippy::cast_precision_loss, clippy::needless_pass_by_value)]
pub fn run_importance_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &ImportanceConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: DensityEvaluator,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    config.proposal.validate(dim)?;

    let n_particles = plan.n_draws;
    let seed = plan.seed;
    let compiled = CompiledProposal::compile(&config.proposal);

    #[cfg(feature = "parallel")]
    let (particles, log_weights) = {
        let evaluated: Vec<(Vec<f64>, f64)> = (0..n_particles)
            .into_par_iter()
            .map_init(
                || oracle.spawn_worker_evaluator(),
                |eval_res, i| {
                    let eval = eval_res.as_mut().map_err(|e| e.clone())?;
                    let mut slot = vec![0.0; dim];
                    let log_w = eval_importance_particle(eval, seed, i, &compiled, &mut slot)?;
                    Ok((slot, log_w))
                },
            )
            .collect::<Result<Vec<_>, OracleError>>()?;
        let mut particles = Vec::with_capacity(n_particles * dim);
        let mut log_weights = Vec::with_capacity(n_particles);
        for (slot, lw) in evaluated {
            particles.extend_from_slice(&slot);
            log_weights.push(lw);
        }
        (particles, log_weights)
    };

    #[cfg(not(feature = "parallel"))]
    let (particles, log_weights) = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut particles = vec![0.0; n_particles * dim];
        let mut log_weights = Vec::with_capacity(n_particles);
        for i in 0..n_particles {
            let slot = &mut particles[i * dim..(i + 1) * dim];
            let log_w = eval_importance_particle(&mut eval, seed, i, &compiled, slot)?;
            log_weights.push(log_w);
        }
        (particles, log_weights)
    };

    assemble_importance_result(&desc, *run.device(), plan, config, particles, log_weights)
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

/// Parallel convenience SNIS entry point using an isotropic `StudentT(df = 5.0, scale = 1.5)`
/// defensive proposal over a validated [`PreparedParallelRun`].
///
/// # Errors
/// Returns [`OracleError`] on evaluator failure.
pub fn run_importance_defensive_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: DensityEvaluator,
{
    let dim = run.oracle().descriptor().dim;
    let config = ImportanceConfig::new(ProposalDist::isotropic_student_t(dim, 1.5, 5.0));
    run_importance_parallel(run, &config)
}
