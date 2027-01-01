//! Paper 11: Speculative Parallel-in-Time Exact HMC.
//!
//! Integrates candidate HMC trajectories exclusively using a **frozen surrogate gradient**
//! (`nabla log p_tilde(q)`) and verifies all `K` speculative proposal endpoints in **one
//! batched exact `fp64` scalar `log_density` call** (`BatchLogDensityEvaluator`), requiring
//! **zero exact target gradients**.
//!
//! Uses step-indexed `Philox-4x32-10` randomness (`PhaseDomain::Production`, keyed by
//! `(chain_id, global_step_idx)`) so [`run_speculative_hmc`] is **100% bit-for-bit
//! pathwise equivalent** to [`run_sequential_surrogate_hmc`], and records Paper 11
//! prefix-survival telemetry via [`numenomics_diag::straggler::compute_straggler_telemetry`].

use std::sync::Arc;

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    BatchLogDensityEvaluator, DensityEvaluator, DensityOracle, EvalOutcome, OracleError,
};
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision};
use numenomics_core::result::{ChainDrawsArchive, InferenceResult, ResultPayload, RunProvenance};
use numenomics_core::rng::{PhaseDomain, RNG_SPEC_ID, Substream};
use numenomics_diag::straggler::{StragglerError, StragglerTelemetry};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::device::{
    BatchedDeviceBuffer, BufferDtype, GpuError, PrecisionPolicy, validate_precision_contract,
};
use crate::spatial_jit_km::{compute_chain_diagnostics, compute_e_bfmi};

/// Errors returned by Paper 11 Speculative Parallel-in-Time Exact HMC.
#[derive(Clone, Debug, Error)]
pub enum SpeculativeHmcError {
    /// Hardware precision-contract or working-buffer error.
    #[error(transparent)]
    Gpu(#[from] GpuError),
    /// Target Oracle evaluation failure.
    #[error(transparent)]
    Oracle(#[from] OracleError),
    /// Prefix-survival straggler telemetry error.
    #[error(transparent)]
    Straggler(#[from] StragglerError),
    /// Invalid sampler configuration.
    #[error("invalid Speculative HMC configuration: {detail}")]
    InvalidConfig {
        /// Human-readable explanation.
        detail: String,
    },
    /// Initial state lies outside target support (`log_density == -inf`).
    #[error("initial state for chain {chain_id} lies outside target support")]
    InitialStateOutsideSupport {
        /// Zero-based chain index.
        chain_id: usize,
    },
    /// Archive or result construction error.
    #[error("result construction error: {detail}")]
    ResultBuild {
        /// Human-readable explanation.
        detail: String,
    },
}

/// Configuration for Paper 11 Speculative Parallel-in-Time Exact HMC (Linear Lookahead).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeHmcConfig {
    /// Number of independent Markov chains (`>= 1`).
    pub n_chains: usize,
    /// Number of warmup transitions per chain.
    pub n_warmup: usize,
    /// Number of post-warmup production draws per chain (`>= 1`).
    pub n_draws: usize,
    /// Speculative lookahead window `K >= 1` (number of proposals verified per batch).
    pub lookahead_k: usize,
    /// Surrogate leapfrog step size `epsilon > 0`.
    pub step_size: f64,
    /// Number of surrogate leapfrog steps `L_draft >= 1` per transition.
    pub n_leapfrog: usize,
    /// Root seed for step-indexed `Philox-4x32-10` substreams.
    pub seed: u64,
    /// Optional diagonal mass matrix `M` (defaults to identity `1.0`).
    pub mass_diag: Option<Vec<f64>>,
    /// Optional explicit initial positions per chain (`len == n_chains`, each of length `dim`).
    pub initial_positions: Option<Vec<Vec<f64>>>,
}

impl Default for SpeculativeHmcConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 50,
            n_draws: 200,
            lookahead_k: 8,
            step_size: 0.15,
            n_leapfrog: 6,
            seed: 42,
            mass_diag: None,
            initial_positions: None,
        }
    }
}

impl SpeculativeHmcConfig {
    fn validate(&self, dim: usize) -> Result<(), SpeculativeHmcError> {
        if self.n_chains == 0 || self.n_draws == 0 {
            return Err(SpeculativeHmcError::InvalidConfig {
                detail: "n_chains and n_draws must both be >= 1".to_owned(),
            });
        }
        if self.lookahead_k == 0 || self.n_leapfrog == 0 {
            return Err(SpeculativeHmcError::InvalidConfig {
                detail: "lookahead_k and n_leapfrog must both be >= 1".to_owned(),
            });
        }
        if !(self.step_size > 0.0 && self.step_size.is_finite()) {
            return Err(SpeculativeHmcError::InvalidConfig {
                detail: "step_size must be finite and > 0".to_owned(),
            });
        }
        if let Some(ref m) = self.mass_diag
            && (m.len() != dim || m.iter().any(|&v| !(v > 0.0 && v.is_finite())))
        {
            return Err(SpeculativeHmcError::InvalidConfig {
                detail: "mass_diag must have length dim with finite positive entries".to_owned(),
            });
        }
        if let Some(ref init) = self.initial_positions
            && (init.len() != self.n_chains || init.iter().any(|v| v.len() != dim))
        {
            return Err(SpeculativeHmcError::InvalidConfig {
                detail: "initial_positions must have n_chains vectors of length dim".to_owned(),
            });
        }
        Ok(())
    }
}

/// Aggregated speculative execution and prefix-survival telemetry (Paper 11 Theorem 2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeHmcTelemetry {
    /// Total number of batched exact `log_density_batch` calls issued.
    pub n_batches: usize,
    /// Total speculative proposals evaluated across all batches.
    pub total_speculative_evals: usize,
    /// Total exact transitions committed (equals `n_chains * (n_warmup + n_draws)`).
    pub total_committed_steps: usize,
    /// Total exact Metropolis–Hastings acceptances across committed transitions.
    pub total_accepted_steps: usize,
    /// Number of draft/exact disagreements (each triggering suffix invalidation).
    pub total_disagreements: usize,
    /// Mean committed steps per speculative batch (`total_committed_steps / n_batches`).
    pub mean_committed_per_batch: f64,
    /// Paper 11 post-warmup prefix-survival telemetry across full-window batches.
    pub prefix_survival: StragglerTelemetry,
}

/// Output of [`run_speculative_hmc`] and [`run_sequential_surrogate_hmc`].
#[derive(Clone, Debug, PartialEq)]
pub struct SpeculativeHmcOutput {
    /// Canonical `ChainDraws` inference result with `rank_split_rhat` and `bulk_tail_ess`.
    pub result: InferenceResult,
    /// Speculative batching and prefix-survival telemetry.
    pub telemetry: SpeculativeHmcTelemetry,
}

// ============================================================================
// Shared Step-Indexed Primitives (Guarantees Bit-for-Bit Pathwise Equivalence)
// ============================================================================

/// Draw step-indexed momentum `p ~ N(0, M)` and `log(u)` for `(chain_id, global_step_idx)`.
///
/// Shared verbatim by both [`run_speculative_hmc`] and [`run_sequential_surrogate_hmc`]
/// so both paths consume identical IEEE-754 `f64` random variates at every step.
#[inline]
fn draw_step_randomness(
    seed: u64,
    chain_id: u32,
    global_step_idx: u64,
    mass_sqrt: &[f64],
    p_out: &mut [f64],
) -> f64 {
    let mut sub = Substream::new(seed, PhaseDomain::Production, chain_id, global_step_idx);
    for (dst, &ms) in p_out.iter_mut().zip(mass_sqrt.iter()) {
        *dst = ms * sub.normal_f64();
    }
    sub.uniform_f64().ln()
}

/// Compute diagonal kinetic energy `K(p) = 0.5 * sum_i p_i^2 / m_i`.
#[inline]
fn kinetic_energy(p: &[f64], inv_mass: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&pi, &im) in p.iter().zip(inv_mass.iter()) {
        sum += pi * pi * im;
    }
    0.5 * sum
}

/// Time-reversible, volume-preserving surrogate leapfrog integrator `Phi_tilde_{L, eps}(q, p)`.
///
/// Fuses adjacent Velocity Verlet half-steps so `n_leapfrog` steps require `n_leapfrog + 1`
/// surrogate gradient evaluations instead of `2 * n_leapfrog`.
/// `surrogate_grad_log_density` writes `nabla log p_tilde(q) = -nabla U_tilde(q)`.
#[allow(clippy::too_many_arguments)]
fn surrogate_leapfrog<F>(
    q_init: &[f64],
    p_init: &[f64],
    inv_mass: &[f64],
    step_size: f64,
    n_leapfrog: usize,
    surrogate_grad_log_density: &F,
    q_out: &mut [f64],
    p_out: &mut [f64],
    grad_scratch: &mut [f64],
) where
    F: Fn(&[f64], &mut [f64]),
{
    let dim = q_init.len();
    q_out.copy_from_slice(q_init);
    p_out.copy_from_slice(p_init);
    if n_leapfrog == 0 {
        return;
    }

    let half_step = 0.5 * step_size;
    surrogate_grad_log_density(q_out, grad_scratch);
    for i in 0..dim {
        p_out[i] += half_step * grad_scratch[i];
    }

    for step_idx in 0..n_leapfrog {
        for i in 0..dim {
            q_out[i] += step_size * inv_mass[i] * p_out[i];
        }
        surrogate_grad_log_density(q_out, grad_scratch);
        let p_step = if step_idx + 1 < n_leapfrog {
            step_size
        } else {
            half_step
        };
        for i in 0..dim {
            p_out[i] += p_step * grad_scratch[i];
        }
    }
}

/// Hamiltonian energy-error threshold `|Delta H|` above which a committed transition
/// is recorded as divergent in [`numenomics_core::result::ChainDiagnostics::n_divergent`].
pub const DIVERGENCE_DELTA_H_THRESHOLD: f64 = 1000.0;

/// Compute `-Delta H = (lp_prop - lp_curr) + (k0 - k1)` without losing precision under
/// large constant log-density shifts.
///
/// Returns `None` if any input is non-finite or if the sum is indeterminate (`NaN`,
/// e.g. `inf - inf`).
#[inline]
fn compute_neg_delta_h(lp_curr: f64, k0: f64, lp_prop: f64, k1: f64) -> Option<f64> {
    if !(lp_curr.is_finite() && k0.is_finite() && lp_prop.is_finite() && k1.is_finite()) {
        return None;
    }
    let delta_lp = lp_prop - lp_curr;
    let delta_k = k0 - k1;
    let neg_delta_h = delta_lp + delta_k;
    if neg_delta_h.is_nan() {
        None
    } else {
        Some(neg_delta_h)
    }
}

/// Outcome of a single exact Metropolis–Hastings accept/reject evaluation.
#[derive(Clone, Copy, Debug)]
struct MhDecision {
    /// Accepted proposal log-density, or `None` if rejected.
    accepted_lp: Option<f64>,
    /// `true` if the transition exhibited non-finite energy/indeterminate arithmetic
    /// or `|Delta H| > DIVERGENCE_DELTA_H_THRESHOLD`.
    divergent: bool,
}

/// Exact one-stage Metropolis–Hastings accept/reject decision (Paper 11 Eq. 3).
///
/// Uses shift-invariant `(lp_prop - lp_curr) + (k0 - k1)` and explicitly rejects
/// indeterminate `NaN` arithmetic before clamping to `0.0`.
#[inline]
fn exact_mh_accept(
    lp_curr: f64,
    k0: f64,
    lp_prop_outcome: EvalOutcome<f64>,
    k1: f64,
    log_u: f64,
) -> MhDecision {
    match lp_prop_outcome {
        EvalOutcome::Finite(lp_prop) => {
            let Some(neg_delta_h) = compute_neg_delta_h(lp_curr, k0, lp_prop, k1) else {
                return MhDecision {
                    accepted_lp: None,
                    divergent: true,
                };
            };
            let divergent =
                !neg_delta_h.is_finite() || neg_delta_h.abs() > DIVERGENCE_DELTA_H_THRESHOLD;
            let log_alpha = neg_delta_h.min(0.0);
            let accepted_lp = if log_u < log_alpha {
                Some(lp_prop)
            } else {
                None
            };
            MhDecision {
                accepted_lp,
                divergent,
            }
        }
        EvalOutcome::OutsideSupport => MhDecision {
            accepted_lp: None,
            // Stepping outside bounded support with finite momentum is a normal boundary rejection;
            // non-finite kinetic energy indicates numerical blow-up during leapfrog integration.
            divergent: !k1.is_finite(),
        },
    }
}

/// Compute Paper 11 prefix-survival telemetry across post-warmup batches where each batch
/// `(committed, actual_window)` is scored against its own truncated window `actual_window`.
#[allow(clippy::cast_precision_loss)]
fn compute_variable_window_straggler_telemetry(
    batch_observations: &[(usize, usize)],
) -> Result<StragglerTelemetry, StragglerError> {
    if batch_observations.is_empty() {
        return Err(StragglerError::EmptyUnits);
    }
    let max_window = batch_observations
        .iter()
        .map(|&(_, w)| w)
        .max()
        .unwrap_or(0);
    if max_window == 0 {
        return Err(StragglerError::ZeroPlannedSteps);
    }

    let n_units = batch_observations.len();
    let n_units_f = n_units as f64;

    let mut prefix_survival = Vec::with_capacity(max_window);
    let mut sum_survival = 0.0;
    for t in 1..=max_window {
        let mut eligible = 0_usize;
        let mut alive = 0_usize;
        for &(committed, w) in batch_observations {
            if w >= t {
                eligible += 1;
                if committed.min(w) >= t {
                    alive += 1;
                }
            }
        }
        let frac = (alive as f64) / (eligible as f64);
        prefix_survival.push(frac);
        sum_survival += frac;
    }

    let mean_prefix_survival = sum_survival / (max_window as f64);
    let full_completed = batch_observations.iter().filter(|&&(c, w)| c >= w).count();
    let full_completion_rate = (full_completed as f64) / n_units_f;

    let min_completed_steps = batch_observations
        .iter()
        .map(|&(c, w)| c.min(w))
        .min()
        .unwrap_or(0);
    let max_completed_steps = batch_observations
        .iter()
        .map(|&(c, w)| c.min(w))
        .max()
        .unwrap_or(0);
    let mean_completed = (batch_observations
        .iter()
        .map(|&(c, w)| c.min(w))
        .sum::<usize>() as f64)
        / n_units_f;
    let balance_ratio = if max_completed_steps == 0 {
        1.0
    } else {
        mean_completed / (max_completed_steps as f64)
    };

    Ok(StragglerTelemetry {
        planned_steps_per_unit: max_window,
        n_units,
        prefix_survival,
        mean_prefix_survival,
        full_completion_rate,
        min_completed_steps,
        max_completed_steps,
        balance_ratio,
    })
}

fn initial_position(cfg: &SpeculativeHmcConfig, chain_idx: usize, dim: usize) -> Vec<f64> {
    if let Some(ref inits) = cfg.initial_positions {
        inits[chain_idx].clone()
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let mut sub = Substream::new(cfg.seed, PhaseDomain::Pilot, chain_idx as u32, 0);
        let mut q = vec![0.0; dim];
        sub.fill_normal_f64(&mut q);
        for x in &mut q {
            *x *= 0.5;
        }
        q
    }
}

/// Run **Paper 11 Speculative Parallel-in-Time Exact HMC** (Linear Lookahead) using a
/// frozen surrogate gradient and batched exact `fp64` scalar `log_density` verification.
///
/// Notice the trait bound: `O::Evaluator<'o>: BatchLogDensityEvaluator` — **exact target
/// gradients (`GradEvaluator`) are NOT required!**
///
/// `surrogate_grad_log_density(q, grad_out)` evaluates the frozen surrogate gradient
/// `nabla log p_tilde(q)`.
///
/// # Errors
/// Returns [`SpeculativeHmcError`] on precision-guard violation, invalid config, outside-support
/// initial state, or Oracle error.
pub fn run_speculative_hmc<'o, O, F>(
    oracle: &'o O,
    device: &ExecutionDevice,
    cfg: &SpeculativeHmcConfig,
    surrogate_grad_log_density: F,
) -> Result<SpeculativeHmcOutput, SpeculativeHmcError>
where
    O: DensityOracle,
    O::Evaluator<'o>: BatchLogDensityEvaluator,
    F: Fn(&[f64], &mut [f64]),
{
    run_speculative_hmc_inner(
        oracle,
        *device,
        cfg,
        &surrogate_grad_log_density,
        None::<&fn(&[f64]) -> f64>,
    )
}

/// Variant of [`run_speculative_hmc`] accepting both a frozen surrogate gradient and a
/// frozen surrogate scalar `log_density` (`log p_tilde(q)`) for maximal Bernoulli coupling
/// of draft accept/reject decisions (Paper 11 Algorithm 1).
///
/// # Errors
/// Returns [`SpeculativeHmcError`] on precision-guard violation, invalid config, outside-support
/// initial state, or Oracle error.
pub fn run_speculative_hmc_coupled<'o, O, F, P>(
    oracle: &'o O,
    device: &ExecutionDevice,
    cfg: &SpeculativeHmcConfig,
    surrogate_grad_log_density: F,
    surrogate_log_density: P,
) -> Result<SpeculativeHmcOutput, SpeculativeHmcError>
where
    O: DensityOracle,
    O::Evaluator<'o>: BatchLogDensityEvaluator,
    F: Fn(&[f64], &mut [f64]),
    P: Fn(&[f64]) -> f64,
{
    run_speculative_hmc_inner(
        oracle,
        *device,
        cfg,
        &surrogate_grad_log_density,
        Some(&surrogate_log_density),
    )
}

#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
fn run_speculative_hmc_inner<'o, O, F, P>(
    oracle: &'o O,
    device: ExecutionDevice,
    cfg: &SpeculativeHmcConfig,
    surrogate_grad_log_density: &F,
    surrogate_log_density: Option<&P>,
) -> Result<SpeculativeHmcOutput, SpeculativeHmcError>
where
    O: DensityOracle,
    O::Evaluator<'o>: BatchLogDensityEvaluator,
    F: Fn(&[f64], &mut [f64]),
    P: Fn(&[f64]) -> f64,
{
    // Exact scalar log_density verification requires FP64 (hard-rejected on GpuWebGpu and Vulkan without SHADER_F64).
    validate_precision_contract(&device, PrecisionPolicy::fp64())?;

    let descriptor = oracle.descriptor();
    let dim = descriptor.dim;
    cfg.validate(dim)?;

    let mass_diag = cfg.mass_diag.clone().unwrap_or_else(|| vec![1.0; dim]);
    let mass_sqrt: Vec<f64> = mass_diag.iter().map(|&m| m.sqrt()).collect();
    let inv_mass: Vec<f64> = mass_diag.iter().map(|&m| 1.0 / m).collect();

    let total_steps_per_chain = cfg.n_warmup + cfg.n_draws;
    // Truncate speculative window to remaining horizon BEFORE allocating buffers
    // so short runs never over-allocate or fail allocation due to a large `lookahead_k`.
    let max_window = cfg.lookahead_k.min(total_steps_per_chain);

    let mut eval = oracle.acquire_evaluator()?;
    let mut proposal_slab = BatchedDeviceBuffer::new(device, max_window, dim, BufferDtype::Fp64)?;

    let mut draws_col_major = vec![0.0; cfg.n_draws * cfg.n_chains * dim];
    let mut e_bfmi = vec![1.0; cfg.n_chains];

    let mut n_batches = 0_usize;
    let mut total_speculative_evals = 0_usize;
    let mut total_committed_steps = 0_usize;
    let mut total_accepted_steps = 0_usize;
    let mut total_disagreements = 0_usize;
    let mut n_divergent = 0_u64;
    let mut batch_observations: Vec<(usize, usize)> = Vec::new();

    // Reusable per-batch scratch buffers sized to `max_window`.
    let mut k0_buf = vec![0.0; max_window];
    let mut k1_buf = vec![0.0; max_window];
    let mut log_u_buf = vec![0.0; max_window];
    let mut draft_accept_buf = vec![true; max_window];
    let mut lps_out = vec![EvalOutcome::OutsideSupport; max_window];
    let mut single_lp_out = [EvalOutcome::OutsideSupport; 1];

    let mut p_scratch = vec![0.0; dim];
    let mut q_prop_scratch = vec![0.0; dim];
    let mut p_prop_scratch = vec![0.0; dim];
    let mut grad_scratch = vec![0.0; dim];
    let mut q_tilde = vec![0.0; dim];

    for (chain_idx, chain_ebfmi) in e_bfmi.iter_mut().enumerate().take(cfg.n_chains) {
        let mut q = initial_position(cfg, chain_idx, dim);
        let mut lp_curr = match eval.log_density(&q)? {
            EvalOutcome::Finite(lp) if lp.is_finite() => lp,
            EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => {
                return Err(SpeculativeHmcError::InitialStateOutsideSupport {
                    chain_id: chain_idx,
                });
            }
        };

        let mut energies = Vec::with_capacity(cfg.n_draws);
        let mut step = 0_usize;

        while step < total_steps_per_chain {
            let batch_origin = step;
            let k_active = cfg.lookahead_k.min(total_steps_per_chain - step);

            // 1. Draft `k_active` speculative proposals using frozen surrogate gradient.
            q_tilde.copy_from_slice(&q);
            let mut lp_tilde = surrogate_log_density.map_or(0.0, |f| f(&q_tilde));

            for j in 0..k_active {
                let global_step = (batch_origin + j) as u64;
                let log_u = draw_step_randomness(
                    cfg.seed,
                    chain_idx as u32,
                    global_step,
                    &mass_sqrt,
                    &mut p_scratch,
                );
                surrogate_leapfrog(
                    &q_tilde,
                    &p_scratch,
                    &inv_mass,
                    cfg.step_size,
                    cfg.n_leapfrog,
                    surrogate_grad_log_density,
                    &mut q_prop_scratch,
                    &mut p_prop_scratch,
                    &mut grad_scratch,
                );

                let k0 = kinetic_energy(&p_scratch, &inv_mass);
                let k1 = kinetic_energy(&p_prop_scratch, &inv_mass);
                k0_buf[j] = k0;
                k1_buf[j] = k1;
                log_u_buf[j] = log_u;

                proposal_slab.write_row_f64(j, &q_prop_scratch)?;

                let a_draft = if let Some(surr_lp_fn) = surrogate_log_density {
                    let lp_tilde_prop = surr_lp_fn(&q_prop_scratch);
                    if let Some(neg_delta_h) = compute_neg_delta_h(lp_tilde, k0, lp_tilde_prop, k1)
                    {
                        let log_alpha_draft = neg_delta_h.min(0.0);
                        let acc = log_u < log_alpha_draft;
                        if acc {
                            q_tilde.copy_from_slice(&q_prop_scratch);
                            lp_tilde = lp_tilde_prop;
                        }
                        acc
                    } else {
                        false
                    }
                } else {
                    // Accept-only lookahead when only surrogate gradient is provided.
                    q_tilde.copy_from_slice(&q_prop_scratch);
                    true
                };
                draft_accept_buf[j] = a_draft;
            }

            // 2. ONE batched exact FP64 scalar `log_density` verification call (NO exact grad!).
            // If the batch returns an error (e.g. an unreachable speculative suffix row past the
            // first disagreement triggers a domain/numerical error), fall back to prefix-only
            // row-by-row evaluation so unreachable suffix rows never abort a valid run.
            let slab_slice = proposal_slab
                .as_f64_slice()
                .ok_or(GpuError::ShapeMismatch {
                    expected: max_window * dim,
                    actual: 0,
                })?;
            let batch_ok = eval
                .log_density_batch(
                    &slab_slice[..k_active * dim],
                    k_active,
                    &mut lps_out[..k_active],
                )
                .is_ok();
            n_batches += 1;
            if batch_ok {
                total_speculative_evals += k_active;
            }

            // 3. Exact sequential commit up to and including the first disagreement.
            let mut committed_in_batch = 0_usize;
            for j in 0..k_active {
                let row_outcome = if batch_ok {
                    lps_out[j]
                } else {
                    eval.log_density_batch(
                        &slab_slice[j * dim..(j + 1) * dim],
                        1,
                        &mut single_lp_out,
                    )?;
                    n_batches += 1;
                    total_speculative_evals += 1;
                    single_lp_out[0]
                };

                let decision =
                    exact_mh_accept(lp_curr, k0_buf[j], row_outcome, k1_buf[j], log_u_buf[j]);
                let a_exact = if let Some(new_lp) = decision.accepted_lp {
                    proposal_slab.read_row_f64(j, &mut q)?;
                    lp_curr = new_lp;
                    total_accepted_steps += 1;
                    true
                } else {
                    false
                };

                let global_step = batch_origin + j;
                if global_step >= cfg.n_warmup {
                    if decision.divergent {
                        n_divergent += 1;
                    }
                    let draw_idx = global_step - cfg.n_warmup;
                    for (param_idx, &val) in q.iter().enumerate() {
                        let idx = draw_idx
                            + chain_idx * cfg.n_draws
                            + param_idx * cfg.n_draws * cfg.n_chains;
                        draws_col_major[idx] = val;
                    }
                    // Accepted steps end at `(q_prop, p_prop)` with kinetic energy `k1`;
                    // rejected steps remain at `(q_curr, p_init)` with kinetic energy `k0`.
                    let k_final = if a_exact { k1_buf[j] } else { k0_buf[j] };
                    energies.push(-lp_curr + k_final);
                }

                committed_in_batch += 1;
                total_committed_steps += 1;
                step += 1;

                if a_exact != draft_accept_buf[j] {
                    total_disagreements += 1;
                    break;
                }
            }

            // Score every batch that committed at least one post-warmup draw against its
            // actual post-warmup window `w_post` (no fabricated 1-step observations).
            if batch_origin + committed_in_batch > cfg.n_warmup {
                let post_committed =
                    (batch_origin + committed_in_batch) - cfg.n_warmup.max(batch_origin);
                let post_window = (batch_origin + k_active) - cfg.n_warmup.max(batch_origin);
                batch_observations.push((post_committed, post_window));
            }
        }

        *chain_ebfmi = compute_e_bfmi(&energies);
    }

    // Record Paper 11 prefix-survival telemetry scored against each batch's actual window.
    let prefix_survival = compute_variable_window_straggler_telemetry(&batch_observations)?;
    let mean_committed_per_batch = if n_batches > 0 {
        (total_committed_steps as f64) / (n_batches as f64)
    } else {
        0.0
    };

    let diagnostics = compute_chain_diagnostics(
        &draws_col_major,
        cfg.n_draws,
        cfg.n_chains,
        dim,
        e_bfmi,
        n_divergent,
    );
    let archive = ChainDrawsArchive::new(
        cfg.n_draws,
        cfg.n_chains,
        dim,
        descriptor.param_names,
        Arc::from(draws_col_major.into_boxed_slice()),
        None,
    )
    .map_err(|e| SpeculativeHmcError::ResultBuild {
        detail: e.to_string(),
    })?;

    let provenance = RunProvenance {
        method_name: "Speculative-Parallel-in-Time-Exact-HMC".to_owned(),
        oracle_name: descriptor.name,
        device_profile: device.profile,
        execution_precision: ExecutionPrecision::Fp64,
        rng_spec: RNG_SPEC_ID.to_owned(),
        root_seed: cfg.seed,
        gil_bound: false,
        notes: vec![format!(
            "lookahead_k={}, batches={}, mean_committed={:.3}, disagreements={}",
            cfg.lookahead_k, n_batches, mean_committed_per_batch, total_disagreements
        )],
    };

    let result = InferenceResult::new(
        provenance,
        GuaranteeLevel::ExactReplay,
        ResultPayload::ChainDraws {
            data: archive,
            diagnostics,
        },
    )
    .map_err(|e| SpeculativeHmcError::ResultBuild {
        detail: e.to_string(),
    })?;

    Ok(SpeculativeHmcOutput {
        result,
        telemetry: SpeculativeHmcTelemetry {
            n_batches,
            total_speculative_evals,
            total_committed_steps,
            total_accepted_steps,
            total_disagreements,
            mean_committed_per_batch,
            prefix_survival,
        },
    })
}

/// Run **Sequential Surrogate-Proposal Exact HMC** using the EXACT same step-indexed
/// `Philox-4x32-10` randomness and surrogate leapfrog arithmetic as [`run_speculative_hmc`].
///
/// Provided as the exact reference baseline to verify 100% bit-for-bit pathwise equivalence
/// (`a.to_bits() == b.to_bits()`) against [`run_speculative_hmc`].
///
/// # Errors
/// Returns [`SpeculativeHmcError`] on precision-guard violation, invalid config, outside-support
/// initial state, or Oracle error.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
pub fn run_sequential_surrogate_hmc<'o, O, F>(
    oracle: &'o O,
    device: &ExecutionDevice,
    cfg: &SpeculativeHmcConfig,
    surrogate_grad_log_density: F,
) -> Result<SpeculativeHmcOutput, SpeculativeHmcError>
where
    O: DensityOracle,
    O::Evaluator<'o>: BatchLogDensityEvaluator,
    F: Fn(&[f64], &mut [f64]),
{
    validate_precision_contract(device, PrecisionPolicy::fp64())?;

    let descriptor = oracle.descriptor();
    let dim = descriptor.dim;
    cfg.validate(dim)?;

    let mass_diag = cfg.mass_diag.clone().unwrap_or_else(|| vec![1.0; dim]);
    let mass_sqrt: Vec<f64> = mass_diag.iter().map(|&m| m.sqrt()).collect();
    let inv_mass: Vec<f64> = mass_diag.iter().map(|&m| 1.0 / m).collect();

    let mut eval = oracle.acquire_evaluator()?;
    let mut draws_col_major = vec![0.0; cfg.n_draws * cfg.n_chains * dim];
    let mut e_bfmi = vec![1.0; cfg.n_chains];

    let total_steps_per_chain = cfg.n_warmup + cfg.n_draws;
    let mut total_accepted_steps = 0_usize;
    let mut n_divergent = 0_u64;

    let mut p_scratch = vec![0.0; dim];
    let mut q_prop_scratch = vec![0.0; dim];
    let mut p_prop_scratch = vec![0.0; dim];
    let mut grad_scratch = vec![0.0; dim];
    let mut single_lp_out = [EvalOutcome::OutsideSupport; 1];

    for (chain_idx, chain_ebfmi) in e_bfmi.iter_mut().enumerate().take(cfg.n_chains) {
        let mut q = initial_position(cfg, chain_idx, dim);
        let mut lp_curr = match eval.log_density(&q)? {
            EvalOutcome::Finite(lp) if lp.is_finite() => lp,
            EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => {
                return Err(SpeculativeHmcError::InitialStateOutsideSupport {
                    chain_id: chain_idx,
                });
            }
        };

        let mut energies = Vec::with_capacity(cfg.n_draws);

        for step in 0..total_steps_per_chain {
            let log_u = draw_step_randomness(
                cfg.seed,
                chain_idx as u32,
                step as u64,
                &mass_sqrt,
                &mut p_scratch,
            );
            surrogate_leapfrog(
                &q,
                &p_scratch,
                &inv_mass,
                cfg.step_size,
                cfg.n_leapfrog,
                &surrogate_grad_log_density,
                &mut q_prop_scratch,
                &mut p_prop_scratch,
                &mut grad_scratch,
            );

            let k0 = kinetic_energy(&p_scratch, &inv_mass);
            let k1 = kinetic_energy(&p_prop_scratch, &inv_mass);
            eval.log_density_batch(&q_prop_scratch, 1, &mut single_lp_out)?;

            let decision = exact_mh_accept(lp_curr, k0, single_lp_out[0], k1, log_u);
            let accepted = if let Some(new_lp) = decision.accepted_lp {
                q.copy_from_slice(&q_prop_scratch);
                lp_curr = new_lp;
                total_accepted_steps += 1;
                true
            } else {
                false
            };

            if step >= cfg.n_warmup {
                if decision.divergent {
                    n_divergent += 1;
                }
                let draw_idx = step - cfg.n_warmup;
                for (param_idx, &val) in q.iter().enumerate() {
                    let idx =
                        draw_idx + chain_idx * cfg.n_draws + param_idx * cfg.n_draws * cfg.n_chains;
                    draws_col_major[idx] = val;
                }
                let k_final = if accepted { k1 } else { k0 };
                energies.push(-lp_curr + k_final);
            }
        }

        *chain_ebfmi = compute_e_bfmi(&energies);
    }

    let total_committed_steps = cfg.n_chains * total_steps_per_chain;
    let post_warmup_observations = vec![(1_usize, 1_usize); cfg.n_chains * cfg.n_draws];
    let prefix_survival = compute_variable_window_straggler_telemetry(&post_warmup_observations)?;

    let diagnostics = compute_chain_diagnostics(
        &draws_col_major,
        cfg.n_draws,
        cfg.n_chains,
        dim,
        e_bfmi,
        n_divergent,
    );
    let archive = ChainDrawsArchive::new(
        cfg.n_draws,
        cfg.n_chains,
        dim,
        descriptor.param_names,
        Arc::from(draws_col_major.into_boxed_slice()),
        None,
    )
    .map_err(|e| SpeculativeHmcError::ResultBuild {
        detail: e.to_string(),
    })?;

    let provenance = RunProvenance {
        method_name: "Sequential-Surrogate-Proposal-Exact-HMC".to_owned(),
        oracle_name: descriptor.name,
        device_profile: device.profile,
        execution_precision: ExecutionPrecision::Fp64,
        rng_spec: RNG_SPEC_ID.to_owned(),
        root_seed: cfg.seed,
        gil_bound: false,
        notes: vec!["sequential_reference=true".to_owned()],
    };

    let result = InferenceResult::new(
        provenance,
        GuaranteeLevel::ExactReplay,
        ResultPayload::ChainDraws {
            data: archive,
            diagnostics,
        },
    )
    .map_err(|e| SpeculativeHmcError::ResultBuild {
        detail: e.to_string(),
    })?;

    Ok(SpeculativeHmcOutput {
        result,
        telemetry: SpeculativeHmcTelemetry {
            n_batches: total_committed_steps,
            total_speculative_evals: total_committed_steps,
            total_committed_steps,
            total_accepted_steps,
            total_disagreements: 0,
            mean_committed_per_batch: 1.0,
            prefix_survival,
        },
    })
}
