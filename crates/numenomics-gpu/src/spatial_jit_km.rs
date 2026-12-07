//! Paper 02: Reversible Spatial-JIT Krylov–Magnus Mixed-Precision HMC.
//!
//! Implements the exact 3-tier reversible cascade over phase space
//! `R^{2d} = F_1 \sqcup F_2 \sqcup S`:
//! - **Tier 1 (`F_1`)**: Deterministic low-precision (`bf16` or `fp32`) force evaluations
//!   with strict `fp64` canonical state accumulation and `fp64` endpoint energy evaluation.
//! - **Tier 2 (`F_2`)**: Full `fp64` leapfrog with lower-tier reverse-membership check
//!   (`w = F(z') \notin F_1`).
//! - **Tier 3 (`S`)**: Midpoint-targeted auxiliary-anchor Shifted Krylov–Magnus exponential
//!   integrator in `fp64` (CGS-reorthogonalized Lanczos HVPs, exact harmonic modal rotation,
//!   and smooth residual kicks), including both the reverse tier-membership involution check
//!   (`w \in S`) and the explicit auxiliary-anchor proposal-density ratio
//!   `log r(a | q', -p') - log r(a | q, p)` in the Metropolis–Hastings acceptance ratio.

use std::sync::Arc;

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    DensityOracle, EvalOutcome, GradEvaluator, HvpEvaluator, OracleError,
};
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision, LowPrecision};
use numenomics_core::result::{
    ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResultPayload, RhatStatus, RunProvenance,
};
use numenomics_core::rng::{PhaseDomain, RNG_SPEC_ID, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::device::{
    Bf16Mode, GpuError, PrecisionPolicy, round_f64_to_low_precision, validate_precision_contract,
};

/// Errors returned by Paper 02 Spatial-JIT Krylov–Magnus HMC.
#[derive(Clone, Debug, Error)]
pub enum SpatialJitKmError {
    /// Hardware precision-contract violation (ADR-0002).
    #[error(transparent)]
    Gpu(#[from] GpuError),
    /// Target Oracle evaluation failure.
    #[error(transparent)]
    Oracle(#[from] OracleError),
    /// Invalid sampler configuration.
    #[error("invalid Spatial-JIT KM configuration: {detail}")]
    InvalidConfig {
        /// Human-readable reason.
        detail: String,
    },
    /// Initial state lies outside target support or has non-finite log-density / gradient.
    #[error("initial state for chain {chain_id} lies outside target support")]
    InitialStateOutsideSupport {
        /// Zero-based chain index.
        chain_id: usize,
    },
    /// Archive/result construction failure.
    #[error("result construction error: {detail}")]
    ResultBuild {
        /// Human-readable reason.
        detail: String,
    },
}

/// Phase-space tier in the 3-tier Spatial-JIT Krylov–Magnus cascade.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpatialTier {
    /// Tier 1 (`F_1`): Low-precision force (`bf16`/`fp32`) + `fp64` state leapfrog.
    Tier1FastMixed,
    /// Tier 2 (`F_2`): Full `fp64` leapfrog.
    Tier2MidFp64,
    /// Tier 3 (`S`): Auxiliary-anchor Shifted Krylov–Magnus exponential integrator in `fp64`.
    Tier3StiffKrylovMagnus,
}

/// Frozen Phase-2 configuration for Spatial-JIT Krylov–Magnus Mixed-Precision HMC.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialJitKmConfig {
    /// Number of independent Markov chains (`>= 1`).
    pub n_chains: usize,
    /// Number of warmup transitions per chain.
    pub n_warmup: usize,
    /// Number of post-warmup production draws per chain (`>= 1`).
    pub n_draws: usize,
    /// Root seed for `Philox-4x32-10`.
    pub seed: u64,
    /// Low-precision draft format for Tier 1 forces (`Bf16` or `Fp32`).
    pub draft_precision: LowPrecision,
    /// Hardware vs deterministic software emulation policy for `Bf16`.
    pub bf16_mode: Bf16Mode,
    /// Tier 1 (`F_1`) leapfrog step size `h_fast`.
    pub h_fast: f64,
    /// Tier 1 (`F_1`) leapfrog substeps `n_fast`.
    pub n_fast: usize,
    /// Tier 2 (`F_2`) leapfrog step size `h_mid`.
    pub h_mid: f64,
    /// Tier 2 (`F_2`) leapfrog substeps `n_mid`.
    pub n_mid: usize,
    /// Tier 3 (`S`) Krylov–Magnus step size `h_stiff`.
    pub h_stiff: f64,
    /// Tier 3 (`S`) Krylov–Magnus substeps `n_stiff`.
    pub n_stiff: usize,
    /// Lanczos Krylov subspace rank `m` (`>= 1`).
    pub krylov_rank: usize,
    /// Tier 1 curvature threshold `tau_1`.
    pub tau_1: f64,
    /// Tier 2 curvature threshold `tau_2 >= tau_1`.
    pub tau_2: f64,
    /// Tier 1 energy-error admission bound `Delta H_1`.
    pub delta_h_1: f64,
    /// Tier 2 energy-error admission bound `Delta H_2`.
    pub delta_h_2: f64,
    /// Tier 3 auxiliary-anchor isotropic whitened width `sigma_a > 0`.
    pub anchor_sigma: f64,
    /// Ornstein–Uhlenbeck partial momentum refreshment persistence `rho in [0, 1)`.
    pub ou_rho: f64,
    /// Optional diagonal mass inverse square root `s = M^{-1/2}` (defaults to all `1.0`).
    pub inv_mass_sqrt: Option<Vec<f64>>,
    /// If `true`, explicitly verify Tier 1 reverse membership `w_1 in F_1` in IEEE-754 `f64`
    /// (protects against rare `bf16` quantization-cell boundary flips).
    pub strict_tier1_reverse_check: bool,
    /// Optional explicit initial positions per chain (`len == n_chains`, each of length `dim`).
    pub initial_positions: Option<Vec<Vec<f64>>>,
}

impl Default for SpatialJitKmConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 100,
            n_draws: 400,
            seed: 42,
            draft_precision: LowPrecision::Bf16,
            bf16_mode: Bf16Mode::SoftwareEmulation,
            h_fast: 0.15,
            n_fast: 4,
            h_mid: 0.10,
            n_mid: 4,
            h_stiff: 0.15,
            n_stiff: 4,
            krylov_rank: 4,
            tau_1: 10.0,
            tau_2: 80.0,
            delta_h_1: 0.5,
            delta_h_2: 1.0,
            anchor_sigma: 0.75,
            ou_rho: 0.0,
            inv_mass_sqrt: None,
            strict_tier1_reverse_check: true,
            initial_positions: None,
        }
    }
}

impl SpatialJitKmConfig {
    /// Return the ADR-0002 [`PrecisionPolicy`] implied by this configuration.
    #[must_use]
    pub const fn precision_policy(&self) -> PrecisionPolicy {
        PrecisionPolicy {
            execution_precision: ExecutionPrecision::MixedDraftFp64Verify {
                draft: self.draft_precision,
            },
            bf16_mode: self.bf16_mode,
        }
    }

    fn validate(&self, dim: usize) -> Result<(), SpatialJitKmError> {
        if self.n_chains == 0 || self.n_draws == 0 {
            return Err(SpatialJitKmError::InvalidConfig {
                detail: "n_chains and n_draws must both be >= 1".to_owned(),
            });
        }
        if self.n_fast == 0 || self.n_mid == 0 || self.n_stiff == 0 || self.krylov_rank == 0 {
            return Err(SpatialJitKmError::InvalidConfig {
                detail: "n_fast, n_mid, n_stiff, and krylov_rank must all be >= 1".to_owned(),
            });
        }
        if !(self.h_fast > 0.0 && self.h_mid > 0.0 && self.h_stiff > 0.0) {
            return Err(SpatialJitKmError::InvalidConfig {
                detail: "step sizes h_fast, h_mid, h_stiff must be > 0".to_owned(),
            });
        }
        if !(self.anchor_sigma > 0.0 && self.anchor_sigma.is_finite()) {
            return Err(SpatialJitKmError::InvalidConfig {
                detail: "anchor_sigma must be finite and > 0".to_owned(),
            });
        }
        if !(0.0..1.0).contains(&self.ou_rho) {
            return Err(SpatialJitKmError::InvalidConfig {
                detail: "ou_rho must lie in [0.0, 1.0)".to_owned(),
            });
        }
        if self.tau_1 < 0.0 || self.tau_2 < self.tau_1 {
            return Err(SpatialJitKmError::InvalidConfig {
                detail: "curvature thresholds must satisfy 0 <= tau_1 <= tau_2".to_owned(),
            });
        }
        if let Some(ref s) = self.inv_mass_sqrt
            && (s.len() != dim || s.iter().any(|&v| !(v > 0.0 && v.is_finite())))
        {
            return Err(SpatialJitKmError::InvalidConfig {
                detail: "inv_mass_sqrt must have length dim with finite positive entries"
                    .to_owned(),
            });
        }
        if let Some(ref init) = self.initial_positions
            && (init.len() != self.n_chains || init.iter().any(|v| v.len() != dim))
        {
            return Err(SpatialJitKmError::InvalidConfig {
                detail: "initial_positions must have n_chains vectors of length dim".to_owned(),
            });
        }
        Ok(())
    }
}

/// Detailed outcome of a single Spatial-JIT Krylov–Magnus transition step.
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialJitStepOutcome {
    /// Tier selected for the forward proposal `z -> z'`.
    pub forward_tier: SpatialTier,
    /// Tier to which the time-reversed endpoint `w = F(z') = (q', -p')` maps.
    pub reverse_tier: SpatialTier,
    /// `true` iff `reverse_tier == forward_tier` (involution tier closure satisfied).
    pub reverse_tier_matched: bool,
    /// Explicit auxiliary-anchor proposal log-density ratio `log r(a | w) - log r(a | z)`.
    /// Always `0.0` for Tiers 1 and 2; evaluated explicitly for Tier 3.
    pub log_anchor_ratio: f64,
    /// Final Metropolis–Hastings log acceptance ratio (`-inf` on reverse-tier bounce).
    pub log_accept_ratio: f64,
    /// Whether the proposal was accepted.
    pub accepted: bool,
    /// Next position `q_next` (`fp64`).
    pub q_next: Vec<f64>,
    /// Next momentum `p_next` (`fp64`, post-OU refreshment).
    pub p_next: Vec<f64>,
}

/// Aggregated post-warmup telemetry for a Spatial-JIT Krylov–Magnus run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpatialJitKmTelemetry {
    /// Post-warmup transitions routed to Tier 1 (`bf16`/`fp32` fast leapfrog).
    pub tier1_steps: u64,
    /// Post-warmup transitions routed to Tier 2 (`fp64` mid leapfrog).
    pub tier2_steps: u64,
    /// Post-warmup transitions routed to Tier 3 (`fp64` Krylov–Magnus).
    pub tier3_steps: u64,
    /// Transitions immediately rejected due to reverse tier-membership mismatch (`tau(w) != tau(z)`).
    pub reverse_tier_rejections: u64,
    /// Total accepted post-warmup transitions.
    pub accepted_steps: u64,
    /// Total post-warmup transitions.
    pub total_steps: u64,
}

/// Output of [`run_spatial_jit_km`], pairing canonical [`InferenceResult`] with tier telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialJitKmOutput {
    /// Canonical `ChainDraws` inference result with `rank_split_rhat` and `bulk_tail_ess`.
    pub result: InferenceResult,
    /// Post-warmup tier routing and reverse-check telemetry.
    pub telemetry: SpatialJitKmTelemetry,
}

// ============================================================================
// Core Mathematical Primitives (Exact FP64 Hamiltonian, Low-P Forces, Lanczos KM)
// ============================================================================

#[inline]
fn kinetic_energy(p: &[f64], s: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&pi, &si) in p.iter().zip(s.iter()) {
        let sp = si * pi;
        sum += sp * sp;
    }
    0.5 * sum
}

#[inline]
fn all_finite(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

#[inline]
fn clamp_log_accept_ratio(raw: f64) -> f64 {
    if raw.is_nan() {
        f64::NEG_INFINITY
    } else {
        raw.min(0.0)
    }
}

/// Evaluate exact `fp64` Hamiltonian `H(q, p) = -log_density(q) + 0.5 * ||s * p||^2`.
fn eval_hamiltonian_fp64<E: GradEvaluator>(
    eval: &mut E,
    q: &[f64],
    p: &[f64],
    s: &[f64],
) -> Result<Option<f64>, OracleError> {
    if !all_finite(q) || !all_finite(p) {
        return Ok(None);
    }
    match eval.log_density(q)? {
        EvalOutcome::Finite(lp) if lp.is_finite() => {
            let h = -lp + kinetic_energy(p, s);
            Ok(h.is_finite().then_some(h))
        }
        EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => Ok(None),
    }
}

/// Evaluate deterministic low-precision potential gradient `g_lp(q) = quant(grad U(quant(q)))`.
fn eval_grad_u_low_precision<E: GradEvaluator>(
    eval: &mut E,
    q: &[f64],
    draft: LowPrecision,
    q_quant: &mut [f64],
    grad_u_out: &mut [f64],
) -> Result<bool, OracleError> {
    for (dst, &x) in q_quant.iter_mut().zip(q.iter()) {
        *dst = round_f64_to_low_precision(x, draft);
    }
    if !all_finite(q_quant) {
        return Ok(false);
    }
    match eval.log_density_grad(q_quant, grad_u_out)? {
        EvalOutcome::Finite(lp) if lp.is_finite() => {
            for g in grad_u_out.iter_mut() {
                // grad_u = -grad(log_density), quantized deterministically
                let val = round_f64_to_low_precision(-(*g), draft);
                if !val.is_finite() {
                    return Ok(false);
                }
                *g = val;
            }
            Ok(true)
        }
        EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => Ok(false),
    }
}

/// Evaluate exact `fp64` potential gradient `grad U(q) = -grad(log_density(q))`.
fn eval_grad_u_fp64<E: GradEvaluator>(
    eval: &mut E,
    q: &[f64],
    grad_u_out: &mut [f64],
) -> Result<bool, OracleError> {
    if !all_finite(q) {
        return Ok(false);
    }
    match eval.log_density_grad(q, grad_u_out)? {
        EvalOutcome::Finite(lp) if lp.is_finite() => {
            for g in grad_u_out.iter_mut() {
                *g = -(*g);
                if !g.is_finite() {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => Ok(false),
    }
}

/// Reusable per-chain scratch buffers eliminating per-step allocations in curvature probes
/// and leapfrog integrators.
struct SpatialJitScratch {
    q_quant: Vec<f64>,
    grad_u: Vec<f64>,
    g_tilde: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    hvp_logp: Vec<f64>,
}

impl SpatialJitScratch {
    fn new(dim: usize) -> Self {
        Self {
            q_quant: vec![0.0; dim],
            grad_u: vec![0.0; dim],
            g_tilde: vec![0.0; dim],
            u: vec![0.0; dim],
            v: vec![0.0; dim],
            hvp_logp: vec![0.0; dim],
        }
    }
}

/// Position-only 1-HVP Rayleigh-quotient curvature proxy `sigma_curv(q)` (Paper 02 Eq. 3),
/// reusing caller-provided scratch buffers.
fn eval_curvature_proxy_with_scratch<E: HvpEvaluator>(
    eval: &mut E,
    q: &[f64],
    s: &[f64],
    draft: LowPrecision,
    scratch: &mut SpatialJitScratch,
) -> Result<f64, OracleError> {
    let dim = q.len();
    if !eval_grad_u_low_precision(eval, q, draft, &mut scratch.q_quant, &mut scratch.grad_u)? {
        return Ok(f64::INFINITY);
    }

    let mut norm_sq = 0.0;
    for ((&s_i, &g_i), gt_slot) in s
        .iter()
        .zip(&scratch.grad_u)
        .zip(&mut scratch.g_tilde)
        .take(dim)
    {
        let gt = s_i * g_i;
        *gt_slot = gt;
        norm_sq += gt * gt;
    }
    if !norm_sq.is_finite() {
        return Ok(f64::INFINITY);
    }

    let denom = (norm_sq + 1e-12).sqrt();
    if norm_sq <= 1e-24 {
        // Near a mode where gradient vanishes, probe along e_0 so curvature is still measured.
        scratch.u.fill(0.0);
        scratch.v.fill(0.0);
        scratch.u[0] = 1.0;
        scratch.v[0] = s[0];
    } else {
        for ((&gt_i, &s_i), (u_slot, v_slot)) in scratch
            .g_tilde
            .iter()
            .zip(s)
            .zip(scratch.u.iter_mut().zip(&mut scratch.v))
            .take(dim)
        {
            let ui = gt_i / denom;
            *u_slot = ui;
            *v_slot = s_i * ui;
        }
    }

    match eval.log_density_hvp(&scratch.q_quant, &scratch.v, &mut scratch.hvp_logp)? {
        EvalOutcome::Finite(lp) if lp.is_finite() => {
            let mut rayleigh = 0.0;
            for ((&u_i, &s_i), &hvp_i) in scratch.u.iter().zip(s).zip(&scratch.hvp_logp).take(dim) {
                // H_U * v = -hvp_logp
                let hv_u = -hvp_i;
                if !hv_u.is_finite() {
                    return Ok(f64::INFINITY);
                }
                rayleigh += u_i * (s_i * hv_u);
            }
            if rayleigh.is_finite() {
                Ok(rayleigh.abs())
            } else {
                Ok(f64::INFINITY)
            }
        }
        EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => Ok(f64::INFINITY),
    }
}

/// Position-only 1-HVP Rayleigh-quotient curvature proxy `sigma_curv(q)` (Paper 02 Eq. 3).
///
/// Strictly independent of momentum `p`, hence strictly `F`-invariant (`sigma(q) == sigma(F(z)_q)`).
///
/// # Errors
/// Returns [`OracleError`] only on fatal evaluator failures; outside-support or non-finite
/// probes map to `f64::INFINITY`.
pub fn eval_curvature_proxy<E: HvpEvaluator>(
    eval: &mut E,
    q: &[f64],
    s: &[f64],
    draft: LowPrecision,
) -> Result<f64, OracleError> {
    let dim = eval.dim();
    if dim == 0 {
        return Err(OracleError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    if q.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: q.len(),
        });
    }
    if s.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: s.len(),
        });
    }
    let mut scratch = SpatialJitScratch::new(dim);
    eval_curvature_proxy_with_scratch(eval, q, s, draft, &mut scratch)
}

type PhaseState = (Vec<f64>, Vec<f64>);
type TierAdmission = (Vec<f64>, Vec<f64>, f64, f64);

/// Tier 1: Mixed-precision velocity Verlet (`bf16`/`fp32` forces, strict `fp64` canonical state).
///
/// Reuses the endpoint gradient of step `k` as the opening gradient of step `k + 1`
/// (`n_steps + 1` gradient evaluations instead of `2 * n_steps`) while preserving exact
/// half-step rounding and time-reversibility.
#[allow(clippy::too_many_arguments)]
fn integrate_leapfrog_mixed<E: GradEvaluator>(
    eval: &mut E,
    q_init: &[f64],
    p_init: &[f64],
    s: &[f64],
    h: f64,
    n_steps: usize,
    draft: LowPrecision,
    scratch: &mut SpatialJitScratch,
) -> Result<Option<PhaseState>, OracleError> {
    let dim = q_init.len();
    let mut q = q_init.to_vec();
    let mut p = p_init.to_vec();
    if n_steps == 0 {
        return Ok(Some((q, p)));
    }

    if !eval_grad_u_low_precision(eval, &q, draft, &mut scratch.q_quant, &mut scratch.grad_u)? {
        return Ok(None);
    }

    for _ in 0..n_steps {
        for (p_i, &g_i) in p.iter_mut().zip(&scratch.grad_u).take(dim) {
            *p_i -= 0.5 * h * g_i;
        }
        for i in 0..dim {
            q[i] += h * (s[i] * s[i]) * p[i];
        }
        if !eval_grad_u_low_precision(eval, &q, draft, &mut scratch.q_quant, &mut scratch.grad_u)? {
            return Ok(None);
        }
        for (p_i, &g_i) in p.iter_mut().zip(&scratch.grad_u).take(dim) {
            *p_i -= 0.5 * h * g_i;
        }
        if !all_finite(&q) || !all_finite(&p) {
            return Ok(None);
        }
    }
    Ok(Some((q, p)))
}

/// Tier 2: Full `fp64` velocity Verlet integrator.
///
/// Reuses the endpoint gradient of step `k` as the opening gradient of step `k + 1`
/// (`n_steps + 1` gradient evaluations instead of `2 * n_steps`) while preserving exact
/// half-step rounding and time-reversibility.
#[allow(clippy::too_many_arguments)]
fn integrate_leapfrog_fp64<E: GradEvaluator>(
    eval: &mut E,
    q_init: &[f64],
    p_init: &[f64],
    s: &[f64],
    h: f64,
    n_steps: usize,
    scratch: &mut SpatialJitScratch,
) -> Result<Option<PhaseState>, OracleError> {
    let dim = q_init.len();
    let mut q = q_init.to_vec();
    let mut p = p_init.to_vec();
    if n_steps == 0 {
        return Ok(Some((q, p)));
    }

    if !eval_grad_u_fp64(eval, &q, &mut scratch.grad_u)? {
        return Ok(None);
    }

    for _ in 0..n_steps {
        for (p_i, &g_i) in p.iter_mut().zip(&scratch.grad_u).take(dim) {
            *p_i -= 0.5 * h * g_i;
        }
        for i in 0..dim {
            q[i] += h * (s[i] * s[i]) * p[i];
        }
        if !eval_grad_u_fp64(eval, &q, &mut scratch.grad_u)? {
            return Ok(None);
        }
        for (p_i, &g_i) in p.iter_mut().zip(&scratch.grad_u).take(dim) {
            *p_i -= 0.5 * h * g_i;
        }
        if !all_finite(&q) || !all_finite(&p) {
            return Ok(None);
        }
    }
    Ok(Some((q, p)))
}

/// Flip-antisymmetric midpoint anchor mean `mu_a(q, p)` (Paper 02 Eq. 7).
///
/// # Panics
/// Panics if `p.len() != q.len()` or `s.len() != q.len()`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn midpoint_anchor_mean(q: &[f64], p: &[f64], s: &[f64], c_a: f64) -> Vec<f64> {
    let dim = q.len();
    assert_eq!(p.len(), dim, "momentum p length must match q length");
    assert_eq!(s.len(), dim, "inv_mass_sqrt s length must match q length");
    let r_cap = 3.0 * (dim as f64).sqrt();
    let mut sp_norm_sq = 0.0;
    for i in 0..dim {
        let sp = s[i] * p[i];
        sp_norm_sq += sp * sp;
    }
    let scale = c_a / (1.0 + sp_norm_sq / (r_cap * r_cap)).sqrt();
    let mut mu = vec![0.0; dim];
    for i in 0..dim {
        mu[i] = q[i] + scale * (s[i] * s[i]) * p[i];
    }
    mu
}

/// Exact auxiliary-anchor proposal log-density ratio `log r(a | q', -p') - log r(a | q, p)`.
///
/// # Panics
/// Panics if `anchor`, `p`, `q_prop`, `p_prop`, or `s` does not have the same length as `q`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn anchor_log_density_ratio(
    anchor: &[f64],
    q: &[f64],
    p: &[f64],
    q_prop: &[f64],
    p_prop: &[f64],
    s: &[f64],
    c_a: f64,
    sigma_a: f64,
) -> f64 {
    let dim = q.len();
    assert_eq!(anchor.len(), dim, "anchor length must match q length");
    assert_eq!(p.len(), dim, "momentum p length must match q length");
    assert_eq!(q_prop.len(), dim, "q_prop length must match q length");
    assert_eq!(p_prop.len(), dim, "p_prop length must match q length");
    assert_eq!(s.len(), dim, "inv_mass_sqrt s length must match q length");
    let neg_p_prop: Vec<f64> = p_prop.iter().map(|&x| -x).collect();
    let mu_fwd = midpoint_anchor_mean(q, p, s, c_a);
    let mu_rev = midpoint_anchor_mean(q_prop, &neg_p_prop, s, c_a);

    let mut sq_fwd = 0.0;
    let mut sq_rev = 0.0;
    for i in 0..q.len() {
        let df = (anchor[i] - mu_fwd[i]) / s[i];
        let dr = (anchor[i] - mu_rev[i]) / s[i];
        sq_fwd += df * df;
        sq_rev += dr * dr;
    }
    -0.5 * (sq_rev - sq_fwd) / (sigma_a * sigma_a)
}

/// Pure-Rust cyclic Jacobi symmetric eigensolver for small `r x r` Lanczos tridiagonal matrices.
///
/// Returns `(eigenvalues, eigenvectors_row_major)` where column `j` of `U` (accessed as
/// `u[k * r + j]`) is the `j`-th orthonormal eigenvector.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn jacobi_symmetric_eig(matrix: &[f64], r: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = matrix.to_vec();
    let mut u = vec![0.0; r * r];
    for i in 0..r {
        u[i * r + i] = 1.0;
    }
    if r <= 1 {
        let vals = if r == 1 { vec![a[0]] } else { Vec::new() };
        return (vals, u);
    }

    let max_sweeps = 60 * r * r;
    for _ in 0..max_sweeps {
        // Find largest off-diagonal entry.
        let mut p_idx = 0;
        let mut q_idx = 1;
        let mut max_off = 0.0_f64;
        for i in 0..r {
            for j in (i + 1)..r {
                let val = a[i * r + j].abs();
                if val > max_off {
                    max_off = val;
                    p_idx = i;
                    q_idx = j;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }

        let app = a[p_idx * r + p_idx];
        let aqq = a[q_idx * r + q_idx];
        let apq = a[p_idx * r + q_idx];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + tau.hypot(1.0))
        } else {
            -1.0 / (-tau + tau.hypot(1.0))
        };
        let c = 1.0 / t.hypot(1.0);
        let s = t * c;

        a[p_idx * r + p_idx] = app - t * apq;
        a[q_idx * r + q_idx] = aqq + t * apq;
        a[p_idx * r + q_idx] = 0.0;
        a[q_idx * r + p_idx] = 0.0;

        for k in 0..r {
            if k != p_idx && k != q_idx {
                let akp = a[k * r + p_idx];
                let akq = a[k * r + q_idx];
                let new_kp = c * akp - s * akq;
                let new_kq = s * akp + c * akq;
                a[k * r + p_idx] = new_kp;
                a[p_idx * r + k] = new_kp;
                a[k * r + q_idx] = new_kq;
                a[q_idx * r + k] = new_kq;
            }
        }

        for k in 0..r {
            let ukp = u[k * r + p_idx];
            let ukq = u[k * r + q_idx];
            u[k * r + p_idx] = c * ukp - s * ukq;
            u[k * r + q_idx] = s * ukp + c * ukq;
        }
    }

    let eigvals: Vec<f64> = (0..r).map(|i| a[i * r + i]).collect();
    (eigvals, u)
}

/// Active positive-curvature modal operator built by CGS-reorthogonalized Lanczos at frozen anchor `a`.
struct LanczosModalOperator {
    /// Orthonormal Ritz vectors `w_j` for active modes `j in I_+`.
    ritz_vectors: Vec<Vec<f64>>,
    /// Active angular frequencies `omega_j > 1e-3`.
    omegas: Vec<f64>,
    /// Modal equilibrium shifts `d_j = (w_j^T g_tilde_0) / omega_j^2`.
    shifts: Vec<f64>,
    /// Projected linear force `g_parallel = sum_{j in I_+} (w_j^T g_tilde_0) w_j`.
    g_parallel: Vec<f64>,
}

impl LanczosModalOperator {
    #[allow(clippy::too_many_lines)]
    fn build<E: HvpEvaluator>(
        eval: &mut E,
        anchor: &[f64],
        s: &[f64],
        krylov_rank: usize,
    ) -> Result<Self, OracleError> {
        let dim = anchor.len();
        let m = krylov_rank.min(dim).max(1);

        let mut grad_u_a = vec![0.0; dim];
        let grad_ok = eval_grad_u_fp64(eval, anchor, &mut grad_u_a)?;
        let mut g_tilde_0 = vec![0.0; dim];
        if grad_ok {
            for i in 0..dim {
                let val = s[i] * grad_u_a[i];
                g_tilde_0[i] = if val.is_finite() { val } else { 0.0 };
            }
        }

        let g_norm = g_tilde_0.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut v1 = vec![0.0; dim];
        if g_norm > 1e-12 && g_norm.is_finite() {
            for i in 0..dim {
                v1[i] = g_tilde_0[i] / g_norm;
            }
        } else {
            v1[0] = 1.0;
        }

        let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut alpha = vec![0.0; m];
        let mut beta = vec![0.0; m];
        q_basis.push(v1);

        let mut hv_scratch = vec![0.0; dim];
        let mut sv_scratch = vec![0.0; dim];
        let mut rank = 0;

        for j in 0..m {
            rank = j + 1;
            let qj = &q_basis[j];
            for i in 0..dim {
                sv_scratch[i] = s[i] * qj[i];
            }

            let mut w = vec![0.0; dim];
            if let EvalOutcome::Finite(lp) =
                eval.log_density_hvp(anchor, &sv_scratch, &mut hv_scratch)?
                && lp.is_finite()
            {
                for i in 0..dim {
                    let val = s[i] * (-hv_scratch[i]);
                    w[i] = if val.is_finite() { val } else { 0.0 };
                }
            }

            let aj: f64 = qj.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
            alpha[j] = aj;

            // Classical Gram-Schmidt reorthogonalization against all prior basis vectors.
            for qk in &q_basis {
                let proj: f64 = qk.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
                for i in 0..dim {
                    w[i] -= proj * qk[i];
                }
            }
            // Second CGS pass for numerical orthogonality.
            for qk in &q_basis {
                let proj: f64 = qk.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
                for i in 0..dim {
                    w[i] -= proj * qk[i];
                }
            }

            let bj = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if j + 1 < m {
                if bj <= 1e-10 || !bj.is_finite() {
                    break;
                }
                beta[j] = bj;
                for wi in &mut w {
                    *wi /= bj;
                }
                q_basis.push(w);
            }
        }

        // Assemble dense symmetric tridiagonal matrix T_r.
        let mut t_mat = vec![0.0; rank * rank];
        for j in 0..rank {
            t_mat[j * rank + j] = alpha[j];
            if j + 1 < rank {
                t_mat[j * rank + (j + 1)] = beta[j];
                t_mat[(j + 1) * rank + j] = beta[j];
            }
        }

        let (eigvals, u_mat) = jacobi_symmetric_eig(&t_mat, rank);

        let mut ritz_vectors = Vec::new();
        let mut omegas = Vec::new();
        let mut shifts = Vec::new();
        let mut g_parallel = vec![0.0; dim];

        for (j, &raw_lam) in eigvals.iter().enumerate() {
            let lam = raw_lam.clamp(0.0, 1e8);
            let omega = lam.sqrt();
            if omega <= 1e-3 {
                continue;
            }
            let mut w_j = vec![0.0; dim];
            for (k, qk) in q_basis.iter().enumerate().take(rank) {
                let ukj = u_mat[k * rank + j];
                for i in 0..dim {
                    w_j[i] += ukj * qk[i];
                }
            }
            let g_hat: f64 = w_j.iter().zip(g_tilde_0.iter()).map(|(a, b)| a * b).sum();
            let d_j = g_hat / (omega * omega);
            for i in 0..dim {
                g_parallel[i] += g_hat * w_j[i];
            }
            ritz_vectors.push(w_j);
            omegas.push(omega);
            shifts.push(d_j);
        }

        Ok(Self {
            ritz_vectors,
            omegas,
            shifts,
            g_parallel,
        })
    }

    /// Evaluate smooth residual gradient `grad_{q_tilde} R(q_tilde; a)`.
    fn eval_residual_grad<E: GradEvaluator>(
        &self,
        eval: &mut E,
        anchor: &[f64],
        s: &[f64],
        q_tilde: &[f64],
        res_out: &mut [f64],
    ) -> Result<bool, OracleError> {
        let dim = anchor.len();
        let mut q = vec![0.0; dim];
        for i in 0..dim {
            q[i] = anchor[i] + s[i] * q_tilde[i];
        }
        let mut grad_u = vec![0.0; dim];
        if !eval_grad_u_fp64(eval, &q, &mut grad_u)? {
            return Ok(false);
        }

        for i in 0..dim {
            res_out[i] = s[i] * grad_u[i] - self.g_parallel[i];
        }
        for (w_j, &omega) in self.ritz_vectors.iter().zip(self.omegas.iter()) {
            let proj: f64 = w_j.iter().zip(q_tilde.iter()).map(|(a, b)| a * b).sum();
            let coeff = omega * omega * proj;
            for i in 0..dim {
                res_out[i] -= coeff * w_j[i];
            }
        }
        Ok(all_finite(res_out))
    }

    /// Exact analytical exponential flow `exp(h * L_{H_0})` in whitened coordinates.
    #[allow(clippy::similar_names)]
    fn exact_harmonic_flow(&self, q_tilde: &mut [f64], p_tilde: &mut [f64], h: f64) {
        let dim = q_tilde.len();
        let mut q_perp = q_tilde.to_vec();
        let mut p_perp = p_tilde.to_vec();

        let mut cq_new = Vec::with_capacity(self.omegas.len());
        let mut cp_new = Vec::with_capacity(self.omegas.len());

        for ((w_j, &omega), &d_j) in self
            .ritz_vectors
            .iter()
            .zip(self.omegas.iter())
            .zip(self.shifts.iter())
        {
            let cq: f64 = w_j.iter().zip(q_tilde.iter()).map(|(a, b)| a * b).sum();
            let cp: f64 = w_j.iter().zip(p_tilde.iter()).map(|(a, b)| a * b).sum();
            for i in 0..dim {
                q_perp[i] -= cq * w_j[i];
                p_perp[i] -= cp * w_j[i];
            }
            let (sin_wh, cos_wh) = (omega * h).sin_cos();
            let shifted = cq + d_j;
            let cq_next = -d_j + shifted * cos_wh + (cp / omega) * sin_wh;
            let cp_next = -omega * shifted * sin_wh + cp * cos_wh;
            cq_new.push(cq_next);
            cp_new.push(cp_next);
        }

        // Free drift on orthogonal complement + reassembly of rotated active modes.
        for i in 0..dim {
            q_tilde[i] = q_perp[i] + h * p_perp[i];
            p_tilde[i] = p_perp[i];
        }
        for ((w_j, &cq_next), &cp_next) in self
            .ritz_vectors
            .iter()
            .zip(cq_new.iter())
            .zip(cp_new.iter())
        {
            for i in 0..dim {
                q_tilde[i] += cq_next * w_j[i];
                p_tilde[i] += cp_next * w_j[i];
            }
        }
    }
}

/// Tier 3: Auxiliary-anchor Shifted Krylov–Magnus Strang-splitting integrator in `fp64`.
#[allow(clippy::too_many_arguments)]
fn integrate_krylov_magnus<E: HvpEvaluator>(
    eval: &mut E,
    q_init: &[f64],
    p_init: &[f64],
    anchor: &[f64],
    s: &[f64],
    h: f64,
    n_steps: usize,
    krylov_rank: usize,
) -> Result<Option<PhaseState>, OracleError> {
    let dim = q_init.len();
    let op = LanczosModalOperator::build(eval, anchor, s, krylov_rank)?;

    let mut q_tilde: Vec<f64> = (0..dim).map(|i| (q_init[i] - anchor[i]) / s[i]).collect();
    let mut p_tilde: Vec<f64> = (0..dim).map(|i| s[i] * p_init[i]).collect();
    let mut res_grad = vec![0.0; dim];

    for _ in 0..n_steps {
        if !op.eval_residual_grad(eval, anchor, s, &q_tilde, &mut res_grad)? {
            return Ok(None);
        }
        for i in 0..dim {
            p_tilde[i] -= 0.5 * h * res_grad[i];
        }

        op.exact_harmonic_flow(&mut q_tilde, &mut p_tilde, h);

        if !op.eval_residual_grad(eval, anchor, s, &q_tilde, &mut res_grad)? {
            return Ok(None);
        }
        for i in 0..dim {
            p_tilde[i] -= 0.5 * h * res_grad[i];
        }
        if !all_finite(&q_tilde) || !all_finite(&p_tilde) {
            return Ok(None);
        }
    }

    let q_out: Vec<f64> = (0..dim).map(|i| anchor[i] + s[i] * q_tilde[i]).collect();
    let p_out: Vec<f64> = (0..dim).map(|i| p_tilde[i] / s[i]).collect();
    if all_finite(&q_out) && all_finite(&p_out) {
        Ok(Some((q_out, p_out)))
    } else {
        Ok(None)
    }
}

/// Check whether phase-space state `(q, p)` is admitted into Tier 1 (`F_1`).
#[allow(clippy::too_many_arguments)]
fn check_tier1_admission<E: HvpEvaluator>(
    eval: &mut E,
    q: &[f64],
    p: &[f64],
    h0: f64,
    sigma0: f64,
    s: &[f64],
    cfg: &SpatialJitKmConfig,
    scratch: &mut SpatialJitScratch,
) -> Result<Option<TierAdmission>, OracleError> {
    if sigma0 > cfg.tau_1 {
        return Ok(None);
    }
    let Some((q1, p1)) = integrate_leapfrog_mixed(
        eval,
        q,
        p,
        s,
        cfg.h_fast,
        cfg.n_fast,
        cfg.draft_precision,
        scratch,
    )?
    else {
        return Ok(None);
    };
    let Some(h1) = eval_hamiltonian_fp64(eval, &q1, &p1, s)? else {
        return Ok(None);
    };
    let sigma1 = eval_curvature_proxy_with_scratch(eval, &q1, s, cfg.draft_precision, scratch)?;
    if sigma1 <= cfg.tau_1 && (h1 - h0).abs() <= cfg.delta_h_1 {
        Ok(Some((q1, p1, h1, sigma1)))
    } else {
        Ok(None)
    }
}

/// Check whether phase-space state `(q, p)` is admitted into Tier 2 (`F_2`, assuming `not F_1`).
#[allow(clippy::too_many_arguments)]
fn check_tier2_admission<E: HvpEvaluator>(
    eval: &mut E,
    q: &[f64],
    p: &[f64],
    h0: f64,
    sigma0: f64,
    s: &[f64],
    cfg: &SpatialJitKmConfig,
    scratch: &mut SpatialJitScratch,
) -> Result<Option<TierAdmission>, OracleError> {
    if sigma0 > cfg.tau_2 {
        return Ok(None);
    }
    let Some((q2, p2)) = integrate_leapfrog_fp64(eval, q, p, s, cfg.h_mid, cfg.n_mid, scratch)?
    else {
        return Ok(None);
    };
    let Some(h2) = eval_hamiltonian_fp64(eval, &q2, &p2, s)? else {
        return Ok(None);
    };
    let sigma2 = eval_curvature_proxy_with_scratch(eval, &q2, s, cfg.draft_precision, scratch)?;
    if sigma2 <= cfg.tau_2 && (h2 - h0).abs() <= cfg.delta_h_2 {
        Ok(Some((q2, p2, h2, sigma2)))
    } else {
        Ok(None)
    }
}

/// Execute a single reversible 3-tier Spatial-JIT Krylov–Magnus step (Paper 02 Algorithm 1).
///
/// Explicitly performs:
/// 1. Deterministic low-precision force evaluation on Tier 1 with `fp64` state & endpoint energy.
/// 2. Reverse tier-membership involution check on the momentum-flipped endpoint `w = (q', -p')`
///    (immediately rejecting with `log_accept_ratio = -inf` if `reverse_tier != forward_tier`).
/// 3. Explicit auxiliary-anchor proposal-density ratio `log r(a | w) - log r(a | z)` on Tier 3.
/// 4. Involutive MH accept/bounce followed by exact OU momentum refreshment.
///
/// # Errors
/// Returns [`OracleError`] on fatal target evaluation failures.
pub fn spatial_jit_km_step<E: HvpEvaluator>(
    eval: &mut E,
    q: &[f64],
    p: &[f64],
    s: &[f64],
    cfg: &SpatialJitKmConfig,
    substream: &mut Substream,
) -> Result<SpatialJitStepOutcome, OracleError> {
    let dim = eval.dim();
    if q.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: q.len(),
        });
    }
    if p.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: p.len(),
        });
    }
    if s.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: s.len(),
        });
    }
    let mut scratch = SpatialJitScratch::new(dim);
    spatial_jit_km_step_with_scratch(eval, q, p, s, cfg, substream, &mut scratch)
}

#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn spatial_jit_km_step_with_scratch<E: HvpEvaluator>(
    eval: &mut E,
    q: &[f64],
    p: &[f64],
    s: &[f64],
    cfg: &SpatialJitKmConfig,
    substream: &mut Substream,
    scratch: &mut SpatialJitScratch,
) -> Result<SpatialJitStepOutcome, OracleError> {
    let dim = q.len();
    let Some(h0) = eval_hamiltonian_fp64(eval, q, p, s)? else {
        // Current state outside support/non-finite: bounce momentum and refresh.
        let mut p_next = vec![0.0; dim];
        let noise_scale = (1.0 - cfg.ou_rho * cfg.ou_rho).sqrt();
        for i in 0..dim {
            p_next[i] = cfg.ou_rho * (-p[i]) + noise_scale * substream.normal_f64() / s[i];
        }
        return Ok(SpatialJitStepOutcome {
            forward_tier: SpatialTier::Tier3StiffKrylovMagnus,
            reverse_tier: SpatialTier::Tier3StiffKrylovMagnus,
            reverse_tier_matched: false,
            log_anchor_ratio: 0.0,
            log_accept_ratio: f64::NEG_INFINITY,
            accepted: false,
            q_next: q.to_vec(),
            p_next,
        });
    };

    let sigma0 = eval_curvature_proxy_with_scratch(eval, q, s, cfg.draft_precision, scratch)?;

    // 1. Try Tier 1 (F_1: low-precision force / fp64-state leapfrog)
    let (forward_tier, reverse_tier, q_prop, p_prop, log_anchor_ratio, log_accept_ratio) =
        if let Some((q1, p1, h1, sigma1)) =
            check_tier1_admission(eval, q, p, h0, sigma0, s, cfg, scratch)?
        {
            let neg_p1: Vec<f64> = p1.iter().map(|&x| -x).collect();
            let rev_in_t1 = if cfg.strict_tier1_reverse_check {
                check_tier1_admission(eval, &q1, &neg_p1, h1, sigma1, s, cfg, scratch)?.is_some()
            } else {
                true
            };
            if rev_in_t1 {
                (
                    SpatialTier::Tier1FastMixed,
                    SpatialTier::Tier1FastMixed,
                    q1,
                    p1,
                    0.0,
                    clamp_log_accept_ratio(h0 - h1),
                )
            } else {
                // Rare floating-point bf16-cell boundary mismatch: reject immediately.
                let rev_tier =
                    if check_tier2_admission(eval, &q1, &neg_p1, h1, sigma1, s, cfg, scratch)?
                        .is_some()
                    {
                        SpatialTier::Tier2MidFp64
                    } else {
                        SpatialTier::Tier3StiffKrylovMagnus
                    };
                (
                    SpatialTier::Tier1FastMixed,
                    rev_tier,
                    q1,
                    p1,
                    0.0,
                    f64::NEG_INFINITY,
                )
            }
        } else if let Some((q2, p2, h2, sigma2)) =
            check_tier2_admission(eval, q, p, h0, sigma0, s, cfg, scratch)?
        {
            // 2. Tier 2 (F_2: fp64 leapfrog) — re-verify BOTH exclusion from Tier 1 AND
            // Tier 2 admission (`delta_h_rev <= delta_h_2`, `sigma_rev <= tau_2`) so
            // floating-point boundary mismatches that escalate to Tier 3 are strictly rejected.
            let neg_p2: Vec<f64> = p2.iter().map(|&x| -x).collect();
            let rev_tier = if check_tier1_admission(
                eval, &q2, &neg_p2, h2, sigma2, s, cfg, scratch,
            )?
            .is_some()
            {
                SpatialTier::Tier1FastMixed
            } else if check_tier2_admission(eval, &q2, &neg_p2, h2, sigma2, s, cfg, scratch)?
                .is_some()
            {
                SpatialTier::Tier2MidFp64
            } else {
                SpatialTier::Tier3StiffKrylovMagnus
            };
            let log_alpha = if rev_tier == SpatialTier::Tier2MidFp64 {
                clamp_log_accept_ratio(h0 - h2)
            } else {
                f64::NEG_INFINITY
            };
            (SpatialTier::Tier2MidFp64, rev_tier, q2, p2, 0.0, log_alpha)
        } else {
            // 3. Tier 3 (S: Auxiliary-anchor Shifted Krylov-Magnus in fp64)
            let c_a = 0.5 * (cfg.n_stiff as f64) * cfg.h_stiff;
            let mu_a = midpoint_anchor_mean(q, p, s, c_a);
            let mut anchor = vec![0.0; dim];
            for i in 0..dim {
                anchor[i] = mu_a[i] + cfg.anchor_sigma * s[i] * substream.normal_f64();
            }

            if let Some((qs, ps)) = integrate_krylov_magnus(
                eval,
                q,
                p,
                &anchor,
                s,
                cfg.h_stiff,
                cfg.n_stiff,
                cfg.krylov_rank,
            )? && let Some(hs) = eval_hamiltonian_fp64(eval, &qs, &ps, s)?
            {
                let log_r =
                    anchor_log_density_ratio(&anchor, q, p, &qs, &ps, s, c_a, cfg.anchor_sigma);
                let neg_ps: Vec<f64> = ps.iter().map(|&x| -x).collect();
                let sigma_s =
                    eval_curvature_proxy_with_scratch(eval, &qs, s, cfg.draft_precision, scratch)?;

                // Reverse tier-membership check: w_s MUST belong to S (neither F_1 nor F_2).
                let rev_tier =
                    if check_tier1_admission(eval, &qs, &neg_ps, hs, sigma_s, s, cfg, scratch)?
                        .is_some()
                    {
                        SpatialTier::Tier1FastMixed
                    } else if check_tier2_admission(
                        eval, &qs, &neg_ps, hs, sigma_s, s, cfg, scratch,
                    )?
                    .is_some()
                    {
                        SpatialTier::Tier2MidFp64
                    } else {
                        SpatialTier::Tier3StiffKrylovMagnus
                    };

                let log_alpha =
                    if rev_tier == SpatialTier::Tier3StiffKrylovMagnus && log_r.is_finite() {
                        clamp_log_accept_ratio(h0 - hs + log_r)
                    } else {
                        f64::NEG_INFINITY
                    };
                (
                    SpatialTier::Tier3StiffKrylovMagnus,
                    rev_tier,
                    qs,
                    ps,
                    log_r,
                    log_alpha,
                )
            } else {
                (
                    SpatialTier::Tier3StiffKrylovMagnus,
                    SpatialTier::Tier3StiffKrylovMagnus,
                    q.to_vec(),
                    p.to_vec(),
                    0.0,
                    f64::NEG_INFINITY,
                )
            }
        };

    let reverse_tier_matched = forward_tier == reverse_tier;
    let u = substream.uniform_f64();
    let accepted = reverse_tier_matched && u.ln() < log_accept_ratio;

    let (q_next, p_pre_ou) = if accepted {
        (q_prop, p_prop)
    } else {
        // Involutive bounce: flip momentum on rejection (Paper 02 Algorithm 1 Step 5).
        (q.to_vec(), p.iter().map(|&x| -x).collect())
    };

    // Exact OU momentum refreshment preserving N(0, M).
    let noise_scale = (1.0 - cfg.ou_rho * cfg.ou_rho).sqrt();
    let mut p_next = vec![0.0; dim];
    for i in 0..dim {
        p_next[i] = cfg.ou_rho * p_pre_ou[i] + noise_scale * substream.normal_f64() / s[i];
    }

    Ok(SpatialJitStepOutcome {
        forward_tier,
        reverse_tier,
        reverse_tier_matched,
        log_anchor_ratio,
        log_accept_ratio,
        accepted,
        q_next,
        p_next,
    })
}

/// Run Paper 02 Reversible Spatial-JIT Krylov–Magnus Mixed-Precision HMC on `oracle` and `device`.
///
/// Enforces ADR-0002 precision guards before running, uses deterministic `Philox-4x32-10`
/// substreams, and synthesizes real `rank_split_rhat` and `bulk_tail_ess` diagnostics.
///
/// # Errors
/// Returns [`SpatialJitKmError`] on precision-guard violation, invalid config, or Oracle error.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
pub fn run_spatial_jit_km<'o, O>(
    oracle: &'o O,
    device: &ExecutionDevice,
    cfg: &SpatialJitKmConfig,
) -> Result<SpatialJitKmOutput, SpatialJitKmError>
where
    O: DensityOracle,
    O::Evaluator<'o>: HvpEvaluator,
{
    // 1. Enforce ADR-0002 hardware precision guards first.
    validate_precision_contract(device, cfg.precision_policy())?;

    let descriptor = oracle.descriptor();
    let dim = descriptor.dim;
    cfg.validate(dim)?;

    let s = cfg.inv_mass_sqrt.clone().unwrap_or_else(|| vec![1.0; dim]);

    let mut eval = oracle.acquire_evaluator()?;
    let mut draws_col_major = vec![0.0; cfg.n_draws * cfg.n_chains * dim];
    let mut telemetry = SpatialJitKmTelemetry::default();
    let mut e_bfmi = vec![1.0; cfg.n_chains];
    let mut scratch = SpatialJitScratch::new(dim);

    for chain_idx in 0..cfg.n_chains {
        let mut init_stream = Substream::new(cfg.seed, PhaseDomain::Pilot, chain_idx as u32, 0);
        let mut q = if let Some(ref inits) = cfg.initial_positions {
            inits[chain_idx].clone()
        } else {
            let mut v = vec![0.0; dim];
            init_stream.fill_normal_f64(&mut v);
            for x in &mut v {
                *x *= 0.5;
            }
            v
        };
        let mut p = vec![0.0; dim];
        for i in 0..dim {
            p[i] = init_stream.normal_f64() / s[i];
        }

        // Validate that the initial position lies inside target support with finite
        // log-density and gradient before running warmup or recording any draws.
        if !eval_grad_u_fp64(&mut eval, &q, &mut scratch.grad_u)?
            || eval_hamiltonian_fp64(&mut eval, &q, &p, &s)?.is_none()
        {
            return Err(SpatialJitKmError::InitialStateOutsideSupport {
                chain_id: chain_idx,
            });
        }

        // Warmup phase (isolated PhaseDomain::Pilot).
        for w in 0..cfg.n_warmup {
            let mut step_stream = Substream::new(
                cfg.seed,
                PhaseDomain::Pilot,
                chain_idx as u32,
                (w + 1) as u64,
            );
            let outcome = spatial_jit_km_step_with_scratch(
                &mut eval,
                &q,
                &p,
                &s,
                cfg,
                &mut step_stream,
                &mut scratch,
            )?;
            q = outcome.q_next;
            p = outcome.p_next;
        }

        // Production phase (isolated PhaseDomain::Production).
        let mut energies = Vec::with_capacity(cfg.n_draws);
        for d in 0..cfg.n_draws {
            let mut step_stream = Substream::new(
                cfg.seed,
                PhaseDomain::Production,
                chain_idx as u32,
                d as u64,
            );
            let outcome = spatial_jit_km_step_with_scratch(
                &mut eval,
                &q,
                &p,
                &s,
                cfg,
                &mut step_stream,
                &mut scratch,
            )?;
            q = outcome.q_next;
            p = outcome.p_next;

            telemetry.total_steps += 1;
            match outcome.forward_tier {
                SpatialTier::Tier1FastMixed => telemetry.tier1_steps += 1,
                SpatialTier::Tier2MidFp64 => telemetry.tier2_steps += 1,
                SpatialTier::Tier3StiffKrylovMagnus => telemetry.tier3_steps += 1,
            }
            if !outcome.reverse_tier_matched {
                telemetry.reverse_tier_rejections += 1;
            }
            if outcome.accepted {
                telemetry.accepted_steps += 1;
            }

            if let Some(h) = eval_hamiltonian_fp64(&mut eval, &q, &p, &s)? {
                energies.push(h);
            }

            for (param_idx, &val) in q.iter().enumerate() {
                let idx = d + chain_idx * cfg.n_draws + param_idx * cfg.n_draws * cfg.n_chains;
                draws_col_major[idx] = val;
            }
        }

        e_bfmi[chain_idx] = compute_e_bfmi(&energies);
    }

    let diagnostics =
        compute_chain_diagnostics(&draws_col_major, cfg.n_draws, cfg.n_chains, dim, e_bfmi, 0);

    let archive = ChainDrawsArchive::new(
        cfg.n_draws,
        cfg.n_chains,
        dim,
        descriptor.param_names,
        Arc::from(draws_col_major.into_boxed_slice()),
        None,
    )
    .map_err(|e| SpatialJitKmError::ResultBuild {
        detail: e.to_string(),
    })?;

    // Tier 1 force evaluation in `spatial_jit_km.rs` uses the deterministic software
    // rounding helper (`round_f64_to_low_precision`), so provenance must honestly record
    // `Bf16Mode::SoftwareEmulation` rather than falsely claiming `NativeHardware`.
    let effective_bf16_mode = Bf16Mode::SoftwareEmulation;

    let provenance = RunProvenance {
        method_name: "Spatial-JIT-Krylov-Magnus-MP-HMC".to_owned(),
        oracle_name: descriptor.name,
        device_profile: device.profile,
        execution_precision: cfg.precision_policy().execution_precision,
        rng_spec: RNG_SPEC_ID.to_owned(),
        root_seed: cfg.seed,
        gil_bound: false,
        notes: vec![format!(
            "draft={:?}, bf16_mode={:?}, tier1={}, tier2={}, tier3={}, rev_rejects={}",
            cfg.draft_precision,
            effective_bf16_mode,
            telemetry.tier1_steps,
            telemetry.tier2_steps,
            telemetry.tier3_steps,
            telemetry.reverse_tier_rejections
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
    .map_err(|e| SpatialJitKmError::ResultBuild {
        detail: e.to_string(),
    })?;

    Ok(SpatialJitKmOutput { result, telemetry })
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn compute_e_bfmi(energies: &[f64]) -> f64 {
    if energies.len() < 2 {
        return 1.0;
    }
    let n = energies.len() as f64;
    let mean = energies.iter().sum::<f64>() / n;
    let denom: f64 = energies.iter().map(|&e| (e - mean) * (e - mean)).sum();
    if denom <= 0.0 || !denom.is_finite() {
        return 1.0;
    }
    let numer: f64 = energies
        .windows(2)
        .map(|w| {
            let diff = w[1] - w[0];
            diff * diff
        })
        .sum();
    numer / denom
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn compute_chain_diagnostics(
    draws_col_major: &[f64],
    n_draws: usize,
    n_chains: usize,
    n_params: usize,
    e_bfmi: Vec<f64>,
    n_divergent: u64,
) -> ChainDiagnostics {
    let per_param: Vec<(f64, RhatStatus, f64, f64, f64)> = (0..n_params)
        .into_par_iter()
        .map(|p| {
            let param_offset = p * n_draws * n_chains;
            let chain_slices: Vec<&[f64]> = (0..n_chains)
                .map(|c| {
                    let start = param_offset + c * n_draws;
                    &draws_col_major[start..start + n_draws]
                })
                .collect();

            let rhat = rank_split_rhat(&chain_slices);
            let ess = bulk_tail_ess(&chain_slices);

            let total_n = (n_draws * n_chains) as f64;
            let param_slice = &draws_col_major[param_offset..param_offset + n_draws * n_chains];
            let mean = param_slice.iter().sum::<f64>() / total_n;
            let var = if n_draws * n_chains > 1 {
                param_slice
                    .iter()
                    .map(|&x| (x - mean) * (x - mean))
                    .sum::<f64>()
                    / (total_n - 1.0)
            } else {
                0.0
            };
            let param_mcse = if ess.ess_bulk > 0.0 && var.is_finite() {
                (var / ess.ess_bulk).sqrt()
            } else {
                f64::NAN
            };

            (
                rhat.value,
                rhat.status,
                ess.ess_bulk,
                ess.ess_tail,
                param_mcse,
            )
        })
        .collect();

    let mut split_rank_rhat = Vec::with_capacity(n_params);
    let mut rhat_status = Vec::with_capacity(n_params);
    let mut ess_bulk = Vec::with_capacity(n_params);
    let mut ess_tail = Vec::with_capacity(n_params);
    let mut mcse = Vec::with_capacity(n_params);

    for (rhat_val, status, bulk, tail, param_mcse) in per_param {
        split_rank_rhat.push(rhat_val);
        rhat_status.push(status);
        ess_bulk.push(bulk);
        ess_tail.push(tail);
        mcse.push(param_mcse);
    }

    ChainDiagnostics {
        split_rank_rhat,
        rhat_status,
        ess_bulk,
        ess_tail,
        mcse,
        e_bfmi,
        n_divergent,
    }
}
