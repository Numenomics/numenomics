//! `#392` Part 2: `target_ess` Zero-Bias Adaptive-Horizon & Auto-Topology Sampling Engine.
//!
//! Aligned 1-for-1 with `Numenomics/pudding#207` (`NumenomicsPPL.V011TargetEssStopping` and
//! `NumenomicsPlan.DiffRef.checkTargetEssGate`):
//! - **Phase 1 (Warmup + Pilot Sizing — strictly discarded):**
//!   Freezes execution topology (`SingleChainPerCore` vs `LockstepW4Mams`), metric, and step
//!   size strictly during warmup, estimates `pilot_ess_per_draw` strictly from discarded pilot
//!   draws, and commits a deterministic Phase-2 horizon:
//!   $$N_{\text{prod}} = \operatorname{clamp}\!\left(\left\lceil
//!   \frac{\text{target\_ess} \cdot \text{safety\_x1000}}{1000 \cdot C \cdot \text{pilot\_ess\_per\_draw}}
//!   \right\rceil,\; N_{\min},\; N_{\max}\right)$$
//! - **Phase 2 (Committed Production — ZERO mid-chunk peeking, ZERO self-selection bias):**
//!   Phase-2 chains start from freshly dispersed independent starts plus a fixed discarded frozen
//!   burn-in (decoupled from Phase-1b pilot starting states/trajectories), then execute with frozen
//!   topology/metric/step size:
//!   - [`TargetEssExtensionMode::DiscardAndDouble`] (default, [`TargetEssReceiptTag::ZeroBiasPrecommitted`]):
//!     when `max_extensions > 0 && initial_horizon < n_max`, runs a diagnostic sizing loop over
//!     $N_r = \min(N_0 \cdot 2^r, N_{\max})$, **ALWAYS** discards every block whose own diagnostics
//!     were inspected (including at $r = 0$), and draws a fresh independent post-commit block of
//!     the chosen horizon $N$ unconditionally (never gated on its own diagnostics), matching
//!     `discardAndDouble_unconditional_unbiased` in `V011TargetEssStopping.lean`;
//!   - [`TargetEssExtensionMode::IndependentPilot`] ([`TargetEssReceiptTag::ZeroBiasPrecommitted`]):
//!     same unconditional post-commit fresh-block protocol on disjoint independent RNG streams; or
//!   - [`TargetEssExtensionMode::BoundedGeometric`] (opt-in, [`TargetEssReceiptTag::BoundedChunkExtension`]):
//!     supported on `LockstepW4Mams` via genuine frozen-state continuation across pre-committed
//!     geometric chunks $N_k = \min(N_0 \cdot 2^k, N_{\max})$ without re-running warmup. Fails
//!     closed explicitly on `SingleChainPerCore` rather than re-warming and falsely claiming
//!     `metric_frozen_in_warmup: true`.
//!
//! For `SingleChainPerCore`, each Phase-2 diagnostic or post-commit block executes an independent
//! full Cascade warmup+sampling run (disjoint seeds and initial states; never re-used across
//! blocks). All warmup, pilot, diagnostic, and post-commit production runs share a single
//! cumulative `max_evals` and `max_seconds` budget.
use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_algo::mams::{MamsChainOutput, MamsConfig};
use numenomics_algo::mams_lockstep4::{
    Batch4GradEvaluator, MamsLockstep4WarmupState, max_lockstep_evals_per_draw,
    max_lockstep_init_evals, run_mams_lockstep4_frozen_with_abort,
    run_mams_lockstep4_warmup_with_abort,
};
use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::result::RhatStatus;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::nested_rhat::nested_rhat_from_chains;
use numenomics_diag::rhat::rank_split_rhat;
use numenomics_ir::{CompiledDensity, DensityScratch, DensityScratch4Wide, ModelGraph};
use numenomics_kernels::v06_density_gate::v06_gate_affordable;
use serde::{Deserialize, Serialize};

pub use numenomics_cert::diffref::{
    SamplerGateDiffCase, TargetEssExtensionMode, TargetEssGateInput, TargetEssReceiptTag,
    TargetEssTopology, check_target_ess_gate, classify_target_ess_receipt_tag,
};

use crate::cascade::engine::compiled_target::CompiledTarget;
use crate::cascade::engine::{
    CascadeConfig, CascadeDiagnostics, CascadeKernel, CascadeOutput, OutputContract,
    run_cascade_with_model,
};
use crate::cascade::plan::Stopwatch;
use crate::par::{par_map, with_serial_execution};
use crate::target::Target;

/// Caller-facing topology preference for `target_ess` sampling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TargetEssTopologyPreference {
    /// Sound warmup-frozen auto-router choosing between `LockstepW4Mams` and `SingleChainPerCore`.
    #[default]
    Auto,
    /// Force `SingleChainPerCore` Cascade execution.
    SingleChainPerCore,
    /// Request `W = 4` AVX2 lockstep MAMS superchains (falls back cleanly to `SingleChainPerCore`
    /// during warmup if the target lacks a 4-wide compiled density).
    LockstepW4Mams,
    /// Request GPU many-chain topology (falls back cleanly to `SingleChainPerCore` when no GPU
    /// backend is attached).
    GpuManyChain,
}

impl TargetEssTopologyPreference {
    /// Parse user-facing CLI / Python / JSON spellings.
    ///
    /// # Errors
    /// Returns an error message on unknown topology strings.
    pub fn parse_flexible(s: &str) -> Result<Self, String> {
        match s.trim() {
            "auto" | "Auto" => Ok(Self::Auto),
            "single-chain" | "single_chain" | "SingleChainPerCore" | "single-chain-per-core" => {
                Ok(Self::SingleChainPerCore)
            }
            "lockstep-w4" | "lockstep_w4" | "LockstepW4Mams" | "lockstep-w4-mams" => {
                Ok(Self::LockstepW4Mams)
            }
            "gpu-many-chain" | "gpu_many_chain" | "GpuManyChain" | "gpu" => Ok(Self::GpuManyChain),
            other => Err(format!(
                "unknown topology `{other}` (expected `auto`, `single-chain`, `lockstep-w4`, or `gpu-many-chain`)"
            )),
        }
    }
}

/// Configuration for `target_ess` zero-bias adaptive-horizon sampling (`#392` Part 2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetEssConfig {
    /// Minimum required bulk and tail effective sample size (`>= 100`, default `400`).
    pub target_ess: u64,
    /// Execution topology preference (`Auto` by default).
    pub topology: TargetEssTopologyPreference,
    /// Extension mode when an initial committed chunk does not meet `target_ess` / `R-hat`
    /// (`DiscardAndDouble` by default).
    pub extension_mode: TargetEssExtensionMode,
    /// Minimum committed production draws per chain (`>= 50`, default `50`).
    pub n_min: u64,
    /// Maximum committed production draws per chain (`>= n_min`, default `8000`).
    pub n_max: u64,
    /// Maximum extension rounds beyond initial Phase-2 chunk (`<= 6`, default `4`).
    pub max_extensions: u64,
    /// Safety factor multiplier in thousandths (`>= 1000`, default `1250` = `1.25x`).
    pub safety_x1000: u64,
    /// Convergence `R-hat` / nested-`R-hat` threshold in thousandths (`1000 < x <= 1050`, default `1010` = `1.01`).
    pub rhat_threshold_x1000: u64,
    /// Optional explicit superchain count for `LockstepW4Mams` (`None` => `max(2, ceil(n_chains / 4))`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_superchains: Option<usize>,
    /// Strictly discarded pilot draws per chain used to size `N_prod` in Phase 1 (default `64`).
    pub pilot_draws_per_chain: usize,
    /// Test hook: treat the host as AVX2+FMA-eligible during `Auto` topology selection even on
    /// non-AVX2 CPUs so auto-routing is deterministically testable everywhere.
    #[serde(default)]
    pub force_avx2_eligible: bool,
}

impl Default for TargetEssConfig {
    fn default() -> Self {
        Self {
            target_ess: 400,
            topology: TargetEssTopologyPreference::Auto,
            extension_mode: TargetEssExtensionMode::DiscardAndDouble,
            n_min: 50,
            n_max: 8000,
            max_extensions: 4,
            safety_x1000: 1250,
            rhat_threshold_x1000: 1010,
            n_superchains: None,
            pilot_draws_per_chain: 64,
            force_avx2_eligible: false,
        }
    }
}

impl TargetEssConfig {
    /// Construct a default [`TargetEssConfig`] with the given `target_ess`.
    #[must_use]
    pub fn with_target_ess(target_ess: u64) -> Self {
        Self {
            target_ess,
            ..Self::default()
        }
    }

    /// Validate parameters against the locked `DiffRef.lean` gate bounds before sampling.
    ///
    /// # Errors
    /// Returns a clear diagnostic string when any parameter violates the formal contract.
    pub fn validate(&self) -> Result<(), String> {
        if self.target_ess < 100 {
            return Err(format!(
                "target_ess must be >= 100 (got {})",
                self.target_ess
            ));
        }
        if self.n_min < 50 {
            return Err(format!(
                "target_ess n_min must be >= 50 (got {})",
                self.n_min
            ));
        }
        if self.n_min > self.n_max {
            return Err(format!(
                "target_ess n_min ({}) must be <= n_max ({})",
                self.n_min, self.n_max
            ));
        }
        if self.max_extensions > 6 {
            return Err(format!(
                "target_ess max_extensions must be <= 6 (got {})",
                self.max_extensions
            ));
        }
        if self.safety_x1000 < 1000 {
            return Err(format!(
                "target_ess safety_x1000 must be >= 1000 (got {})",
                self.safety_x1000
            ));
        }
        if self.rhat_threshold_x1000 <= 1000 || self.rhat_threshold_x1000 > 1050 {
            return Err(format!(
                "target_ess rhat_threshold_x1000 must satisfy 1000 < x <= 1050 (got {})",
                self.rhat_threshold_x1000
            ));
        }
        if let Some(k) = self.n_superchains {
            if k == 0 {
                return Err("target_ess n_superchains must be >= 1 (got 0)".to_owned());
            }
            if k < 2
                && matches!(
                    self.topology,
                    TargetEssTopologyPreference::Auto | TargetEssTopologyPreference::LockstepW4Mams
                )
            {
                return Err(format!(
                    "{:?} requires n_superchains >= 2 when specified (got {k})",
                    self.topology
                ));
            }
        }
        Ok(())
    }

    /// Build the [`TargetEssGateInput`] wire record from observed runtime execution state.
    ///
    /// `topology_frozen_in_warmup`, `metric_frozen_in_warmup`, and `no_mid_chunk_peeking`
    /// record the verified structural invariants of the Phase-1 -> Phase-2 driver and are
    /// subsequently audited by [`check_target_ess_gate`] (`DiffRef::checkTargetEssGate`).
    #[must_use]
    pub const fn gate_input_from_runtime(
        &self,
        topology: TargetEssTopology,
        n_superchains: u64,
        lanes_per_superchain: u64,
        topology_frozen_in_warmup: bool,
        metric_frozen_in_warmup: bool,
        no_mid_chunk_peeking: bool,
    ) -> TargetEssGateInput {
        TargetEssGateInput {
            topology,
            extension_mode: self.extension_mode,
            target_ess: self.target_ess,
            topology_frozen_in_warmup,
            metric_frozen_in_warmup,
            no_mid_chunk_peeking,
            n_min: self.n_min,
            n_max: self.n_max,
            max_extensions: self.max_extensions,
            safety_x1000: self.safety_x1000,
            n_superchains,
            lanes_per_superchain,
            rhat_threshold_x1000: self.rhat_threshold_x1000,
        }
    }

    /// Build the [`TargetEssGateInput`] wire record when all three warmup-freeze / no-peeking
    /// invariants hold (e.g. exact 0-D analytical elimination).
    #[must_use]
    pub const fn gate_input(
        &self,
        topology: TargetEssTopology,
        n_superchains: u64,
        lanes_per_superchain: u64,
    ) -> TargetEssGateInput {
        self.gate_input_from_runtime(
            topology,
            n_superchains,
            lanes_per_superchain,
            true,
            true,
            true,
        )
    }
}

/// Complete soundness and convergence receipt produced by the `target_ess` adaptive engine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetEssReceipt {
    /// Requested minimum ESS target.
    pub target_ess: u64,
    /// Warmup-frozen execution topology used for Phase-2 production.
    pub chosen_topology: TargetEssTopology,
    /// Extension mode governing under-mixed chunks.
    pub extension_mode: TargetEssExtensionMode,
    /// Optional-stopping soundness receipt classification tag (`ZeroBiasPrecommitted` or
    /// `BoundedChunkExtension`).
    pub receipt_tag: TargetEssReceiptTag,
    /// Number of independent superchains in Phase-2 production.
    pub n_superchains: u64,
    /// Number of lanes per superchain (`4` for `LockstepW4Mams`, `1` for `SingleChainPerCore`).
    pub lanes_per_superchain: u64,
    /// Total production chains returned (`n_superchains * lanes_per_superchain`).
    pub n_chains: usize,
    /// Pilot ESS per draw estimated strictly from discarded Phase-1 warmup/pilot draws.
    pub pilot_ess_per_draw: f64,
    /// Initial pre-committed Phase-2 horizon `N_0` per chain.
    pub initial_horizon: u64,
    /// Final pre-committed horizon per chain returned in the draws.
    pub committed_horizon: u64,
    /// Number of extension rounds executed (`0` if initial chunk met target).
    pub n_extensions: u64,
    /// Total production/diagnostic draws discarded under `DiscardAndDouble` or `IndependentPilot`
    /// (`0` when no diagnostic block was inspected, e.g. `max_extensions == 0` or `initial_horizon >= n_max`,
    /// or under `BoundedGeometric`).
    pub discarded_production_draws: u64,
    /// Minimum post-hoc rank-normalized bulk ESS across all sampled parameters.
    pub achieved_min_bulk_ess: f64,
    /// Minimum post-hoc tail ESS across all sampled parameters.
    pub achieved_min_tail_ess: f64,
    /// Effective minimum ESS (`min(achieved_min_bulk_ess, achieved_min_tail_ess)`).
    pub achieved_min_ess: f64,
    /// Worst post-hoc split-`R-hat` (or Margossian nested-`R-hat` for `LockstepW4Mams`).
    pub achieved_max_rhat: f64,
    /// True when `achieved_max_rhat` was computed via Margossian et al. (2024) nested-`R-hat`.
    pub used_nested_rhat: bool,
    /// Applied `R-hat` threshold (`rhat_threshold_x1000 / 1000.0`).
    pub rhat_threshold: f64,
    /// Whether both `achieved_min_ess >= target_ess` and `achieved_max_rhat <= rhat_threshold`
    /// were achieved on the returned draws.
    pub target_reached: bool,
    /// Result of [`check_target_ess_gate`] on `gate_input`.
    pub gate_passed: bool,
    /// Exact locked wire input audited by `plan_validator check-sampler-gates`.
    pub gate_input: TargetEssGateInput,
    /// Human-readable reason explaining the warmup-frozen topology selection.
    pub topology_reason: String,
}

impl TargetEssReceipt {
    /// Emit a deterministic [`SamplerGateDiffCase::TargetEssGate`] JSON-serializable wire case
    /// compatible with `plan_validator check-sampler-gates`.
    #[must_use]
    pub fn to_diff_case(&self, name: impl Into<String>) -> SamplerGateDiffCase {
        self.gate_input.to_diff_case(name)
    }
}

/// Detect whether the host CPU supports AVX2 + FMA instructions (safe runtime detection).
#[must_use]
pub fn host_supports_avx2_fma() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Exact deterministic post-pilot production horizon per chain matching
/// `NumenomicsPPL.V011TargetEssStopping.pilotSizedHorizon`:
///
/// $$N_{\text{prod}} = \operatorname{clamp}\!\left(\left\lceil
///   \frac{\text{target\_ess} \cdot \text{safety\_x1000}}{1000 \cdot C \cdot \text{pilot\_ess\_per\_draw}}
/// \right\rceil,\; N_{\min},\; N_{\max}\right)$$
#[must_use]
pub fn compute_pilot_sized_horizon(
    target_ess: u64,
    safety_x1000: u64,
    num_chains: usize,
    pilot_ess_per_draw: f64,
    n_min: u64,
    n_max: u64,
) -> u64 {
    let lo = n_min.min(n_max);
    let hi = n_max.max(lo);
    if num_chains == 0 || !pilot_ess_per_draw.is_finite() || pilot_ess_per_draw <= 0.0 {
        return hi;
    }
    let numerator = (target_ess as f64) * (safety_x1000 as f64) / 1000.0;
    let denom = (num_chains as f64) * pilot_ess_per_draw;
    let raw = (numerator / denom).ceil();
    if !raw.is_finite() || raw >= hi as f64 {
        return hi;
    }
    if raw <= lo as f64 {
        return lo;
    }
    (raw as u64).clamp(lo, hi)
}

/// Post-hoc chunk convergence diagnostics computed after a full pre-committed chunk finishes
/// (zero mid-chunk peeking).
#[derive(Clone, Copy, Debug)]
struct ChunkDiagnostics {
    min_bulk_ess: f64,
    min_tail_ess: f64,
    min_ess: f64,
    max_rhat: f64,
}

fn compute_chunk_diagnostics(
    chains: &[Vec<Vec<f64>>],
    nested_lanes: Option<usize>,
) -> ChunkDiagnostics {
    let n_chains = chains.len();
    let n_draws = chains.iter().map(Vec::len).min().unwrap_or(0);
    let dim = chains.first().and_then(|c| c.first()).map_or(0, Vec::len);
    let use_nested = nested_lanes.is_some_and(|m| m >= 1 && n_chains >= 2 * m && n_chains % m == 0);

    if n_chains == 0 || n_draws < 4 || dim == 0 {
        return ChunkDiagnostics {
            min_bulk_ess: 0.0,
            min_tail_ess: 0.0,
            min_ess: 0.0,
            max_rhat: f64::INFINITY,
        };
    }

    let mut min_bulk = f64::INFINITY;
    let mut min_tail = f64::INFINITY;
    let mut max_rhat = 1.0_f64;
    let mut cols: Vec<Vec<f64>> = (0..n_chains).map(|_| vec![0.0_f64; n_draws]).collect();

    for d in 0..dim {
        for (c, ch) in chains.iter().enumerate() {
            for (t, draw) in ch.iter().take(n_draws).enumerate() {
                cols[c][t] = draw[d];
            }
        }
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let ess = bulk_tail_ess(&refs);
        min_bulk = min_bulk.min(ess.ess_bulk);
        min_tail = min_tail.min(ess.ess_tail);

        let rhat_d = if use_nested {
            let lanes = nested_lanes.unwrap_or(1);
            nested_rhat_from_chains(&refs, lanes).value
        } else {
            let rr = rank_split_rhat(&refs);
            if rr.status == RhatStatus::UndefinedIdenticalConstants {
                1.0
            } else {
                rr.value
            }
        };
        if rhat_d.is_nan() {
            max_rhat = f64::INFINITY;
        } else {
            max_rhat = max_rhat.max(rhat_d);
        }
    }

    if !min_bulk.is_finite() {
        min_bulk = 0.0;
    }
    if !min_tail.is_finite() {
        min_tail = 0.0;
    }
    ChunkDiagnostics {
        min_bulk_ess: min_bulk,
        min_tail_ess: min_tail,
        min_ess: min_bulk.min(min_tail),
        max_rhat,
    }
}

fn estimate_pilot_ess_per_draw(diag: &ChunkDiagnostics, total_pilot_draws: usize) -> f64 {
    if total_pilot_draws == 0 {
        return 0.0;
    }
    // Use bulk ESS tempered by tail ESS so the initial pre-committed horizon sizes accurately
    // for both bulk and tail ESS without letting noisy 5%/95% indicators on short pilots collapse
    // the estimate below 25% of bulk ESS.
    let eff = if diag.min_tail_ess > 0.0 {
        diag.min_bulk_ess
            .min(diag.min_tail_ess.max(0.25 * diag.min_bulk_ess))
    } else {
        diag.min_bulk_ess
    };
    let rate = eff / total_pilot_draws as f64;
    if rate.is_finite() && rate > 0.0 {
        rate
    } else {
        0.0
    }
}

fn derive_seed(base: u64, domain_salt: u64, round: u64) -> u64 {
    // SplitMix64-style deterministic domain separation (bit-identical across platforms).
    let mut z = base
        .wrapping_add(domain_salt)
        .wrapping_add(round.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// 4-wide [`Batch4GradEvaluator`] backed directly by a certified [`CompiledDensity`].
struct CompiledDensityBatch4<'a> {
    density: &'a CompiledDensity,
    scratch1: DensityScratch,
    scratch4: DensityScratch4Wide,
    eval_counter: &'a AtomicU64,
}

impl<'a> CompiledDensityBatch4<'a> {
    fn new(density: &'a CompiledDensity, eval_counter: &'a AtomicU64) -> Self {
        Self {
            density,
            scratch1: DensityScratch::default(),
            scratch4: DensityScratch4Wide::default(),
            eval_counter,
        }
    }
}

impl DensityEvaluator for CompiledDensityBatch4<'_> {
    fn dim(&self) -> usize {
        self.density.dim()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_counter.fetch_add(1, Ordering::Relaxed);
        let lp = self.density.log_density(theta, &mut self.scratch1);
        if lp.is_finite() {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl GradEvaluator for CompiledDensityBatch4<'_> {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_counter.fetch_add(1, Ordering::Relaxed);
        let lp = self
            .density
            .log_density_grad(theta, grad_out, &mut self.scratch1);
        if lp.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
            Ok(EvalOutcome::Finite(lp))
        } else {
            grad_out.fill(0.0);
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl Batch4GradEvaluator for CompiledDensityBatch4<'_> {
    fn log_density_4wide(&mut self, theta4: &[[f64; 4]]) -> [f64; 4] {
        self.eval_counter.fetch_add(4, Ordering::Relaxed);
        self.density.log_density_4wide(theta4, &mut self.scratch4)
    }

    fn log_density_grad_4wide(&mut self, theta4: &[[f64; 4]], grad4: &mut [[f64; 4]]) -> [f64; 4] {
        self.eval_counter.fetch_add(4, Ordering::Relaxed);
        self.density
            .log_density_grad_4wide(theta4, grad4, &mut self.scratch4)
    }
}

fn unpack_mams_draws(out: &MamsChainOutput, dim: usize) -> Vec<Vec<f64>> {
    out.draws.chunks_exact(dim).map(<[f64]>::to_vec).collect()
}

/// Worst-case gradient evaluations per lane inside `initialize_state` in
/// `numenomics_algo::mams` (`1` initial attempt + up to `32` jittered fallback attempts).
const MAX_FROZEN_INIT_EVALS_PER_LANE: u64 = 33;

fn frozen_warmup_center(warm_states: &[MamsLockstep4WarmupState], dim: usize) -> Vec<f64> {
    // Compute the pooled location strictly from `warmup_mean` (frozen during the slow metric
    // window alongside `metric`), NEVER reading `warm_states[*].thetas` (the terminal Phase-1a
    // positions launched by Phase-1b).
    let mut center = vec![0.0_f64; dim];
    let mut buf = Vec::with_capacity(warm_states.len());
    for (j, cj) in center.iter_mut().enumerate() {
        buf.clear();
        for st in warm_states {
            if let Some(&v) = st.warmup_mean.get(j)
                && v.is_finite()
            {
                buf.push(v);
            }
        }
        if !buf.is_empty() {
            buf.sort_by(f64::total_cmp);
            let mid = buf.len() / 2;
            *cj = if buf.len() % 2 == 1 {
                buf[mid]
            } else {
                0.5 * (buf[mid - 1] + buf[mid])
            };
        }
    }
    center
}

fn cap_l2_norm(v: &mut [f64], max_norm: f64) {
    let norm_sq: f64 = v.iter().map(|&x| x * x).sum();
    if norm_sq > max_norm * max_norm {
        let scale = max_norm / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= scale;
        }
    }
}

fn phase2_fresh_superchain_starts(
    dim: usize,
    k_superchains: usize,
    warm_states: &[MamsLockstep4WarmupState],
    seed: u64,
) -> Vec<[Vec<f64>; 4]> {
    // Antithetic typical-set superchain starts centered strictly at the slow-window `warmup_mean`
    // and perturbed in **metric-whitened coordinates** via `LowRankDiagMetric::apply_whiten_forward`
    // (`S = M^{-1/2}`, respecting dense/block/plate/low-rank correlation structure), NEVER reading
    // `warm_states[*].thetas` (the Phase-1b pilot starting states).
    //
    // Using typical-set whitened radius (`0.75 * N(0, I_d)` capped at `1.25 * sqrt(d)` plus
    // `0.15 * N(0, I_d)` intra-superchain jitter capped at `0.5 * sqrt(d)`) keeps frozen-step-size
    // MAMS chains on the correlated posterior typical set across all seeds and CPU FP roundings.
    let center = frozen_warmup_center(warm_states, dim);
    let sqrt_d = (dim.max(1) as f64).sqrt();
    let max_anchor_norm = 1.25 * sqrt_d;
    let max_lane_norm = 0.5 * sqrt_d;

    let mut whitened_anchors: Vec<Vec<f64>> = Vec::with_capacity(k_superchains);
    for k in 0..k_superchains {
        if k % 2 == 1 {
            let prev = &whitened_anchors[k - 1];
            whitened_anchors.push(prev.iter().map(|&v| -v).collect());
        } else {
            let mut anchor_rng = Substream::new(seed, PhaseDomain::Pilot, (k / 2) as u32, 0xA100);
            let mut a: Vec<f64> = (0..dim).map(|_| 0.75 * anchor_rng.normal_f64()).collect();
            cap_l2_norm(&mut a, max_anchor_norm);
            whitened_anchors.push(a);
        }
    }
    let mut z_lane = vec![0.0_f64; dim];
    let mut delta = vec![0.0_f64; dim];
    (0..k_superchains)
        .map(|k| {
            let anchor = &whitened_anchors[k];
            let metric = &warm_states[k].metric;
            core::array::from_fn(|w| {
                let mut lane_rng =
                    Substream::new(seed, PhaseDomain::Pilot, (4 * k + w) as u32, 0xA200);
                for slot in &mut z_lane {
                    *slot = 0.15 * lane_rng.normal_f64();
                }
                cap_l2_norm(&mut z_lane, max_lane_norm);
                for (z, &a) in z_lane.iter_mut().zip(anchor) {
                    *z += a;
                }
                metric.apply_whiten_forward(&z_lane, &mut delta);
                (0..dim)
                    .map(|j| {
                        let c = center[j];
                        let dj = delta[j];
                        if dj.is_finite() { c + dj } else { c }
                    })
                    .collect()
            })
        })
        .collect()
}

fn dispersed_superchain_starts(dim: usize, k_superchains: usize, seed: u64) -> Vec<[Vec<f64>; 4]> {
    // Margossian et al. (2024): initialize each superchain `k` around a distinct overdispersed
    // anchor with antithetic pairing `(2p, 2p+1)` at scale `2.0` and tight intra-superchain
    // perturbation `0.15 * eps_{k,w}` so `B_super` genuinely tests convergence across opposite
    // regions of state space and detects multimodal trapping during Phase-1 warmup.
    let mut anchors: Vec<Vec<f64>> = Vec::with_capacity(k_superchains);
    for k in 0..k_superchains {
        if k % 2 == 1 {
            let prev = &anchors[k - 1];
            anchors.push(prev.iter().map(|&v| -v).collect());
        } else {
            let mut anchor_rng = Substream::new(seed, PhaseDomain::Pilot, (k / 2) as u32, 0xA100);
            anchors.push((0..dim).map(|_| 2.0 * anchor_rng.normal_f64()).collect());
        }
    }
    (0..k_superchains)
        .map(|k| {
            let anchor = &anchors[k];
            core::array::from_fn(|w| {
                let mut lane_rng =
                    Substream::new(seed, PhaseDomain::Pilot, (4 * k + w) as u32, 0xA200);
                (0..dim)
                    .map(|j| anchor[j] + 0.15 * lane_rng.normal_f64())
                    .collect()
            })
        })
        .collect()
}

fn certify_compiled_for_lockstep<'a>(
    target: &'a dyn Target,
    model_graph: Option<&ModelGraph>,
    cfg: &CascadeConfig,
) -> (Option<CompiledTarget<'a>>, u64, u64) {
    if !cfg.enable_compiled_density {
        return (None, 0, 0);
    }
    let Some(mg) = model_graph else {
        return (None, 0, 0);
    };
    if mg.dim != target.dim() {
        return (None, 0, 0);
    }
    let cap = if cfg.max_evals == 0 {
        u64::MAX
    } else {
        cfg.max_evals as u64
    };
    let reserve = (CompiledTarget::max_checks(cfg.n_chains.max(8)) as u64).saturating_mul(2);
    if v06_gate_affordable(cap, reserve) != 1 {
        return (None, 0, 0);
    }

    let mut spent = 0_u64;
    let mut spent_oracle = 0_u64;
    if cfg.enable_whitebox_peel
        && let Some(peel) = mg
            .affine_peel
            .as_ref()
            .filter(|p| p.dim == target.dim() && p.log_abs_det_a.is_finite())
        && let Some(Ok(peeled_density)) = mg.compile_peeled_density()
        && peeled_density.supports_native_4wide()
    {
        let mut compiled = CompiledTarget::new_peeled(target, peeled_density, peel.clone());
        if compiled.certify(cfg.seed).is_ok() {
            return (Some(compiled), spent, spent_oracle);
        }
        spent += compiled.check_evals();
        spent_oracle += compiled.checks() + compiled.hvp_evals();
    }

    if let Ok(density) = mg.compile_density()
        && density.supports_native_4wide()
    {
        let mut compiled = CompiledTarget::new(target, density);
        if compiled.certify(cfg.seed).is_ok() {
            return (Some(compiled), spent, spent_oracle);
        }
        spent += compiled.check_evals();
        spent_oracle += compiled.checks() + compiled.hvp_evals();
    }
    (None, spent, spent_oracle)
}

enum LockstepAttempt {
    Completed(Box<CascadeOutput>),
    Declined {
        reason: String,
        spent_evals: u64,
        spent_oracle_evals: u64,
    },
}

/// Shared remaining evaluation & wall-clock budget tracker across warmup, pilot, and every
/// Phase-2 production / extension round.
#[derive(Clone, Copy, Debug)]
struct SharedBudget {
    max_evals: u64,
    max_seconds: Option<f64>,
}

impl SharedBudget {
    fn from_cascade_cfg(cfg: &CascadeConfig) -> Self {
        Self {
            max_evals: cfg.max_evals as u64,
            max_seconds: cfg.max_seconds.filter(|s| s.is_finite() && *s > 0.0),
        }
    }

    fn remaining_evals(&self, used_evals: u64) -> Option<u64> {
        (self.max_evals > 0).then(|| self.max_evals.saturating_sub(used_evals))
    }

    fn remaining_seconds(&self, elapsed: f64) -> Option<f64> {
        self.max_seconds.map(|limit| (limit - elapsed).max(0.0))
    }

    fn is_exhausted(&self, used_evals: u64, elapsed: f64) -> bool {
        self.remaining_evals(used_evals).is_some_and(|r| r == 0)
            || self.remaining_seconds(elapsed).is_some_and(|s| s <= 0.0)
    }

    fn can_afford_evals(&self, used_evals: u64, needed_evals: u64, elapsed: f64) -> bool {
        if self.remaining_seconds(elapsed).is_some_and(|s| s <= 0.0) {
            return false;
        }
        self.remaining_evals(used_evals)
            .is_none_or(|rem| rem >= needed_evals)
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn try_run_lockstep_w4_target_ess<T: Target + Sync>(
    target: &T,
    density: &CompiledDensity,
    mut certified: Option<CompiledTarget<'_>>,
    prior_failed_cert_evals: u64,
    prior_failed_cert_oracle_evals: u64,
    cascade_cfg: &CascadeConfig,
    te_cfg: &TargetEssConfig,
    explicit_request: bool,
    clock: Stopwatch,
) -> LockstepAttempt {
    let dim = density.dim();
    let budget = SharedBudget::from_cascade_cfg(cascade_cfg);
    let prior_check_evals =
        prior_failed_cert_evals + certified.as_ref().map_or(0, CompiledTarget::check_evals);
    let prior_oracle_evals = prior_failed_cert_oracle_evals
        + certified.as_ref().map_or(0, |c| c.checks() + c.hvp_evals());
    let has_certified = certified.is_some();
    let k_superchains = te_cfg
        .n_superchains
        .unwrap_or_else(|| cascade_cfg.n_chains.div_ceil(4).max(2))
        .max(2);
    let total_chains = k_superchains * 4;
    let mut warmup_n = cascade_cfg.warmup_steps.unwrap_or(200).clamp(120, 1000);
    let mut pilot_n = te_cfg.pilot_draws_per_chain.max(32);

    // Exact per-draw upper bounds accounting for `jitter_even_steps`, MN2 macro-steps,
    // end-of-trajectory density eval, warmup initialization + 33 step-size probes, and final
    // `CompiledTarget` audit (`max_checks * 2` evals per comparison, matching `mod.rs`).
    let nom_l = MamsConfig::default().effective_n_leapfrog(dim);
    let warmup_l_even = 2 * nom_l.max(2).div_ceil(2);
    let warmup_step_evals = (total_chains as u64).saturating_mul((warmup_l_even as u64) + 1);
    let nom_prod_upper_per_draw = max_lockstep_evals_per_draw(total_chains, nom_l);
    let init_reserve = max_lockstep_init_evals(total_chains, nom_l);
    let audit_reserve = if has_certified {
        (CompiledTarget::max_checks(total_chains) as u64).saturating_mul(2)
    } else {
        0
    };

    // Respect shared `max_evals` / `max_seconds` before entering Phase-1a warmup.
    if budget.is_exhausted(prior_check_evals, clock.elapsed()) {
        return LockstepAttempt::Declined {
            reason: "evaluation or wall-clock budget exhausted before LockstepW4Mams warmup"
                .to_owned(),
            spent_evals: prior_check_evals,
            spent_oracle_evals: prior_oracle_evals,
        };
    }
    if let Some(rem) = budget.remaining_evals(prior_check_evals) {
        // Reserve space for init, audit, minimum independent Phase-2 burn-in, and at least
        // `n_min` production draws at upper bound.
        let min_prod_reserve = te_cfg
            .n_min
            .saturating_add(24)
            .saturating_mul(nom_prod_upper_per_draw)
            .saturating_add(init_reserve)
            .saturating_add(audit_reserve);
        let warm_budget = rem.saturating_sub(min_prod_reserve);
        let max_warm_and_pilot_draws = warm_budget / warmup_step_evals.max(1);
        if max_warm_and_pilot_draws < 48 {
            return LockstepAttempt::Declined {
                reason: format!(
                    "remaining evaluation budget ({rem}) too small for LockstepW4Mams warmup + n_min={} production",
                    te_cfg.n_min
                ),
                spent_evals: prior_check_evals,
                spent_oracle_evals: prior_oracle_evals,
            };
        }
        let max_warm_draws = (max_warm_and_pilot_draws as usize)
            .saturating_sub(16)
            .max(32);
        warmup_n = warmup_n.min(max_warm_draws);
        let max_pilot_draws = (max_warm_and_pilot_draws as usize)
            .saturating_sub(warmup_n)
            .max(16);
        pilot_n = pilot_n.min(max_pilot_draws);
    }

    let eval_counter = AtomicU64::new(0);
    let current_used_evals = || eval_counter.load(Ordering::Relaxed) + prior_check_evals;
    let current_oracle_evals = || {
        if has_certified {
            prior_oracle_evals
        } else {
            eval_counter.load(Ordering::Relaxed) + prior_oracle_evals
        }
    };

    let mams_cfg = MamsConfig {
        n_warmup: warmup_n,
        n_draws: pilot_n,
        adapt_scales: true,
        ..MamsConfig::default()
    };

    // ---- Phase 1a: Shared-superchain warmup (strictly frozen before Phase 2) ----
    let init_starts = dispersed_superchain_starts(dim, k_superchains, cascade_cfg.seed);
    let use_par = cascade_cfg.parallel_chains && k_superchains > 1;
    let warmup_seed = derive_seed(cascade_cfg.seed, 0x5741_524D, 0);
    let warm_abort = || {
        !budget.can_afford_evals(
            current_used_evals(),
            warmup_step_evals.saturating_add(audit_reserve),
            clock.elapsed(),
        )
    };

    let run_par = |f: &(dyn Fn(usize) -> Result<MamsLockstep4WarmupState, OracleError> + Sync)| {
        if use_par {
            par_map(k_superchains, f)
        } else {
            with_serial_execution(|| par_map(k_superchains, f))
        }
    };
    let warmup_results = run_par(&|k| {
        let mut eval = CompiledDensityBatch4::new(density, &eval_counter);
        let refs: [&[f64]; 4] = core::array::from_fn(|w| init_starts[k][w].as_slice());
        let chain_ids = [
            (4 * k) as u32,
            (4 * k + 1) as u32,
            (4 * k + 2) as u32,
            (4 * k + 3) as u32,
        ];
        run_mams_lockstep4_warmup_with_abort(
            &mut eval,
            refs,
            &mams_cfg,
            warmup_seed,
            chain_ids,
            Some(&warm_abort),
        )
    });

    let mut warm_states: Vec<MamsLockstep4WarmupState> = Vec::with_capacity(k_superchains);
    for (k, res) in warmup_results.into_iter().enumerate() {
        match res {
            Ok(st) => {
                if !explicit_request && !st.is_smooth_for_lockstep() {
                    return LockstepAttempt::Declined {
                        reason: format!(
                            "Auto-topology declined LockstepW4Mams in warmup: superchain {k} failed smoothness check (div_rate={:.3}, accept_rate={:.3})",
                            st.div_rate, st.accept_rate
                        ),
                        spent_evals: current_used_evals(),
                        spent_oracle_evals: current_oracle_evals(),
                    };
                }
                warm_states.push(st);
            }
            Err(e) => {
                return LockstepAttempt::Declined {
                    reason: format!(
                        "LockstepW4Mams warmup failed on superchain {k}: {e}; fell back to SingleChainPerCore"
                    ),
                    spent_evals: current_used_evals(),
                    spent_oracle_evals: current_oracle_evals(),
                };
            }
        }
    }
    let metric_frozen_in_warmup = true;

    // Exact per-draw upper bound across all superchains after warmup freezes `n_leapfrog`.
    let max_adapted_l = warm_states
        .iter()
        .map(|s| s.n_leapfrog)
        .max()
        .unwrap_or(nom_l)
        .max(2);
    let upper_evals_per_draw = max_lockstep_evals_per_draw(total_chains, max_adapted_l);
    let step_abort = || {
        !budget.can_afford_evals(
            current_used_evals(),
            upper_evals_per_draw.saturating_add(audit_reserve),
            clock.elapsed(),
        )
    };
    let frozen_init_evals = (total_chains as u64).saturating_mul(MAX_FROZEN_INIT_EVALS_PER_LANE);
    let pilot_upper_evals = (pilot_n as u64)
        .saturating_mul(upper_evals_per_draw)
        .saturating_add(frozen_init_evals)
        .saturating_add(audit_reserve);
    if !budget.can_afford_evals(current_used_evals(), pilot_upper_evals, clock.elapsed()) {
        return LockstepAttempt::Declined {
            reason: "evaluation or wall-clock budget exhausted after LockstepW4Mams warmup"
                .to_owned(),
            spent_evals: current_used_evals(),
            spent_oracle_evals: current_oracle_evals(),
        };
    }

    // ---- Phase 1b: Frozen pilot sizing chunk (STRICTLY DISCARDED!) ----
    let pilot_seed = derive_seed(cascade_cfg.seed, 0x5049_4C4F, 0);
    let pilot_fn = |k: usize| {
        let mut eval = CompiledDensityBatch4::new(density, &eval_counter);
        let st = &warm_states[k];
        let refs: [&[f64]; 4] = core::array::from_fn(|w| st.thetas[w].as_slice());
        let chain_ids = [
            (4 * k) as u32,
            (4 * k + 1) as u32,
            (4 * k + 2) as u32,
            (4 * k + 3) as u32,
        ];
        run_mams_lockstep4_frozen_with_abort(
            &mut eval,
            refs,
            &st.metric,
            st.step_size,
            st.n_leapfrog,
            st.refresh_rate,
            pilot_n,
            pilot_seed,
            chain_ids,
            Some(&step_abort),
        )
    };
    let pilot_results: Vec<Result<[MamsChainOutput; 4], OracleError>> = if use_par {
        par_map(k_superchains, pilot_fn)
    } else {
        with_serial_execution(|| par_map(k_superchains, pilot_fn))
    };

    let mut pilot_chains: Vec<Vec<Vec<f64>>> = Vec::with_capacity(total_chains);
    let mut pilot_divs = 0_u64;
    for (k, res) in pilot_results.into_iter().enumerate() {
        let Ok(outs) = res else {
            return LockstepAttempt::Declined {
                reason: format!(
                    "LockstepW4Mams pilot failed or hit budget on superchain {k}; fell back to SingleChainPerCore"
                ),
                spent_evals: current_used_evals(),
                spent_oracle_evals: current_oracle_evals(),
            };
        };
        for out_w in &outs {
            pilot_divs += out_w.n_divergent;
            pilot_chains.push(unpack_mams_draws(out_w, dim));
        }
    }

    // Unpeel pilot draws into original `z`-space before measuring pilot ESS / R-hat so Phase-1
    // sizing matches Phase-2 unpeeled coordinates identically (P2-5).
    if let Some(comp) = certified.as_ref() {
        comp.unpeel_chains(&mut pilot_chains);
    }

    let pilot_div_rate = pilot_divs as f64 / (total_chains * pilot_n) as f64;
    let pilot_diag = compute_chunk_diagnostics(&pilot_chains, Some(4));
    let pilot_split_rhat = if explicit_request {
        1.0
    } else {
        compute_chunk_diagnostics(&pilot_chains, None).max_rhat
    };
    let pilot_ess_per_draw = estimate_pilot_ess_per_draw(&pilot_diag, total_chains * pilot_n);
    // Explicitly discard all pilot draws (and NEVER reuse pilot terminal states in Phase 2!).
    drop(pilot_chains);

    if !explicit_request {
        if pilot_div_rate > 0.02 {
            return LockstepAttempt::Declined {
                reason: format!(
                    "Auto-topology declined LockstepW4Mams in pilot: divergence rate {pilot_div_rate:.3} > 0.02"
                ),
                spent_evals: current_used_evals(),
                spent_oracle_evals: current_oracle_evals(),
            };
        }
        let worst_pilot_rhat = pilot_diag.max_rhat.max(pilot_split_rhat);
        if !worst_pilot_rhat.is_finite() || worst_pilot_rhat > 1.15 {
            return LockstepAttempt::Declined {
                reason: format!(
                    "Auto-topology declined LockstepW4Mams in pilot: rhat {worst_pilot_rhat:.3} > 1.15 (possible multimodality or funnel)"
                ),
                spent_evals: current_used_evals(),
                spent_oracle_evals: current_oracle_evals(),
            };
        }
        if pilot_ess_per_draw < 0.05 {
            return LockstepAttempt::Declined {
                reason: format!(
                    "Auto-topology declined LockstepW4Mams in pilot: low pilot_ess_per_draw {pilot_ess_per_draw:.4} < 0.05"
                ),
                spent_evals: current_used_evals(),
                spent_oracle_evals: current_oracle_evals(),
            };
        }
    }

    let topology_frozen_in_warmup = true;
    let warmup_evals = eval_counter.load(Ordering::Relaxed);
    let warmup_seconds = clock.elapsed();

    // Commit deterministic Phase-2 horizon from strictly discarded pilot draws.
    let initial_horizon = compute_pilot_sized_horizon(
        te_cfg.target_ess,
        te_cfg.safety_x1000,
        total_chains,
        pilot_ess_per_draw,
        te_cfg.n_min,
        te_cfg.n_max,
    );
    let rhat_threshold = te_cfg.rhat_threshold_x1000 as f64 / 1000.0;
    let safety = (te_cfg.safety_x1000 as f64 / 1000.0).max(1.0);
    let diag_target_ess = (te_cfg.target_ess as f64) * safety;
    let diag_rhat_threshold = 1.0 + (rhat_threshold - 1.0) / safety;

    // P0-2: Decouple Phase-2 initial states and trajectories strictly from Phase-1b's pilot
    // starting states (`warm_states[k].thetas`). Every Phase-2 fresh block (diagnostic probe or
    // post-commit production) starts from freshly dispersed antithetic superchain positions
    // centered at the slow-window `warmup_mean` scaled by the frozen Phase-1a metric diagonal
    // (zero dependence on `warm_states[*].thetas`) and runs a fixed discarded frozen burn-in on a
    // disjoint RNG substream.
    let independent_burn_in = (warmup_n / 4).clamp(24, 128);
    let fresh_block_upper_evals = |draws: u64| -> u64 {
        draws
            .saturating_add(independent_burn_in as u64)
            .saturating_mul(upper_evals_per_draw)
            .saturating_add(frozen_init_evals.saturating_mul(2))
    };
    let cont_block_upper_evals = |draws: u64| -> u64 {
        draws
            .saturating_mul(upper_evals_per_draw)
            .saturating_add(frozen_init_evals)
    };

    // Helper: run a frozen burn-in from freshly dispersed independent starts (strictly discarded)
    // followed by `chunk_draws` frozen production draws under Phase-1a `warm_states`, returning
    // unpeeled chains, terminal density-space positions (for `BoundedGeometric` continuation), and
    // production divergence count.
    let run_fresh_block = |chunk_draws: usize,
                           mode_salt: u64,
                           phase_salt: u64,
                           round_idx: u64|
     -> Result<(Vec<Vec<Vec<f64>>>, Vec<[Vec<f64>; 4]>, u64), usize> {
        let init_seed = derive_seed(cascade_cfg.seed, mode_salt ^ phase_salt ^ 0x0001, round_idx);
        let burn_seed = derive_seed(cascade_cfg.seed, mode_salt ^ phase_salt ^ 0x0002, round_idx);
        let prod_seed = derive_seed(cascade_cfg.seed, mode_salt ^ phase_salt ^ 0x0003, round_idx);
        let fresh_starts =
            phase2_fresh_superchain_starts(dim, k_superchains, &warm_states, init_seed);
        let burn_fn = |k: usize| {
            let mut eval = CompiledDensityBatch4::new(density, &eval_counter);
            let st = &warm_states[k];
            let refs: [&[f64]; 4] = core::array::from_fn(|w| fresh_starts[k][w].as_slice());
            let chain_ids = [
                (4 * k) as u32,
                (4 * k + 1) as u32,
                (4 * k + 2) as u32,
                (4 * k + 3) as u32,
            ];
            run_mams_lockstep4_frozen_with_abort(
                &mut eval,
                refs,
                &st.metric,
                st.step_size,
                st.n_leapfrog,
                st.refresh_rate,
                independent_burn_in,
                burn_seed,
                chain_ids,
                Some(&step_abort),
            )
        };
        let burn_results: Vec<Result<[MamsChainOutput; 4], OracleError>> = if use_par {
            par_map(k_superchains, burn_fn)
        } else {
            with_serial_execution(|| par_map(k_superchains, burn_fn))
        };
        let mut post_burn: Vec<[Vec<f64>; 4]> = Vec::with_capacity(k_superchains);
        for (k, res) in burn_results.into_iter().enumerate() {
            let Ok(outs) = res else {
                return Err(k);
            };
            let next_k: [Vec<f64>; 4] = core::array::from_fn(|w| {
                outs[w]
                    .draws
                    .chunks_exact(dim)
                    .next_back()
                    .map_or_else(|| fresh_starts[k][w].clone(), <[f64]>::to_vec)
            });
            post_burn.push(next_k);
        }

        let chunk_fn = |k: usize| {
            let mut eval = CompiledDensityBatch4::new(density, &eval_counter);
            let st = &warm_states[k];
            let refs: [&[f64]; 4] = core::array::from_fn(|w| post_burn[k][w].as_slice());
            let chain_ids = [
                (4 * k) as u32,
                (4 * k + 1) as u32,
                (4 * k + 2) as u32,
                (4 * k + 3) as u32,
            ];
            run_mams_lockstep4_frozen_with_abort(
                &mut eval,
                refs,
                &st.metric,
                st.step_size,
                st.n_leapfrog,
                st.refresh_rate,
                chunk_draws,
                prod_seed,
                chain_ids,
                Some(&step_abort),
            )
        };
        let chunk_results: Vec<Result<[MamsChainOutput; 4], OracleError>> = if use_par {
            par_map(k_superchains, chunk_fn)
        } else {
            with_serial_execution(|| par_map(k_superchains, chunk_fn))
        };

        let mut chunk_chains: Vec<Vec<Vec<f64>>> = Vec::with_capacity(total_chains);
        let mut next_thetas: Vec<[Vec<f64>; 4]> = Vec::with_capacity(k_superchains);
        let mut chunk_divs = 0_u64;
        for (k, res) in chunk_results.into_iter().enumerate() {
            let Ok(outs) = res else {
                return Err(k);
            };
            let mut next_k: [Vec<f64>; 4] = core::array::from_fn(|_| Vec::new());
            for (w, out_w) in outs.iter().enumerate() {
                chunk_divs += out_w.n_divergent;
                let ch = unpack_mams_draws(out_w, dim);
                next_k[w] = ch
                    .last()
                    .cloned()
                    .unwrap_or_else(|| post_burn[k][w].clone());
                chunk_chains.push(ch);
            }
            next_thetas.push(next_k);
        }
        if let Some(comp) = certified.as_ref() {
            comp.unpeel_chains(&mut chunk_chains);
        }
        Ok((chunk_chains, next_thetas, chunk_divs))
    };

    // ---- Phase 2: Pre-committed frozen production chunks (ZERO mid-chunk peeking) ----
    let mut retained_chains: Vec<Vec<Vec<f64>>> = Vec::new();
    let mut total_prod_divs = 0_u64;
    let mut discarded_production_draws = 0_u64;
    let mut expected_horizon = initial_horizon;
    let mut final_ext = 0_u64;
    let mut final_diag = ChunkDiagnostics {
        min_bulk_ess: 0.0,
        min_tail_ess: 0.0,
        min_ess: 0.0,
        max_rhat: f64::INFINITY,
    };
    let mut target_reached = false;
    let mut budget_stopped = false;

    match te_cfg.extension_mode {
        TargetEssExtensionMode::DiscardAndDouble | TargetEssExtensionMode::IndependentPilot => {
            // P0-1 (1-for-1 with `V011TargetEssStopping.lean` `discardAndDouble_unconditional_unbiased`):
            // Any block whose own diagnostics are inspected to choose horizon `N` MUST ALWAYS be
            // discarded (even at `r = 0`), followed by a fresh independent post-commit block of
            // length `N` drawn unconditionally (never gated on its own diagnostics).
            let mode_salt: u64 =
                if te_cfg.extension_mode == TargetEssExtensionMode::IndependentPilot {
                    0x4950_0000
                } else {
                    0x4444_0000
                };
            const DIAG_SALT: u64 = 0x0010_0000;
            const PROD_SALT: u64 = 0x0020_0000;

            let mut chosen_r = 0_u64;
            let mut committed_horizon = initial_horizon;

            // Step 2A: Diagnostic prefix search (only when an extension choice actually exists).
            if te_cfg.max_extensions > 0 && initial_horizon < te_cfg.n_max {
                for ext in 0..=te_cfg.max_extensions {
                    let horizon_k = initial_horizon
                        .saturating_mul(1_u64 << ext)
                        .min(te_cfg.n_max);
                    if ext == te_cfg.max_extensions || horizon_k >= te_cfg.n_max {
                        // No further choice remains: reaching `ext` was determined solely by
                        // already-discarded diagnostic blocks `0..ext`. Commit `horizon_k` if
                        // budget fits a single post-commit block.
                        let post_needed =
                            fresh_block_upper_evals(horizon_k).saturating_add(audit_reserve);
                        if budget.can_afford_evals(
                            current_used_evals(),
                            post_needed,
                            clock.elapsed(),
                        ) {
                            chosen_r = ext;
                            committed_horizon = horizon_k;
                        } else {
                            budget_stopped = true;
                        }
                        break;
                    }

                    // Reserve enough budget for BOTH this diagnostic block AND a subsequent
                    // unconditional post-commit block of at least `horizon_k`.
                    let diag_plus_post = fresh_block_upper_evals(horizon_k)
                        .saturating_mul(2)
                        .saturating_add(audit_reserve);
                    if !budget.can_afford_evals(
                        current_used_evals(),
                        diag_plus_post,
                        clock.elapsed(),
                    ) {
                        let single_post =
                            fresh_block_upper_evals(horizon_k).saturating_add(audit_reserve);
                        if budget.can_afford_evals(
                            current_used_evals(),
                            single_post,
                            clock.elapsed(),
                        ) {
                            chosen_r = ext;
                            committed_horizon = horizon_k;
                        }
                        budget_stopped = true;
                        break;
                    }

                    let Ok((diag_chains, _diag_thetas, _diag_divs)) =
                        run_fresh_block(horizon_k as usize, mode_salt, DIAG_SALT, ext)
                    else {
                        budget_stopped = true;
                        break;
                    };
                    let diag_k = compute_chunk_diagnostics(&diag_chains, Some(4));
                    let diag_passed = diag_k.min_ess >= diag_target_ess
                        && diag_k.max_rhat.is_finite()
                        && diag_k.max_rhat <= diag_rhat_threshold;
                    // ALWAYS discard every inspected diagnostic block (including at `r = 0`).
                    let actual_diag_draws: u64 = diag_chains.iter().map(|c| c.len() as u64).sum();
                    discarded_production_draws += actual_diag_draws;
                    drop(diag_chains);

                    chosen_r = ext;
                    committed_horizon = horizon_k;
                    if diag_passed {
                        break;
                    }
                }
            }

            // Step 2B: Unconditional fresh independent post-commit block of length
            // `committed_horizon` (NEVER gated or retried on its own diagnostics).
            let post_upper_needed =
                fresh_block_upper_evals(committed_horizon).saturating_add(audit_reserve);
            if !budget.can_afford_evals(current_used_evals(), post_upper_needed, clock.elapsed()) {
                return LockstepAttempt::Declined {
                    reason: format!(
                        "evaluation or wall-clock budget exhausted before LockstepW4Mams post-commit block (needed up to {post_upper_needed} evals)"
                    ),
                    spent_evals: current_used_evals(),
                    spent_oracle_evals: current_oracle_evals(),
                };
            }
            match run_fresh_block(committed_horizon as usize, mode_salt, PROD_SALT, chosen_r) {
                Ok((prod_chains, _prod_thetas, prod_divs)) => {
                    retained_chains = prod_chains;
                    total_prod_divs = prod_divs;
                    expected_horizon = committed_horizon;
                    final_ext = chosen_r;
                    final_diag = compute_chunk_diagnostics(&retained_chains, Some(4));
                    target_reached = final_diag.min_ess >= te_cfg.target_ess as f64
                        && final_diag.max_rhat.is_finite()
                        && final_diag.max_rhat <= rhat_threshold;
                }
                Err(k) => {
                    return LockstepAttempt::Declined {
                        reason: format!(
                            "LockstepW4Mams post-commit production block failed or hit budget on superchain {k}; fell back to SingleChainPerCore"
                        ),
                        spent_evals: current_used_evals(),
                        spent_oracle_evals: current_oracle_evals(),
                    };
                }
            }
        }
        TargetEssExtensionMode::BoundedGeometric => {
            // Opt-in `BoundedChunkExtension`: round 0 starts from freshly dispersed independent
            // starts + discarded frozen burn-in (decoupled from Phase-1b pilot), and `ext > 0`
            // genuinely continues from `cur_thetas` under frozen Phase-1a `warm_states` with zero
            // warmup re-runs.
            const BG_MODE_SALT: u64 = 0x4247_0000;
            const BG_PROD_SALT: u64 = 0x0020_0000;
            let mut cur_thetas: Vec<[Vec<f64>; 4]> = Vec::new();

            for ext in 0..=te_cfg.max_extensions {
                let horizon_k = initial_horizon
                    .saturating_mul(1_u64 << ext)
                    .min(te_cfg.n_max);
                let chunk_draws = if ext > 0 {
                    let already = retained_chains.first().map_or(0, Vec::len) as u64;
                    let remaining = horizon_k.saturating_sub(already);
                    if remaining == 0 {
                        break;
                    }
                    remaining as usize
                } else {
                    horizon_k as usize
                };

                let upper_needed_evals = if ext == 0 {
                    fresh_block_upper_evals(chunk_draws as u64).saturating_add(audit_reserve)
                } else {
                    cont_block_upper_evals(chunk_draws as u64).saturating_add(audit_reserve)
                };
                if !budget.can_afford_evals(
                    current_used_evals(),
                    upper_needed_evals,
                    clock.elapsed(),
                ) {
                    if ext == 0 {
                        return LockstepAttempt::Declined {
                            reason: format!(
                                "evaluation or wall-clock budget exhausted before LockstepW4Mams Phase-2 round 0 (needed up to {upper_needed_evals} evals)"
                            ),
                            spent_evals: current_used_evals(),
                            spent_oracle_evals: current_oracle_evals(),
                        };
                    }
                    budget_stopped = true;
                    break;
                }

                let round_res = if ext == 0 {
                    run_fresh_block(chunk_draws, BG_MODE_SALT, BG_PROD_SALT, 0)
                } else {
                    let round_seed = derive_seed(cascade_cfg.seed, 0x5052_4F44, ext);
                    let chunk_fn = |k: usize| {
                        let mut eval = CompiledDensityBatch4::new(density, &eval_counter);
                        let st = &warm_states[k];
                        let refs: [&[f64]; 4] =
                            core::array::from_fn(|w| cur_thetas[k][w].as_slice());
                        let chain_ids = [
                            (4 * k) as u32,
                            (4 * k + 1) as u32,
                            (4 * k + 2) as u32,
                            (4 * k + 3) as u32,
                        ];
                        run_mams_lockstep4_frozen_with_abort(
                            &mut eval,
                            refs,
                            &st.metric,
                            st.step_size,
                            st.n_leapfrog,
                            st.refresh_rate,
                            chunk_draws,
                            round_seed,
                            chain_ids,
                            Some(&step_abort),
                        )
                    };
                    let chunk_results: Vec<Result<[MamsChainOutput; 4], OracleError>> = if use_par {
                        par_map(k_superchains, chunk_fn)
                    } else {
                        with_serial_execution(|| par_map(k_superchains, chunk_fn))
                    };
                    let mut chunk_chains: Vec<Vec<Vec<f64>>> = Vec::with_capacity(total_chains);
                    let mut next_thetas: Vec<[Vec<f64>; 4]> = Vec::with_capacity(k_superchains);
                    let mut chunk_divs = 0_u64;
                    let mut chunk_failed: Option<usize> = None;
                    for (k, res) in chunk_results.into_iter().enumerate() {
                        let Ok(outs) = res else {
                            chunk_failed = Some(k);
                            break;
                        };
                        let mut next_k: [Vec<f64>; 4] = core::array::from_fn(|_| Vec::new());
                        for (w, out_w) in outs.iter().enumerate() {
                            chunk_divs += out_w.n_divergent;
                            let ch = unpack_mams_draws(out_w, dim);
                            next_k[w] = ch
                                .last()
                                .cloned()
                                .unwrap_or_else(|| cur_thetas[k][w].clone());
                            chunk_chains.push(ch);
                        }
                        next_thetas.push(next_k);
                    }
                    if let Some(k) = chunk_failed {
                        Err(k)
                    } else {
                        if let Some(comp) = certified.as_ref() {
                            comp.unpeel_chains(&mut chunk_chains);
                        }
                        Ok((chunk_chains, next_thetas, chunk_divs))
                    }
                };

                let (chunk_chains, next_thetas, chunk_divs) = match round_res {
                    Ok(v) => v,
                    Err(k) => {
                        if !retained_chains.is_empty() {
                            budget_stopped = true;
                            break;
                        }
                        return LockstepAttempt::Declined {
                            reason: format!(
                                "LockstepW4Mams production chunk failed or hit budget on superchain {k}; fell back to SingleChainPerCore"
                            ),
                            spent_evals: current_used_evals(),
                            spent_oracle_evals: current_oracle_evals(),
                        };
                    }
                };

                if ext > 0 {
                    for (dst, mut src) in retained_chains.iter_mut().zip(chunk_chains) {
                        dst.append(&mut src);
                    }
                    total_prod_divs += chunk_divs;
                } else {
                    retained_chains = chunk_chains;
                    total_prod_divs = chunk_divs;
                }
                cur_thetas = next_thetas;

                let current_len = retained_chains.iter().map(Vec::len).min().unwrap_or(0) as u64;
                expected_horizon = horizon_k;
                final_ext = ext;
                final_diag = compute_chunk_diagnostics(&retained_chains, Some(4));
                target_reached = final_diag.min_ess >= te_cfg.target_ess as f64
                    && final_diag.max_rhat.is_finite()
                    && final_diag.max_rhat <= rhat_threshold;

                if target_reached || ext == te_cfg.max_extensions || current_len >= te_cfg.n_max {
                    break;
                }

                let next_horizon = initial_horizon
                    .saturating_mul(1_u64 << (ext + 1))
                    .min(te_cfg.n_max);
                let next_chunk_draws = next_horizon.saturating_sub(current_len);
                let next_upper_needed =
                    cont_block_upper_evals(next_chunk_draws).saturating_add(audit_reserve);
                if next_chunk_draws == 0
                    || !budget.can_afford_evals(
                        current_used_evals(),
                        next_upper_needed,
                        clock.elapsed(),
                    )
                {
                    budget_stopped = true;
                    break;
                }
            }
        }
    }

    let final_horizon = retained_chains.iter().map(Vec::len).min().unwrap_or(0) as u64;
    let budget_truncated = retained_chains.len() != total_chains
        || retained_chains
            .iter()
            .any(|c| (c.len() as u64) < expected_horizon);
    if budget_truncated {
        budget_stopped = true;
        target_reached = false;
    }
    if final_horizon < te_cfg.n_min {
        target_reached = false;
    }
    let no_mid_chunk_peeking = !budget_truncated;

    // Preserve `v06_density_gate`: audit final released draws against the oracle when using a
    // lifted `CompiledTarget`.
    let compiled_active = certified.is_some();
    let (oracle_evals, check_evals) = if let Some(comp) = certified.as_mut() {
        if let Err(e) = comp.audit(&retained_chains, false) {
            return LockstepAttempt::Declined {
                reason: format!(
                    "LockstepW4Mams compiled-density audit failed ({e}); fell back to SingleChainPerCore"
                ),
                spent_evals: eval_counter.load(Ordering::Relaxed)
                    + prior_failed_cert_evals
                    + comp.check_evals(),
                spent_oracle_evals: prior_failed_cert_oracle_evals
                    + comp.checks()
                    + comp.hvp_evals(),
            };
        }
        (comp.checks() + comp.hvp_evals(), comp.check_evals())
    } else {
        // Direct GraphTarget without separate oracle wrapper: count compiled evals as oracle evals.
        (eval_counter.load(Ordering::Relaxed), 0_u64)
    };

    let total_evals = eval_counter.load(Ordering::Relaxed) + prior_failed_cert_evals + check_evals;
    let total_seconds = clock.elapsed();
    let gate_input = te_cfg.gate_input_from_runtime(
        TargetEssTopology::LockstepW4Mams,
        k_superchains as u64,
        4,
        topology_frozen_in_warmup,
        metric_frozen_in_warmup,
        no_mid_chunk_peeking,
    );
    let gate_passed =
        !budget_truncated && final_horizon >= te_cfg.n_min && check_target_ess_gate(&gate_input);
    let receipt_tag = classify_target_ess_receipt_tag(te_cfg.extension_mode);
    let mut topology_reason = if explicit_request {
        format!(
            "Explicit LockstepW4Mams ({k_superchains}x4={total_chains} chains, SharedSuperchain warmup frozen)"
        )
    } else {
        format!(
            "Auto-topology selected LockstepW4Mams ({k_superchains}x4={total_chains} chains, 4-wide CompiledDensity, dim={dim}, pilot nested_rhat={:.3})",
            pilot_diag.max_rhat
        )
    };
    if budget_stopped {
        topology_reason.push_str(" [stopped early on shared max_evals/max_seconds budget]");
    }
    let receipt = TargetEssReceipt {
        target_ess: te_cfg.target_ess,
        chosen_topology: TargetEssTopology::LockstepW4Mams,
        extension_mode: te_cfg.extension_mode,
        receipt_tag,
        n_superchains: k_superchains as u64,
        lanes_per_superchain: 4,
        n_chains: total_chains,
        pilot_ess_per_draw,
        initial_horizon,
        committed_horizon: final_horizon,
        n_extensions: final_ext,
        discarded_production_draws,
        achieved_min_bulk_ess: final_diag.min_bulk_ess,
        achieved_min_tail_ess: final_diag.min_tail_ess,
        achieved_min_ess: final_diag.min_ess,
        achieved_max_rhat: final_diag.max_rhat,
        used_nested_rhat: true,
        rhat_threshold,
        target_reached,
        gate_passed,
        gate_input,
        topology_reason: topology_reason.clone(),
    };

    let mean_step_size =
        warm_states.iter().map(|s| s.step_size).sum::<f64>() / k_superchains as f64;
    let diag = CascadeDiagnostics {
        cascade_version: "0.11.0-target-ess".to_owned(),
        output_contract: cascade_cfg.output_contract,
        dim: target.dim(),
        kernel: Some(CascadeKernel::LockstepW4Mams),
        compiled_density_active: compiled_active,
        oracle_evals,
        step_size: mean_step_size,
        thin: 1,
        n_divergent: total_prod_divs,
        warmup_evals,
        warmup_draws_per_chain: warmup_n + pilot_n,
        kernel_warmup_evals: warmup_evals,
        sampling_evals: total_evals.saturating_sub(warmup_evals),
        total_evals,
        max_evals: cascade_cfg.max_evals as u64,
        warmup_seconds,
        kernel_warmup_seconds: warmup_seconds,
        sampling_seconds: (total_seconds - warmup_seconds).max(0.0),
        total_seconds,
        n_chains: total_chains,
        draws_per_chain: final_horizon as usize,
        requested_draws_per_chain: final_horizon as usize,
        target_ess_receipt: Some(receipt),
        notes: vec![topology_reason],
        ..CascadeDiagnostics::default()
    };

    LockstepAttempt::Completed(Box::new(CascadeOutput {
        chains: retained_chains,
        log_weights: None,
        integral_estimate: None,
        abstained: false,
        abstain_reason: None,
        diagnostics: diag,
    }))
}

/// Execute the `target_ess` zero-bias adaptive-horizon and auto-topology sampling engine.
///
/// Called automatically by [`run_cascade_with_model`] whenever `cfg.target_ess` is `Some(...)`.
pub fn run_cascade_target_ess<T: Target + Sync>(
    target: &T,
    model_graph: Option<&ModelGraph>,
    cfg: &CascadeConfig,
    te_cfg: &TargetEssConfig,
) -> CascadeOutput {
    let clock = Stopwatch::start();
    if let Err(err) = te_cfg.validate() {
        return CascadeOutput {
            chains: Vec::new(),
            log_weights: None,
            integral_estimate: None,
            abstained: true,
            abstain_reason: Some(format!("invalid TargetEssConfig: {err}")),
            diagnostics: CascadeDiagnostics {
                dim: target.dim(),
                output_contract: cfg.output_contract,
                ..CascadeDiagnostics::default()
            },
        };
    }

    let dim = target.dim();
    let mut fallback_reason: Option<String> = None;

    // ---- Phase 1: Warmup-frozen topology selection ----
    let try_lockstep = match te_cfg.topology {
        TargetEssTopologyPreference::SingleChainPerCore => {
            fallback_reason = Some("Explicit SingleChainPerCore requested".to_owned());
            false
        }
        TargetEssTopologyPreference::GpuManyChain => {
            fallback_reason = Some(
                "GpuManyChain requested without active GPU backend; froze SingleChainPerCore in warmup"
                    .to_owned(),
            );
            false
        }
        TargetEssTopologyPreference::LockstepW4Mams => {
            if dim < 2 {
                fallback_reason = Some(format!(
                    "LockstepW4Mams requires dim >= 2 (got dim={dim}); froze SingleChainPerCore in warmup"
                ));
                false
            } else if cfg.output_contract != OutputContract::IndependentBatch {
                fallback_reason = Some(
                    "LockstepW4Mams requires OutputContract::IndependentBatch; froze SingleChainPerCore in warmup"
                        .to_owned(),
                );
                false
            } else if !cfg.enable_compiled_density {
                fallback_reason = Some(
                    "LockstepW4Mams declined because enable_compiled_density=false; froze SingleChainPerCore in warmup"
                        .to_owned(),
                );
                false
            } else {
                true
            }
        }
        TargetEssTopologyPreference::Auto => {
            let avx2_ok = host_supports_avx2_fma() || te_cfg.force_avx2_eligible;
            let unimodal_ir = model_graph.is_none_or(|mg| {
                !mg.has_log_sum_exp
                    && mg.funnel_edges.is_empty()
                    && mg.sv_tridiag_transport.is_none()
                    && mg.bym2_guarded_transport.is_none()
                    && !mg.has_verified_ess_asis_gp()
            });
            if !avx2_ok {
                fallback_reason = Some(
                    "Auto-topology selected SingleChainPerCore (AVX2+FMA not detected on host)"
                        .to_owned(),
                );
                false
            } else if dim < 4 {
                fallback_reason = Some(format!(
                    "Auto-topology selected SingleChainPerCore (dim={dim} < 4)"
                ));
                false
            } else if !unimodal_ir {
                fallback_reason = Some(
                    "Auto-topology selected SingleChainPerCore (multimodal/funnel/structural transport IR detected)"
                        .to_owned(),
                );
                false
            } else if cfg.force_kernel.is_some()
                || cfg.output_contract != OutputContract::IndependentBatch
            {
                fallback_reason = Some(
                    "Auto-topology selected SingleChainPerCore (explicit kernel or non-IndependentBatch contract)"
                        .to_owned(),
                );
                false
            } else {
                true
            }
        }
    };

    let mut prior_spent_evals: u64 = 0;
    let mut prior_spent_oracle_evals: u64 = 0;

    if try_lockstep {
        let explicit = te_cfg.topology == TargetEssTopologyPreference::LockstepW4Mams;
        // Prefer certified `CompiledTarget` from `ModelGraph`; fall back to direct
        // `target.compiled_density()` (e.g., `GraphTarget` in direct Rust tests).
        let (certified_opt, failed_cert_evals, failed_cert_oracle_evals) =
            certify_compiled_for_lockstep(target, model_graph, cfg);
        prior_spent_evals = prior_spent_evals.saturating_add(failed_cert_evals);
        prior_spent_oracle_evals =
            prior_spent_oracle_evals.saturating_add(failed_cert_oracle_evals);
        if let Some(certified) = certified_opt {
            let density_clone = certified.compiled_density().clone();
            match try_run_lockstep_w4_target_ess(
                target,
                &density_clone,
                Some(certified),
                failed_cert_evals,
                failed_cert_oracle_evals,
                cfg,
                te_cfg,
                explicit,
                clock,
            ) {
                LockstepAttempt::Completed(out) => return *out,
                LockstepAttempt::Declined {
                    reason,
                    spent_evals,
                    spent_oracle_evals,
                } => {
                    prior_spent_evals = spent_evals;
                    prior_spent_oracle_evals = spent_oracle_evals;
                    fallback_reason = Some(reason);
                }
            }
        } else if cfg.enable_compiled_density
            && let Some(cd) = target
                .compiled_density()
                .filter(|d| d.supports_native_4wide())
        {
            match try_run_lockstep_w4_target_ess(
                target,
                cd,
                None,
                failed_cert_evals,
                failed_cert_oracle_evals,
                cfg,
                te_cfg,
                explicit,
                clock,
            ) {
                LockstepAttempt::Completed(out) => return *out,
                LockstepAttempt::Declined {
                    reason,
                    spent_evals,
                    spent_oracle_evals,
                } => {
                    prior_spent_evals = spent_evals;
                    prior_spent_oracle_evals = spent_oracle_evals;
                    fallback_reason = Some(reason);
                }
            }
        } else {
            fallback_reason = Some(if cfg.enable_compiled_density {
                "Auto-topology selected SingleChainPerCore (target lacks 4-wide CompiledDensity)"
                    .to_owned()
            } else {
                "Auto-topology selected SingleChainPerCore (enable_compiled_density=false)"
                    .to_owned()
            });
        }
    }

    // ---- SingleChainPerCore Cascade Two-Phase Adaptive Engine ----
    // P1-1: `SingleChainPerCore` dispatches through `run_cascade_with_model` (which runs full
    // Layer-1/Layer-2 warmup, transport construction, and optional `log_weights` /
    // `integral_estimate` estimation per call) and therefore cannot continue frozen warmup state
    // across `BoundedGeometric` chunks without re-warming and mismatching `log_weights` /
    // `integral_estimate`. Fail closed explicitly rather than re-warming and falsely stamping
    // `metric_frozen_in_warmup: true`.
    if te_cfg.extension_mode == TargetEssExtensionMode::BoundedGeometric {
        return CascadeOutput {
            chains: Vec::new(),
            log_weights: None,
            integral_estimate: None,
            abstained: true,
            abstain_reason: Some(
                "SingleChainPerCore does not support BoundedGeometric frozen-state chunk continuation without re-running warmup (would violate metric_frozen_in_warmup and log_weights/integral_estimate consistency); use DiscardAndDouble, IndependentPilot, or LockstepW4Mams"
                    .to_owned(),
            ),
            diagnostics: CascadeDiagnostics {
                dim: target.dim(),
                output_contract: cfg.output_contract,
                total_evals: prior_spent_evals,
                oracle_evals: prior_spent_oracle_evals,
                warmup_evals: prior_spent_evals,
                max_evals: cfg.max_evals as u64,
                total_seconds: clock.elapsed(),
                ..CascadeDiagnostics::default()
            },
        };
    }

    let budget = SharedBudget::from_cascade_cfg(cfg);
    let topology_frozen_in_warmup = true;
    let metric_frozen_in_warmup = true;
    let mut topology_reason =
        fallback_reason.unwrap_or_else(|| "Auto-topology selected SingleChainPerCore".to_owned());
    let n_chains = cfg.n_chains.max(1);
    let pilot_n = te_cfg.pilot_draws_per_chain.max(32);

    let mut base_cfg = cfg.clone();
    base_cfg.target_ess = None; // Prevent recursion inside `run_cascade_with_model`.
    base_cfg.n_chains = n_chains;

    // Phase 1: Strictly discarded pilot run for deterministic horizon sizing, seeded with any
    // evaluations already spent during a declined LockstepW4Mams attempt (P1-2a).
    if budget.is_exhausted(prior_spent_evals, clock.elapsed()) {
        return CascadeOutput {
            chains: Vec::new(),
            log_weights: None,
            integral_estimate: None,
            abstained: true,
            abstain_reason: Some(
                "evaluation or wall-clock budget exhausted before Phase-1 pilot".to_owned(),
            ),
            diagnostics: CascadeDiagnostics {
                dim: target.dim(),
                output_contract: cfg.output_contract,
                total_evals: prior_spent_evals,
                oracle_evals: prior_spent_oracle_evals,
                warmup_evals: prior_spent_evals,
                max_evals: cfg.max_evals as u64,
                total_seconds: clock.elapsed(),
                ..CascadeDiagnostics::default()
            },
        };
    }
    let mut pilot_cfg = base_cfg.clone();
    pilot_cfg.draws_per_chain = pilot_n;
    pilot_cfg.seed = derive_seed(cfg.seed, 0x5343_5049, 0);
    if let Some(rem) = budget.remaining_evals(prior_spent_evals) {
        let pilot_cap = ((rem as f64) * cfg.warmup_frac.clamp(0.10, 0.50)).ceil() as u64;
        pilot_cfg.max_evals = usize::try_from(pilot_cap.max(1).min(rem)).unwrap_or(usize::MAX);
    }
    if let Some(rem_secs) = budget.remaining_seconds(clock.elapsed()) {
        let pilot_secs = (rem_secs * cfg.warmup_frac.clamp(0.10, 0.50)).min(rem_secs);
        pilot_cfg.max_seconds = Some(pilot_secs);
    }
    let mut pilot_out = run_cascade_with_model(target, model_graph, &pilot_cfg);
    if pilot_out.abstained || pilot_out.chains.is_empty() {
        pilot_out.diagnostics.total_evals = pilot_out
            .diagnostics
            .total_evals
            .saturating_add(prior_spent_evals);
        pilot_out.diagnostics.oracle_evals = pilot_out
            .diagnostics
            .oracle_evals
            .saturating_add(prior_spent_oracle_evals);
        pilot_out.diagnostics.warmup_evals = pilot_out
            .diagnostics
            .warmup_evals
            .saturating_add(prior_spent_evals);
        pilot_out.diagnostics.max_evals = cfg.max_evals as u64;
        pilot_out.diagnostics.total_seconds = clock.elapsed();
        return pilot_out;
    }
    let pilot_total_draws: usize = pilot_out.chains.iter().map(Vec::len).sum();
    let pilot_completed_draws = pilot_out
        .chains
        .iter()
        .map(Vec::len)
        .min()
        .unwrap_or(1)
        .max(1);
    let pilot_diag = compute_chunk_diagnostics(&pilot_out.chains, None);
    let pilot_ess_per_draw = estimate_pilot_ess_per_draw(&pilot_diag, pilot_total_draws);
    let pilot_evals = pilot_out.diagnostics.total_evals;
    let pilot_oracle_evals = pilot_out.diagnostics.oracle_evals;
    let pilot_warmup_est = pilot_out.diagnostics.warmup_evals;
    let pilot_sampling_est = pilot_evals.saturating_sub(pilot_warmup_est);
    let pilot_seconds = clock.elapsed();
    // Explicitly discard all pilot draws before Phase 2!
    drop(pilot_out);

    let est_round_evals = |horizon: u64| -> u64 {
        let samp = ((pilot_sampling_est as f64) * (horizon as f64) / (pilot_completed_draws as f64))
            .ceil()
            .max(1.0) as u64;
        pilot_warmup_est.saturating_add(samp)
    };

    let initial_horizon = compute_pilot_sized_horizon(
        te_cfg.target_ess,
        te_cfg.safety_x1000,
        n_chains,
        pilot_ess_per_draw,
        te_cfg.n_min,
        te_cfg.n_max,
    );
    let rhat_threshold = te_cfg.rhat_threshold_x1000 as f64 / 1000.0;
    let safety = (te_cfg.safety_x1000 as f64 / 1000.0).max(1.0);
    // Finite-sample rank-split-Rhat stability floor for unconditional post-commit draws:
    // for M = 2*C split chains, SD(Rhat - 1) ~ sqrt(2 / (M - 1)) / N_eff_per_chain, so a
    // fresh independent draw needs ~3*SD headroom below `eps = rhat_threshold - 1` when
    // safety buffering is enabled (`safety > 1.0`) to clear `rhat_threshold` reliably without
    // selection-biased cherry-picking. Strictly deterministic in `(n_chains, rhat_threshold, safety)`.
    let split_rhat_ess_floor = if safety > 1.0 && n_chains >= 2 {
        let eps = (rhat_threshold - 1.0).max(1e-4);
        let m_minus_1 = (2 * n_chains - 1) as f64;
        (n_chains as f64) * 3.0 * (2.0 / m_minus_1).sqrt() / eps
    } else {
        0.0
    };
    let diag_target_ess = ((te_cfg.target_ess as f64) * safety).max(split_rhat_ess_floor);
    let diag_rhat_threshold = 1.0 + (rhat_threshold - 1.0) / safety;

    // Phase 2 (P0-1 + P1-2): 1-for-1 with `V011TargetEssStopping.lean`:
    // - Step 2A: When `max_extensions > 0 && initial_horizon < n_max`, run diagnostic blocks
    //   `D^{(ext)}` on disjoint seeds, ALWAYS discarding every inspected block (even at `r = 0`)
    //   and treating any budget-truncated block (`c.len() < horizon_k`) as a budget stop.
    // - Step 2B: Draw a fresh independent post-commit block `X^{prod}` of length
    //   `committed_horizon` unconditionally (never gated on its own diagnostics), checking for
    //   budget truncation so `gate_passed: true` is NEVER stamped on a truncated or sub-`n_min`
    //   result.
    let mode_salt: u64 = if te_cfg.extension_mode == TargetEssExtensionMode::IndependentPilot {
        0x5343_4900
    } else {
        0x5343_4400
    };
    const SC_DIAG_SALT: u64 = 0x0000_0010;
    const SC_PROD_SALT: u64 = 0x0000_0020;

    let mut cum_evals = prior_spent_evals.saturating_add(pilot_evals);
    let mut cum_oracle_evals = prior_spent_oracle_evals.saturating_add(pilot_oracle_evals);
    let mut discarded_production_draws = 0_u64;
    let mut chosen_r = 0_u64;
    let mut committed_horizon = initial_horizon;
    let mut budget_stopped = false;

    if te_cfg.max_extensions > 0 && initial_horizon < te_cfg.n_max {
        for ext in 0..=te_cfg.max_extensions {
            if budget.is_exhausted(cum_evals, clock.elapsed()) {
                budget_stopped = true;
                break;
            }
            let horizon_k = initial_horizon
                .saturating_mul(1_u64 << ext)
                .min(te_cfg.n_max);
            if ext == te_cfg.max_extensions || horizon_k >= te_cfg.n_max {
                // No further choice remains: commit `horizon_k` if estimated budget fits one
                // post-commit block (with modest 1.15x margin for variable WALNUTS trajectories).
                let need = ((est_round_evals(horizon_k) as f64) * 1.15).ceil() as u64;
                if budget.can_afford_evals(cum_evals, need, clock.elapsed()) {
                    chosen_r = ext;
                    committed_horizon = horizon_k;
                } else {
                    budget_stopped = true;
                }
                break;
            }

            // Reserve budget for BOTH this diagnostic block AND a subsequent unconditional
            // post-commit block of at least `horizon_k` (with 1.25x safety margin for variable
            // trajectory lengths).
            let diag_plus_post =
                ((est_round_evals(horizon_k).saturating_mul(2) as f64) * 1.25).ceil() as u64;
            if !budget.can_afford_evals(cum_evals, diag_plus_post, clock.elapsed()) {
                let single_post = ((est_round_evals(horizon_k) as f64) * 1.15).ceil() as u64;
                if budget.can_afford_evals(cum_evals, single_post, clock.elapsed()) {
                    chosen_r = ext;
                    committed_horizon = horizon_k;
                }
                budget_stopped = true;
                break;
            }

            let mut diag_cfg = base_cfg.clone();
            diag_cfg.draws_per_chain = horizon_k as usize;
            diag_cfg.seed = derive_seed(cfg.seed, mode_salt ^ SC_DIAG_SALT, ext);
            if let Some(rem) = budget.remaining_evals(cum_evals) {
                diag_cfg.max_evals = usize::try_from(rem).unwrap_or(usize::MAX);
            }
            diag_cfg.max_seconds = budget.remaining_seconds(clock.elapsed());

            let out = run_cascade_with_model(target, model_graph, &diag_cfg);
            cum_evals = cum_evals.saturating_add(out.diagnostics.total_evals);
            cum_oracle_evals = cum_oracle_evals.saturating_add(out.diagnostics.oracle_evals);

            let diag_drawn: u64 = out.chains.iter().map(|c| c.len() as u64).sum();
            let diag_truncated = out.abstained
                || out.chains.len() != n_chains
                || out.chains.iter().any(|c| c.len() < horizon_k as usize);
            discarded_production_draws += diag_drawn;

            if diag_truncated {
                // P1-2: Treat any truncated diagnostic extension (`c.len() < chunk_draws`) as a
                // budget stop and NEVER use its partial draws to advance horizon or replace a
                // valid horizon.
                budget_stopped = true;
                break;
            }

            let diag_k = compute_chunk_diagnostics(&out.chains, None);
            let diag_passed = diag_k.min_ess >= diag_target_ess
                && diag_k.max_rhat.is_finite()
                && diag_k.max_rhat <= diag_rhat_threshold;
            // ALWAYS discard the inspected diagnostic block (even at `r = 0`).
            drop(out);

            chosen_r = ext;
            committed_horizon = horizon_k;
            if diag_passed {
                break;
            }
        }
    }

    if budget.is_exhausted(cum_evals, clock.elapsed()) {
        return CascadeOutput {
            chains: Vec::new(),
            log_weights: None,
            integral_estimate: None,
            abstained: true,
            abstain_reason: Some(
                "evaluation or wall-clock budget exhausted before Phase-2 post-commit production"
                    .to_owned(),
            ),
            diagnostics: CascadeDiagnostics {
                dim: target.dim(),
                output_contract: cfg.output_contract,
                total_evals: cum_evals,
                oracle_evals: cum_oracle_evals,
                warmup_evals: prior_spent_evals.saturating_add(pilot_evals),
                max_evals: cfg.max_evals as u64,
                total_seconds: clock.elapsed(),
                ..CascadeDiagnostics::default()
            },
        };
    }

    // Step 2B: Unconditional fresh independent post-commit production block of length
    // `committed_horizon` (never gated or retried on its own diagnostics).
    let mut prod_cfg = base_cfg.clone();
    prod_cfg.draws_per_chain = committed_horizon as usize;
    prod_cfg.seed = derive_seed(cfg.seed, mode_salt ^ SC_PROD_SALT, chosen_r);
    if let Some(rem) = budget.remaining_evals(cum_evals) {
        prod_cfg.max_evals = usize::try_from(rem).unwrap_or(usize::MAX);
    }
    prod_cfg.max_seconds = budget.remaining_seconds(clock.elapsed());

    let mut final_out = run_cascade_with_model(target, model_graph, &prod_cfg);
    cum_evals = cum_evals.saturating_add(final_out.diagnostics.total_evals);
    cum_oracle_evals = cum_oracle_evals.saturating_add(final_out.diagnostics.oracle_evals);

    if final_out.abstained || final_out.chains.is_empty() {
        final_out.diagnostics.total_evals = cum_evals;
        final_out.diagnostics.oracle_evals = cum_oracle_evals;
        final_out.diagnostics.warmup_evals = final_out
            .diagnostics
            .warmup_evals
            .saturating_add(prior_spent_evals)
            .saturating_add(pilot_evals);
        final_out.diagnostics.max_evals = cfg.max_evals as u64;
        final_out.diagnostics.total_seconds = clock.elapsed();
        return final_out;
    }

    // P1-2: Detect mid-chunk budget truncation (`c.len() < committed_horizon`) and sub-`n_min`
    // outputs so `gate_passed: true` and `target_reached: true` are NEVER stamped on truncated
    // chains.
    let final_horizon = final_out.chains.iter().map(Vec::len).min().unwrap_or(0) as u64;
    let budget_truncated = final_out.chains.len() != n_chains
        || final_out
            .chains
            .iter()
            .any(|c| c.len() < committed_horizon as usize);
    if budget_truncated {
        budget_stopped = true;
    }
    let no_mid_chunk_peeking = !budget_truncated;

    let final_diag = compute_chunk_diagnostics(&final_out.chains, None);
    let target_reached = !budget_truncated
        && final_horizon >= te_cfg.n_min
        && final_diag.min_ess >= te_cfg.target_ess as f64
        && final_diag.max_rhat.is_finite()
        && final_diag.max_rhat <= rhat_threshold;
    let cum_divergent = final_out.diagnostics.n_divergent;
    let total_seconds = clock.elapsed();
    if budget_truncated {
        topology_reason.push_str(" [budget-truncated before completing committed horizon]");
    } else if budget_stopped {
        topology_reason.push_str(" [stopped early on shared max_evals/max_seconds budget]");
    }
    let gate_input = te_cfg.gate_input_from_runtime(
        TargetEssTopology::SingleChainPerCore,
        n_chains as u64,
        1,
        topology_frozen_in_warmup,
        metric_frozen_in_warmup,
        no_mid_chunk_peeking,
    );
    let gate_passed =
        !budget_truncated && final_horizon >= te_cfg.n_min && check_target_ess_gate(&gate_input);
    let receipt_tag = classify_target_ess_receipt_tag(te_cfg.extension_mode);
    let receipt = TargetEssReceipt {
        target_ess: te_cfg.target_ess,
        chosen_topology: TargetEssTopology::SingleChainPerCore,
        extension_mode: te_cfg.extension_mode,
        receipt_tag,
        n_superchains: n_chains as u64,
        lanes_per_superchain: 1,
        n_chains,
        pilot_ess_per_draw,
        initial_horizon,
        committed_horizon: final_horizon,
        n_extensions: chosen_r,
        discarded_production_draws,
        achieved_min_bulk_ess: final_diag.min_bulk_ess,
        achieved_min_tail_ess: final_diag.min_tail_ess,
        achieved_min_ess: final_diag.min_ess,
        achieved_max_rhat: final_diag.max_rhat,
        used_nested_rhat: false,
        rhat_threshold,
        target_reached,
        gate_passed,
        gate_input,
        topology_reason: topology_reason.clone(),
    };

    final_out.diagnostics.n_chains = n_chains;
    final_out.diagnostics.draws_per_chain = final_horizon as usize;
    final_out.diagnostics.requested_draws_per_chain = committed_horizon as usize;
    final_out.diagnostics.n_divergent = cum_divergent;
    final_out.diagnostics.total_evals = cum_evals;
    final_out.diagnostics.oracle_evals = cum_oracle_evals;
    final_out.diagnostics.warmup_evals += prior_spent_evals.saturating_add(pilot_evals);
    final_out.diagnostics.warmup_seconds += pilot_seconds;
    final_out.diagnostics.total_seconds = total_seconds;
    final_out.diagnostics.max_evals = cfg.max_evals as u64;
    final_out.diagnostics.target_ess_receipt = Some(receipt);
    final_out.diagnostics.notes.push(topology_reason);
    final_out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::cascade::engine::run_cascade;
    use crate::target::{FnTarget, GraphTarget};
    use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
    use numenomics_ir::schema::VarType;

    #[test]
    fn horizon_clamping_formula_matches_lean_spec() {
        // Exact arithmetic: ceil(400 * 1250 / (1000 * 4 * 0.5)) = ceil(250.0) = 250.
        assert_eq!(
            compute_pilot_sized_horizon(400, 1250, 4, 0.5, 50, 2000),
            250
        );
        // Clamped below at n_min = 50.
        assert_eq!(
            compute_pilot_sized_horizon(400, 1000, 16, 1.0, 50, 2000),
            50
        );
        // Clamped above at n_max = 500.
        assert_eq!(
            compute_pilot_sized_horizon(400, 1250, 4, 0.05, 50, 500),
            500
        );
        // Non-finite or zero pilot ESS conservatively returns n_max.
        assert_eq!(compute_pilot_sized_horizon(400, 1250, 4, 0.0, 50, 800), 800);
        assert_eq!(
            compute_pilot_sized_horizon(400, 1250, 4, f64::NAN, 50, 800),
            800
        );
        // Fractional ceil: ceil(400 * 1250 / (1000 * 8 * 1.0)) = ceil(62.5) = 63.
        assert_eq!(compute_pilot_sized_horizon(400, 1250, 8, 1.0, 50, 2000), 63);
    }

    fn build_gaussian_4wide_graph(dim: usize) -> GraphTarget {
        let mut g = FactorGraph::new();
        let x = g
            .add_block("x", VarType::Continuous, &[dim], false)
            .unwrap();
        for j in 0..dim {
            let mu = (j as f64) * 0.5 - 1.0;
            let sd = 0.5 + 0.25 * (j as f64);
            let args = [g.var(x, j), Expr::c(mu), Expr::c(sd)];
            g.add_factor(format!("n{j}"), FactorKind::Normal, &args)
                .unwrap();
        }
        let gt = GraphTarget::new(Arc::new(g));
        assert!(
            gt.compiled_density()
                .is_some_and(CompiledDensity::supports_native_4wide),
            "Gaussian GraphTarget must support native 4-wide CompiledDensity"
        );
        gt
    }

    fn build_bimodal_4wide_graph(dim: usize) -> GraphTarget {
        // Symmetric bimodal mixture with modes at -6 and +6 along x[0].
        let mut g = FactorGraph::new();
        let x = g
            .add_block("x", VarType::Continuous, &[dim], false)
            .unwrap();
        let x0 = g.var(x, 0);
        let d_pos = x0.clone() - Expr::c(6.0);
        let d_neg = x0 - Expr::c(-6.0);
        let lp_pos = Expr::c(-0.5) * (d_pos.clone() * d_pos);
        let lp_neg = Expr::c(-0.5) * (d_neg.clone() * d_neg);
        let mix = lp_pos.log_add_exp(lp_neg);
        g.add_factor("mix0", FactorKind::Expression, &[mix])
            .unwrap();
        for j in 1..dim {
            let args = [g.var(x, j), Expr::c(0.0), Expr::c(1.0)];
            g.add_factor(format!("n{j}"), FactorKind::Normal, &args)
                .unwrap();
        }
        GraphTarget::new(Arc::new(g))
    }

    #[test]
    fn auto_topology_selects_lockstep_w4_on_smooth_4wide_target_and_reaches_target_ess() {
        let gt = build_gaussian_4wide_graph(6);
        let te_cfg = TargetEssConfig {
            target_ess: 400,
            topology: TargetEssTopologyPreference::Auto,
            extension_mode: TargetEssExtensionMode::DiscardAndDouble,
            n_superchains: Some(2),
            force_avx2_eligible: true,
            ..TargetEssConfig::default()
        };
        let cfg = CascadeConfig {
            n_chains: 8,
            seed: 42,
            target_ess: Some(te_cfg),
            ..CascadeConfig::default()
        };
        let out = run_cascade(&gt, &cfg);
        assert!(!out.abstained);
        let receipt = out
            .diagnostics
            .target_ess_receipt
            .as_ref()
            .expect("target_ess_receipt present");
        assert_eq!(receipt.chosen_topology, TargetEssTopology::LockstepW4Mams);
        assert_eq!(
            receipt.receipt_tag,
            TargetEssReceiptTag::ZeroBiasPrecommitted
        );
        assert!(receipt.gate_passed);
        assert!(receipt.used_nested_rhat);
        assert_eq!(receipt.n_superchains, 2);
        assert_eq!(receipt.lanes_per_superchain, 4);
        assert_eq!(out.chains.len(), 8);
        assert!(
            receipt.target_reached,
            "expected target_ess=400 reached: receipt={receipt:?}"
        );
        assert!(receipt.achieved_min_ess >= 400.0);
        assert!(receipt.achieved_max_rhat <= 1.01);

        // Verify posterior mean & SD accuracy across all 6 coordinates.
        let n_total = (out.chains.len() * out.chains[0].len()) as f64;
        for j in 0..6 {
            let true_mu = (j as f64) * 0.5 - 1.0;
            let true_sd = 0.5 + 0.25 * (j as f64);
            let mean: f64 = out.chains.iter().flatten().map(|d| d[j]).sum::<f64>() / n_total;
            let var: f64 = out
                .chains
                .iter()
                .flatten()
                .map(|d| (d[j] - mean).powi(2))
                .sum::<f64>()
                / (n_total - 1.0);
            let sd = var.sqrt();
            assert!(
                (mean - true_mu).abs() < 0.25 * true_sd,
                "coord {j}: mean={mean} vs true={true_mu}"
            );
            assert!(
                (sd - true_sd).abs() < 0.25 * true_sd,
                "coord {j}: sd={sd} vs true={true_sd}"
            );
        }
    }

    #[test]
    fn auto_topology_falls_back_to_single_chain_on_non_4wide_and_multimodal_targets() {
        // 1. Non-4wide FnTarget -> SingleChainPerCore.
        let fn_target = FnTarget::new(
            4,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                    lp -= 0.5 * xi * xi;
                }
                lp
            },
        );
        let cfg = CascadeConfig {
            n_chains: 4,
            seed: 7,
            target_ess: Some(TargetEssConfig {
                target_ess: 400,
                topology: TargetEssTopologyPreference::Auto,
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out = run_cascade(&fn_target, &cfg);
        assert!(!out.abstained);
        let r = out
            .diagnostics
            .target_ess_receipt
            .as_ref()
            .expect("receipt present");
        assert_eq!(r.chosen_topology, TargetEssTopology::SingleChainPerCore);
        assert_eq!(r.receipt_tag, TargetEssReceiptTag::ZeroBiasPrecommitted);
        assert!(r.gate_passed);
        assert!(!r.used_nested_rhat);
        assert!(r.target_reached, "expected target_reached: receipt={r:?}");

        // 2. Multimodal 4-wide GraphTarget -> Auto detects non-mixing superchains during Phase-1
        // warmup/pilot and cleanly routes to SingleChainPerCore Cascade!
        let bimodal = build_bimodal_4wide_graph(4);
        let bimodal_cfg = CascadeConfig {
            n_chains: 4,
            seed: 11,
            target_ess: Some(TargetEssConfig {
                target_ess: 200,
                topology: TargetEssTopologyPreference::Auto,
                n_max: 400,
                max_extensions: 1,
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out_bi = run_cascade(&bimodal, &bimodal_cfg);
        assert!(!out_bi.abstained);
        let r_bi = out_bi
            .diagnostics
            .target_ess_receipt
            .as_ref()
            .expect("receipt present");
        assert_eq!(r_bi.chosen_topology, TargetEssTopology::SingleChainPerCore);
        assert!(r_bi.gate_passed);
    }

    #[test]
    fn discard_and_double_deterministically_extends_discards_and_hits_cap() {
        let gt = build_gaussian_4wide_graph(4);

        // 1. Deterministically trigger >= 1 extension: `initial_horizon < n_max = 2000`, and
        // strict `rhat_threshold_x1000 = 1001` (`1.001`) forces at least one extension round.
        let cfg_dd = CascadeConfig {
            n_chains: 8,
            seed: 19,
            target_ess: Some(TargetEssConfig {
                target_ess: 400,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                n_min: 50,
                n_max: 2000,
                max_extensions: 2,
                safety_x1000: 1000,
                rhat_threshold_x1000: 1001,
                n_superchains: Some(2),
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out_dd = run_cascade(&gt, &cfg_dd);
        let r_dd = out_dd.diagnostics.target_ess_receipt.as_ref().unwrap();
        assert_eq!(r_dd.receipt_tag, TargetEssReceiptTag::ZeroBiasPrecommitted);
        assert!(r_dd.gate_passed);
        assert!(
            r_dd.n_extensions > 0,
            "expected deterministic extension (n_extensions > 0), got receipt={r_dd:?}"
        );
        assert!(
            r_dd.discarded_production_draws > 0,
            "DiscardAndDouble MUST discard prior under-mixed production chunks"
        );

        // 2. Cap-hit test: impossible target_ess=20000 with n_max=80 MUST return target_reached=false.
        let cfg_cap = CascadeConfig {
            n_chains: 8,
            seed: 23,
            target_ess: Some(TargetEssConfig {
                target_ess: 20_000,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                n_min: 50,
                n_max: 80,
                max_extensions: 2,
                safety_x1000: 1000,
                n_superchains: Some(2),
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out_cap = run_cascade(&gt, &cfg_cap);
        let r_cap = out_cap.diagnostics.target_ess_receipt.as_ref().unwrap();
        assert!(
            !r_cap.target_reached,
            "cap-hit must report target_reached=false"
        );
        assert!(r_cap.committed_horizon <= 80);
        assert!(r_cap.gate_passed);

        // 3. BoundedGeometric tags BoundedChunkExtension, retains prior chunks (0 discarded),
        // and emits deterministic wire JSON matching `plan_validator check-sampler-gates`.
        let cfg_bg = CascadeConfig {
            n_chains: 8,
            seed: 19,
            target_ess: Some(TargetEssConfig {
                target_ess: 400,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                extension_mode: TargetEssExtensionMode::BoundedGeometric,
                n_min: 50,
                n_max: 2000,
                max_extensions: 2,
                safety_x1000: 1000,
                rhat_threshold_x1000: 1001,
                n_superchains: Some(2),
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out_bg = run_cascade(&gt, &cfg_bg);
        let r_bg = out_bg.diagnostics.target_ess_receipt.as_ref().unwrap();
        assert_eq!(r_bg.receipt_tag, TargetEssReceiptTag::BoundedChunkExtension);
        assert_eq!(r_bg.discarded_production_draws, 0);
        assert!(r_bg.n_extensions > 0);
        assert!(r_bg.gate_passed);

        let diff_case = r_bg.to_diff_case("bg_case");
        let v = serde_json::to_value(&diff_case).expect("serialize diff case");
        assert_eq!(v["op"], "target_ess_gate");
        assert_eq!(v["extension_mode"], "BoundedGeometric");
        assert_eq!(v["expected_receipt_tag"], "BoundedChunkExtension");
        assert_eq!(v["expected_admitted"], true);
    }

    struct CountingTarget<T> {
        inner: T,
        evals: AtomicU64,
    }

    impl<T: Target> CountingTarget<T> {
        fn new(inner: T) -> Self {
            Self {
                inner,
                evals: AtomicU64::new(0),
            }
        }

        fn count(&self) -> u64 {
            self.evals.load(Ordering::Relaxed)
        }
    }

    impl<T: Target> Target for CountingTarget<T> {
        fn dim(&self) -> usize {
            self.inner.dim()
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            self.evals.fetch_add(1, Ordering::Relaxed);
            self.inner.log_density(x)
        }

        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.evals.fetch_add(1, Ordering::Relaxed);
            self.inner.log_density_grad(x, grad)
        }

        fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
            self.evals.fetch_add(1, Ordering::Relaxed);
            self.inner.log_density_hvp(x, v, hvp_out)
        }

        fn compiled_density(&self) -> Option<&CompiledDensity> {
            self.inner.compiled_density()
        }
    }

    #[test]
    fn validate_rejects_invalid_n_superchains_for_auto_and_zero() {
        for topo in [
            TargetEssTopologyPreference::Auto,
            TargetEssTopologyPreference::LockstepW4Mams,
            TargetEssTopologyPreference::SingleChainPerCore,
            TargetEssTopologyPreference::GpuManyChain,
        ] {
            let cfg_zero = TargetEssConfig {
                topology: topo,
                n_superchains: Some(0),
                ..TargetEssConfig::default()
            };
            assert!(
                cfg_zero.validate().is_err(),
                "{topo:?} must reject n_superchains=Some(0)"
            );
        }
        for topo in [
            TargetEssTopologyPreference::Auto,
            TargetEssTopologyPreference::LockstepW4Mams,
        ] {
            let cfg_one = TargetEssConfig {
                topology: topo,
                n_superchains: Some(1),
                ..TargetEssConfig::default()
            };
            assert!(
                cfg_one.validate().is_err(),
                "{topo:?} must reject n_superchains=Some(1)"
            );
        }
        let cfg_auto_two = TargetEssConfig {
            topology: TargetEssTopologyPreference::Auto,
            n_superchains: Some(2),
            ..TargetEssConfig::default()
        };
        assert!(cfg_auto_two.validate().is_ok());
    }

    #[test]
    fn lockstep_fresh_blocks_do_not_reuse_discarded_pilot_or_chunk_terminal_states() {
        // P1-1 regression (part A — pilot independence): changing `pilot_draws_per_chain` alters
        // pilot terminal states, yet Phase-2 round 0 with clamped `n_min = n_max = 60` must start
        // from frozen Phase-1a `warm_states` (NOT pilot terminal draws) and produce bit-identical draws!
        let gt = build_gaussian_4wide_graph(4);
        let make_cfg = |pilot_draws: usize, mode: TargetEssExtensionMode| CascadeConfig {
            n_chains: 8,
            seed: 101,
            target_ess: Some(TargetEssConfig {
                target_ess: 400,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                extension_mode: mode,
                n_min: 60,
                n_max: 60,
                max_extensions: 0,
                pilot_draws_per_chain: pilot_draws,
                n_superchains: Some(2),
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };

        let out_p32 = run_cascade(&gt, &make_cfg(32, TargetEssExtensionMode::DiscardAndDouble));
        let out_p64 = run_cascade(&gt, &make_cfg(64, TargetEssExtensionMode::DiscardAndDouble));
        assert_eq!(
            out_p32.chains, out_p64.chains,
            "Phase-2 round 0 must NOT depend on discarded pilot terminal state"
        );

        // `IndependentPilot` starts from freshly dispersed independent starts (with discarded
        // frozen burn-in), NOT `warm_states[k].thetas`, so its round-0 draws differ from
        // `DiscardAndDouble` even with the exact same seed and horizon.
        let out_indep = run_cascade(&gt, &make_cfg(32, TargetEssExtensionMode::IndependentPilot));
        let r_indep = out_indep.diagnostics.target_ess_receipt.as_ref().unwrap();
        assert_eq!(
            r_indep.receipt_tag,
            TargetEssReceiptTag::ZeroBiasPrecommitted
        );
        assert_ne!(
            out_p32.chains[0][0], out_indep.chains[0][0],
            "IndependentPilot must draw freshly dispersed independent starts distinct from warm_states"
        );

        // P1-1 regression (part B — discarded-chunk independence): force an extension (`ext == 1`)
        // with two different discarded round-0 horizons (`n_min = 60` vs `n_min = 64`, both above
        // the pilot-sized horizon for `target_ess = 100`, and both clamping to `n_max = 120` on
        // round 1; strict `rhat_threshold_x1000 = 1001` forces extension on round 0). Because
        // `DiscardAndDouble` restarts round 1 from frozen Phase-1a `warm_states` rather than the
        // discarded round-0 terminal draw, the returned round-1 chains must be bit-for-bit identical!
        let make_ext_cfg = |n_min: u64, mode: TargetEssExtensionMode| CascadeConfig {
            n_chains: 8,
            seed: 101,
            target_ess: Some(TargetEssConfig {
                target_ess: 100,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                extension_mode: mode,
                n_min,
                n_max: 120,
                max_extensions: 1,
                safety_x1000: 1000,
                rhat_threshold_x1000: 1001,
                n_superchains: Some(2),
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out_ext_a = run_cascade(
            &gt,
            &make_ext_cfg(60, TargetEssExtensionMode::DiscardAndDouble),
        );
        let out_ext_b = run_cascade(
            &gt,
            &make_ext_cfg(64, TargetEssExtensionMode::DiscardAndDouble),
        );
        let r_a = out_ext_a.diagnostics.target_ess_receipt.as_ref().unwrap();
        let r_b = out_ext_b.diagnostics.target_ess_receipt.as_ref().unwrap();
        assert_eq!(r_a.initial_horizon, 60);
        assert_eq!(r_b.initial_horizon, 64);
        assert_eq!(
            r_a.n_extensions, 1,
            "expected deterministic extension round 1 (r_a={r_a:?})"
        );
        assert_eq!(
            r_b.n_extensions, 1,
            "expected deterministic extension round 1 (r_b={r_b:?})"
        );
        assert_eq!(r_a.committed_horizon, 120);
        assert_eq!(r_b.committed_horizon, 120);
        assert_eq!(r_a.discarded_production_draws, 8 * 60);
        assert_eq!(r_b.discarded_production_draws, 8 * 64);
        assert_eq!(
            out_ext_a.chains, out_ext_b.chains,
            "DiscardAndDouble round 1 must NOT depend on discarded round-0 terminal state"
        );
    }

    #[test]
    fn shared_budget_max_evals_respected_across_rounds_in_both_topologies() {
        // P1-2 regression: verify actual target eval counter AND reported `total_evals` across
        // SingleChainPerCore, LockstepW4Mams, Lockstep->SingleChain fallback, and `max_seconds`
        // mid-phase abort.
        let fn_target = CountingTarget::new(FnTarget::new(
            4,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                    lp -= 0.5 * xi * xi;
                }
                lp
            },
        ));
        let cap_evals = 2_500_usize;
        let cfg_single = CascadeConfig {
            n_chains: 4,
            seed: 31,
            max_evals: cap_evals,
            target_ess: Some(TargetEssConfig {
                target_ess: 10_000,
                topology: TargetEssTopologyPreference::SingleChainPerCore,
                extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                n_min: 50,
                n_max: 2000,
                max_extensions: 4,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out_single = run_cascade(&fn_target, &cfg_single);
        let actual_single_evals = fn_target.count();
        assert!(
            actual_single_evals <= (cap_evals as u64) + 500,
            "SingleChainPerCore actual target evals ({actual_single_evals}) must share one max_evals={cap_evals} budget across rounds"
        );
        assert!(
            out_single.diagnostics.total_evals <= (cap_evals as u64) + 500,
            "SingleChainPerCore reported total_evals ({}) exceeded shared budget {cap_evals}",
            out_single.diagnostics.total_evals
        );

        // LockstepW4Mams: strict `<= lock_cap` with ZERO overshoot slack, verifying round 0
        // ACTUALLY runs in `LockstepW4Mams`, is retained when extension round 1 stops on budget
        // (`target_reached == false`, P1-2b/c/d), and `total_evals <= lock_cap`.
        // Size `lock_cap` from an unbudgeted `max_extensions = 0` probe on the exact same
        // target/seed/CPU so round 0 always fits with comfortable headroom across opt-levels and
        // FMA rounding while extension round 1 deterministically hits the shared budget cap.
        let gt = build_gaussian_4wide_graph(4);
        let lock_te_base = TargetEssConfig {
            target_ess: 400,
            topology: TargetEssTopologyPreference::LockstepW4Mams,
            extension_mode: TargetEssExtensionMode::DiscardAndDouble,
            n_min: 50,
            n_max: 2000,
            max_extensions: 0,
            safety_x1000: 1000,
            rhat_threshold_x1000: 1001,
            n_superchains: Some(2),
            pilot_draws_per_chain: 32,
            force_avx2_eligible: true,
        };
        let probe_cfg = CascadeConfig {
            n_chains: 8,
            seed: 31,
            warmup_steps: Some(120),
            max_evals: 0,
            target_ess: Some(lock_te_base.clone()),
            ..CascadeConfig::default()
        };
        let probe_out = run_cascade(&gt, &probe_cfg);
        let probe_w = probe_out.diagnostics.warmup_evals;
        let probe_s = probe_out.diagnostics.sampling_evals;
        // Budget gives `2.5 * probe_s + 1_000` above warmup+pilot (fitting round-0 upper bound
        // even under heterogeneous per-superchain `L`, while leaving `1.5 * probe_s + 1_000`
        // after round 0 — below round 1's `2x` upper bound).
        let lock_cap = usize::try_from((probe_w + (probe_s * 5) / 2 + 1_000).max(16_000))
            .expect("lock_cap fits in usize");
        let cfg_lock = CascadeConfig {
            n_chains: 8,
            seed: 31,
            warmup_steps: Some(120),
            max_evals: lock_cap,
            target_ess: Some(TargetEssConfig {
                max_extensions: 4,
                ..lock_te_base
            }),
            ..CascadeConfig::default()
        };
        let out_lock = run_cascade(&gt, &cfg_lock);
        assert!(
            !out_lock.abstained && !out_lock.chains.is_empty(),
            "P1-2d: budget stop on extension must preserve completed round-0 draws"
        );
        let r_lock = out_lock
            .diagnostics
            .target_ess_receipt
            .as_ref()
            .expect("LockstepW4Mams receipt present");
        assert_eq!(
            r_lock.chosen_topology,
            TargetEssTopology::LockstepW4Mams,
            "LockstepW4Mams must execute round 0 rather than falling back (reason={})",
            r_lock.topology_reason
        );
        assert!(
            !r_lock.target_reached,
            "tight max_evals must stop extension round 1 before reaching rhat<=1.001"
        );
        assert!(
            r_lock
                .topology_reason
                .contains("stopped early on shared max_evals/max_seconds budget"),
            "expected budget-stop annotation in receipt, got: {}",
            r_lock.topology_reason
        );
        assert!(
            out_lock.diagnostics.total_evals <= lock_cap as u64,
            "LockstepW4Mams must strictly respect max_evals={lock_cap} with zero overshoot (got {})",
            out_lock.diagnostics.total_evals
        );

        // P1-2a: Lockstep -> SingleChainPerCore fallback on bimodal 4-wide target must account
        // for declined Lockstep evals in BOTH `total_evals` and `oracle_evals` and seed SingleChain's budget.
        let bimodal = CountingTarget::new(build_bimodal_4wide_graph(4));
        let fallback_cap = 18_000_usize;
        let cfg_fallback = CascadeConfig {
            n_chains: 4,
            seed: 11,
            max_evals: fallback_cap,
            target_ess: Some(TargetEssConfig {
                target_ess: 400,
                topology: TargetEssTopologyPreference::Auto,
                n_min: 50,
                n_max: 400,
                max_extensions: 1,
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out_fb = run_cascade(&bimodal, &cfg_fallback);
        assert!(
            out_fb.diagnostics.total_evals > bimodal.count(),
            "P1-2a: fallback total_evals ({}) must include declined Lockstep compiled evals beyond SingleChain oracle evals ({})",
            out_fb.diagnostics.total_evals,
            bimodal.count()
        );
        assert!(
            out_fb.diagnostics.oracle_evals > bimodal.count(),
            "P1-2a: fallback oracle_evals ({}) must include declined Lockstep evals beyond SingleChain oracle evals ({})",
            out_fb.diagnostics.oracle_evals,
            bimodal.count()
        );
        assert!(
            out_fb.diagnostics.total_evals <= (fallback_cap as u64) + 500,
            "P1-2a: fallback total_evals ({}) must stay within shared max_evals={fallback_cap}",
            out_fb.diagnostics.total_evals
        );

        // P1-2c: `max_seconds = Some(0.001)` must abort Lockstep mid-phase with strictly fewer
        // evals than an un-aborted 800-step warmup (`8 * 800 * 5 = 32_000` warmup evals alone).
        let gt_big = build_gaussian_4wide_graph(16);
        let cfg_deadline = CascadeConfig {
            n_chains: 8,
            seed: 77,
            warmup_steps: Some(800),
            max_seconds: Some(0.001),
            target_ess: Some(TargetEssConfig {
                target_ess: 4000,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                n_min: 50,
                n_max: 8000,
                max_extensions: 4,
                n_superchains: Some(2),
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let t0 = std::time::Instant::now();
        let out_deadline = run_cascade(&gt_big, &cfg_deadline);
        let elapsed = t0.elapsed().as_secs_f64();
        assert!(
            out_deadline.abstained
                || !out_deadline
                    .diagnostics
                    .target_ess_receipt
                    .as_ref()
                    .is_some_and(|r| r.target_reached),
            "1ms deadline must abort before reaching target_ess=4000"
        );
        assert!(
            out_deadline.diagnostics.total_evals < 32_000,
            "1ms deadline must abort mid-warmup with strictly fewer evals than a full 800-step warmup (got {})",
            out_deadline.diagnostics.total_evals
        );
        assert!(
            elapsed < 0.5,
            "1ms deadline must abort mid-phase promptly (took {elapsed:.3}s)"
        );
    }

    #[test]
    fn bounded_geometric_never_exceeds_n_max_51() {
        // P2-1 regression: when `n_max - n_min == 1`, LockstepW4Mams BoundedGeometric MUST NEVER
        // exceed `n_max`. (SingleChainPerCore + BoundedGeometric fails closed per P1-1.)
        let gt = build_gaussian_4wide_graph(4);
        let cfg = CascadeConfig {
            n_chains: 8,
            seed: 55,
            target_ess: Some(TargetEssConfig {
                target_ess: 5000,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                extension_mode: TargetEssExtensionMode::BoundedGeometric,
                n_min: 50,
                n_max: 51,
                max_extensions: 4,
                safety_x1000: 1000,
                n_superchains: Some(2),
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out = run_cascade(&gt, &cfg);
        assert!(!out.abstained);
        let r = out.diagnostics.target_ess_receipt.as_ref().unwrap();
        assert!(
            r.committed_horizon <= 51,
            "LockstepW4Mams BoundedGeometric overflowed n_max=51 with committed_horizon={}",
            r.committed_horizon
        );
        assert!(out.chains[0].len() <= 51);
        assert!(r.gate_passed);
    }

    #[test]
    fn single_chain_bounded_geometric_fails_closed_explicitly() {
        // P1-1 regression: `SingleChainPerCore + BoundedGeometric` cannot continue frozen warmup
        // state across chunks without re-warming and mismatching `log_weights`/`integral_estimate`.
        // It MUST fail closed (abstain with explicit reason and no false `gate_passed: true` /
        // `metric_frozen_in_warmup: true` receipt) for both explicit and Auto-fallback paths.
        let fn_target = FnTarget::new(
            4,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                    lp -= 0.5 * xi * xi;
                }
                lp
            },
        );
        for topo in [
            TargetEssTopologyPreference::SingleChainPerCore,
            TargetEssTopologyPreference::Auto,
        ] {
            let cfg = CascadeConfig {
                n_chains: 4,
                seed: 55,
                target_ess: Some(TargetEssConfig {
                    target_ess: 400,
                    topology: topo,
                    extension_mode: TargetEssExtensionMode::BoundedGeometric,
                    n_min: 50,
                    n_max: 400,
                    max_extensions: 2,
                    force_avx2_eligible: true,
                    ..TargetEssConfig::default()
                }),
                ..CascadeConfig::default()
            };
            let out = run_cascade(&fn_target, &cfg);
            assert!(
                out.abstained,
                "{topo:?} + BoundedGeometric on SingleChainPerCore must fail closed (abstain)"
            );
            assert_eq!(out.chains.len(), 0);
            assert!(
                out.diagnostics.target_ess_receipt.is_none(),
                "failed-closed BoundedGeometric must not emit a passing TargetEssReceipt"
            );
            let reason = out.abstain_reason.as_deref().unwrap_or("");
            assert!(
                reason.contains("BoundedGeometric") && reason.contains("SingleChainPerCore"),
                "expected explicit SingleChainPerCore+BoundedGeometric error, got: {reason}"
            );
        }
    }

    #[test]
    fn discard_and_double_r0_discards_diagnostic_block_and_draws_unconditional_fresh_block() {
        // P0-1 regression (1-for-1 with `V011TargetEssStopping.lean`): even when `r = 0` passes
        // `target_reached`, the diagnostic block whose own diagnostics were inspected MUST be
        // discarded (`discarded_production_draws == n_chains * initial_horizon > 0`) and a fresh
        // independent post-commit block drawn unconditionally (bit-identical to `max_extensions=0`
        // at the same committed horizon).
        let gt = build_gaussian_4wide_graph(4);
        let fn_target = FnTarget::new(
            3,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                    lp -= 0.5 * xi * xi;
                }
                lp
            },
        );

        for mode in [
            TargetEssExtensionMode::DiscardAndDouble,
            TargetEssExtensionMode::IndependentPilot,
        ] {
            // 1. LockstepW4Mams at r = 0
            let cfg_lock_ext = CascadeConfig {
                n_chains: 8,
                seed: 88,
                target_ess: Some(TargetEssConfig {
                    target_ess: 150,
                    topology: TargetEssTopologyPreference::LockstepW4Mams,
                    extension_mode: mode,
                    n_min: 100,
                    n_max: 400,
                    max_extensions: 2,
                    safety_x1000: 1250,
                    rhat_threshold_x1000: 1050,
                    n_superchains: Some(2),
                    force_avx2_eligible: true,
                    ..TargetEssConfig::default()
                }),
                ..CascadeConfig::default()
            };
            let out_ext = run_cascade(&gt, &cfg_lock_ext);
            assert!(!out_ext.abstained);
            let r_ext = out_ext.diagnostics.target_ess_receipt.as_ref().unwrap();
            assert_eq!(r_ext.chosen_topology, TargetEssTopology::LockstepW4Mams);
            assert_eq!(
                r_ext.n_extensions, 0,
                "expected r=0 acceptance for {mode:?}"
            );
            assert_eq!(
                r_ext.discarded_production_draws,
                (r_ext.n_chains as u64) * r_ext.initial_horizon,
                "r=0 inspected diagnostic block MUST be discarded before fresh draw ({mode:?})"
            );
            assert_eq!(r_ext.receipt_tag, TargetEssReceiptTag::ZeroBiasPrecommitted);
            assert!(r_ext.gate_passed);

            let cfg_lock_uncond = CascadeConfig {
                n_chains: 8,
                seed: 88,
                target_ess: Some(TargetEssConfig {
                    target_ess: 150,
                    topology: TargetEssTopologyPreference::LockstepW4Mams,
                    extension_mode: mode,
                    n_min: r_ext.initial_horizon,
                    n_max: r_ext.initial_horizon,
                    max_extensions: 0,
                    safety_x1000: 1250,
                    rhat_threshold_x1000: 1050,
                    n_superchains: Some(2),
                    force_avx2_eligible: true,
                    ..TargetEssConfig::default()
                }),
                ..CascadeConfig::default()
            };
            let out_uncond = run_cascade(&gt, &cfg_lock_uncond);
            assert_eq!(
                out_ext.chains, out_uncond.chains,
                "LockstepW4Mams {mode:?} r=0 must return the unconditional fresh post-commit block (never D^(0))"
            );

            // 2. SingleChainPerCore at r = 0
            let cfg_sc_ext = CascadeConfig {
                n_chains: 4,
                seed: 89,
                target_ess: Some(TargetEssConfig {
                    target_ess: 150,
                    topology: TargetEssTopologyPreference::SingleChainPerCore,
                    extension_mode: mode,
                    n_min: 100,
                    n_max: 400,
                    max_extensions: 2,
                    safety_x1000: 1250,
                    rhat_threshold_x1000: 1050,
                    ..TargetEssConfig::default()
                }),
                ..CascadeConfig::default()
            };
            let out_sc_ext = run_cascade(&fn_target, &cfg_sc_ext);
            assert!(!out_sc_ext.abstained);
            let r_sc = out_sc_ext.diagnostics.target_ess_receipt.as_ref().unwrap();
            assert_eq!(r_sc.chosen_topology, TargetEssTopology::SingleChainPerCore);
            assert_eq!(
                r_sc.n_extensions, 0,
                "expected SingleChainPerCore r=0 acceptance for {mode:?}"
            );
            assert_eq!(
                r_sc.discarded_production_draws,
                (r_sc.n_chains as u64) * r_sc.initial_horizon,
                "SingleChainPerCore r=0 inspected diagnostic block MUST be discarded ({mode:?})"
            );
            assert_eq!(r_sc.receipt_tag, TargetEssReceiptTag::ZeroBiasPrecommitted);
            assert!(r_sc.gate_passed);

            let cfg_sc_uncond = CascadeConfig {
                n_chains: 4,
                seed: 89,
                target_ess: Some(TargetEssConfig {
                    target_ess: 150,
                    topology: TargetEssTopologyPreference::SingleChainPerCore,
                    extension_mode: mode,
                    n_min: r_sc.initial_horizon,
                    n_max: r_sc.initial_horizon,
                    max_extensions: 0,
                    safety_x1000: 1250,
                    rhat_threshold_x1000: 1050,
                    ..TargetEssConfig::default()
                }),
                ..CascadeConfig::default()
            };
            let out_sc_uncond = run_cascade(&fn_target, &cfg_sc_uncond);
            assert_eq!(
                out_sc_ext.chains, out_sc_uncond.chains,
                "SingleChainPerCore {mode:?} r=0 must return the unconditional fresh post-commit block (never D^(0))"
            );
        }
    }

    #[test]
    fn discard_and_double_zero_selection_bias_matches_lean_skew_val_contract() {
        // P0-1 regression (exact `V011TargetEssStopping.lean` `skewVal` contract + end-to-end):
        // Part A: Exact analytical expectation over the skewed zero-mean law `{-1, +2}` with
        // probabilities `(2/3, 1/3)`. Returning the diagnostic block when `y_1 == y_2` gives
        // exact selection bias `-2/27`; discarding the diagnostic block (even at `r = 0`) and
        // drawing an independent post-commit block of length `2` or `3` gives exact bias `0`.
        let probs = [2.0_f64 / 3.0, 1.0_f64 / 3.0];
        let vals = [-1.0_f64, 2.0_f64];
        let mut biased_expect = 0.0_f64;
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let p = probs[i] * probs[j] * probs[k];
                    let m = if i == j {
                        0.5 * (vals[i] + vals[j])
                    } else {
                        (vals[i] + vals[j] + vals[k]) / 3.0
                    };
                    biased_expect += p * m;
                }
            }
        }
        assert!(
            (biased_expect - (-2.0 / 27.0)).abs() < 1e-15,
            "naive variance-peeking must equal exact Lean counterexample -2/27, got {biased_expect}"
        );

        let mut fresh_post_commit_expect = 0.0_f64;
        for d0 in 0..2 {
            for d1 in 0..2 {
                let p_diag = probs[d0] * probs[d1];
                if d0 == d1 {
                    // r = 0: discard (d0, d1) and draw fresh independent 2-draw post-commit block.
                    for x0 in 0..2 {
                        for x1 in 0..2 {
                            fresh_post_commit_expect +=
                                p_diag * probs[x0] * probs[x1] * 0.5 * (vals[x0] + vals[x1]);
                        }
                    }
                } else {
                    // r = 1: discard (d0, d1) and draw fresh independent 3-draw post-commit block.
                    for x0 in 0..2 {
                        for x1 in 0..2 {
                            for x2 in 0..2 {
                                fresh_post_commit_expect += p_diag
                                    * probs[x0]
                                    * probs[x1]
                                    * probs[x2]
                                    * ((vals[x0] + vals[x1] + vals[x2]) / 3.0);
                            }
                        }
                    }
                }
            }
        }
        assert!(
            fresh_post_commit_expect.abs() < 1e-15,
            "discard-then-fresh post-commit protocol must have exact zero bias, got {fresh_post_commit_expect}"
        );

        // Part B: End-to-end skewed zero-mean smooth target
        // `p(x_0) = (2/3) N(-1, 0.7^2) + (1/3) N(+2, 0.7^2)` (exact `E[x_0] = 0.0`) across 12 seeds
        // under `DiscardAndDouble` with `max_extensions = 1`.
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[4], false).unwrap();
        let x0 = g.var(x, 0);
        let inv_var = 1.0 / (0.7_f64 * 0.7_f64);
        let d_neg = x0.clone() - Expr::c(-1.0);
        let d_pos = x0 - Expr::c(2.0);
        let lp_neg =
            Expr::c((2.0_f64 / 3.0).ln()) - Expr::c(0.5 * inv_var) * (d_neg.clone() * d_neg);
        let lp_pos =
            Expr::c((1.0_f64 / 3.0).ln()) - Expr::c(0.5 * inv_var) * (d_pos.clone() * d_pos);
        let skew_mix = lp_neg.log_add_exp(lp_pos);
        g.add_factor("skew0", FactorKind::Expression, &[skew_mix])
            .unwrap();
        for j in 1..4 {
            let args = [g.var(x, j), Expr::c(0.0), Expr::c(1.0)];
            g.add_factor(format!("n{j}"), FactorKind::Normal, &args)
                .unwrap();
        }
        let skewed = GraphTarget::new(Arc::new(g));

        let mut seed_means = Vec::new();
        let mut n_discarded_seeds = 0_usize;
        for s in 0..12_u64 {
            let cfg = CascadeConfig {
                n_chains: 8,
                seed: 500 + s * 17,
                target_ess: Some(TargetEssConfig {
                    target_ess: 300,
                    topology: TargetEssTopologyPreference::LockstepW4Mams,
                    extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                    n_min: 60,
                    n_max: 600,
                    max_extensions: 1,
                    safety_x1000: 1000,
                    rhat_threshold_x1000: 1010,
                    n_superchains: Some(2),
                    force_avx2_eligible: true,
                    ..TargetEssConfig::default()
                }),
                ..CascadeConfig::default()
            };
            let out = run_cascade(&skewed, &cfg);
            assert!(!out.abstained);
            let r = out.diagnostics.target_ess_receipt.as_ref().unwrap();
            assert_eq!(r.receipt_tag, TargetEssReceiptTag::ZeroBiasPrecommitted);
            assert!(r.gate_passed);
            if r.initial_horizon < 600 {
                assert!(
                    r.discarded_production_draws > 0,
                    "seed {s}: inspected diagnostic block must always be discarded"
                );
                n_discarded_seeds += 1;
            }
            let n_tot = (out.chains.len() * out.chains[0].len()) as f64;
            let mean_x0 = out.chains.iter().flatten().map(|d| d[0]).sum::<f64>() / n_tot;
            seed_means.push(mean_x0);
        }
        assert!(
            n_discarded_seeds >= 8,
            "expected most seeds to execute diagnostic sizing (< n_max=600), got {n_discarded_seeds}/12"
        );
        let grand_mean = seed_means.iter().sum::<f64>() / seed_means.len() as f64;
        assert!(
            grand_mean.abs() < 0.2,
            "DiscardAndDouble grand mean across 12 seeds on skewed zero-mean target drifted: {grand_mean}"
        );
    }

    #[test]
    fn phase1b_pilot_and_phase2_chains_do_not_share_starting_states_or_trajectories() {
        // P0-2 regression: verify directly that LockstepW4Mams Phase-2 production chains do NOT
        // start from Phase-1a `warm_states[k].thetas` (the Phase-1b pilot starting positions) and
        // still converge accurately on shifted posteriors (`mu = 25.0, sd = 0.25`).
        let gt = build_gaussian_4wide_graph(4);
        let density = gt.compiled_density().expect("compiled 4-wide density");
        let seed = 314_u64;
        let k_superchains = 2_usize;
        let warmup_n = 120_usize;
        let pilot_n = 32_usize;
        let prod_n = 60_usize;

        // Reconstruct the exact Phase-1a `warm_states` and Phase-1b pilot trajectory.
        let init_starts = dispersed_superchain_starts(4, k_superchains, seed);
        let warmup_seed = derive_seed(seed, 0x5741_524D, 0);
        let mams_cfg = MamsConfig {
            n_warmup: warmup_n,
            n_draws: pilot_n,
            adapt_scales: true,
            ..MamsConfig::default()
        };
        let counter = AtomicU64::new(0);
        let warm_states: Vec<MamsLockstep4WarmupState> = (0..k_superchains)
            .map(|k| {
                let mut eval = CompiledDensityBatch4::new(density, &counter);
                let refs: [&[f64]; 4] = core::array::from_fn(|w| init_starts[k][w].as_slice());
                let chain_ids = [
                    (4 * k) as u32,
                    (4 * k + 1) as u32,
                    (4 * k + 2) as u32,
                    (4 * k + 3) as u32,
                ];
                run_mams_lockstep4_warmup_with_abort(
                    &mut eval,
                    refs,
                    &mams_cfg,
                    warmup_seed,
                    chain_ids,
                    None,
                )
                .unwrap()
            })
            .collect();

        // Directly verify ZERO dependence on `warm_states[*].thetas`: mutating every lane's
        // Phase-1a terminal position (which Phase-1b launches from) MUST produce bit-for-bit
        // identical Phase-2 fresh starting states given the same frozen metric and seed.
        let fresh_init_seed = derive_seed(seed, 0x4444_0000 ^ 0x0020_0000 ^ 0x0001, 0);
        let starts_orig =
            phase2_fresh_superchain_starts(4, k_superchains, &warm_states, fresh_init_seed);
        let mut warm_states_mut = warm_states.clone();
        for (k, st) in warm_states_mut.iter_mut().enumerate() {
            for (w, th) in st.thetas.iter_mut().enumerate() {
                for (j, v) in th.iter_mut().enumerate() {
                    *v = ((k * 100 + w * 10 + j) as f64) * 999.0 - 12_345.0;
                }
            }
        }
        let starts_mut =
            phase2_fresh_superchain_starts(4, k_superchains, &warm_states_mut, fresh_init_seed);
        assert_eq!(
            starts_orig, starts_mut,
            "Phase-2 fresh starting states must be bit-for-bit independent of warm_states[*].thetas"
        );

        // Run a hypothetical coupled block starting directly from `warm_states[k].thetas` with
        // the exact Phase-2 `PROD` seed.
        let prod_seed = derive_seed(seed, 0x4444_0000 ^ 0x0020_0000 ^ 0x0003, 0);
        let mut coupled_first_draws = Vec::new();
        for (k, st) in warm_states.iter().enumerate() {
            let mut eval = CompiledDensityBatch4::new(density, &counter);
            let refs: [&[f64]; 4] = core::array::from_fn(|w| st.thetas[w].as_slice());
            let chain_ids = [
                (4 * k) as u32,
                (4 * k + 1) as u32,
                (4 * k + 2) as u32,
                (4 * k + 3) as u32,
            ];
            let outs = run_mams_lockstep4_frozen_with_abort(
                &mut eval,
                refs,
                &st.metric,
                st.step_size,
                st.n_leapfrog,
                st.refresh_rate,
                prod_n,
                prod_seed,
                chain_ids,
                None,
            )
            .unwrap();
            for out_w in &outs {
                coupled_first_draws.push(unpack_mams_draws(out_w, 4)[0].clone());
            }
        }

        // Run the real engine and verify NO chain shares its starting state or first draw with
        // `warm_states[k].thetas` or the coupled trajectory.
        let cfg = CascadeConfig {
            n_chains: 8,
            seed,
            warmup_steps: Some(warmup_n),
            target_ess: Some(TargetEssConfig {
                target_ess: 400,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                n_min: prod_n as u64,
                n_max: prod_n as u64,
                max_extensions: 0,
                pilot_draws_per_chain: pilot_n,
                n_superchains: Some(k_superchains),
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out = run_cascade(&gt, &cfg);
        assert!(!out.abstained);
        for (c, (ch, coupled_d0)) in out.chains.iter().zip(&coupled_first_draws).enumerate() {
            assert_ne!(
                &ch[0], coupled_d0,
                "chain {c}: Phase-2 must not start from Phase-1b's warm_states[k].thetas"
            );
            let warm_theta = &warm_states[c / 4].thetas[c % 4];
            assert_ne!(
                &ch[0], warm_theta,
                "chain {c}: Phase-2 first draw must not equal warm_states terminal position"
            );
        }

        // Also verify shifted/rescaled target (`mu = 5.0, sd = 0.5`, 10 SDs from origin) converges
        // cleanly after decoupled fresh starts + discarded frozen burn-in.
        let mut g_shift = FactorGraph::new();
        let x = g_shift
            .add_block("x", VarType::Continuous, &[4], false)
            .unwrap();
        for j in 0..4 {
            let args = [g_shift.var(x, j), Expr::c(5.0), Expr::c(0.5)];
            g_shift
                .add_factor(format!("ns{j}"), FactorKind::Normal, &args)
                .unwrap();
        }
        let gt_shift = GraphTarget::new(Arc::new(g_shift));
        let cfg_shift = CascadeConfig {
            n_chains: 8,
            seed: 901,
            target_ess: Some(TargetEssConfig {
                target_ess: 400,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                n_superchains: Some(2),
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out_shift = run_cascade(&gt_shift, &cfg_shift);
        assert!(!out_shift.abstained);
        let r_shift = out_shift.diagnostics.target_ess_receipt.as_ref().unwrap();
        assert!(r_shift.gate_passed);
        assert!(
            r_shift.target_reached,
            "shifted posterior must still reach target_ess: {r_shift:?}"
        );
        let n_tot = (out_shift.chains.len() * out_shift.chains[0].len()) as f64;
        for j in 0..4 {
            let mean = out_shift.chains.iter().flatten().map(|d| d[j]).sum::<f64>() / n_tot;
            assert!(
                (mean - 5.0).abs() < 0.15,
                "shifted coord {j}: expected mean ~5.0, got {mean}"
            );
        }
    }

    #[test]
    fn lockstep_phase2_whitened_fresh_starts_converge_on_correlated_6d_ridge() {
        // Strongly correlated 6-D ridge posterior (`x_j - 0.9 * x_{j-1} ~ N(0, 0.2^2)`): verify
        // whitened `apply_whiten_forward` fresh starts mix cleanly across multiple seeds without
        // falling off the correlated ridge (`min_ess >= 400`, `nested_rhat <= 1.01`).
        let mut g_corr = FactorGraph::new();
        let x = g_corr
            .add_block("x", VarType::Continuous, &[6], false)
            .unwrap();
        g_corr
            .add_factor(
                "c0",
                FactorKind::Normal,
                &[g_corr.var(x, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        for j in 1..6 {
            let mu_j = Expr::c(0.9) * g_corr.var(x, j - 1);
            g_corr
                .add_factor(
                    format!("c{j}"),
                    FactorKind::Normal,
                    &[g_corr.var(x, j), mu_j, Expr::c(0.2)],
                )
                .unwrap();
        }
        let gt_corr = GraphTarget::new(Arc::new(g_corr));
        for &corr_seed in &[17_u64, 77, 131] {
            let cfg_corr = CascadeConfig {
                n_chains: 8,
                seed: corr_seed,
                target_ess: Some(TargetEssConfig {
                    target_ess: 400,
                    topology: TargetEssTopologyPreference::LockstepW4Mams,
                    extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                    n_superchains: Some(2),
                    force_avx2_eligible: true,
                    ..TargetEssConfig::default()
                }),
                ..CascadeConfig::default()
            };
            let out_corr = run_cascade(&gt_corr, &cfg_corr);
            assert!(!out_corr.abstained);
            let r_corr = out_corr.diagnostics.target_ess_receipt.as_ref().unwrap();
            assert!(r_corr.gate_passed);
            assert!(
                r_corr.target_reached,
                "correlated 6-D ridge (seed={corr_seed}) must reach target_ess=400: {r_corr:?}"
            );
        }
    }

    #[test]
    fn single_chain_budget_truncation_never_overwrites_or_passes_gate() {
        // P1-2 regression:
        // 1. Tight budget truncates SingleChainPerCore below `committed_horizon` / `n_min` ->
        //    MUST NEVER stamp `gate_passed: true` or `target_reached: true`.
        let fn_target = FnTarget::new(
            4,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                    lp -= 0.5 * xi * xi;
                }
                lp
            },
        );
        let cfg_trunc = CascadeConfig {
            n_chains: 4,
            seed: 31,
            max_evals: 2_500,
            target_ess: Some(TargetEssConfig {
                target_ess: 10_000,
                topology: TargetEssTopologyPreference::SingleChainPerCore,
                extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                n_min: 50,
                n_max: 2000,
                max_extensions: 0,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out_trunc = run_cascade(&fn_target, &cfg_trunc);
        if !out_trunc.abstained {
            let r = out_trunc
                .diagnostics
                .target_ess_receipt
                .as_ref()
                .expect("receipt present on non-abstained truncated output");
            assert!(
                r.committed_horizon < 2000,
                "expected truncated output with max_evals=2500, got horizon={}",
                r.committed_horizon
            );
            assert!(
                !r.gate_passed,
                "P1-2: budget-truncated SingleChainPerCore MUST NEVER stamp gate_passed=true (receipt={r:?})"
            );
            assert!(
                !r.target_reached,
                "P1-2: budget-truncated SingleChainPerCore MUST NEVER stamp target_reached=true"
            );
            assert!(!r.gate_input.no_mid_chunk_peeking);
            assert!(
                r.topology_reason.contains("budget-truncated"),
                "expected budget-truncated annotation, got: {}",
                r.topology_reason
            );
        }

        // 2. Mid-budget: enough for pilot + D^(0)(50) + X^prod(50), NOT enough for D^(1)(100).
        //    Must complete full 50 draws per chain (`>= n_min`) without overwriting with a tiny
        //    truncated extension.
        let te_base = TargetEssConfig {
            target_ess: 400,
            topology: TargetEssTopologyPreference::SingleChainPerCore,
            extension_mode: TargetEssExtensionMode::DiscardAndDouble,
            n_min: 50,
            n_max: 400,
            max_extensions: 0,
            safety_x1000: 1000,
            rhat_threshold_x1000: 1001,
            pilot_draws_per_chain: 32,
            ..TargetEssConfig::default()
        };
        let probe_out = run_cascade(
            &fn_target,
            &CascadeConfig {
                n_chains: 4,
                seed: 41,
                max_evals: 0,
                target_ess: Some(te_base.clone()),
                ..CascadeConfig::default()
            },
        );
        let probe_total = probe_out.diagnostics.total_evals;
        let mid_cap = usize::try_from(probe_total.saturating_mul(2)).expect("fits");
        let out_mid = run_cascade(
            &fn_target,
            &CascadeConfig {
                n_chains: 4,
                seed: 41,
                max_evals: mid_cap,
                target_ess: Some(TargetEssConfig {
                    max_extensions: 2,
                    ..te_base
                }),
                ..CascadeConfig::default()
            },
        );
        assert!(!out_mid.abstained);
        let r_mid = out_mid.diagnostics.target_ess_receipt.as_ref().unwrap();
        assert_eq!(
            r_mid.committed_horizon, r_mid.initial_horizon,
            "mid-budget SingleChainPerCore must keep full round-0 horizon rather than a tiny truncated extension"
        );
        assert!(r_mid.committed_horizon >= 50);
        assert!(
            out_mid
                .chains
                .iter()
                .all(|c| c.len() == r_mid.committed_horizon as usize)
        );
        assert!(r_mid.gate_passed);
    }

    #[test]
    fn explicit_lockstep_respects_disable_compiled_density_and_integral_contract() {
        // P2-8 regression: explicit LockstepW4Mams must NOT bypass `enable_compiled_density=false`
        // or silently drop `OutputContract::IntegralEstimate`.
        let gt = build_gaussian_4wide_graph(4);

        let cfg_disabled = CascadeConfig {
            n_chains: 4,
            seed: 42,
            enable_compiled_density: false,
            target_ess: Some(TargetEssConfig {
                target_ess: 400,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out_disabled = run_cascade(&gt, &cfg_disabled);
        let r_disabled = out_disabled
            .diagnostics
            .target_ess_receipt
            .as_ref()
            .unwrap();
        assert_eq!(
            r_disabled.chosen_topology,
            TargetEssTopology::SingleChainPerCore
        );

        let cfg_integral = CascadeConfig {
            n_chains: 4,
            seed: 42,
            output_contract: OutputContract::IntegralEstimate,
            target_ess: Some(TargetEssConfig {
                target_ess: 400,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                force_avx2_eligible: true,
                ..TargetEssConfig::default()
            }),
            ..CascadeConfig::default()
        };
        let out_integral = run_cascade(&gt, &cfg_integral);
        let r_integral = out_integral
            .diagnostics
            .target_ess_receipt
            .as_ref()
            .unwrap();
        assert_eq!(
            r_integral.chosen_topology,
            TargetEssTopology::SingleChainPerCore
        );
    }
}
