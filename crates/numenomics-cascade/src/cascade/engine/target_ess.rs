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
//! - **Phase 2 (Committed Production — ZERO mid-chunk peeking):**
//!   Runs the exact pre-committed horizon with frozen topology/metric/step size, evaluates
//!   post-hoc bulk/tail ESS and split-$\widehat{R}$ (or Margossian et al. 2024 nested-$\widehat{R}$
//!   for `LockstepW4Mams` superchains), and if under-mixed either:
//!   - [`TargetEssExtensionMode::DiscardAndDouble`] (default, [`TargetEssReceiptTag::ZeroBiasPrecommitted`]):
//!     discards the entire under-mixed chunk and runs a fresh pre-committed doubled horizon from
//!     the Phase-1a frozen post-warmup state (never reusing the discarded chunk's terminal draw);
//!   - [`TargetEssExtensionMode::IndependentPilot`] ([`TargetEssReceiptTag::ZeroBiasPrecommitted`]):
//!     discards the under-mixed chunk and starts a fresh independent doubled horizon from newly
//!     dispersed independent starts (with fixed discarded frozen burn-in); or
//!   - [`TargetEssExtensionMode::BoundedGeometric`] (opt-in, [`TargetEssReceiptTag::BoundedChunkExtension`]):
//!     retains prior chunks across pre-committed geometric schedule $N_k = \min(N_0 \cdot 2^k, N_{\max})$.
//!
//! For `SingleChainPerCore`, each Phase-2 round executes an independent full Cascade
//! warmup+sampling run (so hyperparameters are frozen within each round's warmup prior to that
//! round's fixed-horizon sampling block and never adapted during sampling).
//! All warmup, pilot, and production/extension rounds share a single cumulative `max_evals` and
//! `max_seconds` budget.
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
    /// Total production draws discarded under `DiscardAndDouble` or `IndependentPilot`
    /// (`0` when `n_extensions == 0` or under `BoundedGeometric`).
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
    let n_draws = chains.first().map_or(0, Vec::len);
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
            for (t, draw) in ch.iter().enumerate() {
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
        // Reserve space for init, audit, and at least `n_min` production draws at upper bound.
        let min_prod_reserve = te_cfg
            .n_min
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
    let pilot_upper_evals = (pilot_n as u64)
        .saturating_mul(upper_evals_per_draw)
        .saturating_add(total_chains as u64)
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

    // P1-1: Initialize Phase-2 starting positions strictly from Phase-1a frozen `warm_states`
    // (NEVER from discarded `pilot_chains` terminal states!). Under `IndependentPilot`, each
    // round independently draws freshly dispersed starts + fixed discarded frozen burn-in.
    let mut cur_thetas: Vec<[Vec<f64>; 4]> = (0..k_superchains)
        .map(|k| warm_states[k].thetas.clone())
        .collect();
    let independent_burn_in = (warmup_n / 4).clamp(32, 128);

    // ---- Phase 2: Pre-committed frozen production chunks (ZERO mid-chunk peeking) ----
    let no_mid_chunk_peeking = true;
    let mut retained_chains: Vec<Vec<Vec<f64>>> = Vec::new();
    let mut total_prod_divs = 0_u64;
    let mut discarded_production_draws = 0_u64;
    let mut final_horizon = initial_horizon;
    let mut final_ext = 0_u64;
    let mut final_diag = ChunkDiagnostics {
        min_bulk_ess: 0.0,
        min_tail_ess: 0.0,
        min_ess: 0.0,
        max_rhat: f64::INFINITY,
    };
    let mut target_reached = false;
    let mut budget_stopped = false;

    for ext in 0..=te_cfg.max_extensions {
        let horizon_k = initial_horizon
            .saturating_mul(1_u64 << ext)
            .min(te_cfg.n_max);
        let chunk_draws = match te_cfg.extension_mode {
            TargetEssExtensionMode::BoundedGeometric if ext > 0 => {
                let already = retained_chains.first().map_or(0, Vec::len) as u64;
                let remaining = horizon_k.saturating_sub(already);
                if remaining == 0 {
                    break;
                }
                remaining as usize
            }
            _ => horizon_k as usize,
        };

        let burn_in_draws = if te_cfg.extension_mode == TargetEssExtensionMode::IndependentPilot {
            independent_burn_in as u64
        } else {
            0
        };
        let round_init_evals = if te_cfg.extension_mode == TargetEssExtensionMode::IndependentPilot
        {
            (total_chains as u64).saturating_mul(2)
        } else {
            total_chains as u64
        };
        let upper_needed_evals = (chunk_draws as u64 + burn_in_draws)
            .saturating_mul(upper_evals_per_draw)
            .saturating_add(round_init_evals)
            .saturating_add(audit_reserve);
        if !budget.can_afford_evals(current_used_evals(), upper_needed_evals, clock.elapsed()) {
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

        // Prepare round starting positions honoring `V011TargetEssStopping.lean` independence:
        // - `DiscardAndDouble`: always start from frozen Phase-1a `warm_states[k].thetas` (never
        //   from discarded pilot or discarded chunk terminal draws).
        // - `IndependentPilot`: start from freshly dispersed independent starts + fixed discarded
        //   burn-in under the frozen Phase-1a `(metric, step_size, n_leapfrog, refresh_rate)`.
        // - `BoundedGeometric`: round 0 starts from `warm_states[k].thetas`; `ext > 0` continues
        //   from the retained chunk's terminal `cur_thetas` (`BoundedChunkExtension`).
        let mut round_start_thetas = if te_cfg.extension_mode
            == TargetEssExtensionMode::IndependentPilot
        {
            let fresh_init_seed = derive_seed(cascade_cfg.seed, 0x494E_4954, ext);
            let fresh_starts = dispersed_superchain_starts(dim, k_superchains, fresh_init_seed);
            let burn_seed = derive_seed(cascade_cfg.seed, 0x4255_524E, ext);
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
            let mut burn_failed: Option<usize> = None;
            for (k, res) in burn_results.into_iter().enumerate() {
                let Ok(outs) = res else {
                    burn_failed = Some(k);
                    break;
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
            if let Some(k) = burn_failed {
                if !retained_chains.is_empty() {
                    budget_stopped = true;
                    break;
                }
                return LockstepAttempt::Declined {
                    reason: format!(
                        "LockstepW4Mams independent burn-in failed or hit budget on superchain {k}; fell back to SingleChainPerCore"
                    ),
                    spent_evals: current_used_evals(),
                    spent_oracle_evals: current_oracle_evals(),
                };
            }
            post_burn
        } else if te_cfg.extension_mode == TargetEssExtensionMode::DiscardAndDouble {
            (0..k_superchains)
                .map(|k| warm_states[k].thetas.clone())
                .collect()
        } else {
            cur_thetas.clone()
        };

        let round_seed = derive_seed(cascade_cfg.seed, 0x5052_4F44, ext);

        let chunk_fn = |k: usize| {
            let mut eval = CompiledDensityBatch4::new(density, &eval_counter);
            let st = &warm_states[k];
            let refs: [&[f64]; 4] = core::array::from_fn(|w| round_start_thetas[k][w].as_slice());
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
                    .unwrap_or_else(|| round_start_thetas[k][w].clone());
                chunk_chains.push(ch);
            }
            next_thetas.push(next_k);
        }

        if let Some(k) = chunk_failed {
            // P1-2d: `retained_chains` was NOT cleared before running this extension round, so
            // any mid-chunk budget abort keeps the previously completed full-horizon block intact.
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

        if let Some(comp) = certified.as_ref() {
            comp.unpeel_chains(&mut chunk_chains);
        }

        // P1-2d: Only discard & replace `retained_chains` AFTER the candidate round succeeds.
        match te_cfg.extension_mode {
            TargetEssExtensionMode::BoundedGeometric if ext > 0 => {
                for (dst, mut src) in retained_chains.iter_mut().zip(chunk_chains) {
                    dst.append(&mut src);
                }
                total_prod_divs += chunk_divs;
                cur_thetas = next_thetas;
            }
            TargetEssExtensionMode::BoundedGeometric => {
                retained_chains = chunk_chains;
                total_prod_divs = chunk_divs;
                cur_thetas = next_thetas;
            }
            TargetEssExtensionMode::DiscardAndDouble | TargetEssExtensionMode::IndependentPilot => {
                if let Some(prev_len) = retained_chains.first().map(Vec::len) {
                    discarded_production_draws += (total_chains as u64) * (prev_len as u64);
                }
                retained_chains = chunk_chains;
                total_prod_divs = chunk_divs;
            }
        }
        round_start_thetas.clear();

        let current_len = retained_chains.first().map_or(0, Vec::len) as u64;
        final_horizon = current_len;
        final_ext = ext;
        final_diag = compute_chunk_diagnostics(&retained_chains, Some(4));
        target_reached = final_diag.min_ess >= te_cfg.target_ess as f64
            && final_diag.max_rhat.is_finite()
            && final_diag.max_rhat <= rhat_threshold;

        if target_reached || ext == te_cfg.max_extensions || current_len >= te_cfg.n_max {
            break;
        }

        // Pre-check whether the next extension round fits in remaining budget at exact upper bound.
        let next_horizon = initial_horizon
            .saturating_mul(1_u64 << (ext + 1))
            .min(te_cfg.n_max);
        let next_chunk_draws = match te_cfg.extension_mode {
            TargetEssExtensionMode::BoundedGeometric => next_horizon.saturating_sub(current_len),
            _ => next_horizon,
        };
        let next_upper_needed = (next_chunk_draws + burn_in_draws)
            .saturating_mul(upper_evals_per_draw)
            .saturating_add(round_init_evals)
            .saturating_add(audit_reserve);
        if next_chunk_draws == 0
            || !budget.can_afford_evals(current_used_evals(), next_upper_needed, clock.elapsed())
        {
            budget_stopped = true;
            break;
        }
    }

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
    let gate_passed = check_target_ess_gate(&gate_input);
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
    // Each Phase-2 round runs an independent full Cascade warmup+sampling block under a single
    // shared cumulative `max_evals` / `max_seconds` budget, freezing hyperparameters within each
    // round's warmup prior to fixed-horizon production sampling with zero mid-chunk peeking.
    let budget = SharedBudget::from_cascade_cfg(cfg);
    let topology_frozen_in_warmup = true;
    let metric_frozen_in_warmup = true;
    let no_mid_chunk_peeking = true;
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
    let pilot_diag = compute_chunk_diagnostics(&pilot_out.chains, None);
    let pilot_ess_per_draw = estimate_pilot_ess_per_draw(&pilot_diag, pilot_total_draws);
    let pilot_evals = pilot_out.diagnostics.total_evals;
    let pilot_oracle_evals = pilot_out.diagnostics.oracle_evals;
    let pilot_seconds = clock.elapsed();
    // Explicitly discard all pilot draws before Phase 2!
    drop(pilot_out);

    let initial_horizon = compute_pilot_sized_horizon(
        te_cfg.target_ess,
        te_cfg.safety_x1000,
        n_chains,
        pilot_ess_per_draw,
        te_cfg.n_min,
        te_cfg.n_max,
    );
    let rhat_threshold = te_cfg.rhat_threshold_x1000 as f64 / 1000.0;

    // Phase 2: Pre-committed fixed-horizon production chunks (ZERO mid-chunk peeking) sharing
    // one cumulative `max_evals` / `max_seconds` budget (including declined Lockstep evals).
    let mut retained_chains: Vec<Vec<Vec<f64>>> = Vec::new();
    let mut last_out: Option<CascadeOutput> = None;
    let mut cum_evals = prior_spent_evals.saturating_add(pilot_evals);
    let mut cum_oracle_evals = prior_spent_oracle_evals.saturating_add(pilot_oracle_evals);
    let mut cum_divergent = 0_u64;
    let mut discarded_production_draws = 0_u64;
    let mut final_horizon = initial_horizon;
    let mut final_ext = 0_u64;
    let mut final_diag = ChunkDiagnostics {
        min_bulk_ess: 0.0,
        min_tail_ess: 0.0,
        min_ess: 0.0,
        max_rhat: f64::INFINITY,
    };
    let mut target_reached = false;
    let mut budget_stopped = false;

    for ext in 0..=te_cfg.max_extensions {
        if budget.is_exhausted(cum_evals, clock.elapsed()) {
            if ext == 0 {
                return CascadeOutput {
                    chains: Vec::new(),
                    log_weights: None,
                    integral_estimate: None,
                    abstained: true,
                    abstain_reason: Some(
                        "evaluation or wall-clock budget exhausted before Phase-2 production"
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
            budget_stopped = true;
            break;
        }

        let horizon_k = initial_horizon
            .saturating_mul(1_u64 << ext)
            .min(te_cfg.n_max);
        let chunk_draws = match te_cfg.extension_mode {
            TargetEssExtensionMode::BoundedGeometric if ext > 0 => {
                let already = retained_chains.first().map_or(0, Vec::len) as u64;
                let remaining = horizon_k.saturating_sub(already);
                // `run_cascade_with_model` requires at least 2 draws per chain; never exceed `n_max`.
                if remaining < 2 {
                    break;
                }
                remaining as usize
            }
            _ => horizon_k as usize,
        };

        let mut prod_cfg = base_cfg.clone();
        prod_cfg.draws_per_chain = chunk_draws;
        prod_cfg.seed = derive_seed(cfg.seed, 0x5343_5052, ext);
        if let Some(rem) = budget.remaining_evals(cum_evals) {
            prod_cfg.max_evals = usize::try_from(rem).unwrap_or(usize::MAX);
        }
        prod_cfg.max_seconds = budget.remaining_seconds(clock.elapsed());

        let mut out = run_cascade_with_model(target, model_graph, &prod_cfg);
        cum_evals = cum_evals.saturating_add(out.diagnostics.total_evals);
        cum_oracle_evals = cum_oracle_evals.saturating_add(out.diagnostics.oracle_evals);

        if out.abstained || out.chains.is_empty() {
            // P1-2d: `retained_chains` was NOT cleared before launching this extension round, so
            // abstaining under a tight remaining budget preserves the previous completed block.
            if last_out.is_some() && !retained_chains.is_empty() {
                budget_stopped = true;
                break;
            }
            out.diagnostics.total_evals = cum_evals;
            out.diagnostics.oracle_evals = cum_oracle_evals;
            out.diagnostics.warmup_evals = out
                .diagnostics
                .warmup_evals
                .saturating_add(prior_spent_evals)
                .saturating_add(pilot_evals);
            out.diagnostics.max_evals = cfg.max_evals as u64;
            out.diagnostics.total_seconds = clock.elapsed();
            return out;
        }

        // P1-2d: Only discard & replace `retained_chains` AFTER the candidate round succeeds.
        match te_cfg.extension_mode {
            TargetEssExtensionMode::BoundedGeometric if ext > 0 => {
                for (dst, src) in retained_chains.iter_mut().zip(out.chains.iter()) {
                    dst.extend(src.iter().cloned());
                }
                cum_divergent += out.diagnostics.n_divergent;
            }
            TargetEssExtensionMode::BoundedGeometric => {
                retained_chains = std::mem::take(&mut out.chains);
                cum_divergent = out.diagnostics.n_divergent;
            }
            TargetEssExtensionMode::DiscardAndDouble | TargetEssExtensionMode::IndependentPilot => {
                if let Some(prev_len) = retained_chains.first().map(Vec::len) {
                    discarded_production_draws += (n_chains as u64) * (prev_len as u64);
                }
                retained_chains = std::mem::take(&mut out.chains);
                cum_divergent = out.diagnostics.n_divergent;
            }
        }
        last_out = Some(out);

        let current_len = retained_chains.first().map_or(0, Vec::len) as u64;
        final_horizon = current_len;
        final_ext = ext;
        final_diag = compute_chunk_diagnostics(&retained_chains, None);
        target_reached = final_diag.min_ess >= te_cfg.target_ess as f64
            && final_diag.max_rhat.is_finite()
            && final_diag.max_rhat <= rhat_threshold;

        if target_reached || ext == te_cfg.max_extensions || current_len >= te_cfg.n_max {
            break;
        }

        // Stop if budget is exhausted or next BoundedGeometric delta would be < 2 draws.
        let next_horizon = initial_horizon
            .saturating_mul(1_u64 << (ext + 1))
            .min(te_cfg.n_max);
        let bg_cannot_step = te_cfg.extension_mode == TargetEssExtensionMode::BoundedGeometric
            && next_horizon.saturating_sub(current_len) < 2;
        if bg_cannot_step || budget.is_exhausted(cum_evals, clock.elapsed()) {
            budget_stopped = !bg_cannot_step;
            break;
        }
    }

    let mut final_out = last_out.expect("at least one Phase-2 round executes");
    final_out.chains = retained_chains;
    let total_seconds = clock.elapsed();
    if budget_stopped {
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
    let gate_passed = check_target_ess_gate(&gate_input);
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
        n_extensions: final_ext,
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
    final_out.diagnostics.requested_draws_per_chain = final_horizon as usize;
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
            "expected target_ess=400 reached: min_ess={}, max_rhat={}",
            receipt.achieved_min_ess, receipt.achieved_max_rhat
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
        assert!(r.target_reached);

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
        // P2-1 regression: when `n_max - n_min == 1`, BoundedGeometric MUST NEVER exceed `n_max`.
        let gt = build_gaussian_4wide_graph(4);
        for topo in [
            TargetEssTopologyPreference::LockstepW4Mams,
            TargetEssTopologyPreference::SingleChainPerCore,
        ] {
            let cfg = CascadeConfig {
                n_chains: if topo == TargetEssTopologyPreference::LockstepW4Mams {
                    8
                } else {
                    4
                },
                seed: 55,
                target_ess: Some(TargetEssConfig {
                    target_ess: 5000,
                    topology: topo,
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
                "{topo:?}: BoundedGeometric overflowed n_max=51 with committed_horizon={}",
                r.committed_horizon
            );
            assert!(out.chains[0].len() <= 51);
            assert!(r.gate_passed);
        }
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
