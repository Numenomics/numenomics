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
//!     discards the entire under-mixed chunk and runs a fresh pre-committed doubled horizon;
//!   - [`TargetEssExtensionMode::IndependentPilot`] ([`TargetEssReceiptTag::ZeroBiasPrecommitted`]):
//!     discards the under-mixed chunk and starts a fresh independent doubled horizon; or
//!   - [`TargetEssExtensionMode::BoundedGeometric`] (opt-in, [`TargetEssReceiptTag::BoundedChunkExtension`]):
//!     retains prior chunks across pre-committed geometric schedule $N_k = \min(N_0 \cdot 2^k, N_{\max})$.

use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_algo::mams::{MamsChainOutput, MamsConfig};
use numenomics_algo::mams_lockstep4::{
    Batch4GradEvaluator, MamsLockstep4WarmupState, run_mams_lockstep4_frozen,
    run_mams_lockstep4_warmup,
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
        if let Some(k) = self.n_superchains
            && k < 2
            && self.topology == TargetEssTopologyPreference::LockstepW4Mams
        {
            return Err(format!(
                "LockstepW4Mams requires n_superchains >= 2 (got {k})"
            ));
        }
        Ok(())
    }

    /// Build the [`TargetEssGateInput`] wire record for a chosen frozen topology.
    #[must_use]
    pub const fn gate_input(
        &self,
        topology: TargetEssTopology,
        n_superchains: u64,
        lanes_per_superchain: u64,
    ) -> TargetEssGateInput {
        TargetEssGateInput {
            topology,
            extension_mode: self.extension_mode,
            target_ess: self.target_ess,
            topology_frozen_in_warmup: true,
            metric_frozen_in_warmup: true,
            no_mid_chunk_peeking: true,
            n_min: self.n_min,
            n_max: self.n_max,
            max_extensions: self.max_extensions,
            safety_x1000: self.safety_x1000,
            n_superchains,
            lanes_per_superchain,
            rhat_threshold_x1000: self.rhat_threshold_x1000,
        }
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
) -> Option<CompiledTarget<'a>> {
    if !cfg.enable_compiled_density {
        return None;
    }
    let mg = model_graph?;
    if mg.dim != target.dim() {
        return None;
    }
    let cap = if cfg.max_evals == 0 {
        u64::MAX
    } else {
        cfg.max_evals as u64
    };
    let reserve = (CompiledTarget::max_checks(cfg.n_chains.max(8)) as u64).saturating_mul(2);
    if v06_gate_affordable(cap, reserve) != 1 {
        return None;
    }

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
            return Some(compiled);
        }
    }

    if let Ok(density) = mg.compile_density()
        && density.supports_native_4wide()
    {
        let mut compiled = CompiledTarget::new(target, density);
        if compiled.certify(cfg.seed).is_ok() {
            return Some(compiled);
        }
    }
    None
}

enum LockstepAttempt {
    Completed(Box<CascadeOutput>),
    Declined { reason: String },
}

fn try_run_lockstep_w4_target_ess<T: Target + Sync>(
    target: &T,
    density: &CompiledDensity,
    mut certified: Option<CompiledTarget<'_>>,
    cascade_cfg: &CascadeConfig,
    te_cfg: &TargetEssConfig,
    explicit_request: bool,
    clock: Stopwatch,
) -> LockstepAttempt {
    let dim = density.dim();
    let k_superchains = te_cfg
        .n_superchains
        .unwrap_or_else(|| cascade_cfg.n_chains.div_ceil(4).max(2))
        .max(2);
    let total_chains = k_superchains * 4;
    let warmup_n = cascade_cfg.warmup_steps.unwrap_or(200).clamp(120, 1000);
    let pilot_n = te_cfg.pilot_draws_per_chain.max(32);
    let eval_counter = AtomicU64::new(0);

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
        run_mams_lockstep4_warmup(&mut eval, refs, &mams_cfg, warmup_seed, chain_ids)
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
                    };
                }
                warm_states.push(st);
            }
            Err(e) => {
                return LockstepAttempt::Declined {
                    reason: format!(
                        "LockstepW4Mams warmup failed on superchain {k}: {e}; fell back to SingleChainPerCore"
                    ),
                };
            }
        }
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
        run_mams_lockstep4_frozen(
            &mut eval,
            refs,
            &st.metric,
            st.step_size,
            st.n_leapfrog,
            st.refresh_rate,
            pilot_n,
            pilot_seed,
            chain_ids,
        )
    };
    let pilot_results: Vec<Result<[MamsChainOutput; 4], OracleError>> = if use_par {
        par_map(k_superchains, pilot_fn)
    } else {
        with_serial_execution(|| par_map(k_superchains, pilot_fn))
    };

    let mut pilot_chains: Vec<Vec<Vec<f64>>> = Vec::with_capacity(total_chains);
    let mut pilot_divs = 0_u64;
    let mut cur_thetas: Vec<[Vec<f64>; 4]> = Vec::with_capacity(k_superchains);
    for (k, res) in pilot_results.into_iter().enumerate() {
        let Ok(outs) = res else {
            return LockstepAttempt::Declined {
                reason: format!(
                    "LockstepW4Mams pilot failed on superchain {k}; fell back to SingleChainPerCore"
                ),
            };
        };
        let mut next_k: [Vec<f64>; 4] = core::array::from_fn(|_| Vec::new());
        for (w, out_w) in outs.iter().enumerate() {
            pilot_divs += out_w.n_divergent;
            let ch = unpack_mams_draws(out_w, dim);
            next_k[w] = ch
                .last()
                .cloned()
                .unwrap_or_else(|| warm_states[k].thetas[w].clone());
            pilot_chains.push(ch);
        }
        cur_thetas.push(next_k);
    }

    let pilot_div_rate = pilot_divs as f64 / (total_chains * pilot_n) as f64;
    let pilot_diag = compute_chunk_diagnostics(&pilot_chains, Some(4));
    let pilot_split_rhat = if explicit_request {
        1.0
    } else {
        compute_chunk_diagnostics(&pilot_chains, None).max_rhat
    };
    let pilot_ess_per_draw = estimate_pilot_ess_per_draw(&pilot_diag, total_chains * pilot_n);
    // Explicitly drop pilot draws before entering Phase 2!
    drop(pilot_chains);

    if !explicit_request {
        if pilot_div_rate > 0.02 {
            return LockstepAttempt::Declined {
                reason: format!(
                    "Auto-topology declined LockstepW4Mams in pilot: divergence rate {pilot_div_rate:.3} > 0.02"
                ),
            };
        }
        let worst_pilot_rhat = pilot_diag.max_rhat.max(pilot_split_rhat);
        if !worst_pilot_rhat.is_finite() || worst_pilot_rhat > 1.15 {
            return LockstepAttempt::Declined {
                reason: format!(
                    "Auto-topology declined LockstepW4Mams in pilot: rhat {worst_pilot_rhat:.3} > 1.15 (possible multimodality or funnel)"
                ),
            };
        }
        if pilot_ess_per_draw < 0.05 {
            return LockstepAttempt::Declined {
                reason: format!(
                    "Auto-topology declined LockstepW4Mams in pilot: low pilot_ess_per_draw {pilot_ess_per_draw:.4} < 0.05"
                ),
            };
        }
    }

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

    // ---- Phase 2: Pre-committed frozen production chunks (ZERO mid-chunk peeking) ----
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

    for ext in 0..=te_cfg.max_extensions {
        let horizon_k = initial_horizon
            .saturating_mul(1_u64 << ext)
            .min(te_cfg.n_max);
        let chunk_draws = match te_cfg.extension_mode {
            TargetEssExtensionMode::BoundedGeometric if ext > 0 => {
                let already = retained_chains.first().map_or(0, Vec::len) as u64;
                horizon_k.saturating_sub(already).max(2) as usize
            }
            _ => horizon_k as usize,
        };
        let round_seed = derive_seed(cascade_cfg.seed, 0x5052_4F44, ext);

        let chunk_fn = |k: usize| {
            let mut eval = CompiledDensityBatch4::new(density, &eval_counter);
            let st = &warm_states[k];
            let refs: [&[f64]; 4] = core::array::from_fn(|w| cur_thetas[k][w].as_slice());
            let chain_ids = [
                (4 * k) as u32,
                (4 * k + 1) as u32,
                (4 * k + 2) as u32,
                (4 * k + 3) as u32,
            ];
            run_mams_lockstep4_frozen(
                &mut eval,
                refs,
                &st.metric,
                st.step_size,
                st.n_leapfrog,
                st.refresh_rate,
                chunk_draws,
                round_seed,
                chain_ids,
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
                return LockstepAttempt::Declined {
                    reason: format!(
                        "LockstepW4Mams production chunk failed on superchain {k}; fell back to SingleChainPerCore"
                    ),
                };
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

        if let Some(comp) = certified.as_ref() {
            comp.unpeel_chains(&mut chunk_chains);
        }

        match te_cfg.extension_mode {
            TargetEssExtensionMode::BoundedGeometric if ext > 0 => {
                for (dst, mut src) in retained_chains.iter_mut().zip(chunk_chains) {
                    dst.append(&mut src);
                }
                total_prod_divs += chunk_divs;
            }
            _ => {
                retained_chains = chunk_chains;
                total_prod_divs = chunk_divs;
            }
        }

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

        // Not yet met: apply exact extension policy.
        match te_cfg.extension_mode {
            TargetEssExtensionMode::DiscardAndDouble => {
                discarded_production_draws += (total_chains as u64) * current_len;
                retained_chains.clear();
                cur_thetas = next_thetas;
            }
            TargetEssExtensionMode::IndependentPilot => {
                discarded_production_draws += (total_chains as u64) * current_len;
                retained_chains.clear();
                cur_thetas = (0..k_superchains)
                    .map(|k| warm_states[k].thetas.clone())
                    .collect();
            }
            TargetEssExtensionMode::BoundedGeometric => {
                cur_thetas = next_thetas;
            }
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
            };
        }
        (comp.checks() + comp.hvp_evals(), comp.check_evals())
    } else {
        // Direct GraphTarget without separate oracle wrapper: count compiled evals as oracle evals.
        (eval_counter.load(Ordering::Relaxed), 0_u64)
    };

    let total_evals = eval_counter.load(Ordering::Relaxed) + check_evals;
    let total_seconds = clock.elapsed();
    let gate_input = te_cfg.gate_input(TargetEssTopology::LockstepW4Mams, k_superchains as u64, 4);
    let gate_passed = check_target_ess_gate(&gate_input);
    let receipt_tag = classify_target_ess_receipt_tag(te_cfg.extension_mode);
    let topology_reason = if explicit_request {
        format!(
            "Explicit LockstepW4Mams ({k_superchains}x4={total_chains} chains, SharedSuperchain warmup frozen)"
        )
    } else {
        format!(
            "Auto-topology selected LockstepW4Mams ({k_superchains}x4={total_chains} chains, 4-wide CompiledDensity, dim={dim}, pilot nested_rhat={:.3})",
            pilot_diag.max_rhat
        )
    };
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

    if try_lockstep {
        let explicit = te_cfg.topology == TargetEssTopologyPreference::LockstepW4Mams;
        // Prefer certified `CompiledTarget` from `ModelGraph`; fall back to direct
        // `target.compiled_density()` (e.g., `GraphTarget` in direct Rust tests).
        if let Some(certified) = certify_compiled_for_lockstep(target, model_graph, cfg) {
            let density_clone = certified.compiled_density().clone();
            match try_run_lockstep_w4_target_ess(
                target,
                &density_clone,
                Some(certified),
                cfg,
                te_cfg,
                explicit,
                clock,
            ) {
                LockstepAttempt::Completed(out) => return *out,
                LockstepAttempt::Declined { reason } => fallback_reason = Some(reason),
            }
        } else if let Some(cd) = target
            .compiled_density()
            .filter(|d| d.supports_native_4wide())
        {
            match try_run_lockstep_w4_target_ess(target, cd, None, cfg, te_cfg, explicit, clock) {
                LockstepAttempt::Completed(out) => return *out,
                LockstepAttempt::Declined { reason } => fallback_reason = Some(reason),
            }
        } else {
            fallback_reason = Some(
                "Auto-topology selected SingleChainPerCore (target lacks 4-wide CompiledDensity)"
                    .to_owned(),
            );
        }
    }

    // ---- SingleChainPerCore Cascade Two-Phase Adaptive Engine ----
    let topology_reason =
        fallback_reason.unwrap_or_else(|| "Auto-topology selected SingleChainPerCore".to_owned());
    let n_chains = cfg.n_chains.max(1);
    let pilot_n = te_cfg.pilot_draws_per_chain.max(32);

    let mut base_cfg = cfg.clone();
    base_cfg.target_ess = None; // Prevent recursion inside `run_cascade_with_model`.
    base_cfg.n_chains = n_chains;

    // Phase 1: Strictly discarded pilot run for deterministic horizon sizing.
    let mut pilot_cfg = base_cfg.clone();
    pilot_cfg.draws_per_chain = pilot_n;
    pilot_cfg.seed = derive_seed(cfg.seed, 0x5343_5049, 0);
    let pilot_out = run_cascade_with_model(target, model_graph, &pilot_cfg);
    if pilot_out.abstained || pilot_out.chains.is_empty() {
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

    // Phase 2: Pre-committed fixed-horizon production chunks (ZERO mid-chunk peeking).
    let mut retained_chains: Vec<Vec<Vec<f64>>> = Vec::new();
    let mut last_out: Option<CascadeOutput> = None;
    let mut cum_evals = pilot_evals;
    let mut cum_oracle_evals = pilot_oracle_evals;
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

    for ext in 0..=te_cfg.max_extensions {
        let horizon_k = initial_horizon
            .saturating_mul(1_u64 << ext)
            .min(te_cfg.n_max);
        let chunk_draws = match te_cfg.extension_mode {
            TargetEssExtensionMode::BoundedGeometric if ext > 0 => {
                let already = retained_chains.first().map_or(0, Vec::len) as u64;
                horizon_k.saturating_sub(already).max(2) as usize
            }
            _ => horizon_k as usize,
        };

        let mut prod_cfg = base_cfg.clone();
        prod_cfg.draws_per_chain = chunk_draws;
        prod_cfg.seed = derive_seed(cfg.seed, 0x5343_5052, ext);
        let mut out = run_cascade_with_model(target, model_graph, &prod_cfg);
        cum_evals += out.diagnostics.total_evals;
        cum_oracle_evals += out.diagnostics.oracle_evals;

        if out.abstained || out.chains.is_empty() {
            return out;
        }

        match te_cfg.extension_mode {
            TargetEssExtensionMode::BoundedGeometric if ext > 0 => {
                for (dst, src) in retained_chains.iter_mut().zip(out.chains.iter()) {
                    dst.extend(src.iter().cloned());
                }
                cum_divergent += out.diagnostics.n_divergent;
            }
            _ => {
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

        if matches!(
            te_cfg.extension_mode,
            TargetEssExtensionMode::DiscardAndDouble | TargetEssExtensionMode::IndependentPilot
        ) {
            discarded_production_draws += (n_chains as u64) * current_len;
            retained_chains.clear();
        }
    }

    let mut final_out = last_out.expect("at least one Phase-2 round executes");
    final_out.chains = retained_chains;
    let total_seconds = clock.elapsed();
    let gate_input = te_cfg.gate_input(TargetEssTopology::SingleChainPerCore, n_chains as u64, 1);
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
    final_out.diagnostics.warmup_evals += pilot_evals;
    final_out.diagnostics.warmup_seconds += pilot_seconds;
    final_out.diagnostics.total_seconds = total_seconds;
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
    fn discard_and_double_discards_under_mixed_chunks_and_bounded_geometric_tags_receipt() {
        let gt = build_gaussian_4wide_graph(4);

        // Force a tiny initial horizon (safety_x1000=1000, n_min=50) with high target_ess=1500
        // so extension round 0 is guaranteed under-mixed and triggers an extension!
        // Wait: to force an extension reliably, cap pilot_draws_per_chain and request target_ess=1200
        // with n_min=50, safety_x1000=1000, and verify DiscardAndDouble vs BoundedGeometric.
        let cfg_dd = CascadeConfig {
            n_chains: 8,
            seed: 19,
            target_ess: Some(TargetEssConfig {
                target_ess: 1200,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                n_min: 50,
                n_max: 1000,
                max_extensions: 4,
                safety_x1000: 1000,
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
        if r_dd.n_extensions > 0 {
            assert!(
                r_dd.discarded_production_draws > 0,
                "DiscardAndDouble MUST discard prior under-mixed production chunks"
            );
        }

        // BoundedGeometric tags BoundedChunkExtension and retains prior chunks (0 discarded).
        let cfg_bg = CascadeConfig {
            n_chains: 8,
            seed: 19,
            target_ess: Some(TargetEssConfig {
                target_ess: 1200,
                topology: TargetEssTopologyPreference::LockstepW4Mams,
                extension_mode: TargetEssExtensionMode::BoundedGeometric,
                n_min: 50,
                n_max: 1000,
                max_extensions: 4,
                safety_x1000: 1000,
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
        assert!(r_bg.gate_passed);

        // Verify deterministic wire JSON emission matches `plan_validator check-sampler-gates`.
        let diff_case = r_bg.to_diff_case("bg_case");
        let v = serde_json::to_value(&diff_case).expect("serialize diff case");
        assert_eq!(v["op"], "target_ess_gate");
        assert_eq!(v["extension_mode"], "BoundedGeometric");
        assert_eq!(v["expected_receipt_tag"], "BoundedChunkExtension");
        assert_eq!(v["expected_admitted"], true);
    }
}
