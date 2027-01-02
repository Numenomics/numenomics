//! Configuration, regime, and result data structures for native Cascade sessions.

use numenomics_cascade::cascade::engine::LogZReliability;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Evaluation regime separating white-box compiler wins from pure black-box Cascade.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CascadeRegime {
    /// Hand-authored native `.num` with full certified pass stack (`optimize = 6`).
    FullNative,
    /// Zero-`stanc` imported `.stan` with full certified pass stack (`optimize = 6`).
    Ported,
    /// Native `.num` with Passes 2–5 disabled (`compile_black_box`), opaque `(logp, grad)`.
    BlackBox,
}

impl CascadeRegime {
    /// Parses CLI regime names (`native`, `full_native`, `ported`, `blackbox`, `black_box`).
    ///
    /// # Errors
    /// Returns an error string on unrecognized regime tags.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "native" | "full_native" | "full-native" | "whitebox" => Ok(Self::FullNative),
            "ported" | "stan_import" | "stan-import" => Ok(Self::Ported),
            "blackbox" | "black_box" | "black-box" | "bb" => Ok(Self::BlackBox),
            other => Err(format!(
                "unknown regime '{other}' (expected native, ported, or blackbox)"
            )),
        }
    }

    /// Canonical machine-readable regime name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullNative => "full_native",
            Self::Ported => "ported",
            Self::BlackBox => "blackbox",
        }
    }

    /// Explicit access-contract label recorded in `apin` diagnostics.
    #[must_use]
    pub const fn access_contract(self) -> &'static str {
        match self {
            Self::FullNative => "whitebox_native",
            Self::Ported => "whitebox_ported",
            Self::BlackBox => "blackbox_native",
        }
    }
}

/// Shared benchmark output schema (exact `stan_bench.rs` compatibility + native provenance).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchOutput {
    /// Engine identifier (`"Cascade_Native"` / `"Cascade_Ported"` / `"Cascade_BlackBox"`).
    pub engine: String,
    /// Root RNG seed.
    pub seed: u64,
    /// Original continuous unconstrained dimension of the full model.
    pub unc_dim: usize,
    /// Constrained output vector dimension (`param_names.len()`).
    pub constrained_dim: usize,
    /// Stan-style 1-based parameter (and emit) names in column order of `draws_constrained`.
    pub param_names: Vec<String>,
    /// Legacy MIR level field kept for `stan_bench.rs` compatibility.
    pub mir_level: Option<String>,
    /// Selected Cascade route/kernel name.
    pub route: String,
    /// Whether inference completed without abstention.
    pub completed: bool,
    /// Inference wall-clock seconds (excluding compile; includes sampling + reconstruction).
    pub wall_time_s: f64,
    /// Total target evaluations reported by the engine counter (never double-counted).
    pub n_evals: u64,
    /// Total production divergences.
    pub n_divergences: u64,
    /// Audited absolute log-evidence `log Z` (only populated when provenance is `Exact` and
    /// requested or obtained analytically in 0-D / 1-D collapsed-core squeeze rejection).
    pub log_z: Option<f64>,
    /// Certified zero-slack lower bound `log Z_lb <= log Z_full` (when obtained via 1D
    /// collapsed-core outward-rounded enclosure under `NormalizationProvenance::Exact`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_z_lb: Option<f64>,
    /// Certified zero-slack upper bound `log Z_full <= log Z_ub` (when obtained via 1D
    /// collapsed-core outward-rounded enclosure under `NormalizationProvenance::Exact`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_z_ub: Option<f64>,
    /// Constrained posterior draws `[C*N][constrained_dim]` in `param_names` order.
    pub draws_constrained: Vec<Vec<f64>>,
    /// Unconstrained posterior draws `[C*N][unc_dim]` in original continuous parameter order.
    pub draws_unconstrained: Vec<Vec<f64>>,
    // ---- Additive native observability fields ----
    /// Evaluation regime (`full_native`, `ported`, `blackbox`).
    pub regime: String,
    /// Compiler optimization level (`6` or `0`).
    pub optimize_level: u8,
    /// Surviving reduced target dimension seen by Cascade.
    pub reduced_dim: usize,
    /// Certified compiler passes that fired (e.g. `"pass4:logquad_block_diag"`).
    pub passes_fired: Vec<String>,
    /// Number of rewrite certificates replayed and verified by `numenomics-cert`.
    pub certificates_verified: usize,
    /// Hex prefix of canonical Level-1 model SHA-256 hash.
    pub model_hash: String,
    /// Evaluation faults mapped to `-inf` by [`ReducedPosteriorTarget`](super::ReducedPosteriorTarget).
    pub n_faults: u64,
    /// Chains returned.
    pub n_chains: usize,
    /// Draws per chain returned.
    pub n_draws: usize,
    /// Parse + compile + certificate replay + data-bind seconds.
    pub compile_s: f64,
    /// Conditional reconstruction + emit evaluation seconds.
    pub reconstruct_s: f64,
    /// Monte Carlo standard error of `log_z` (when estimated via `IntegralEstimate`; `0.0` in 0-D).
    pub log_z_se: Option<f64>,
    /// Typed reliability status of `log_z` gated by `MCSE < 0.3` (issue #317; when `Unreliable`,
    /// `log_z` is withheld as `None` while `log_z_se` remains reported for diagnostics).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_z_reliability: Option<LogZReliability>,
    /// Evaluation counter provenance (`"native_engine_counter"` or `"exact_0d_analytic"`).
    pub evals_source: String,
}

/// Runtime knobs for [`NativeCascadeSession::run`](super::NativeCascadeSession::run).
#[derive(Clone, Debug)]
pub struct NativeRunConfig {
    /// Root RNG seed.
    pub seed: u64,
    /// Hard evaluation cap (`0` = uncapped default schedule, identical policy across regimes).
    pub max_evals: usize,
    /// Optional wall-clock limit in seconds.
    pub max_seconds: Option<f64>,
    /// Number of chains `C`.
    pub n_chains: usize,
    /// Draws per chain `N`.
    pub draws_per_chain: usize,
    /// Warmup budget fraction when `max_evals > 0`.
    pub warmup_frac: f64,
    /// Optional Rayon thread count (`Some(1)` or `Some(0)` forces serial execution).
    pub threads: Option<usize>,
    /// Explicit parallel-chain override (`None` follows `threads`).
    pub parallel_chains: Option<bool>,
    /// Request `OutputContract::IntegralEstimate` for `log_z` (only honored when provenance is `Exact`).
    pub with_evidence: bool,
    /// Optional forced Cascade kernel (for matched-sampler ablations).
    pub force_kernel: Option<numenomics_cascade::cascade::engine::CascadeKernel>,
    /// Optional target effective sample size (`>= 100`, e.g. `Some(400)`).
    pub target_ess: Option<u64>,
    /// Optional full `target_ess` adaptive-horizon & auto-topology configuration.
    pub target_ess_config: Option<numenomics_cascade::TargetEssConfig>,
}

impl Default for NativeRunConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            max_evals: 0,
            max_seconds: None,
            n_chains: 4,
            draws_per_chain: 1000,
            warmup_frac: 0.30,
            threads: None,
            parallel_chains: None,
            with_evidence: false,
            force_kernel: None,
            target_ess: None,
            target_ess_config: None,
        }
    }
}

impl NativeRunConfig {
    /// Resolve the effective [`numenomics_cascade::TargetEssConfig`] when `target_ess` or
    /// `target_ess_config` is set.
    #[must_use]
    pub fn effective_target_ess_config(&self) -> Option<numenomics_cascade::TargetEssConfig> {
        match (&self.target_ess_config, self.target_ess) {
            (Some(cfg), Some(ess)) => {
                let mut merged = cfg.clone();
                merged.target_ess = ess;
                Some(merged)
            }
            (Some(cfg), None) => Some(cfg.clone()),
            (None, Some(ess)) => Some(numenomics_cascade::TargetEssConfig::with_target_ess(ess)),
            (None, None) => None,
        }
    }
}

/// Complete output of [`NativeCascadeSession::run`](super::NativeCascadeSession::run) serving both `num_bench` and `numenomics-worker`.
#[derive(Clone, Debug)]
pub struct NativeRunResult {
    /// Full `BenchOutput` record for `num_bench`.
    pub bench: BenchOutput,
    /// Chain-structured constrained draws `[C][N][constrained_dim]` for `approx_v2.bin`.
    pub chains_constrained: Vec<Vec<Vec<f64>>>,
    /// Optional importance log-weights (length `C*N`) when non-uniform.
    pub log_weights: Option<Vec<f64>>,
    /// Honest abstention flag.
    pub abstained: bool,
    /// Abstention reason when `abstained == true`.
    pub abstain_reason: Option<String>,
    /// Rich diagnostics JSON embedded into `approx_v2.bin` and sidecar `.json`.
    pub worker_diagnostics: Value,
}

/// Flat-buffer output of [`NativeCascadeSession::run_flat`](super::NativeCascadeSession::run_flat) for zero-copy `approx_v2.bin`
/// serialization in `numenomics-worker`, skipping discarded `draws_unconstrained` and
/// duplicated nested `chains_constrained` / `draws_constrained` allocations.
#[derive(Clone, Debug)]
pub struct NativeFlatRunResult {
    /// Number of retained chains `C`.
    pub n_chains: usize,
    /// Retained draws per chain `N`.
    pub draws_per_chain: usize,
    /// Constrained output dimension `D` (`param_names.len()`).
    pub constrained_dim: usize,
    /// Contiguous row-major constrained draws of length `C * N * D`.
    pub flat_draws: Vec<f64>,
    /// Optional importance log-weights (length `C*N`) when non-uniform.
    pub log_weights: Option<Vec<f64>>,
    /// Honest abstention flag.
    pub abstained: bool,
    /// Abstention reason when `abstained == true`.
    pub abstain_reason: Option<String>,
    /// Rich diagnostics JSON embedded into `approx_v2.bin` and sidecar `.json`.
    pub worker_diagnostics: Value,
    /// Wall-clock inference seconds (sampling + reconstruction).
    pub wall_time_s: f64,
    /// Draw reconstruction seconds.
    pub reconstruct_s: f64,
}

/// Single point evaluation returned by [`NativeCascadeSession::probe_unconstrained`](super::NativeCascadeSession::probe_unconstrained).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParityProbeResult {
    /// Unconstrained input coordinates `q`.
    pub q: Vec<f64>,
    /// Reduced log-density `log p(q)` (including Pass 6 Jacobian).
    pub logp: Option<f64>,
    /// Exact gradient `∇_q log p(q)`.
    pub grad: Vec<f64>,
    /// Constrained surviving parameter vector `theta = T(q)`.
    pub theta: Vec<f64>,
    /// Pass 6 log-abs-det Jacobian `log |det JT(q)|`.
    pub log_jac: f64,
    /// Outcome tag (`"finite"`, `"outside_support"`, `"fault"`).
    pub status: String,
    /// Optional fault diagnostic message.
    pub message: Option<String>,
}

/// Output of [`NativeCascadeSession::optimize`](super::NativeCascadeSession::optimize).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeOptimizeResult {
    /// Stan-style constrained parameter and emit names.
    pub param_names: Vec<String>,
    /// Constrained mode values in `param_names` order (including Pass 3/4/5 reconstructions and emits).
    pub mode_constrained: Vec<f64>,
    /// Unconstrained mode values in original continuous parameter order.
    pub mode_unconstrained: Vec<f64>,
    /// Target log-density at the mode.
    pub log_density: f64,
    /// Euclidean gradient norm at the mode.
    pub grad_norm: f64,
    /// Whether L-BFGS converged within `grad_tol`.
    pub converged: bool,
    /// Whether the Pass 6 support bijector Jacobian was included (`true` = MAP, `false` = penalized MLE).
    pub jacobian: bool,
    /// Optimizer iterations taken.
    pub iterations: usize,
    /// Target evaluations used.
    pub n_evals: usize,
    /// Wall-clock milliseconds.
    pub wall_ms: u64,
}

/// Output of [`NativeCascadeSession::laplace`](super::NativeCascadeSession::laplace).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeLaplaceResult {
    /// Stan-style constrained parameter and emit names.
    pub param_names: Vec<String>,
    /// Constrained mode values in `param_names` order.
    pub mode_constrained: Vec<f64>,
    /// Constrained Laplace draws `[n_draws][constrained_dim]` (including Pass 3/4/5 reconstructions and emits).
    pub draws_constrained: Vec<Vec<f64>>,
    /// Unconstrained Laplace draws `[n_draws][unc_dim]`.
    pub draws_unconstrained: Vec<Vec<f64>>,
    /// Target log-density at the MAP mode.
    pub log_density_mode: f64,
    /// Euclidean gradient norm at the MAP mode.
    pub grad_norm: f64,
    /// Whether MAP optimization converged.
    pub converged: bool,
    /// Log-determinant `ln det(Σ)` of the Gaussian covariance.
    pub log_det_cov: f64,
    /// Laplace marginal log-evidence estimate (`Some` only when normalization provenance is
    /// `Exact`, optimization converged, and `-H(q*)` is unregularized strictly SPD).
    pub laplace_log_z: Option<f64>,
    /// Hessian method (`"exact_hvp"`, `"central_fd"`, or `"exact_0d"`).
    pub hessian_method: String,
    /// Whether spectral regularization was required on `-H(q*)`.
    pub hessian_regularized: bool,
    /// Target evaluations used.
    pub n_evals: usize,
    /// Wall-clock milliseconds.
    pub wall_ms: u64,
}

/// Output of [`NativeCascadeSession::pathfinder`](super::NativeCascadeSession::pathfinder).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativePathfinderResult {
    /// Stan-style constrained parameter and emit names.
    pub param_names: Vec<String>,
    /// Constrained PSIS-resampled draws `[n_draws][constrained_dim]` (including Pass 3/4/5 reconstructions and emits).
    pub draws_constrained: Vec<Vec<f64>>,
    /// Unconstrained PSIS-resampled draws `[n_draws][unc_dim]`.
    pub draws_unconstrained: Vec<Vec<f64>>,
    /// PSIS Pareto `k_hat` diagnostic.
    pub pareto_k: f64,
    /// Best single-path ELBO.
    pub elbo: f64,
    /// Number of Pathfinder paths that succeeded.
    pub n_paths_succeeded: usize,
    /// Target evaluations used.
    pub n_evals: usize,
    /// Wall-clock milliseconds.
    pub wall_ms: u64,
}
