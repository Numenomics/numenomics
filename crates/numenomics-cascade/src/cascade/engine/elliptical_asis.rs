//! Production `v0.10.0` **`ESS + ASIS`** sampler for uncollapsed
//! latent-Gaussian GP / GMRF models (`f | φ ~ N(μ(φ), K(φ))` or `mv_normal_chol(μ(φ), L(φ))`,
//! `y | f, φ ~ L(y | f, φ)`).
//!
//! Implements the production **`ESS + ASIS`** algorithm on CPU:
//! 1. **Standard adaptive `while_loop` Elliptical Slice Sampling (ESS)** on `f | φ, y`
//!    (zero Cholesky factorizations, zero gradients, bounded to [`ESS_MAX_SHRINK_ITERS`]
//!    contractions with fail-closed fallback).
//! 2. **ASIS centered / non-centered hyperparameter interweaving** (`φ | f, y` composed with
//!    `φ | ε, y` where `ε = L(φ)⁻¹ (f - μ(φ))`).
//! 3. **Warmup-only Vihola (2012) Robust Adaptive Metropolis (RAM)** on low-dimensional
//!    hyperparameters `φ` (`1 <= d_phi <= 8`), strictly frozen into immutable
//!    [`FrozenRamProposal`] factors before production draws begin.
//! 4. **Fail-closed warmup-only sharpness gate** (`mean_f_lik_evals <= 7.5`), strictly
//!    decided and frozen during warmup (`decided_in_warmup == true`); sharp/strong-data
//!    posteriors fail closed cleanly to standard Cascade routing (e.g. `AdaptiveWalnuts`).
//!
//! ### Formal Lean 4 Provenance (`Numenomics/pudding@8c71b251326b3822e9315233c6a683b9f505a550`)
//! - **`NumenomicsPPL/V010EllipticalAsis.lean` (`pudding#189`)**:
//!   - `shiftedEllipseRot_preserves_gaussJoint`: exact invariance of `N(μ, L Lᵀ) ⊗ N(0, L Lᵀ)`
//!     under `μ`-shifted elliptical rotations.
//!   - `essShrink` / `essShrink_shift_equivariance` / `essShrinkSeq_shift_equivariance`
//!     (`essShrink` / `essShrinkSeq` bracket equivariance): exact reverse-angle bracket-coupling
//!     equivariance of Murray–Adams–MacKay (2010) elliptical slice shrinkage.
//!   - `asisInterweaveKernel_invariant` / `asisInterweaveKernel_soundRewrite`
//!     (`asisInterweaveKernel` invariance): exact invariance of `K_C ∘ₖ (T_* K_NC)` and `iterKernel`.
//! - **`NumenomicsPPL/V010OmelyanSymplectic.lean` (`pudding#195`)**:
//!   - `sharpnessGateThreshold` (`15 / 2 = 7.5`), `warmupSelectedKernel_invariant`,
//!     `warmupSelectedKernel_iter_invariant`, and `essAsisSharpnessGate_invariant`: exact
//!     stationarity preservation under a warmup-only frozen `mean_f_lik_evals <= 7.5` route
//!     decision.
//!   - `stateDependentKernelSwitch_breaks_invariance`: explicit 2-state counterexample proving
//!     that adaptive post-warmup route switching violates stationarity.

#![allow(clippy::cast_precision_loss)]

use core::cell::RefCell;
use core::f64::consts::PI;
use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::{BTreeSet, HashMap};

use numenomics_core::plan::OutputRequest;
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_core::special::{HALF_LN_2PI, lgamma};
use numenomics_core::{simd, vmath};
use numenomics_ir::linalg::cholesky_f64;
use numenomics_ir::{
    CompiledDensity, DensityScratch, EssAsisGpSpec, EssAsisKernelSpec, EssAsisLikelihoodSpec,
    TapeScratch,
};

use crate::cascade::plan::Deadline;
use crate::par::par_map;
use crate::target::Target;

/// Default warmup-only sharpness gate threshold on mean ESS bracket likelihood evaluations
/// per `f | φ` transition (`15 / 2 = 7.5`, matching `V010OmelyanSymplectic.sharpnessGateThreshold`).
pub const ESS_ASIS_SHARPNESS_THRESHOLD: f64 = 7.5;

/// Exact rational-scaled sharpness gate threshold (`7500 / 1000 = 7.5`, matching
/// `NumenomicsPlan.DiffRef.essAsisSharpnessThresholdX1000`).
pub const ESS_ASIS_SHARPNESS_THRESHOLD_X1000: u64 = 7500;

/// Production warmup-only sharpness gate predicate deciding whether `ESS + ASIS` is admitted
/// (`true`) or fails closed to `AdaptiveWalnuts` (`false`).
///
/// Called directly by [`run_ess_asis`] and by the offline Lean↔Rust differential checker
/// (`check-sampler-gates`, `NumenomicsPlan.DiffRef.selectEssAsisOrWalnuts`).
#[inline]
#[must_use]
pub fn ess_asis_sharpness_gate_admits(
    decided_in_warmup: bool,
    eligible_gaussian_prior: bool,
    mean_f_lik_evals: f64,
    threshold: f64,
    asis_enabled: bool,
) -> bool {
    decided_in_warmup
        && eligible_gaussian_prior
        && asis_enabled
        && mean_f_lik_evals.is_finite()
        && threshold.is_finite()
        && mean_f_lik_evals <= threshold
}

/// Integer-scaled (`x1000`) production warmup-only sharpness gate matching
/// `NumenomicsPlan.DiffRef.selectEssAsisOrWalnuts` (`<= 7500` == `7.5`).
#[inline]
#[must_use]
pub const fn check_ess_asis_sharpness_gate_x1000(
    decided_in_warmup: bool,
    eligible_gaussian_prior: bool,
    mean_f_lik_evals_x1000: u64,
    asis_enabled: bool,
) -> bool {
    decided_in_warmup
        && eligible_gaussian_prior
        && asis_enabled
        && mean_f_lik_evals_x1000 <= ESS_ASIS_SHARPNESS_THRESHOLD_X1000
}

/// Hard upper bound on ESS bracket shrinkage iterations per `f | φ` transition.
///
/// Prevents infinite loops on degenerate or flat-zero likelihoods; exceeding this bound
/// fails closed cleanly with [`EssAsisError::BracketExhausted`].
pub const ESS_MAX_SHRINK_ITERS: usize = 128;

/// Minimum latent Gaussian field dimension `dim_f` admitted by structural detection.
pub const ESS_ASIS_MIN_LATENT_DIM: usize = 4;

/// Maximum latent Gaussian field dimension `dim_f` admitted by dense `O(N^3)` Cholesky `ESS + ASIS`.
pub const ESS_ASIS_MAX_LATENT_DIM: usize = 512;

/// Maximum hyperparameter dimension `dim_phi` admitted by small-dimensional Vihola RAM.
pub const ESS_ASIS_MAX_PHI_DIM: usize = 8;

/// Minimum healthy Vihola RAM acceptance rate (`max(acc_c, acc_nc)`) during warmup.
pub const ESS_ASIS_MIN_WARMUP_RAM_ACCEPT: f64 = 0.02;

/// Number of `inner.log_density` calls spent by [`EssAsisSpecModel::certify_against_inner`]
/// (4 small + 2 medium `~2.0` + 2 wide `~8.0` multi-scale probes).
pub const ESS_ASIS_CERT_PROBE_EVALS: u64 = 8;

/// Number of evenly-spread draws per chain audited alongside per-coordinate min/max extrema
/// in [`EssAsisSpecModel::audit_chains_against_inner`].
pub const ESS_ASIS_POST_AUDIT_SPREAD_PER_CHAIN: usize = 8;

/// Upper bound on post-sampling oracle audit evaluations per chain: at most
/// `min(n_draws, 2 * total_dim + ESS_ASIS_POST_AUDIT_SPREAD_PER_CHAIN)` (covering both
/// `argmin` and `argmax` of every coordinate in `phi_coords` and `latent_coords` plus 8
/// evenly-spread draws).
#[must_use]
pub const fn ess_asis_max_audit_evals_per_chain(total_dim: usize, n_draws: usize) -> usize {
    let cap = 2usize
        .saturating_mul(total_dim)
        .saturating_add(ESS_ASIS_POST_AUDIT_SPREAD_PER_CHAIN);
    if n_draws < cap { n_draws } else { cap }
}

/// Strict relative tolerance for runtime joint-density certification against the outer `Target`.
const CERT_REL_TOL: f64 = 1e-9;

/// Returns `true` iff `EssAsis` directly satisfies `req` without external evidence estimation.
///
/// `EssAsis` produces unweighted posterior Markov chain draws (`OutputRequest::PosteriorDraws`)
/// and NEVER claims direct closed-form marginal evidence (`OutputRequest::AbsoluteEvidence`).
#[must_use]
pub const fn supports_output_request(req: OutputRequest) -> bool {
    matches!(req, OutputRequest::PosteriorDraws)
}

/// Fail-closed reason why `ESS + ASIS` was declined (either statically at structural
/// detection, at runtime certification, or at the warmup-only sharpness gate).
#[derive(Clone, Debug, PartialEq)]
pub enum EssAsisDeclineReason {
    /// Gaussian GP collapse (`gp_collapse.rs` / `GaussianMarginal`) already marginalized `f`
    /// or owns the conjugate Gaussian GP block.
    AlreadyCollapsedByGpCollapse,
    /// `ModelGraph` carries no uncollapsed latent Gaussian GP / GMRF block.
    NoUncollapsedLatentGaussianBlock,
    /// Model contains unsupported distribution modifiers (truncation, censoring, missingness,
    /// power scaling).
    UnsupportedModifier,
    /// Spec requires Pass-0 affine peeling, which is disabled or unavailable.
    RequiresAffinePeelUnavailable,
    /// Latent field dimension `dim_f` is strictly below [`ESS_ASIS_MIN_LATENT_DIM`].
    LatentDimTooSmall {
        /// Observed latent dimension.
        dim_f: usize,
        /// Required minimum latent dimension.
        min_dim: usize,
    },
    /// Latent field dimension `dim_f` exceeds [`ESS_ASIS_MAX_LATENT_DIM`].
    LatentDimTooLarge {
        /// Observed latent dimension.
        dim_f: usize,
        /// Maximum supported latent dimension.
        max_dim: usize,
    },
    /// Hyperparameter dimension `dim_phi` is `0` or exceeds [`ESS_ASIS_MAX_PHI_DIM`].
    HyperDimOutOfRange {
        /// Observed hyperparameter dimension.
        dim_phi: usize,
        /// Maximum supported hyperparameter dimension.
        max_dim: usize,
    },
    /// `phi_coords` and `latent_coords` do not form a valid disjoint partition of `0..dim`, or
    /// `phi_prior_graph` failed validation/compilation, or a scalar expression tape has an
    /// out-of-bounds slot index.
    InvalidSpecification(String),
    /// Specification lacks compiler-verified structural provenance required before replacing
    /// the outer target's log-density evaluation.
    UnverifiedProvenance,
    /// Runtime 4-probe offset-independent log-density parity check against `Target` failed.
    CertificationProbeFailed,
    /// Warmup sharpness probe exceeded threshold (`mean_f_lik_evals > threshold` or non-finite).
    WarmupSharpnessGateExceeded {
        /// Observed warmup mean ESS bracket likelihood evaluations per step.
        mean_f_lik_evals: f64,
        /// Configured sharpness gate threshold (`7.5` default).
        threshold: f64,
    },
    /// Warmup Vihola RAM hyperparameter adaptation was unhealthy (degenerate acceptance or
    /// non-finite proposal Cholesky factor).
    WarmupRamUnhealthy {
        /// Centered `φ | f` warmup acceptance rate.
        phi_c_accept_rate: f64,
        /// Non-centered `φ | ε` warmup acceptance rate.
        phi_nc_accept_rate: f64,
    },
    /// Bounded ESS bracket shrinkage hit [`ESS_MAX_SHRINK_ITERS`] without accepting.
    EssBracketExhausted,
    /// Non-finite log-density, non-SPD initial covariance, or numerical failure during sampling.
    NumericalFailure(String),
    /// Evaluation budget or wall-clock deadline expired before completion.
    BudgetOrDeadlineExhausted,
}

impl fmt::Display for EssAsisDeclineReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyCollapsedByGpCollapse => {
                write!(f, "GP block already handled by Gaussian GP collapse")
            }
            Self::NoUncollapsedLatentGaussianBlock => {
                write!(f, "no uncollapsed latent-Gaussian GP/GMRF block detected")
            }
            Self::UnsupportedModifier => {
                write!(f, "model contains unsupported distribution modifiers")
            }
            Self::RequiresAffinePeelUnavailable => {
                write!(f, "spec requires affine peel which is disabled/unavailable")
            }
            Self::LatentDimTooSmall { dim_f, min_dim } => {
                write!(f, "latent dim_f={dim_f} < min_dim={min_dim}")
            }
            Self::LatentDimTooLarge { dim_f, max_dim } => {
                write!(f, "latent dim_f={dim_f} > max_dim={max_dim}")
            }
            Self::HyperDimOutOfRange { dim_phi, max_dim } => {
                write!(f, "hyperparameter dim_phi={dim_phi} outside 1..={max_dim}")
            }
            Self::InvalidSpecification(msg) => write!(f, "invalid ESS+ASIS spec: {msg}"),
            Self::UnverifiedProvenance => write!(
                f,
                "ESS+ASIS spec lacks compiler-verified structural provenance for density replacement"
            ),
            Self::CertificationProbeFailed => {
                write!(f, "4-probe runtime log-density certification failed")
            }
            Self::WarmupSharpnessGateExceeded {
                mean_f_lik_evals,
                threshold,
            } => write!(
                f,
                "warmup sharpness probe mean_f_lik_evals={mean_f_lik_evals:.3} > threshold={threshold:.3}"
            ),
            Self::WarmupRamUnhealthy {
                phi_c_accept_rate,
                phi_nc_accept_rate,
            } => write!(
                f,
                "warmup Vihola RAM unhealthy (acc_c={phi_c_accept_rate:.3}, acc_nc={phi_nc_accept_rate:.3})"
            ),
            Self::EssBracketExhausted => write!(
                f,
                "ESS bracket shrinkage exceeded {ESS_MAX_SHRINK_ITERS} contractions"
            ),
            Self::NumericalFailure(msg) => write!(f, "numerical failure: {msg}"),
            Self::BudgetOrDeadlineExhausted => write!(f, "budget or wall-clock deadline exhausted"),
        }
    }
}

/// Low-level error returned by an individual ESS + ASIS chain transition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EssAsisError {
    /// Model dimensions or initial point failed basic validity checks.
    InvalidModel(&'static str),
    /// Bounded ESS bracket contraction cap ([`ESS_MAX_SHRINK_ITERS`]) was exceeded.
    BracketExhausted,
    /// Non-finite state or log-density encountered.
    NonFiniteState,
    /// Shared evaluation allowance (`max_evals`) exhausted before completion.
    BudgetExhausted,
    /// Wall-clock deadline expired.
    DeadlineExpired,
}

/// Configuration for production `ESS + ASIS` sampling.
#[derive(Clone, Copy, Debug)]
pub struct EssAsisConfig {
    /// Number of independent MCMC chains.
    pub n_chains: usize,
    /// Number of warmup sweeps per chain (RAM adaptation & sharpness probe strictly inside
    /// warmup; 100% frozen before production draws begin).
    pub n_warmup: usize,
    /// Number of production draws retained per chain.
    pub n_draws: usize,
    /// Number of interleaved `(f | φ) -> (φ | f) -> (φ | ε)` sub-sweeps per draw
    /// (`iterKernel` in `pudding#189::asisInterweaveKernel_invariant`).
    pub n_sub_sweeps: usize,
    /// Number of standard ESS `f | φ` applications per sub-sweep.
    pub n_f_steps: usize,
    /// Number of inner Vihola RAM-MH steps on centered `φ | f` per sub-sweep.
    pub n_phi_centered_steps: usize,
    /// Number of inner Vihola RAM-MH steps on non-centered `φ | ε` per sub-sweep.
    pub n_phi_noncentered_steps: usize,
    /// Maximum warmup `mean_f_lik_evals` admitted by the sharpness gate (default `7.5`).
    pub sharpness_threshold: f64,
    /// Maximum ESS bracket shrinkage contractions per `f | φ` step (clamped to `1..=ESS_MAX_SHRINK_ITERS`).
    pub max_shrink_iters: usize,
    /// Deterministic root seed for `Philox-4x32-10`.
    pub seed: u64,
    /// Run chains in parallel on Rayon when `true` (`n_chains > 1`).
    pub parallel_chains: bool,
    /// Optional hard cap on total forward evaluations (Cholesky + likelihood, summed across
    /// all chains across warmup and production, including failed bracket contractions).
    /// `None` means uncapped.
    pub max_evals: Option<u64>,
    /// Optional wall-clock deadline checked cleanly between sweeps.
    pub deadline: Option<Deadline>,
}

impl Default for EssAsisConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 600,
            n_draws: 1000,
            n_sub_sweeps: 1,
            n_f_steps: 16,
            n_phi_centered_steps: 2,
            n_phi_noncentered_steps: 2,
            sharpness_threshold: ESS_ASIS_SHARPNESS_THRESHOLD,
            max_shrink_iters: ESS_MAX_SHRINK_ITERS,
            seed: 0,
            parallel_chains: true,
            max_evals: None,
            deadline: None,
        }
    }
}

/// Generic Gaussian-prior latent field model:
/// `f | φ ~ N(μ(φ), L(φ) L(φ)ᵀ)`, `y | f, φ ~ L(y | f, φ)`.
pub trait GaussianPriorLatentModel: Sync {
    /// Dimension of unconstrained hyperparameters `φ` (`1 <= phi_dim <= 8`).
    fn phi_dim(&self) -> usize;
    /// Dimension of latent Gaussian field `f` (`latent_dim >= 4`).
    fn latent_dim(&self) -> usize;
    /// Initial unconstrained hyperparameter center (e.g., prior mean or zeros).
    fn initial_phi(&self, out: &mut [f64]);
    /// Unconstrained prior log-density `log p(φ)` (including bijector log-Jacobians).
    fn log_prior_phi(&self, phi: &[f64]) -> f64;
    /// Fill prior mean `μ(φ)` into `out` (length `N`).
    fn prior_mean(&self, phi: &[f64], out: &mut [f64]);
    /// Fill row-major `N × N` symmetric prior covariance `K(φ)` into `out`.
    /// Returns `false` if `φ` is out of numerical domain.
    fn prior_cov(&self, phi: &[f64], out: &mut [f64]) -> bool;
    /// Fill row-major `N × N` lower-triangular Cholesky factor `L(φ)` (`K(φ) = L(φ) L(φ)ᵀ`)
    /// into `out`.
    ///
    /// Default implementation calls [`Self::prior_cov`] and factors in-place with
    /// [`cholesky_f64`]. `mv_normal_chol` models override this directly without an `O(N^3)`
    /// Cholesky factorization.
    fn prior_chol(&self, phi: &[f64], out: &mut [f64]) -> bool {
        let n = self.latent_dim();
        if !self.prior_cov(phi, out) {
            return false;
        }
        cholesky_f64(out, n).is_ok()
    }
    /// Evaluate log-likelihood `log L(y | f, φ)` (`O(N)`, zero Cholesky).
    fn log_likelihood(&self, phi: &[f64], f: &[f64]) -> f64;
    /// Whether `log_likelihood` depends directly on `φ` (when `false`, centered `φ | f` skips
    /// likelihood recomputation).
    fn likelihood_depends_on_phi(&self) -> bool {
        true
    }
    /// Map unconstrained `(φ, f)` to the reported parameter vector of length `phi_dim + latent_dim`.
    fn to_reported_params(&self, phi: &[f64], f: &[f64], out: &mut [f64]);
}

/// Summary of the warmup-only sharpness gate & RAM health probe
/// (`V010OmelyanSymplectic.essAsisSharpnessGate_invariant`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarmupSharpnessProbe {
    /// Always `true`: the route decision is finalized strictly inside warmup before any
    /// production draw is taken.
    pub decided_in_warmup: bool,
    /// Mean ESS bracket likelihood evaluations per `f | φ` step measured during the warmup
    /// equilibrium window.
    pub warmup_mean_f_lik_evals: f64,
    /// Sharpness threshold applied (`7.5` default).
    pub threshold: f64,
    /// Centered `φ | f` Vihola RAM acceptance rate during warmup.
    pub warmup_phi_c_accept_rate: f64,
    /// Non-centered `φ | ε` Vihola RAM acceptance rate during warmup.
    pub warmup_phi_nc_accept_rate: f64,
    /// `true` iff the sharpness probe and RAM health checks passed and `EssAsis` was frozen
    /// for 100% of production draws.
    pub passed: bool,
}

/// Telemetry & draws returned when `ESS + ASIS` passes the warmup-only sharpness gate.
#[derive(Clone, Debug)]
pub struct EssAsisOutput {
    /// Retained production draws of shape `[n_chains][n_draws][D]` in reported parameter space.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Warmup sweeps executed per chain.
    pub warmup_draws_per_chain: usize,
    /// Warmup-only sharpness probe & frozen route decision summary.
    pub warmup_probe: WarmupSharpnessProbe,
    /// Total `N × N` prior Cholesky/factor evaluations during warmup (summed across chains).
    pub warmup_cholesky_evals: u64,
    /// Total `O(N)` likelihood evaluations during warmup (summed across chains).
    pub warmup_lik_evals: u64,
    /// Total `N × N` prior Cholesky/factor evaluations (warmup + production, all chains).
    pub n_cholesky_evals: u64,
    /// Total `O(N)` likelihood evaluations (warmup + production, all chains).
    pub n_lik_evals: u64,
    /// Total forward evaluations (`n_cholesky_evals + n_lik_evals`).
    pub n_forward_evals: u64,
    /// Total gradient evaluations (always `0` for gradient-free `ESS + ASIS`).
    pub n_grad_evals: u64,
    /// Mean number of likelihood evals per `f | φ` ESS step during production sampling.
    pub prod_mean_f_lik_evals: f64,
    /// Mean centered `φ | f` MH acceptance rate during production sampling.
    pub phi_c_accept_rate: f64,
    /// Mean non-centered `φ | ε` MH acceptance rate during production sampling.
    pub phi_nc_accept_rate: f64,
    /// Immutable snapshot of each chain's frozen centered RAM proposal factor `S_c` (`d_phi × d_phi`)
    /// at the end of warmup (used identically across 100% of production draws).
    pub frozen_ram_c_s_chol: Vec<Vec<f64>>,
    /// Immutable snapshot of each chain's frozen non-centered RAM proposal factor `S_nc` (`d_phi × d_phi`)
    /// at the end of warmup (used identically across 100% of production draws).
    pub frozen_ram_nc_s_chol: Vec<Vec<f64>>,
}

impl EssAsisOutput {
    /// `ESS + ASIS` is a pure MCMC kernel and NEVER claims a closed-form marginal log-evidence.
    #[must_use]
    pub const fn exact_log_z(&self) -> Option<f64> {
        None
    }
}

/// Outcome of [`run_ess_asis`]:
/// - [`Self::Sampled`]: warmup sharpness gate passed and all frozen production draws completed.
/// - [`Self::DeclinedInWarmup`]: declined before freezing the production route (safe for
///   Cascade to fall back to standard routing with zero post-warmup selection bias).
/// - [`Self::ProductionFailed`]: warmup passed and the `EssAsis` route was frozen, but a
///   production chain subsequently failed (`EssBracketExhausted`, `NonFiniteState`, or
///   `BudgetOrDeadlineExhausted`); callers MUST abstain rather than silently re-routing.
#[derive(Clone, Debug)]
pub enum EssAsisRunOutcome {
    /// Warmup sharpness gate passed and production draws completed cleanly.
    Sampled(EssAsisOutput),
    /// Declined strictly before or during warmup (prior to freezing the production route).
    DeclinedInWarmup {
        /// Exact fail-closed reason.
        reason: EssAsisDeclineReason,
        /// Warmup probe summary (`decided_in_warmup == true`, `passed == false`).
        warmup_probe: WarmupSharpnessProbe,
        /// Forward evaluations spent before declining.
        warmup_evals: u64,
        /// Warmup sweeps attempted per chain.
        warmup_draws_per_chain: usize,
    },
    /// Warmup passed and the `EssAsis` route was frozen, but production sampling aborted.
    ///
    /// Callers MUST NOT discard production chains and re-route to another sampler (which
    /// would introduce trajectory-conditioned selection bias).
    ProductionFailed {
        /// Exact production failure reason.
        reason: EssAsisDeclineReason,
        /// Warmup probe summary (`decided_in_warmup == true`, `passed == true`).
        warmup_probe: WarmupSharpnessProbe,
        /// Forward evaluations spent during warmup (summed across chains).
        warmup_evals: u64,
        /// Forward evaluations spent during production before aborting (summed across chains).
        prod_evals: u64,
        /// Warmup sweeps completed per chain.
        warmup_draws_per_chain: usize,
    },
}

/// Shared lock-free atomic hard evaluation allowance across all chains (warmup + production).
struct EvalAllowance {
    used: AtomicU64,
    cap: u64,
}

impl EvalAllowance {
    const fn new(max_evals: Option<u64>) -> Self {
        Self {
            used: AtomicU64::new(0),
            cap: match max_evals {
                Some(c) => c,
                None => u64::MAX,
            },
        }
    }

    #[inline]
    fn try_charge(&self, n: u64) -> bool {
        if self.cap == u64::MAX {
            self.used.fetch_add(n, Ordering::Relaxed);
            return true;
        }
        let mut cur = self.used.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(n) else {
                return false;
            };
            if next > self.cap {
                return false;
            }
            match self
                .used
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    fn is_exhausted(&self) -> bool {
        self.cap != u64::MAX && self.used.load(Ordering::Acquire) >= self.cap
    }
}

/// Triangular matrix-vector product `out = L * x` where `L` is row-major `n × n` lower triangular.
#[inline]
pub fn trmv_lower(l: &[f64], n: usize, x: &[f64], out: &mut [f64]) {
    for i in 0..n {
        let row = &l[(i * n)..=(i * n + i)];
        out[i] = simd::dot(row, &x[..=i]);
    }
}

/// In-place lower triangular solve `L * x = b` (`b` is overwritten with `x`).
/// Returns `false` if any diagonal entry of `L` is non-positive or non-finite.
#[inline]
pub fn trsv_lower_in_place(l: &[f64], n: usize, b: &mut [f64]) -> bool {
    for i in 0..n {
        let diag = l[i * n + i];
        if !(diag > 0.0 && diag.is_finite()) {
            return false;
        }
        let row = &l[i * n..i * n + i];
        let s = b[i] - simd::dot(row, &b[..i]);
        b[i] = s / diag;
    }
    true
}

/// Log-density `log N(f | mu, L L^T)` given lower Cholesky factor `L`, overwriting `work` with
/// `L^{-1}(f - mu)`. Returns `-inf` on non-positive/non-finite diagonal.
#[inline]
fn mvn_logpdf_from_chol(f: &[f64], mu: &[f64], l: &[f64], n: usize, work: &mut [f64]) -> f64 {
    for i in 0..n {
        work[i] = f[i] - mu[i];
    }
    if !trsv_lower_in_place(l, n, work) {
        return f64::NEG_INFINITY;
    }
    let mut quad = 0.0;
    let mut log_det_l = 0.0;
    for i in 0..n {
        quad += work[i] * work[i];
        log_det_l += l[i * n + i].ln();
    }
    let lp = -0.5 * quad - log_det_l - (n as f64) * HALF_LN_2PI;
    if lp.is_finite() {
        lp
    } else {
        f64::NEG_INFINITY
    }
}

/// Immutable post-warmup Vihola RAM proposal Cholesky factor `S`.
///
/// Has NO mutation methods by construction — enforcing the `V010OmelyanSymplectic` /
/// `V010EllipticalAsis` stationarity invariant (frozen time-homogeneous production kernel)
/// at compile time.
#[derive(Clone, Debug, PartialEq)]
struct FrozenRamProposal {
    d: usize,
    s_chol: Vec<f64>,
}

impl FrozenRamProposal {
    #[inline]
    fn propose(&self, phi: &[f64], u: &[f64], phi_prop: &mut [f64]) {
        let d = self.d;
        for i in 0..d {
            let mut sum = 0.0;
            for j in 0..=i {
                sum += self.s_chol[i * d + j] * u[j];
            }
            phi_prop[i] = phi[i] + sum;
        }
    }

    #[inline]
    fn is_valid(&self) -> bool {
        if self.d == 0 || self.s_chol.len() != self.d * self.d {
            return false;
        }
        if !self.s_chol.iter().all(|v| v.is_finite()) {
            return false;
        }
        (0..self.d).all(|i| {
            let diag = self.s_chol[i * self.d + i];
            diag.is_finite() && diag > 0.0
        })
    }

    #[inline]
    fn s_chol(&self) -> &[f64] {
        &self.s_chol
    }
}

/// Small-dimensional (`1 <= d <= 8`) Vihola (2012) Robust Adaptive Metropolis (RAM) proposal
/// adapter used **strictly during warmup** and consumed into an immutable [`FrozenRamProposal`]
/// before production draws begin.
#[derive(Clone, Debug)]
struct WarmupRamAdapter {
    d: usize,
    s_chol: Vec<f64>,
    target_accept: f64,
    gamma: f64,
    adapt_steps: u64,
}

impl WarmupRamAdapter {
    fn new(d: usize, init_scale: f64) -> Self {
        let mut s_chol = vec![0.0; d * d];
        for i in 0..d {
            s_chol[i * d + i] = init_scale;
        }
        let target_accept = if d <= 2 { 0.30 } else { 0.25 };
        Self {
            d,
            s_chol,
            target_accept,
            gamma: 0.65,
            adapt_steps: 0,
        }
    }

    fn reset_step_clock(&mut self) {
        self.adapt_steps = 0;
    }

    #[inline]
    fn propose(&self, phi: &[f64], u: &[f64], phi_prop: &mut [f64]) {
        let d = self.d;
        for i in 0..d {
            let mut sum = 0.0;
            for j in 0..=i {
                sum += self.s_chol[i * d + j] * u[j];
            }
            phi_prop[i] = phi[i] + sum;
        }
    }

    /// Vihola (2012) rank-1 Cholesky update:
    /// `S Sᵀ ← S (I + η (α - α_*) u uᵀ / ‖u‖²) Sᵀ`.
    fn update(&mut self, u: &[f64], accept_prob: f64) {
        self.adapt_steps += 1;
        let norm2: f64 = u.iter().map(|&x| x * x).sum();
        if !(norm2 > 1e-24 && accept_prob.is_finite()) {
            return;
        }
        let d = self.d;
        let eta = ((d as f64) * (self.adapt_steps as f64).powf(-self.gamma)).min(0.5);
        let coeff = (eta * (accept_prob - self.target_accept)).clamp(-0.85, 2.0);
        let mut su = vec![0.0; d];
        for i in 0..d {
            let mut s = 0.0;
            for j in 0..=i {
                s += self.s_chol[i * d + j] * u[j];
            }
            su[i] = s;
        }
        let mut m = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..=i {
                let mut ss = 0.0;
                for k in 0..=j {
                    ss += self.s_chol[i * d + k] * self.s_chol[j * d + k];
                }
                let val = ss + (coeff / norm2) * su[i] * su[j];
                m[i * d + j] = val;
                m[j * d + i] = val;
            }
        }
        for i in 0..d {
            m[i * d + i] = m[i * d + i].clamp(1e-8, 25.0);
        }
        if cholesky_f64(&mut m, d).is_ok()
            && (0..d).all(|i| {
                let diag = m[i * d + i];
                diag.is_finite() && (1e-4..=5.0).contains(&diag)
            })
        {
            self.s_chol.copy_from_slice(&m);
        }
    }

    /// Consume the warmup adapter into an immutable [`FrozenRamProposal`].
    fn freeze(self) -> FrozenRamProposal {
        FrozenRamProposal {
            d: self.d,
            s_chol: self.s_chol,
        }
    }
}

/// Reusable scratch buffers for a single chain (zero heap allocations inside MCMC loops).
struct ChainWorkspace {
    phi_prop: Vec<f64>,
    u_phi: Vec<f64>,
    mu_prop: Vec<f64>,
    f_prop: Vec<f64>,
    eps: Vec<f64>,
    delta: Vec<f64>,
    eta: Vec<f64>,
    nu: Vec<f64>,
    work_n: Vec<f64>,
    l_prop: Vec<f64>,
}

impl ChainWorkspace {
    fn new(d_phi: usize, n: usize) -> Self {
        Self {
            phi_prop: vec![0.0; d_phi],
            u_phi: vec![0.0; d_phi],
            mu_prop: vec![0.0; n],
            f_prop: vec![0.0; n],
            eps: vec![0.0; n],
            delta: vec![0.0; n],
            eta: vec![0.0; n],
            nu: vec![0.0; n],
            work_n: vec![0.0; n],
            l_prop: vec![0.0; n * n],
        }
    }
}

/// Live Markov chain state handed off from warmup to frozen production sampling.
struct FrozenChainState {
    phi: Vec<f64>,
    mu: Vec<f64>,
    f: Vec<f64>,
    l_cur: Vec<f64>,
    lp_prior_phi: f64,
    ell: f64,
    ram_c: FrozenRamProposal,
    ram_nc: FrozenRamProposal,
    ws: ChainWorkspace,
}

struct ChainWarmupResult {
    state: Result<FrozenChainState, EssAsisError>,
    n_cholesky: u64,
    n_lik: u64,
    probe_f_steps: u64,
    probe_f_lik_evals: u64,
    probe_phi_c_acc: u64,
    probe_phi_c_steps: u64,
    probe_phi_nc_acc: u64,
    probe_phi_nc_steps: u64,
}

struct ChainProdResult {
    draws: Result<Vec<Vec<f64>>, EssAsisError>,
    n_cholesky: u64,
    n_lik: u64,
    f_steps: u64,
    f_lik_prod: u64,
    phi_c_acc: u64,
    phi_c_steps: u64,
    phi_nc_acc: u64,
    phi_nc_steps: u64,
}

/// Single bounded standard Murray–Adams–MacKay (2010) Elliptical Slice Sampling transition
/// (`NumenomicsPPL.essShrink_shift_equivariance`).
///
/// Charges `allowance` BEFORE every likelihood evaluation and increments `n_lik` immediately
/// so ALL bracket contractions (including failed contractions prior to
/// [`EssAsisError::BracketExhausted`] or [`EssAsisError::BudgetExhausted`]) are accounted for.
#[allow(clippy::too_many_arguments)]
#[inline]
fn ess_step_bounded<M: GaussianPriorLatentModel>(
    model: &M,
    phi: &[f64],
    mu: &[f64],
    l_cur: &[f64],
    f: &mut [f64],
    ell: &mut f64,
    ws: &mut ChainWorkspace,
    rng: &mut Substream,
    max_shrink_iters: usize,
    n_lik: &mut u64,
    allowance: &EvalAllowance,
) -> Result<u64, EssAsisError> {
    let n = f.len();
    for i in 0..n {
        ws.delta[i] = f[i] - mu[i];
    }
    rng.fill_normal_f64(&mut ws.eta);
    trmv_lower(l_cur, n, &ws.eta, &mut ws.nu);

    let log_y = *ell + rng.uniform_f64().ln();
    if !log_y.is_finite() {
        return Err(EssAsisError::NonFiniteState);
    }
    let mut theta = 2.0 * PI * rng.uniform_f64_half_open();
    let mut theta_min = theta - 2.0 * PI;
    let mut theta_max = theta;
    let mut lik_evals = 0_u64;

    for _ in 0..max_shrink_iters {
        if !allowance.try_charge(1) {
            return Err(EssAsisError::BudgetExhausted);
        }
        *n_lik += 1;
        lik_evals += 1;
        let (s, c) = theta.sin_cos();
        for i in 0..n {
            ws.f_prop[i] = mu[i] + ws.delta[i] * c + ws.nu[i] * s;
        }
        let ell_prop = model.log_likelihood(phi, &ws.f_prop);
        if ell_prop.is_finite() && ell_prop > log_y {
            f.copy_from_slice(&ws.f_prop);
            *ell = ell_prop;
            return Ok(lik_evals);
        }
        if theta < 0.0 {
            theta_min = theta;
        } else {
            theta_max = theta;
        }
        theta = theta_min + rng.uniform_f64_half_open() * (theta_max - theta_min);
    }

    Err(EssAsisError::BracketExhausted)
}

/// Phase 1: Run warmup sweeps + Vihola RAM adaptation + warmup sharpness probe for one chain.
#[allow(clippy::too_many_lines)]
fn run_chain_warmup<M: GaussianPriorLatentModel>(
    model: &M,
    cfg: &EssAsisConfig,
    chain_id: usize,
    allowance: &EvalAllowance,
) -> ChainWarmupResult {
    let d_phi = model.phi_dim();
    let n = model.latent_dim();
    let dep_lik_phi = model.likelihood_depends_on_phi();
    let max_shrink = cfg.max_shrink_iters.clamp(1, ESS_MAX_SHRINK_ITERS);

    let mut rng = Substream::from_phase_key(
        Philox4x32::derive_phase_key(cfg.seed, PhaseDomain::Pilot),
        u32::try_from(chain_id).unwrap_or(0),
        0,
    );

    let mut phi = vec![0.0; d_phi];
    let mut mu = vec![0.0; n];
    let mut f = vec![0.0; n];
    let mut l_cur = vec![0.0; n * n];
    let mut ws = ChainWorkspace::new(d_phi, n);

    let mut n_cholesky = 0_u64;
    let mut n_lik = 0_u64;
    let mut probe_f_steps = 0_u64;
    let mut probe_f_lik_evals = 0_u64;
    let mut probe_phi_c_acc = 0_u64;
    let mut probe_phi_c_steps = 0_u64;
    let mut probe_phi_nc_acc = 0_u64;
    let mut probe_phi_nc_steps = 0_u64;

    let fail = |err: EssAsisError,
                n_cholesky: u64,
                n_lik: u64,
                probe_f_steps: u64,
                probe_f_lik_evals: u64,
                probe_phi_c_acc: u64,
                probe_phi_c_steps: u64,
                probe_phi_nc_acc: u64,
                probe_phi_nc_steps: u64| {
        ChainWarmupResult {
            state: Err(err),
            n_cholesky,
            n_lik,
            probe_f_steps,
            probe_f_lik_evals,
            probe_phi_c_acc,
            probe_phi_c_steps,
            probe_phi_nc_acc,
            probe_phi_nc_steps,
        }
    };

    // Initialize phi with small deterministic dispersion around `model.initial_phi()`.
    model.initial_phi(&mut phi);
    for p in &mut phi {
        *p += 0.15 * rng.normal_f64();
    }
    let init_ok = if model.log_prior_phi(&phi).is_finite() {
        if !allowance.try_charge(1) {
            return fail(
                EssAsisError::BudgetExhausted,
                n_cholesky,
                n_lik,
                0,
                0,
                0,
                0,
                0,
                0,
            );
        }
        n_cholesky += 1;
        model.prior_chol(&phi, &mut l_cur)
    } else {
        false
    };
    if !init_ok {
        model.initial_phi(&mut phi);
        if !model.log_prior_phi(&phi).is_finite() {
            return fail(
                EssAsisError::InvalidModel("initial_phi produced non-SPD covariance or -inf prior"),
                n_cholesky,
                n_lik,
                0,
                0,
                0,
                0,
                0,
                0,
            );
        }
        if !allowance.try_charge(1) {
            return fail(
                EssAsisError::BudgetExhausted,
                n_cholesky,
                n_lik,
                0,
                0,
                0,
                0,
                0,
                0,
            );
        }
        n_cholesky += 1;
        if !model.prior_chol(&phi, &mut l_cur) {
            return fail(
                EssAsisError::InvalidModel("initial_phi produced non-SPD covariance or -inf prior"),
                n_cholesky,
                n_lik,
                0,
                0,
                0,
                0,
                0,
                0,
            );
        }
    }
    model.prior_mean(&phi, &mut mu);
    rng.fill_normal_f64(&mut ws.eta);
    trmv_lower(&l_cur, n, &ws.eta, &mut ws.nu);
    for i in 0..n {
        f[i] = mu[i] + 0.1 * ws.nu[i];
    }
    let mut lp_prior_phi = model.log_prior_phi(&phi);
    if !allowance.try_charge(1) {
        return fail(
            EssAsisError::BudgetExhausted,
            n_cholesky,
            n_lik,
            0,
            0,
            0,
            0,
            0,
            0,
        );
    }
    n_lik += 1;
    let mut ell = model.log_likelihood(&phi, &f);
    if !lp_prior_phi.is_finite() || !ell.is_finite() || !simd::all_finite(&mu) {
        return fail(
            EssAsisError::NonFiniteState,
            n_cholesky,
            n_lik,
            0,
            0,
            0,
            0,
            0,
            0,
        );
    }

    let mut ram_c = WarmupRamAdapter::new(d_phi, 0.25);
    let mut ram_nc = WarmupRamAdapter::new(d_phi, 0.25);

    let reset_step = cfg.n_warmup / 4;
    let probe_start = cfg.n_warmup / 2;
    let n_sub = cfg.n_sub_sweeps.max(1);

    for sweep in 0..cfg.n_warmup {
        if allowance.is_exhausted() {
            return fail(
                EssAsisError::BudgetExhausted,
                n_cholesky,
                n_lik,
                probe_f_steps,
                probe_f_lik_evals,
                probe_phi_c_acc,
                probe_phi_c_steps,
                probe_phi_nc_acc,
                probe_phi_nc_steps,
            );
        }
        if let Some(dl) = cfg.deadline
            && dl.passed()
        {
            return fail(
                EssAsisError::DeadlineExpired,
                n_cholesky,
                n_lik,
                probe_f_steps,
                probe_f_lik_evals,
                probe_phi_c_acc,
                probe_phi_c_steps,
                probe_phi_nc_acc,
                probe_phi_nc_steps,
            );
        }
        if sweep == reset_step && reset_step > 0 {
            ram_c.reset_step_clock();
            ram_nc.reset_step_clock();
        }
        let in_probe = sweep >= probe_start;

        for _sub in 0..n_sub {
            // 1. Standard adaptive `while_loop` ESS on `f | φ, y`.
            for _ in 0..cfg.n_f_steps {
                match ess_step_bounded(
                    model, &phi, &mu, &l_cur, &mut f, &mut ell, &mut ws, &mut rng, max_shrink,
                    &mut n_lik, allowance,
                ) {
                    Ok(evals) => {
                        if in_probe {
                            probe_f_steps += 1;
                            probe_f_lik_evals += evals;
                        }
                    }
                    Err(err) => {
                        return fail(
                            err,
                            n_cholesky,
                            n_lik,
                            probe_f_steps,
                            probe_f_lik_evals,
                            probe_phi_c_acc,
                            probe_phi_c_steps,
                            probe_phi_nc_acc,
                            probe_phi_nc_steps,
                        );
                    }
                }
            }

            // 2. Centered hyperparameter update: `φ | f, y`.
            let lp_f_given_phi = mvn_logpdf_from_chol(&f, &mu, &l_cur, n, &mut ws.work_n);
            if !lp_f_given_phi.is_finite() {
                return fail(
                    EssAsisError::NonFiniteState,
                    n_cholesky,
                    n_lik,
                    probe_f_steps,
                    probe_f_lik_evals,
                    probe_phi_c_acc,
                    probe_phi_c_steps,
                    probe_phi_nc_acc,
                    probe_phi_nc_steps,
                );
            }
            let mut log_target_c =
                lp_prior_phi + lp_f_given_phi + if dep_lik_phi { ell } else { 0.0 };

            for _ in 0..cfg.n_phi_centered_steps {
                if allowance.is_exhausted() {
                    return fail(
                        EssAsisError::BudgetExhausted,
                        n_cholesky,
                        n_lik,
                        probe_f_steps,
                        probe_f_lik_evals,
                        probe_phi_c_acc,
                        probe_phi_c_steps,
                        probe_phi_nc_acc,
                        probe_phi_nc_steps,
                    );
                }
                rng.fill_normal_f64(&mut ws.u_phi);
                ram_c.propose(&phi, &ws.u_phi, &mut ws.phi_prop);
                let lp_prior_prop = model.log_prior_phi(&ws.phi_prop);
                let mut alpha = 0.0;
                if lp_prior_prop.is_finite() {
                    if !allowance.try_charge(1) {
                        return fail(
                            EssAsisError::BudgetExhausted,
                            n_cholesky,
                            n_lik,
                            probe_f_steps,
                            probe_f_lik_evals,
                            probe_phi_c_acc,
                            probe_phi_c_steps,
                            probe_phi_nc_acc,
                            probe_phi_nc_steps,
                        );
                    }
                    n_cholesky += 1;
                    if model.prior_chol(&ws.phi_prop, &mut ws.l_prop) {
                        model.prior_mean(&ws.phi_prop, &mut ws.mu_prop);
                        let lp_f_prop =
                            mvn_logpdf_from_chol(&f, &ws.mu_prop, &ws.l_prop, n, &mut ws.work_n);
                        let ell_prop = if dep_lik_phi {
                            if !allowance.try_charge(1) {
                                return fail(
                                    EssAsisError::BudgetExhausted,
                                    n_cholesky,
                                    n_lik,
                                    probe_f_steps,
                                    probe_f_lik_evals,
                                    probe_phi_c_acc,
                                    probe_phi_c_steps,
                                    probe_phi_nc_acc,
                                    probe_phi_nc_steps,
                                );
                            }
                            n_lik += 1;
                            model.log_likelihood(&ws.phi_prop, &f)
                        } else {
                            ell
                        };
                        let log_target_prop =
                            lp_prior_prop + lp_f_prop + if dep_lik_phi { ell_prop } else { 0.0 };
                        if log_target_prop.is_finite() {
                            let log_acc = log_target_prop - log_target_c;
                            alpha = if log_acc >= 0.0 { 1.0 } else { log_acc.exp() };
                            if log_acc >= 0.0 || rng.uniform_f64().ln() < log_acc {
                                core::mem::swap(&mut phi, &mut ws.phi_prop);
                                core::mem::swap(&mut l_cur, &mut ws.l_prop);
                                core::mem::swap(&mut mu, &mut ws.mu_prop);
                                lp_prior_phi = lp_prior_prop;
                                ell = ell_prop;
                                log_target_c = log_target_prop;
                                if in_probe {
                                    probe_phi_c_acc += 1;
                                }
                            }
                        }
                    }
                }
                if sweep >= 20 {
                    ram_c.update(&ws.u_phi, alpha);
                }
                if in_probe {
                    probe_phi_c_steps += 1;
                }
            }

            // 3. ASIS non-centered hyperparameter update: `φ | ε, y` (`ε = L_φ⁻¹ (f - μ)`).
            for i in 0..n {
                ws.eps[i] = f[i] - mu[i];
            }
            if !trsv_lower_in_place(&l_cur, n, &mut ws.eps) {
                return fail(
                    EssAsisError::NonFiniteState,
                    n_cholesky,
                    n_lik,
                    probe_f_steps,
                    probe_f_lik_evals,
                    probe_phi_c_acc,
                    probe_phi_c_steps,
                    probe_phi_nc_acc,
                    probe_phi_nc_steps,
                );
            }
            let mut log_target_nc = lp_prior_phi + ell;

            for _ in 0..cfg.n_phi_noncentered_steps {
                if allowance.is_exhausted() {
                    return fail(
                        EssAsisError::BudgetExhausted,
                        n_cholesky,
                        n_lik,
                        probe_f_steps,
                        probe_f_lik_evals,
                        probe_phi_c_acc,
                        probe_phi_c_steps,
                        probe_phi_nc_acc,
                        probe_phi_nc_steps,
                    );
                }
                rng.fill_normal_f64(&mut ws.u_phi);
                ram_nc.propose(&phi, &ws.u_phi, &mut ws.phi_prop);
                let lp_prior_prop = model.log_prior_phi(&ws.phi_prop);
                let mut alpha = 0.0;
                if lp_prior_prop.is_finite() {
                    if !allowance.try_charge(1) {
                        return fail(
                            EssAsisError::BudgetExhausted,
                            n_cholesky,
                            n_lik,
                            probe_f_steps,
                            probe_f_lik_evals,
                            probe_phi_c_acc,
                            probe_phi_c_steps,
                            probe_phi_nc_acc,
                            probe_phi_nc_steps,
                        );
                    }
                    n_cholesky += 1;
                    if model.prior_chol(&ws.phi_prop, &mut ws.l_prop) {
                        model.prior_mean(&ws.phi_prop, &mut ws.mu_prop);
                        trmv_lower(&ws.l_prop, n, &ws.eps, &mut ws.f_prop);
                        for i in 0..n {
                            ws.f_prop[i] += ws.mu_prop[i];
                        }
                        if !allowance.try_charge(1) {
                            return fail(
                                EssAsisError::BudgetExhausted,
                                n_cholesky,
                                n_lik,
                                probe_f_steps,
                                probe_f_lik_evals,
                                probe_phi_c_acc,
                                probe_phi_c_steps,
                                probe_phi_nc_acc,
                                probe_phi_nc_steps,
                            );
                        }
                        n_lik += 1;
                        let ell_prop = model.log_likelihood(&ws.phi_prop, &ws.f_prop);
                        let log_target_prop = lp_prior_prop + ell_prop;
                        if log_target_prop.is_finite() {
                            let log_acc = log_target_prop - log_target_nc;
                            alpha = if log_acc >= 0.0 { 1.0 } else { log_acc.exp() };
                            if log_acc >= 0.0 || rng.uniform_f64().ln() < log_acc {
                                core::mem::swap(&mut phi, &mut ws.phi_prop);
                                core::mem::swap(&mut l_cur, &mut ws.l_prop);
                                core::mem::swap(&mut mu, &mut ws.mu_prop);
                                core::mem::swap(&mut f, &mut ws.f_prop);
                                lp_prior_phi = lp_prior_prop;
                                ell = ell_prop;
                                log_target_nc = log_target_prop;
                                if in_probe {
                                    probe_phi_nc_acc += 1;
                                }
                            }
                        }
                    }
                }
                if sweep >= 20 {
                    ram_nc.update(&ws.u_phi, alpha);
                }
                if in_probe {
                    probe_phi_nc_steps += 1;
                }
            }
        }
    }

    let frozen_c = ram_c.freeze();
    let frozen_nc = ram_nc.freeze();
    if !frozen_c.is_valid()
        || !frozen_nc.is_valid()
        || !simd::all_finite(&phi)
        || !simd::all_finite(&f)
        || !simd::all_finite(&mu)
        || !lp_prior_phi.is_finite()
        || !ell.is_finite()
    {
        return fail(
            EssAsisError::NonFiniteState,
            n_cholesky,
            n_lik,
            probe_f_steps,
            probe_f_lik_evals,
            probe_phi_c_acc,
            probe_phi_c_steps,
            probe_phi_nc_acc,
            probe_phi_nc_steps,
        );
    }

    ChainWarmupResult {
        state: Ok(FrozenChainState {
            phi,
            mu,
            f,
            l_cur,
            lp_prior_phi,
            ell,
            ram_c: frozen_c,
            ram_nc: frozen_nc,
            ws,
        }),
        n_cholesky,
        n_lik,
        probe_f_steps,
        probe_f_lik_evals,
        probe_phi_c_acc,
        probe_phi_c_steps,
        probe_phi_nc_acc,
        probe_phi_nc_steps,
    }
}

/// Phase 2: Strictly frozen, time-homogeneous production sampling for one chain.
///
/// Consumes ONLY immutable `&FrozenRamProposal` proposals (compile-time impossible to mutate
/// RAM scale or covariance during production).
#[allow(clippy::too_many_lines)]
fn run_chain_production<M: GaussianPriorLatentModel>(
    model: &M,
    cfg: &EssAsisConfig,
    chain_id: usize,
    mut st: FrozenChainState,
    allowance: &EvalAllowance,
) -> ChainProdResult {
    let d_phi = model.phi_dim();
    let n = model.latent_dim();
    let d_tot = d_phi + n;
    let dep_lik_phi = model.likelihood_depends_on_phi();
    let max_shrink = cfg.max_shrink_iters.clamp(1, ESS_MAX_SHRINK_ITERS);
    let n_sub = cfg.n_sub_sweeps.max(1);

    let mut rng = Substream::from_phase_key(
        Philox4x32::derive_phase_key(cfg.seed, PhaseDomain::Production),
        u32::try_from(chain_id).unwrap_or(0),
        0,
    );

    // Strictly immutable references to frozen RAM proposals.
    let ram_c: &FrozenRamProposal = &st.ram_c;
    let ram_nc: &FrozenRamProposal = &st.ram_nc;

    let mut draws = Vec::with_capacity(cfg.n_draws);
    let mut n_cholesky = 0_u64;
    let mut n_lik = 0_u64;
    let mut f_steps = 0_u64;
    let mut f_lik_prod = 0_u64;
    let mut phi_c_acc = 0_u64;
    let mut phi_c_steps = 0_u64;
    let mut phi_nc_acc = 0_u64;
    let mut phi_nc_steps = 0_u64;

    for _draw in 0..cfg.n_draws {
        if allowance.is_exhausted() {
            return ChainProdResult {
                draws: Err(EssAsisError::BudgetExhausted),
                n_cholesky,
                n_lik,
                f_steps,
                f_lik_prod,
                phi_c_acc,
                phi_c_steps,
                phi_nc_acc,
                phi_nc_steps,
            };
        }
        if let Some(dl) = cfg.deadline
            && dl.passed()
        {
            return ChainProdResult {
                draws: Err(EssAsisError::DeadlineExpired),
                n_cholesky,
                n_lik,
                f_steps,
                f_lik_prod,
                phi_c_acc,
                phi_c_steps,
                phi_nc_acc,
                phi_nc_steps,
            };
        }
        for _sub in 0..n_sub {
            // 1. Standard bounded ESS on `f | φ, y`.
            for _ in 0..cfg.n_f_steps {
                match ess_step_bounded(
                    model,
                    &st.phi,
                    &st.mu,
                    &st.l_cur,
                    &mut st.f,
                    &mut st.ell,
                    &mut st.ws,
                    &mut rng,
                    max_shrink,
                    &mut n_lik,
                    allowance,
                ) {
                    Ok(evals) => {
                        f_steps += 1;
                        f_lik_prod += evals;
                    }
                    Err(err) => {
                        return ChainProdResult {
                            draws: Err(err),
                            n_cholesky,
                            n_lik,
                            f_steps,
                            f_lik_prod,
                            phi_c_acc,
                            phi_c_steps,
                            phi_nc_acc,
                            phi_nc_steps,
                        };
                    }
                }
            }

            // 2. Frozen centered MH on `φ | f, y`.
            let lp_f_given_phi =
                mvn_logpdf_from_chol(&st.f, &st.mu, &st.l_cur, n, &mut st.ws.work_n);
            if !lp_f_given_phi.is_finite() {
                return ChainProdResult {
                    draws: Err(EssAsisError::NonFiniteState),
                    n_cholesky,
                    n_lik,
                    f_steps,
                    f_lik_prod,
                    phi_c_acc,
                    phi_c_steps,
                    phi_nc_acc,
                    phi_nc_steps,
                };
            }
            let mut log_target_c =
                st.lp_prior_phi + lp_f_given_phi + if dep_lik_phi { st.ell } else { 0.0 };

            for _ in 0..cfg.n_phi_centered_steps {
                if allowance.is_exhausted() {
                    return ChainProdResult {
                        draws: Err(EssAsisError::BudgetExhausted),
                        n_cholesky,
                        n_lik,
                        f_steps,
                        f_lik_prod,
                        phi_c_acc,
                        phi_c_steps,
                        phi_nc_acc,
                        phi_nc_steps,
                    };
                }
                rng.fill_normal_f64(&mut st.ws.u_phi);
                ram_c.propose(&st.phi, &st.ws.u_phi, &mut st.ws.phi_prop);
                let lp_prior_prop = model.log_prior_phi(&st.ws.phi_prop);
                if lp_prior_prop.is_finite() {
                    if !allowance.try_charge(1) {
                        return ChainProdResult {
                            draws: Err(EssAsisError::BudgetExhausted),
                            n_cholesky,
                            n_lik,
                            f_steps,
                            f_lik_prod,
                            phi_c_acc,
                            phi_c_steps,
                            phi_nc_acc,
                            phi_nc_steps,
                        };
                    }
                    n_cholesky += 1;
                    if model.prior_chol(&st.ws.phi_prop, &mut st.ws.l_prop) {
                        model.prior_mean(&st.ws.phi_prop, &mut st.ws.mu_prop);
                        let lp_f_prop = mvn_logpdf_from_chol(
                            &st.f,
                            &st.ws.mu_prop,
                            &st.ws.l_prop,
                            n,
                            &mut st.ws.work_n,
                        );
                        let ell_prop = if dep_lik_phi {
                            if !allowance.try_charge(1) {
                                return ChainProdResult {
                                    draws: Err(EssAsisError::BudgetExhausted),
                                    n_cholesky,
                                    n_lik,
                                    f_steps,
                                    f_lik_prod,
                                    phi_c_acc,
                                    phi_c_steps,
                                    phi_nc_acc,
                                    phi_nc_steps,
                                };
                            }
                            n_lik += 1;
                            model.log_likelihood(&st.ws.phi_prop, &st.f)
                        } else {
                            st.ell
                        };
                        let log_target_prop =
                            lp_prior_prop + lp_f_prop + if dep_lik_phi { ell_prop } else { 0.0 };
                        if log_target_prop.is_finite() {
                            let log_acc = log_target_prop - log_target_c;
                            if log_acc >= 0.0 || rng.uniform_f64().ln() < log_acc {
                                core::mem::swap(&mut st.phi, &mut st.ws.phi_prop);
                                core::mem::swap(&mut st.l_cur, &mut st.ws.l_prop);
                                core::mem::swap(&mut st.mu, &mut st.ws.mu_prop);
                                st.lp_prior_phi = lp_prior_prop;
                                st.ell = ell_prop;
                                log_target_c = log_target_prop;
                                phi_c_acc += 1;
                            }
                        }
                    }
                }
                phi_c_steps += 1;
            }

            // 3. Frozen ASIS non-centered MH on `φ | ε, y` (`ε = L_φ⁻¹ (f - μ)`).
            for i in 0..n {
                st.ws.eps[i] = st.f[i] - st.mu[i];
            }
            if !trsv_lower_in_place(&st.l_cur, n, &mut st.ws.eps) {
                return ChainProdResult {
                    draws: Err(EssAsisError::NonFiniteState),
                    n_cholesky,
                    n_lik,
                    f_steps,
                    f_lik_prod,
                    phi_c_acc,
                    phi_c_steps,
                    phi_nc_acc,
                    phi_nc_steps,
                };
            }
            let mut log_target_nc = st.lp_prior_phi + st.ell;

            for _ in 0..cfg.n_phi_noncentered_steps {
                if allowance.is_exhausted() {
                    return ChainProdResult {
                        draws: Err(EssAsisError::BudgetExhausted),
                        n_cholesky,
                        n_lik,
                        f_steps,
                        f_lik_prod,
                        phi_c_acc,
                        phi_c_steps,
                        phi_nc_acc,
                        phi_nc_steps,
                    };
                }
                rng.fill_normal_f64(&mut st.ws.u_phi);
                ram_nc.propose(&st.phi, &st.ws.u_phi, &mut st.ws.phi_prop);
                let lp_prior_prop = model.log_prior_phi(&st.ws.phi_prop);
                if lp_prior_prop.is_finite() {
                    if !allowance.try_charge(1) {
                        return ChainProdResult {
                            draws: Err(EssAsisError::BudgetExhausted),
                            n_cholesky,
                            n_lik,
                            f_steps,
                            f_lik_prod,
                            phi_c_acc,
                            phi_c_steps,
                            phi_nc_acc,
                            phi_nc_steps,
                        };
                    }
                    n_cholesky += 1;
                    if model.prior_chol(&st.ws.phi_prop, &mut st.ws.l_prop) {
                        model.prior_mean(&st.ws.phi_prop, &mut st.ws.mu_prop);
                        trmv_lower(&st.ws.l_prop, n, &st.ws.eps, &mut st.ws.f_prop);
                        for i in 0..n {
                            st.ws.f_prop[i] += st.ws.mu_prop[i];
                        }
                        if !allowance.try_charge(1) {
                            return ChainProdResult {
                                draws: Err(EssAsisError::BudgetExhausted),
                                n_cholesky,
                                n_lik,
                                f_steps,
                                f_lik_prod,
                                phi_c_acc,
                                phi_c_steps,
                                phi_nc_acc,
                                phi_nc_steps,
                            };
                        }
                        n_lik += 1;
                        let ell_prop = model.log_likelihood(&st.ws.phi_prop, &st.ws.f_prop);
                        let log_target_prop = lp_prior_prop + ell_prop;
                        if log_target_prop.is_finite() {
                            let log_acc = log_target_prop - log_target_nc;
                            if log_acc >= 0.0 || rng.uniform_f64().ln() < log_acc {
                                core::mem::swap(&mut st.phi, &mut st.ws.phi_prop);
                                core::mem::swap(&mut st.l_cur, &mut st.ws.l_prop);
                                core::mem::swap(&mut st.mu, &mut st.ws.mu_prop);
                                core::mem::swap(&mut st.f, &mut st.ws.f_prop);
                                st.lp_prior_phi = lp_prior_prop;
                                st.ell = ell_prop;
                                log_target_nc = log_target_prop;
                                phi_nc_acc += 1;
                            }
                        }
                    }
                }
                phi_nc_steps += 1;
            }
        }

        let mut row = vec![0.0; d_tot];
        model.to_reported_params(&st.phi, &st.f, &mut row);
        if !simd::all_finite(&row) {
            return ChainProdResult {
                draws: Err(EssAsisError::NonFiniteState),
                n_cholesky,
                n_lik,
                f_steps,
                f_lik_prod,
                phi_c_acc,
                phi_c_steps,
                phi_nc_acc,
                phi_nc_steps,
            };
        }
        draws.push(row);
    }

    ChainProdResult {
        draws: Ok(draws),
        n_cholesky,
        n_lik,
        f_steps,
        f_lik_prod,
        phi_c_acc,
        phi_c_steps,
        phi_nc_acc,
        phi_nc_steps,
    }
}

/// Run multi-chain production `ESS + ASIS` with strict warmup-only sharpness gating
/// (`mean_f_lik_evals <= cfg.sharpness_threshold`, default `7.5`) and frozen production RAM.
#[allow(clippy::too_many_lines)]
pub fn run_ess_asis<M: GaussianPriorLatentModel>(
    model: &M,
    cfg: &EssAsisConfig,
) -> EssAsisRunOutcome {
    let n_chains = cfg.n_chains.max(1);
    let d_phi = model.phi_dim();
    let n = model.latent_dim();

    let empty_probe = WarmupSharpnessProbe {
        decided_in_warmup: true,
        warmup_mean_f_lik_evals: f64::NAN,
        threshold: cfg.sharpness_threshold,
        warmup_phi_c_accept_rate: 0.0,
        warmup_phi_nc_accept_rate: 0.0,
        passed: false,
    };

    if n < ESS_ASIS_MIN_LATENT_DIM {
        return EssAsisRunOutcome::DeclinedInWarmup {
            reason: EssAsisDeclineReason::LatentDimTooSmall {
                dim_f: n,
                min_dim: ESS_ASIS_MIN_LATENT_DIM,
            },
            warmup_probe: empty_probe,
            warmup_evals: 0,
            warmup_draws_per_chain: 0,
        };
    }
    if n > ESS_ASIS_MAX_LATENT_DIM {
        return EssAsisRunOutcome::DeclinedInWarmup {
            reason: EssAsisDeclineReason::LatentDimTooLarge {
                dim_f: n,
                max_dim: ESS_ASIS_MAX_LATENT_DIM,
            },
            warmup_probe: empty_probe,
            warmup_evals: 0,
            warmup_draws_per_chain: 0,
        };
    }
    if d_phi == 0 || d_phi > ESS_ASIS_MAX_PHI_DIM {
        return EssAsisRunOutcome::DeclinedInWarmup {
            reason: EssAsisDeclineReason::HyperDimOutOfRange {
                dim_phi: d_phi,
                max_dim: ESS_ASIS_MAX_PHI_DIM,
            },
            warmup_probe: empty_probe,
            warmup_evals: 0,
            warmup_draws_per_chain: 0,
        };
    }
    if cfg.n_warmup == 0 || cfg.n_draws == 0 {
        return EssAsisRunOutcome::DeclinedInWarmup {
            reason: EssAsisDeclineReason::InvalidSpecification(
                "n_warmup and n_draws must be >= 1".to_owned(),
            ),
            warmup_probe: empty_probe,
            warmup_evals: 0,
            warmup_draws_per_chain: 0,
        };
    }

    let allowance = EvalAllowance::new(cfg.max_evals);

    // -------------------------------------------------------------------------
    // Phase 1: Warmup + Vihola RAM adaptation + sharpness probe (decided_in_warmup = true)
    // -------------------------------------------------------------------------
    let warmup_results: Vec<ChainWarmupResult> = if cfg.parallel_chains && n_chains > 1 {
        par_map(n_chains, |cid| {
            run_chain_warmup(model, cfg, cid, &allowance)
        })
    } else {
        (0..n_chains)
            .map(|cid| run_chain_warmup(model, cfg, cid, &allowance))
            .collect()
    };

    let mut warm_chol = 0_u64;
    let mut warm_lik = 0_u64;
    let mut probe_f_steps = 0_u64;
    let mut probe_f_lik = 0_u64;
    let mut probe_c_acc = 0_u64;
    let mut probe_c_steps = 0_u64;
    let mut probe_nc_acc = 0_u64;
    let mut probe_nc_steps = 0_u64;
    let mut first_err: Option<EssAsisError> = None;
    let mut frozen_states = Vec::with_capacity(n_chains);

    for r in warmup_results {
        warm_chol += r.n_cholesky;
        warm_lik += r.n_lik;
        probe_f_steps += r.probe_f_steps;
        probe_f_lik += r.probe_f_lik_evals;
        probe_c_acc += r.probe_phi_c_acc;
        probe_c_steps += r.probe_phi_c_steps;
        probe_nc_acc += r.probe_phi_nc_acc;
        probe_nc_steps += r.probe_phi_nc_steps;
        match r.state {
            Ok(st) => frozen_states.push(st),
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }

    let warm_evals = warm_chol + warm_lik;
    let warmup_mean_f_lik_evals = if probe_f_steps > 0 {
        probe_f_lik as f64 / probe_f_steps as f64
    } else {
        f64::INFINITY
    };
    let warmup_phi_c_accept_rate = if probe_c_steps > 0 {
        probe_c_acc as f64 / probe_c_steps as f64
    } else {
        0.0
    };
    let warmup_phi_nc_accept_rate = if probe_nc_steps > 0 {
        probe_nc_acc as f64 / probe_nc_steps as f64
    } else {
        0.0
    };

    let mut warmup_probe = WarmupSharpnessProbe {
        decided_in_warmup: true,
        warmup_mean_f_lik_evals,
        threshold: cfg.sharpness_threshold,
        warmup_phi_c_accept_rate,
        warmup_phi_nc_accept_rate,
        passed: false,
    };

    if let Some(err) = first_err {
        let reason = match err {
            EssAsisError::BracketExhausted => EssAsisDeclineReason::EssBracketExhausted,
            EssAsisError::BudgetExhausted | EssAsisError::DeadlineExpired => {
                EssAsisDeclineReason::BudgetOrDeadlineExhausted
            }
            EssAsisError::InvalidModel(msg) => EssAsisDeclineReason::NumericalFailure(msg.into()),
            EssAsisError::NonFiniteState => {
                EssAsisDeclineReason::NumericalFailure("non-finite state during warmup".to_owned())
            }
        };
        return EssAsisRunOutcome::DeclinedInWarmup {
            reason,
            warmup_probe,
            warmup_evals: warm_evals,
            warmup_draws_per_chain: cfg.n_warmup,
        };
    }

    // Fail-closed sharpness gate (`V010OmelyanSymplectic.essAsisSharpnessGate_invariant`).
    if !ess_asis_sharpness_gate_admits(
        warmup_probe.decided_in_warmup,
        true,
        warmup_mean_f_lik_evals,
        cfg.sharpness_threshold,
        true,
    ) {
        return EssAsisRunOutcome::DeclinedInWarmup {
            reason: EssAsisDeclineReason::WarmupSharpnessGateExceeded {
                mean_f_lik_evals: warmup_mean_f_lik_evals,
                threshold: cfg.sharpness_threshold,
            },
            warmup_probe,
            warmup_evals: warm_evals,
            warmup_draws_per_chain: cfg.n_warmup,
        };
    }

    // Fail-closed Vihola RAM acceptance health gate on `φ`.
    let ram_healthy = warmup_phi_c_accept_rate.is_finite()
        && warmup_phi_nc_accept_rate.is_finite()
        && warmup_phi_c_accept_rate.max(warmup_phi_nc_accept_rate)
            >= ESS_ASIS_MIN_WARMUP_RAM_ACCEPT;
    if !ram_healthy {
        return EssAsisRunOutcome::DeclinedInWarmup {
            reason: EssAsisDeclineReason::WarmupRamUnhealthy {
                phi_c_accept_rate: warmup_phi_c_accept_rate,
                phi_nc_accept_rate: warmup_phi_nc_accept_rate,
            },
            warmup_probe,
            warmup_evals: warm_evals,
            warmup_draws_per_chain: cfg.n_warmup,
        };
    }

    // Route is now strictly frozen for 100% of production draws.
    warmup_probe.passed = true;
    let frozen_ram_c_s_chol: Vec<Vec<f64>> = frozen_states
        .iter()
        .map(|st| st.ram_c.s_chol().to_vec())
        .collect();
    let frozen_ram_nc_s_chol: Vec<Vec<f64>> = frozen_states
        .iter()
        .map(|st| st.ram_nc.s_chol().to_vec())
        .collect();

    // -------------------------------------------------------------------------
    // Phase 2: Strictly frozen production sampling (zero RAM adaptation, zero route switching)
    // -------------------------------------------------------------------------
    let prod_results: Vec<ChainProdResult> = if cfg.parallel_chains && n_chains > 1 {
        let mut slots: Vec<Option<FrozenChainState>> =
            frozen_states.into_iter().map(Some).collect();
        // Move each chain's frozen state into its parallel task cleanly via indices.
        // (`par_map` takes `Fn(usize)` so we hand out ownership with a mutex-guarded vec.)
        let pool = std::sync::Mutex::new(slots.as_mut_slice());
        let taken: Vec<FrozenChainState> = {
            let mut guard = pool.lock().expect("frozen_states lock");
            (0..n_chains)
                .map(|cid| guard[cid].take().expect("chain state present"))
                .collect()
        };
        let state_cells: Vec<std::sync::Mutex<Option<FrozenChainState>>> = taken
            .into_iter()
            .map(|s| std::sync::Mutex::new(Some(s)))
            .collect();
        par_map(n_chains, |cid| {
            let st = state_cells[cid]
                .lock()
                .expect("state cell")
                .take()
                .expect("chain state once");
            run_chain_production(model, cfg, cid, st, &allowance)
        })
    } else {
        frozen_states
            .into_iter()
            .enumerate()
            .map(|(cid, st)| run_chain_production(model, cfg, cid, st, &allowance))
            .collect()
    };

    let mut chains = Vec::with_capacity(n_chains);
    let mut prod_chol = 0_u64;
    let mut prod_lik = 0_u64;
    let mut f_steps = 0_u64;
    let mut f_lik_prod = 0_u64;
    let mut phi_c_acc = 0_u64;
    let mut phi_c_steps = 0_u64;
    let mut phi_nc_acc = 0_u64;
    let mut phi_nc_steps = 0_u64;
    let mut prod_err: Option<EssAsisError> = None;

    for r in prod_results {
        prod_chol += r.n_cholesky;
        prod_lik += r.n_lik;
        f_steps += r.f_steps;
        f_lik_prod += r.f_lik_prod;
        phi_c_acc += r.phi_c_acc;
        phi_c_steps += r.phi_c_steps;
        phi_nc_acc += r.phi_nc_acc;
        phi_nc_steps += r.phi_nc_steps;
        match r.draws {
            Ok(ch) => chains.push(ch),
            Err(e) => {
                if prod_err.is_none() {
                    prod_err = Some(e);
                }
            }
        }
    }

    if let Some(err) = prod_err {
        let reason = match err {
            EssAsisError::BracketExhausted => EssAsisDeclineReason::EssBracketExhausted,
            EssAsisError::BudgetExhausted | EssAsisError::DeadlineExpired => {
                EssAsisDeclineReason::BudgetOrDeadlineExhausted
            }
            EssAsisError::InvalidModel(msg) => EssAsisDeclineReason::NumericalFailure(msg.into()),
            EssAsisError::NonFiniteState => EssAsisDeclineReason::NumericalFailure(
                "non-finite state during production".to_owned(),
            ),
        };
        return EssAsisRunOutcome::ProductionFailed {
            reason,
            warmup_probe,
            warmup_evals: warm_evals,
            prod_evals: prod_chol + prod_lik,
            warmup_draws_per_chain: cfg.n_warmup,
        };
    }

    let n_cholesky_evals = warm_chol + prod_chol;
    let n_lik_evals = warm_lik + prod_lik;

    EssAsisRunOutcome::Sampled(EssAsisOutput {
        chains,
        warmup_draws_per_chain: cfg.n_warmup,
        warmup_probe,
        warmup_cholesky_evals: warm_chol,
        warmup_lik_evals: warm_lik,
        n_cholesky_evals,
        n_lik_evals,
        n_forward_evals: n_cholesky_evals + n_lik_evals,
        n_grad_evals: 0,
        prod_mean_f_lik_evals: if f_steps > 0 {
            f_lik_prod as f64 / f_steps as f64
        } else {
            0.0
        },
        phi_c_accept_rate: if phi_c_steps > 0 {
            phi_c_acc as f64 / phi_c_steps as f64
        } else {
            0.0
        },
        phi_nc_accept_rate: if phi_nc_steps > 0 {
            phi_nc_acc as f64 / phi_nc_steps as f64
        } else {
            0.0
        },
        frozen_ram_c_s_chol,
        frozen_ram_nc_s_chol,
    })
}

// =============================================================================
// ModelGraph -> GaussianPriorLatentModel Adapter + 4-Probe Oracle Certification
// =============================================================================

#[derive(Default)]
struct SpecScratch {
    tape: TapeScratch,
    density: DensityScratch,
    exp_args: Vec<f64>,
    exp_vals: Vec<f64>,
    eta: Vec<f64>,
    lam: Vec<f64>,
}

impl SpecScratch {
    fn ensure_dims(&mut self, n: usize, n_uniq: usize) {
        if self.exp_args.len() < n_uniq {
            self.exp_args.resize(n_uniq, 0.0);
            self.exp_vals.resize(n_uniq, 0.0);
        }
        if self.eta.len() < n {
            self.eta.resize(n, 0.0);
            self.lam.resize(n, 0.0);
        }
    }
}

thread_local! {
    static ESS_ASIS_SPEC_TLS: RefCell<SpecScratch> = RefCell::new(SpecScratch::default());
}

/// Exact runtime-certified adapter turning an [`EssAsisGpSpec`] from a [`ModelGraph`] into a
/// zero-allocation [`GaussianPriorLatentModel`] paired with an outer [`Target`].
pub struct EssAsisSpecModel<'a, T: Target + ?Sized> {
    inner: &'a T,
    spec: EssAsisGpSpec,
    phi_prior: CompiledDensity,
    total_dim: usize,
    /// Bitwise-deduplicated off-diagonal distances (or squared distances for RBF) for SIMD `vmath::exp`.
    unique_dist: Vec<f64>,
    /// Packed lower-triangle `(i > j)` index into `unique_dist`.
    pair_unique_idx: Vec<usize>,
    /// Precomputed `-sum_i lgamma(y_i + 1)` for `PoissonLog` or binomial combinatorial constant.
    lik_const: f64,
}

impl<T: Target + ?Sized> fmt::Debug for EssAsisSpecModel<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EssAsisSpecModel")
            .field("n_latent", &self.spec.n_latent())
            .field("phi_dim", &self.spec.phi_coords().len())
            .field("prior_param", &self.spec.prior_param())
            .field("total_dim", &self.total_dim)
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target + ?Sized> EssAsisSpecModel<'a, T> {
    /// Construct from a compiler-verified and tape-validated [`EssAsisGpSpec`], compiling
    /// `phi_prior_graph` and deduplicating pairwise distances.
    ///
    /// Returns `None` if the spec lacks [`numenomics_ir::EssAsisProvenance::CompilerVerified`],
    /// fails partition or scalar expression tape slot/bounds validation, or contains invalid
    /// kernel/likelihood geometry.
    #[must_use]
    pub fn from_model_spec(inner: &'a T, total_dim: usize, spec: &EssAsisGpSpec) -> Option<Self> {
        let n = spec.n_latent();
        let d_phi = spec.phi_coords().len();
        if !spec.is_compiler_verified()
            || !(ESS_ASIS_MIN_LATENT_DIM..=ESS_ASIS_MAX_LATENT_DIM).contains(&n)
            || d_phi == 0
            || d_phi > ESS_ASIS_MAX_PHI_DIM
            || spec.has_unsupported_modifiers()
            || !spec.is_valid_partition(total_dim)
            || !spec.validate_expr_tapes()
        {
            return None;
        }
        let phi_prior = CompiledDensity::compile(spec.phi_prior_graph()).ok()?;
        if phi_prior.dim() != d_phi {
            return None;
        }

        // Validate kernel geometry & build bitwise-deduplicated lower-triangle distance table.
        let mut unique_dist = Vec::new();
        let mut pair_unique_idx = Vec::new();
        match spec.kernel() {
            EssAsisKernelSpec::Rbf {
                sq_dist: mat,
                diag_jitter,
                ..
            }
            | EssAsisKernelSpec::Matern32 {
                dist: mat,
                diag_jitter,
                ..
            }
            | EssAsisKernelSpec::Matern52 {
                dist: mat,
                diag_jitter,
                ..
            } => {
                if mat.len() != n * n
                    || diag_jitter.len() != n
                    || mat.iter().any(|x| !x.is_finite() || *x < 0.0)
                    || diag_jitter.iter().any(|x| !x.is_finite() || *x < 0.0)
                {
                    return None;
                }
                let mut bit_to_idx: HashMap<u64, usize> = HashMap::new();
                pair_unique_idx.reserve(n * (n - 1) / 2);
                for i in 0..n {
                    for j in 0..i {
                        let d = mat[i * n + j];
                        let idx = *bit_to_idx.entry(d.to_bits()).or_insert_with(|| {
                            let id = unique_dist.len();
                            unique_dist.push(d);
                            id
                        });
                        pair_unique_idx.push(idx);
                    }
                }
            }
            EssAsisKernelSpec::ScaledBaseMatrix {
                base_matrix,
                diag_jitter,
                is_cholesky,
                ..
            } => {
                if base_matrix.len() != n * n
                    || diag_jitter.len() != n
                    || base_matrix.iter().any(|x| !x.is_finite())
                    || diag_jitter.iter().any(|x| !x.is_finite() || *x < 0.0)
                {
                    return None;
                }
                if *is_cholesky {
                    for i in 0..n {
                        if !(base_matrix[i * n + i] > 0.0) {
                            return None;
                        }
                    }
                }
            }
        }

        // Validate likelihood lengths & precompute constant terms.
        let lik_const = match spec.likelihood() {
            EssAsisLikelihoodSpec::PoissonLog {
                counts, log_offset, ..
            } => {
                if counts.len() != n
                    || log_offset.len() != n
                    || counts.iter().any(|c| !c.is_finite() || *c < 0.0)
                    || log_offset.iter().any(|o| !o.is_finite())
                {
                    return None;
                }
                -counts.iter().map(|&c| lgamma(c + 1.0)).sum::<f64>()
            }
            EssAsisLikelihoodSpec::BernoulliLogit { y, offset, .. } => {
                if y.len() != n
                    || offset.len() != n
                    || y.iter().any(|v| *v != 0.0 && *v != 1.0)
                    || offset.iter().any(|o| !o.is_finite())
                {
                    return None;
                }
                0.0
            }
            EssAsisLikelihoodSpec::BinomialLogit {
                successes,
                trials,
                offset,
                ..
            } => {
                if successes.len() != n
                    || trials.len() != n
                    || offset.len() != n
                    || offset.iter().any(|o| !o.is_finite())
                {
                    return None;
                }
                let mut c = 0.0_f64;
                for i in 0..n {
                    let s = successes[i];
                    let t = trials[i];
                    if !s.is_finite() || !t.is_finite() || s < 0.0 || t < 0.0 || s > t {
                        return None;
                    }
                    c += lgamma(t + 1.0) - lgamma(s + 1.0) - lgamma(t - s + 1.0);
                }
                c
            }
            EssAsisLikelihoodSpec::StudentT { y, offset, .. }
            | EssAsisLikelihoodSpec::Normal { y, offset, .. } => {
                if y.len() != n
                    || offset.len() != n
                    || y.iter().any(|v| !v.is_finite())
                    || offset.iter().any(|o| !o.is_finite())
                {
                    return None;
                }
                0.0
            }
        };

        Some(Self {
            inner,
            spec: spec.clone(),
            phi_prior,
            total_dim,
            unique_dist,
            pair_unique_idx,
            lik_const,
        })
    }

    #[inline]
    fn with_scratch<R>(&self, f: impl FnOnce(&mut SpecScratch) -> R) -> R {
        let n = self.spec.n_latent();
        let n_uniq = self.unique_dist.len();
        ESS_ASIS_SPEC_TLS.with(|cell| {
            if let Ok(mut sc) = cell.try_borrow_mut() {
                sc.ensure_dims(n, n_uniq);
                f(&mut sc)
            } else {
                let mut sc = SpecScratch::default();
                sc.ensure_dims(n, n_uniq);
                f(&mut sc)
            }
        })
    }

    /// Evaluate the exact joint log-density `log p(φ) + log N(f | μ(φ), L(φ) L(φ)ᵀ) + log L(y | f, φ)`.
    fn eval_model_joint(&self, phi: &[f64], f: &[f64]) -> f64 {
        let n = self.spec.n_latent();
        let lp_phi = self.log_prior_phi(phi);
        if !lp_phi.is_finite() {
            return f64::NEG_INFINITY;
        }
        let mut l_mat = vec![0.0_f64; n * n];
        if !self.prior_chol(phi, &mut l_mat) {
            return f64::NEG_INFINITY;
        }
        let mut mu = vec![0.0_f64; n];
        self.prior_mean(phi, &mut mu);
        let mut work = vec![0.0_f64; n];
        let lp_f = mvn_logpdf_from_chol(f, &mu, &l_mat, n, &mut work);
        if !lp_f.is_finite() {
            return f64::NEG_INFINITY;
        }
        let ell = self.log_likelihood(phi, f);
        lp_phi + lp_f + ell
    }

    /// Fail-closed multi-scale runtime joint-density parity check against `self.inner`
    /// (defense-in-depth atop compiler-verified structural provenance):
    ///
    /// Evaluates 8 deterministic multi-scale points (4 small `|f| <= 0.45`, 2 medium `|f| ~ 2.0`,
    /// 2 wide `|f| ~ 8.0`) varying both `φ` and `f`, verifying that centered density differences
    /// `(spec(x_k) - spec(x_0)) - (oracle(x_k) - oracle(x_0))` agree within an
    /// **offset-independent** tolerance (`1e-9 * max(1, |d_spec|, |d_oracle|)`) so neither a
    /// huge constant offset (e.g. `+1e12`) nor a local-box tail perturbation outside `|f| <= 0.5`
    /// can bypass certification. Medium/wide probes skip cleanly only if BOTH `inner` and `spec`
    /// overflow to non-finite (e.g. `exp`-link Poisson), rejecting any finiteness mismatch.
    pub fn certify_against_inner(&self) -> (bool, u64) {
        let (ok, evals, _anchor) = self.certify_against_inner_with_anchor();
        (ok, evals)
    }

    /// Same as [`Self::certify_against_inner`], also returning the anchor pair
    /// `(lp_inner_0, lp_model_0)` for subsequent [`Self::audit_chains_against_inner`].
    pub fn certify_against_inner_with_anchor(&self) -> (bool, u64, Option<(f64, f64)>) {
        let d_phi = self.spec.phi_coords().len();
        let n = self.spec.n_latent();
        let mut base_phi = vec![0.0_f64; d_phi];
        self.initial_phi(&mut base_phi);

        let phi_probes = [
            (0..d_phi)
                .map(|j| base_phi[j] + 0.13 * (((j % 5) as f64) - 2.0) + 0.05)
                .collect::<Vec<_>>(),
            (0..d_phi)
                .map(|j| base_phi[j] - 0.14 * (((j % 7) as f64) - 3.0) - 0.07)
                .collect::<Vec<_>>(),
        ];
        // Probes 0..4: small (`|f| <= 0.45`, required finite).
        // Probes 4..6: medium (`|f| ~ 2.0`, both signs on `f[0]`).
        // Probes 6..8: wide (`|f| ~ 8.0`, both signs on `f[0]`).
        let f_probes: [(Vec<f64>, usize, bool); 8] = [
            (
                (0..n)
                    .map(|i| 0.35 * ((i as f64) * 1.13 + 0.37).sin() + 0.11)
                    .collect(),
                0,
                true,
            ),
            (
                (0..n)
                    .map(|i| -0.41 * ((i as f64) * 0.89 + 1.11).cos() - 0.09)
                    .collect(),
                0,
                true,
            ),
            (
                (0..n)
                    .map(|i| 0.29 * ((i as f64) * 0.73 - 0.51).cos() + 0.07)
                    .collect(),
                1,
                true,
            ),
            (
                (0..n)
                    .map(|i| -0.33 * ((i as f64) * 1.27 + 0.19).sin() - 0.13)
                    .collect(),
                1,
                true,
            ),
            (
                (0..n)
                    .map(|i| 2.0 * ((i as f64) * 0.97 + 0.21).cos() + 0.15)
                    .collect(),
                0,
                false,
            ),
            (
                (0..n)
                    .map(|i| -2.1 * ((i as f64) * 1.19 + 0.11).cos() - 0.15)
                    .collect(),
                1,
                false,
            ),
            (
                (0..n)
                    .map(|i| 8.0 * ((i as f64) * 0.83 + 0.13).cos())
                    .collect(),
                0,
                false,
            ),
            (
                (0..n)
                    .map(|i| -8.0 * ((i as f64) * 1.07 + 0.19).cos())
                    .collect(),
                1,
                false,
            ),
        ];

        let mut x = vec![0.0_f64; self.total_dim];
        let mut anchor: Option<(f64, f64)> = None;
        let mut evals = 0_u64;

        for (f, phi_idx, required_finite) in &f_probes {
            let phi = &phi_probes[*phi_idx];
            self.to_reported_params(phi, f, &mut x);
            let lp_inner = self.inner.log_density(&x);
            evals += 1;
            let lp_model = self.eval_model_joint(phi, f);
            match (lp_inner.is_finite(), lp_model.is_finite()) {
                (false, false) => {
                    if *required_finite {
                        return (false, evals, None);
                    }
                    continue;
                }
                (true, false) | (false, true) => {
                    return (false, evals, None);
                }
                (true, true) => {}
            }
            if let Some((in0, mod0)) = anchor {
                let d_spec = lp_model - mod0;
                let d_oracle = lp_inner - in0;
                let diff_err = (d_spec - d_oracle).abs();
                let scale = 1.0_f64.max(d_spec.abs()).max(d_oracle.abs());
                if !d_spec.is_finite()
                    || !d_oracle.is_finite()
                    || !diff_err.is_finite()
                    || diff_err > CERT_REL_TOL * scale
                {
                    return (false, evals, None);
                }
            } else {
                anchor = Some((lp_inner, lp_model));
            }
        }
        match anchor {
            Some(a) => (true, evals, Some(a)),
            None => (false, evals, None),
        }
    }

    /// Post-sampling oracle audit on released `ESS + ASIS` draws (mirrors
    /// `CompiledTarget::audit`): for every chain, audits the deduplicated union of:
    /// - BOTH `argmin_t draw[j]` and `argmax_t draw[j]` for EVERY coordinate `j` in
    ///   `latent_coords` AND `phi_coords` (guaranteeing any per-coordinate tail excursion on
    ///   any coordinate reached by any draw in the chain is audited), AND
    /// - [`ESS_ASIS_POST_AUDIT_SPREAD_PER_CHAIN`] (`8`) evenly-spread draws across the chain.
    ///
    /// Uses the same offset-independent centered tolerance anchored at `(lp_inner_0, lp_model_0)`.
    /// Returns `(true, evals)` iff every audited draw is finite and matches `self.inner`.
    pub fn audit_chains_against_inner(
        &self,
        chains: &[Vec<Vec<f64>>],
        anchor: (f64, f64),
    ) -> (bool, u64) {
        let (anchor_inner, anchor_model) = anchor;
        let d_phi = self.spec.phi_coords().len();
        let n = self.spec.n_latent();
        let mut phi = vec![0.0_f64; d_phi];
        let mut f = vec![0.0_f64; n];
        let mut evals = 0_u64;

        for ch in chains {
            if ch.is_empty() {
                return (false, evals);
            }
            let len = ch.len();
            if ch[0].len() != self.total_dim || !simd::all_finite(&ch[0]) {
                return (false, evals);
            }
            let mut min_idx = vec![0_usize; self.total_dim];
            let mut max_idx = vec![0_usize; self.total_dim];
            let mut min_val = ch[0].clone();
            let mut max_val = ch[0].clone();
            for (t, draw) in ch.iter().enumerate().skip(1) {
                if draw.len() != self.total_dim || !simd::all_finite(draw) {
                    return (false, evals);
                }
                for j in 0..self.total_dim {
                    let v = draw[j];
                    if v < min_val[j] {
                        min_val[j] = v;
                        min_idx[j] = t;
                    }
                    if v > max_val[j] {
                        max_val[j] = v;
                        max_idx[j] = t;
                    }
                }
            }

            let mut indices = BTreeSet::new();
            for j in 0..self.total_dim {
                indices.insert(min_idx[j]);
                indices.insert(max_idx[j]);
            }
            let n_spread = ESS_ASIS_POST_AUDIT_SPREAD_PER_CHAIN;
            for k in 0..n_spread {
                let idx = if n_spread <= 1 || len <= 1 {
                    0
                } else {
                    (k * (len - 1)) / (n_spread - 1)
                };
                indices.insert(idx);
            }

            for idx in indices {
                let draw = &ch[idx];
                for (k, &c) in self.spec.phi_coords().iter().enumerate() {
                    phi[k] = draw[c];
                }
                for (i, &c) in self.spec.latent_coords().iter().enumerate() {
                    f[i] = draw[c];
                }
                let lp_inner = self.inner.log_density(draw);
                evals += 1;
                let lp_model = self.eval_model_joint(&phi, &f);
                if !lp_inner.is_finite() || !lp_model.is_finite() {
                    return (false, evals);
                }
                let d_spec = lp_model - anchor_model;
                let d_oracle = lp_inner - anchor_inner;
                let diff_err = (d_spec - d_oracle).abs();
                let scale = 1.0_f64.max(d_spec.abs()).max(d_oracle.abs());
                if !d_spec.is_finite()
                    || !d_oracle.is_finite()
                    || !diff_err.is_finite()
                    || diff_err > CERT_REL_TOL * scale
                {
                    return (false, evals);
                }
            }
        }
        (true, evals)
    }
}

impl<T: Target + ?Sized> GaussianPriorLatentModel for EssAsisSpecModel<'_, T> {
    fn phi_dim(&self) -> usize {
        self.spec.phi_coords().len()
    }

    fn latent_dim(&self) -> usize {
        self.spec.n_latent()
    }

    fn initial_phi(&self, out: &mut [f64]) {
        if let Some(init) = self.spec.initial_phi()
            && init.len() == out.len()
            && simd::all_finite(init)
        {
            out.copy_from_slice(init);
        } else {
            out.fill(0.0);
        }
    }

    fn log_prior_phi(&self, phi: &[f64]) -> f64 {
        if !simd::all_finite(phi) {
            return f64::NEG_INFINITY;
        }
        self.with_scratch(|sc| self.phi_prior.log_density(phi, &mut sc.density))
    }

    fn prior_mean(&self, phi: &[f64], out: &mut [f64]) {
        self.with_scratch(|sc| {
            for (i, expr) in self.spec.mean_exprs().iter().enumerate() {
                out[i] = expr.eval_val(phi, &mut sc.tape);
            }
        });
    }

    fn prior_cov(&self, phi: &[f64], out: &mut [f64]) -> bool {
        if !simd::all_finite(phi) {
            return false;
        }
        let n = self.spec.n_latent();
        self.with_scratch(|sc| match self.spec.kernel() {
            EssAsisKernelSpec::Rbf {
                diag_jitter,
                amplitude_expr,
                length_scale_expr,
                ..
            } => {
                let amp = amplitude_expr.eval_val(phi, &mut sc.tape);
                let ell = length_scale_expr.eval_val(phi, &mut sc.tape);
                if !(amp.is_finite() && amp > 0.0 && ell.is_finite() && ell > 0.0) {
                    return false;
                }
                let amp2 = amp * amp;
                let inv_2ell2 = 0.5 / (ell * ell);
                if !(amp2.is_finite() && inv_2ell2.is_finite()) {
                    return false;
                }
                let n_uniq = self.unique_dist.len();
                for (dst, &d2) in sc.exp_args[..n_uniq].iter_mut().zip(&self.unique_dist) {
                    *dst = -d2 * inv_2ell2;
                }
                vmath::exp(&sc.exp_args[..n_uniq], &mut sc.exp_vals[..n_uniq]);
                let mut pair = 0_usize;
                for i in 0..n {
                    let diag = amp2 + diag_jitter[i];
                    if !(diag.is_finite() && diag > 0.0) {
                        return false;
                    }
                    out[i * n + i] = diag;
                    for j in 0..i {
                        let val = amp2 * sc.exp_vals[self.pair_unique_idx[pair]];
                        pair += 1;
                        out[i * n + j] = val;
                        out[j * n + i] = val;
                    }
                }
                true
            }
            EssAsisKernelSpec::Matern32 {
                diag_jitter,
                amplitude_expr,
                length_scale_expr,
                ..
            } => {
                let amp = amplitude_expr.eval_val(phi, &mut sc.tape);
                let ell = length_scale_expr.eval_val(phi, &mut sc.tape);
                if !(amp.is_finite() && amp > 0.0 && ell.is_finite() && ell > 0.0) {
                    return false;
                }
                let amp2 = amp * amp;
                let sqrt3_inv_l = 3.0_f64.sqrt() / ell;
                if !(amp2.is_finite() && sqrt3_inv_l.is_finite()) {
                    return false;
                }
                let n_uniq = self.unique_dist.len();
                for (dst, &d) in sc.exp_args[..n_uniq].iter_mut().zip(&self.unique_dist) {
                    *dst = -d * sqrt3_inv_l;
                }
                vmath::exp(&sc.exp_args[..n_uniq], &mut sc.exp_vals[..n_uniq]);
                let mut pair = 0_usize;
                for i in 0..n {
                    let diag = amp2 + diag_jitter[i];
                    if !(diag.is_finite() && diag > 0.0) {
                        return false;
                    }
                    out[i * n + i] = diag;
                    for j in 0..i {
                        let uid = self.pair_unique_idx[pair];
                        pair += 1;
                        let s = -sc.exp_args[uid];
                        let val = amp2 * (1.0 + s) * sc.exp_vals[uid];
                        out[i * n + j] = val;
                        out[j * n + i] = val;
                    }
                }
                true
            }
            EssAsisKernelSpec::Matern52 {
                diag_jitter,
                amplitude_expr,
                length_scale_expr,
                ..
            } => {
                let amp = amplitude_expr.eval_val(phi, &mut sc.tape);
                let ell = length_scale_expr.eval_val(phi, &mut sc.tape);
                if !(amp.is_finite() && amp > 0.0 && ell.is_finite() && ell > 0.0) {
                    return false;
                }
                let amp2 = amp * amp;
                let sqrt5_inv_l = 5.0_f64.sqrt() / ell;
                if !(amp2.is_finite() && sqrt5_inv_l.is_finite()) {
                    return false;
                }
                let n_uniq = self.unique_dist.len();
                for (dst, &d) in sc.exp_args[..n_uniq].iter_mut().zip(&self.unique_dist) {
                    *dst = -d * sqrt5_inv_l;
                }
                vmath::exp(&sc.exp_args[..n_uniq], &mut sc.exp_vals[..n_uniq]);
                let mut pair = 0_usize;
                for i in 0..n {
                    let diag = amp2 + diag_jitter[i];
                    if !(diag.is_finite() && diag > 0.0) {
                        return false;
                    }
                    out[i * n + i] = diag;
                    for j in 0..i {
                        let uid = self.pair_unique_idx[pair];
                        pair += 1;
                        let s = -sc.exp_args[uid];
                        let val = amp2 * (1.0 + s + s * s / 3.0) * sc.exp_vals[uid];
                        out[i * n + j] = val;
                        out[j * n + i] = val;
                    }
                }
                true
            }
            EssAsisKernelSpec::ScaledBaseMatrix {
                base_matrix,
                diag_jitter,
                scale_expr,
                is_cholesky,
            } => {
                let scale = scale_expr.eval_val(phi, &mut sc.tape);
                if !(scale.is_finite() && scale > 0.0) {
                    return false;
                }
                if *is_cholesky {
                    // Build `K = (scale * L_0)(scale * L_0)^T` if covariance was explicitly requested.
                    let s2 = scale * scale;
                    for i in 0..n {
                        for j in 0..=i {
                            let val = s2
                                * simd::dot(
                                    &base_matrix[(i * n)..=(i * n + j)],
                                    &base_matrix[(j * n)..=(j * n + j)],
                                );
                            out[i * n + j] = val;
                            out[j * n + i] = val;
                        }
                    }
                } else {
                    for i in 0..n {
                        let diag = scale * base_matrix[i * n + i] + diag_jitter[i];
                        if !(diag.is_finite() && diag > 0.0) {
                            return false;
                        }
                        out[i * n + i] = diag;
                        for j in 0..i {
                            let val = scale * base_matrix[i * n + j];
                            out[i * n + j] = val;
                            out[j * n + i] = val;
                        }
                    }
                }
                true
            }
        })
    }

    fn prior_chol(&self, phi: &[f64], out: &mut [f64]) -> bool {
        if let EssAsisKernelSpec::ScaledBaseMatrix {
            base_matrix,
            scale_expr,
            is_cholesky: true,
            ..
        } = self.spec.kernel()
        {
            if !simd::all_finite(phi) {
                return false;
            }
            let n = self.spec.n_latent();
            return self.with_scratch(|sc| {
                let scale = scale_expr.eval_val(phi, &mut sc.tape);
                if !(scale.is_finite() && scale > 0.0) {
                    return false;
                }
                out[..n * n].fill(0.0);
                for i in 0..n {
                    for j in 0..=i {
                        out[i * n + j] = scale * base_matrix[i * n + j];
                    }
                    let diag = out[i * n + i];
                    if !(diag.is_finite() && diag > 0.0) {
                        return false;
                    }
                }
                true
            });
        }
        let n = self.spec.n_latent();
        if !self.prior_cov(phi, out) {
            return false;
        }
        cholesky_f64(out, n).is_ok()
    }

    fn log_likelihood(&self, phi: &[f64], f: &[f64]) -> f64 {
        let n = self.spec.n_latent();
        self.with_scratch(|sc| match self.spec.likelihood() {
            EssAsisLikelihoodSpec::PoissonLog {
                counts,
                log_offset,
                linear_shift_expr,
            } => {
                let shift = linear_shift_expr
                    .as_ref()
                    .map_or(0.0, |e| e.eval_val(phi, &mut sc.tape));
                if !shift.is_finite() {
                    return f64::NEG_INFINITY;
                }
                for i in 0..n {
                    let e = log_offset[i] + shift + f[i];
                    if !e.is_finite() || e > 500.0 {
                        return f64::NEG_INFINITY;
                    }
                    sc.eta[i] = e;
                }
                vmath::exp(&sc.eta[..n], &mut sc.lam[..n]);
                let mut sum = self.lik_const;
                for i in 0..n {
                    sum += counts[i] * sc.eta[i] - sc.lam[i];
                }
                if sum.is_finite() {
                    sum
                } else {
                    f64::NEG_INFINITY
                }
            }
            EssAsisLikelihoodSpec::BernoulliLogit {
                y,
                offset,
                linear_shift_expr,
            } => {
                let shift = linear_shift_expr
                    .as_ref()
                    .map_or(0.0, |e| e.eval_val(phi, &mut sc.tape));
                if !shift.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let mut sum = 0.0_f64;
                for i in 0..n {
                    let e = offset[i] + shift + f[i];
                    if !e.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    // Cancellation-free `y * e - softplus(e)`.
                    let sp = if e >= 0.0 {
                        e + (-e).exp().ln_1p()
                    } else {
                        e.exp().ln_1p()
                    };
                    sum += y[i] * e - sp;
                }
                if sum.is_finite() {
                    sum
                } else {
                    f64::NEG_INFINITY
                }
            }
            EssAsisLikelihoodSpec::BinomialLogit {
                successes,
                trials,
                offset,
                linear_shift_expr,
            } => {
                let shift = linear_shift_expr
                    .as_ref()
                    .map_or(0.0, |e| e.eval_val(phi, &mut sc.tape));
                if !shift.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let mut sum = self.lik_const;
                for i in 0..n {
                    let e = offset[i] + shift + f[i];
                    if !e.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    let sp = if e >= 0.0 {
                        e + (-e).exp().ln_1p()
                    } else {
                        e.exp().ln_1p()
                    };
                    sum += successes[i] * e - trials[i] * sp;
                }
                if sum.is_finite() {
                    sum
                } else {
                    f64::NEG_INFINITY
                }
            }
            EssAsisLikelihoodSpec::StudentT {
                y,
                offset,
                df_expr,
                scale_expr,
                linear_shift_expr,
            } => {
                let nu = df_expr.eval_val(phi, &mut sc.tape);
                let scale = scale_expr.eval_val(phi, &mut sc.tape);
                let shift = linear_shift_expr
                    .as_ref()
                    .map_or(0.0, |e| e.eval_val(phi, &mut sc.tape));
                if !(nu.is_finite()
                    && nu > 0.0
                    && scale.is_finite()
                    && scale > 0.0
                    && shift.is_finite())
                {
                    return f64::NEG_INFINITY;
                }
                let c0 =
                    lgamma(0.5 * (nu + 1.0)) - lgamma(0.5 * nu) - 0.5 * (nu * PI).ln() - scale.ln();
                let inv_nu_s2 = 1.0 / (nu * scale * scale);
                let half_nup1 = 0.5 * (nu + 1.0);
                let mut sum = (n as f64) * c0;
                for i in 0..n {
                    let r = y[i] - (offset[i] + shift + f[i]);
                    sum -= half_nup1 * (r * r * inv_nu_s2).ln_1p();
                }
                if sum.is_finite() {
                    sum
                } else {
                    f64::NEG_INFINITY
                }
            }
            EssAsisLikelihoodSpec::Normal {
                y,
                offset,
                scale_expr,
                linear_shift_expr,
            } => {
                let scale = scale_expr.eval_val(phi, &mut sc.tape);
                let shift = linear_shift_expr
                    .as_ref()
                    .map_or(0.0, |e| e.eval_val(phi, &mut sc.tape));
                if !(scale.is_finite() && scale > 0.0 && shift.is_finite()) {
                    return f64::NEG_INFINITY;
                }
                let inv_s2 = 1.0 / (scale * scale);
                let mut rss = 0.0_f64;
                for i in 0..n {
                    let r = y[i] - (offset[i] + shift + f[i]);
                    rss += r * r;
                }
                let lp = -0.5 * rss * inv_s2 - (n as f64) * (scale.ln() + HALF_LN_2PI);
                if lp.is_finite() {
                    lp
                } else {
                    f64::NEG_INFINITY
                }
            }
        })
    }

    fn likelihood_depends_on_phi(&self) -> bool {
        self.spec.likelihood().depends_on_phi()
    }

    fn to_reported_params(&self, phi: &[f64], f: &[f64], out: &mut [f64]) {
        for (&idx, &val) in self.spec.phi_coords().iter().zip(phi.iter()) {
            out[idx] = val;
        }
        for (&idx, &val) in self.spec.latent_coords().iter().zip(f.iter()) {
            out[idx] = val;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Degenerate likelihood returning `-inf` everywhere except the exact initial point,
    /// forcing ESS bracket shrinkage to hit `ESS_MAX_SHRINK_ITERS` cleanly without hanging.
    struct DegeneratePointLikelihoodModel {
        n: usize,
    }

    impl GaussianPriorLatentModel for DegeneratePointLikelihoodModel {
        fn phi_dim(&self) -> usize {
            1
        }
        fn latent_dim(&self) -> usize {
            self.n
        }
        fn initial_phi(&self, out: &mut [f64]) {
            out[0] = 0.0;
        }
        fn log_prior_phi(&self, phi: &[f64]) -> f64 {
            -0.5 * phi[0] * phi[0]
        }
        fn prior_mean(&self, _phi: &[f64], out: &mut [f64]) {
            out.fill(0.0);
        }
        fn prior_cov(&self, _phi: &[f64], out: &mut [f64]) -> bool {
            out.fill(0.0);
            for i in 0..self.n {
                out[i * self.n + i] = 1.0;
            }
            true
        }
        fn log_likelihood(&self, _phi: &[f64], f: &[f64]) -> f64 {
            // Only the tiny initial ball has finite likelihood; every elliptical rotation leaves it.
            let norm2: f64 = f.iter().map(|x| x * x).sum();
            if norm2 < 1e-6 { 0.0 } else { f64::NEG_INFINITY }
        }
        fn to_reported_params(&self, phi: &[f64], f: &[f64], out: &mut [f64]) {
            out[0] = phi[0];
            out[1..=self.n].copy_from_slice(f);
        }
    }

    #[test]
    fn bounded_ess_bracket_contraction_fails_closed_without_hanging() {
        let model = DegeneratePointLikelihoodModel { n: 4 };
        let cfg = EssAsisConfig {
            n_chains: 1,
            n_warmup: 4,
            n_draws: 4,
            max_shrink_iters: 32,
            parallel_chains: false,
            seed: 7,
            ..EssAsisConfig::default()
        };
        // Even with a tiny ball where `initial_f` might miss, it must fail closed cleanly.
        match run_ess_asis(&model, &cfg) {
            EssAsisRunOutcome::DeclinedInWarmup {
                reason:
                    EssAsisDeclineReason::EssBracketExhausted
                    | EssAsisDeclineReason::NumericalFailure(_),
                warmup_probe,
                ..
            } => {
                assert!(warmup_probe.decided_in_warmup);
                assert!(!warmup_probe.passed);
            }
            other => panic!("expected fail-closed Decline on degenerate likelihood, got {other:?}"),
        }
    }

    #[test]
    fn output_request_never_claims_direct_absolute_evidence() {
        assert!(supports_output_request(OutputRequest::PosteriorDraws));
        assert!(!supports_output_request(OutputRequest::AbsoluteEvidence));
        assert!(!supports_output_request(OutputRequest::RelativeEvidence));
    }

    struct SimpleGaussianTestModel {
        n: usize,
        y: Vec<f64>,
    }

    impl GaussianPriorLatentModel for SimpleGaussianTestModel {
        fn phi_dim(&self) -> usize {
            1
        }
        fn latent_dim(&self) -> usize {
            self.n
        }
        fn initial_phi(&self, out: &mut [f64]) {
            out[0] = 0.0;
        }
        fn log_prior_phi(&self, phi: &[f64]) -> f64 {
            -0.5 * phi[0] * phi[0] - HALF_LN_2PI
        }
        fn prior_mean(&self, _phi: &[f64], out: &mut [f64]) {
            out.fill(0.0);
        }
        fn prior_cov(&self, phi: &[f64], out: &mut [f64]) -> bool {
            if !phi[0].is_finite() || phi[0].abs() > 10.0 {
                return false;
            }
            let v = (2.0 * phi[0]).exp();
            out.fill(0.0);
            for i in 0..self.n {
                out[i * self.n + i] = v;
            }
            true
        }
        fn log_likelihood(&self, _phi: &[f64], f: &[f64]) -> f64 {
            // Moderate Gaussian likelihood (`sd = 1.0`).
            let mut s = 0.0;
            for i in 0..self.n {
                let r = self.y[i] - f[i];
                s -= 0.5 * r * r;
            }
            s
        }
        fn likelihood_depends_on_phi(&self) -> bool {
            false
        }
        fn to_reported_params(&self, phi: &[f64], f: &[f64], out: &mut [f64]) {
            out[0] = phi[0];
            out[1..=self.n].copy_from_slice(f);
        }
    }

    #[test]
    fn warmup_freeze_invariance_ram_never_mutates_in_production() {
        let model = SimpleGaussianTestModel {
            n: 6,
            y: vec![0.3, -0.5, 0.8, -0.2, 0.1, -0.4],
        };
        let cfg_short = EssAsisConfig {
            n_chains: 2,
            n_warmup: 80,
            n_draws: 10,
            seed: 123,
            parallel_chains: false,
            ..EssAsisConfig::default()
        };
        let cfg_long = EssAsisConfig {
            n_draws: 150,
            ..cfg_short
        };
        let out_short = match run_ess_asis(&model, &cfg_short) {
            EssAsisRunOutcome::Sampled(o) => o,
            other @ (EssAsisRunOutcome::DeclinedInWarmup { .. }
            | EssAsisRunOutcome::ProductionFailed { .. }) => {
                panic!("expected Sampled for short run, got {other:?}")
            }
        };
        let out_long = match run_ess_asis(&model, &cfg_long) {
            EssAsisRunOutcome::Sampled(o) => o,
            other @ (EssAsisRunOutcome::DeclinedInWarmup { .. }
            | EssAsisRunOutcome::ProductionFailed { .. }) => {
                panic!("expected Sampled for long run, got {other:?}")
            }
        };
        assert!(out_short.warmup_probe.decided_in_warmup);
        assert!(out_long.warmup_probe.decided_in_warmup);
        assert_eq!(out_short.warmup_probe, out_long.warmup_probe);
        // Frozen RAM proposal Cholesky factors must be bit-for-bit identical regardless of
        // production draw count, and prefix of production draws must be bit-for-bit identical.
        assert_eq!(out_short.frozen_ram_c_s_chol, out_long.frozen_ram_c_s_chol);
        assert_eq!(
            out_short.frozen_ram_nc_s_chol,
            out_long.frozen_ram_nc_s_chol
        );
        for c in 0..2 {
            assert_eq!(out_short.chains[c][..10], out_long.chains[c][..10]);
        }
        assert!(out_long.exact_log_z().is_none());
        assert_eq!(out_long.n_grad_evals, 0);
    }

    struct CountingModel<M> {
        inner: M,
        chol_calls: AtomicU64,
        lik_calls: AtomicU64,
    }

    impl<M> CountingModel<M> {
        fn new(inner: M) -> Self {
            Self {
                inner,
                chol_calls: AtomicU64::new(0),
                lik_calls: AtomicU64::new(0),
            }
        }

        fn total_calls(&self) -> u64 {
            self.chol_calls.load(Ordering::Acquire) + self.lik_calls.load(Ordering::Acquire)
        }
    }

    impl<M: GaussianPriorLatentModel> GaussianPriorLatentModel for CountingModel<M> {
        fn phi_dim(&self) -> usize {
            self.inner.phi_dim()
        }
        fn latent_dim(&self) -> usize {
            self.inner.latent_dim()
        }
        fn initial_phi(&self, out: &mut [f64]) {
            self.inner.initial_phi(out);
        }
        fn log_prior_phi(&self, phi: &[f64]) -> f64 {
            self.inner.log_prior_phi(phi)
        }
        fn prior_mean(&self, phi: &[f64], out: &mut [f64]) {
            self.inner.prior_mean(phi, out);
        }
        fn prior_cov(&self, phi: &[f64], out: &mut [f64]) -> bool {
            self.inner.prior_cov(phi, out)
        }
        fn prior_chol(&self, phi: &[f64], out: &mut [f64]) -> bool {
            self.chol_calls.fetch_add(1, Ordering::AcqRel);
            self.inner.prior_chol(phi, out)
        }
        fn log_likelihood(&self, phi: &[f64], f: &[f64]) -> f64 {
            self.lik_calls.fetch_add(1, Ordering::AcqRel);
            self.inner.log_likelihood(phi, f)
        }
        fn likelihood_depends_on_phi(&self) -> bool {
            self.inner.likelihood_depends_on_phi()
        }
        fn to_reported_params(&self, phi: &[f64], f: &[f64], out: &mut [f64]) {
            self.inner.to_reported_params(phi, f, out);
        }
    }

    #[test]
    fn ess_asis_enforces_hard_eval_budget_in_serial_and_parallel() {
        for parallel in [false, true] {
            for cap in [68_u64, 120, 250] {
                let model = CountingModel::new(SimpleGaussianTestModel {
                    n: 6,
                    y: vec![0.3, -0.5, 0.8, -0.2, 0.1, -0.4],
                });
                let cfg = EssAsisConfig {
                    n_chains: 4,
                    n_warmup: 100,
                    n_draws: 100,
                    seed: 42,
                    parallel_chains: parallel,
                    max_evals: Some(cap),
                    ..EssAsisConfig::default()
                };
                match run_ess_asis(&model, &cfg) {
                    EssAsisRunOutcome::DeclinedInWarmup {
                        reason: EssAsisDeclineReason::BudgetOrDeadlineExhausted,
                        warmup_evals,
                        ..
                    } => {
                        let actual = model.total_calls();
                        assert!(
                            actual <= cap,
                            "parallel={parallel} cap={cap}: actual evals {actual} exceeded cap"
                        );
                        assert_eq!(warmup_evals, actual);
                    }
                    other => panic!(
                        "parallel={parallel} cap={cap}: expected BudgetOrDeadlineExhausted decline, got {other:?}"
                    ),
                }
            }
        }
    }

    /// Passes warmup cleanly, then returns `-inf` on all subsequent likelihood calls so
    /// production ESS hits `BracketExhausted` after `max_shrink_iters` contractions.
    struct ProductionExhaustingModel {
        inner: SimpleGaussianTestModel,
        lik_calls: AtomicU64,
        chol_calls: AtomicU64,
        fail_after_lik_calls: u64,
    }

    impl GaussianPriorLatentModel for ProductionExhaustingModel {
        fn phi_dim(&self) -> usize {
            self.inner.phi_dim()
        }
        fn latent_dim(&self) -> usize {
            self.inner.latent_dim()
        }
        fn initial_phi(&self, out: &mut [f64]) {
            self.inner.initial_phi(out);
        }
        fn log_prior_phi(&self, phi: &[f64]) -> f64 {
            self.inner.log_prior_phi(phi)
        }
        fn prior_mean(&self, phi: &[f64], out: &mut [f64]) {
            self.inner.prior_mean(phi, out);
        }
        fn prior_cov(&self, phi: &[f64], out: &mut [f64]) -> bool {
            self.inner.prior_cov(phi, out)
        }
        fn prior_chol(&self, phi: &[f64], out: &mut [f64]) -> bool {
            self.chol_calls.fetch_add(1, Ordering::AcqRel);
            self.inner.prior_chol(phi, out)
        }
        fn log_likelihood(&self, phi: &[f64], f: &[f64]) -> f64 {
            let n = self.lik_calls.fetch_add(1, Ordering::AcqRel);
            if n >= self.fail_after_lik_calls {
                f64::NEG_INFINITY
            } else {
                self.inner.log_likelihood(phi, f)
            }
        }
        fn likelihood_depends_on_phi(&self) -> bool {
            self.inner.likelihood_depends_on_phi()
        }
        fn to_reported_params(&self, phi: &[f64], f: &[f64], out: &mut [f64]) {
            self.inner.to_reported_params(phi, f, out);
        }
    }

    #[test]
    fn production_bracket_exhausted_returns_production_failed_and_accounts_all_contractions() {
        let base = SimpleGaussianTestModel {
            n: 6,
            y: vec![0.3, -0.5, 0.8, -0.2, 0.1, -0.4],
        };
        let base_cfg = EssAsisConfig {
            n_chains: 1,
            n_warmup: 60,
            n_draws: 20,
            max_shrink_iters: 24,
            seed: 99,
            parallel_chains: false,
            ..EssAsisConfig::default()
        };
        // First measure exact warmup likelihood calls on the unperturbed model.
        let warmup_lik_exact = match run_ess_asis(&base, &base_cfg) {
            EssAsisRunOutcome::Sampled(o) => o.warmup_lik_evals,
            other => panic!("expected baseline Sampled, got {other:?}"),
        };

        // Now trigger `-inf` right as production begins so ESS hits `BracketExhausted`.
        let model = ProductionExhaustingModel {
            inner: base,
            lik_calls: AtomicU64::new(0),
            chol_calls: AtomicU64::new(0),
            fail_after_lik_calls: warmup_lik_exact,
        };
        match run_ess_asis(&model, &base_cfg) {
            EssAsisRunOutcome::ProductionFailed {
                reason: EssAsisDeclineReason::EssBracketExhausted,
                warmup_probe,
                warmup_evals,
                prod_evals,
                ..
            } => {
                assert!(warmup_probe.decided_in_warmup);
                assert!(warmup_probe.passed);
                assert!(
                    prod_evals >= 24,
                    "all 24 failed bracket contraction evals must be charged, got {prod_evals}"
                );
                let actual = model.lik_calls.load(Ordering::Acquire)
                    + model.chol_calls.load(Ordering::Acquire);
                assert_eq!(
                    warmup_evals + prod_evals,
                    actual,
                    "total accounted evals must exactly match actual model evaluations"
                );
            }
            other => panic!("expected ProductionFailed(EssBracketExhausted), got {other:?}"),
        }
    }

    #[test]
    fn default_config_uses_multi_step_ess_for_latent_gp_mixing() {
        let cfg = EssAsisConfig::default();
        assert!(
            cfg.n_f_steps >= 8,
            "EssAsisConfig::default().n_f_steps must be >= 8 to prevent latent GP undermixing, got {}",
            cfg.n_f_steps
        );
        assert_eq!(cfg.n_f_steps, 16);
    }
}
