//! Explicit [`OutputContract::IntegralEstimate`] engine with frozen two-round defensive
//! digital-shift RQMC + antithetic reflection and exact factorized non-Gaussian leaf lifting
//! (`FactorizedLiftAndFrozenIsV06.lean`, Astra §2.2–§2.3).
//!
//! Strictly enforces `numenomics_kernels::v06_checkers::v06_output_contract_allows_rqmc`:
//! [`OutputContract::IndependentBatch`] (`tag = 0`) is always rejected before any RQMC or
//! antithetic draw is produced.

use core::marker::PhantomData;
use core::mem::size_of;
use core::ops::Deref;
use std::borrow::Cow;
use std::sync::OnceLock;

use numenomics_core::oracle::{
    AbsoluteEvidence, ExactNorm, ExactProof, NormGuard, NormTag, NormalizationProvenance,
    RelativeLogZ, UpToConstant,
};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_add_exp, log_sum_exp, normal_quantile};
use numenomics_diag::ess::bulk_ess;
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use numenomics_kernels::v06_checkers::{
    v06_defensive_alpha_bps_valid, v06_output_contract_allows_rqmc, v06_sobol_digital_shift_xor,
};
use serde::{Deserialize, Serialize};

use crate::cascade::engine::OutputContract;
use crate::error::VNextError;
use crate::linalg;
use crate::num::{kish_ess, normalize_log_weights, variance};
use crate::par;
use crate::sampling::{self, StreamTag};
use crate::target::{Target, TargetNormRef};
use crate::tce::polish::chi2_over_nu_quantile;

/// Minimum allowed defensive mixture weight in basis points (`2% = 200 bps`).
pub const MIN_DEFENSIVE_ALPHA_BPS: u32 = 200;
/// Maximum bridge/RQMC Monte Carlo standard error (`MCSE < 0.3`) for a published absolute
/// `log Z` estimate to be classified [`LogZReliability::Reliable`] (Micaletto & Vehtari,
/// arXiv:2508.14487; issue #317).
///
/// Estimates with `!mcse.is_finite() || mcse < 0.0 || mcse >= 0.3` are classified
/// [`LogZReliability::Unreliable`] and withhold [`IntegralEstimateSummary::absolute_log_z_hat`].
pub const LOG_Z_MCSE_RELIABILITY_THRESHOLD: f64 = 0.3;
/// Degrees of freedom for the defensive heavy-tail Student-t component.
const DEFENSIVE_DF: f64 = 3.0;
/// Scale inflation multiplier for the defensive Student-t component.
const DEFENSIVE_SCALE: f64 = 2.5;
/// Number of independent digital-shift RQMC replicates in Round 2.
pub const DEFAULT_N_REPLICATES: usize = 8;

/// Typed reliability classification for a published `log Z` estimate gated by
/// [`LOG_Z_MCSE_RELIABILITY_THRESHOLD`] (`MCSE < 0.3`, issue #317).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogZReliability {
    /// Finite non-negative `log_z_mcse < 0.3`: absolute `log Z` passes the reliability gate.
    Reliable,
    /// Non-finite, negative, or `log_z_mcse >= 0.3`: absolute `log Z` is withheld (`None`).
    #[default]
    Unreliable,
}

impl LogZReliability {
    /// Classify a `log_z_mcse` value against [`LOG_Z_MCSE_RELIABILITY_THRESHOLD`] (`< 0.3`).
    #[inline]
    #[must_use]
    pub fn from_mcse(log_z_mcse: f64) -> Self {
        if log_z_mcse.is_finite() && (0.0..LOG_Z_MCSE_RELIABILITY_THRESHOLD).contains(&log_z_mcse) {
            Self::Reliable
        } else {
            Self::Unreliable
        }
    }

    /// Returns `true` iff this status is [`Self::Reliable`].
    #[inline]
    #[must_use]
    pub const fn is_reliable(self) -> bool {
        matches!(self, Self::Reliable)
    }
}

/// Numeric contract tag passed to `v06_output_contract_allows_rqmc`.
#[must_use]
pub const fn output_contract_tag(contract: OutputContract) -> u32 {
    match contract {
        OutputContract::IndependentBatch => 0,
        OutputContract::IntegralEstimate => 1,
    }
}

/// Summary of a frozen two-round [`OutputContract::IntegralEstimate`] run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegralEstimateSummary {
    /// Target normalization provenance reported by the wrapped [`Target`].
    pub normalization_provenance: NormalizationProvenance,
    /// `true` iff `normalization_provenance == NormalizationProvenance::Exact` and
    /// `log_z_hat` is on an absolute log-evidence scale rather than a relative/unnormalized integral.
    pub is_absolute_evidence: bool,
    /// Reliability classification gated by [`LOG_Z_MCSE_RELIABILITY_THRESHOLD`] (`MCSE < 0.3`,
    /// issue #317). When [`LogZReliability::Unreliable`], [`Self::absolute_log_z_hat`] is withheld.
    #[serde(default)]
    pub log_z_reliability: LogZReliability,
    /// Published absolute log-evidence estimate (`Some(log_z_hat)` iff
    /// `is_absolute_evidence && log_z_reliability == LogZReliability::Reliable`).
    pub absolute_log_z_hat: Option<f64>,
    /// Certified zero-slack lower bound `log Z_lb <= log Z_full` when proven by 1D collapsed-core
    /// outward-rounded enclosure (`CollapsedCoreEvidence.enclosure_sound`), `None` otherwise.
    #[serde(default)]
    pub log_z_lb: Option<f64>,
    /// Certified zero-slack upper bound `log Z_full <= log Z_ub` when proven by 1D collapsed-core
    /// outward-rounded enclosure (`CollapsedCoreEvidence.enclosure_sound`), `None` otherwise.
    #[serde(default)]
    pub log_z_ub: Option<f64>,
    /// Log-integral estimate of the raw target density (`ln(mean_r Z_r)` unbiased in `Z` for
    /// standalone RQMC importance sampling, or cross-fitted log-scale Meng–Wong bridge estimate
    /// `0.5 * (c_0 + c_1)` — geometric mean in `Z`, not finite-sample unbiased in `Z` — when
    /// MCMC chains are supplied).
    pub log_z_hat: f64,
    /// Monte Carlo standard error of `log_z_hat` (replicate delta-method SE for standalone RQMC
    /// importance sampling, or autocorrelation-aware, correlation-safe cross-fit bridge SE when
    /// MCMC chains are supplied).
    pub log_z_mcse: f64,
    /// Grand mean estimate across independent replicates (in original coordinates when mapped).
    pub mean_estimate: Vec<f64>,
    /// Honest replicate-level MCSE `std(mean_r) / sqrt(R_0)`.
    pub mean_mcse: Vec<f64>,
    /// Grand second-moment estimate `E[x_j^2]` across independent replicates (in original coordinates when mapped).
    pub second_moment_estimate: Vec<f64>,
    /// Combined Kish ESS across all Round-2 draws.
    pub kish_ess: f64,
    /// Combined Paper-14 HZ-PSIS Pareto `k_hat` across all Round-2 log-weights.
    pub psis_khat: f64,
    /// Frozen defensive mixture weight `alpha` chosen in Round 1.
    pub defensive_alpha: f64,
    /// Number of independent Round-2 replicates `R_0`.
    pub n_replicates: usize,
    /// Total points (including antithetic pairs) per replicate `M`.
    pub points_per_replicate: usize,
    /// Total target evaluations consumed across Round 1 and Round 2.
    pub total_evals: u64,
}

impl IntegralEstimateSummary {
    /// Returns the published absolute `log Z` estimate iff target normalization is
    /// [`NormalizationProvenance::Exact`] and `log_z_reliability == LogZReliability::Reliable`
    /// (`MCSE < 0.3`).
    #[inline]
    #[must_use]
    pub const fn reliable_log_z(&self) -> Option<f64> {
        if self.is_absolute_evidence && self.log_z_reliability.is_reliable() {
            self.absolute_log_z_hat
        } else {
            None
        }
    }
}

/// Zero-overhead typestate wrapper around [`IntegralEstimateSummary`] carrying compile-time
/// normalization tag `N: NormTag`.
///
/// - [`ExactIntegralEstimate`] (`TaggedIntegralEstimate<ExactNorm>`): structurally guarantees
///   `is_absolute_evidence == true` and exposes [`Self::absolute_evidence`].
/// - [`RelativeIntegralEstimate`] (`TaggedIntegralEstimate<UpToConstant>`): structurally
///   guarantees `is_absolute_evidence == false` and exposes [`Self::relative_log_z`].
///
/// Calling [`ExactIntegralEstimate::absolute_evidence`] on a [`RelativeIntegralEstimate`] is
/// rejected at compile time:
///
/// ```compile_fail,E0599
/// use numenomics_cascade::cascade::engine::integral_estimate::{
///     run_cross_fit_bridge_relative, RelativeIntegralEstimate,
/// };
/// use numenomics_cascade::cascade::engine::OutputContract;
/// use numenomics_cascade::target::FnTarget;
/// use numenomics_core::oracle::NormGuard;
///
/// let target = FnTarget::new(
///     1,
///     |x| -0.5 * x[0] * x[0],
///     |x, g| { g[0] = -x[0]; -0.5 * x[0] * x[0] },
/// );
/// let chains = vec![vec![vec![0.0]; 16]; 2];
/// let rel: RelativeIntegralEstimate = run_cross_fit_bridge_relative(
///     NormGuard::up_to_constant(&target),
///     &chains,
///     OutputContract::IntegralEstimate,
///     1,
///     256,
/// ).unwrap();
/// // Compile error: no `absolute_evidence` method on `RelativeIntegralEstimate`.
/// let _abs = rel.absolute_evidence();
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct TaggedIntegralEstimate<N: NormTag> {
    summary: IntegralEstimateSummary,
    proof: N::Proof,
    _tag: PhantomData<N>,
}

/// Exact-normalized integral estimate (`is_absolute_evidence == true` structurally guaranteed).
pub type ExactIntegralEstimate = TaggedIntegralEstimate<ExactNorm>;

/// Relative / up-to-constant integral estimate (`is_absolute_evidence == false` structurally guaranteed).
pub type RelativeIntegralEstimate = TaggedIntegralEstimate<UpToConstant>;

impl<N: NormTag> TaggedIntegralEstimate<N> {
    #[inline]
    fn from_proof(proof: N::Proof, summary: IntegralEstimateSummary) -> Self {
        Self {
            summary,
            proof,
            _tag: PhantomData,
        }
    }

    /// Borrow the underlying [`IntegralEstimateSummary`].
    #[inline]
    #[must_use]
    pub const fn summary(&self) -> &IntegralEstimateSummary {
        &self.summary
    }

    /// Unwrap into the untagged [`IntegralEstimateSummary`].
    #[inline]
    #[must_use]
    pub fn into_summary(self) -> IntegralEstimateSummary {
        self.summary
    }

    /// Compile-time constant indicating whether this estimate was produced under [`ExactNorm`].
    #[inline]
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        N::IS_EXACT
    }
}

impl<N: NormTag> Deref for TaggedIntegralEstimate<N> {
    type Target = IntegralEstimateSummary;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.summary
    }
}

impl ExactIntegralEstimate {
    /// Extract the compile-time-proven [`AbsoluteEvidence`] (`TaggedLogZ<ExactNorm>`).
    #[inline]
    #[must_use]
    pub const fn absolute_evidence(&self) -> AbsoluteEvidence {
        AbsoluteEvidence::from_proof(self.proof, self.summary.log_z_hat, self.summary.log_z_mcse)
    }

    /// Extract [`AbsoluteEvidence`] iff `log_z_reliability == LogZReliability::Reliable`
    /// (`MCSE < 0.3`).
    #[inline]
    #[must_use]
    pub const fn reliable_absolute_evidence(&self) -> Option<AbsoluteEvidence> {
        if self.summary.log_z_reliability.is_reliable() {
            Some(self.absolute_evidence())
        } else {
            None
        }
    }

    /// Soundly weaken this exact estimate into a [`RelativeIntegralEstimate`].
    #[inline]
    #[must_use]
    pub fn into_relative(mut self) -> RelativeIntegralEstimate {
        self.summary.is_absolute_evidence = false;
        self.summary.absolute_log_z_hat = None;
        TaggedIntegralEstimate {
            summary: self.summary,
            proof: (),
            _tag: PhantomData,
        }
    }
}

impl RelativeIntegralEstimate {
    /// Extract the relative log-integral estimate [`RelativeLogZ`] (`TaggedLogZ<UpToConstant>`).
    #[inline]
    #[must_use]
    pub const fn relative_log_z(&self) -> RelativeLogZ {
        RelativeLogZ::new(self.summary.log_z_hat, self.summary.log_z_mcse)
    }
}

const _: () = {
    assert!(size_of::<ExactProof>() == 0);
    assert!(size_of::<ExactIntegralEstimate>() == size_of::<IntegralEstimateSummary>());
    assert!(size_of::<RelativeIntegralEstimate>() == size_of::<IntegralEstimateSummary>());
};

/// Candidate leaf block passed to [`eval_factorized_leaf_lift`].
#[derive(Clone, Debug)]
pub struct LeafBlockCandidates<'a> {
    /// Candidate leaf vectors `z_{j, 0..K_j}`.
    pub candidates: &'a [Vec<f64>],
    /// Exact log importance weights `ln(f_j(u, z_{ji}) / r_j(z_{ji} | u))`.
    pub log_weights: &'a [f64],
}

/// Result of exact factorized non-Gaussian leaf lifting at a single core draw `u`.
#[derive(Clone, Debug, PartialEq)]
pub struct FactorizedLeafLift {
    /// One selected candidate per leaf block `j`.
    pub selected_leaves: Vec<Vec<f64>>,
    /// Index of the selected candidate within each block `j`.
    pub selected_indices: Vec<usize>,
    /// Unbiased per-block integral estimates `I_hat_j = (1 / K_j) * sum_i w_{ji}`.
    pub block_integral_estimates: Vec<f64>,
    /// Exact outer importance weight `A = (g(u) / q_U(u)) * prod_j I_hat_j` (zero-sum safe).
    pub outer_weight: f64,
    /// Log outer importance weight (`-inf` when `outer_weight == 0.0`).
    pub log_outer_weight: f64,
}

/// Exact factorized non-Gaussian leaf lifting (`FactorizedLiftAndFrozenIsV06.lean`, Astra §2.2).
///
/// Accumulates block log-estimates directly in log space so extreme positive/negative log-weights
/// (e.g. `[800.0, -800.0]`) cancel exactly without intermediate linear overflow/underflow.
/// Returns `None` on invalid block dimensions, `NaN`, or `+inf` overflow; returns
/// `outer_weight = 0.0, log_outer_weight = -inf` only for genuine zero mass.
#[must_use]
pub fn eval_factorized_leaf_lift(
    log_g_over_q_u: f64,
    blocks: &[LeafBlockCandidates<'_>],
    rng: &mut Substream,
) -> Option<FactorizedLeafLift> {
    if log_g_over_q_u.is_nan() || log_g_over_q_u == f64::INFINITY {
        return None;
    }
    let mut selected_leaves = Vec::with_capacity(blocks.len());
    let mut selected_indices = Vec::with_capacity(blocks.len());
    let mut block_integral_estimates = Vec::with_capacity(blocks.len());
    let mut log_prod_i_hat = 0.0_f64;
    let mut zero_block = log_g_over_q_u == f64::NEG_INFINITY;

    for block in blocks {
        let k = block.candidates.len();
        if k == 0 || k != block.log_weights.len() {
            return None;
        }
        if block
            .log_weights
            .iter()
            .any(|w| w.is_nan() || *w == f64::INFINITY)
        {
            return None;
        }
        let lse = log_sum_exp(block.log_weights);
        if lse.is_nan() || lse == f64::INFINITY {
            return None;
        }
        if lse == f64::NEG_INFINITY {
            zero_block = true;
            block_integral_estimates.push(0.0);
            selected_indices.push(0);
            selected_leaves.push(block.candidates[0].clone());
            continue;
        }
        let log_i_hat = lse - (k as f64).ln();
        let i_hat = log_i_hat.exp();
        // Accumulate strictly in log space so `[800.0, -800.0]` yields `0.0` (`exp(0) == 1.0`).
        log_prod_i_hat += log_i_hat;
        let probs = normalize_log_weights(block.log_weights);
        let chosen = sampling::categorical(rng, &probs);
        block_integral_estimates.push(i_hat);
        selected_indices.push(chosen);
        selected_leaves.push(block.candidates[chosen].clone());
    }

    let (log_outer_weight, outer_weight) = if zero_block {
        (f64::NEG_INFINITY, 0.0)
    } else {
        let lo = log_g_over_q_u + log_prod_i_hat;
        if lo.is_nan() || lo == f64::INFINITY {
            return None;
        }
        if lo == f64::NEG_INFINITY {
            (f64::NEG_INFINITY, 0.0)
        } else {
            (lo, lo.exp())
        }
    };

    Some(FactorizedLeafLift {
        selected_leaves,
        selected_indices,
        block_integral_estimates,
        outer_weight,
        log_outer_weight,
    })
}

/// Scale factor representation of [`FrozenDefensiveProposal`]: `O(D)` diagonal or `O(D^2)` dense
/// lower triangular (`DiagonalChartAndRqmc.lean`: `diagonal_cholesky_sqrt`).
#[derive(Clone, Debug)]
enum ProposalScale {
    /// Strictly diagonal Cholesky factor `L = diag(scale)`.
    Diag(Vec<f64>),
    /// Dense lower-triangular Cholesky factor `L` (row-major `d x d`).
    Dense(Vec<f64>),
}

impl ProposalScale {
    /// Scale factor applied to diagonal or dense Cholesky factor.
    fn scaled(&self, factor: f64) -> Self {
        match self {
            Self::Diag(s) => Self::Diag(s.iter().map(|v| v * factor).collect()),
            Self::Dense(chol) => Self::Dense(chol.iter().map(|v| v * factor).collect()),
        }
    }

    /// Log determinant of `L` (`sum_i ln L_ii`).
    fn log_det(&self, dim: usize) -> f64 {
        match self {
            Self::Diag(s) => s.iter().map(|v| v.ln()).sum::<f64>(),
            Self::Dense(chol) => linalg::chol_log_det(chol, dim) * 0.5,
        }
    }

    /// Compute `||L^{-1} (x - mu)||^2`.
    fn whitened_norm_sq(&self, dim: usize, mu: &[f64], x: &[f64]) -> f64 {
        match self {
            Self::Diag(s) => {
                let mut acc = 0.0_f64;
                for ((&xi, &mi), &si) in x.iter().zip(mu).zip(s) {
                    let z = (xi - mi) / si;
                    acc += z * z;
                }
                acc
            }
            Self::Dense(chol) => {
                let mut diff: Vec<f64> = x.iter().zip(mu).map(|(a, b)| a - b).collect();
                linalg::solve_lower(chol, dim, &mut diff);
                simd::dot(&diff, &diff)
            }
        }
    }

    #[inline]
    fn mul_lower_into(&self, dim: usize, eps: &[f64], delta: &mut [f64]) {
        match self {
            Self::Diag(s) => {
                for ((d, &si), &ei) in delta.iter_mut().zip(s).zip(eps) {
                    *d = si * ei;
                }
            }
            Self::Dense(chol) => linalg::mul_lower_into(chol, dim, eps, delta),
        }
    }
}

/// Frozen defensive mixture proposal `(1 - alpha) N(mu, L L^T) + alpha t_3(mu, c^2 L L^T)`.
#[derive(Clone, Debug)]
struct FrozenDefensiveProposal {
    dim: usize,
    mu: Vec<f64>,
    scale: ProposalScale,
    log_det_chol: f64,
    alpha: f64,
    log_one_minus_alpha: f64,
    log_alpha: f64,
    t_norm_const: f64,
}

impl FrozenDefensiveProposal {
    fn from_mu_scale(mu: Vec<f64>, scale: ProposalScale, alpha: f64) -> Result<Self, VNextError> {
        let dim = mu.len();
        let log_det_chol = scale.log_det(dim);
        if !log_det_chol.is_finite() {
            return Err(VNextError::Numerical("non-finite proposal log_det".into()));
        }
        let df = DEFENSIVE_DF;
        let log_det_def = log_det_chol + (dim as f64) * DEFENSIVE_SCALE.ln();
        let t_norm_const = lgamma(0.5 * (df + dim as f64))
            - lgamma(0.5 * df)
            - 0.5 * (dim as f64) * (df * core::f64::consts::PI).ln()
            - log_det_def;
        Ok(Self {
            dim,
            mu,
            scale,
            log_det_chol,
            alpha,
            log_one_minus_alpha: (1.0 - alpha).ln(),
            log_alpha: alpha.ln(),
            t_norm_const,
        })
    }

    #[inline]
    fn mul_lower_into(&self, eps: &[f64], delta: &mut [f64]) {
        self.scale.mul_lower_into(self.dim, eps, delta);
    }

    /// Log proposal density for a displacement `delta = L * (scale * eps)` where
    /// `eps_norm_sq = ||eps||^2` and `scale = 1.0` (core Gaussian) or `c / sqrt(s)` (defensive t).
    #[inline]
    fn log_pdf_from_whitened(&self, whitened_norm_sq: f64) -> f64 {
        let log_core =
            -(self.dim as f64) * HALF_LN_2PI - self.log_det_chol - 0.5 * whitened_norm_sq;
        let log_def = self.t_norm_const
            - 0.5
                * (DEFENSIVE_DF + self.dim as f64)
                * (whitened_norm_sq / (DEFENSIVE_DF * DEFENSIVE_SCALE * DEFENSIVE_SCALE)).ln_1p();
        log_add_exp(
            self.log_one_minus_alpha + log_core,
            self.log_alpha + log_def,
        )
    }

    /// Exact log proposal density at an arbitrary point `x`.
    #[inline]
    fn log_density(&self, x: &[f64]) -> f64 {
        let r2 = self.scale.whitened_norm_sq(self.dim, &self.mu, x);
        self.log_pdf_from_whitened(r2)
    }
}

/// Multivariate Student-t component `t_df(mu, L L^T)` used inside two-component bridge mixtures.
#[derive(Clone, Debug)]
struct StudentTComponent {
    dim: usize,
    mu: Vec<f64>,
    scale: ProposalScale,
    df: f64,
    log_norm: f64,
}

impl StudentTComponent {
    fn from_mu_scale(mu: Vec<f64>, scale: ProposalScale, df: f64) -> Result<Self, VNextError> {
        let dim = mu.len();
        let log_det_chol = scale.log_det(dim);
        if !log_det_chol.is_finite() {
            return Err(VNextError::Numerical("non-finite Student-t log_det".into()));
        }
        let log_norm = lgamma(0.5 * (df + dim as f64))
            - lgamma(0.5 * df)
            - 0.5 * (dim as f64) * (df * core::f64::consts::PI).ln()
            - log_det_chol;
        Ok(Self {
            dim,
            mu,
            scale,
            df,
            log_norm,
        })
    }

    #[inline]
    fn log_density(&self, x: &[f64]) -> f64 {
        let r2 = self.scale.whitened_norm_sq(self.dim, &self.mu, x);
        self.log_norm - 0.5 * (self.df + self.dim as f64) * (r2 / self.df).ln_1p()
    }
}

/// Frozen bridge-sampling proposal fitted strictly on one cross-fit training half
/// (`CrossFitBridgeAndImhThin.lean`: `two_component_mixture_valid`).
#[derive(Clone, Debug)]
enum BridgeProposal {
    /// Single defensive Gaussian + Student-t_3 mixture (optimal for unimodal / near-Gaussian targets).
    Single(FrozenDefensiveProposal),
    /// Exact normalized 2-component Student-t_5 mixture `w1 * c1 + (1 - w1) * c2` (captures
    /// heteroscedastic funnel necks + mouths or two-cluster geometries).
    TwoMix {
        w1: f64,
        log_w1: f64,
        log_w2: f64,
        c1: StudentTComponent,
        c2: StudentTComponent,
    },
}

impl BridgeProposal {
    fn dim(&self) -> usize {
        match self {
            Self::Single(p) => p.dim,
            Self::TwoMix { c1, .. } => c1.dim,
        }
    }

    fn defensive_alpha(&self) -> f64 {
        match self {
            Self::Single(p) => p.alpha,
            Self::TwoMix { w1, .. } => w1.min(1.0 - *w1),
        }
    }

    #[inline]
    fn log_density(&self, x: &[f64]) -> f64 {
        match self {
            Self::Single(p) => p.log_density(x),
            Self::TwoMix {
                log_w1,
                log_w2,
                c1,
                c2,
                ..
            } => log_add_exp(*log_w1 + c1.log_density(x), *log_w2 + c2.log_density(x)),
        }
    }
}

/// Number of Sobol dimensions cached once in [`SOBOL_DIR_CACHE`] (`D = 2048` + 2 auxiliary dims).
const SOBOL_CACHE_DIMS: usize = 2050;

/// Cached primitive-polynomial Sobol direction vectors (built once via fast GF(2) primitivity).
static SOBOL_DIR_CACHE: OnceLock<Vec<[u32; 32]>> = OnceLock::new();

/// 32-bit Sobol direction-number table with exact primitive-polynomial generation over `GF(2)`.
struct SobolNet {
    /// `dirs[dim][bit]` for `dim in 0..total_dim`, `bit in 0..32`.
    dirs: Cow<'static, [[u32; 32]]>,
}

impl SobolNet {
    fn new(total_dim: usize) -> Self {
        let cached = SOBOL_DIR_CACHE.get_or_init(|| Self::build_dirs(SOBOL_CACHE_DIMS));
        if total_dim <= cached.len() {
            Self {
                dirs: Cow::Borrowed(&cached[..total_dim]),
            }
        } else {
            Self {
                dirs: Cow::Owned(Self::build_dirs(total_dim)),
            }
        }
    }

    fn build_dirs(total_dim: usize) -> Vec<[u32; 32]> {
        let mut dirs = Vec::with_capacity(total_dim);
        // Dimension 0: van der Corput base 2.
        let mut v0 = [0u32; 32];
        for (bit, slot) in v0.iter_mut().enumerate() {
            *slot = 1u32 << (31 - bit);
        }
        if total_dim > 0 {
            dirs.push(v0);
        }

        // Standard Bratley & Fox / Joe & Kuo primitive polynomials & initial direction numbers.
        const PRESETS: &[(u32, u32, &[u32])] = &[
            (1, 0, &[1]),
            (2, 1, &[1, 3]),
            (3, 1, &[1, 3, 1]),
            (3, 2, &[1, 1, 1]),
            (4, 1, &[1, 1, 3, 3]),
            (4, 4, &[1, 3, 5, 13]),
            (5, 2, &[1, 1, 5, 5, 17]),
            (5, 4, &[1, 1, 5, 5, 5]),
            (5, 7, &[1, 1, 7, 11, 19]),
            (5, 11, &[1, 1, 5, 1, 1]),
            (5, 13, &[1, 1, 1, 3, 11]),
            (5, 14, &[1, 3, 5, 5, 31]),
        ];

        let mut next_deg = 6u32;
        let mut next_a = 1u32;
        let mut prime_factors = Self::distinct_prime_factors((1u64 << next_deg) - 1);
        let mut init_m_buf = [1u32; 32];
        for d in 1..total_dim {
            if let Some(&(s, a, init_m)) = PRESETS.get(d - 1) {
                dirs.push(Self::build_dir(s, a, init_m));
            } else {
                // Find next primitive polynomial over GF(2) (exact order via fast Rabin + prime factors).
                let (s, a) =
                    Self::next_primitive_poly(&mut next_deg, &mut next_a, &mut prime_factors);
                init_m_buf[..s as usize].fill(1);
                dirs.push(Self::build_dir(s, a, &init_m_buf[..s as usize]));
            }
        }
        dirs
    }

    fn build_dir(s: u32, a: u32, init_m: &[u32]) -> [u32; 32] {
        let su = s as usize;
        let mut v = [0u32; 32];
        for i in 0..su {
            v[i] = init_m[i] << (31 - i);
        }
        for i in su..32 {
            let mut val = v[i - su] ^ (v[i - su] >> su);
            for k in 1..su {
                if ((a >> (su - 1 - k)) & 1) != 0 {
                    val ^= v[i - k];
                }
            }
            v[i] = val;
        }
        v
    }

    /// Distinct prime factors of `n` (called once per degree `s`, e.g., `2^s - 1`).
    fn distinct_prime_factors(mut n: u64) -> Vec<u64> {
        let mut out = Vec::new();
        let mut f = 2u64;
        while f * f <= n {
            if n.is_multiple_of(f) {
                out.push(f);
                while n.is_multiple_of(f) {
                    n /= f;
                }
            }
            f += if f == 2 { 1 } else { 2 };
        }
        if n > 1 {
            out.push(n);
        }
        out
    }

    /// Multiply `a * b mod poly` in `GF(2)[x]` for `a, b < 2^deg`.
    #[inline]
    fn poly_mul_mod_gf2(mut a: u64, mut b: u64, poly: u64, deg: u32) -> u64 {
        let mut res = 0u64;
        let top = 1u64 << deg;
        while b != 0 {
            if (b & 1) != 0 {
                res ^= a;
            }
            a <<= 1;
            if (a & top) != 0 {
                a ^= poly;
            }
            b >>= 1;
        }
        res
    }

    /// Compute `x^exp mod poly` in `GF(2)[x]` via binary exponentiation.
    #[inline]
    fn x_pow_mod_gf2(mut exp: u64, poly: u64, deg: u32) -> u64 {
        let mut base = 2u64; // polynomial `x`
        let mut res = 1u64;
        while exp != 0 {
            if (exp & 1) != 0 {
                res = Self::poly_mul_mod_gf2(res, base, poly, deg);
            }
            base = Self::poly_mul_mod_gf2(base, base, poly, deg);
            exp >>= 1;
        }
        res
    }

    /// Exact primitivity (and irreducibility) test over `GF(2)` for `poly` of degree `s >= 2`
    /// with `poly(0) = 1`: `x^(2^s) ≡ x (mod poly)` and `x^((2^s - 1)/p) ≢ 1 (mod poly)` for
    /// every prime `p | (2^s - 1)`. Since `(2^d1 - 1)(2^d2 - 1) < 2^(d1+d2) - 1`, full order
    /// `2^s - 1` automatically forces irreducibility.
    #[inline]
    fn is_primitive_gf2(poly: u64, deg: u32, order: u64, prime_factors: &[u64]) -> bool {
        // Compute `x^(2^deg) mod poly` via `deg` repeated squarings.
        let mut x_pow = 2u64;
        for _ in 0..deg {
            x_pow = Self::poly_mul_mod_gf2(x_pow, x_pow, poly, deg);
        }
        if x_pow != 2 {
            return false;
        }
        for &p in prime_factors {
            if Self::x_pow_mod_gf2(order / p, poly, deg) == 1 {
                return false;
            }
        }
        true
    }

    fn next_primitive_poly(deg: &mut u32, a: &mut u32, prime_factors: &mut Vec<u64>) -> (u32, u32) {
        loop {
            let s = *deg;
            let limit = 1u32 << (s - 1);
            let order = (1u64 << s) - 1;
            while *a < limit {
                let cur_a = *a;
                *a += 1;
                let poly = (1u64 << s) | (u64::from(cur_a) << 1) | 1u64;
                if Self::is_primitive_gf2(poly, s, order, prime_factors) {
                    return (s, cur_a);
                }
            }
            *deg += 1;
            *a = 0;
            *prime_factors = Self::distinct_prime_factors((1u64 << *deg) - 1);
        }
    }

    /// Digitally shifted coordinate strictly inside `(0, 1)` from a raw 32-bit Sobol point.
    #[inline]
    fn unit_from_raw(raw: u32, shift: u32) -> f64 {
        let shifted = v06_sobol_digital_shift_xor(raw, shift);
        (f64::from(shifted) + 0.5) * (1.0 / 4_294_967_296.0)
    }

    /// Slice of direction-number tables for all dimensions.
    #[inline]
    fn dirs(&self) -> &[[u32; 32]] {
        &self.dirs
    }
}

/// Fit `(mu, ProposalScale)` from borrowed draw slices with mild ridge regularization
/// guaranteeing SPD Cholesky. Uses `O(D)` diagonal `sqrt` whenever `draws.len() < dim + 2`
/// (matching `DiagonalChartAndRqmc.lean`: `diagonal_cholesky_sqrt`).
fn fit_proposal_from_slices(
    draws: &[&[f64]],
    dim: usize,
) -> Result<(Vec<f64>, ProposalScale), VNextError> {
    if draws.len() < 2 {
        return Ok((vec![0.0; dim], ProposalScale::Diag(vec![1.0; dim])));
    }
    let n = draws.len() as f64;
    let mut mu = vec![0.0; dim];
    for x in draws {
        for j in 0..dim {
            mu[j] += x[j];
        }
    }
    for m in &mut mu {
        *m /= n;
    }

    if draws.len() < dim + 2 {
        let mut var = vec![0.0_f64; dim];
        for x in draws {
            for j in 0..dim {
                let dj = x[j] - mu[j];
                var[j] += dj * dj;
            }
        }
        let inv_nm1 = 1.0 / (n - 1.0);
        let mut mean_diag = 0.0_f64;
        for v in &mut var {
            let clamped = (*v * inv_nm1).max(1e-4);
            *v = clamped;
            mean_diag += clamped.max(1e-6);
        }
        mean_diag /= dim as f64;
        let ridge = 1e-6 * mean_diag;
        for v in &mut var {
            let s = (*v + ridge).sqrt();
            if !s.is_finite() || !(s > 0.0) {
                return Err(VNextError::Numerical(
                    "failed to factorize pilot proposal covariance".into(),
                ));
            }
            *v = s;
        }
        return Ok((mu, ProposalScale::Diag(var)));
    }

    let mut cov = vec![0.0; dim * dim];
    for x in draws {
        for r in 0..dim {
            let dr = x[r] - mu[r];
            for c in 0..=r {
                cov[r * dim + c] += dr * (x[c] - mu[c]);
            }
        }
    }
    let inv_nm1 = 1.0 / (n - 1.0);
    for r in 0..dim {
        for c in 0..=r {
            cov[r * dim + c] *= inv_nm1;
            cov[c * dim + r] = cov[r * dim + c];
        }
    }

    let mean_diag = (0..dim).map(|i| cov[i * dim + i].max(1e-6)).sum::<f64>() / (dim as f64);
    let mut ridge = 1e-6 * mean_diag;
    for _ in 0..8 {
        let mut cand = cov.clone();
        for i in 0..dim {
            cand[i * dim + i] += ridge;
        }
        if numenomics_ir::linalg::cholesky_f64(&mut cand, dim).is_ok() {
            return Ok((mu, ProposalScale::Dense(cand)));
        }
        ridge *= 10.0;
    }
    Err(VNextError::Numerical(
        "failed to factorize pilot proposal covariance".into(),
    ))
}

/// Fit `(mu, ProposalScale)` from owned draws.
fn fit_proposal_from_draws(
    draws: &[Vec<f64>],
    dim: usize,
) -> Result<(Vec<f64>, ProposalScale), VNextError> {
    let refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
    fit_proposal_from_slices(&refs, dim)
}

/// Shared Round-1 frozen pilot + Round-2 replicate preparation.
fn run_round1_freeze_proposal<T: Target + Sync>(
    target: &T,
    pilot_draws: &[Vec<f64>],
    seed: u64,
    budget: u64,
) -> Result<(FrozenDefensiveProposal, f64, u64), VNextError> {
    let dim = target.dim();
    let mut total_evals = 0u64;

    let (mu, scale) = if pilot_draws.len() >= 2 {
        fit_proposal_from_draws(pilot_draws, dim)?
    } else {
        // Run a tiny isotropic pilot to seed the proposal when caller supplies no pilot draws.
        let n_init = (budget / 12).clamp(8, 64) as usize;
        let mut init_rng = sampling::stream(seed, PhaseDomain::Pilot, 0, StreamTag::Fit, 0);
        let mut pts = Vec::with_capacity(n_init);
        let mut lws = Vec::with_capacity(n_init);
        for _ in 0..n_init {
            let x: Vec<f64> = (0..dim).map(|_| init_rng.normal_f64()).collect();
            let norm_sq: f64 = x.iter().map(|v| v * v).sum();
            let log_q = -(dim as f64) * HALF_LN_2PI - 0.5 * norm_sq;
            let lp = target.log_density(&x);
            total_evals += 1;
            if lp.is_finite() {
                pts.push(x);
                lws.push(lp - log_q);
            }
        }
        if pts.len() >= 2 {
            let w = normalize_log_weights(&lws);
            let mut m = vec![0.0; dim];
            for (x, &wi) in pts.iter().zip(w.iter()) {
                for j in 0..dim {
                    m[j] += wi * x[j];
                }
            }
            let mut diag_var = vec![0.0; dim];
            for (x, &wi) in pts.iter().zip(w.iter()) {
                for j in 0..dim {
                    let dj = x[j] - m[j];
                    diag_var[j] += wi * dj * dj;
                }
            }
            for s in &mut diag_var {
                *s = s.max(1e-2).sqrt();
            }
            (m, ProposalScale::Diag(diag_var))
        } else {
            (vec![0.0; dim], ProposalScale::Diag(vec![1.0; dim]))
        }
    };

    // Small validation batch to measure pilot PSIS `k_hat` and select defensive `alpha_bps`.
    let n_val = ((budget.saturating_sub(total_evals)) / 10).clamp(16, 256) as usize;
    let pilot_prop = FrozenDefensiveProposal::from_mu_scale(mu.clone(), scale.clone(), 0.05)?;
    let mut val_rng = sampling::stream(seed, PhaseDomain::Pilot, 1, StreamTag::Proposal, 1);
    let mut val_lw = Vec::with_capacity(n_val);
    let mut eps = vec![0.0; dim];
    let mut delta = vec![0.0; dim];
    let mut theta = vec![0.0; dim];
    for _ in 0..n_val {
        let is_def = val_rng.uniform_f64_half_open() < pilot_prop.alpha;
        let mut eps_sq = 0.0;
        for e in &mut eps {
            let z = val_rng.normal_f64();
            eps_sq += z * z;
            *e = z;
        }
        let rad_scale = if is_def {
            DEFENSIVE_SCALE / sampling::chi2_over_nu(&mut val_rng, DEFENSIVE_DF).sqrt()
        } else {
            1.0
        };
        let whitened_sq = rad_scale * rad_scale * eps_sq;
        for e in &mut eps {
            *e *= rad_scale;
        }
        pilot_prop.mul_lower_into(&eps, &mut delta);
        for j in 0..dim {
            theta[j] = pilot_prop.mu[j] + delta[j];
        }
        let lp = target.log_density(&theta);
        total_evals += 1;
        let lq = pilot_prop.log_pdf_from_whitened(whitened_sq);
        if lp.is_finite() && lq.is_finite() {
            val_lw.push(lp - lq);
        } else {
            val_lw.push(f64::NEG_INFINITY);
        }
    }

    let pilot_khat = compute_hz_psis(&val_lw, TiedWeightsPolicy::Undefined).k_hat;
    let alpha_bps: u32 = match pilot_khat {
        Some(k) if k.is_finite() && k <= 0.15 => 200,
        Some(k) if k.is_finite() && k <= 0.35 => 500,
        _ => 1200,
    };
    if v06_defensive_alpha_bps_valid(alpha_bps, MIN_DEFENSIVE_ALPHA_BPS) != 1 {
        return Err(VNextError::Numerical(
            "defensive alpha_bps failed validation".into(),
        ));
    }
    let defensive_alpha = f64::from(alpha_bps) / 10_000.0;
    let frozen = FrozenDefensiveProposal::from_mu_scale(mu, scale, defensive_alpha)?;
    Ok((frozen, defensive_alpha, total_evals))
}

/// Evaluate one independent digital-shift RQMC replicate `r`, returning
/// `(log_z_r, rep_lw, w_r, flat_rep_xs)` where `flat_rep_xs` has length `points_per_rep * dim`.
fn eval_rqmc_replicate<T: Target + Sync>(
    target: &T,
    frozen: &FrozenDefensiveProposal,
    sobol_dirs: &[[u32; 32]],
    seed: u64,
    r: usize,
    pairs_per_rep: usize,
) -> Result<(f64, Vec<f64>, Vec<f64>, Vec<f64>), VNextError> {
    let dim = frozen.dim;
    let sobol_dims = dim + 2;
    let points_per_rep = 2 * pairs_per_rep;
    let mut rng = sampling::stream(
        seed,
        PhaseDomain::Production,
        r as u64,
        StreamTag::Proposal,
        2,
    );
    let shifts: Vec<u32> = (0..sobol_dims).map(|_| rng.next_u32()).collect();
    let mut sobol_state = vec![0u32; sobol_dims];

    let mut eps = vec![0.0_f64; dim];
    let mut delta = vec![0.0_f64; dim];
    let mut theta_p = vec![0.0_f64; dim];
    let mut theta_m = vec![0.0_f64; dim];

    let mut rep_lw = Vec::with_capacity(points_per_rep);
    let mut rep_xs = Vec::with_capacity(points_per_rep * dim);

    for i in 0..pairs_per_rep {
        if i > 0 {
            let c = i.trailing_zeros() as usize;
            for (st, dir) in sobol_state.iter_mut().zip(sobol_dirs) {
                *st ^= dir[c];
            }
        }
        let u_mix = SobolNet::unit_from_raw(sobol_state[dim + 1], shifts[dim + 1]);
        let is_def = u_mix < frozen.alpha;

        let mut eps_sq = 0.0;
        for j in 0..dim {
            let u = SobolNet::unit_from_raw(sobol_state[j], shifts[j]);
            let z = normal_quantile(u);
            eps_sq += z * z;
            eps[j] = z;
        }
        // Both antithetic points share the same chi-square scale and mixture component.
        let scale = if is_def {
            let u_rad = SobolNet::unit_from_raw(sobol_state[dim], shifts[dim]);
            DEFENSIVE_SCALE / chi2_over_nu_quantile(u_rad, DEFENSIVE_DF).sqrt()
        } else {
            1.0
        };
        let whitened_sq = scale * scale * eps_sq;
        for e in &mut eps {
            *e *= scale;
        }
        frozen.mul_lower_into(&eps, &mut delta);
        for j in 0..dim {
            theta_p[j] = frozen.mu[j] + delta[j];
            theta_m[j] = frozen.mu[j] - delta[j];
        }
        let log_q = frozen.log_pdf_from_whitened(whitened_sq);

        let lp_p = target.log_density(&theta_p);
        let lp_m = target.log_density(&theta_m);

        let lw_p = if lp_p.is_finite() && log_q.is_finite() {
            lp_p - log_q
        } else {
            f64::NEG_INFINITY
        };
        let lw_m = if lp_m.is_finite() && log_q.is_finite() {
            lp_m - log_q
        } else {
            f64::NEG_INFINITY
        };
        rep_lw.push(lw_p);
        rep_lw.push(lw_m);
        rep_xs.extend_from_slice(&theta_p);
        rep_xs.extend_from_slice(&theta_m);
    }

    let log_z_r = log_sum_exp(&rep_lw) - (points_per_rep as f64).ln();
    if !log_z_r.is_finite() {
        return Err(VNextError::Numerical(format!(
            "importance weights vanished or became non-finite in RQMC replicate {r} (log_z_r={log_z_r})"
        )));
    }
    let w_r = normalize_log_weights(&rep_lw);
    if w_r.iter().any(|w| !w.is_finite()) || w_r.iter().sum::<f64>() <= 0.0 {
        return Err(VNextError::Numerical(format!(
            "normalized importance weights undefined in RQMC replicate {r}"
        )));
    }
    Ok((log_z_r, rep_lw, w_r, rep_xs))
}

/// Pool per-replicate `(log_z_r, m1_r, m2_r, rep_lw)` summaries into a compile-time-tagged
/// [`TaggedIntegralEstimate<N>`] (`is_absolute_evidence == N::IS_EXACT` statically).
#[allow(clippy::too_many_arguments)]
fn finalize_integral_summary_tagged<T: Target + ?Sized, N: NormTag>(
    target: &T,
    proof: N::Proof,
    moment_dim: usize,
    n_replicates: usize,
    points_per_rep: usize,
    defensive_alpha: f64,
    total_evals: u64,
    rep_log_z: &[f64],
    rep_means: &[Vec<f64>],
    rep_m2: &[Vec<f64>],
    all_lw: &[f64],
) -> Result<TaggedIntegralEstimate<N>, VNextError> {
    let is_absolute_evidence = N::IS_EXACT;
    let normalization_provenance = if N::IS_EXACT {
        NormalizationProvenance::Exact
    } else {
        target.normalization()
    };
    let r_f = n_replicates as f64;
    let log_z_hat = log_sum_exp(rep_log_z) - r_f.ln();
    if !log_z_hat.is_finite() {
        return Err(VNextError::Numerical(
            "overall importance weights vanished or became non-finite".into(),
        ));
    }
    let log_z_mcse = if n_replicates >= 2 {
        let rel_var: f64 = rep_log_z
            .iter()
            .map(|&lz| {
                let d = (lz - log_z_hat).exp() - 1.0;
                d * d
            })
            .sum::<f64>()
            / (r_f - 1.0);
        (rel_var / r_f).sqrt()
    } else {
        f64::NAN
    };

    let mut mean_estimate = Vec::with_capacity(moment_dim);
    let mut mean_mcse = Vec::with_capacity(moment_dim);
    let mut second_moment_estimate = Vec::with_capacity(moment_dim);
    for j in 0..moment_dim {
        mean_estimate.push(rep_means[j].iter().sum::<f64>() / r_f);
        mean_mcse.push(variance(&rep_means[j]).sqrt() / r_f.sqrt());
        second_moment_estimate.push(rep_m2[j].iter().sum::<f64>() / r_f);
    }

    let ess = kish_ess(&normalize_log_weights(all_lw));
    let psis_khat = compute_hz_psis(all_lw, TiedWeightsPolicy::Undefined)
        .k_hat
        .unwrap_or(f64::NAN);
    let log_z_reliability = LogZReliability::from_mcse(log_z_mcse);

    Ok(TaggedIntegralEstimate::from_proof(
        proof,
        IntegralEstimateSummary {
            normalization_provenance,
            is_absolute_evidence,
            log_z_reliability,
            absolute_log_z_hat: (is_absolute_evidence && log_z_reliability.is_reliable())
                .then_some(log_z_hat),
            log_z_lb: None,
            log_z_ub: None,
            log_z_hat,
            log_z_mcse,
            mean_estimate,
            mean_mcse,
            second_moment_estimate,
            kish_ess: ess,
            psis_khat,
            defensive_alpha,
            n_replicates,
            points_per_replicate: points_per_rep,
            total_evals,
        },
    ))
}

fn run_integral_estimate_tagged<T: Target + Sync + ?Sized, N: NormTag>(
    target: &T,
    proof: N::Proof,
    pilot_draws: &[Vec<f64>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
) -> Result<TaggedIntegralEstimate<N>, VNextError> {
    if v06_output_contract_allows_rqmc(output_contract_tag(contract)) != 1 {
        return Err(VNextError::InvalidInput(
            "RQMC/antithetic integral estimation is forbidden under OutputContract::IndependentBatch"
                .into(),
        ));
    }
    let dim = target.dim();
    if dim == 0 {
        return Err(VNextError::InvalidInput("zero-dimensional target".into()));
    }
    let n_replicates = DEFAULT_N_REPLICATES;
    if budget < (n_replicates as u64) * 4 {
        return Err(VNextError::InvalidInput(
            "evaluation budget too small for two-round RQMC integral estimate".into(),
        ));
    }

    let (frozen, defensive_alpha, mut total_evals) =
        run_round1_freeze_proposal(&target, pilot_draws, seed, budget)?;

    let rem_budget = budget.saturating_sub(total_evals);
    let max_pairs_per_rep = (rem_budget / ((n_replicates * 2) as u64)) as usize;
    if max_pairs_per_rep == 0 {
        return Err(VNextError::InvalidInput(
            "remaining budget exhausted after Round-1 pilot".into(),
        ));
    }
    let pairs_per_rep = max_pairs_per_rep
        .checked_next_power_of_two()
        .map_or(max_pairs_per_rep, |p| {
            if p > max_pairs_per_rep { p / 2 } else { p }
        })
        .max(1);
    let points_per_rep = 2 * pairs_per_rep;
    let sobol = SobolNet::new(dim + 2);
    let sobol_dirs = sobol.dirs();

    // Run independent digital-shift replicates in deterministic parallel order (`par::par_map`),
    // accumulating identity moments `(x, x^2)` inside each worker to avoid returning `rep_xs`.
    let rep_results: Vec<Result<(f64, Vec<f64>, Vec<f64>, Vec<f64>), VNextError>> =
        par::par_map(n_replicates, |r| {
            let (log_z_r, rep_lw, w_r, rep_xs) =
                eval_rqmc_replicate(&target, &frozen, sobol_dirs, seed, r, pairs_per_rep)?;
            let mut m1_acc = vec![0.0_f64; dim];
            let mut m2_acc = vec![0.0_f64; dim];
            for (idx, &wi) in w_r.iter().enumerate() {
                if wi == 0.0 {
                    continue;
                }
                let x = &rep_xs[idx * dim..(idx + 1) * dim];
                for j in 0..dim {
                    let xj = x[j];
                    let xj2 = xj * xj;
                    if !xj.is_finite() || !xj2.is_finite() {
                        return Err(VNextError::Numerical(
                            "non-finite mapped moment in RQMC replicate".into(),
                        ));
                    }
                    m1_acc[j] += wi * xj;
                    m2_acc[j] += wi * xj2;
                }
            }
            Ok((log_z_r, m1_acc, m2_acc, rep_lw))
        });

    let mut rep_log_z = Vec::with_capacity(n_replicates);
    let mut rep_means = vec![Vec::with_capacity(n_replicates); dim];
    let mut rep_m2 = vec![Vec::with_capacity(n_replicates); dim];
    let mut all_lw = Vec::with_capacity(n_replicates * points_per_rep);

    for res in rep_results {
        let (log_z_r, m1_acc, m2_acc, rep_lw) = res?;
        rep_log_z.push(log_z_r);
        for j in 0..dim {
            rep_means[j].push(m1_acc[j]);
            rep_m2[j].push(m2_acc[j]);
        }
        all_lw.extend_from_slice(&rep_lw);
    }
    total_evals += (n_replicates * points_per_rep) as u64;

    finalize_integral_summary_tagged::<T, N>(
        target,
        proof,
        dim,
        n_replicates,
        points_per_rep,
        defensive_alpha,
        total_evals,
        &rep_log_z,
        &rep_means,
        &rep_m2,
        &all_lw,
    )
}

/// Run the frozen two-round defensive digital-shift RQMC + antithetic integral estimator.
///
/// Strictly rejects [`OutputContract::IndependentBatch`] via `v06_output_contract_allows_rqmc`.
/// Converts runtime normalization provenance ONCE at the boundary into [`ExactNorm`] or
/// [`UpToConstant`].
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] if called under [`OutputContract::IndependentBatch`] or
/// on a zero-dimensional target, or [`VNextError::Numerical`] if proposal fitting or replicate
/// evaluation fails to produce finite importance weights.
pub fn run_integral_estimate<T: Target + Sync>(
    target: &T,
    pilot_draws: &[Vec<f64>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
) -> Result<IntegralEstimateSummary, VNextError> {
    let wrapped = TargetNormRef::new(target);
    if let Ok(exact) = NormGuard::<_, ExactNorm>::try_exact(&wrapped) {
        run_integral_estimate_tagged::<T, ExactNorm>(
            target,
            exact.proof(),
            pilot_draws,
            contract,
            seed,
            budget,
        )
        .map(ExactIntegralEstimate::into_summary)
    } else {
        run_integral_estimate_tagged::<T, UpToConstant>(
            target,
            (),
            pilot_draws,
            contract,
            seed,
            budget,
        )
        .map(RelativeIntegralEstimate::into_summary)
    }
}

fn run_integral_estimate_mapped_tagged<T, F, N>(
    target: &T,
    proof: N::Proof,
    pilot_draws: &[Vec<f64>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
    moment_dim: usize,
    map_moments: F,
) -> Result<TaggedIntegralEstimate<N>, VNextError>
where
    T: Target + Sync + ?Sized,
    F: Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), VNextError>,
    N: NormTag,
{
    if v06_output_contract_allows_rqmc(output_contract_tag(contract)) != 1 {
        return Err(VNextError::InvalidInput(
            "RQMC/antithetic integral estimation is forbidden under OutputContract::IndependentBatch"
                .into(),
        ));
    }

    let dim = target.dim();
    if dim == 0 || moment_dim == 0 {
        return Err(VNextError::InvalidInput("zero-dimensional target".into()));
    }
    let n_replicates = DEFAULT_N_REPLICATES;
    if budget < (n_replicates as u64) * 4 {
        return Err(VNextError::InvalidInput(
            "evaluation budget too small for two-round RQMC integral estimate".into(),
        ));
    }

    // ---------------- Round 1: Frozen Pilot ----------------
    let (frozen, defensive_alpha, mut total_evals) =
        run_round1_freeze_proposal(&target, pilot_draws, seed, budget)?;

    // ---------------- Round 2: Fresh Independent Digital-Shift RQMC Replicates ----------------
    let rem_budget = budget.saturating_sub(total_evals);
    let max_pairs_per_rep = (rem_budget / ((n_replicates * 2) as u64)) as usize;
    if max_pairs_per_rep == 0 {
        return Err(VNextError::InvalidInput(
            "remaining budget exhausted after Round-1 pilot".into(),
        ));
    }
    // Use largest power of 2 <= max_pairs_per_rep to preserve exact Sobol base-2 net balance.
    let pairs_per_rep = max_pairs_per_rep
        .checked_next_power_of_two()
        .map_or(max_pairs_per_rep, |p| {
            if p > max_pairs_per_rep { p / 2 } else { p }
        })
        .max(1);
    let points_per_rep = 2 * pairs_per_rep;
    let sobol = SobolNet::new(dim + 2);
    let sobol_dirs = sobol.dirs();

    // Evaluate all independent replicates in deterministic parallel order via `par::par_map`.
    let rep_evals: Vec<Result<(f64, Vec<f64>, Vec<f64>, Vec<f64>), VNextError>> =
        par::par_map(n_replicates, |r| {
            eval_rqmc_replicate(&target, &frozen, sobol_dirs, seed, r, pairs_per_rep)
        });

    let mut rep_log_z = Vec::with_capacity(n_replicates);
    let mut rep_means = vec![Vec::with_capacity(n_replicates); moment_dim];
    let mut rep_m2 = vec![Vec::with_capacity(n_replicates); moment_dim];
    let mut all_lw = Vec::with_capacity(n_replicates * points_per_rep);

    for res in rep_evals {
        let (log_z_r, rep_lw, w_r, rep_xs) = res?;
        rep_log_z.push(log_z_r);
        let mut m1_acc = vec![0.0_f64; moment_dim];
        let mut m2_acc = vec![0.0_f64; moment_dim];
        for (idx, &wi) in w_r.iter().enumerate() {
            if wi == 0.0 {
                continue;
            }
            let x = &rep_xs[idx * dim..(idx + 1) * dim];
            let (m1_x, m2_x) = map_moments(x)?;
            if m1_x.len() != moment_dim || m2_x.len() != moment_dim {
                return Err(VNextError::InvalidInput(
                    "mapped moment dimension mismatch".into(),
                ));
            }
            for j in 0..moment_dim {
                if !m1_x[j].is_finite() || !m2_x[j].is_finite() {
                    return Err(VNextError::Numerical(
                        "non-finite mapped moment in RQMC replicate".into(),
                    ));
                }
                m1_acc[j] += wi * m1_x[j];
                m2_acc[j] += wi * m2_x[j];
            }
        }
        for j in 0..moment_dim {
            rep_means[j].push(m1_acc[j]);
            rep_m2[j].push(m2_acc[j]);
        }
        all_lw.extend_from_slice(&rep_lw);
    }
    total_evals += (n_replicates * points_per_rep) as u64;

    finalize_integral_summary_tagged::<T, N>(
        target,
        proof,
        moment_dim,
        n_replicates,
        points_per_rep,
        defensive_alpha,
        total_evals,
        &rep_log_z,
        &rep_means,
        &rep_m2,
        &all_lw,
    )
}

/// Run the frozen two-round defensive digital-shift RQMC + antithetic integral estimator,
/// mapping each sampling-space point `x` to original-coordinate conditional first and second
/// moments `(E[z | x], E[z^2 | x])` of length `moment_dim` (e.g. exact Rao-Blackwellized
/// moments under Schur collapse or forward-pushed draws under structural non-centering).
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] if called under [`OutputContract::IndependentBatch`] or
/// on a zero-dimensional target/moment vector, or [`VNextError::Numerical`] if proposal fitting
/// fails, mapped moments are non-finite, or importance weights vanish in any replicate.
pub fn run_integral_estimate_mapped<T, F>(
    target: &T,
    pilot_draws: &[Vec<f64>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
    moment_dim: usize,
    map_moments: F,
) -> Result<IntegralEstimateSummary, VNextError>
where
    T: Target + Sync,
    F: Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), VNextError>,
{
    let wrapped = TargetNormRef::new(target);
    if let Ok(exact) = NormGuard::<_, ExactNorm>::try_exact(&wrapped) {
        run_integral_estimate_mapped_tagged::<T, F, ExactNorm>(
            target,
            exact.proof(),
            pilot_draws,
            contract,
            seed,
            budget,
            moment_dim,
            map_moments,
        )
        .map(ExactIntegralEstimate::into_summary)
    } else {
        run_integral_estimate_mapped_tagged::<T, F, UpToConstant>(
            target,
            (),
            pilot_draws,
            contract,
            seed,
            budget,
            moment_dim,
            map_moments,
        )
        .map(RelativeIntegralEstimate::into_summary)
    }
}

/// Number of independent digital-shift RQMC replicates per cross-fit bridge fold (`df = 15`).
const BRIDGE_REPLICATES_PER_FOLD: usize = 16;
/// Defensive Student-t weight for unimodal bridge proposals (`10%`, ensuring strong tail overlap).
const BRIDGE_SINGLE_ALPHA: f64 = 0.10;
/// Degrees of freedom for each component in a 2-component funnel/bimodal bridge mixture.
const BRIDGE_TWO_MIX_DF: f64 = 5.0;
/// Mild scale inflation applied to 2-component Student-t factors for robust overlap.
const BRIDGE_TWO_MIX_SCALE_INFLATE: f64 = 1.08;
/// Average training log-likelihood gain (nats/draw) required to activate a 2-component mixture.
const BRIDGE_TWO_MIX_LL_GAIN: f64 = 0.25;

/// Median of a non-empty slice of finite floats.
fn finite_median_slice(values: &[f64]) -> Option<f64> {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(f64::total_cmp);
    let mid = finite.len() / 2;
    if finite.len().is_multiple_of(2) {
        Some(0.5 * (finite[mid - 1] + finite[mid]))
    } else {
        Some(finite[mid])
    }
}

/// Fit a strictly frozen [`BridgeProposal`] on one cross-fit training half `train`.
///
/// Always fits a defensive Gaussian+`t_3` proposal; when `train` exhibits strong funnel
/// heteroscedasticity or bimodality (measured strictly on `train` via >0.25 nats/draw average
/// log-likelihood gain), upgrades to an exact normalized 2-component Student-t_5 mixture
/// (`CrossFitBridgeAndImhThin.lean`: `two_component_mixture_valid`).
fn fit_bridge_proposal_from_slices(
    train: &[&[f64]],
    dim: usize,
) -> Result<BridgeProposal, VNextError> {
    let (mu_all, scale_all) = fit_proposal_from_slices(train, dim)?;
    let single = FrozenDefensiveProposal::from_mu_scale(mu_all, scale_all, BRIDGE_SINGLE_ALPHA)?;
    let mut best = BridgeProposal::Single(single);

    if train.len() < 2 * (dim + 4) {
        return Ok(best);
    }

    let n = train.len() as f64;
    let ll_single = train.iter().map(|x| best.log_density(x)).sum::<f64>() / n;
    if !ll_single.is_finite() {
        return Ok(best);
    }

    // Identify candidate split axes: strongest heteroscedastic funnel driver and max-variance axis.
    let mut j_var = 0_usize;
    let mut max_var = -1.0_f64;
    let mut j_asym = 0_usize;
    let mut max_asym = -1.0_f64;

    let mut coord_vals = Vec::with_capacity(train.len());
    for j in 0..dim {
        coord_vals.clear();
        for x in train {
            coord_vals.push(x[j]);
        }
        let v_j = variance(&coord_vals);
        if v_j > max_var {
            max_var = v_j;
            j_var = j;
        }
        if dim >= 2 {
            let Some(med) = finite_median_slice(&coord_vals) else {
                continue;
            };
            let mut n_lo = 0_usize;
            let mut n_hi = 0_usize;
            let mut sum_lo = vec![0.0_f64; dim];
            let mut sum_hi = vec![0.0_f64; dim];
            let mut sq_lo = vec![0.0_f64; dim];
            let mut sq_hi = vec![0.0_f64; dim];
            for x in train {
                if x[j] < med {
                    n_lo += 1;
                    for k in 0..dim {
                        sum_lo[k] += x[k];
                        sq_lo[k] += x[k] * x[k];
                    }
                } else {
                    n_hi += 1;
                    for k in 0..dim {
                        sum_hi[k] += x[k];
                        sq_hi[k] += x[k] * x[k];
                    }
                }
            }
            if n_lo >= dim + 3 && n_hi >= dim + 3 {
                let nf_lo = n_lo as f64;
                let nf_hi = n_hi as f64;
                let mut diff_sum = 0.0_f64;
                for k in 0..dim {
                    if k == j {
                        continue;
                    }
                    let m_lo = sum_lo[k] / nf_lo;
                    let m_hi = sum_hi[k] / nf_hi;
                    let var_lo = (sq_lo[k] / nf_lo - m_lo * m_lo).max(1e-12);
                    let var_hi = (sq_hi[k] / nf_hi - m_hi * m_hi).max(1e-12);
                    diff_sum += (var_hi.ln() - var_lo.ln()).abs();
                }
                let asym = diff_sum / ((dim - 1) as f64);
                if asym > max_asym {
                    max_asym = asym;
                    j_asym = j;
                }
            }
        }
    }

    let mut candidates = Vec::with_capacity(2);
    if dim >= 2 && max_asym > 0.35 {
        candidates.push(j_asym);
    }
    if !candidates.contains(&j_var) {
        candidates.push(j_var);
    }

    let mut best_ll = ll_single;
    for j_split in candidates {
        coord_vals.clear();
        for x in train {
            coord_vals.push(x[j_split]);
        }
        let Some(med) = finite_median_slice(&coord_vals) else {
            continue;
        };
        let mut low = Vec::with_capacity(train.len() / 2 + 1);
        let mut high = Vec::with_capacity(train.len() / 2 + 1);
        for &x in train {
            if x[j_split] < med {
                low.push(x);
            } else {
                high.push(x);
            }
        }
        if low.len() < dim + 3 || high.len() < dim + 3 {
            continue;
        }
        let Ok((mu1, sc1)) = fit_proposal_from_slices(&low, dim) else {
            continue;
        };
        let Ok((mu2, sc2)) = fit_proposal_from_slices(&high, dim) else {
            continue;
        };
        let Ok(c1) = StudentTComponent::from_mu_scale(
            mu1,
            sc1.scaled(BRIDGE_TWO_MIX_SCALE_INFLATE),
            BRIDGE_TWO_MIX_DF,
        ) else {
            continue;
        };
        let Ok(c2) = StudentTComponent::from_mu_scale(
            mu2,
            sc2.scaled(BRIDGE_TWO_MIX_SCALE_INFLATE),
            BRIDGE_TWO_MIX_DF,
        ) else {
            continue;
        };
        let w1 = (low.len() as f64 / n).clamp(0.2, 0.8);
        let cand = BridgeProposal::TwoMix {
            w1,
            log_w1: w1.ln(),
            log_w2: (1.0 - w1).ln(),
            c1,
            c2,
        };
        let ll_mix = train.iter().map(|x| cand.log_density(x)).sum::<f64>() / n;
        if ll_mix.is_finite() && ll_mix > best_ll && (ll_mix - ll_single) > BRIDGE_TWO_MIX_LL_GAIN {
            best_ll = ll_mix;
            best = cand;
        }
    }

    Ok(best)
}

/// Validate a `(log p*(x), log q(x))` pair for bridge sampling.
///
/// Only genuine `lp == -inf` with finite `lq` represents zero target mass (`-inf` log-ratio).
/// `NaN`, `+inf` target log-density, any non-finite proposal log-density, or overflowing
/// `lp - lq` fails cleanly rather than silently biasing the integral estimate.
#[inline]
pub(super) fn checked_bridge_log_ratio(lp: f64, lq: f64) -> Result<f64, VNextError> {
    if !lq.is_finite() {
        return Err(VNextError::Numerical(format!(
            "non-finite bridge proposal log-density (lq={lq})"
        )));
    }
    if lp == f64::NEG_INFINITY {
        return Ok(f64::NEG_INFINITY);
    }
    if !lp.is_finite() {
        return Err(VNextError::Numerical(format!(
            "invalid non-finite target log-density in bridge sampling (lp={lp})"
        )));
    }
    let lw = lp - lq;
    if !lw.is_finite() {
        return Err(VNextError::Numerical(format!(
            "overflowing bridge log-ratio (lp={lp}, lq={lq})"
        )));
    }
    Ok(lw)
}

/// Evaluate one independent digital-shift RQMC + antithetic replicate from a [`BridgeProposal`],
/// returning `(rep_lw, flat_rep_xs)` where `rep_lw[i] = log p*(y_i) - log q(y_i)` (or `-inf`
/// strictly for genuine `lp == -inf` outside target support).
fn eval_bridge_rqmc_replicate<T: Target + Sync>(
    target: &T,
    proposal: &BridgeProposal,
    sobol_dirs: &[[u32; 32]],
    seed: u64,
    fold: usize,
    r: usize,
    pairs_per_rep: usize,
) -> Result<(Vec<f64>, Vec<f64>), VNextError> {
    let dim = proposal.dim();
    let sobol_dims = dim + 2;
    let points_per_rep = 2 * pairs_per_rep;
    let mut rng = sampling::stream(
        seed,
        PhaseDomain::Production,
        (fold * 64 + r) as u64,
        StreamTag::Proposal,
        4,
    );
    let shifts: Vec<u32> = (0..sobol_dims).map(|_| rng.next_u32()).collect();
    let mut sobol_state = vec![0u32; sobol_dims];

    let mut eps = vec![0.0_f64; dim];
    let mut delta = vec![0.0_f64; dim];
    let mut theta_p = vec![0.0_f64; dim];
    let mut theta_m = vec![0.0_f64; dim];

    let mut rep_lw = Vec::with_capacity(points_per_rep);
    let mut rep_xs = Vec::with_capacity(points_per_rep * dim);

    for i in 0..pairs_per_rep {
        if i > 0 {
            let c = i.trailing_zeros() as usize;
            for (st, dir) in sobol_state.iter_mut().zip(sobol_dirs) {
                *st ^= dir[c];
            }
        }
        let u_mix = SobolNet::unit_from_raw(sobol_state[dim + 1], shifts[dim + 1]);
        let mut eps_sq = 0.0_f64;
        for j in 0..dim {
            let u = SobolNet::unit_from_raw(sobol_state[j], shifts[j]);
            let z = normal_quantile(u);
            eps_sq += z * z;
            eps[j] = z;
        }
        let (log_q_p, log_q_m) = match proposal {
            BridgeProposal::Single(p) => {
                let is_def = u_mix < p.alpha;
                let scale = if is_def {
                    let u_rad = SobolNet::unit_from_raw(sobol_state[dim], shifts[dim]);
                    DEFENSIVE_SCALE / chi2_over_nu_quantile(u_rad, DEFENSIVE_DF).sqrt()
                } else {
                    1.0
                };
                let whitened_sq = scale * scale * eps_sq;
                for e in &mut eps {
                    *e *= scale;
                }
                p.mul_lower_into(&eps, &mut delta);
                for j in 0..dim {
                    theta_p[j] = p.mu[j] + delta[j];
                    theta_m[j] = p.mu[j] - delta[j];
                }
                let lq = p.log_pdf_from_whitened(whitened_sq);
                (lq, lq)
            }
            BridgeProposal::TwoMix { w1, c1, c2, .. } => {
                let comp = if u_mix < *w1 { c1 } else { c2 };
                let u_rad = SobolNet::unit_from_raw(sobol_state[dim], shifts[dim]);
                let rad_scale = 1.0 / chi2_over_nu_quantile(u_rad, comp.df).sqrt();
                for e in &mut eps {
                    *e *= rad_scale;
                }
                comp.scale.mul_lower_into(dim, &eps, &mut delta);
                for j in 0..dim {
                    theta_p[j] = comp.mu[j] + delta[j];
                    theta_m[j] = comp.mu[j] - delta[j];
                }
                (
                    proposal.log_density(&theta_p),
                    proposal.log_density(&theta_m),
                )
            }
        };

        let lp_p = target.log_density(&theta_p);
        let lp_m = target.log_density(&theta_m);
        let lw_p = checked_bridge_log_ratio(lp_p, log_q_p)?;
        let lw_m = checked_bridge_log_ratio(lp_m, log_q_m)?;
        rep_lw.push(lw_p);
        rep_lw.push(lw_m);
        rep_xs.extend_from_slice(&theta_p);
        rep_xs.extend_from_slice(&theta_m);
    }

    Ok((rep_lw, rep_xs))
}

/// Solve the unique strictly-decreasing Meng–Wong optimal bridge estimating equation
/// `bridgeScore(c) = 0` in log space (`CrossFitBridgeAndImhThin.lean`: `bridgeScore_strictAnti`,
/// `bridgeScore_shift_invariant`).
fn solve_meng_wong_bridge(l1: &[f64], l2: &[f64]) -> Result<f64, VNextError> {
    if l1.is_empty() || l2.is_empty() {
        return Err(VNextError::Numerical("empty bridge sample set".into()));
    }
    if !l1.iter().any(|v| v.is_finite()) || !l2.iter().any(|v| v.is_finite()) {
        return Err(VNextError::Numerical(
            "bridge log-ratios are all non-finite".into(),
        ));
    }
    let n1 = l1.len() as f64;
    let n2 = l2.len() as f64;
    let log_s1 = (n1 / (n1 + n2)).ln();
    let log_s2 = (n2 / (n1 + n2)).ln();
    let ln_n1 = n1.ln();
    let ln_n2 = n2.ln();

    let eval_fixed_point = |c: f64| -> (f64, f64) {
        let mut terms1 = Vec::with_capacity(l1.len());
        for &l in l1 {
            let t = if l.is_finite() {
                -log_add_exp(log_s1 + l, log_s2 + c)
            } else {
                -(log_s2 + c)
            };
            terms1.push(t);
        }
        let mut terms2 = Vec::with_capacity(l2.len());
        for &l in l2 {
            let t = if l.is_finite() {
                l - log_add_exp(log_s1 + l, log_s2 + c)
            } else {
                f64::NEG_INFINITY
            };
            terms2.push(t);
        }
        let log_mean_f1 = log_sum_exp(&terms1) - ln_n1;
        let log_mean_f2 = log_sum_exp(&terms2) - ln_n2;
        let next = log_mean_f2 - log_mean_f1;
        (next, next - c)
    };

    let mut c = finite_median_slice(l1)
        .or_else(|| finite_median_slice(l2))
        .ok_or_else(|| VNextError::Numerical("no finite bridge starting value".into()))?;
    for _ in 0..250 {
        let (next, residual) = eval_fixed_point(c);
        if !next.is_finite() {
            break;
        }
        c = next;
        if residual.abs() < 1e-11 {
            return Ok(c);
        }
    }

    // Fallback bracketed bisection guaranteed by `bridgeScore_strictAnti`.
    let (_, res0) = eval_fixed_point(c);
    if res0.is_finite() && res0.abs() < 1e-9 {
        return Ok(c);
    }
    let mut step = 1.0_f64;
    let (mut lo, mut hi) = (c, c);
    if res0 > 0.0 {
        while step <= 1e4 {
            hi = c + step;
            let (_, r_hi) = eval_fixed_point(hi);
            if r_hi <= 0.0 {
                break;
            }
            step *= 2.0;
        }
    } else {
        while step <= 1e4 {
            lo = c - step;
            let (_, r_lo) = eval_fixed_point(lo);
            if r_lo >= 0.0 {
                break;
            }
            step *= 2.0;
        }
    }
    let (_, r_lo) = eval_fixed_point(lo);
    let (_, r_hi) = eval_fixed_point(hi);
    if !r_lo.is_finite() || !r_hi.is_finite() || r_lo < 0.0 || r_hi > 0.0 {
        return Err(VNextError::Numerical(
            "failed to bracket Meng-Wong bridge root".into(),
        ));
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let (_, r_mid) = eval_fixed_point(mid);
        if r_mid.abs() < 1e-11 || (hi - lo) < 1e-12 {
            return Ok(mid);
        }
        if r_mid > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Per-fold bridge estimate and variance components at the Meng–Wong root `c_f`.
struct FoldBridgeStats {
    log_z: f64,
    /// Autocorrelation-adjusted Frühwirth-Schnatter posterior variance `Var(mean_P[a]) / mu^2`.
    v1_ess: f64,
    /// Independent RQMC replicate proposal variance `Var(mean_Q[b]) / mu^2`.
    v2_rqmc: f64,
    /// Per-chain centered relative posterior score `(mean_{chain c}[a] / mu) - 1.0` for
    /// cross-fold full-chain empirical variance.
    chain_rel_scores: Vec<f64>,
}

/// Compute exact first-order Frühwirth-Schnatter (2004) / RQMC bridge variance at root `c_f`.
///
/// Computes `log_mu` in log space and normalizes observables relative to `mu` BEFORE squaring
/// (`rel_f = exp(log_f - log_mu) - 1`), preventing denominator underflow (`mu * mu -> 0.0`)
/// even under extreme overlap (`mu = 1e-200` or smaller).
fn fold_bridge_stats(
    chain_l1: &[Vec<f64>],
    rep_l2: &[Vec<f64>],
    c_f: f64,
) -> Result<FoldBridgeStats, VNextError> {
    let n1: usize = chain_l1.iter().map(Vec::len).sum();
    let n2: usize = rep_l2.iter().map(Vec::len).sum();
    if n1 == 0 || n2 == 0 || rep_l2.len() < 2 {
        return Err(VNextError::Numerical(
            "insufficient samples for bridge variance".into(),
        ));
    }
    let s1 = (n1 as f64) / ((n1 + n2) as f64);
    let s2 = (n2 as f64) / ((n1 + n2) as f64);
    let log_s1 = s1.ln();
    let log_s2 = s2.ln();

    // `log a_i = -log_add_exp(log_s1 + (l_i - c_f), log_s2)` (always finite, `a_i in (0, 1/s_2]`).
    let mut log_a_by_chain: Vec<Vec<f64>> = Vec::with_capacity(chain_l1.len());
    let mut all_log_a = Vec::with_capacity(n1);
    for ch in chain_l1 {
        let mut log_a_ch = Vec::with_capacity(ch.len());
        for &l in ch {
            let log_a = if l.is_finite() {
                -log_add_exp(log_s1 + (l - c_f), log_s2)
            } else if l == f64::NEG_INFINITY {
                -log_s2
            } else {
                return Err(VNextError::Numerical(
                    "invalid non-finite posterior log-ratio in bridge variance".into(),
                ));
            };
            log_a_ch.push(log_a);
            all_log_a.push(log_a);
        }
        log_a_by_chain.push(log_a_ch);
    }

    // `log b_j = (l_j - c_f) - log_add_exp(log_s1 + (l_j - c_f), log_s2)` (`b_j in [0, 1/s_1)`).
    let mut log_b_rep_means = Vec::with_capacity(rep_l2.len());
    for rep in rep_l2 {
        let mut rep_log_b = Vec::with_capacity(rep.len());
        for &l in rep {
            if l.is_finite() {
                let d = l - c_f;
                rep_log_b.push(d - log_add_exp(log_s1 + d, log_s2));
            } else if l == f64::NEG_INFINITY {
                rep_log_b.push(f64::NEG_INFINITY);
            } else {
                return Err(VNextError::Numerical(
                    "invalid non-finite proposal log-ratio in bridge variance".into(),
                ));
            }
        }
        let log_rep_mean = log_sum_exp(&rep_log_b) - (rep.len() as f64).ln();
        log_b_rep_means.push(log_rep_mean);
    }

    let log_mu1 = log_sum_exp(&all_log_a) - (n1 as f64).ln();
    let log_mu2 = log_sum_exp(&log_b_rep_means) - (log_b_rep_means.len() as f64).ln();
    let log_mu = log_add_exp(log_mu1, log_mu2) - core::f64::consts::LN_2;
    if !log_mu.is_finite() {
        return Err(VNextError::Numerical(
            "degenerate bridge overlap (non-finite log_mu)".into(),
        ));
    }

    // Normalize observables relative to `mu` in log space BEFORE squaring so `mu * mu` never
    // underflows (`rel_a_i = a_i / mu - 1`, `rel_b_r = b_bar_r / mu - 1`).
    let mut rel_a_by_chain: Vec<Vec<f64>> = Vec::with_capacity(log_a_by_chain.len());
    let mut all_rel_a = Vec::with_capacity(n1);
    for log_a_ch in &log_a_by_chain {
        let mut rel_ch = Vec::with_capacity(log_a_ch.len());
        for &log_a in log_a_ch {
            let r = (log_a - log_mu).exp_m1();
            if !r.is_finite() {
                return Err(VNextError::Numerical(
                    "overflowing normalized posterior bridge observable".into(),
                ));
            }
            rel_ch.push(r);
            all_rel_a.push(r);
        }
        rel_a_by_chain.push(rel_ch);
    }

    let mut rel_b_rep_means = Vec::with_capacity(log_b_rep_means.len());
    for &log_b_mean in &log_b_rep_means {
        let r = if log_b_mean == f64::NEG_INFINITY {
            -1.0
        } else {
            (log_b_mean - log_mu).exp_m1()
        };
        if !r.is_finite() {
            return Err(VNextError::Numerical(
                "overflowing normalized proposal bridge observable".into(),
            ));
        }
        rel_b_rep_means.push(r);
    }

    // 1. Autocorrelation-adjusted posterior relative variance via split bulk ESS.
    let var_rel_a = variance(&all_rel_a);
    let non_empty_chains: Vec<&[f64]> = rel_a_by_chain
        .iter()
        .filter(|c| c.len() >= 4)
        .map(Vec::as_slice)
        .collect();
    let ess_1 = if !non_empty_chains.is_empty() {
        let raw_ess = bulk_ess(&non_empty_chains);
        if raw_ess.is_finite() && raw_ess > 0.0 {
            raw_ess.clamp(1.0, n1 as f64)
        } else {
            (non_empty_chains.len() as f64).max(1.0)
        }
    } else {
        (rel_a_by_chain.len() as f64).max(1.0)
    };
    let v1_ess = var_rel_a / ess_1;

    // 2. Independent digital-shift RQMC replicate relative variance for proposal draws.
    let r_f = rel_b_rep_means.len() as f64;
    let v2_rqmc = variance(&rel_b_rep_means) / r_f;
    if !v1_ess.is_finite() || v1_ess < 0.0 || !v2_rqmc.is_finite() || v2_rqmc < 0.0 {
        return Err(VNextError::Numerical(
            "non-finite or negative bridge variance component".into(),
        ));
    }

    // 3. Per-chain relative means for cross-fold between-chain variance.
    let chain_rel_scores: Vec<f64> = rel_a_by_chain
        .iter()
        .map(|rel_ch| {
            if rel_ch.is_empty() {
                0.0
            } else {
                rel_ch.iter().sum::<f64>() / (rel_ch.len() as f64)
            }
        })
        .collect();

    Ok(FoldBridgeStats {
        log_z: c_f,
        v1_ess,
        v2_rqmc,
        chain_rel_scores,
    })
}

/// Core cross-fitted 2-fold Meng–Wong bridge estimator parameterized by compile-time
/// normalization tag `N: NormTag` (0 bytes, 0 runtime provenance checks in the hot loop).
///
/// Restricted to `pub(super)` so external callers must enter through [`NormGuard`]-validated
/// public entry points (`run_cross_fit_bridge_exact*`, `run_cross_fit_bridge_relative*`, or
/// `FrozenPullbackTarget<'_, T, F, ExactNorm>::run_cross_fit_bridge_exact*`).
pub(super) fn run_cross_fit_bridge_core<T, F, N>(
    target: &T,
    proof: N::Proof,
    chains: &[Vec<Vec<f64>>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
    moment_dim: usize,
    map_moments: F,
) -> Result<TaggedIntegralEstimate<N>, VNextError>
where
    T: Target + Sync + ?Sized,
    F: Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), VNextError> + Sync,
    N: NormTag,
{
    if v06_output_contract_allows_rqmc(output_contract_tag(contract)) != 1 {
        return Err(VNextError::InvalidInput(
            "RQMC/antithetic integral estimation is forbidden under OutputContract::IndependentBatch"
                .into(),
        ));
    }
    let dim = target.dim();
    if dim == 0 || moment_dim == 0 {
        return Err(VNextError::InvalidInput("zero-dimensional target".into()));
    }

    let valid_chains: Vec<&[Vec<f64>]> = chains
        .iter()
        .filter(|c| c.len() >= 4)
        .map(Vec::as_slice)
        .collect();
    let total_chain_draws: usize = valid_chains.iter().map(|c| c.len()).sum();
    let min_budget_for_bridge = (2 * BRIDGE_REPLICATES_PER_FOLD * 2 + 8) as u64;
    if valid_chains.is_empty() || total_chain_draws < 16 || budget < min_budget_for_bridge {
        let pilot: Vec<Vec<f64>> = chains.iter().flatten().cloned().collect();
        return run_integral_estimate_mapped_tagged::<T, F, N>(
            target,
            proof,
            &pilot,
            contract,
            seed,
            budget,
            moment_dim,
            map_moments,
        );
    }

    // Build disjoint time halves `H_0` and `H_1` preserving per-chain structure.
    let mut halves_by_chain: [Vec<&[Vec<f64>]>; 2] = [
        Vec::with_capacity(valid_chains.len()),
        Vec::with_capacity(valid_chains.len()),
    ];
    for ch in &valid_chains {
        let mid = ch.len() / 2;
        halves_by_chain[0].push(&ch[..mid]);
        halves_by_chain[1].push(&ch[mid..]);
    }

    // Stride-subsample held-out posterior draws only if evaluating all of them would exceed 50%
    // of the budget, keeping uniform time spacing within every chain for exact `bulk_ess`.
    let max_p_total = ((budget / 2) as usize).max(8);
    let p_stride = total_chain_draws.div_ceil(max_p_total).max(1);
    let eval_p_per_fold: usize = halves_by_chain[0]
        .iter()
        .map(|c| c.len().div_ceil(p_stride))
        .sum::<usize>()
        + halves_by_chain[1]
            .iter()
            .map(|c| c.len().div_ceil(p_stride))
            .sum::<usize>();
    let rem_for_q = budget.saturating_sub(eval_p_per_fold as u64);
    let n_reps_per_fold = BRIDGE_REPLICATES_PER_FOLD;
    let max_pairs_per_rep = (rem_for_q / ((2 * n_reps_per_fold * 2) as u64)) as usize;
    if max_pairs_per_rep == 0 {
        let pilot: Vec<Vec<f64>> = chains.iter().flatten().cloned().collect();
        return run_integral_estimate_mapped_tagged::<T, F, N>(
            target,
            proof,
            &pilot,
            contract,
            seed,
            budget,
            moment_dim,
            map_moments,
        );
    }
    let pairs_per_rep = max_pairs_per_rep
        .checked_next_power_of_two()
        .map_or(max_pairs_per_rep, |p| {
            if p > max_pairs_per_rep { p / 2 } else { p }
        })
        .max(1);
    let points_per_rep = 2 * pairs_per_rep;
    let sobol = SobolNet::new(dim + 2);
    let sobol_dirs = sobol.dirs();

    let mut fold_stats: Vec<FoldBridgeStats> = Vec::with_capacity(2);
    let mut all_lw = Vec::with_capacity(2 * n_reps_per_fold * points_per_rep);
    let mut rep_means = vec![Vec::with_capacity(2 * n_reps_per_fold); moment_dim];
    let mut rep_m2 = vec![Vec::with_capacity(2 * n_reps_per_fold); moment_dim];
    let mut total_evals = 0_u64;
    let mut defensive_alpha = BRIDGE_SINGLE_ALPHA;

    for fold in 0..2 {
        let train_chains = &halves_by_chain[fold];
        let eval_chains = &halves_by_chain[1 - fold];

        let train_slices: Vec<&[f64]> = train_chains
            .iter()
            .flat_map(|ch| ch.iter().map(Vec::as_slice))
            .collect();
        let proposal = fit_bridge_proposal_from_slices(&train_slices, dim)?;
        if fold == 0 {
            defensive_alpha = proposal.defensive_alpha();
        }

        // 1. Evaluate held-out posterior draws `P_f = H_{1-f}` against frozen `q_f`.
        let chain_l1_res: Vec<Result<Vec<f64>, VNextError>> =
            par::par_map(eval_chains.len(), |c_idx| {
                let ch = eval_chains[c_idx];
                let mut lws = Vec::with_capacity(ch.len().div_ceil(p_stride));
                for x in ch.iter().step_by(p_stride) {
                    let lp = target.log_density(x);
                    let lq = proposal.log_density(x);
                    lws.push(checked_bridge_log_ratio(lp, lq)?);
                }
                Ok(lws)
            });
        let mut chain_l1 = Vec::with_capacity(chain_l1_res.len());
        for ch_res in chain_l1_res {
            let ch_lw = ch_res?;
            total_evals += ch_lw.len() as u64;
            chain_l1.push(ch_lw);
        }
        let l1_flat: Vec<f64> = chain_l1.iter().flatten().copied().collect();

        // 2. Evaluate `n_reps_per_fold` independent digital-shift RQMC replicates from `q_f`.
        let rep_evals_res: Vec<Result<(Vec<f64>, Vec<f64>), VNextError>> =
            par::par_map(n_reps_per_fold, |r| {
                eval_bridge_rqmc_replicate(
                    &target,
                    &proposal,
                    sobol_dirs,
                    seed,
                    fold,
                    r,
                    pairs_per_rep,
                )
            });
        total_evals += (n_reps_per_fold * points_per_rep) as u64;

        let mut rep_l2 = Vec::with_capacity(n_reps_per_fold);
        for rep_res in rep_evals_res {
            let (rep_lw, rep_xs) = rep_res?;
            all_lw.extend_from_slice(&rep_lw);
            // Accumulate RQMC importance-weighted moments when the replicate hits finite mass.
            let lz_r = log_sum_exp(&rep_lw) - (points_per_rep as f64).ln();
            if lz_r.is_finite() {
                let w_r = normalize_log_weights(&rep_lw);
                if w_r.iter().all(|w| w.is_finite()) && w_r.iter().sum::<f64>() > 0.0 {
                    let mut m1_acc = vec![0.0_f64; moment_dim];
                    let mut m2_acc = vec![0.0_f64; moment_dim];
                    let mut all_ok = true;
                    for (idx, &wi) in w_r.iter().enumerate() {
                        if wi == 0.0 {
                            continue;
                        }
                        let x = &rep_xs[idx * dim..(idx + 1) * dim];
                        let (m1_x, m2_x) = map_moments(x)?;
                        if m1_x.len() != moment_dim || m2_x.len() != moment_dim {
                            return Err(VNextError::InvalidInput(
                                "mapped moment dimension mismatch".into(),
                            ));
                        }
                        for j in 0..moment_dim {
                            if !m1_x[j].is_finite() || !m2_x[j].is_finite() {
                                all_ok = false;
                                break;
                            }
                            m1_acc[j] += wi * m1_x[j];
                            m2_acc[j] += wi * m2_x[j];
                        }
                        if !all_ok {
                            break;
                        }
                    }
                    if all_ok {
                        for j in 0..moment_dim {
                            rep_means[j].push(m1_acc[j]);
                            rep_m2[j].push(m2_acc[j]);
                        }
                    }
                }
            }
            rep_l2.push(rep_lw);
        }
        let l2_flat: Vec<f64> = rep_l2.iter().flatten().copied().collect();

        let c_f = solve_meng_wong_bridge(&l1_flat, &l2_flat)?;
        let stats = fold_bridge_stats(&chain_l1, &rep_l2, c_f)?;
        fold_stats.push(stats);
    }

    let s0 = &fold_stats[0];
    let s1 = &fold_stats[1];
    // Cross-fitted log-scale bridge estimate (geometric mean of fold Z estimates).
    let log_z_hat = 0.5 * (s0.log_z + s1.log_z);

    // Cross-fit variance combining:
    // - Independent proposal RQMC variance: `0.25 * (v2_0 + v2_1)` (disjoint RNG streams)
    // - Correlation-safe posterior variance (`CrossFitBridgeAndImhThin.lean`:
    //   `cross_fit_var_le_avg`): `0.5 * (v1_ess_0 + v1_ess_1)` (accounts for arbitrary
    //   dependence between folds whose proposals are fitted on opposite chain halves)
    // - Full-chain between-chain empirical posterior variance (automatically captures any
    //   slow mixing or within-chain lag correlation across both halves)
    // - Fold-discrepancy guard `0.25 * (c_0 - c_1)^2` against non-stationary drift.
    let v2_pooled = 0.25 * (s0.v2_rqmc + s1.v2_rqmc);
    let v1_ess_pooled = 0.5 * (s0.v1_ess + s1.v1_ess);
    let n_ch = valid_chains.len();
    let v1_chains_full = if n_ch >= 2 {
        let full_chain_scores: Vec<f64> = (0..n_ch)
            .map(|c| 0.5 * (s0.chain_rel_scores[c] + s1.chain_rel_scores[c]))
            .collect();
        variance(&full_chain_scores) / (n_ch as f64)
    } else {
        0.0
    };
    let v_fold_disc = 0.25 * (s0.log_z - s1.log_z).powi(2);
    if !log_z_hat.is_finite()
        || !v1_ess_pooled.is_finite()
        || v1_ess_pooled < 0.0
        || !v1_chains_full.is_finite()
        || v1_chains_full < 0.0
        || !v2_pooled.is_finite()
        || v2_pooled < 0.0
        || !v_fold_disc.is_finite()
        || v_fold_disc < 0.0
    {
        return Err(VNextError::Numerical(
            "non-finite cross-fit bridge evidence or variance component".into(),
        ));
    }
    let v1_pooled = v1_ess_pooled.max(v1_chains_full);
    let log_z_mcse = (v1_pooled + v2_pooled).max(v_fold_disc).sqrt();
    if !log_z_mcse.is_finite() || log_z_mcse < 0.0 {
        return Err(VNextError::Numerical(
            "non-finite cross-fit bridge MCSE".into(),
        ));
    }

    let n_valid_moment_reps = rep_means.first().map_or(0, Vec::len);
    let (mean_estimate, mean_mcse, second_moment_estimate) = if n_valid_moment_reps >= 2 {
        let r_f = n_valid_moment_reps as f64;
        let mut m1 = Vec::with_capacity(moment_dim);
        let mut mcse = Vec::with_capacity(moment_dim);
        let mut m2 = Vec::with_capacity(moment_dim);
        for j in 0..moment_dim {
            m1.push(rep_means[j].iter().sum::<f64>() / r_f);
            mcse.push(variance(&rep_means[j]).sqrt() / r_f.sqrt());
            m2.push(rep_m2[j].iter().sum::<f64>() / r_f);
        }
        (m1, mcse, m2)
    } else {
        // Fallback to mapped chain moments when every RQMC replicate had extreme weight sparsity.
        let mut ch_m1 = vec![Vec::with_capacity(n_ch); moment_dim];
        let mut ch_m2 = vec![Vec::with_capacity(n_ch); moment_dim];
        for ch in &valid_chains {
            let mut m1_c = vec![0.0_f64; moment_dim];
            let mut m2_c = vec![0.0_f64; moment_dim];
            let mut cnt = 0_usize;
            for x in ch.iter().step_by(p_stride) {
                let (m1_x, m2_x) = map_moments(x)?;
                for j in 0..moment_dim {
                    m1_c[j] += m1_x[j];
                    m2_c[j] += m2_x[j];
                }
                cnt += 1;
            }
            let nf = cnt.max(1) as f64;
            for j in 0..moment_dim {
                ch_m1[j].push(m1_c[j] / nf);
                ch_m2[j].push(m2_c[j] / nf);
            }
        }
        let cf = n_ch as f64;
        let mut m1 = Vec::with_capacity(moment_dim);
        let mut mcse = Vec::with_capacity(moment_dim);
        let mut m2 = Vec::with_capacity(moment_dim);
        for j in 0..moment_dim {
            m1.push(ch_m1[j].iter().sum::<f64>() / cf);
            mcse.push(if n_ch >= 2 {
                variance(&ch_m1[j]).sqrt() / cf.sqrt()
            } else {
                f64::NAN
            });
            m2.push(ch_m2[j].iter().sum::<f64>() / cf);
        }
        (m1, mcse, m2)
    };

    // Compile-time constant: `true` for `ExactNorm`, `false` for `UpToConstant`.
    let is_absolute_evidence = N::IS_EXACT;
    let normalization_provenance = if N::IS_EXACT {
        NormalizationProvenance::Exact
    } else {
        target.normalization()
    };
    let log_z_reliability = LogZReliability::from_mcse(log_z_mcse);
    let ess = kish_ess(&normalize_log_weights(&all_lw));
    let psis_khat = compute_hz_psis(&all_lw, TiedWeightsPolicy::Undefined)
        .k_hat
        .unwrap_or(f64::NAN);

    Ok(TaggedIntegralEstimate::from_proof(
        proof,
        IntegralEstimateSummary {
            normalization_provenance,
            is_absolute_evidence,
            log_z_reliability,
            absolute_log_z_hat: (is_absolute_evidence && log_z_reliability.is_reliable())
                .then_some(log_z_hat),
            log_z_lb: None,
            log_z_ub: None,
            log_z_hat,
            log_z_mcse,
            mean_estimate,
            mean_mcse,
            second_moment_estimate,
            kish_ess: ess,
            psis_khat,
            defensive_alpha,
            n_replicates: 2 * n_reps_per_fold,
            points_per_replicate: points_per_rep,
            total_evals,
        },
    ))
}

/// Compile-time [`ExactNorm`]-bounded cross-fitted 2-fold Meng–Wong bridge estimator with
/// custom moment mapping.
///
/// Structurally guarantees `is_absolute_evidence == true` with zero runtime normalization checks
/// inside the bridge engine. Passing an [`UpToConstant`] guard is a compile-time error.
///
/// # Errors
/// See [`run_cross_fit_bridge_integral_estimate_mapped`].
pub fn run_cross_fit_bridge_exact_mapped<T, F>(
    target: NormGuard<'_, T, ExactNorm>,
    chains: &[Vec<Vec<f64>>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
    moment_dim: usize,
    map_moments: F,
) -> Result<ExactIntegralEstimate, VNextError>
where
    T: Target + Sync + ?Sized,
    F: Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), VNextError> + Sync,
{
    run_cross_fit_bridge_core::<T, F, ExactNorm>(
        target.inner(),
        target.proof(),
        chains,
        contract,
        seed,
        budget,
        moment_dim,
        map_moments,
    )
}

/// Compile-time [`ExactNorm`]-bounded cross-fitted 2-fold Meng–Wong bridge estimator in identity
/// coordinates (`x`, `x^2`).
///
/// Structurally guarantees `is_absolute_evidence == true` and returns [`ExactIntegralEstimate`].
/// Passing an [`UpToConstant`] target is rejected at compile time:
///
/// ```compile_fail,E0308
/// use numenomics_cascade::cascade::engine::integral_estimate::run_cross_fit_bridge_exact;
/// use numenomics_cascade::cascade::engine::OutputContract;
/// use numenomics_cascade::target::FnTarget;
/// use numenomics_core::oracle::NormGuard;
///
/// let target = FnTarget::new(
///     2,
///     |x| -0.5 * (x[0] * x[0] + x[1] * x[1]),
///     |x, g| { g[0] = -x[0]; g[1] = -x[1]; -0.5 * (x[0] * x[0] + x[1] * x[1]) },
/// );
/// let chains = vec![vec![vec![0.0, 0.0]; 16]; 2];
/// let up_to_const = NormGuard::up_to_constant(&target);
/// // Compile error: expected `NormGuard<'_, _, ExactNorm>`, found `NormGuard<'_, _, UpToConstant>`.
/// let _ = run_cross_fit_bridge_exact(up_to_const, &chains, OutputContract::IntegralEstimate, 1, 512);
/// ```
///
/// # Errors
/// See [`run_cross_fit_bridge_integral_estimate_mapped`].
pub fn run_cross_fit_bridge_exact<T: Target + Sync + ?Sized>(
    target: NormGuard<'_, T, ExactNorm>,
    chains: &[Vec<Vec<f64>>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
) -> Result<ExactIntegralEstimate, VNextError> {
    let dim = target.dim();
    run_cross_fit_bridge_exact_mapped(target, chains, contract, seed, budget, dim, |x| {
        let m2 = x.iter().map(|v| v * v).collect();
        Ok((x.to_vec(), m2))
    })
}

/// Relative / up-to-constant cross-fitted 2-fold Meng–Wong bridge estimator with custom moment
/// mapping.
///
/// Accepts any [`NormGuard<'_, T, N>`] (both [`UpToConstant`] and [`ExactNorm`] via zero-cost
/// weakening) and returns [`RelativeIntegralEstimate`] (`is_absolute_evidence == false`
/// structurally guaranteed).
///
/// # Errors
/// See [`run_cross_fit_bridge_integral_estimate_mapped`].
pub fn run_cross_fit_bridge_relative_mapped<T, F, N>(
    target: NormGuard<'_, T, N>,
    chains: &[Vec<Vec<f64>>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
    moment_dim: usize,
    map_moments: F,
) -> Result<RelativeIntegralEstimate, VNextError>
where
    T: Target + Sync + ?Sized,
    F: Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), VNextError> + Sync,
    N: NormTag,
{
    run_cross_fit_bridge_core::<T, F, UpToConstant>(
        target.inner(),
        (),
        chains,
        contract,
        seed,
        budget,
        moment_dim,
        map_moments,
    )
}

/// Relative / up-to-constant cross-fitted 2-fold Meng–Wong bridge estimator in identity
/// coordinates (`x`, `x^2`).
///
/// Structurally guarantees `is_absolute_evidence == false` and returns
/// [`RelativeIntegralEstimate`].
///
/// # Errors
/// See [`run_cross_fit_bridge_integral_estimate_mapped`].
pub fn run_cross_fit_bridge_relative<T: Target + Sync + ?Sized, N: NormTag>(
    target: NormGuard<'_, T, N>,
    chains: &[Vec<Vec<f64>>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
) -> Result<RelativeIntegralEstimate, VNextError> {
    let dim = target.dim();
    run_cross_fit_bridge_relative_mapped(target, chains, contract, seed, budget, dim, |x| {
        let m2 = x.iter().map(|v| v * v).collect();
        Ok((x.to_vec(), m2))
    })
}

/// Cross-fitted 2-fold optimal Meng–Wong bridge sampling + RQMC integral estimator
/// (`CrossFitBridgeAndImhThin.lean`).
///
/// Converts runtime normalization provenance ONCE at the boundary via [`NormGuard::try_exact`]
/// into either [`run_cross_fit_bridge_exact_mapped`] (`ExactNorm`) or
/// [`run_cross_fit_bridge_relative_mapped`] (`UpToConstant`).
///
/// Splits each MCMC chain into disjoint first/second time halves `H_0` and `H_1`, fits a frozen
/// proposal `q_f` strictly on `H_f` (upgrading to a 2-component Student-t_5 neck+mouth mixture on
/// funnels/bimodal geometries), evaluates held-out posterior draws `H_{1-f}` and `16` independent
/// digital-shift RQMC replicates from `q_f`, solves the unique Meng–Wong estimating equation, and
/// computes an autocorrelation-aware, chain-validated standard error.
///
/// Falls back to [`run_integral_estimate_mapped`] if the supplied chains do not have enough draws
/// per chain to form two non-empty time halves.
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] if called under [`OutputContract::IndependentBatch`] or on
/// a zero-dimensional target/moment vector, or [`VNextError::Numerical`] if proposal fitting or
/// bridge root-finding fails.
pub fn run_cross_fit_bridge_integral_estimate_mapped<T, F>(
    target: &T,
    chains: &[Vec<Vec<f64>>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
    moment_dim: usize,
    map_moments: F,
) -> Result<IntegralEstimateSummary, VNextError>
where
    T: Target + Sync,
    F: Fn(&[f64]) -> Result<(Vec<f64>, Vec<f64>), VNextError> + Sync,
{
    let wrapped = TargetNormRef::new(target);
    if let Ok(exact) = NormGuard::<_, ExactNorm>::try_exact(&wrapped) {
        run_cross_fit_bridge_core::<T, F, ExactNorm>(
            target,
            exact.proof(),
            chains,
            contract,
            seed,
            budget,
            moment_dim,
            map_moments,
        )
        .map(ExactIntegralEstimate::into_summary)
    } else {
        run_cross_fit_bridge_core::<T, F, UpToConstant>(
            target,
            (),
            chains,
            contract,
            seed,
            budget,
            moment_dim,
            map_moments,
        )
        .map(RelativeIntegralEstimate::into_summary)
    }
}

/// Cross-fitted 2-fold optimal Meng–Wong bridge sampling + RQMC integral estimator in identity
/// coordinates (`x`, `x^2`).
///
/// # Errors
/// See [`run_cross_fit_bridge_integral_estimate_mapped`].
pub fn run_cross_fit_bridge_integral_estimate<T: Target + Sync>(
    target: &T,
    chains: &[Vec<Vec<f64>>],
    contract: OutputContract,
    seed: u64,
    budget: u64,
) -> Result<IntegralEstimateSummary, VNextError> {
    let dim = target.dim();
    run_cross_fit_bridge_integral_estimate_mapped(
        target,
        chains,
        contract,
        seed,
        budget,
        dim,
        |x| {
            let m2 = x.iter().map(|v| v * v).collect();
            Ok((x.to_vec(), m2))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact normalized 4D correlated Gaussian shifted by `mu`.
    struct CorrelatedGaussian4D {
        mu: [f64; 4],
        chol: [f64; 16],
        log_det_chol: f64,
    }

    impl CorrelatedGaussian4D {
        fn new() -> Self {
            let mu = [1.2, -0.8, 0.5, 2.0];
            let mut cov = [
                1.0, 0.5, 0.25, 0.1, 0.5, 1.5, 0.4, 0.2, 0.25, 0.4, 0.8, 0.3, 0.1, 0.2, 0.3, 1.2,
            ];
            numenomics_ir::linalg::cholesky_f64(&mut cov, 4).unwrap();
            let log_det_chol = linalg::chol_log_det(&cov, 4) * 0.5;
            Self {
                mu,
                chol: cov,
                log_det_chol,
            }
        }
    }

    impl Target for CorrelatedGaussian4D {
        fn dim(&self) -> usize {
            4
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut diff = [
                x[0] - self.mu[0],
                x[1] - self.mu[1],
                x[2] - self.mu[2],
                x[3] - self.mu[3],
            ];
            linalg::solve_lower(&self.chol, 4, &mut diff);
            let q: f64 = diff.iter().map(|v| v * v).sum();
            -4.0 * HALF_LN_2PI - self.log_det_chol - 0.5 * q
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let lp = self.log_density(x);
            let mut diff = [
                x[0] - self.mu[0],
                x[1] - self.mu[1],
                x[2] - self.mu[2],
                x[3] - self.mu[3],
            ];
            linalg::solve_lower(&self.chol, 4, &mut diff);
            linalg::solve_upper_t(&self.chol, 4, &mut diff);
            for j in 0..4 {
                grad[j] = -diff[j];
            }
            lp
        }
    }

    #[test]
    fn independent_batch_contract_is_strictly_rejected() {
        let target = CorrelatedGaussian4D::new();
        let err = run_integral_estimate(&target, &[], OutputContract::IndependentBatch, 42, 4096);
        assert!(err.is_err());
    }

    #[test]
    fn integral_estimate_recovers_4d_correlated_gaussian_with_rqmc_gain() {
        let target = CorrelatedGaussian4D::new();
        let mut rng = Substream::new(77, PhaseDomain::Pilot, 0, 0);
        let mut pilot_draws = Vec::with_capacity(64);
        for _ in 0..64 {
            let z = [
                rng.normal_f64(),
                rng.normal_f64(),
                rng.normal_f64(),
                rng.normal_f64(),
            ];
            let delta = linalg::mul_lower(&target.chol, 4, &z);
            pilot_draws.push((0..4).map(|j| target.mu[j] + delta[j]).collect());
        }

        let summary = run_integral_estimate(
            &target,
            &pilot_draws,
            OutputContract::IntegralEstimate,
            99,
            8 * 256 + 1024,
        )
        .expect("integral estimate succeeds");

        assert_eq!(summary.n_replicates, 8);
        assert!(
            summary.log_z_hat.abs() < 0.02,
            "log_z_hat={} (expected 0.0)",
            summary.log_z_hat
        );
        assert!(summary.defensive_alpha >= 0.02 && summary.defensive_alpha <= 0.12);
        assert!(summary.kish_ess > 0.0);

        let total_pts = (summary.n_replicates * summary.points_per_replicate) as f64;
        for j in 0..4 {
            let err = (summary.mean_estimate[j] - target.mu[j]).abs();
            assert!(
                err < 0.01,
                "mean[{j}]={} exact={} err={err}",
                summary.mean_estimate[j],
                target.mu[j]
            );
            // i.i.d. MCSE for coordinate j would be `sqrt(Var(x_j) / total_pts)`.
            let true_var: f64 = (0..=j).map(|k| target.chol[j * 4 + k].powi(2)).sum();
            let iid_mcse = (true_var / total_pts).sqrt();
            assert!(
                summary.mean_mcse[j] < iid_mcse,
                "coord {j}: rqmc mcse={} should beat iid mcse={iid_mcse}",
                summary.mean_mcse[j]
            );
        }
    }

    #[test]
    fn factorized_leaf_lift_matches_analytic_normalizing_constant_and_mean() {
        // 2-block non-Gaussian factorized target given fixed core `u`:
        //   Block 0: z_0 ~ Exp(lambda=1) proposal, f_0(z_0) = exp(-2 * z_0)  (exact Z_0 = 0.5, E[z_0] = 0.5)
        //   Block 1: z_1 ~ Uniform(0, 1) proposal, f_1(z_1) = 3 * z_1^2      (exact Z_1 = 1.0, E[z_1] = 0.75)
        // Outer factor g(u) / q_U(u) = 2.0  =>  exact E[A] = 2.0 * 0.5 * 1.0 = 1.0.
        let n_trials = 4_000;
        let k_j = 8usize;
        let mut sum_a = 0.0;
        let mut sum_a_z0 = 0.0;
        let mut sum_a_z1 = 0.0;

        for t in 0..n_trials {
            let mut rng = Substream::new(2026, PhaseDomain::Production, t as u32, 0);

            let mut c0 = Vec::with_capacity(k_j);
            let mut lw0 = Vec::with_capacity(k_j);
            let mut c1 = Vec::with_capacity(k_j);
            let mut lw1 = Vec::with_capacity(k_j);
            for _ in 0..k_j {
                let u0 = rng.uniform_f64();
                let z0 = -u0.ln();
                c0.push(vec![z0]);
                // ln(exp(-2*z0) / exp(-z0)) = -z0
                lw0.push(-z0);

                let z1 = rng.uniform_f64();
                c1.push(vec![z1]);
                // ln(3*z1^2 / 1)
                lw1.push((3.0 * z1 * z1).ln());
            }

            let blocks = [
                LeafBlockCandidates {
                    candidates: &c0,
                    log_weights: &lw0,
                },
                LeafBlockCandidates {
                    candidates: &c1,
                    log_weights: &lw1,
                },
            ];
            let lift =
                eval_factorized_leaf_lift(2.0_f64.ln(), &blocks, &mut rng).expect("lift succeeds");
            sum_a += lift.outer_weight;
            sum_a_z0 += lift.outer_weight * lift.selected_leaves[0][0];
            sum_a_z1 += lift.outer_weight * lift.selected_leaves[1][0];
        }

        let z_est = sum_a / (n_trials as f64);
        let ez0 = sum_a_z0 / sum_a;
        let ez1 = sum_a_z1 / sum_a;

        assert!((z_est - 1.0).abs() < 0.04, "z_est={z_est} expected 1.0");
        assert!((ez0 - 0.5).abs() < 0.03, "ez0={ez0} expected 0.5");
        assert!((ez1 - 0.75).abs() < 0.03, "ez1={ez1} expected 0.75");

        // Zero-sum safety check: all `-inf` log weights produce `outer_weight == 0.0` cleanly.
        let c_zero = vec![vec![0.0], vec![1.0]];
        let lw_zero = vec![f64::NEG_INFINITY, f64::NEG_INFINITY];
        let mut rng = Substream::new(9, PhaseDomain::Production, 0, 0);
        let zero_lift = eval_factorized_leaf_lift(
            0.0,
            &[LeafBlockCandidates {
                candidates: &c_zero,
                log_weights: &lw_zero,
            }],
            &mut rng,
        )
        .expect("zero-sum safe");
        assert_eq!(zero_lift.outer_weight, 0.0);
        assert_eq!(zero_lift.log_outer_weight, f64::NEG_INFINITY);
    }

    #[test]
    fn adversarial_factorized_leaf_lift_accumulates_in_log_space() {
        // Astra P0.6: [800.0, -800.0] must cancel cleanly in log space to 1.0 (not inf * 0 = 0).
        let c0 = vec![vec![0.0]];
        let c1 = vec![vec![1.0]];
        let blocks = [
            LeafBlockCandidates {
                candidates: &c0,
                log_weights: &[800.0],
            },
            LeafBlockCandidates {
                candidates: &c1,
                log_weights: &[-800.0],
            },
        ];
        let mut rng = Substream::new(13, PhaseDomain::Production, 0, 0);
        let lift = eval_factorized_leaf_lift(0.0, &blocks, &mut rng).expect("must not overflow");
        assert!((lift.log_outer_weight - 0.0).abs() < 1e-12);
        assert!((lift.outer_weight - 1.0).abs() < 1e-12);

        // NaN or +inf must return None rather than masquerading as zero mass.
        let bad = [LeafBlockCandidates {
            candidates: &c0,
            log_weights: &[f64::NAN],
        }];
        assert!(eval_factorized_leaf_lift(0.0, &bad, &mut rng).is_none());
        let inf_bad = [LeafBlockCandidates {
            candidates: &c0,
            log_weights: &[f64::INFINITY],
        }];
        assert!(eval_factorized_leaf_lift(0.0, &inf_bad, &mut rng).is_none());
    }

    #[test]
    fn adversarial_zero_weight_uniform_returns_error_not_zero_mean() {
        // Astra P0.7: Uniform(1e6, 1e6+1) with pilot near 0 gives all -inf weights;
        // must return Err rather than Ok(mean_estimate = [0.0]).
        struct FarUniform;
        impl Target for FarUniform {
            fn dim(&self) -> usize {
                1
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                if (1_000_000.0..=1_000_001.0).contains(&x[0]) {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                grad[0] = 0.0;
                self.log_density(x)
            }
        }
        let target = FarUniform;
        let pilot = vec![vec![0.0], vec![0.1], vec![-0.1], vec![0.2]];
        let res = run_integral_estimate(&target, &pilot, OutputContract::IntegralEstimate, 7, 1024);
        assert!(
            res.is_err(),
            "zero-weight IntegralEstimate must return Err, got {res:?}"
        );
    }

    #[test]
    fn fast_sobol_primitivity_and_gray_stepping_are_bit_identical_to_reference() {
        fn poly_mod_gf2(mut p: u64, q: u64, deg_q: u32) -> u64 {
            while p != 0 {
                let deg_p = p.ilog2();
                if deg_p < deg_q {
                    break;
                }
                p ^= q << (deg_p - deg_q);
            }
            p
        }
        fn is_irreducible_ref(poly: u64, deg: u32) -> bool {
            for d in 1..=(deg / 2) {
                let start = 1u64 << d;
                let end = 1u64 << (d + 1);
                for div in (start | 1)..end {
                    if (div & 1) == 0 {
                        continue;
                    }
                    if poly_mod_gf2(poly, div, d) == 0 {
                        return false;
                    }
                }
            }
            true
        }
        fn next_prim_ref(deg: &mut u32, a: &mut u32) -> (u32, u32) {
            loop {
                let s = *deg;
                let limit = 1u32 << (s - 1);
                while *a < limit {
                    let cur_a = *a;
                    *a += 1;
                    let poly = (1u64 << s) | (u64::from(cur_a) << 1) | 1u64;
                    if is_irreducible_ref(poly, s) {
                        let order = (1u64 << s) - 1;
                        let mut x_pow = 1u64;
                        let mut is_prim = true;
                        for step in 1..order {
                            x_pow = poly_mod_gf2(x_pow << 1, poly, s);
                            if x_pow == 1 && step < order {
                                is_prim = false;
                                break;
                            }
                        }
                        if is_prim {
                            return (s, cur_a);
                        }
                    }
                }
                *deg += 1;
                *a = 0;
            }
        }

        // Verify first 200 generated primitive polynomials (beyond the 12 presets) match bit-for-bit.
        let mut r_deg = 6u32;
        let mut r_a = 1u32;
        let mut f_deg = 6u32;
        let mut f_a = 1u32;
        let mut pf = SobolNet::distinct_prime_factors((1u64 << f_deg) - 1);
        for k in 0..200 {
            let ref_pair = next_prim_ref(&mut r_deg, &mut r_a);
            let fast_pair = SobolNet::next_primitive_poly(&mut f_deg, &mut f_a, &mut pf);
            assert_eq!(ref_pair, fast_pair, "mismatch at generated poly {k}");
        }

        // Verify Antonov-Saleev incremental Gray-code stepping matches direct raw_point bit-for-bit.
        let net = SobolNet::new(64);
        let dirs = net.dirs();
        let mut state = vec![0u32; 64];
        for i in 0..128usize {
            if i > 0 {
                let c = i.trailing_zeros() as usize;
                for (st, dir) in state.iter_mut().zip(dirs) {
                    *st ^= dir[c];
                }
            }
            let gray = i ^ (i >> 1);
            for (d, dir) in dirs.iter().enumerate() {
                let mut acc = 0u32;
                let mut g = gray;
                let mut bit = 0usize;
                while g != 0 && bit < 32 {
                    if (g & 1) != 0 {
                        acc ^= dir[bit];
                    }
                    g >>= 1;
                    bit += 1;
                }
                assert_eq!(state[d], acc, "Gray step mismatch at idx={i} dim={d}");
            }
        }
    }

    #[test]
    fn diagonal_proposal_matches_dense_cholesky_exact_parity() {
        let dim = 24;
        let mut rng = Substream::new(314, PhaseDomain::Pilot, 0, 0);
        // `draws.len() == dim + 1` triggers the O(D) diagonal path.
        let draws: Vec<Vec<f64>> = (0..=dim)
            .map(|_| {
                (0..dim)
                    .map(|j| 0.1 * j as f64 + (1.0 + 0.05 * j as f64) * rng.normal_f64())
                    .collect()
            })
            .collect();
        let (mu, scale) = fit_proposal_from_draws(&draws, dim).expect("fit diag");
        let ProposalScale::Diag(diag_s) = &scale else {
            panic!("expected Diag scale when draws.len() == dim + 1");
        };

        // Construct the equivalent dense diagonal Cholesky factor.
        let mut dense_chol = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            dense_chol[i * dim + i] = diag_s[i];
        }
        let prop_diag = FrozenDefensiveProposal::from_mu_scale(mu.clone(), scale, 0.05).unwrap();
        let prop_dense =
            FrozenDefensiveProposal::from_mu_scale(mu, ProposalScale::Dense(dense_chol), 0.05)
                .unwrap();

        assert!((prop_diag.log_det_chol - prop_dense.log_det_chol).abs() < 1e-13);
        let eps: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let mut d_diag = vec![0.0; dim];
        let mut d_dense = vec![0.0; dim];
        prop_diag.mul_lower_into(&eps, &mut d_diag);
        prop_dense.mul_lower_into(&eps, &mut d_dense);
        for j in 0..dim {
            assert!((d_diag[j] - d_dense[j]).abs() < 1e-14);
        }
        let sq: f64 = eps.iter().map(|v| v * v).sum();
        assert!(
            (prop_diag.log_pdf_from_whitened(sq) - prop_dense.log_pdf_from_whitened(sq)).abs()
                < 1e-13
        );
    }

    /// Exact normalized 10D Neal funnel: `v ~ N(0, 1.5^2)`, `x_i | v ~ N(0, exp(v))` (`log Z = 0`).
    struct NealFunnel10D;

    impl Target for NealFunnel10D {
        fn dim(&self) -> usize {
            10
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let v = x[0];
            let lp_v = -HALF_LN_2PI - 1.5_f64.ln() - 0.5 * (v / 1.5).powi(2);
            let inv_var = (-v).exp();
            let sq: f64 = x[1..].iter().map(|xi| xi * xi).sum();
            let lp_x = -9.0 * HALF_LN_2PI - 4.5 * v - 0.5 * sq * inv_var;
            lp_v + lp_x
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let v = x[0];
            let inv_var = (-v).exp();
            let sq: f64 = x[1..].iter().map(|xi| xi * xi).sum();
            grad[0] = -v / (1.5 * 1.5) - 4.5 + 0.5 * sq * inv_var;
            for j in 1..10 {
                grad[j] = -x[j] * inv_var;
            }
            self.log_density(x)
        }
    }

    #[test]
    fn cross_fit_bridge_recovers_10d_neal_funnel_without_negative_bias() {
        let target = NealFunnel10D;
        let mut lzs = Vec::new();
        let mut covered = 0_usize;
        for seed in 1_u64..=10 {
            // Draw 4 independent chains x 500 exact funnel samples.
            let mut chains = Vec::with_capacity(4);
            for c in 0..4_u32 {
                let mut rng = Substream::new(seed * 100 + 7, PhaseDomain::Pilot, c, 0);
                let mut ch = Vec::with_capacity(500);
                for _ in 0..500 {
                    let v = 1.5 * rng.normal_f64();
                    let sd = (0.5 * v).exp();
                    let mut x = Vec::with_capacity(10);
                    x.push(v);
                    for _ in 1..10 {
                        x.push(sd * rng.normal_f64());
                    }
                    ch.push(x);
                }
                chains.push(ch);
            }
            let summary = run_cross_fit_bridge_integral_estimate(
                &target,
                &chains,
                OutputContract::IntegralEstimate,
                seed,
                8_192,
            )
            .expect("cross-fit bridge succeeds on 10D Neal funnel");
            assert!(summary.log_z_hat.is_finite());
            assert!(summary.log_z_mcse.is_finite() && summary.log_z_mcse > 0.0);
            if summary.log_z_hat.abs() <= 2.0 * summary.log_z_mcse {
                covered += 1;
            }
            lzs.push(summary.log_z_hat);
        }
        let mean_lz = lzs.iter().sum::<f64>() / (lzs.len() as f64);
        assert!(
            mean_lz.abs() < 0.03,
            "10D Neal funnel bridge estimate biased: mean_lz={mean_lz:.5} (lzs={lzs:?})"
        );
        assert!(
            covered >= 8,
            "10D Neal funnel 95% CI under-covered: {covered}/10 (lzs={lzs:?})"
        );
    }

    #[test]
    fn cross_fit_bridge_calibrated_se_on_4d_correlated_gaussian() {
        let target = CorrelatedGaussian4D::new();
        let mut lzs = Vec::new();
        let mut covered = 0_usize;
        for seed in 1_u64..=12 {
            let mut chains = Vec::with_capacity(4);
            for c in 0..4_u32 {
                let mut rng = Substream::new(seed * 53 + 11, PhaseDomain::Pilot, c, 0);
                let mut ch = Vec::with_capacity(250);
                for _ in 0..250 {
                    let z = [
                        rng.normal_f64(),
                        rng.normal_f64(),
                        rng.normal_f64(),
                        rng.normal_f64(),
                    ];
                    let delta = linalg::mul_lower(&target.chol, 4, &z);
                    ch.push((0..4).map(|j| target.mu[j] + delta[j]).collect());
                }
                chains.push(ch);
            }
            let summary = run_cross_fit_bridge_integral_estimate(
                &target,
                &chains,
                OutputContract::IntegralEstimate,
                seed,
                4_096,
            )
            .expect("cross-fit bridge succeeds on 4D Gaussian");
            assert!(summary.log_z_hat.abs() < 0.03, "lz={}", summary.log_z_hat);
            if summary.log_z_hat.abs() <= 2.0 * summary.log_z_mcse {
                covered += 1;
            }
            lzs.push(summary.log_z_hat);
        }
        let mean_lz = lzs.iter().sum::<f64>() / (lzs.len() as f64);
        assert!(mean_lz.abs() < 0.01, "mean_lz={mean_lz:.5}");
        assert!(covered >= 10, "4D Gaussian 95% CI coverage={covered}/12");
    }

    #[test]
    fn cross_fit_bridge_rejects_nan_and_pos_inf_target_and_proposal_densities() {
        // Direct log-ratio validation: genuine `-inf` target is accepted, while `NaN`, `+inf`,
        // and any non-finite proposal log-density are explicitly rejected.
        assert_eq!(
            checked_bridge_log_ratio(f64::NEG_INFINITY, -1.5).unwrap(),
            f64::NEG_INFINITY
        );
        assert!(checked_bridge_log_ratio(f64::NAN, -1.5).is_err());
        assert!(checked_bridge_log_ratio(f64::INFINITY, -1.5).is_err());
        assert!(checked_bridge_log_ratio(-1.0, f64::NAN).is_err());
        assert!(checked_bridge_log_ratio(-1.0, f64::NEG_INFINITY).is_err());
        assert!(checked_bridge_log_ratio(-1.0, f64::INFINITY).is_err());
        assert!(checked_bridge_log_ratio(f64::MAX, -f64::MAX).is_err());
        assert!(checked_bridge_log_ratio(-f64::MAX, f64::MAX).is_err());

        // End-to-end target returning NaN or +inf outside a box MUST return Err (never silently
        // bias `log_z_hat` downward by treating NaN/+inf as zero mass).
        struct FaultyTarget {
            bad_val: f64,
        }
        impl Target for FaultyTarget {
            fn dim(&self) -> usize {
                1
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                if x[0].abs() <= 1.2 {
                    -HALF_LN_2PI - 0.5 * x[0] * x[0]
                } else {
                    self.bad_val
                }
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                grad[0] = -x[0];
                self.log_density(x)
            }
        }

        let mut chains = Vec::new();
        for c in 0..4_u32 {
            let mut rng = Substream::new(71, PhaseDomain::Pilot, c, 0);
            let mut ch = Vec::new();
            for _ in 0..64 {
                ch.push(vec![(0.4 * rng.normal_f64()).clamp(-1.0, 1.0)]);
            }
            chains.push(ch);
        }

        for bad_val in [f64::NAN, f64::INFINITY] {
            let target = FaultyTarget { bad_val };
            let res = run_cross_fit_bridge_integral_estimate(
                &target,
                &chains,
                OutputContract::IntegralEstimate,
                7,
                2_048,
            );
            assert!(
                res.is_err(),
                "bridge must reject bad target value {bad_val}, got {res:?}"
            );
        }
    }

    #[test]
    fn fold_bridge_stats_survives_extreme_small_overlap_mu_1e_200() {
        // Construct posterior and proposal log-ratios where `mu ~ 1e-200` (so `mu * mu`
        // underflows to `0.0` in IEEE-754 f64!), verifying log-space relative normalization
        // produces exact finite variances without `0/0` NaN.
        // At `c_f = 0`, `l1_i ~ +460.5` gives `a_i ~ (1 / s1) * exp(-460.5) ~ 1e-200`,
        // and `l2_j ~ -460.5` gives `b_j ~ (1 / s2) * exp(-460.5) ~ 1e-200`.
        let shift = 460.5_f64;
        let chain_l1: Vec<Vec<f64>> = (0..4)
            .map(|c| {
                (0..32)
                    .map(|i| shift + 0.1 * ((i as f64) - 16.0) + 0.05 * (c as f64))
                    .collect()
            })
            .collect();
        let rep_l2: Vec<Vec<f64>> = (0..16)
            .map(|r| {
                (0..16)
                    .map(|i| -shift + 0.1 * ((i as f64) - 8.0) + 0.03 * (r as f64))
                    .collect()
            })
            .collect();

        let stats = fold_bridge_stats(&chain_l1, &rep_l2, 0.0)
            .expect("log-space normalized bridge variance must survive mu ~ 1e-200");
        assert!(
            stats.v1_ess.is_finite() && stats.v1_ess > 0.0,
            "v1_ess={}",
            stats.v1_ess
        );
        assert!(
            stats.v2_rqmc.is_finite() && stats.v2_rqmc > 0.0,
            "v2_rqmc={}",
            stats.v2_rqmc
        );
        assert!(stats.chain_rel_scores.iter().all(|v| v.is_finite()));

        // Verify parity against a moderate shift (30.0) where linear `mu * mu ~ 1e-26` does not
        // underflow: in the asymptotic `|l - c_f| >> 1` regime, relative variances are invariant
        // to the constant shift!
        let mod_shift = 30.0_f64;
        let chain_l1_mod: Vec<Vec<f64>> = (0..4)
            .map(|c| {
                (0..32)
                    .map(|i| mod_shift + 0.1 * ((i as f64) - 16.0) + 0.05 * (c as f64))
                    .collect()
            })
            .collect();
        let rep_l2_mod: Vec<Vec<f64>> = (0..16)
            .map(|r| {
                (0..16)
                    .map(|i| -mod_shift + 0.1 * ((i as f64) - 8.0) + 0.03 * (r as f64))
                    .collect()
            })
            .collect();
        let stats_mod = fold_bridge_stats(&chain_l1_mod, &rep_l2_mod, 0.0).expect("mod shift");
        assert!(
            ((stats.v1_ess - stats_mod.v1_ess) / stats_mod.v1_ess).abs() < 1e-10,
            "v1_ess mismatch at mu=1e-200: {} vs {}",
            stats.v1_ess,
            stats_mod.v1_ess
        );
        assert!(
            ((stats.v2_rqmc - stats_mod.v2_rqmc) / stats_mod.v2_rqmc).abs() < 1e-10,
            "v2_rqmc mismatch at mu=1e-200: {} vs {}",
            stats.v2_rqmc,
            stats_mod.v2_rqmc
        );
    }

    #[test]
    fn log_z_reliability_mcse_gate_boundaries_and_withholding() {
        // Strict `< 0.3` boundary check (issue #317).
        assert_eq!(LogZReliability::from_mcse(0.0), LogZReliability::Reliable);
        assert_eq!(
            LogZReliability::from_mcse(0.2999),
            LogZReliability::Reliable
        );
        assert_eq!(
            LogZReliability::from_mcse(LOG_Z_MCSE_RELIABILITY_THRESHOLD),
            LogZReliability::Unreliable
        );
        assert_eq!(
            LogZReliability::from_mcse(0.307),
            LogZReliability::Unreliable
        );
        assert_eq!(
            LogZReliability::from_mcse(-1e-6),
            LogZReliability::Unreliable
        );
        assert_eq!(
            LogZReliability::from_mcse(f64::NAN),
            LogZReliability::Unreliable
        );
        assert_eq!(
            LogZReliability::from_mcse(f64::INFINITY),
            LogZReliability::Unreliable
        );
        assert_eq!(
            LogZReliability::from_mcse(f64::NEG_INFINITY),
            LogZReliability::Unreliable
        );

        // Well-mixed exact 4D Gaussian -> MCSE << 0.3 -> Reliable + published absolute_log_z_hat.
        struct ExactWrapper(CorrelatedGaussian4D);
        impl Target for ExactWrapper {
            fn dim(&self) -> usize {
                self.0.dim()
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.0.log_density(x)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                self.0.log_density_grad(x, grad)
            }
            fn normalization(&self) -> NormalizationProvenance {
                NormalizationProvenance::Exact
            }
        }
        let target = ExactWrapper(CorrelatedGaussian4D::new());
        let mut good_chains = Vec::with_capacity(4);
        for c in 0..4_u32 {
            let mut rng = Substream::new(101, PhaseDomain::Pilot, c, 0);
            let mut ch = Vec::with_capacity(200);
            for _ in 0..200 {
                let z = [
                    rng.normal_f64(),
                    rng.normal_f64(),
                    rng.normal_f64(),
                    rng.normal_f64(),
                ];
                let delta = linalg::mul_lower(&target.0.chol, 4, &z);
                ch.push((0..4).map(|j| target.0.mu[j] + delta[j]).collect());
            }
            good_chains.push(ch);
        }
        let good = run_cross_fit_bridge_integral_estimate(
            &target,
            &good_chains,
            OutputContract::IntegralEstimate,
            42,
            4_096,
        )
        .expect("well-mixed Gaussian bridge succeeds");
        assert!(good.is_absolute_evidence);
        assert!(
            good.log_z_mcse < LOG_Z_MCSE_RELIABILITY_THRESHOLD,
            "expected MCSE < 0.3, got {}",
            good.log_z_mcse
        );
        assert_eq!(good.log_z_reliability, LogZReliability::Reliable);
        assert_eq!(good.absolute_log_z_hat, Some(good.log_z_hat));
        assert_eq!(good.reliable_log_z(), Some(good.log_z_hat));

        // Severely drifted/non-stationary chains on the same Exact target trigger the fold-discrepancy
        // guard (`log_z_mcse >= 0.3`), which MUST classify as `Unreliable` and withhold `absolute_log_z_hat`.
        let mut bad_chains = Vec::with_capacity(4);
        for c in 0..4_u32 {
            let mut rng = Substream::new(202, PhaseDomain::Pilot, c, 0);
            let mut ch = Vec::with_capacity(80);
            // First half stuck far in the tail (+8 sigma), second half near the mode -> huge fold discrepancy.
            for t in 0..80 {
                let shift = if t < 40 { 8.0 } else { 0.0 };
                let x: Vec<f64> = (0..4)
                    .map(|j| target.0.mu[j] + shift + 0.25 * rng.normal_f64())
                    .collect();
                ch.push(x);
            }
            bad_chains.push(ch);
        }
        let bad = run_cross_fit_bridge_integral_estimate(
            &target,
            &bad_chains,
            OutputContract::IntegralEstimate,
            42,
            1_024,
        )
        .expect("bridge returns summary with honest large MCSE");
        assert!(bad.is_absolute_evidence);
        assert!(
            bad.log_z_mcse >= LOG_Z_MCSE_RELIABILITY_THRESHOLD,
            "expected large MCSE >= 0.3 on drifted chains, got {}",
            bad.log_z_mcse
        );
        assert_eq!(bad.log_z_reliability, LogZReliability::Unreliable);
        assert!(
            bad.absolute_log_z_hat.is_none(),
            "absolute_log_z_hat must be withheld when MCSE >= 0.3, got {:?}",
            bad.absolute_log_z_hat
        );
        assert!(bad.reliable_log_z().is_none());
    }

    #[test]
    fn norm_tag_exact_vs_relative_bridge_enforces_compile_time_provenance() {
        use crate::target::FnTarget;
        use numenomics_core::oracle::NormalizationError;

        let make_target = |prov: NormalizationProvenance| {
            FnTarget::new(
                2,
                |x| -2.0 * HALF_LN_2PI - 0.5 * (x[0] * x[0] + x[1] * x[1]),
                |x, g| {
                    g[0] = -x[0];
                    g[1] = -x[1];
                    -2.0 * HALF_LN_2PI - 0.5 * (x[0] * x[0] + x[1] * x[1])
                },
            )
            .with_normalization(prov)
        };

        let mut chains = Vec::with_capacity(4);
        for c in 0..4_u32 {
            let mut rng = Substream::new(711, PhaseDomain::Pilot, c, 0);
            let ch: Vec<Vec<f64>> = (0..120)
                .map(|_| vec![rng.normal_f64(), rng.normal_f64()])
                .collect();
            chains.push(ch);
        }

        // Exact target succeeds through `try_exact` -> `run_cross_fit_bridge_exact`.
        let exact_target = make_target(NormalizationProvenance::Exact);
        let exact_guard = NormGuard::<_, ExactNorm>::try_exact(&exact_target)
            .expect("Exact target lifts to ExactNorm");
        let exact_est = run_cross_fit_bridge_exact(
            exact_guard,
            &chains,
            OutputContract::IntegralEstimate,
            19,
            2_048,
        )
        .expect("exact bridge succeeds");
        assert!(exact_est.is_exact());
        assert!(exact_est.is_absolute_evidence);
        assert_eq!(
            exact_est.normalization_provenance,
            NormalizationProvenance::Exact
        );
        let ev = exact_est.absolute_evidence();
        assert!(ev.is_exact());
        assert!(ev.log_z_hat().abs() < 0.05);
        assert!(exact_est.reliable_absolute_evidence().is_some());

        // Unnormalized and Unknown targets are rejected fail-closed by `try_exact` and
        // succeed on `run_cross_fit_bridge_relative` with `is_absolute_evidence == false`.
        for prov in [
            NormalizationProvenance::Unnormalized,
            NormalizationProvenance::Unknown,
            NormalizationProvenance::KnownRelative {
                ref_id: "base".to_owned(),
            },
        ] {
            let t = make_target(prov.clone());
            assert_eq!(
                NormGuard::<_, ExactNorm>::try_exact(&t).unwrap_err(),
                NormalizationError::NotExact { actual: prov }
            );
            let rel_est = run_cross_fit_bridge_relative(
                NormGuard::up_to_constant(&t),
                &chains,
                OutputContract::IntegralEstimate,
                19,
                2_048,
            )
            .expect("relative bridge succeeds");
            assert!(!rel_est.is_exact());
            assert!(!rel_est.is_absolute_evidence);
            assert!(rel_est.absolute_log_z_hat.is_none());
            assert!(rel_est.reliable_log_z().is_none());
            let rel_lz = rel_est.relative_log_z();
            assert!(!rel_lz.is_exact());
            assert!(rel_lz.log_z_hat().is_finite());
        }
    }
}
