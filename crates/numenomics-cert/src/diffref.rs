//! Layer-2 single-source-of-truth Rust admission gates and `plan_validator` differential
//! wire types matching `NumenomicsPlan.DiffRef` in `Numenomics/pudding@7693f8fb`.
//!
//! Covers all four offline Layer-2 differential subcommands at **0 ns sampling hot-path cost**:
//! - `walnuts-diff/v1` (`check-walnuts`)
//! - `exact-norm-cert/v1` (`check-cert`)
//! - `structural-diff/v1` (`check-structural`)
//! - `sampler-gates-diff/v1` (`check-sampler-gates`)

use serde::{Deserialize, Serialize};

/// Schema identifier accepted by `plan_validator check-walnuts`.
pub const WALNUTS_DIFF_V1_SCHEMA: &str = "walnuts-diff/v1";

/// Schema identifier accepted by `plan_validator check-cert`.
pub const EXACT_NORM_CERT_V1_SCHEMA: &str = "exact-norm-cert/v1";

/// Schema identifier accepted by `plan_validator check-structural`.
pub const STRUCTURAL_DIFF_V1_SCHEMA: &str = "structural-diff/v1";

/// Schema identifier accepted by `plan_validator check-sampler-gates`.
pub const SAMPLER_GATES_DIFF_V1_SCHEMA: &str = "sampler-gates-diff/v1";

/// Exact rational-scaled sharpness threshold (`7500 / 1000 = 7.5` mean likelihood evaluations
/// per ESS step) validated in the `C3-A3` ablation (`NumenomicsPlan.DiffRef`).
pub const ESS_ASIS_SHARPNESS_THRESHOLD_X1000: u64 = 7500;

// ============================================================================
// Part 1: WALNUTS Core Differential Primitives (`walnuts-diff/v1`)
// ============================================================================

/// Exact deterministic WALNUTS micro-step outcome matching `walnuts_leapfrog_step_with_h`
/// in `crates/numenomics-algo/src/nuts.rs` when `level_rng` is `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WalnutsStepVerdict {
    /// Step accepted at dyadic level `k`.
    Accepted,
    /// Rejected because a coarser reverse trial fell within `tol`.
    ReversibilityRejected,
    /// Forward error exceeded `tol` while `k < k_max`; subdivide finer.
    ContinueFiner,
}

/// Exact overflow-free integer-scaled symmetric energy-error guard `|H_end - H_start| <= max_dh`.
#[must_use]
pub const fn walnuts_energy_guard_int(h_start: i64, h_end: i64, max_dh: u64) -> bool {
    h_end.abs_diff(h_start) <= max_dh
}

/// Exact deterministic WALNUTS micro-step verdict at dyadic level `k <= k_max`, matching
/// `walnuts_leapfrog_step_with_h` (`level_rng = None`) and `NumenomicsPlan.DiffRef`.
#[must_use]
pub fn walnuts_deterministic_step(
    k: usize,
    k_max: usize,
    fwd_err: u64,
    tol: u64,
    rev_errors: &[Option<u64>],
) -> WalnutsStepVerdict {
    if k < k_max && fwd_err > tol {
        WalnutsStepVerdict::ContinueFiner
    } else if rev_errors
        .iter()
        .any(|e| matches!(*e, Some(err) if err <= tol))
    {
        WalnutsStepVerdict::ReversibilityRejected
    } else {
        WalnutsStepVerdict::Accepted
    }
}

/// One differential test case for `plan_validator check-walnuts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum WalnutsDiffCase {
    /// `numenomics_kernels::walnuts::walnuts_cap_halvings`.
    CapHalvings {
        /// Input maximum halvings.
        max_halvings: u8,
        /// Rust output.
        expected: u8,
    },
    /// `numenomics_kernels::walnuts::walnuts_dyadic_steps` (`k < 32`).
    DyadicSteps {
        /// Shift amount `0..=31`.
        k: u8,
        /// Rust output `1_u32 << k`.
        expected: u32,
    },
    /// `numenomics_kernels::walnuts::{fold_inside_step, fold_peaks_step}`.
    FoldStep {
        /// Current peak count.
        peaks: usize,
        /// Current hysteresis inside state.
        inside: bool,
        /// Below low threshold flag.
        below_low: bool,
        /// Above high threshold flag.
        above_high: bool,
        /// Rust `fold_inside_step` output.
        expected_inside: bool,
        /// Rust `fold_peaks_step` output.
        expected_peaks: usize,
    },
    /// `numenomics_algo::nuts::NutsConfig::production_config` `keep_walnuts` gate.
    KeepWalnuts {
        /// Whether WALNUTS micro-stepping is enabled.
        enable: bool,
        /// Force-keep WALNUTS in production.
        always_in_prod: bool,
        /// Late-warmup divergence count.
        late_warmup_divergences: u64,
        /// Number of warmup steps.
        n_warmup: usize,
        /// Rust `production_config().enable_walnuts_microstep` output.
        expected: bool,
    },
    /// Symmetric energy guard `|h_end - h_start| <= max_dh`.
    EnergyGuard {
        /// Initial scaled Hamiltonian energy.
        h_start: i64,
        /// Final scaled Hamiltonian energy.
        h_end: i64,
        /// Maximum allowed absolute energy error.
        max_dh: u64,
        /// Rust guard verdict.
        expected: bool,
    },
    /// Deterministic WALNUTS micro-step forward/reversibility verdict.
    DeterministicStep {
        /// Current dyadic level `k <= k_max`.
        k: usize,
        /// Maximum dyadic level.
        k_max: usize,
        /// Forward energy error.
        fwd_err: u64,
        /// Energy error tolerance.
        tol: u64,
        /// Reverse trial errors for coarser levels `0..k` (length must equal `k`).
        rev_errors: Vec<Option<u64>>,
        /// Rust step verdict.
        expected: WalnutsStepVerdict,
    },
}

/// Batch payload accepted by `plan_validator check-walnuts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WalnutsDiffBatch {
    /// Must equal [`WALNUTS_DIFF_V1_SCHEMA`].
    pub schema: String,
    /// Ordered differential test cases.
    pub cases: Vec<WalnutsDiffCase>,
}

// ============================================================================
// Part 2: Exact-Normalization Admission Wire Types (`exact-norm-cert/v1`)
// ============================================================================

/// Built-in distribution families supported by `plan_validator check-cert`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CertDistFamily {
    /// `Normal(mu, sigma)` on `Unconstrained`.
    Normal,
    /// `HalfNormal(sigma)` on `Positive`.
    HalfNormal,
    /// `Cauchy(loc, scale)` on `Unconstrained`.
    Cauchy,
    /// `HalfCauchy(scale)` on `Positive`.
    HalfCauchy,
    /// `StudentT(df, loc, scale)` on `Unconstrained`.
    StudentT,
    /// `HalfStudentT(df, scale)` on `Positive`.
    HalfStudentT,
    /// `Exponential(rate)` on `Positive`.
    Exponential,
    /// `Gamma(alpha, beta)` on `Positive`.
    Gamma,
    /// `LogNormal(mu, sigma)` on `Positive`.
    LogNormal,
    /// `Beta(alpha, beta)` on `Unit`.
    Beta,
    /// `Uniform(lo, hi)` on `Bounded` or `Unit`.
    Uniform,
}

/// Variable support kinds audited by `plan_validator check-cert`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CertSupportKind {
    /// Unconstrained real line `(-∞, ∞)`.
    Unconstrained,
    /// Strictly positive `(0, ∞)`.
    Positive,
    /// Unit interval `(0, 1)`.
    Unit,
    /// General bounded interval `(a, b)`.
    Bounded,
}

/// Factor modifiers audited by `plan_validator check-cert`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CertModifier {
    /// Unmodified distribution factor.
    None,
    /// Truncation modifier (`| trunc(...)`).
    Trunc,
    /// Censoring modifier (`| cens(...)`).
    Cens,
    /// Likelihood weighting modifier (`| weight(...)`).
    Weight,
    /// Missing-data modifier (`| mi(...)`).
    Mi,
}

/// One factor entry inside an `exact-norm-cert/v1` test case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum CertFactor {
    /// Arbitrary unnormalized potential (`target += ...`).
    RawPotential,
    /// Proper distribution prior factor targeting variable `target`.
    PriorDist {
        /// Target variable index.
        target: usize,
        /// Distribution family.
        family: CertDistFamily,
        /// Optional factor modifier.
        modifier: CertModifier,
        /// Whether all prior arguments are provably in domain.
        args_in_domain: bool,
        /// Parent parameter indices referenced by the prior arguments.
        parents: Vec<usize>,
    },
}

/// One differential test case for `plan_validator check-cert`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CertCheckCase {
    /// Descriptive test case label.
    pub name: String,
    /// Declared variable supports indexed `0..n`.
    pub var_supports: Vec<CertSupportKind>,
    /// Model factors audited by exact-normalization admission.
    pub factors: Vec<CertFactor>,
    /// Verdict produced by Rust's `audit_normalization_provenance`.
    pub expected_admitted: bool,
}

/// Batch payload accepted by `plan_validator check-cert`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CertCheckBatch {
    /// Must equal [`EXACT_NORM_CERT_V1_SCHEMA`].
    pub schema: String,
    /// Ordered differential test cases.
    pub cases: Vec<CertCheckCase>,
}

// ============================================================================
// Part 3: `v0.10.0` Structural Rewrite Admission Gates (`structural-diff/v1`)
// ============================================================================

/// Supported non-Gaussian conjugate prior/likelihood pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConjugatePair {
    /// Beta prior + Binomial likelihood (`Beta` conditional redraw).
    BetaBinomial,
    /// Gamma prior + Poisson likelihood (`Gamma` conditional redraw).
    GammaPoisson,
    /// Dirichlet prior + Multinomial likelihood (`Dirichlet` conditional redraw).
    DirichletMultinomial,
}

/// Exact conditional posterior redraw family for a collapsed conjugate pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RedrawFamily {
    /// Beta conditional redraw.
    Beta,
    /// Gamma conditional redraw.
    Gamma,
    /// Dirichlet conditional redraw.
    Dirichlet,
}

impl ConjugatePair {
    /// Returns the canonical posterior redraw family for this conjugate pair.
    #[must_use]
    pub const fn redraw_family(self) -> RedrawFamily {
        match self {
            Self::BetaBinomial => RedrawFamily::Beta,
            Self::GammaPoisson => RedrawFamily::Gamma,
            Self::DirichletMultinomial => RedrawFamily::Dirichlet,
        }
    }
}

/// Input specification for [`check_conjugate_collapse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(clippy::struct_excessive_bools)]
pub struct ConjugateCollapseInput {
    /// Conjugate prior/likelihood pair kind.
    pub pair: ConjugatePair,
    /// Number of independent conjugate groups (`>= 1`).
    pub group_count: usize,
    /// Total collapsed latent dimension.
    pub latent_dim: usize,
    /// Whether any factor in the fiber carries a modifier (`Trunc`, `Cens`, `Weight`, `Mi`).
    pub has_factor_modifiers: bool,
    /// Whether the latent variable fiber is isolated from all other factors.
    pub isolated_fiber: bool,
    /// Whether prior hyperparameters are provably strictly positive.
    pub hyperparams_positive: bool,
    /// Whether observations are provably in the likelihood domain.
    pub obs_in_domain: bool,
    /// Whether any variable support bound references the collapsed latent variable.
    pub support_bounds_ref_latent: bool,
}

/// Verdict returned by [`check_conjugate_collapse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConjugateCollapseVerdict {
    /// Whether conjugate marginalization is admitted.
    pub admitted: bool,
    /// Number of collapsed latent coordinates (`0` when rejected).
    pub collapsed_dim: usize,
    /// Exact conditional posterior redraw family (`None` when rejected).
    pub redraw: Option<RedrawFamily>,
}

/// Single-source-of-truth Rust admission gate for non-Gaussian conjugate collapse,
/// matching `NumenomicsPlan.DiffRef.checkConjugateCollapse` 1-for-1.
#[must_use]
pub const fn check_conjugate_collapse(input: &ConjugateCollapseInput) -> ConjugateCollapseVerdict {
    let dim_valid = if input.group_count == 0 {
        false
    } else {
        match input.pair {
            ConjugatePair::BetaBinomial | ConjugatePair::GammaPoisson => {
                input.latent_dim == input.group_count
            }
            ConjugatePair::DirichletMultinomial => {
                input.latent_dim.is_multiple_of(input.group_count)
                    && input.latent_dim / input.group_count >= 2
            }
        }
    };
    let admitted = input.group_count >= 1
        && dim_valid
        && !input.has_factor_modifiers
        && input.isolated_fiber
        && input.hyperparams_positive
        && input.obs_in_domain
        && !input.support_bounds_ref_latent;
    if admitted {
        ConjugateCollapseVerdict {
            admitted: true,
            collapsed_dim: input.latent_dim,
            redraw: Some(input.pair.redraw_family()),
        }
    } else {
        ConjugateCollapseVerdict {
            admitted: false,
            collapsed_dim: 0,
            redraw: None,
        }
    }
}

/// Input specification for [`check_thin_qr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(clippy::struct_excessive_bools)]
pub struct ThinQrInput {
    /// Number of observations (`n_obs >= n_pred`).
    pub n_obs: usize,
    /// Number of predictors (`n_pred >= 1`).
    pub n_pred: usize,
    /// Whether the design matrix `X` depends only on constant/data values.
    pub data_only_design: bool,
    /// Whether the upper-triangular factor `R` is nonsingular.
    pub r_nonsingular: bool,
    /// Whether `beta` appears only through the linear predictor `X * beta`.
    pub linear_predictor_only: bool,
    /// Whether Stan's `sqrt(n_obs - 1)` scaling is applied (requires `n_obs >= 2`).
    pub scaled_stan_qr: bool,
}

/// Single-source-of-truth Rust admission gate for Thin-QR orthogonalization,
/// matching `NumenomicsPlan.DiffRef.checkThinQr` 1-for-1.
#[must_use]
pub const fn check_thin_qr(input: &ThinQrInput) -> bool {
    input.n_pred >= 1
        && input.n_pred <= input.n_obs
        && input.data_only_design
        && input.r_nonsingular
        && input.linear_predictor_only
        && (!input.scaled_stan_qr || input.n_obs >= 2)
}

/// Input specification for [`check_helmert_collapse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(clippy::struct_excessive_bools)]
pub struct HelmertCollapseInput {
    /// Number of additive groups (`>= 2`).
    pub n_groups: usize,
    /// Whether the global intercept has a Gaussian prior.
    pub gaussian_intercept_prior: bool,
    /// Whether the group effects have a Gaussian prior.
    pub gaussian_group_prior: bool,
    /// Whether group effects enter purely additively with the intercept.
    pub additive_with_intercept: bool,
    /// Whether group effects are isolated from all non-additive factors.
    pub isolated_from_other_factors: bool,
    /// Whether any support bound references the group effects.
    pub support_bounds_ref_group: bool,
}

/// Verdict returned by [`check_helmert_collapse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HelmertCollapseVerdict {
    /// Whether Helmert intercept-mean collapse is admitted.
    pub admitted: bool,
    /// Resulting dimension (`n_groups - 1` when admitted, `n_groups` when rejected).
    pub reduced_dim: usize,
}

/// Single-source-of-truth Rust admission gate for Helmert intercept-mean collapse,
/// matching `NumenomicsPlan.DiffRef.checkHelmertCollapse` 1-for-1.
#[must_use]
pub const fn check_helmert_collapse(input: &HelmertCollapseInput) -> HelmertCollapseVerdict {
    let admitted = input.n_groups >= 2
        && input.gaussian_intercept_prior
        && input.gaussian_group_prior
        && input.additive_with_intercept
        && input.isolated_from_other_factors
        && !input.support_bounds_ref_group;
    let reduced_dim = if admitted {
        input.n_groups - 1
    } else {
        input.n_groups
    };
    HelmertCollapseVerdict {
        admitted,
        reduced_dim,
    }
}

/// Input specification for [`check_partial_centering`] using exact rational scaling
/// `alpha = alpha_num / alpha_den in [0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PartialCenteringInput {
    /// Rational numerator `alpha_num`.
    pub alpha_num: u64,
    /// Rational denominator `alpha_den` (`> 0`).
    pub alpha_den: u64,
    /// Whether the hierarchical parent distribution is Gaussian.
    pub gaussian_parent: bool,
    /// Whether the scale parameter is provably strictly positive.
    pub scale_positive: bool,
    /// Whether any support bound references the partially centered variable.
    pub support_bounds_ref_var: bool,
}

/// Single-source-of-truth Rust admission gate for data-informed partial centering,
/// matching `NumenomicsPlan.DiffRef.checkPartialCentering` 1-for-1.
#[must_use]
pub const fn check_partial_centering(input: &PartialCenteringInput) -> bool {
    input.alpha_den > 0
        && input.alpha_num <= input.alpha_den
        && input.gaussian_parent
        && input.scale_positive
        && !input.support_bounds_ref_var
}

/// Supported dense and Kronecker-factorized GP covariance kernels in `v0.10.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpKernelKind {
    /// Squared-exponential (RBF) kernel.
    Rbf,
    /// Periodic kernel (requires strictly positive period).
    Periodic,
    /// Matérn 1/2 (exponential) kernel.
    Matern12,
    /// Matérn 3/2 kernel.
    Matern32,
    /// Matérn 5/2 kernel.
    Matern52,
}

/// Input specification for [`check_kronecker_gp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(clippy::struct_excessive_bools)]
pub struct KroneckerGpInput {
    /// First grid axis size (`>= 1`).
    pub n1: usize,
    /// Second grid axis size (`>= 1`).
    pub n2: usize,
    /// Total observation count (must equal `n1 * n2`).
    pub total_obs: usize,
    /// Covariance kernel along axis 1.
    pub kernel1: GpKernelKind,
    /// Covariance kernel along axis 2.
    pub kernel2: GpKernelKind,
    /// Whether all kernel amplitude/lengthscale hyperparameters are provably positive.
    pub hyperparams_positive: bool,
    /// Whether observation noise variance is provably positive.
    pub noise_positive: bool,
    /// Whether axis-1 period is provably positive (required when `kernel1 == Periodic`).
    pub period_positive1: bool,
    /// Whether axis-2 period is provably positive (required when `kernel2 == Periodic`).
    pub period_positive2: bool,
}

/// Single-source-of-truth Rust admission gate for Kronecker 2D GP factorization,
/// matching `NumenomicsPlan.DiffRef.checkKroneckerGp` 1-for-1.
#[must_use]
pub const fn check_kronecker_gp(input: &KroneckerGpInput) -> bool {
    let grid_matches = match input.n1.checked_mul(input.n2) {
        Some(prod) => prod == input.total_obs,
        None => false,
    };
    input.n1 >= 1
        && input.n2 >= 1
        && grid_matches
        && input.hyperparams_positive
        && input.noise_positive
        && (!matches!(input.kernel1, GpKernelKind::Periodic) || input.period_positive1)
        && (!matches!(input.kernel2, GpKernelKind::Periodic) || input.period_positive2)
}

/// One differential test case for `plan_validator check-structural`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum StructuralDiffCase {
    /// Non-Gaussian conjugate collapse case.
    ConjugateCollapse {
        /// Case label.
        name: String,
        /// Conjugate prior/likelihood pair.
        pair: ConjugatePair,
        /// Number of groups.
        group_count: usize,
        /// Collapsed latent dimension.
        latent_dim: usize,
        /// Modifier presence flag.
        has_factor_modifiers: bool,
        /// Isolated fiber flag.
        isolated_fiber: bool,
        /// Positive hyperparameters flag.
        hyperparams_positive: bool,
        /// Observations in domain flag.
        obs_in_domain: bool,
        /// Support bound reference flag.
        support_bounds_ref_latent: bool,
        /// Rust admission verdict.
        expected_admitted: bool,
        /// Rust collapsed dimension output.
        expected_collapsed_dim: usize,
        /// Rust redraw family output (`null` when rejected).
        expected_redraw: Option<RedrawFamily>,
    },
    /// Thin-QR orthogonalization case.
    ThinQr {
        /// Case label.
        name: String,
        /// Observation count.
        n_obs: usize,
        /// Predictor count.
        n_pred: usize,
        /// Data-only design matrix flag.
        data_only_design: bool,
        /// Nonsingular `R` flag.
        r_nonsingular: bool,
        /// Linear-predictor-only flag.
        linear_predictor_only: bool,
        /// Stan `sqrt(n - 1)` scaling flag.
        scaled_stan_qr: bool,
        /// Rust admission verdict.
        expected_admitted: bool,
    },
    /// Helmert intercept-mean collapse case.
    HelmertCollapse {
        /// Case label.
        name: String,
        /// Group count.
        n_groups: usize,
        /// Gaussian intercept prior flag.
        gaussian_intercept_prior: bool,
        /// Gaussian group prior flag.
        gaussian_group_prior: bool,
        /// Additive with intercept flag.
        additive_with_intercept: bool,
        /// Isolation flag.
        isolated_from_other_factors: bool,
        /// Support bound reference flag.
        support_bounds_ref_group: bool,
        /// Rust admission verdict.
        expected_admitted: bool,
        /// Rust reduced dimension output.
        expected_reduced_dim: usize,
    },
    /// Data-informed partial centering case.
    PartialCentering {
        /// Case label.
        name: String,
        /// Rational numerator.
        alpha_num: u64,
        /// Rational denominator.
        alpha_den: u64,
        /// Gaussian parent flag.
        gaussian_parent: bool,
        /// Positive scale flag.
        scale_positive: bool,
        /// Support bound reference flag.
        support_bounds_ref_var: bool,
        /// Rust admission verdict.
        expected_admitted: bool,
    },
    /// Kronecker 2D GP factorization case.
    KroneckerGp {
        /// Case label.
        name: String,
        /// Axis 1 size.
        n1: usize,
        /// Axis 2 size.
        n2: usize,
        /// Total observation count.
        total_obs: usize,
        /// Axis 1 kernel.
        kernel1: GpKernelKind,
        /// Axis 2 kernel.
        kernel2: GpKernelKind,
        /// Positive hyperparameters flag.
        hyperparams_positive: bool,
        /// Positive noise variance flag.
        noise_positive: bool,
        /// Positive period flag for axis 1.
        period_positive1: bool,
        /// Positive period flag for axis 2.
        period_positive2: bool,
        /// Rust admission verdict.
        expected_admitted: bool,
    },
}

/// Batch payload accepted by `plan_validator check-structural`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralDiffBatch {
    /// Must equal [`STRUCTURAL_DIFF_V1_SCHEMA`].
    pub schema: String,
    /// Ordered differential test cases.
    pub cases: Vec<StructuralDiffCase>,
}

// ============================================================================
// Part 4: `v0.10.0` Sampler Gates (`sampler-gates-diff/v1`)
// ============================================================================

/// Sampler kernel chosen by [`select_ess_asis_or_walnuts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SelectedKernel {
    /// Elliptical Slice Sampling + Ancillarity-Sufficiency Interweaving Strategy (`ESS + ASIS`).
    EssAsis,
    /// Fail-closed adaptive WALNUTS production fallback.
    AdaptiveWalnuts,
}

/// Input specification for [`select_ess_asis_or_walnuts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EssAsisGateInput {
    /// Must be `true` (warmup-only decision); `false` ALWAYS fails closed to `AdaptiveWalnuts`.
    pub decided_in_warmup: bool,
    /// Whether the latent block has an eligible Gaussian prior.
    pub eligible_gaussian_prior: bool,
    /// Scaled mean likelihood evaluations per ESS step (`7500` == `7.5`).
    pub mean_f_lik_evals_x1000: u64,
    /// Whether ASIS interweaving is enabled.
    pub asis_enabled: bool,
}

/// Single-source-of-truth Rust warmup-only `ESS + ASIS` sharpness gate, matching
/// `NumenomicsPlan.DiffRef.selectEssAsisOrWalnuts` 1-for-1.
#[must_use]
pub const fn select_ess_asis_or_walnuts(input: &EssAsisGateInput) -> SelectedKernel {
    if input.decided_in_warmup
        && input.eligible_gaussian_prior
        && input.asis_enabled
        && input.mean_f_lik_evals_x1000 <= ESS_ASIS_SHARPNESS_THRESHOLD_X1000
    {
        SelectedKernel::EssAsis
    } else {
        SelectedKernel::AdaptiveWalnuts
    }
}

/// Input specification for [`check_omelyan_mn2_gate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(clippy::struct_excessive_bools)]
pub struct OmelyanMn2GateInput {
    /// Whether integrator parameters are frozen in production.
    pub frozen_in_production: bool,
    /// Whether the energy-error guard is symmetric (`|ΔH| <= max_dh`).
    pub symmetric_dh_guard: bool,
    /// Whether `max_dh > 0`.
    pub max_dh_positive: bool,
    /// Number of integration steps (`>= 1`).
    pub num_steps: usize,
    /// Whether palindromic stage weights sum to unity.
    pub stage_weights_sum_unity: bool,
    /// Whether the target log-density is smooth.
    pub smooth_target: bool,
}

/// Single-source-of-truth Rust `OmelyanMn2` production gate, matching
/// `NumenomicsPlan.DiffRef.checkOmelyanMn2Gate` 1-for-1.
#[must_use]
pub const fn check_omelyan_mn2_gate(input: &OmelyanMn2GateInput) -> bool {
    input.frozen_in_production
        && input.symmetric_dh_guard
        && input.max_dh_positive
        && input.num_steps >= 1
        && input.stage_weights_sum_unity
        && input.smooth_target
}

/// One differential test case for `plan_validator check-sampler-gates`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum SamplerGateDiffCase {
    /// Warmup-only `ESS + ASIS` sharpness gate case.
    EssAsisGate {
        /// Case label.
        name: String,
        /// Warmup-only decision flag.
        decided_in_warmup: bool,
        /// Gaussian prior eligibility flag.
        eligible_gaussian_prior: bool,
        /// Scaled mean likelihood evaluations (`<= 7500` admits `EssAsis`).
        mean_f_lik_evals_x1000: u64,
        /// ASIS enable flag.
        asis_enabled: bool,
        /// Rust kernel selection verdict.
        expected_kernel: SelectedKernel,
    },
    /// `OmelyanMn2` production gate case.
    OmelyanMn2Gate {
        /// Case label.
        name: String,
        /// Production freeze flag.
        frozen_in_production: bool,
        /// Symmetric energy guard flag.
        symmetric_dh_guard: bool,
        /// Positive `max_dh` flag.
        max_dh_positive: bool,
        /// Number of symplectic steps.
        num_steps: usize,
        /// Stage weight unity-sum flag.
        stage_weights_sum_unity: bool,
        /// Target smoothness flag.
        smooth_target: bool,
        /// Rust admission verdict.
        expected_admitted: bool,
    },
}

/// Batch payload accepted by `plan_validator check-sampler-gates`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplerGateDiffBatch {
    /// Must equal [`SAMPLER_GATES_DIFF_V1_SCHEMA`].
    pub schema: String,
    /// Ordered differential test cases.
    pub cases: Vec<SamplerGateDiffCase>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ess_asis_boundary_and_production_fail_closed() {
        let base = EssAsisGateInput {
            decided_in_warmup: true,
            eligible_gaussian_prior: true,
            mean_f_lik_evals_x1000: 7500,
            asis_enabled: true,
        };
        assert_eq!(select_ess_asis_or_walnuts(&base), SelectedKernel::EssAsis);
        assert_eq!(
            select_ess_asis_or_walnuts(&EssAsisGateInput {
                mean_f_lik_evals_x1000: 7501,
                ..base
            }),
            SelectedKernel::AdaptiveWalnuts
        );
        assert_eq!(
            select_ess_asis_or_walnuts(&EssAsisGateInput {
                decided_in_warmup: false,
                mean_f_lik_evals_x1000: 1000,
                ..base
            }),
            SelectedKernel::AdaptiveWalnuts
        );
    }

    #[test]
    fn structural_gate_boundaries() {
        let conj = check_conjugate_collapse(&ConjugateCollapseInput {
            pair: ConjugatePair::DirichletMultinomial,
            group_count: 3,
            latent_dim: 12,
            has_factor_modifiers: false,
            isolated_fiber: true,
            hyperparams_positive: true,
            obs_in_domain: true,
            support_bounds_ref_latent: false,
        });
        assert!(conj.admitted);
        assert_eq!(conj.collapsed_dim, 12);
        assert_eq!(conj.redraw, Some(RedrawFamily::Dirichlet));

        let helmert = check_helmert_collapse(&HelmertCollapseInput {
            n_groups: 2,
            gaussian_intercept_prior: true,
            gaussian_group_prior: true,
            additive_with_intercept: true,
            isolated_from_other_factors: true,
            support_bounds_ref_group: false,
        });
        assert!(helmert.admitted);
        assert_eq!(helmert.reduced_dim, 1);

        assert!(!check_partial_centering(&PartialCenteringInput {
            alpha_num: 1,
            alpha_den: 0,
            gaussian_parent: true,
            scale_positive: true,
            support_bounds_ref_var: false,
        }));
    }

    #[test]
    fn walnuts_energy_guard_symmetry_and_extreme_ints() {
        assert!(walnuts_energy_guard_int(-10, 10, 20));
        assert!(walnuts_energy_guard_int(10, -10, 20));
        assert!(!walnuts_energy_guard_int(-10, 10, 19));
        assert!(walnuts_energy_guard_int(i64::MIN, i64::MAX, u64::MAX));
    }
}
