//! Layer-2 `plan_validator` differential wire schemas and standalone reference mirrors
//! matching `NumenomicsPlan.DiffRef` in `Numenomics/pudding@8c71b251`.
//!
//! **Zero shadow predicates in CI**: all shipped production predicates live in their owning
//! crates (`numenomics-kernels::walnuts`, `numenomics-algo::nuts`,
//! `numenomics-passes::{provenance, conjugate, thin_qr, helmert_collapse, non_center, kronecker_gp}`,
//! `numenomics-cascade::cascade::engine::elliptical_asis`) and are called directly by both
//! production execution paths and the offline CI harness (`pudding_diff_fuzz`) at **0 ns
//! sampling hot-path cost**.
//!
//! Pure dependency-free mirrors of the `NumenomicsPlan.DiffRef` structural/sampler gate
//! specifications remain available under [`spec_conformance`] strictly for standalone
//! `numenomics-cert` unit tests (never tagged as `production_backed`).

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
/// per ESS step) matching `NumenomicsPlan.DiffRef.essAsisSharpnessThresholdX1000` and
/// `numenomics_cascade::ESS_ASIS_SHARPNESS_THRESHOLD_X1000`.
pub const ESS_ASIS_SHARPNESS_THRESHOLD_X1000: u64 = 7500;

// ============================================================================
// Part 1: WALNUTS Core Differential Wire Types (`walnuts-diff/v1`)
// ============================================================================

/// Wire enum matching `numenomics_algo::nuts::WalnutsDeterministicVerdict` and
/// `NumenomicsPlan.DiffRef.WalnutsStepVerdict`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WalnutsStepVerdict {
    /// Step accepted at dyadic level `k`.
    Accepted,
    /// Rejected because a coarser reverse trial fell within `tol`.
    ReversibilityRejected,
    /// Forward error exceeded `tol` while `k < k_max`; subdivide finer.
    ContinueFiner,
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
    /// `Uniform(lo, hi)` — conservatively rejected across all supports without endpoint
    /// verification, matching `PassCerts.lean` and `numenomics-passes::provenance`.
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
///
/// Note: `RawPotential {}` uses an empty struct variant rather than a unit variant so Serde's
/// internally tagged `#[serde(tag = "kind", deny_unknown_fields)]` strictly rejects any extra
/// fields (e.g. `{"kind":"RawPotential","extra":1}`), matching `PlanValidator.lean:876-878`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum CertFactor {
    /// Arbitrary unnormalized potential (`target += ...`).
    RawPotential {},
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

/// Input specification for [`spec_conformance::check_conjugate_collapse`].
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

/// Verdict returned by [`spec_conformance::check_conjugate_collapse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConjugateCollapseVerdict {
    /// Whether conjugate marginalization is admitted.
    pub admitted: bool,
    /// Number of collapsed latent coordinates (`0` when rejected).
    pub collapsed_dim: usize,
    /// Exact conditional posterior redraw family (`None` when rejected).
    pub redraw: Option<RedrawFamily>,
}

/// Input specification for [`spec_conformance::check_thin_qr`].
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

/// Input specification for [`spec_conformance::check_helmert_collapse`].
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

/// Verdict returned by [`spec_conformance::check_helmert_collapse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HelmertCollapseVerdict {
    /// Whether Helmert intercept-mean collapse is admitted.
    pub admitted: bool,
    /// Resulting dimension (`n_groups - 1` when admitted, `n_groups` when rejected).
    pub reduced_dim: usize,
}

/// Input specification for [`spec_conformance::check_partial_centering`] using exact rational
/// scaling `alpha = alpha_num / alpha_den in [0, 1]`.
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

/// Input specification for [`spec_conformance::check_kronecker_gp`].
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

/// Sampler kernel chosen by [`spec_conformance::select_ess_asis_or_walnuts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SelectedKernel {
    /// Elliptical Slice Sampling + Ancillarity-Sufficiency Interweaving Strategy (`ESS + ASIS`).
    EssAsis,
    /// Fail-closed adaptive WALNUTS production fallback.
    AdaptiveWalnuts,
}

/// Input specification for [`spec_conformance::select_ess_asis_or_walnuts`].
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

/// Pure dependency-free **spec-conformance** reference mirrors of `NumenomicsPlan.DiffRef`
/// retained for standalone `numenomics-cert` unit testing.
///
/// The shipped `v0.10.0` production gates live in their owning crates
/// (`numenomics-passes::{conjugate, thin_qr, helmert_collapse, non_center, kronecker_gp}` and
/// `numenomics-cascade::cascade::engine::elliptical_asis`), and the offline CI differential
/// fuzzing harness (`pudding_diff_fuzz`) invokes those shipped production predicates directly.
pub mod spec_conformance {
    use super::{
        ConjugateCollapseInput, ConjugateCollapseVerdict, ConjugatePair,
        ESS_ASIS_SHARPNESS_THRESHOLD_X1000, EssAsisGateInput, GpKernelKind, HelmertCollapseInput,
        HelmertCollapseVerdict, KroneckerGpInput, PartialCenteringInput, SelectedKernel,
        ThinQrInput,
    };

    /// Pure-spec reference mirror of `NumenomicsPlan.DiffRef.checkConjugateCollapse`
    /// (shipped production gate: `numenomics_passes::check_conjugate_collapse_production_gate`).
    #[must_use]
    pub const fn check_conjugate_collapse(
        input: &ConjugateCollapseInput,
    ) -> ConjugateCollapseVerdict {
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

    /// Pure-spec reference mirror of `NumenomicsPlan.DiffRef.checkThinQr`
    /// (shipped production gate: `numenomics_passes::check_thin_qr_production_gate`).
    #[must_use]
    pub const fn check_thin_qr(input: &ThinQrInput) -> bool {
        input.n_pred >= 1
            && input.n_pred <= input.n_obs
            && input.data_only_design
            && input.r_nonsingular
            && input.linear_predictor_only
            && (!input.scaled_stan_qr || input.n_obs >= 2)
    }

    /// Pure-spec reference mirror of `NumenomicsPlan.DiffRef.checkHelmertCollapse`
    /// (shipped production gate: `numenomics_passes::check_helmert_collapse_production_gate`).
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

    /// Pure-spec reference mirror of `NumenomicsPlan.DiffRef.checkPartialCentering`
    /// (shipped production gate: `numenomics_passes::check_partial_centering_production_gate`).
    #[must_use]
    pub const fn check_partial_centering(input: &PartialCenteringInput) -> bool {
        input.alpha_den > 0
            && input.alpha_num <= input.alpha_den
            && input.gaussian_parent
            && input.scale_positive
            && !input.support_bounds_ref_var
    }

    /// Pure-spec reference mirror of `NumenomicsPlan.DiffRef.checkKroneckerGp`
    /// (shipped production gate: `numenomics_passes::check_kronecker_gp_production_gate`).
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

    /// Pure-spec reference mirror of `NumenomicsPlan.DiffRef.selectEssAsisOrWalnuts`
    /// (shipped production gate: `numenomics_cascade::ess_asis_sharpness_gate_admits` /
    /// `check_ess_asis_sharpness_gate_x1000`).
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
}

/// Execution topology audited by the `v0.11.0` `target_ess` production gate
/// (`NumenomicsPlan.DiffRef.TargetEssTopology`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TargetEssTopology {
    /// One independent Cascade / NUTS / MAMS chain per CPU core (`lanes_per_superchain == 1`).
    SingleChainPerCore,
    /// `W = 4` AVX2 lockstep MAMS superchains (`n_superchains >= 2`, `lanes_per_superchain == 4`).
    LockstepW4Mams,
    /// GPU many-chain execution topology (`lanes_per_superchain >= 1`).
    GpuManyChain,
}

impl TargetEssTopology {
    /// Canonical wire string matching `NumenomicsPlan.DiffRef.TargetEssTopology.toWire`.
    #[must_use]
    pub const fn to_wire(self) -> &'static str {
        match self {
            Self::SingleChainPerCore => "SingleChainPerCore",
            Self::LockstepW4Mams => "LockstepW4Mams",
            Self::GpuManyChain => "GpuManyChain",
        }
    }

    /// Parse from canonical wire string matching `NumenomicsPlan.DiffRef.TargetEssTopology.ofWire?`.
    #[must_use]
    pub fn from_wire(s: &str) -> Option<Self> {
        match s {
            "SingleChainPerCore" => Some(Self::SingleChainPerCore),
            "LockstepW4Mams" => Some(Self::LockstepW4Mams),
            "GpuManyChain" => Some(Self::GpuManyChain),
            _ => None,
        }
    }

    /// Minimum required superchain count (`>= 2` for `LockstepW4Mams`, `>= 1` otherwise).
    #[must_use]
    pub const fn min_superchains(self) -> u64 {
        match self {
            Self::LockstepW4Mams => 2,
            Self::SingleChainPerCore | Self::GpuManyChain => 1,
        }
    }

    /// Validate `lanes_per_superchain` against the topology contract.
    #[must_use]
    pub const fn lanes_valid(self, lanes: u64) -> bool {
        match self {
            Self::LockstepW4Mams => lanes == 4,
            Self::SingleChainPerCore => lanes == 1,
            Self::GpuManyChain => lanes >= 1,
        }
    }
}

/// Adaptive-horizon extension mode audited by `check_target_ess_gate`
/// (`NumenomicsPlan.DiffRef.TargetEssExtensionMode`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TargetEssExtensionMode {
    /// Default zero-bias mode: discard any under-mixed production chunk completely and run
    /// a fresh pre-committed doubled horizon from the terminal state with frozen hyperparameters.
    #[default]
    DiscardAndDouble,
    /// Zero-bias mode: discard any under-mixed production chunk completely and run a fresh
    /// pre-committed doubled horizon from independent dispersed starts with frozen hyperparameters.
    IndependentPilot,
    /// Opt-in bounded chunk retention mode: retain prior chunks across a pre-committed geometric
    /// schedule (`N_k = min(N_0 * 2^k, N_max)`, `k <= max_extensions <= 6`), explicitly tagged
    /// [`TargetEssReceiptTag::BoundedChunkExtension`].
    BoundedGeometric,
}

impl TargetEssExtensionMode {
    /// Canonical wire string matching `NumenomicsPlan.DiffRef.TargetEssExtensionMode.toWire`.
    #[must_use]
    pub const fn to_wire(self) -> &'static str {
        match self {
            Self::DiscardAndDouble => "DiscardAndDouble",
            Self::IndependentPilot => "IndependentPilot",
            Self::BoundedGeometric => "BoundedGeometric",
        }
    }

    /// Parse from canonical wire string matching `NumenomicsPlan.DiffRef.TargetEssExtensionMode.ofWire?`.
    #[must_use]
    pub fn from_wire(s: &str) -> Option<Self> {
        match s {
            "DiscardAndDouble" => Some(Self::DiscardAndDouble),
            "IndependentPilot" => Some(Self::IndependentPilot),
            "BoundedGeometric" => Some(Self::BoundedGeometric),
            _ => None,
        }
    }

    /// Parse user-facing CLI / Python / JSON spellings (both kebab-case and `PascalCase`).
    ///
    /// # Errors
    /// Returns an error message on unknown mode strings.
    pub fn parse_flexible(s: &str) -> Result<Self, String> {
        match s.trim() {
            "DiscardAndDouble" | "discard-and-double" | "discard_and_double" => {
                Ok(Self::DiscardAndDouble)
            }
            "IndependentPilot" | "independent-pilot" | "independent_pilot" => {
                Ok(Self::IndependentPilot)
            }
            "BoundedGeometric" | "bounded-geometric" | "bounded_geometric" => {
                Ok(Self::BoundedGeometric)
            }
            other => Err(format!(
                "unknown target_ess extension mode `{other}` (expected `discard-and-double`, `independent-pilot`, or `bounded-geometric`)"
            )),
        }
    }
}

/// Soundness receipt classification tag emitted by `check_target_ess_gate`
/// (`NumenomicsPlan.DiffRef.TargetEssReceiptTag`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TargetEssReceiptTag {
    /// Zero optional-stopping bias (for `DiscardAndDouble` and `IndependentPilot`).
    ZeroBiasPrecommitted,
    /// Opt-in bounded geometric chunk retention (for `BoundedGeometric`).
    BoundedChunkExtension,
}

impl TargetEssReceiptTag {
    /// Canonical wire string matching `NumenomicsPlan.DiffRef.TargetEssReceiptTag.toWire`.
    #[must_use]
    pub const fn to_wire(self) -> &'static str {
        match self {
            Self::ZeroBiasPrecommitted => "ZeroBiasPrecommitted",
            Self::BoundedChunkExtension => "BoundedChunkExtension",
        }
    }

    /// Parse from canonical wire string matching `NumenomicsPlan.DiffRef.TargetEssReceiptTag.ofWire?`.
    #[must_use]
    pub fn from_wire(s: &str) -> Option<Self> {
        match s {
            "ZeroBiasPrecommitted" => Some(Self::ZeroBiasPrecommitted),
            "BoundedChunkExtension" => Some(Self::BoundedChunkExtension),
            _ => None,
        }
    }
}

/// Classify the optional-stopping soundness receipt tag from `extension_mode`
/// (1-for-1 with `NumenomicsPlan.DiffRef.classifyTargetEssReceiptTag`).
#[must_use]
pub const fn classify_target_ess_receipt_tag(mode: TargetEssExtensionMode) -> TargetEssReceiptTag {
    match mode {
        TargetEssExtensionMode::DiscardAndDouble | TargetEssExtensionMode::IndependentPilot => {
            TargetEssReceiptTag::ZeroBiasPrecommitted
        }
        TargetEssExtensionMode::BoundedGeometric => TargetEssReceiptTag::BoundedChunkExtension,
    }
}

/// Locked wire input specification for `check_target_ess_gate`
/// (1-for-1 with `NumenomicsPlan.DiffRef.TargetEssGateInput`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetEssGateInput {
    /// Production execution topology frozen during warmup.
    pub topology: TargetEssTopology,
    /// Adaptive-horizon extension mode.
    pub extension_mode: TargetEssExtensionMode,
    /// Requested minimum effective sample size (`>= 100`).
    pub target_ess: u64,
    /// Whether the execution topology was strictly frozen during warmup.
    pub topology_frozen_in_warmup: bool,
    /// Whether metric and step size were strictly frozen during warmup.
    pub metric_frozen_in_warmup: bool,
    /// Whether production chunks execute with zero mid-chunk peeking.
    pub no_mid_chunk_peeking: bool,
    /// Minimum committed production draws per chain (`>= 50`).
    pub n_min: u64,
    /// Maximum committed production draws per chain (`>= n_min`).
    pub n_max: u64,
    /// Maximum allowed extension rounds (`<= 6`).
    pub max_extensions: u64,
    /// Horizon safety multiplier in thousandths (`>= 1000`, e.g. `1250` = `1.25x`).
    pub safety_x1000: u64,
    /// Number of independent superchains (`>= 2` for `LockstepW4Mams`, `>= 1` otherwise).
    pub n_superchains: u64,
    /// Number of lanes per superchain (`4` for `LockstepW4Mams`, `1` for `SingleChainPerCore`, `>= 1` for `GpuManyChain`).
    pub lanes_per_superchain: u64,
    /// Convergence `R-hat` threshold in thousandths (`1000 < rhat_threshold_x1000 <= 1050`, e.g. `1010` = `1.01`).
    pub rhat_threshold_x1000: u64,
}

impl TargetEssGateInput {
    /// Emit a deterministic [`SamplerGateDiffCase::TargetEssGate`] wire record compatible with
    /// `plan_validator check-sampler-gates`.
    #[must_use]
    pub fn to_diff_case(&self, name: impl Into<String>) -> SamplerGateDiffCase {
        SamplerGateDiffCase::TargetEssGate {
            name: name.into(),
            topology: self.topology,
            extension_mode: self.extension_mode,
            target_ess: self.target_ess,
            topology_frozen_in_warmup: self.topology_frozen_in_warmup,
            metric_frozen_in_warmup: self.metric_frozen_in_warmup,
            no_mid_chunk_peeking: self.no_mid_chunk_peeking,
            n_min: self.n_min,
            n_max: self.n_max,
            max_extensions: self.max_extensions,
            safety_x1000: self.safety_x1000,
            n_superchains: self.n_superchains,
            lanes_per_superchain: self.lanes_per_superchain,
            rhat_threshold_x1000: self.rhat_threshold_x1000,
            expected_admitted: check_target_ess_gate(self),
            expected_receipt_tag: Some(classify_target_ess_receipt_tag(self.extension_mode)),
        }
    }
}

/// Executable `v0.11.0` `target_ess` + `W = 4` lockstep production gate checker
/// (1-for-1 with `NumenomicsPlan.DiffRef.checkTargetEssGate`).
#[must_use]
pub const fn check_target_ess_gate(input: &TargetEssGateInput) -> bool {
    input.target_ess >= 100
        && input.topology_frozen_in_warmup
        && input.metric_frozen_in_warmup
        && input.no_mid_chunk_peeking
        && input.n_min >= 50
        && input.n_min <= input.n_max
        && input.max_extensions <= 6
        && input.safety_x1000 >= 1000
        && input.n_superchains >= input.topology.min_superchains()
        && input.topology.lanes_valid(input.lanes_per_superchain)
        && input.rhat_threshold_x1000 > 1000
        && input.rhat_threshold_x1000 <= 1050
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
    /// `v0.11.0` `target_ess` adaptive-horizon & `W = 4` lockstep production gate case.
    TargetEssGate {
        /// Case label.
        name: String,
        /// Frozen execution topology.
        topology: TargetEssTopology,
        /// Adaptive-horizon extension mode.
        extension_mode: TargetEssExtensionMode,
        /// Requested minimum effective sample size (`>= 100`).
        target_ess: u64,
        /// Warmup-only topology freeze flag.
        topology_frozen_in_warmup: bool,
        /// Warmup-only metric/step-size freeze flag.
        metric_frozen_in_warmup: bool,
        /// Zero mid-chunk peeking flag.
        no_mid_chunk_peeking: bool,
        /// Minimum committed production draws per chain (`>= 50`).
        n_min: u64,
        /// Maximum committed production draws per chain (`>= n_min`).
        n_max: u64,
        /// Maximum allowed extension rounds (`<= 6`).
        max_extensions: u64,
        /// Horizon safety factor in thousandths (`>= 1000`).
        safety_x1000: u64,
        /// Number of independent superchains.
        n_superchains: u64,
        /// Number of lanes per superchain.
        lanes_per_superchain: u64,
        /// Convergence `R-hat` threshold in thousandths (`1000 < x <= 1050`).
        rhat_threshold_x1000: u64,
        /// Rust gate admission verdict.
        expected_admitted: bool,
        /// Optional expected soundness receipt classification tag.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expected_receipt_tag: Option<TargetEssReceiptTag>,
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
    use super::spec_conformance::*;
    use super::*;
    use serde::de::DeserializeOwned;
    use serde_json::{Value, json};

    fn assert_roundtrip_and_rejects_unknown_field<T>(value: &T, label: &str)
    where
        T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let mut serialized = serde_json::to_value(value).expect("serialize wire value");
        let parsed: T = serde_json::from_value(serialized.clone())
            .unwrap_or_else(|e| panic!("{label}: valid wire value failed roundtrip: {e}"));
        assert_eq!(&parsed, value, "{label}: roundtrip mismatch");

        let obj = serialized
            .as_object_mut()
            .unwrap_or_else(|| panic!("{label}: expected JSON object"));
        obj.insert("__unknown_extra_field".to_owned(), Value::Bool(true));
        let err = serde_json::from_value::<T>(serialized).expect_err(&format!(
            "{label}: MUST reject unknown field `__unknown_extra_field`"
        ));
        assert!(
            err.to_string().contains("unknown field"),
            "{label}: expected `unknown field` error, got `{err}`"
        );
    }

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
    fn raw_potential_wire_parity_and_rejects_unknown_fields() {
        // Exact wire parity with `PlanValidator.lean:876-878`: `{"kind":"RawPotential"}`.
        let raw_json = serde_json::to_string(&CertFactor::RawPotential {}).expect("serialize");
        assert_eq!(raw_json, r#"{"kind":"RawPotential"}"#);
        let parsed: CertFactor = serde_json::from_str(&raw_json).expect("deserialize");
        assert_eq!(parsed, CertFactor::RawPotential {});

        // Regression for P2 #6: unit-variant bypass `{"kind":"RawPotential","extra":1}` MUST fail.
        let err = serde_json::from_value::<CertFactor>(json!({
            "kind": "RawPotential",
            "extra": 1
        }))
        .expect_err("RawPotential with extra field must be rejected");
        assert!(
            err.to_string().contains("unknown field"),
            "expected unknown field error, got `{err}`"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn all_diffref_wire_variants_and_batches_reject_unknown_fields() {
        // 1. Every `WalnutsDiffCase` variant + batch.
        let walnuts_cases = vec![
            WalnutsDiffCase::CapHalvings {
                max_halvings: 12,
                expected: 10,
            },
            WalnutsDiffCase::DyadicSteps { k: 3, expected: 8 },
            WalnutsDiffCase::FoldStep {
                peaks: 1,
                inside: false,
                below_low: false,
                above_high: true,
                expected_inside: true,
                expected_peaks: 2,
            },
            WalnutsDiffCase::KeepWalnuts {
                enable: true,
                always_in_prod: false,
                late_warmup_divergences: 1,
                n_warmup: 100,
                expected: true,
            },
            WalnutsDiffCase::EnergyGuard {
                h_start: -5,
                h_end: 5,
                max_dh: 10,
                expected: true,
            },
            WalnutsDiffCase::DeterministicStep {
                k: 1,
                k_max: 4,
                fwd_err: 2,
                tol: 5,
                rev_errors: vec![Some(5)],
                expected: WalnutsStepVerdict::ReversibilityRejected,
            },
        ];
        for (i, case) in walnuts_cases.iter().enumerate() {
            assert_roundtrip_and_rejects_unknown_field(case, &format!("WalnutsDiffCase[{i}]"));
        }
        assert_roundtrip_and_rejects_unknown_field(
            &WalnutsDiffBatch {
                schema: WALNUTS_DIFF_V1_SCHEMA.to_owned(),
                cases: walnuts_cases,
            },
            "WalnutsDiffBatch",
        );

        // 2. Every `CertFactor` variant + case + batch.
        let cert_factors = vec![
            CertFactor::RawPotential {},
            CertFactor::PriorDist {
                target: 0,
                family: CertDistFamily::Normal,
                modifier: CertModifier::None,
                args_in_domain: true,
                parents: vec![],
            },
        ];
        for (i, fac) in cert_factors.iter().enumerate() {
            assert_roundtrip_and_rejects_unknown_field(fac, &format!("CertFactor[{i}]"));
        }
        let cert_case = CertCheckCase {
            name: "c0".to_owned(),
            var_supports: vec![CertSupportKind::Unconstrained],
            factors: cert_factors,
            expected_admitted: false,
        };
        assert_roundtrip_and_rejects_unknown_field(&cert_case, "CertCheckCase");
        assert_roundtrip_and_rejects_unknown_field(
            &CertCheckBatch {
                schema: EXACT_NORM_CERT_V1_SCHEMA.to_owned(),
                cases: vec![cert_case],
            },
            "CertCheckBatch",
        );

        // 3. Every `StructuralDiffCase` variant + batch.
        let structural_cases = vec![
            StructuralDiffCase::ConjugateCollapse {
                name: "s0".to_owned(),
                pair: ConjugatePair::BetaBinomial,
                group_count: 2,
                latent_dim: 2,
                has_factor_modifiers: false,
                isolated_fiber: true,
                hyperparams_positive: true,
                obs_in_domain: true,
                support_bounds_ref_latent: false,
                expected_admitted: true,
                expected_collapsed_dim: 2,
                expected_redraw: Some(RedrawFamily::Beta),
            },
            StructuralDiffCase::ThinQr {
                name: "s1".to_owned(),
                n_obs: 10,
                n_pred: 3,
                data_only_design: true,
                r_nonsingular: true,
                linear_predictor_only: true,
                scaled_stan_qr: true,
                expected_admitted: true,
            },
            StructuralDiffCase::HelmertCollapse {
                name: "s2".to_owned(),
                n_groups: 4,
                gaussian_intercept_prior: true,
                gaussian_group_prior: true,
                additive_with_intercept: true,
                isolated_from_other_factors: true,
                support_bounds_ref_group: false,
                expected_admitted: true,
                expected_reduced_dim: 3,
            },
            StructuralDiffCase::PartialCentering {
                name: "s3".to_owned(),
                alpha_num: 1,
                alpha_den: 2,
                gaussian_parent: true,
                scale_positive: true,
                support_bounds_ref_var: false,
                expected_admitted: true,
            },
            StructuralDiffCase::KroneckerGp {
                name: "s4".to_owned(),
                n1: 3,
                n2: 4,
                total_obs: 12,
                kernel1: GpKernelKind::Rbf,
                kernel2: GpKernelKind::Matern52,
                hyperparams_positive: true,
                noise_positive: true,
                period_positive1: true,
                period_positive2: true,
                expected_admitted: true,
            },
        ];
        for (i, case) in structural_cases.iter().enumerate() {
            assert_roundtrip_and_rejects_unknown_field(case, &format!("StructuralDiffCase[{i}]"));
        }
        assert_roundtrip_and_rejects_unknown_field(
            &StructuralDiffBatch {
                schema: STRUCTURAL_DIFF_V1_SCHEMA.to_owned(),
                cases: structural_cases,
            },
            "StructuralDiffBatch",
        );

        // 4. Every `SamplerGateDiffCase` variant + batch.
        let sampler_cases = vec![
            SamplerGateDiffCase::EssAsisGate {
                name: "g0".to_owned(),
                decided_in_warmup: true,
                eligible_gaussian_prior: true,
                mean_f_lik_evals_x1000: 7500,
                asis_enabled: true,
                expected_kernel: SelectedKernel::EssAsis,
            },
            SamplerGateDiffCase::OmelyanMn2Gate {
                name: "g1".to_owned(),
                frozen_in_production: true,
                symmetric_dh_guard: true,
                max_dh_positive: true,
                num_steps: 4,
                stage_weights_sum_unity: true,
                smooth_target: true,
                expected_admitted: true,
            },
            TargetEssGateInput {
                topology: TargetEssTopology::LockstepW4Mams,
                extension_mode: TargetEssExtensionMode::DiscardAndDouble,
                target_ess: 400,
                topology_frozen_in_warmup: true,
                metric_frozen_in_warmup: true,
                no_mid_chunk_peeking: true,
                n_min: 50,
                n_max: 2000,
                max_extensions: 4,
                safety_x1000: 1250,
                n_superchains: 2,
                lanes_per_superchain: 4,
                rhat_threshold_x1000: 1010,
            }
            .to_diff_case("g2"),
        ];
        for (i, case) in sampler_cases.iter().enumerate() {
            assert_roundtrip_and_rejects_unknown_field(case, &format!("SamplerGateDiffCase[{i}]"));
        }
        assert_roundtrip_and_rejects_unknown_field(
            &SamplerGateDiffBatch {
                schema: SAMPLER_GATES_DIFF_V1_SCHEMA.to_owned(),
                cases: sampler_cases,
            },
            "SamplerGateDiffBatch",
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn target_ess_gate_matches_diffref_lean_contract() {
        let valid_w4 = TargetEssGateInput {
            topology: TargetEssTopology::LockstepW4Mams,
            extension_mode: TargetEssExtensionMode::DiscardAndDouble,
            target_ess: 400,
            topology_frozen_in_warmup: true,
            metric_frozen_in_warmup: true,
            no_mid_chunk_peeking: true,
            n_min: 50,
            n_max: 2000,
            max_extensions: 4,
            safety_x1000: 1250,
            n_superchains: 2,
            lanes_per_superchain: 4,
            rhat_threshold_x1000: 1010,
        };
        assert!(check_target_ess_gate(&valid_w4));
        assert_eq!(
            classify_target_ess_receipt_tag(TargetEssExtensionMode::DiscardAndDouble),
            TargetEssReceiptTag::ZeroBiasPrecommitted
        );
        assert_eq!(
            classify_target_ess_receipt_tag(TargetEssExtensionMode::IndependentPilot),
            TargetEssReceiptTag::ZeroBiasPrecommitted
        );
        assert_eq!(
            classify_target_ess_receipt_tag(TargetEssExtensionMode::BoundedGeometric),
            TargetEssReceiptTag::BoundedChunkExtension
        );

        // SingleChainPerCore admits n_superchains >= 1 and lanes == 1.
        let valid_single = TargetEssGateInput {
            topology: TargetEssTopology::SingleChainPerCore,
            n_superchains: 1,
            lanes_per_superchain: 1,
            ..valid_w4
        };
        assert!(check_target_ess_gate(&valid_single));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            lanes_per_superchain: 2,
            ..valid_single
        }));

        // GpuManyChain admits n_superchains >= 1 and lanes >= 1.
        let valid_gpu = TargetEssGateInput {
            topology: TargetEssTopology::GpuManyChain,
            extension_mode: TargetEssExtensionMode::BoundedGeometric,
            n_superchains: 1,
            lanes_per_superchain: 64,
            max_extensions: 6,
            rhat_threshold_x1000: 1050,
            safety_x1000: 1000,
            target_ess: 100,
            n_min: 50,
            n_max: 50,
            ..valid_w4
        };
        assert!(check_target_ess_gate(&valid_gpu));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            lanes_per_superchain: 0,
            ..valid_gpu
        }));

        // Every DiffRef.lean rejection theorem:
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            no_mid_chunk_peeking: false,
            ..valid_w4
        }));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            topology_frozen_in_warmup: false,
            ..valid_w4
        }));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            metric_frozen_in_warmup: false,
            ..valid_w4
        }));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            target_ess: 99,
            ..valid_w4
        }));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            n_min: 49,
            ..valid_w4
        }));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            n_min: 100,
            n_max: 99,
            ..valid_w4
        }));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            max_extensions: 7,
            ..valid_w4
        }));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            safety_x1000: 999,
            ..valid_w4
        }));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            n_superchains: 1,
            ..valid_w4
        }));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            lanes_per_superchain: 2,
            ..valid_w4
        }));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            rhat_threshold_x1000: 1000,
            ..valid_w4
        }));
        assert!(!check_target_ess_gate(&TargetEssGateInput {
            rhat_threshold_x1000: 1051,
            ..valid_w4
        }));

        // Wire strings match DiffRef.lean toWire / ofWire? roundtrip.
        for topo in [
            TargetEssTopology::SingleChainPerCore,
            TargetEssTopology::LockstepW4Mams,
            TargetEssTopology::GpuManyChain,
        ] {
            assert_eq!(TargetEssTopology::from_wire(topo.to_wire()), Some(topo));
        }
        for mode in [
            TargetEssExtensionMode::DiscardAndDouble,
            TargetEssExtensionMode::IndependentPilot,
            TargetEssExtensionMode::BoundedGeometric,
        ] {
            assert_eq!(
                TargetEssExtensionMode::from_wire(mode.to_wire()),
                Some(mode)
            );
        }
        for tag in [
            TargetEssReceiptTag::ZeroBiasPrecommitted,
            TargetEssReceiptTag::BoundedChunkExtension,
        ] {
            assert_eq!(TargetEssReceiptTag::from_wire(tag.to_wire()), Some(tag));
        }

        // Emitted JSON has `"op": "target_ess_gate"` and matches PlanValidator.lean keys.
        let diff_case = valid_w4.to_diff_case("w4_default");
        let v = serde_json::to_value(&diff_case).expect("serialize target_ess_gate");
        assert_eq!(v["op"], "target_ess_gate");
        assert_eq!(v["topology"], "LockstepW4Mams");
        assert_eq!(v["extension_mode"], "DiscardAndDouble");
        assert_eq!(v["expected_admitted"], true);
        assert_eq!(v["expected_receipt_tag"], "ZeroBiasPrecommitted");
    }
}
