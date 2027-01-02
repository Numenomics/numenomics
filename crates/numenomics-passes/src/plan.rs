//! Fixed pass stack (Passes 0..6) and user-facing `explain()` reporting (RFC §4.3, §5.2).

use crate::circulant_gp::{
    CirculantGpConfig, CirculantGpDecline, CirculantGpRewrite, DEFAULT_CIRCULANT_GP_MIN_DIM,
    circulant_gp_one_with_data,
};
use crate::conjugate::{
    NonGaussianConjugateElimination, eliminate_non_gaussian_conjugate_with_data,
};
use crate::dense_gp::{
    DenseGpAnalysis, DenseGpCertDecline, DenseGpElimination, collect_dense_gp_referenced_vars,
    dense_gp_bindable_in_density, dense_gp_decline_decisions, eliminate_dense_gp,
};
use crate::dynamic_block::{DynamicBlockElimination, eliminate_dynamic_block_with_options};
use crate::fp_stabilize::{FpStabilizeRewrite, stabilize_fp_expressions};
use crate::helmert_collapse::{
    HelmertCollapseRewrite, helmert_collapse_one_with_data_and_centering,
};
use crate::helmert_zero_mean::{
    HelmertZeroMeanRewrite, helmert_zero_mean_one_with_data_and_centering,
};
use crate::hmm_marginal::{HmmEmissionArgSpec, HmmMarginalElimination, eliminate_hmm_marginal};
use crate::kronecker_gp::{
    KroneckerGpDecline, KroneckerGpElimination, collect_kronecker_gp_referenced_vars,
    eliminate_kronecker_gp, kronecker_gp_bindable_in_density,
};
use crate::logquad::{
    BlockDiagElimination, collect_expr_vars, derive_bijectors, eliminate_block_diag_logquad,
    skipped_logquad_decisions,
};
use crate::logquad_multi_obs::{
    MultiObsBlockDiagElimination, eliminate_multi_obs_block_diag_logquad,
};
use crate::logquad_mv::{BlockDiagMvElimination, eliminate_block_diag_mv};
use crate::logquad_nc::{
    BlockDiagNcMvElimination, eliminate_non_centered_block_diag_logquad,
    eliminate_non_centered_block_diag_mv,
};
use crate::logquad_nc_2d::{BlockDiagNc2dElimination, eliminate_non_centered_2d_block_diag};
use crate::non_center::{
    NonCenterRewrite, PartialCenterRewrite, non_center_one_with_reserved,
    partial_center_one_with_data,
};
use crate::runtime::BoundData;
use crate::thin_qr::{ThinQrConfig, ThinQrRewrite, thin_qr_one_with_data};
use numenomics_cert::{
    CertError, CertWitness, ConjugateFamily, ConjugateObsAccess, DynamicBlockTermAccess,
    ObsIndexSpec, RewriteCertificate, verify_certificate,
};
use numenomics_model::{
    Atom, BijectorKind, BijectorTerm, CheckError, Constrained, ContentHash, Decision,
    DecisionStatus, Density, DimId, Evidence, ExprId, ExprKind, FactorKind, KernelKind, LinOp,
    Literal, MapOp, Model, ReduceOp, Rewrite, RuleId, Size, Support, Unconstrained, VarId,
    check_model,
};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write;
use thiserror::Error;

/// Upper bound on fixed-point Pass 1 floating-point stabilization rounds.
const MAX_FP_STABILIZE_ROUNDS: usize = 8;

/// Error returned while running the fixed pass stack.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PassError {
    /// Pass 0 static validation failed.
    #[error("Pass 0 validation failed with {} error(s): {}", .0.len(), .0[0])]
    Check(Vec<CheckError>),
    /// Emitted rewrite certificate failed trusted replay verification.
    #[error("certificate verification failed: {0}")]
    Cert(#[from] CertError),
}

/// Named compiler pass that can be individually disabled via `--ablate-pass <name>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum AblatablePass {
    /// Pass 1: floating-point expression stabilization (`log_sigmoid`, `log1p`, etc.).
    FpStabilize = 1 << 0,
    /// Pass 3: exact HMM forward discrete marginalization.
    Hmm = 1 << 1,
    /// Pass 4: `LogQuad` / `BlockDiag` Gaussian elimination (1D, multi-obs, MV, non-centered).
    LogQuad = 1 << 2,
    /// Pass 4: dense RBF Gaussian process marginalization (Matheron reconstruction).
    DenseGp = 1 << 3,
    /// Pass 4: dynamic sparse Gaussian block marginalization (Takahashi VJP).
    DynamicBlock = 1 << 4,
    /// Pass 4: Markov prior / `normal_lpdf` lifting inside dynamic sparse Gaussian blocks.
    Markov = 1 << 5,
    /// Pass 4: non-Gaussian conjugate elimination (Beta-Binomial, Gamma-Poisson, Dirichlet-Multinomial).
    Conjugate = 1 << 6,
    /// Pass 5: automatic Gaussian non-centering chart rewrite.
    NonCenter = 1 << 7,
    /// Pass 0: leading affine peeling (`u = A z + b`).
    AffinePeel = 1 << 8,
    /// IR pass: loop-invariant reciprocal hoisting (`x / c -> x * (1 / c)`).
    HoistInvDiv = 1 << 9,
    /// IR pass: `SparseRows` linear-predictor fusion.
    SparseRows = 1 << 10,
    /// Lowering pass: batched `MvNormalChol` / `MvNormal` (`SolveLowerMulti` + hoisted `log_det`).
    BatchedMvNormal = 1 << 11,
    /// Lowering pass: proven-in-support `AssertPosFinite` check deduplication / elision.
    CheckElision = 1 << 12,
    /// Pass 4: separable Kronecker 2D GP spectral marginalization.
    KroneckerGp = 1 << 13,
    /// Pass 5: Stan-scaled thin-QR orthogonalization.
    ThinQr = 1 << 14,
    /// Pass 5: Helmert intercept-mean collapse.
    HelmertCollapse = 1 << 15,
    /// Pass 5: data-informed continuous per-group partial centering.
    PartialCenter = 1 << 16,
    /// Pass 5: standalone Helmert `u - mean(u)` dead-mean elimination.
    HelmertZeroMean = 1 << 17,
    /// Pass 5: exact 1D/2D circulant-embedding spectral whitening for uniform-grid GPs.
    CirculantGp = 1 << 18,
}

impl AblatablePass {
    /// Canonical ordered list of all ablatable compiler passes (used for `--help` and errors).
    pub const ALL: &'static [Self] = &[
        Self::FpStabilize,
        Self::Hmm,
        Self::LogQuad,
        Self::DenseGp,
        Self::KroneckerGp,
        Self::DynamicBlock,
        Self::Markov,
        Self::Conjugate,
        Self::CirculantGp,
        Self::ThinQr,
        Self::HelmertCollapse,
        Self::HelmertZeroMean,
        Self::PartialCenter,
        Self::NonCenter,
        Self::AffinePeel,
        Self::HoistInvDiv,
        Self::SparseRows,
        Self::BatchedMvNormal,
        Self::CheckElision,
    ];

    /// Canonical CLI flag name for this pass.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FpStabilize => "fp_stabilize",
            Self::Hmm => "hmm",
            Self::LogQuad => "logquad",
            Self::DenseGp => "dense_gp",
            Self::KroneckerGp => "kronecker_gp",
            Self::DynamicBlock => "dynamic_block",
            Self::Markov => "markov",
            Self::Conjugate => "conjugate",
            Self::CirculantGp => "circulant_gp",
            Self::ThinQr => "thin_qr",
            Self::HelmertCollapse => "helmert_collapse",
            Self::HelmertZeroMean => "helmert_zero_mean",
            Self::PartialCenter => "partial_center",
            Self::NonCenter => "non_center",
            Self::AffinePeel => "affine_peel",
            Self::HoistInvDiv => "hoist_inv_div",
            Self::SparseRows => "sparse_rows",
            Self::BatchedMvNormal => "batched_mv_normal",
            Self::CheckElision => "check_elision",
        }
    }

    /// Pass number reported in `numenomics explain` diagnostics.
    #[must_use]
    pub const fn pass_index(self) -> u8 {
        match self {
            Self::AffinePeel => 0,
            Self::FpStabilize => 1,
            Self::Hmm => 3,
            Self::LogQuad
            | Self::DenseGp
            | Self::KroneckerGp
            | Self::DynamicBlock
            | Self::Markov
            | Self::Conjugate => 4,
            Self::CirculantGp
            | Self::ThinQr
            | Self::HelmertCollapse
            | Self::HelmertZeroMean
            | Self::PartialCenter
            | Self::NonCenter => 5,
            Self::HoistInvDiv | Self::SparseRows | Self::BatchedMvNormal | Self::CheckElision => 6,
        }
    }

    /// Comma-separated list of all valid `--ablate-pass` names.
    #[must_use]
    pub fn valid_names_list() -> String {
        Self::ALL
            .iter()
            .map(|p| p.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Parses a CLI pass name (accepting canonical `snake_case` or hyphenated forms).
    ///
    /// # Errors
    /// Returns a clear error listing all valid pass names on unknown input.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "fp_stabilize" | "fp" => Ok(Self::FpStabilize),
            "hmm" | "hmm_marginal" => Ok(Self::Hmm),
            "logquad" | "block_diag" => Ok(Self::LogQuad),
            "dense_gp" | "gp" => Ok(Self::DenseGp),
            "kronecker_gp" | "kgp" => Ok(Self::KroneckerGp),
            "dynamic_block" => Ok(Self::DynamicBlock),
            "markov" => Ok(Self::Markov),
            "conjugate" => Ok(Self::Conjugate),
            "circulant_gp" | "cgp" => Ok(Self::CirculantGp),
            "thin_qr" | "qr" => Ok(Self::ThinQr),
            "helmert_collapse" | "helmert" => Ok(Self::HelmertCollapse),
            "helmert_zero_mean" | "zero_mean" => Ok(Self::HelmertZeroMean),
            "partial_center" | "partial_centering" => Ok(Self::PartialCenter),
            "non_center" | "noncenter" => Ok(Self::NonCenter),
            "affine_peel" => Ok(Self::AffinePeel),
            "hoist_inv_div" => Ok(Self::HoistInvDiv),
            "sparse_rows" => Ok(Self::SparseRows),
            "batched_mv_normal" | "mv_normal_batch" => Ok(Self::BatchedMvNormal),
            "check_elision" | "bijector_check_elision" => Ok(Self::CheckElision),
            _ => Err(format!(
                "unknown `--ablate-pass` name `{raw}`; valid passes: {}",
                Self::valid_names_list()
            )),
        }
    }
}

/// Bitset of compiler passes disabled via `--ablate-pass`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct AblatedPasses(u32);

impl AblatedPasses {
    /// Empty set (all passes enabled).
    pub const EMPTY: Self = Self(0);

    /// Raw bitmask for canonical cache hashing.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` iff no passes are ablated.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns a copy with `pass` disabled.
    #[must_use]
    pub const fn with(self, pass: AblatablePass) -> Self {
        Self(self.0 | (pass as u32))
    }

    /// Disables `pass` in place.
    pub fn insert(&mut self, pass: AblatablePass) {
        self.0 |= pass as u32;
    }

    /// Returns `true` iff `pass` is disabled.
    #[must_use]
    pub const fn contains(self, pass: AblatablePass) -> bool {
        (self.0 & (pass as u32)) != 0
    }

    /// Canonical ordered list of disabled pass names.
    #[must_use]
    pub fn names(self) -> Vec<&'static str> {
        AblatablePass::ALL
            .iter()
            .copied()
            .filter(|&p| self.contains(p))
            .map(AblatablePass::as_str)
            .collect()
    }

    /// Translates IR-level ablations into [`numenomics_ir::ProgramOptFlags`].
    #[must_use]
    pub const fn program_opt_flags(self) -> numenomics_ir::ProgramOptFlags {
        numenomics_ir::ProgramOptFlags {
            hoist_inv_div: !self.contains(AblatablePass::HoistInvDiv),
            sparse_rows: !self.contains(AblatablePass::SparseRows),
            fuse_log_sum_exp: true,
            fuse_recurrences: true,
            fuse_hmm: true,
            fuse_plate_maps: true,
        }
    }
}

/// Configuration controlling the fixed pass stack prefix (`optimize = 0..=7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CompileOptions {
    /// Maximum pass number to run (`0..=7`). Default is `6`.
    pub optimize: u8,
    /// If `true`, [`compile_plan`] fails on any unproved (`Tested`/`Assumed`) rewrite.
    pub certified: bool,
    /// Enables certified Pass 4 dense RBF GP marginalization + non-deduplicating Matheron
    /// reconstruction (`Numenomics/numenomics#186`, `NumenomicsPPL.denseGp_sound`).
    ///
    /// Enabled by default (`true`) **ONLY** for models passing all 5 points of Astra+Opus's
    /// Lean 4 soundness certifier (`CertWitness::DenseGp` + Tono positivity receipt). Broader
    /// GP patterns outside the proved subset cleanly decline certification with explicit
    /// `DecisionStatus::Refused` diagnostics. Set to `false` (or use [`compile_black_box`])
    /// to disable Pass 4 dense GP elimination altogether.
    pub enable_dense_gp: bool,
    /// Enables certified Pass 4 dynamic sparse Gaussian block marginalization
    /// (`Numenomics/pudding#153`, `Cascade.Transforms.DynamicBlock` + Takahashi VJP).
    pub enable_dynamic_block: bool,
    /// Enables certified Pass 4 separable Kronecker 2D GP spectral marginalization
    /// (`pudding@8c71b251`, `NumenomicsPPL.KroneckerGpV010`).
    pub enable_kronecker_gp: bool,
    /// Enables certified Pass 5 exact 1D/2D circulant-embedding spectral whitening for
    /// uniform-grid non-Gaussian GPs (`Numenomics/pudding@c77722fa`, `V011CirculantSkewT.lean`).
    pub enable_circulant_gp: bool,
    /// Minimum physical GP grid dimension `D` required for Pass 5 circulant whitening (default `32`).
    pub circulant_gp_min_dim: usize,
    /// Enables certified Pass 5 automatic Stan-scaled thin-QR orthogonalization when concrete
    /// design-matrix data is supplied via [`compile_plan_with_data`] (`pudding@8c71b251`,
    /// `NumenomicsPPL.thinQR_soundRewrite`).
    pub enable_thin_qr: bool,
    /// Enables certified Pass 5 Helmert intercept-mean collapse (`pudding@8c71b251`,
    /// `NumenomicsPPL.helmert_interceptMean_collapse_fiberwise`).
    pub enable_helmert_collapse: bool,
    /// Enables certified Pass 5 standalone Helmert `u - mean(u)` dead-mean elimination
    /// (`pudding@8c71b251`, `NumenomicsPPL.helmert_isoGaussian_factorization`).
    pub enable_helmert_zero_mean: bool,
    /// Enables certified Pass 5 data-informed continuous per-group partial centering
    /// (`alpha_g in [0, 1]`) when concrete data is supplied via [`compile_plan_with_data`]
    /// (`pudding@8c71b251`, `NumenomicsPPL.partialCenter_hierarchical_sound`).
    pub enable_partial_centering: bool,
    /// Individual compiler passes disabled via `--ablate-pass`.
    pub ablated: AblatedPasses,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            optimize: 6,
            certified: true,
            enable_dense_gp: true,
            enable_dynamic_block: true,
            enable_kronecker_gp: true,
            enable_circulant_gp: true,
            circulant_gp_min_dim: DEFAULT_CIRCULANT_GP_MIN_DIM,
            enable_thin_qr: true,
            enable_helmert_collapse: true,
            enable_helmert_zero_mean: true,
            enable_partial_centering: true,
            ablated: AblatedPasses::EMPTY,
        }
    }
}

impl CompileOptions {
    /// Returns a copy of these options with [`Self::enable_dense_gp`] set.
    #[must_use]
    pub const fn with_dense_gp(mut self, enable: bool) -> Self {
        self.enable_dense_gp = enable;
        self
    }

    /// Returns a copy of these options with [`Self::enable_dynamic_block`] set.
    #[must_use]
    pub const fn with_dynamic_block(mut self, enable: bool) -> Self {
        self.enable_dynamic_block = enable;
        self
    }

    /// Returns a copy of these options with [`Self::enable_kronecker_gp`] set.
    #[must_use]
    pub const fn with_kronecker_gp(mut self, enable: bool) -> Self {
        self.enable_kronecker_gp = enable;
        self
    }

    /// Returns a copy of these options with [`Self::enable_circulant_gp`] set.
    #[must_use]
    pub const fn with_circulant_gp(mut self, enable: bool) -> Self {
        self.enable_circulant_gp = enable;
        self
    }

    /// Returns a copy of these options with [`Self::circulant_gp_min_dim`] set.
    #[must_use]
    pub const fn with_circulant_gp_min_dim(mut self, min_dim: usize) -> Self {
        self.circulant_gp_min_dim = min_dim;
        self
    }

    /// Returns a copy of these options with [`Self::enable_thin_qr`] set.
    #[must_use]
    pub const fn with_thin_qr(mut self, enable: bool) -> Self {
        self.enable_thin_qr = enable;
        self
    }

    /// Returns a copy of these options with [`Self::enable_helmert_collapse`] set.
    #[must_use]
    pub const fn with_helmert_collapse(mut self, enable: bool) -> Self {
        self.enable_helmert_collapse = enable;
        self
    }

    /// Returns a copy of these options with [`Self::enable_helmert_zero_mean`] set.
    #[must_use]
    pub const fn with_helmert_zero_mean(mut self, enable: bool) -> Self {
        self.enable_helmert_zero_mean = enable;
        self
    }

    /// Returns a copy of these options with [`Self::enable_partial_centering`] set.
    #[must_use]
    pub const fn with_partial_centering(mut self, enable: bool) -> Self {
        self.enable_partial_centering = enable;
        self
    }

    /// Returns a copy of these options with `pass` disabled.
    #[must_use]
    pub const fn with_ablated_pass(mut self, pass: AblatablePass) -> Self {
        self.ablated = self.ablated.with(pass);
        self
    }

    /// Returns a copy of these options with `ablated` set.
    #[must_use]
    pub const fn with_ablated_passes(mut self, ablated: AblatedPasses) -> Self {
        self.ablated = ablated;
        self
    }

    /// Returns `true` iff `pass` is enabled under these compile options.
    #[must_use]
    pub const fn is_pass_enabled(self, pass: AblatablePass) -> bool {
        if self.ablated.contains(pass) {
            return false;
        }
        match pass {
            AblatablePass::DenseGp => self.enable_dense_gp,
            AblatablePass::KroneckerGp => self.enable_kronecker_gp,
            AblatablePass::CirculantGp => self.enable_circulant_gp,
            AblatablePass::DynamicBlock => self.enable_dynamic_block,
            AblatablePass::ThinQr => self.enable_thin_qr,
            AblatablePass::HelmertCollapse => self.enable_helmert_collapse,
            AblatablePass::HelmertZeroMean => self.enable_helmert_zero_mean,
            AblatablePass::PartialCenter => self.enable_partial_centering,
            _ => true,
        }
    }
}

/// Coordinate representation exposed by a [`CompiledPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordinateSpace {
    /// Original constrained parameter coordinates (e.g., `optimize = 0` baseline).
    Constrained,
    /// Unconstrained `R^d` coordinates induced by Pass 6 support bijectors.
    Unconstrained,
}

/// One certified pass rewrite step inside a [`CompiledPlan`], in pass order.
#[derive(Debug, Clone)]
pub struct PlanCertificateStep<'a> {
    /// Fixed pass index (`1`, `3`, `4`, or `5`).
    pub pass: u8,
    /// Human-readable target label (rewritten site summary or eliminated/centered variable name).
    pub target: Cow<'a, str>,
    /// Short family description for diagnostics and reports.
    pub family: &'static str,
    /// Evidence level attached to the rewrite.
    pub evidence: &'a Evidence,
    /// Post-rewrite constrained density produced by this step.
    pub post: &'a Density<Constrained>,
    /// Certified rewrite certificate verified against this step's `(pre, post)` densities.
    pub certificate: &'a RewriteCertificate,
}

/// Output of running Passes `0..=optimize` on an immutable Level 1 [`Model`].
#[derive(Debug, Clone)]
pub struct CompiledPlan {
    /// Canonical SHA-256 hash of the originating immutable [`Model`].
    pub model_hash: ContentHash,
    /// Original immutable Level 1 [`Model`] (retained for `emits`, LOO, and reference audits).
    pub model: Model,
    /// Initial constrained density before structural elimination.
    pub pre_density: Density<Constrained>,
    /// Post-elimination constrained density (before Pass 6 bijectors).
    pub post_constrained: Density<Constrained>,
    /// Final unconstrained density after Pass 6 bijectors.
    pub unconstrained: Density<Unconstrained>,
    /// Certified Pass 1 floating-point expression stabilizations applied in order.
    pub fp_stabilizations: Vec<FpStabilizeRewrite>,
    /// Certified Pass 3 exact HMM forward discrete marginalizations applied in order.
    pub hmm_marginals: Vec<HmmMarginalElimination>,
    /// Certified Pass 4 `LogQuad`/`BlockDiag` eliminations applied in order.
    pub eliminations: Vec<BlockDiagElimination>,
    /// Certified Pass 4 multi-observation affine-Gaussian + `Stage::Data` `| mi(mask)`
    /// `BlockDiag` eliminations applied in order.
    pub multi_obs_eliminations: Vec<MultiObsBlockDiagElimination>,
    /// Certified Pass 4 multivariate `BlockDiag(k)` varying-slopes eliminations applied in order.
    pub mv_eliminations: Vec<BlockDiagMvElimination>,
    /// Certified Pass 4 multivariate `BlockDiag(k)` non-centered multi-block eliminations applied in order.
    pub nc_mv_eliminations: Vec<BlockDiagNcMvElimination>,
    /// Certified Pass 4 2D non-centered `BlockDiag(M)` eliminations (`z: real[M, G]`) applied in order.
    pub nc_2d_eliminations: Vec<BlockDiagNc2dElimination>,
    /// Certified Pass 4 dense RBF GP eliminations (`NumenomicsPPL.denseGp_sound`) applied in order.
    pub dense_gp_eliminations: Vec<DenseGpElimination>,
    /// Certified Pass 4 separable Kronecker 2D GP eliminations (`NumenomicsPPL.KroneckerGpV010`).
    pub kronecker_gp_eliminations: Vec<KroneckerGpElimination>,
    /// Decline diagnostics for 2D GP candidates outside the certified Kronecker 2D GP subset.
    pub kronecker_gp_declines: Vec<KroneckerGpDecline>,
    /// Certified Pass 4 dynamic sparse Gaussian block eliminations
    /// (`Cascade.Transforms.DynamicBlock.dynamicBlock_logMarginal_deriv`) applied in order.
    pub dynamic_block_eliminations: Vec<DynamicBlockElimination>,
    /// Certified Pass 4 non-Gaussian conjugate eliminations
    /// (`NumenomicsPPL.V010StructuralPasses` Section 1, `pudding@8c71b251`) applied in order.
    pub conjugate_eliminations: Vec<NonGaussianConjugateElimination>,
    /// Read-only Pass 4 dense GP structural discovery & decline diagnostics for uneliminated
    /// candidate GP blocks (`#186`).
    pub dense_gp_analysis: DenseGpAnalysis,
    /// Explicit Lean soundness contract decline diagnostics for structurally matched GP blocks
    /// falling outside the certified `NumenomicsPPL.denseGp_sound` subset.
    pub dense_gp_cert_declines: Vec<DenseGpCertDecline>,
    /// Certified Pass 5 exact 1D/2D circulant-embedding spectral whitening rewrites applied in order.
    pub circulant_gp_rewrites: Vec<CirculantGpRewrite>,
    /// Explicit decline diagnostics for Pass 5 circulant GP whitening candidates.
    pub circulant_gp_declines: Vec<CirculantGpDecline>,
    /// Certified Pass 5 automatic Stan-scaled thin-QR orthogonalizations applied in order.
    pub thin_qr_rewrites: Vec<ThinQrRewrite>,
    /// Certified Pass 5 Helmert intercept-mean collapses applied in order.
    pub helmert_collapses: Vec<HelmertCollapseRewrite>,
    /// Certified Pass 5 standalone Helmert `u - mean(u)` dead-mean eliminations applied in order.
    pub helmert_zero_means: Vec<HelmertZeroMeanRewrite>,
    /// Certified Pass 5 continuous per-group partial centerings (`alpha_g in [0, 1]`) applied in order.
    pub partial_centerings: Vec<PartialCenterRewrite>,
    /// Certified Pass 5 automatic Gaussian non-centerings applied in order.
    pub non_centerings: Vec<NonCenterRewrite>,
    /// Typed Pass 6 bijectors applied (`Constrained -> Unconstrained`).
    pub bijectors: Vec<BijectorTerm>,
    /// Chronological explanation log across all passes (`numenomics explain`).
    pub decisions: Vec<Decision>,
    /// Optimization level used.
    pub optimize: u8,
    /// Coordinate representation exposed when binding a posterior evaluator.
    pub coordinates: CoordinateSpace,
    /// Compiler passes disabled via `--ablate-pass`.
    pub ablated_passes: AblatedPasses,
}

impl CompiledPlan {
    /// Returns every certified rewrite step of this plan in exact pass order:
    /// Pass 1 (`fp_stabilizations`), Pass 3 (`hmm_marginals`), Pass 4 (`eliminations`,
    /// `mv_eliminations`), and Pass 5 (`non_centerings`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn certificate_steps(&self) -> Vec<PlanCertificateStep<'_>> {
        let mut steps = Vec::with_capacity(
            self.fp_stabilizations.len()
                + self.hmm_marginals.len()
                + self.eliminations.len()
                + self.multi_obs_eliminations.len()
                + self.mv_eliminations.len()
                + self.nc_mv_eliminations.len()
                + self.nc_2d_eliminations.len()
                + self.dense_gp_eliminations.len()
                + self.kronecker_gp_eliminations.len()
                + self.dynamic_block_eliminations.len()
                + self.conjugate_eliminations.len()
                + self.circulant_gp_rewrites.len()
                + self.thin_qr_rewrites.len()
                + self.helmert_collapses.len()
                + self.helmert_zero_means.len()
                + self.partial_centerings.len()
                + self.non_centerings.len(),
        );
        for fp in &self.fp_stabilizations {
            steps.push(PlanCertificateStep {
                pass: 1,
                target: Cow::Owned(format!("{} expr(s)", fp.sites_rewritten)),
                family: "FP stabilization",
                evidence: &fp.rewrite.evidence,
                post: &fp.rewrite.post,
                certificate: &fp.certificate,
            });
        }
        for hmm in &self.hmm_marginals {
            steps.push(PlanCertificateStep {
                pass: 3,
                target: Cow::Borrowed(&hmm.discrete_name),
                family: "HMM marginalization",
                evidence: &hmm.rewrite.evidence,
                post: &hmm.rewrite.post,
                certificate: &hmm.certificate,
            });
        }
        for elim in &self.eliminations {
            steps.push(PlanCertificateStep {
                pass: 4,
                target: Cow::Borrowed(&elim.eliminated_name),
                family: "LogQuad 1D",
                evidence: &elim.rewrite.evidence,
                post: &elim.rewrite.post,
                certificate: &elim.certificate,
            });
        }
        for elim in &self.multi_obs_eliminations {
            steps.push(PlanCertificateStep {
                pass: 4,
                target: Cow::Borrowed(&elim.eliminated_name),
                family: "LogQuad MultiObs",
                evidence: &elim.rewrite.evidence,
                post: &elim.rewrite.post,
                certificate: &elim.certificate,
            });
        }
        for mv in &self.mv_eliminations {
            steps.push(PlanCertificateStep {
                pass: 4,
                target: Cow::Borrowed(&mv.eliminated_name),
                family: "multivariate BlockDiag",
                evidence: &mv.rewrite.evidence,
                post: &mv.rewrite.post,
                certificate: &mv.certificate,
            });
        }
        for nc_mv in &self.nc_mv_eliminations {
            let names = nc_mv
                .terms
                .iter()
                .map(|t| t.eliminated_name.as_str())
                .collect::<Vec<_>>()
                .join(",");
            steps.push(PlanCertificateStep {
                pass: 4,
                target: Cow::Owned(names),
                family: "non-centered multivariate BlockDiag",
                evidence: &nc_mv.rewrite.evidence,
                post: &nc_mv.rewrite.post,
                certificate: &nc_mv.certificate,
            });
        }
        for nc_2d in &self.nc_2d_eliminations {
            steps.push(PlanCertificateStep {
                pass: 4,
                target: Cow::Borrowed(&nc_2d.eliminated_name),
                family: "non-centered 2D BlockDiag",
                evidence: &nc_2d.rewrite.evidence,
                post: &nc_2d.rewrite.post,
                certificate: &nc_2d.certificate,
            });
        }
        for gp in &self.dense_gp_eliminations {
            steps.push(PlanCertificateStep {
                pass: 4,
                target: Cow::Borrowed(&gp.eliminated_name),
                family: "dense RBF GP (Matheron)",
                evidence: &gp.rewrite.evidence,
                post: &gp.rewrite.post,
                certificate: &gp.certificate,
            });
        }
        for kgp in &self.kronecker_gp_eliminations {
            steps.push(PlanCertificateStep {
                pass: 4,
                target: Cow::Borrowed(
                    kgp.eliminated_name
                        .as_deref()
                        .unwrap_or(kgp.obs_var_name.as_str()),
                ),
                family: "Kronecker 2D GP (spectral)",
                evidence: &kgp.rewrite.evidence,
                post: &kgp.rewrite.post,
                certificate: &kgp.certificate,
            });
        }
        for db in &self.dynamic_block_eliminations {
            let names = db
                .vars
                .iter()
                .map(|v| v.name.as_str())
                .collect::<Vec<_>>()
                .join(",");
            steps.push(PlanCertificateStep {
                pass: 4,
                target: Cow::Owned(names),
                family: "dynamic sparse Gaussian block (Takahashi)",
                evidence: &db.rewrite.evidence,
                post: &db.rewrite.post,
                certificate: &db.certificate,
            });
        }
        for conj in &self.conjugate_eliminations {
            let family = match conj.family {
                ConjugateFamily::BetaBinomial => "Beta-Binomial conjugacy",
                ConjugateFamily::GammaPoisson => "Gamma-Poisson conjugacy",
                ConjugateFamily::DirichletMultinomial => "Dirichlet-Multinomial conjugacy",
            };
            steps.push(PlanCertificateStep {
                pass: 4,
                target: Cow::Borrowed(&conj.eliminated_name),
                family,
                evidence: &conj.rewrite.evidence,
                post: &conj.rewrite.post,
                certificate: &conj.certificate,
            });
        }
        for cg in &self.circulant_gp_rewrites {
            steps.push(PlanCertificateStep {
                pass: 5,
                target: Cow::Borrowed(&cg.gp_name),
                family: "circulant GP spectral whitening",
                evidence: &cg.rewrite.evidence,
                post: &cg.rewrite.post,
                certificate: &cg.certificate,
            });
        }
        for qr in &self.thin_qr_rewrites {
            steps.push(PlanCertificateStep {
                pass: 5,
                target: Cow::Borrowed(&qr.beta_name),
                family: "Stan-scaled thin-QR",
                evidence: &qr.rewrite.evidence,
                post: &qr.rewrite.post,
                certificate: &qr.certificate,
            });
        }
        for hc in &self.helmert_collapses {
            steps.push(PlanCertificateStep {
                pass: 5,
                target: Cow::Owned(format!("{}+{}", hc.intercept_name, hc.group_name)),
                family: "Helmert intercept-mean collapse",
                evidence: &hc.rewrite.evidence,
                post: &hc.rewrite.post,
                certificate: &hc.certificate,
            });
        }
        for hz in &self.helmert_zero_means {
            steps.push(PlanCertificateStep {
                pass: 5,
                target: Cow::Borrowed(&hz.group_name),
                family: "Helmert zero-mean elimination",
                evidence: &hz.rewrite.evidence,
                post: &hz.rewrite.post,
                certificate: &hz.certificate,
            });
        }
        for pc in &self.partial_centerings {
            steps.push(PlanCertificateStep {
                pass: 5,
                target: Cow::Borrowed(&pc.centered_name),
                family: "partial centering",
                evidence: &pc.rewrite.evidence,
                post: &pc.rewrite.post,
                certificate: &pc.certificate,
            });
        }
        for nc in &self.non_centerings {
            steps.push(PlanCertificateStep {
                pass: 5,
                target: Cow::Borrowed(&nc.centered_name),
                family: "non-centering",
                evidence: &nc.rewrite.evidence,
                post: &nc.rewrite.post,
                certificate: &nc.certificate,
            });
        }
        steps
    }

    /// Replays every certified rewrite in pass order starting from [`Self::pre_density`] via
    /// [`verify_certificate`] and checks that the final chained density hash matches
    /// [`Self::post_constrained`].
    ///
    /// # Errors
    /// Returns [`CertError`] if any certificate fails verification or if the terminal density hash
    /// diverges from [`Self::post_constrained`].
    pub fn replay_certificates(&self) -> Result<Vec<PlanCertificateStep<'_>>, CertError> {
        let steps = self.certificate_steps();
        let mut cur = &self.pre_density;
        for step in &steps {
            verify_certificate(cur, step.post, step.certificate)?;
            cur = step.post;
        }
        if cur.content_hash() != self.post_constrained.content_hash() {
            return Err(CertError::PostDensityHashMismatch);
        }
        self.verify_pass4_wrappers()?;
        // Verify that every Pass 5 `NonCenterRewrite` wrapper agrees verbatim with its
        // certified `rewrite.post` deterministic binding and replacement state variable.
        for nc in &self.non_centerings {
            verify_non_center_wrapper_matches_post(nc)?;
        }
        Ok(steps)
    }

    /// Validates every executable Pass 3, Pass 4, and Pass 5 rewrite wrapper field (HMM
    /// forward/FFBS, 1D centered/non-centered/multi-obs `LogQuad`, MV centered/non-centered
    /// `BlockDiag`, dense RBF GP, separable Kronecker 2D GP, dynamic sparse Gaussian block,
    /// non-Gaussian conjugate elimination, Stan-scaled Thin-QR, Helmert intercept-mean collapse,
    /// and continuous partial centering — including conditional reconstruction kernel metadata)
    /// against its certified witness and step pre-density.
    ///
    /// Called by both [`Self::replay_certificates`] and [`crate::runtime::ReducedPosterior::bind`]
    /// so untrusted wrapper tampering can never bypass certified witnesses.
    ///
    /// # Errors
    /// Returns [`CertError`] if any certified Pass 3, Pass 4, or Pass 5 wrapper diverges from its
    /// certified witness.
    pub fn verify_pass4_wrappers(&self) -> Result<(), CertError> {
        let mut step_pre = &self.pre_density;
        for fp in &self.fp_stabilizations {
            step_pre = &fp.rewrite.post;
        }
        for hmm in &self.hmm_marginals {
            verify_hmm_wrapper_matches_cert(step_pre, hmm)?;
            step_pre = &hmm.rewrite.post;
        }
        for elim in &self.eliminations {
            verify_block_diag_wrapper_matches_cert(step_pre, elim)?;
            step_pre = &elim.rewrite.post;
        }
        for elim in &self.multi_obs_eliminations {
            verify_multi_obs_wrapper_matches_cert(step_pre, elim)?;
            step_pre = &elim.rewrite.post;
        }
        for mv in &self.mv_eliminations {
            verify_block_diag_mv_wrapper_matches_cert(step_pre, mv)?;
            step_pre = &mv.rewrite.post;
        }
        for nc_mv in &self.nc_mv_eliminations {
            verify_block_diag_nc_mv_wrapper_matches_cert(step_pre, nc_mv)?;
            step_pre = &nc_mv.rewrite.post;
        }
        for nc_2d in &self.nc_2d_eliminations {
            verify_block_diag_nc_2d_wrapper_matches_cert(step_pre, nc_2d)?;
            step_pre = &nc_2d.rewrite.post;
        }
        for gp in &self.dense_gp_eliminations {
            verify_dense_gp_wrapper_matches_cert(step_pre, gp)?;
            step_pre = &gp.rewrite.post;
        }
        for kgp in &self.kronecker_gp_eliminations {
            verify_kronecker_gp_wrapper_matches_cert(step_pre, kgp)?;
            step_pre = &kgp.rewrite.post;
        }
        for db in &self.dynamic_block_eliminations {
            verify_dynamic_block_wrapper_matches_cert(step_pre, db)?;
            step_pre = &db.rewrite.post;
        }
        for conj in &self.conjugate_eliminations {
            verify_conjugate_wrapper_matches_cert(step_pre, conj)?;
            step_pre = &conj.rewrite.post;
        }
        for cg in &self.circulant_gp_rewrites {
            verify_circulant_gp_wrapper_matches_cert(step_pre, cg)?;
            step_pre = &cg.rewrite.post;
        }
        for qr in &self.thin_qr_rewrites {
            verify_thin_qr_wrapper_matches_cert(step_pre, qr)?;
            step_pre = &qr.rewrite.post;
        }
        for hc in &self.helmert_collapses {
            verify_helmert_wrapper_matches_cert(step_pre, hc)?;
            step_pre = &hc.rewrite.post;
        }
        for hz in &self.helmert_zero_means {
            verify_helmert_zero_mean_wrapper_matches_cert(step_pre, hz)?;
            step_pre = &hz.rewrite.post;
        }
        for pc in &self.partial_centerings {
            verify_partial_center_wrapper_matches_cert(step_pre, pc)?;
            step_pre = &pc.rewrite.post;
        }
        self.verify_bijectors()?;
        Ok(())
    }

    /// Validates that executable `self.bijectors` (and `self.unconstrained.jacobians`) match
    /// `derive_bijectors(&self.post_constrained)` verbatim with zero missing, replaced, or
    /// duplicate entries, and that every certified [`HelmertZeroMeanRewrite`] carries its exact
    /// Pass 6 `ZeroSum` Helmert bijector (rejecting un-charted `optimize = 5` plans).
    fn verify_bijectors(&self) -> Result<(), CertError> {
        let expected = derive_bijectors(&self.post_constrained);
        match self.coordinates {
            CoordinateSpace::Unconstrained => {
                let mut seen = std::collections::BTreeSet::new();
                for bt in &self.bijectors {
                    if !seen.insert(bt.var) {
                        return Err(CertError::InvalidHelmertZeroMean(format!(
                            "duplicate bijector entry for {:?}",
                            bt.var
                        )));
                    }
                }
                if self.bijectors != expected || self.unconstrained.jacobians != expected {
                    return Err(CertError::InvalidHelmertZeroMean(
                        "plan.bijectors does not match derive_bijectors(post_constrained)".into(),
                    ));
                }
                for hz in &self.helmert_zero_means {
                    let count = self
                        .bijectors
                        .iter()
                        .filter(|bt| bt.var == hz.u_zs_var)
                        .count();
                    let has_exact = self.bijectors.iter().any(|bt| {
                        bt.var == hz.u_zs_var
                            && bt.bijector == BijectorKind::ZeroSum { dim: hz.plate_dim }
                    });
                    if count != 1 || !has_exact {
                        return Err(CertError::InvalidHelmertZeroMean(format!(
                            "HelmertZeroMean `{}` requires exact ZeroSum bijector on `{}`",
                            hz.group_name, hz.u_zs_name
                        )));
                    }
                }
            }
            CoordinateSpace::Constrained => {
                if !self.bijectors.is_empty() || !self.unconstrained.jacobians.is_empty() {
                    return Err(CertError::UnexpectedJacobians);
                }
                if !self.helmert_zero_means.is_empty() {
                    return Err(CertError::InvalidHelmertZeroMean(
                        "HelmertZeroMean requires Pass 6 ZeroSum bijectors (`optimize >= 6` or `with_charts`)"
                            .into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Formats a human-readable `numenomics explain` report (RFC §5.2).
    #[must_use]
    pub fn explain(&self, dim_sizes: &BTreeMap<String, usize>) -> String {
        let orig_dim = count_state_coords_in_density(&self.pre_density, &self.model, dim_sizes);
        let reduced_dim =
            count_state_coords_in_density(&self.post_constrained, &self.model, dim_sizes);

        let mut out = String::new();
        if orig_dim > 0 {
            #[allow(clippy::cast_precision_loss)]
            let pct = 100.0 * ((orig_dim.saturating_sub(reduced_dim)) as f64) / (orig_dim as f64);
            let _ = writeln!(
                out,
                "  {orig_dim} → {reduced_dim} sampling dimensions  ({pct:.2}% reduced)"
            );
        } else {
            let _ = writeln!(out, "  0 → 0 sampling dimensions");
        }

        for d in &self.decisions {
            let status = match d.status {
                DecisionStatus::Fired => "FIRED  ",
                DecisionStatus::Refused => "REFUSED",
                DecisionStatus::Skipped => "SKIPPED",
            };
            let _ = writeln!(
                out,
                "  [pass {}] {:<28} {status} ({})",
                d.pass, d.rule, d.reason
            );
        }

        let has_gauss_elim = !self.eliminations.is_empty()
            || !self.multi_obs_eliminations.is_empty()
            || !self.mv_eliminations.is_empty()
            || !self.nc_mv_eliminations.is_empty()
            || !self.nc_2d_eliminations.is_empty()
            || !self.dynamic_block_eliminations.is_empty()
            || !self.conjugate_eliminations.is_empty();
        let has_dense_gp =
            !self.dense_gp_eliminations.is_empty() || !self.kronecker_gp_eliminations.is_empty();
        let recon_note = if !self.hmm_marginals.is_empty() && (has_gauss_elim || has_dense_gp) {
            "FFBS + exact conditional reconstruction enabled"
        } else if !self.hmm_marginals.is_empty() {
            "FFBS discrete reconstruction enabled"
        } else if !self.kronecker_gp_eliminations.is_empty() {
            "Kronecker 2D GP spectral reconstruction enabled"
        } else if has_dense_gp && has_gauss_elim {
            "exact conditional + Matheron GP reconstruction enabled"
        } else if has_dense_gp {
            "non-deduplicating Matheron GP reconstruction enabled"
        } else if has_gauss_elim {
            "exact conditional reconstruction enabled"
        } else if !self.helmert_collapses.is_empty() || !self.helmert_zero_means.is_empty() {
            "Helmert exact conditional redraw enabled"
        } else if !self.partial_centerings.is_empty()
            || !self.thin_qr_rewrites.is_empty()
            || !self.circulant_gp_rewrites.is_empty()
        {
            "certified Pass 5 reparameterization reconstruction enabled"
        } else if !self.non_centerings.is_empty() {
            "non-centered reconstruction enabled"
        } else {
            "direct"
        };
        if !self.ablated_passes.is_empty() {
            let _ = writeln!(
                out,
                "  Ablated passes: {}",
                self.ablated_passes.names().join(", ")
            );
        }
        let _ = writeln!(
            out,
            "  Model hash: {} · Execution: CPU · f64 · {recon_note}",
            &self.model_hash.to_hex()[..12]
        );
        out
    }
}

impl CompileOptions {
    /// Refuses `rewrite` in a certified compile unless its evidence is [`Evidence::Proved`]
    /// with the digest of the certificate that was replayed for it.
    fn admit(
        self,
        rewrite: &Rewrite<Constrained, Constrained>,
        certificate: &RewriteCertificate,
    ) -> Result<(), PassError> {
        if !self.certified {
            return Ok(());
        }
        let evidence = match &rewrite.evidence {
            Evidence::Proved {
                theorem,
                witness_hash,
            } if *theorem == certificate.theorem && *witness_hash == certificate.digest => {
                return Ok(());
            }
            Evidence::Proved { theorem, .. } => {
                format!("Proved by `{theorem}`, but not by the replayed certificate")
            }
            Evidence::Tested { suite } => format!("Tested by `{suite}`"),
            Evidence::Assumed { by } => format!("Assumed by `{by}`"),
        };
        Err(PassError::Cert(CertError::UnprovedRewrite {
            rule: rewrite.rule.to_string(),
            evidence,
        }))
    }
}

/// Runs the fixed data-independent pass stack (`0..=opts.optimize`) on `model`.
///
/// This is the default entry point used by [`PlanCache`], CLI, Python, and WASM bindings because
/// the resulting [`CompiledPlan`] depends only on `(model, opts)` and is safe to cache across
/// datasets. Structural passes that do not require concrete data (including Pass 4 Kronecker 2D
/// GP and Pass 5 Helmert intercept-mean collapse) run here automatically; data-informed passes
/// (Stan-scaled Thin-QR and per-group continuous partial centering) are opt-in via
/// [`compile_plan_with_data`] so dataset-specific decisions never leak into [`PlanCache`].
///
/// # Errors
/// Returns [`PassError::Check`] on static model errors, or [`PassError::Cert`] if any emitted
/// certificate fails trusted replay or, under `opts.certified`, if a rewrite is not `Proved`.
pub fn compile_plan(model: &Model, opts: CompileOptions) -> Result<CompiledPlan, PassError> {
    compile_with_passes(model, opts, opts.optimize >= 6, None)
}

/// Opt-in data-informed entry point running the fixed pass stack (`0..=opts.optimize`) on
/// `model` with concrete `data`, enabling certified Pass 5 passes that depend on bound data:
/// - Stan-scaled Thin-QR orthogonalization (`enable_thin_qr`, verifying `rank(X) == P`, `N >= 2`,
///   `P >= 2`, scaled condition number `<= 1e8`, and collinearity/conditioning on `data`)
/// - Continuous per-group partial centering (`enable_partial_centering`, computing closed-form
///   empirical group information ratios `alpha_g in [0, 1]` from `data`).
///
/// Plans produced here are dataset-specific and must not be stored in [`PlanCache`].
///
/// # Errors
/// Returns [`PassError::Check`] on static model errors, or [`PassError::Cert`] if any emitted
/// certificate fails trusted replay or, under `opts.certified`, if a rewrite is not `Proved`.
pub fn compile_plan_with_data(
    model: &Model,
    opts: CompileOptions,
    data: &BoundData,
) -> Result<CompiledPlan, PassError> {
    compile_with_passes(model, opts, opts.optimize >= 6, Some(data))
}

/// Compiles `model` under `opts`, running data-informed passes via [`compile_plan_with_data`]
/// whenever non-empty concrete `data` is supplied and falling back to data-independent
/// [`compile_plan`] when `data` is absent or empty.
///
/// Plans produced with concrete `data` are dataset-specific and must not be stored in
/// [`PlanCache`].
///
/// # Errors
/// Returns [`PassError::Check`] on static model errors, or [`PassError::Cert`] if any emitted
/// certificate fails trusted replay or, under `opts.certified`, if a rewrite is not `Proved`.
pub fn compile_plan_for_data(
    model: &Model,
    opts: CompileOptions,
    data: Option<&BoundData>,
) -> Result<CompiledPlan, PassError> {
    match data {
        Some(bound) if !bound.is_empty() => compile_plan_with_data(model, opts, bound),
        _ => compile_plan(model, opts),
    }
}

/// Compiles `model` in pure black-box mode: Pass 0 static validation plus Pass 6
/// support bijectors (`Constrained -> Unconstrained`) with zero Passes 1–5
/// floating-point stabilization, structural elimination, sufficient-statistic compression,
/// or non-centering.
///
/// # Errors
/// Returns [`PassError::Check`] on static model errors.
pub fn compile_black_box(model: &Model) -> Result<CompiledPlan, PassError> {
    compile_with_passes(
        model,
        CompileOptions {
            optimize: 0,
            certified: true,
            enable_dense_gp: false,
            enable_dynamic_block: false,
            enable_kronecker_gp: false,
            enable_circulant_gp: false,
            circulant_gp_min_dim: DEFAULT_CIRCULANT_GP_MIN_DIM,
            enable_thin_qr: false,
            enable_helmert_collapse: false,
            enable_helmert_zero_mean: false,
            enable_partial_centering: false,
            ablated: AblatedPasses::EMPTY,
        },
        true,
        None,
    )
}

#[allow(clippy::too_many_lines)]
fn compile_with_passes(
    model: &Model,
    opts: CompileOptions,
    apply_bijectors: bool,
    data: Option<&BoundData>,
) -> Result<CompiledPlan, PassError> {
    check_model(model).map_err(PassError::Check)?;
    let optimize = opts.optimize;

    let model_hash = model.content_hash();
    let pre_density = model.to_constrained_density();
    let mut current = pre_density.clone();
    let mut decisions = Vec::new();
    let mut fp_stabilizations = Vec::new();
    let mut hmm_marginals = Vec::new();
    let mut eliminations = Vec::new();
    let mut multi_obs_eliminations = Vec::new();
    let mut mv_eliminations = Vec::new();
    let mut nc_mv_eliminations = Vec::new();
    let mut nc_2d_eliminations = Vec::new();
    let mut dense_gp_eliminations = Vec::new();
    let mut kronecker_gp_eliminations = Vec::new();
    let mut kronecker_gp_declines = Vec::new();
    let mut dynamic_block_eliminations = Vec::new();
    let mut conjugate_eliminations = Vec::new();
    let mut dense_gp_analysis = DenseGpAnalysis::default();
    let mut dense_gp_cert_declines = Vec::new();
    let mut circulant_gp_rewrites = Vec::new();
    let mut circulant_gp_declines = Vec::new();
    let mut thin_qr_rewrites = Vec::new();
    let mut helmert_collapses = Vec::new();
    let mut helmert_zero_means = Vec::new();
    let mut partial_centerings = Vec::new();
    let mut non_centerings = Vec::new();

    // Record explicit `Skipped` diagnostics for any user-ablated passes.
    for &ab in AblatablePass::ALL {
        if opts.ablated.contains(ab) {
            decisions.push(Decision {
                pass: ab.pass_index(),
                rule: RuleId::new(ab.as_str()),
                status: DecisionStatus::Skipped,
                reason: format!("disabled by --ablate-pass {}", ab.as_str()),
                spans: Vec::new(),
                predicted_cost: None,
            });
        }
    }

    // Pass 1: Floating-point expression stabilization (to fixed point).
    if optimize >= 1 && opts.is_pass_enabled(AblatablePass::FpStabilize) {
        for _ in 0..MAX_FP_STABILIZE_ROUNDS {
            let Some(fp) = stabilize_fp_expressions(&current)? else {
                break;
            };
            opts.admit(&fp.rewrite, &fp.certificate)?;
            decisions.push(fp.rewrite.explain.clone());
            current = fp.rewrite.post.clone();
            fp_stabilizations.push(fp);
        }
    }

    // Pass 3: Exact discrete marginalization (HMM forward algorithm + FFBS reconstruction)
    if optimize >= 3 && opts.is_pass_enabled(AblatablePass::Hmm) {
        while let Some(hmm) = eliminate_hmm_marginal(&current)? {
            opts.admit(&hmm.rewrite, &hmm.certificate)?;
            decisions.push(hmm.rewrite.explain.clone());
            current = hmm.rewrite.post.clone();
            hmm_marginals.push(hmm);
        }
    }

    // Pass 2 + Pass 4: sufficient statistics + BlockDiag LogQuad Gaussian elimination (1D & mv)
    if optimize >= 4 {
        if opts.is_pass_enabled(AblatablePass::LogQuad) {
            while let Some(elim) = eliminate_block_diag_logquad(&current)? {
                opts.admit(&elim.rewrite, &elim.certificate)?;
                if let ObsIndexSpec::IndexedMap { .. } = elim.obs_index {
                    decisions.push(Decision {
                        pass: 2,
                        rule: RuleId::new("sufficient_stats"),
                        status: DecisionStatus::Fired,
                        reason: format!(
                            "{} → {} sufficient stats at data load",
                            elim.obs_dim_name, elim.plate_dim_name
                        ),
                        spans: elim.rewrite.explain.spans.clone(),
                        predicted_cost: Some(0.0),
                    });
                }
                decisions.push(elim.rewrite.explain.clone());
                current = elim.rewrite.post.clone();
                eliminations.push(elim);
            }
            while let Some(elim) = eliminate_non_centered_block_diag_logquad(&current)? {
                opts.admit(&elim.rewrite, &elim.certificate)?;
                if let ObsIndexSpec::IndexedMap { .. } = elim.obs_index {
                    decisions.push(Decision {
                        pass: 2,
                        rule: RuleId::new("sufficient_stats"),
                        status: DecisionStatus::Fired,
                        reason: format!(
                            "{} → {} sufficient stats at data load",
                            elim.obs_dim_name, elim.plate_dim_name
                        ),
                        spans: elim.rewrite.explain.spans.clone(),
                        predicted_cost: Some(0.0),
                    });
                }
                decisions.push(elim.rewrite.explain.clone());
                current = elim.rewrite.post.clone();
                eliminations.push(elim);
            }
            while let Some(elim) = eliminate_multi_obs_block_diag_logquad(&current)? {
                opts.admit(&elim.rewrite, &elim.certificate)?;
                decisions.push(elim.rewrite.explain.clone());
                current = elim.rewrite.post.clone();
                multi_obs_eliminations.push(elim);
            }
            while let Some(mv) = eliminate_block_diag_mv(&current)? {
                opts.admit(&mv.rewrite, &mv.certificate)?;
                decisions.push(Decision {
                    pass: 2,
                    rule: RuleId::new("sufficient_stats"),
                    status: DecisionStatus::Fired,
                    reason: format!(
                        "{} → {} k×k sufficient stats at data load",
                        mv.obs_dim_name, mv.group_dim_name
                    ),
                    spans: mv.rewrite.explain.spans.clone(),
                    predicted_cost: Some(0.0),
                });
                decisions.push(mv.rewrite.explain.clone());
                current = mv.rewrite.post.clone();
                mv_eliminations.push(mv);
            }
            while let Some(nc_mv) = eliminate_non_centered_block_diag_mv(&current)? {
                opts.admit(&nc_mv.rewrite, &nc_mv.certificate)?;
                decisions.push(Decision {
                    pass: 2,
                    rule: RuleId::new("sufficient_stats"),
                    status: DecisionStatus::Fired,
                    reason: format!(
                        "{} → {} k×k non-centered sufficient stats at data load",
                        nc_mv.obs_dim_name, nc_mv.group_dim_name
                    ),
                    spans: nc_mv.rewrite.explain.spans.clone(),
                    predicted_cost: Some(0.0),
                });
                decisions.push(nc_mv.rewrite.explain.clone());
                current = nc_mv.rewrite.post.clone();
                nc_mv_eliminations.push(nc_mv);
            }
            while let Some(nc_2d) = eliminate_non_centered_2d_block_diag(&current)? {
                opts.admit(&nc_2d.rewrite, &nc_2d.certificate)?;
                decisions.push(nc_2d.rewrite.explain.clone());
                current = nc_2d.rewrite.post.clone();
                nc_2d_eliminations.push(nc_2d);
            }
        }
        if opts.is_pass_enabled(AblatablePass::DenseGp) {
            while let Some(gp) = eliminate_dense_gp(&current)? {
                opts.admit(&gp.rewrite, &gp.certificate)?;
                decisions.push(gp.rewrite.explain.clone());
                current = gp.rewrite.post.clone();
                dense_gp_eliminations.push(gp);
            }
            let (analysis, cert_declines, decline_decisions) = dense_gp_decline_decisions(&current);
            dense_gp_analysis = analysis;
            dense_gp_cert_declines = cert_declines;
            decisions.extend(decline_decisions);
        }
        if opts.is_pass_enabled(AblatablePass::KroneckerGp) {
            let mut kgp_declines = Vec::new();
            while let Some(kgp) = eliminate_kronecker_gp(&current, &mut kgp_declines)? {
                opts.admit(&kgp.rewrite, &kgp.certificate)?;
                decisions.push(kgp.rewrite.explain.clone());
                current = kgp.rewrite.post.clone();
                kronecker_gp_eliminations.push(kgp);
            }
            for dec in &kgp_declines {
                decisions.push(Decision {
                    pass: 4,
                    rule: RuleId::new(numenomics_cert::RULE_KRONECKER_GP_MARGINAL),
                    status: DecisionStatus::Refused,
                    reason: format!("{}: declined: {}", dec.target_name, dec.reason),
                    spans: vec![dec.span],
                    predicted_cost: None,
                });
            }
            kronecker_gp_declines = kgp_declines;
        }
        if opts.is_pass_enabled(AblatablePass::DynamicBlock) {
            let allow_markov = opts.is_pass_enabled(AblatablePass::Markov);
            let mut db_declines = Vec::new();
            while let Some(db) =
                eliminate_dynamic_block_with_options(&current, &mut db_declines, allow_markov)?
            {
                opts.admit(&db.rewrite, &db.certificate)?;
                decisions.push(db.rewrite.explain.clone());
                current = db.rewrite.post.clone();
                dynamic_block_eliminations.push(db);
            }
            decisions.extend(db_declines);
        }
        if opts.is_pass_enabled(AblatablePass::Conjugate) {
            while let Some(conj) = eliminate_non_gaussian_conjugate_with_data(&current, data)? {
                opts.admit(&conj.rewrite, &conj.certificate)?;
                decisions.push(conj.rewrite.explain.clone());
                current = conj.rewrite.post.clone();
                conjugate_eliminations.push(conj);
            }
        }
        decisions.extend(skipped_logquad_decisions(&current));
    }

    // Pass 5: Thin-QR, Helmert collapse, partial centering, and non-centering chart —
    // skipped for already-eliminated blocks, fired automatically on surviving hierarchical funnels.
    if optimize >= 5 {
        for elim in &eliminations {
            decisions.push(Decision {
                pass: 5,
                rule: RuleId::new("non_center_chart"),
                status: DecisionStatus::Skipped,
                reason: format!("{} already eliminated by Pass 4", elim.eliminated_name),
                spans: elim.rewrite.explain.spans.clone(),
                predicted_cost: None,
            });
        }
        for elim in &multi_obs_eliminations {
            decisions.push(Decision {
                pass: 5,
                rule: RuleId::new("non_center_chart"),
                status: DecisionStatus::Skipped,
                reason: format!("{} already eliminated by Pass 4", elim.eliminated_name),
                spans: elim.rewrite.explain.spans.clone(),
                predicted_cost: None,
            });
        }
        for mv in &mv_eliminations {
            decisions.push(Decision {
                pass: 5,
                rule: RuleId::new("non_center_chart"),
                status: DecisionStatus::Skipped,
                reason: format!("{} already eliminated by Pass 4", mv.eliminated_name),
                spans: mv.rewrite.explain.spans.clone(),
                predicted_cost: None,
            });
        }
        for nc_mv in &nc_mv_eliminations {
            let names = nc_mv
                .terms
                .iter()
                .map(|t| t.eliminated_name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            decisions.push(Decision {
                pass: 5,
                rule: RuleId::new("non_center_chart"),
                status: DecisionStatus::Skipped,
                reason: format!("[{names}] already eliminated by Pass 4"),
                spans: nc_mv.rewrite.explain.spans.clone(),
                predicted_cost: None,
            });
        }
        for nc_2d in &nc_2d_eliminations {
            decisions.push(Decision {
                pass: 5,
                rule: RuleId::new("non_center_chart"),
                status: DecisionStatus::Skipped,
                reason: format!("{} already eliminated by Pass 4", nc_2d.eliminated_name),
                spans: nc_2d.rewrite.explain.spans.clone(),
                predicted_cost: None,
            });
        }
        for gp in &dense_gp_eliminations {
            decisions.push(Decision {
                pass: 5,
                rule: RuleId::new("non_center_chart"),
                status: DecisionStatus::Skipped,
                reason: format!(
                    "{} already eliminated by Pass 4 (dense GP)",
                    gp.eliminated_name
                ),
                spans: gp.rewrite.explain.spans.clone(),
                predicted_cost: None,
            });
        }
        for db in &dynamic_block_eliminations {
            let names = db
                .vars
                .iter()
                .map(|v| v.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            decisions.push(Decision {
                pass: 5,
                rule: RuleId::new("non_center_chart"),
                status: DecisionStatus::Skipped,
                reason: format!("[{names}] already eliminated by Pass 4 (dynamic block)"),
                spans: db.rewrite.explain.spans.clone(),
                predicted_cost: None,
            });
        }
        let reserved_names: Vec<&str> = model
            .vars
            .iter()
            .map(|v| v.name.as_str())
            .chain(model.emits.iter().map(|e| e.name.as_str()))
            .collect();
        let mut nc_done = Vec::new();
        // Reserve every state variable bound directly by state offset in certified Pass 3 HMM
        // and Pass 4 runtime blocks so Pass 5 never moves them into `deterministic_vars`.
        for hmm in &hmm_marginals {
            let mut hmm_refs = vec![hmm.init_probs_var, hmm.trans_var];
            for arg in &hmm.emission_args {
                if let Some(vid) = arg.var() {
                    hmm_refs.push(vid);
                } else if let crate::hmm_marginal::HmmEmissionArgSpec::Const { expr } = *arg {
                    collect_expr_vars(&current, expr, &mut hmm_refs);
                }
            }
            if let Some(mask) = hmm.missing_mask {
                collect_expr_vars(&current, mask, &mut hmm_refs);
            }
            let owner = format!("Pass 3 HMM `{}`", hmm.discrete_name);
            reserve_nc_vars(
                &current,
                &hmm_refs,
                &mut nc_done,
                &mut decisions,
                &owner,
                &hmm.rewrite.explain.spans,
            );
        }
        for elim in &eliminations {
            let mut refs = Vec::new();
            collect_expr_vars(&current, elim.prior_mean, &mut refs);
            collect_expr_vars(&current, elim.prior_sd, &mut refs);
            collect_expr_vars(&current, elim.obs_sd, &mut refs);
            let owner = format!("Pass 4 LogQuad `{}`", elim.eliminated_name);
            reserve_nc_vars(
                &current,
                &refs,
                &mut nc_done,
                &mut decisions,
                &owner,
                &elim.rewrite.explain.spans,
            );
        }
        for elim in &multi_obs_eliminations {
            let mut refs = Vec::new();
            collect_expr_vars(&current, elim.prior_mean, &mut refs);
            collect_expr_vars(&current, elim.prior_sd, &mut refs);
            for obs in &elim.obs_factors {
                if let Some(off) = obs.offset {
                    collect_expr_vars(&current, off, &mut refs);
                }
                if let Some(sl) = obs.slope {
                    collect_expr_vars(&current, sl, &mut refs);
                }
                collect_expr_vars(&current, obs.obs_sd, &mut refs);
                if let Some(mask) = obs.missing_mask {
                    collect_expr_vars(&current, mask, &mut refs);
                }
            }
            let owner = format!("Pass 4 LogQuad MultiObs `{}`", elim.eliminated_name);
            reserve_nc_vars(
                &current,
                &refs,
                &mut nc_done,
                &mut decisions,
                &owner,
                &elim.rewrite.explain.spans,
            );
        }
        for mv in &mv_eliminations {
            let mut mv_refs = vec![mv.prior_mu_var, mv.obs_sigma_var];
            if let Some(tau) = mv.prior_tau_var {
                mv_refs.push(tau);
            }
            if let Some(chol) = mv.prior_chol_corr_var {
                mv_refs.push(chol);
            }
            let owner = format!("Pass 4 MV block `{}`", mv.eliminated_name);
            reserve_nc_vars(
                &current,
                &mv_refs,
                &mut nc_done,
                &mut decisions,
                &owner,
                &mv.rewrite.explain.spans,
            );
        }
        for nc_mv in &nc_mv_eliminations {
            let mut refs = Vec::new();
            collect_expr_vars(&current, nc_mv.obs_sd, &mut refs);
            for term in &nc_mv.terms {
                if let Some(mu) = term.prior_mean {
                    collect_expr_vars(&current, mu, &mut refs);
                }
                if let Some(sd) = term.prior_sd {
                    collect_expr_vars(&current, sd, &mut refs);
                }
            }
            let names = nc_mv
                .terms
                .iter()
                .map(|t| t.eliminated_name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let owner = format!("Pass 4 non-centered MV block `[{names}]`");
            reserve_nc_vars(
                &current,
                &refs,
                &mut nc_done,
                &mut decisions,
                &owner,
                &nc_mv.rewrite.explain.spans,
            );
        }
        for nc_2d in &nc_2d_eliminations {
            let mut refs = Vec::new();
            collect_expr_vars(&current, nc_2d.obs_sd, &mut refs);
            if let Some(off) = nc_2d.base_offset {
                collect_expr_vars(&current, off, &mut refs);
            }
            if let Some(mask) = nc_2d.missing_mask {
                collect_expr_vars(&current, mask, &mut refs);
            }
            match nc_2d.coupling {
                numenomics_cert::NonCentered2dCoupling::Uncorrelated => {
                    for term in &nc_2d.terms {
                        if let Some(sd_e) = term.sd_expr {
                            collect_expr_vars(&current, sd_e, &mut refs);
                        }
                    }
                }
                numenomics_cert::NonCentered2dCoupling::Correlated { sd_var, chol_var } => {
                    if let Some(v) = sd_var {
                        refs.push(v);
                    }
                    if let Some(v) = chol_var {
                        refs.push(v);
                    }
                }
            }
            let owner = format!("Pass 4 non-centered 2D block `{}`", nc_2d.eliminated_name);
            reserve_nc_vars(
                &current,
                &refs,
                &mut nc_done,
                &mut decisions,
                &owner,
                &nc_2d.rewrite.explain.spans,
            );
        }
        for gp in &dense_gp_eliminations {
            let mut gp_refs = Vec::new();
            collect_dense_gp_referenced_vars(&current, gp, &mut gp_refs);
            let owner = format!("Pass 4 dense GP `{}`", gp.eliminated_name);
            reserve_nc_vars(
                &current,
                &gp_refs,
                &mut nc_done,
                &mut decisions,
                &owner,
                &gp.rewrite.explain.spans,
            );
        }
        for kgp in &kronecker_gp_eliminations {
            let mut kgp_refs = Vec::new();
            collect_kronecker_gp_referenced_vars(&current, kgp, &mut kgp_refs);
            collect_expr_vars(&current, kgp.inputs1, &mut kgp_refs);
            collect_expr_vars(&current, kgp.inputs2, &mut kgp_refs);
            if let Some(j1) = kgp.jitter1 {
                collect_expr_vars(&current, j1, &mut kgp_refs);
            }
            if let Some(j2) = kgp.jitter2 {
                collect_expr_vars(&current, j2, &mut kgp_refs);
            }
            let owner = format!(
                "Pass 4 Kronecker GP `{}`",
                kgp.eliminated_name
                    .as_deref()
                    .unwrap_or(kgp.obs_var_name.as_str())
            );
            reserve_nc_vars(
                &current,
                &kgp_refs,
                &mut nc_done,
                &mut decisions,
                &owner,
                &kgp.rewrite.explain.spans,
            );
        }
        for conj in &conjugate_eliminations {
            let mut conj_refs = Vec::new();
            collect_expr_vars(&current, conj.prior_param1, &mut conj_refs);
            if let Some(p2) = conj.prior_param2 {
                collect_expr_vars(&current, p2, &mut conj_refs);
            }
            for obs in &conj.obs_factors {
                if let Some(aux) = obs.aux_expr {
                    collect_expr_vars(&current, aux, &mut conj_refs);
                }
            }
            let owner = format!("Pass 4 conjugate `{}`", conj.eliminated_name);
            reserve_nc_vars(
                &current,
                &conj_refs,
                &mut nc_done,
                &mut decisions,
                &owner,
                &conj.rewrite.explain.spans,
            );
        }
        // Reserve Markov prior parameter and missing-mask dependencies of certified `DynamicBlock`
        // calls in `nc_done` (non-Markov observation scale funnels such as `eta_s` in
        // `gdsem_heteroscedastic` remain eligible for Pass 5 non-centering/partial-centering
        // because they preserve the original `VarId` in `deterministic_vars` and `lower_density.rs`
        // lowers them through `LowerCtx::lower_expr` after `det_topo_order`).
        //
        // HOWEVER, `HelmertCollapse` deletes its collapsed `(mu, u)` `VarId`s completely without
        // preserving them in `deterministic_vars`, so ALL variables referenced by ANY stored
        // `ExprId` of `dynamic_block_eliminations` MUST be reserved from `HelmertCollapse` (and
        // `ThinQr`) via `db_all_refs`.
        let mut db_all_refs = Vec::new();
        for db in &dynamic_block_eliminations {
            let mut db_nc_refs = Vec::new();
            for v in &db.vars {
                collect_expr_vars(&current, v.prior_mean, &mut db_all_refs);
                collect_expr_vars(&current, v.prior_sd, &mut db_all_refs);
                if let Some(mp) = &v.markov_prior {
                    collect_expr_vars(&current, mp.init_mean, &mut db_nc_refs);
                    if let Some(drift) = mp.step_drift {
                        collect_expr_vars(&current, drift, &mut db_nc_refs);
                    }
                    if let Some(coef) = mp.step_coef {
                        collect_expr_vars(&current, coef, &mut db_nc_refs);
                    }
                    collect_expr_vars(&current, v.prior_sd, &mut db_nc_refs);
                    if let Some(sd0) = mp.init_sd {
                        collect_expr_vars(&current, sd0, &mut db_nc_refs);
                    }
                }
            }
            for o in &db.obs_factors {
                collect_expr_vars(&current, o.obs_sd, &mut db_all_refs);
                if let Some(off) = o.offset {
                    collect_expr_vars(&current, off, &mut db_all_refs);
                }
                if let Some(mask) = o.missing_mask {
                    collect_expr_vars(&current, mask, &mut db_nc_refs);
                }
                for t in &o.terms {
                    if let Some(sc) = t.scale {
                        collect_expr_vars(&current, sc, &mut db_all_refs);
                    }
                    if let DynamicBlockTermAccess::MatVecDot {
                        per_coord_scale: Some(pcs),
                        ..
                    } = t.access
                    {
                        collect_expr_vars(&current, pcs, &mut db_all_refs);
                    }
                }
            }
            db_all_refs.extend_from_slice(&db_nc_refs);
            if !db_nc_refs.is_empty() {
                let names = db
                    .vars
                    .iter()
                    .map(|v| v.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                let owner = format!("Pass 4 dynamic block `[{names}]`");
                reserve_nc_vars(
                    &current,
                    &db_nc_refs,
                    &mut nc_done,
                    &mut decisions,
                    &owner,
                    &db.rewrite.explain.spans,
                );
            }
        }
        if opts.is_pass_enabled(AblatablePass::CirculantGp)
            && let Some(bound_data) = data
        {
            let mut cg_done = nc_done.clone();
            for &vid in &db_all_refs {
                if !cg_done.contains(&vid) {
                    cg_done.push(vid);
                }
            }
            let mut cg_attempted = std::collections::BTreeSet::new();
            let cg_cfg = CirculantGpConfig {
                min_dim: opts.circulant_gp_min_dim,
                ..CirculantGpConfig::default()
            };
            while let Some(cg) = circulant_gp_one_with_data(
                &current,
                bound_data,
                &cg_done,
                &reserved_names,
                &mut cg_attempted,
                cg_cfg,
                &mut circulant_gp_declines,
                &mut decisions,
            )? {
                opts.admit(&cg.rewrite, &cg.certificate)?;
                cg_done.push(cg.whitened_var);
                nc_done.push(cg.whitened_var);
                decisions.push(cg.rewrite.explain.clone());
                current = cg.rewrite.post.clone();
                circulant_gp_rewrites.push(cg);
            }
        }
        if opts.is_pass_enabled(AblatablePass::ThinQr)
            && let Some(bound_data) = data
        {
            let mut qr_done = nc_done.clone();
            for &vid in &db_all_refs {
                if !qr_done.contains(&vid) {
                    qr_done.push(vid);
                }
            }
            while let Some(qr) = thin_qr_one_with_data(
                &current,
                bound_data,
                &qr_done,
                &reserved_names,
                ThinQrConfig::default(),
                &mut decisions,
            )? {
                opts.admit(&qr.rewrite, &qr.certificate)?;
                qr_done.push(qr.theta_var);
                nc_done.push(qr.theta_var);
                decisions.push(qr.rewrite.explain.clone());
                current = qr.rewrite.post.clone();
                thin_qr_rewrites.push(qr);
            }
        }
        if opts.is_pass_enabled(AblatablePass::HelmertCollapse) {
            let mut hc_done = nc_done.clone();
            for &vid in &db_all_refs {
                if !hc_done.contains(&vid) {
                    hc_done.push(vid);
                }
            }
            while let Some(hc) = helmert_collapse_one_with_data_and_centering(
                &current,
                &hc_done,
                &reserved_names,
                data,
                opts.is_pass_enabled(AblatablePass::PartialCenter),
                &mut decisions,
            )? {
                opts.admit(&hc.rewrite, &hc.certificate)?;
                hc_done.push(hc.mu_eff_var);
                hc_done.push(hc.u_zs_var);
                nc_done.push(hc.mu_eff_var);
                nc_done.push(hc.u_zs_var);
                decisions.push(hc.rewrite.explain.clone());
                current = hc.rewrite.post.clone();
                helmert_collapses.push(hc);
            }
        }
        if opts.is_pass_enabled(AblatablePass::HelmertZeroMean) {
            let mut hz_done = nc_done.clone();
            for &vid in &db_all_refs {
                if !hz_done.contains(&vid) {
                    hz_done.push(vid);
                }
            }
            while let Some(hz) = helmert_zero_mean_one_with_data_and_centering(
                &current,
                &hz_done,
                &reserved_names,
                data,
                opts.is_pass_enabled(AblatablePass::PartialCenter),
                &mut decisions,
            )? {
                opts.admit(&hz.rewrite, &hz.certificate)?;
                hz_done.push(hz.u_zs_var);
                nc_done.push(hz.u_zs_var);
                decisions.push(hz.rewrite.explain.clone());
                current = hz.rewrite.post.clone();
                helmert_zero_means.push(hz);
            }
        }
        if opts.is_pass_enabled(AblatablePass::PartialCenter)
            && let Some(bound_data) = data
        {
            while let Some(pc) =
                partial_center_one_with_data(&current, bound_data, &nc_done, &reserved_names)?
            {
                opts.admit(&pc.rewrite, &pc.certificate)?;
                nc_done.push(pc.partial_var);
                decisions.push(pc.rewrite.explain.clone());
                current = pc.rewrite.post.clone();
                partial_centerings.push(pc);
            }
        } else if opts.is_pass_enabled(AblatablePass::NonCenter) {
            while let Some(nc) = non_center_one_with_reserved(&current, &nc_done, &reserved_names)?
            {
                opts.admit(&nc.rewrite, &nc.certificate)?;
                nc_done.push(nc.non_centered_var);
                decisions.push(nc.rewrite.explain.clone());
                current = nc.rewrite.post.clone();
                non_centerings.push(nc);
            }
        }
    }

    // Post-Pass-5 compile-time invariant: verify every certified Dense GP block's referenced
    // variables remain directly bindable in the final `post_constrained` density. If any
    // downstream pass ever mutated or moved a referenced variable, roll back cleanly to an
    // uncollapsed plan (`enable_dense_gp = false`) rather than emitting an unbindable plan.
    if !dense_gp_eliminations
        .iter()
        .all(|gp| dense_gp_bindable_in_density(&current, gp))
    {
        return compile_with_passes(model, opts.with_dense_gp(false), apply_bijectors, data);
    }
    if !kronecker_gp_eliminations
        .iter()
        .all(|kgp| kronecker_gp_bindable_in_density(&current, kgp))
    {
        return compile_with_passes(model, opts.with_kronecker_gp(false), apply_bijectors, data);
    }

    // Pass 6: Support bijectors (`Constrained -> Unconstrained`), applied exactly once
    let bijectors = if apply_bijectors {
        apply_pass6_bijectors(&current, &mut decisions)
    } else {
        Vec::new()
    };

    let coordinates = if apply_bijectors {
        CoordinateSpace::Unconstrained
    } else {
        CoordinateSpace::Constrained
    };
    let unconstrained = current.clone().into_unconstrained(bijectors.clone());

    Ok(CompiledPlan {
        model_hash,
        model: model.clone(),
        pre_density,
        post_constrained: current,
        unconstrained,
        fp_stabilizations,
        hmm_marginals,
        eliminations,
        multi_obs_eliminations,
        mv_eliminations,
        nc_mv_eliminations,
        nc_2d_eliminations,
        dense_gp_eliminations,
        kronecker_gp_eliminations,
        kronecker_gp_declines,
        dynamic_block_eliminations,
        conjugate_eliminations,
        dense_gp_analysis,
        dense_gp_cert_declines,
        circulant_gp_rewrites,
        circulant_gp_declines,
        thin_qr_rewrites,
        helmert_collapses,
        helmert_zero_means,
        partial_centerings,
        non_centerings,
        bijectors,
        decisions,
        optimize,
        coordinates,
        ablated_passes: opts.ablated,
    })
}

fn reserve_nc_vars(
    current: &Density<Constrained>,
    vars: &[VarId],
    nc_done: &mut Vec<VarId>,
    decisions: &mut Vec<Decision>,
    owner_desc: &str,
    spans: &[numenomics_model::SourceSpan],
) {
    for &vid in vars {
        if nc_done.contains(&vid) {
            continue;
        }
        nc_done.push(vid);
        if current.state_vars.iter().any(|v| {
            v.id == vid
                && v.ty.dtype == numenomics_model::Dtype::Real
                && v.ty.support == Support::Real
                && v.ty.dims.len() == 1
        }) && let Some(name) = lookup_var_name(current, vid)
        {
            decisions.push(Decision {
                pass: 5,
                rule: RuleId::new("non_center_chart"),
                status: DecisionStatus::Skipped,
                reason: format!("{name} referenced by {owner_desc}; kept in state_vars"),
                spans: spans.to_vec(),
                predicted_cost: None,
            });
        }
    }
}

fn lookup_dim_name(density: &Density<Constrained>, dim: DimId) -> Option<&str> {
    density
        .dims
        .iter()
        .find(|d| d.id == dim)
        .map(|d| d.name.as_str())
}

fn lookup_var_name(density: &Density<Constrained>, var: VarId) -> Option<&str> {
    density
        .state_vars
        .iter()
        .chain(density.data_vars.iter())
        .chain(density.deterministic_vars.iter())
        .find(|v| v.id == var)
        .map(|v| v.name.as_str())
}

fn expr_is_const_real(density: &Density<Constrained>, expr: ExprId, expected: f64) -> bool {
    density.exprs.get(expr).is_some_and(|node| {
        matches!(
            &node.kind,
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(v)),
                dims,
            } if dims.is_empty() && v.to_bits() == expected.to_bits()
        )
    })
}

fn expected_obs_dim_and_map<'a>(
    step_pre: &'a Density<Constrained>,
    group_dim: DimId,
    obs_index: &ObsIndexSpec,
) -> Option<(&'a str, Option<&'a str>)> {
    match *obs_index {
        ObsIndexSpec::DirectPlate => Some((lookup_dim_name(step_pre, group_dim)?, None)),
        ObsIndexSpec::IndexedMap {
            obs_dim,
            index_map_var,
        } => Some((
            lookup_dim_name(step_pre, obs_dim)?,
            Some(lookup_var_name(step_pre, index_map_var)?),
        )),
    }
}

#[allow(clippy::too_many_lines)]
fn verify_hmm_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    hmm: &HmmMarginalElimination,
) -> Result<(), CertError> {
    let CertWitness::HmmMarginal(w) = &hmm.certificate.witness else {
        return Err(CertError::InvalidHmmMarginal(format!(
            "HmmMarginalElimination `{}` does not carry an HmmMarginalWitness",
            hmm.discrete_name
        )));
    };
    let miss = |field: &str| {
        CertError::InvalidHmmMarginal(format!("{field} missing from step pre-density"))
    };
    let discrete_name = lookup_var_name(step_pre, w.discrete_var).ok_or_else(|| {
        CertError::InvalidEliminatedVar(w.discrete_var, "missing from step pre-density".into())
    })?;
    let time_dim_name = lookup_dim_name(step_pre, w.time_dim).ok_or_else(|| miss("time_dim"))?;
    let state_dim_name = lookup_dim_name(step_pre, w.state_dim).ok_or_else(|| miss("state_dim"))?;
    let init_probs_name =
        lookup_var_name(step_pre, w.init_probs_var).ok_or_else(|| miss("init_probs_var"))?;
    let trans_name = lookup_var_name(step_pre, w.trans_var).ok_or_else(|| miss("trans_var"))?;
    let obs_var_name = step_pre
        .data_vars
        .iter()
        .find(|v| v.id == w.obs_var)
        .map(|v| v.name.as_str())
        .ok_or_else(|| miss("obs_var in data_vars"))?;

    if hmm.emission_args.len() != w.emission_args.len() {
        return Err(CertError::InvalidHmmMarginal(format!(
            "HmmMarginalElimination `{}` emission_args length diverges from certified HmmMarginalWitness",
            hmm.discrete_name
        )));
    }
    for (spec, warg) in hmm.emission_args.iter().zip(&w.emission_args) {
        if spec.to_witness_arg() != *warg {
            return Err(CertError::InvalidHmmMarginal(format!(
                "HmmMarginalElimination `{}` emission arg diverges from certified HmmMarginalWitness",
                hmm.discrete_name
            )));
        }
        match spec {
            HmmEmissionArgSpec::Const { .. } => {}
            HmmEmissionArgSpec::Scalar { var, name }
            | HmmEmissionArgSpec::PerState { var, name }
            | HmmEmissionArgSpec::PerTimeData { var, name } => {
                let expected_name =
                    lookup_var_name(step_pre, *var).ok_or_else(|| miss("emission_arg var"))?;
                if name != expected_name {
                    return Err(CertError::InvalidHmmMarginal(format!(
                        "HmmMarginalElimination `{}` emission arg name `{name}` diverges from `{expected_name}`",
                        hmm.discrete_name
                    )));
                }
            }
            HmmEmissionArgSpec::PerStateVec {
                var,
                name,
                event_dim,
                event_dim_name,
            } => {
                let expected_name =
                    lookup_var_name(step_pre, *var).ok_or_else(|| miss("emission_arg var"))?;
                let expected_dim = lookup_dim_name(step_pre, *event_dim)
                    .ok_or_else(|| miss("emission_arg event_dim"))?;
                if name != expected_name || event_dim_name != expected_dim {
                    return Err(CertError::InvalidHmmMarginal(format!(
                        "HmmMarginalElimination `{}` PerStateVec metadata diverges from certified witness",
                        hmm.discrete_name
                    )));
                }
            }
        }
    }

    if hmm.discrete_var != w.discrete_var
        || hmm.discrete_name != discrete_name
        || hmm.time_dim != w.time_dim
        || hmm.time_dim_name != time_dim_name
        || hmm.state_dim != w.state_dim
        || hmm.state_dim_name != state_dim_name
        || hmm.init_probs_var != w.init_probs_var
        || hmm.init_probs_name != init_probs_name
        || hmm.trans_var != w.trans_var
        || hmm.trans_name != trans_name
        || hmm.emission_family != w.emission_family
        || hmm.obs_var != w.obs_var
        || hmm.obs_var_name != obs_var_name
        || hmm.missing_mask != w.missing_mask
    {
        return Err(CertError::InvalidHmmMarginal(format!(
            "HmmMarginalElimination `{}` wrapper fields diverge from certified HmmMarginalWitness",
            hmm.discrete_name
        )));
    }
    let recon_ok = matches!(
        &hmm.rewrite.reconstruct.kind,
        KernelKind::ForwardBackward {
            seq_dim,
            state_dim,
            eliminated,
        } if *seq_dim == w.time_dim
            && *state_dim == w.state_dim
            && *eliminated == w.discrete_var
    );
    if !recon_ok {
        return Err(CertError::InvalidPostFactors(format!(
            "HmmMarginalElimination `{}` reconstruction kernel diverges from certified HMM witness",
            hmm.discrete_name
        )));
    }
    Ok(())
}

fn verify_block_diag_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    elim: &BlockDiagElimination,
) -> Result<(), CertError> {
    match &elim.certificate.witness {
        CertWitness::LogQuadBlockDiag(w) => verify_centered_block_diag_wrapper(step_pre, elim, w),
        CertWitness::LogQuadNonCenteredBlockDiag(w) => {
            verify_nc_block_diag_wrapper(step_pre, elim, w)
        }
        _ => Err(CertError::InvalidObsFactor(format!(
            "BlockDiagElimination `{}` does not carry a 1D LogQuad witness",
            elim.eliminated_name
        ))),
    }
}

fn verify_centered_block_diag_wrapper(
    step_pre: &Density<Constrained>,
    elim: &BlockDiagElimination,
    w: &numenomics_cert::LogQuadBlockDiagWitness,
) -> Result<(), CertError> {
    if elim.is_non_centered {
        return Err(CertError::InvalidObsFactor(format!(
            "BlockDiagElimination `{}` marks is_non_centered=true on a centered LogQuadBlockDiagWitness",
            elim.eliminated_name
        )));
    }
    let Some(elim_name) = lookup_var_name(step_pre, w.eliminated_var) else {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "missing from step pre-density".into(),
        ));
    };
    let Some(plate_name) = lookup_dim_name(step_pre, w.plate_dim) else {
        return Err(CertError::InvalidObsFactor(
            "plate_dim missing from step pre-density".into(),
        ));
    };
    let Some((obs_dim_name, index_map_name)) =
        expected_obs_dim_and_map(step_pre, w.plate_dim, &w.obs_index)
    else {
        return Err(CertError::InvalidObsFactor(
            "obs_index dims/vars missing from step pre-density".into(),
        ));
    };
    let Some(obs_var_name) = lookup_var_name(step_pre, w.obs_var) else {
        return Err(CertError::InvalidObsFactor(
            "obs_var missing from step pre-density".into(),
        ));
    };
    if elim.eliminated_var != w.eliminated_var
        || elim.eliminated_name != elim_name
        || elim.plate_dim != w.plate_dim
        || elim.plate_dim_name != plate_name
        || elim.obs_index != w.obs_index
        || elim.obs_dim_name != obs_dim_name
        || elim.index_map_name.as_deref() != index_map_name
        || elim.obs_var_name != obs_var_name
        || elim.prior_mean != w.prior_mean
        || elim.prior_sd != w.prior_sd
        || elim.obs_sd != w.obs_sd
    {
        return Err(CertError::InvalidObsFactor(format!(
            "BlockDiagElimination `{}` wrapper fields diverge from certified LogQuadBlockDiagWitness",
            elim.eliminated_name
        )));
    }
    let expected_prec = LinOp::BlockDiag {
        dim: w.plate_dim,
        block: Box::new(LinOp::Diag {
            dim: w.plate_dim,
            diag: w.reconstruct_precision,
        }),
    };
    let recon_ok = matches!(
        &elim.rewrite.reconstruct.kind,
        KernelKind::GaussianConditional {
            eliminated,
            precision,
            linear,
        } if eliminated.as_slice() == [w.eliminated_var]
            && *precision == expected_prec
            && *linear == w.reconstruct_linear
    );
    if !recon_ok {
        return Err(CertError::InvalidPostFactors(format!(
            "BlockDiagElimination `{}` reconstruction kernel diverges from certified centered witness",
            elim.eliminated_name
        )));
    }
    Ok(())
}

fn verify_nc_block_diag_wrapper(
    step_pre: &Density<Constrained>,
    elim: &BlockDiagElimination,
    w: &numenomics_cert::LogQuadNonCenteredBlockDiagWitness,
) -> Result<(), CertError> {
    if !elim.is_non_centered {
        return Err(CertError::InvalidObsFactor(format!(
            "BlockDiagElimination `{}` marks is_non_centered=false on a LogQuadNonCenteredBlockDiagWitness",
            elim.eliminated_name
        )));
    }
    let Some(elim_name) = lookup_var_name(step_pre, w.eliminated_var) else {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "missing from step pre-density".into(),
        ));
    };
    let Some(plate_name) = lookup_dim_name(step_pre, w.plate_dim) else {
        return Err(CertError::InvalidObsFactor(
            "plate_dim missing from step pre-density".into(),
        ));
    };
    let Some((obs_dim_name, index_map_name)) =
        expected_obs_dim_and_map(step_pre, w.plate_dim, &w.obs_index)
    else {
        return Err(CertError::InvalidObsFactor(
            "obs_index dims/vars missing from step pre-density".into(),
        ));
    };
    let Some(obs_var_name) = lookup_var_name(step_pre, w.obs_var) else {
        return Err(CertError::InvalidObsFactor(
            "obs_var missing from step pre-density".into(),
        ));
    };
    let prior_mean_ok = match w.prior_mean {
        Some(m) => elim.prior_mean == m,
        None => expr_is_const_real(&elim.rewrite.post, elim.prior_mean, 0.0),
    };
    let prior_sd_ok = match w.prior_sd {
        Some(s) => elim.prior_sd == s,
        None => expr_is_const_real(&elim.rewrite.post, elim.prior_sd, 1.0),
    };
    if elim.eliminated_var != w.eliminated_var
        || elim.eliminated_name != elim_name
        || elim.plate_dim != w.plate_dim
        || elim.plate_dim_name != plate_name
        || elim.obs_index != w.obs_index
        || elim.obs_dim_name != obs_dim_name
        || elim.index_map_name.as_deref() != index_map_name
        || elim.obs_var_name != obs_var_name
        || !prior_mean_ok
        || !prior_sd_ok
        || elim.obs_sd != w.obs_sd
    {
        return Err(CertError::InvalidObsFactor(format!(
            "BlockDiagElimination `{}` wrapper fields diverge from certified LogQuadNonCenteredBlockDiagWitness",
            elim.eliminated_name
        )));
    }
    let expected_prec = LinOp::BlockDiag {
        dim: w.plate_dim,
        block: Box::new(LinOp::Diag {
            dim: w.plate_dim,
            diag: w.reconstruct_precision,
        }),
    };
    let recon_ok = matches!(
        &elim.rewrite.reconstruct.kind,
        KernelKind::GaussianConditional {
            eliminated,
            precision,
            linear,
        } if eliminated.as_slice() == [w.eliminated_var]
            && *precision == expected_prec
            && *linear == w.reconstruct_linear
    );
    if !recon_ok {
        return Err(CertError::InvalidPostFactors(format!(
            "BlockDiagElimination `{}` reconstruction kernel diverges from certified non-centered witness",
            elim.eliminated_name
        )));
    }
    Ok(())
}

fn verify_multi_obs_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    elim: &MultiObsBlockDiagElimination,
) -> Result<(), CertError> {
    let CertWitness::LogQuadMultiObsBlockDiag(w) = &elim.certificate.witness else {
        return Err(CertError::InvalidObsFactor(format!(
            "MultiObsBlockDiagElimination `{}` does not carry a LogQuadMultiObsBlockDiagWitness",
            elim.eliminated_name
        )));
    };
    let Some(elim_name) = lookup_var_name(step_pre, w.eliminated_var) else {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "missing from step pre-density".into(),
        ));
    };
    let Some(plate_name) = lookup_dim_name(step_pre, w.plate_dim) else {
        return Err(CertError::InvalidObsFactor(
            "plate_dim missing from step pre-density".into(),
        ));
    };
    if elim.eliminated_var != w.eliminated_var
        || elim.eliminated_name != elim_name
        || elim.plate_dim != w.plate_dim
        || elim.plate_dim_name != plate_name
        || elim.prior_factor_id != w.prior_factor_id
        || elim.prior_mean != w.prior_mean
        || elim.prior_sd != w.prior_sd
        || elim.prior_missing_mask != w.prior_missing_mask
        || elim.marginal_factor_id != w.marginal_factor_id
        || elim.obs_factors.len() != w.obs_factors.len()
    {
        return Err(CertError::InvalidObsFactor(format!(
            "MultiObsBlockDiagElimination `{}` wrapper metadata diverges from certified witness",
            elim.eliminated_name
        )));
    }
    for (obs, obs_w) in elim.obs_factors.iter().zip(&w.obs_factors) {
        let Some((obs_dim_name, index_map_name)) =
            expected_obs_dim_and_map(step_pre, w.plate_dim, &obs_w.obs_index)
        else {
            return Err(CertError::InvalidObsFactor(
                "obs_index dims/vars missing from step pre-density".into(),
            ));
        };
        let Some(obs_var_name) = lookup_var_name(step_pre, obs_w.obs_var) else {
            return Err(CertError::InvalidObsFactor(
                "obs_var missing from step pre-density".into(),
            ));
        };
        if obs.factor_id != obs_w.factor_id
            || obs.obs_index != obs_w.obs_index
            || obs.obs_dim_name != obs_dim_name
            || obs.index_map_name.as_deref() != index_map_name
            || obs.obs_var != obs_w.obs_var
            || obs.obs_var_name != obs_var_name
            || obs.offset != obs_w.offset
            || obs.slope != obs_w.slope
            || obs.negate_slope != obs_w.negate_slope
            || obs.obs_sd != obs_w.obs_sd
            || obs.missing_mask != obs_w.missing_mask
        {
            return Err(CertError::InvalidObsFactor(format!(
                "MultiObsBlockDiagElimination `{}` obs factor {:?} diverges from certified witness",
                elim.eliminated_name, obs_w.factor_id
            )));
        }
    }
    let expected_prec = LinOp::BlockDiag {
        dim: w.plate_dim,
        block: Box::new(LinOp::Diag {
            dim: w.plate_dim,
            diag: w.reconstruct_precision,
        }),
    };
    let recon_ok = matches!(
        &elim.rewrite.reconstruct.kind,
        KernelKind::GaussianConditional {
            eliminated,
            precision,
            linear,
        } if eliminated.as_slice() == [w.eliminated_var]
            && *precision == expected_prec
            && *linear == w.reconstruct_linear
    );
    if !recon_ok {
        return Err(CertError::InvalidPostFactors(format!(
            "MultiObsBlockDiagElimination `{}` reconstruction kernel diverges from certified witness",
            elim.eliminated_name
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn verify_block_diag_nc_2d_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    nc_2d: &BlockDiagNc2dElimination,
) -> Result<(), CertError> {
    let CertWitness::LogQuadNonCentered2dBlockDiag(w) = &nc_2d.certificate.witness else {
        return Err(CertError::InvalidBlockDiagMv(format!(
            "BlockDiagNc2dElimination `{}` does not carry a LogQuadNonCentered2dBlockDiagWitness",
            nc_2d.eliminated_name
        )));
    };
    let Some(elim_name) = lookup_var_name(step_pre, w.eliminated_var) else {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "missing from step pre-density".into(),
        ));
    };
    let Some(feature_dim_name) = lookup_dim_name(step_pre, w.feature_dim) else {
        return Err(CertError::InvalidBlockDiagMv(
            "feature_dim missing from step pre-density".into(),
        ));
    };
    let Some(group_dim_name) = lookup_dim_name(step_pre, w.group_dim) else {
        return Err(CertError::InvalidBlockDiagMv(
            "group_dim missing from step pre-density".into(),
        ));
    };
    let Some((obs_dim_name, index_map_name)) =
        expected_obs_dim_and_map(step_pre, w.group_dim, &w.obs_index)
    else {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_index dims/vars missing from step pre-density".into(),
        ));
    };
    let Some(obs_var_name) = lookup_var_name(step_pre, w.obs_var) else {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_var missing from step pre-density".into(),
        ));
    };
    if nc_2d.eliminated_var != w.eliminated_var
        || nc_2d.eliminated_name != elim_name
        || nc_2d.feature_dim != w.feature_dim
        || nc_2d.feature_dim_name != feature_dim_name
        || nc_2d.group_dim != w.group_dim
        || nc_2d.group_dim_name != group_dim_name
        || nc_2d.obs_dim_name != obs_dim_name
        || nc_2d.obs_index != w.obs_index
        || nc_2d.index_map_name.as_deref() != index_map_name
        || nc_2d.obs_var != w.obs_var
        || nc_2d.obs_var_name != obs_var_name
        || nc_2d.base_offset != w.base_offset
        || nc_2d.obs_sd != w.obs_sd
        || nc_2d.missing_mask != w.missing_mask
        || nc_2d.coupling != w.coupling
        || nc_2d.pruned_det_vars != w.pruned_det_vars
        || nc_2d.marginal_factor_id != w.marginal_factor_id
        || nc_2d.terms.len() != w.terms.len()
    {
        return Err(CertError::InvalidBlockDiagMv(format!(
            "BlockDiagNc2dElimination `{}` wrapper metadata diverges from certified witness",
            nc_2d.eliminated_name
        )));
    }
    for (term, tw) in nc_2d.terms.iter().zip(&w.terms) {
        let expected_cov = match tw.covariate_var {
            Some(cv) => Some(lookup_var_name(step_pre, cv).ok_or_else(|| {
                CertError::InvalidBlockDiagMv("covariate_var missing from step pre-density".into())
            })?),
            None => None,
        };
        if term.row_idx != tw.row_idx
            || term.sd_expr != tw.sd_expr
            || term.covariate_var != tw.covariate_var
            || term.covariate_name.as_deref() != expected_cov
            || term.negate != tw.negate
        {
            return Err(CertError::InvalidBlockDiagMv(format!(
                "BlockDiagNc2dElimination `{}` term metadata diverges from certified witness",
                nc_2d.eliminated_name
            )));
        }
    }
    let expected_prec = LinOp::BlockDiag {
        dim: w.group_dim,
        block: Box::new(LinOp::Dense {
            dim: w.feature_dim,
            matrix: w.reconstruct_precision,
        }),
    };
    let recon_ok = matches!(
        &nc_2d.rewrite.reconstruct.kind,
        KernelKind::GaussianConditional {
            eliminated,
            precision,
            linear,
        } if eliminated.as_slice() == [w.eliminated_var]
            && *precision == expected_prec
            && *linear == w.reconstruct_linear
    );
    if !recon_ok {
        return Err(CertError::InvalidPostFactors(format!(
            "BlockDiagNc2dElimination `{}` reconstruction kernel diverges from certified witness",
            nc_2d.eliminated_name
        )));
    }
    Ok(())
}

fn verify_block_diag_mv_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    mv: &BlockDiagMvElimination,
) -> Result<(), CertError> {
    let CertWitness::LogQuadBlockDiagMv(w) = &mv.certificate.witness else {
        return Err(CertError::InvalidBlockDiagMv(format!(
            "BlockDiagMvElimination `{}` does not carry a LogQuadBlockDiagMvWitness",
            mv.eliminated_name
        )));
    };
    let Some(elim_name) = lookup_var_name(step_pre, w.eliminated_var) else {
        return Err(CertError::InvalidBlockDiagMv(
            "eliminated_var missing from step pre-density".into(),
        ));
    };
    let Some(group_dim_name) = lookup_dim_name(step_pre, w.group_dim) else {
        return Err(CertError::InvalidBlockDiagMv(
            "group_dim missing from step pre-density".into(),
        ));
    };
    let Some(feature_dim_name) = lookup_dim_name(step_pre, w.feature_dim) else {
        return Err(CertError::InvalidBlockDiagMv(
            "feature_dim missing from step pre-density".into(),
        ));
    };
    let Some(obs_y_decl) = step_pre.data_vars.iter().find(|v| v.id == w.obs_y_var) else {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_y_var missing from step pre-density".into(),
        ));
    };
    let Some(&obs_dim) = obs_y_decl.ty.dims.first() else {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_y_var has no observation plate dimension".into(),
        ));
    };
    let Some(obs_dim_name) = lookup_dim_name(step_pre, obs_dim) else {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_dim missing from step pre-density".into(),
        ));
    };
    let Some(prior_mu_name) = lookup_var_name(step_pre, w.prior_mu_var) else {
        return Err(CertError::InvalidBlockDiagMv(
            "prior_mu_var missing from step pre-density".into(),
        ));
    };
    let Some(design_name) = lookup_var_name(step_pre, w.design_var) else {
        return Err(CertError::InvalidBlockDiagMv(
            "design_var missing from step pre-density".into(),
        ));
    };
    let Some(group_map_name) = lookup_var_name(step_pre, w.group_map_var) else {
        return Err(CertError::InvalidBlockDiagMv(
            "group_map_var missing from step pre-density".into(),
        ));
    };
    if mv.eliminated_var != w.eliminated_var
        || mv.eliminated_name != elim_name
        || mv.group_dim != w.group_dim
        || mv.group_dim_name != group_dim_name
        || mv.feature_dim != w.feature_dim
        || mv.feature_dim_name != feature_dim_name
        || mv.obs_dim != obs_dim
        || mv.obs_dim_name != obs_dim_name
        || mv.prior_mu_var != w.prior_mu_var
        || mv.prior_mu_name != prior_mu_name
        || mv.prior_tau_var != w.prior_tau_var
        || mv.prior_chol_corr_var != w.prior_chol_corr_var
        || mv.obs_sigma_var != w.obs_sigma_var
        || mv.design_name != design_name
        || mv.group_map_name != group_map_name
        || mv.obs_y_name != obs_y_decl.name
    {
        return Err(CertError::InvalidBlockDiagMv(format!(
            "BlockDiagMvElimination `{}` wrapper fields diverge from certified LogQuadBlockDiagMvWitness",
            mv.eliminated_name
        )));
    }
    let expected_prec = LinOp::BlockDiag {
        dim: w.group_dim,
        block: Box::new(LinOp::Dense {
            dim: w.feature_dim,
            matrix: w.reconstruct_precision,
        }),
    };
    let recon_ok = matches!(
        &mv.rewrite.reconstruct.kind,
        KernelKind::GaussianConditional {
            eliminated,
            precision,
            linear,
        } if eliminated.as_slice() == [w.eliminated_var]
            && *precision == expected_prec
            && *linear == w.reconstruct_linear
    );
    if !recon_ok {
        return Err(CertError::InvalidPostFactors(format!(
            "BlockDiagMvElimination `{}` reconstruction kernel diverges from certified centered MV witness",
            mv.eliminated_name
        )));
    }
    Ok(())
}

fn verify_block_diag_nc_mv_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    nc_mv: &BlockDiagNcMvElimination,
) -> Result<(), CertError> {
    let CertWitness::LogQuadNonCenteredBlockDiagMv(w) = &nc_mv.certificate.witness else {
        return Err(CertError::InvalidBlockDiagMv(
            "BlockDiagNcMvElimination does not carry a LogQuadNonCenteredBlockDiagMvWitness".into(),
        ));
    };
    if nc_mv.terms.len() != w.terms.len() {
        return Err(CertError::InvalidBlockDiagMv(
            "BlockDiagNcMvElimination term count diverges from certified witness".into(),
        ));
    }
    let Some(group_dim_name) = lookup_dim_name(step_pre, w.group_dim) else {
        return Err(CertError::InvalidBlockDiagMv(
            "group_dim missing from step pre-density".into(),
        ));
    };
    let Some((obs_dim_name, index_map_name)) =
        expected_obs_dim_and_map(step_pre, w.group_dim, &w.obs_index)
    else {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_index dims/vars missing from step pre-density".into(),
        ));
    };
    let Some(obs_var_name) = lookup_var_name(step_pre, w.obs_var) else {
        return Err(CertError::InvalidBlockDiagMv(
            "obs_var missing from step pre-density".into(),
        ));
    };
    if nc_mv.group_dim != w.group_dim
        || nc_mv.group_dim_name != group_dim_name
        || nc_mv.obs_index != w.obs_index
        || nc_mv.obs_dim_name != obs_dim_name
        || nc_mv.index_map_name.as_deref() != index_map_name
        || nc_mv.obs_var_name != obs_var_name
        || nc_mv.obs_sd != w.obs_sd
    {
        return Err(CertError::InvalidBlockDiagMv(
            "BlockDiagNcMvElimination wrapper metadata diverges from certified witness".into(),
        ));
    }
    let mut expected_eliminated = Vec::with_capacity(w.terms.len());
    for (term, wt) in nc_mv.terms.iter().zip(&w.terms) {
        let Some(elim_name) = lookup_var_name(step_pre, wt.eliminated_var) else {
            return Err(CertError::InvalidBlockDiagMv(
                "term eliminated_var missing from step pre-density".into(),
            ));
        };
        let expected_cov_name = match wt.covariate_var {
            Some(cv) => Some(lookup_var_name(step_pre, cv).ok_or_else(|| {
                CertError::InvalidBlockDiagMv(
                    "term covariate_var missing from step pre-density".into(),
                )
            })?),
            None => None,
        };
        if term.eliminated_var != wt.eliminated_var
            || term.eliminated_name != elim_name
            || term.prior_mean != wt.prior_mean
            || term.prior_sd != wt.prior_sd
            || term.covariate_name.as_deref() != expected_cov_name
        {
            return Err(CertError::InvalidBlockDiagMv(format!(
                "BlockDiagNcMvElimination term `{}` diverges from certified witness",
                term.eliminated_name
            )));
        }
        expected_eliminated.push(wt.eliminated_var);
    }
    let expected_prec = LinOp::BlockDiag {
        dim: w.group_dim,
        block: Box::new(LinOp::Dense {
            dim: w.group_dim,
            matrix: w.reconstruct_precision,
        }),
    };
    let recon_ok = matches!(
        &nc_mv.rewrite.reconstruct.kind,
        KernelKind::GaussianConditional {
            eliminated,
            precision,
            linear,
        } if *eliminated == expected_eliminated
            && *precision == expected_prec
            && *linear == w.reconstruct_linear
    );
    if !recon_ok {
        return Err(CertError::InvalidPostFactors(
            "BlockDiagNcMvElimination reconstruction kernel diverges from certified witness".into(),
        ));
    }
    Ok(())
}

fn verify_dense_gp_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    gp: &DenseGpElimination,
) -> Result<(), CertError> {
    let CertWitness::DenseGp(w) = &gp.certificate.witness else {
        return Err(CertError::InvalidDenseGp(format!(
            "DenseGpElimination `{}` does not carry a DenseGpWitness",
            gp.eliminated_name
        )));
    };
    let Some(elim_name) = lookup_var_name(step_pre, w.eliminated_var) else {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "missing from step pre-density".into(),
        ));
    };
    let Some(dim_name) = lookup_dim_name(step_pre, w.latent_dim) else {
        return Err(CertError::InvalidDenseGp(
            "latent_dim missing from step pre-density".into(),
        ));
    };
    let Some(obs_var_name) = lookup_var_name(step_pre, w.obs_var) else {
        return Err(CertError::InvalidObsFactor(
            "obs_var missing from step pre-density".into(),
        ));
    };
    if gp.eliminated_var != w.eliminated_var
        || gp.eliminated_name != elim_name
        || gp.latent_dim != w.latent_dim
        || gp.latent_dim_name != dim_name
        || gp.prior_factor_id != w.prior_factor_id
        || gp.obs_factor_id != w.obs_factor_id
        || gp.prior_mean != w.prior_mean
        || gp.prior_covariance != w.prior_covariance
        || gp.inputs_expr != w.inputs_expr
        || gp.amplitude_expr != w.amplitude_expr
        || gp.lengthscale_expr != w.lengthscale_expr
        || gp.jitter_expr != w.jitter_expr
        || gp.obs_var != w.obs_var
        || gp.obs_var_name != obs_var_name
        || gp.obs_sd != w.obs_sd
        || gp.marginal_factor_id != w.marginal_factor_id
        || gp.reconstruct_matheron != w.reconstruct_matheron
    {
        return Err(CertError::InvalidDenseGp(format!(
            "DenseGpElimination `{}` wrapper fields diverge from certified DenseGpWitness",
            gp.eliminated_name
        )));
    }
    let recon_ok = matches!(
        &gp.rewrite.reconstruct.kind,
        KernelKind::DenseGpMatheron {
            latent_dim,
            eliminated,
            spec,
        } if *latent_dim == w.latent_dim
            && *eliminated == w.eliminated_var
            && *spec == w.reconstruct_matheron
    );
    if !recon_ok {
        return Err(CertError::InvalidPostFactors(format!(
            "DenseGpElimination `{}` reconstruction kernel diverges from certified Matheron witness",
            gp.eliminated_name
        )));
    }
    Ok(())
}

fn verify_kronecker_gp_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    kgp: &KroneckerGpElimination,
) -> Result<(), CertError> {
    let CertWitness::KroneckerGp(w) = &kgp.certificate.witness else {
        return Err(CertError::InvalidKroneckerGp(
            "KroneckerGpElimination does not carry a KroneckerGpWitness".into(),
        ));
    };
    let expected_elim_name = match w.eliminated_var {
        Some(ev) => Some(lookup_var_name(step_pre, ev).ok_or_else(|| {
            CertError::InvalidEliminatedVar(ev, "missing from step pre-density".into())
        })?),
        None => None,
    };
    let Some(dim1_name) = lookup_dim_name(step_pre, w.dim1) else {
        return Err(CertError::InvalidKroneckerGp(
            "dim1 missing from step pre-density".into(),
        ));
    };
    let Some(dim2_name) = lookup_dim_name(step_pre, w.dim2) else {
        return Err(CertError::InvalidKroneckerGp(
            "dim2 missing from step pre-density".into(),
        ));
    };
    let Some(obs_var_name) = lookup_var_name(step_pre, w.obs_var) else {
        return Err(CertError::InvalidObsFactor(
            "obs_var missing from step pre-density".into(),
        ));
    };
    let lookup_inputs_name = |expr: ExprId| -> Option<&str> {
        let ExprKind::Atom {
            atom: Atom::Ref(vid),
            ..
        } = &step_pre.exprs.get(expr)?.kind
        else {
            return None;
        };
        lookup_var_name(step_pre, *vid)
    };
    let Some(inputs1_name) = lookup_inputs_name(w.inputs1) else {
        return Err(CertError::InvalidKroneckerGp(
            "inputs1 missing from step pre-density".into(),
        ));
    };
    let Some(inputs2_name) = lookup_inputs_name(w.inputs2) else {
        return Err(CertError::InvalidKroneckerGp(
            "inputs2 missing from step pre-density".into(),
        ));
    };
    if kgp.eliminated_var != w.eliminated_var
        || kgp.eliminated_name.as_deref() != expected_elim_name
        || kgp.dim1 != w.dim1
        || kgp.dim1_name != dim1_name
        || kgp.dim2 != w.dim2
        || kgp.dim2_name != dim2_name
        || kgp.prior_factor_id != w.prior_factor_id
        || kgp.obs_factor_id != w.obs_factor_id
        || kgp.prior_mean != w.prior_mean
        || kgp.kernel1 != w.kernel1
        || kgp.inputs1 != w.inputs1
        || kgp.inputs1_name != inputs1_name
        || kgp.params1 != w.params1
        || kgp.jitter1 != w.jitter1
        || kgp.kernel2 != w.kernel2
        || kgp.inputs2 != w.inputs2
        || kgp.inputs2_name != inputs2_name
        || kgp.params2 != w.params2
        || kgp.jitter2 != w.jitter2
        || kgp.obs_var != w.obs_var
        || kgp.obs_var_name != obs_var_name
        || kgp.obs_sd != w.obs_sd
        || kgp.marginal_factor_id != w.marginal_factor_id
        || kgp.reconstruct_expr != w.reconstruct_expr
    {
        return Err(CertError::InvalidKroneckerGp(format!(
            "KroneckerGpElimination `{}` wrapper fields diverge from certified KroneckerGpWitness",
            kgp.eliminated_name
                .as_deref()
                .unwrap_or(kgp.obs_var_name.as_str())
        )));
    }
    let recon_ok = match (w.eliminated_var, w.reconstruct_expr) {
        (Some(ev), Some(sp)) => matches!(
            &kgp.rewrite.reconstruct.kind,
            KernelKind::KroneckerGpConditional {
                dim1,
                dim2,
                eliminated,
                spec,
            } if *dim1 == w.dim1 && *dim2 == w.dim2 && *eliminated == ev && *spec == sp
        ),
        (None, None) => matches!(&kgp.rewrite.reconstruct.kind, KernelKind::Identity),
        _ => false,
    };
    if !recon_ok {
        return Err(CertError::InvalidKroneckerGp(
            "KroneckerGpElimination reconstruction kernel diverges from certified witness".into(),
        ));
    }
    Ok(())
}

fn verify_thin_qr_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    qr: &ThinQrRewrite,
) -> Result<(), CertError> {
    let CertWitness::ThinQr(w) = &qr.certificate.witness else {
        return Err(CertError::InvalidThinQr(format!(
            "ThinQrRewrite `{}` does not carry a ThinQrWitness",
            qr.beta_name
        )));
    };
    let Some(beta_name) = lookup_var_name(step_pre, w.beta_var) else {
        return Err(CertError::InvalidThinQr(
            "beta_var missing from step pre-density".into(),
        ));
    };
    let Some(design_name) = lookup_var_name(step_pre, w.design_var) else {
        return Err(CertError::InvalidThinQr(
            "design_var missing from step pre-density".into(),
        ));
    };
    if qr.beta_var != w.beta_var
        || qr.beta_name != beta_name
        || qr.theta_var != w.theta_var
        || qr.design_var != w.design_var
        || qr.design_name != design_name
        || qr.obs_dim != w.obs_dim
        || qr.pred_dim != w.pred_dim
        || qr.transposed != w.transposed
        || qr.q_ast_expr != w.q_ast_expr
        || qr.r_ast_inv_expr != w.r_ast_inv_expr
        || qr.jacobian_factor_id != w.jacobian_factor_id
        || qr.rewritten_sites != w.rewritten_sites
    {
        return Err(CertError::InvalidThinQr(format!(
            "ThinQrRewrite `{}` wrapper fields diverge from certified ThinQrWitness",
            qr.beta_name
        )));
    }
    let post = &qr.rewrite.post;
    let theta_ok = post.state_vars.iter().any(|v| {
        v.id == qr.theta_var && v.name == qr.theta_name && v.ty.dims.as_slice() == [qr.pred_dim]
    });
    let det_ok = post.deterministic_vars.last().is_some_and(|dv| {
        dv.id == qr.beta_var && dv.name == qr.beta_name && dv.ty.dims.as_slice() == [qr.pred_dim]
    });
    let recon_ok = post
        .deterministic_vars
        .last()
        .and_then(|dv| dv.init)
        .is_some_and(|init| {
            matches!(
                &qr.rewrite.reconstruct.kind,
                KernelKind::Deterministic { bindings }
                    if bindings.as_slice() == [(qr.beta_var, init)]
            )
        });
    if !theta_ok || !det_ok || !recon_ok {
        return Err(CertError::InvalidThinQr(format!(
            "ThinQrRewrite `{}` post state/deterministic bindings or reconstruct kernel diverge from witness",
            qr.beta_name
        )));
    }
    Ok(())
}

fn verify_helmert_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    hc: &HelmertCollapseRewrite,
) -> Result<(), CertError> {
    let CertWitness::HelmertCollapse(w) = &hc.certificate.witness else {
        return Err(CertError::InvalidHelmertCollapse(format!(
            "HelmertCollapseRewrite `{}` does not carry a HelmertCollapseWitness",
            hc.group_name
        )));
    };
    let Some(intercept_name) = lookup_var_name(step_pre, w.intercept_var) else {
        return Err(CertError::InvalidHelmertCollapse(
            "intercept_var missing from step pre-density".into(),
        ));
    };
    let Some(group_name) = lookup_var_name(step_pre, w.group_var) else {
        return Err(CertError::InvalidHelmertCollapse(
            "group_var missing from step pre-density".into(),
        ));
    };
    let Some(plate_dim_name) = lookup_dim_name(step_pre, w.plate_dim) else {
        return Err(CertError::InvalidHelmertCollapse(
            "plate_dim missing from step pre-density".into(),
        ));
    };
    if hc.intercept_var != w.intercept_var
        || hc.intercept_name != intercept_name
        || hc.group_var != w.group_var
        || hc.group_name != group_name
        || hc.plate_dim != w.plate_dim
        || hc.plate_dim_name != plate_dim_name
        || hc.mu_eff_var != w.mu_eff_var
        || hc.u_zs_var != w.u_zs_var
        || hc.intercept_prior_factor != w.intercept_prior_factor
        || hc.group_prior_factor != w.group_prior_factor
        || hc.mu_0 != w.mu_0
        || hc.tau_0 != w.tau_0
        || hc.sigma != w.sigma
        || hc.collapsed_prior_factor != w.collapsed_prior_factor
        || hc.non_centered_zs != w.non_centered_zs
    {
        return Err(CertError::InvalidHelmertCollapse(format!(
            "HelmertCollapseRewrite `({}, {})` wrapper fields diverge from certified witness",
            hc.intercept_name, hc.group_name
        )));
    }
    let post = &hc.rewrite.post;
    let mu_eff_ok = post.state_vars.iter().any(|v| {
        v.id == hc.mu_eff_var
            && v.name == hc.mu_eff_name
            && v.kind == numenomics_model::VarKind::Param
            && v.ty.stage == numenomics_model::Stage::Param
            && v.init.is_none()
            && v.ty.dims.is_empty()
    });
    let u_zs_ok = post.state_vars.iter().any(|v| {
        v.id == hc.u_zs_var
            && v.name == hc.u_zs_name
            && v.kind == numenomics_model::VarKind::Param
            && v.ty.stage == numenomics_model::Stage::Param
            && v.init.is_none()
            && v.ty.dims.as_slice() == [hc.plate_dim]
            && v.ty.support == Support::ZeroSum(hc.plate_dim)
    });
    let recon_ok = matches!(
        &hc.rewrite.reconstruct.kind,
        KernelKind::HelmertConditional {
            intercept,
            group_var,
            mu_eff_var,
            u_zs_var,
            plate_dim,
        } if *intercept == w.intercept_var
            && *group_var == w.group_var
            && *mu_eff_var == w.mu_eff_var
            && *u_zs_var == w.u_zs_var
            && *plate_dim == w.plate_dim
    );
    if !mu_eff_ok || !u_zs_ok || !recon_ok {
        return Err(CertError::InvalidHelmertCollapse(format!(
            "HelmertCollapseRewrite `({}, {})` post bindings or reconstruction kernel diverge from witness",
            hc.intercept_name, hc.group_name
        )));
    }
    Ok(())
}

fn verify_helmert_zero_mean_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    hz: &HelmertZeroMeanRewrite,
) -> Result<(), CertError> {
    let CertWitness::HelmertZeroMean(w) = &hz.certificate.witness else {
        return Err(CertError::InvalidHelmertZeroMean(format!(
            "HelmertZeroMeanRewrite `{}` does not carry a HelmertZeroMeanWitness",
            hz.group_name
        )));
    };
    let Some(group_name) = lookup_var_name(step_pre, w.group_var) else {
        return Err(CertError::InvalidHelmertZeroMean(
            "group_var missing from step pre-density".into(),
        ));
    };
    let Some(plate_dim_name) = lookup_dim_name(step_pre, w.plate_dim) else {
        return Err(CertError::InvalidHelmertZeroMean(
            "plate_dim missing from step pre-density".into(),
        ));
    };
    if hz.group_var != w.group_var
        || hz.group_name != group_name
        || hz.plate_dim != w.plate_dim
        || hz.plate_dim_name != plate_dim_name
        || hz.u_zs_var != w.u_zs_var
        || hz.group_prior_factor != w.group_prior_factor
        || hz.sigma != w.sigma
        || hz.collapsed_prior_factor != w.collapsed_prior_factor
        || hz.non_centered_zs != w.non_centered_zs
    {
        return Err(CertError::InvalidHelmertZeroMean(format!(
            "HelmertZeroMeanRewrite `{}` wrapper fields diverge from certified witness",
            hz.group_name
        )));
    }
    let post = &hz.rewrite.post;
    let u_zs_ok = post.state_vars.iter().any(|v| {
        v.id == hz.u_zs_var
            && v.name == hz.u_zs_name
            && v.kind == numenomics_model::VarKind::Param
            && v.ty.stage == numenomics_model::Stage::Param
            && v.init.is_none()
            && v.ty.dims.as_slice() == [hz.plate_dim]
            && v.ty.support == Support::ZeroSum(hz.plate_dim)
    });
    let recon_ok = matches!(
        &hz.rewrite.reconstruct.kind,
        KernelKind::HelmertZeroMeanPriorDraw {
            group_var,
            u_zs_var,
            plate_dim,
        } if *group_var == w.group_var
            && *u_zs_var == w.u_zs_var
            && *plate_dim == w.plate_dim
    );
    if !u_zs_ok || !recon_ok {
        return Err(CertError::InvalidHelmertZeroMean(format!(
            "HelmertZeroMeanRewrite `{}` post bindings or reconstruction kernel diverge from witness",
            hz.group_name
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn verify_partial_center_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    pc: &PartialCenterRewrite,
) -> Result<(), CertError> {
    let CertWitness::PartialCenter(w) = &pc.certificate.witness else {
        return Err(CertError::InvalidPartialCenter(format!(
            "PartialCenterRewrite `{}` does not carry a PartialCenterWitness",
            pc.centered_name
        )));
    };
    let Some(centered_name) = lookup_var_name(step_pre, w.centered_var) else {
        return Err(CertError::InvalidPartialCenter(
            "centered_var missing from step pre-density".into(),
        ));
    };
    let Some(plate_dim_name) = lookup_dim_name(step_pre, w.plate_dim) else {
        return Err(CertError::InvalidPartialCenter(
            "plate_dim missing from step pre-density".into(),
        ));
    };
    let wrapper_alpha_bits: Vec<u64> = pc.alphas.iter().map(|a| a.to_bits()).collect();
    if pc.centered_var != w.centered_var
        || pc.centered_name != centered_name
        || pc.partial_var != w.partial_var
        || pc.plate_dim != w.plate_dim
        || pc.plate_dim_name != plate_dim_name
        || pc.prior_factor_id != w.prior_factor_id
        || pc.partial_prior_factor_id != w.partial_prior_factor_id
        || pc.from_non_centered != w.from_non_centered
        || pc.unit_leading_dim != w.unit_leading_dim
        || pc.scaled_det_var != w.scaled_det_var
        || wrapper_alpha_bits != w.alpha_bits
    {
        return Err(CertError::InvalidPartialCenter(format!(
            "PartialCenterRewrite `{}` wrapper fields diverge from certified PartialCenterWitness",
            pc.centered_name
        )));
    }
    let expected_dims: Vec<DimId> = match pc.unit_leading_dim {
        Some(m) => vec![m, pc.plate_dim],
        None => vec![pc.plate_dim],
    };
    let post = &pc.rewrite.post;
    let z_ok = post.state_vars.iter().any(|v| {
        v.id == pc.partial_var
            && v.name == pc.partial_name
            && v.kind == numenomics_model::VarKind::Param
            && v.ty.stage == numenomics_model::Stage::Param
            && v.init.is_none()
            && v.ty.dims == expected_dims
    });
    let Some(binding) = post.deterministic_vars.last() else {
        return Err(CertError::InvalidPartialCenter(format!(
            "PartialCenterRewrite `{}` missing certified deterministic binding in post",
            pc.centered_name
        )));
    };
    let det_meta_ok = binding.id == pc.centered_var
        && binding.name == pc.centered_name
        && binding.ty.dims == expected_dims;
    let Some(init) = binding.init else {
        return Err(CertError::InvalidPartialCenter(format!(
            "PartialCenterRewrite `{}` deterministic binding missing init",
            pc.centered_name
        )));
    };
    // `w.loc`/`w.scale` are the raw pre-lifting expressions in `step_pre.exprs`, whereas
    // `pc.loc`/`pc.scale` are the vectorized plate-free expressions in `post.exprs`.
    // `verify_certificate` already proved that `binding.init` calls
    // `partial_center.fwd(...)` with valid liftings of `(w.loc, w.scale)`, so checking exact
    // equality against `binding.init` pins `pc.loc`/`pc.scale` to the certified post expressions.
    let init_ok = if w.from_non_centered {
        let one_minus_bits: Vec<u64> = w
            .alpha_bits
            .iter()
            .map(|&b| (1.0 - f64::from_bits(b)).to_bits())
            .collect();
        matches!(
            post.exprs.get(init).map(|n| &n.kind),
            Some(ExprKind::Call { kernel, args })
                if kernel.0 == numenomics_model::PARTIAL_CENTER_FWD_KERNEL
                    && args.len() == 3 + w.alpha_bits.len()
                    && matches!(
                        post.exprs.get(args[1]).map(|n| &n.kind),
                        Some(ExprKind::Map {
                            op: numenomics_model::MapOp::Inv,
                            args: inv_args,
                        }) if inv_args.as_slice() == [pc.scale]
                    )
                    && matches!(
                        post.exprs.get(args[2]).map(|n| &n.kind),
                        Some(ExprKind::Atom {
                            atom: Atom::Ref(vid),
                            dims,
                        }) if *vid == pc.partial_var && dims.is_empty()
                    )
                    && args[3..]
                        .iter()
                        .zip(&one_minus_bits)
                        .all(|(&e, &bits)| matches!(
                            post.exprs.get(e).map(|n| &n.kind),
                            Some(ExprKind::Atom {
                                atom: Atom::Const(Literal::Real(v)),
                                dims,
                            }) if dims.is_empty() && v.to_bits() == bits
                        ))
        )
    } else {
        matches!(
            post.exprs.get(init).map(|n| &n.kind),
            Some(ExprKind::Call { kernel, args })
                if kernel.0 == numenomics_model::PARTIAL_CENTER_FWD_KERNEL
                    && args.len() == 3 + w.alpha_bits.len()
                    && args[0] == pc.loc
                    && args[1] == pc.scale
                    && matches!(
                        post.exprs.get(args[2]).map(|n| &n.kind),
                        Some(ExprKind::Atom {
                            atom: Atom::Ref(vid),
                            dims,
                        }) if *vid == pc.partial_var && dims.is_empty()
                    )
                    && args[3..]
                        .iter()
                        .zip(&w.alpha_bits)
                        .all(|(&e, &bits)| matches!(
                            post.exprs.get(e).map(|n| &n.kind),
                            Some(ExprKind::Atom {
                                atom: Atom::Const(Literal::Real(v)),
                                dims,
                            }) if dims.is_empty() && v.to_bits() == bits
                        ))
        )
    };
    let recon_ok = matches!(
        &pc.rewrite.reconstruct.kind,
        KernelKind::Deterministic { bindings }
            if bindings.as_slice() == [(pc.centered_var, init)]
    );
    if !z_ok || !det_meta_ok || !init_ok || !recon_ok {
        return Err(CertError::InvalidPartialCenter(format!(
            "PartialCenterRewrite `{}` post state/deterministic bindings or reconstruct kernel diverge from witness",
            pc.centered_name
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn verify_dynamic_block_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    db: &DynamicBlockElimination,
) -> Result<(), CertError> {
    let CertWitness::DynamicBlock(w) = &db.certificate.witness else {
        return Err(CertError::InvalidDynamicBlock(
            "DynamicBlockElimination does not carry a DynamicBlockWitness".into(),
        ));
    };
    if db.vars.len() != w.eliminated_vars.len()
        || db.obs_factors.len() != w.obs_factors.len()
        || db.pruned_det_vars != w.pruned_det_vars
        || db.marginal_factor_id != w.marginal_factor_id
    {
        return Err(CertError::InvalidDynamicBlock(
            "DynamicBlockElimination wrapper counts or IDs diverge from certified witness".into(),
        ));
    }
    for (v, wv) in db.vars.iter().zip(&w.eliminated_vars) {
        let Some(name) = lookup_var_name(step_pre, wv.var_id) else {
            return Err(CertError::InvalidEliminatedVar(
                wv.var_id,
                "missing from step pre-density".into(),
            ));
        };
        let Some(pdim) = wv.plate_dim else {
            return Err(CertError::InvalidDynamicBlock(
                "DynamicBlockElimination expects 1D plate_dim".into(),
            ));
        };
        let Some(pdim_name) = lookup_dim_name(step_pre, pdim) else {
            return Err(CertError::InvalidDynamicBlock(
                "plate_dim missing from step pre-density".into(),
            ));
        };
        if v.var_id != wv.var_id
            || v.name != name
            || v.plate_dim != pdim
            || v.plate_dim_name != pdim_name
            || v.prior_factor_id != wv.prior_factor_id
            || v.prior_mean != wv.prior_mean
            || v.prior_sd != wv.prior_sd
            || v.is_non_centered != wv.is_non_centered
            || v.markov_prior != wv.markov_prior
        {
            return Err(CertError::InvalidDynamicBlock(format!(
                "DynamicBlockElimination var `{}` diverges from certified witness",
                v.name
            )));
        }
    }
    for (o, wo) in db.obs_factors.iter().zip(&w.obs_factors) {
        let Some(odim) = wo.obs_dim else {
            return Err(CertError::InvalidDynamicBlock(
                "DynamicBlockElimination expects 1D obs_dim".into(),
            ));
        };
        let Some(odim_name) = lookup_dim_name(step_pre, odim) else {
            return Err(CertError::InvalidDynamicBlock(
                "obs_dim missing from step pre-density".into(),
            ));
        };
        let Some(obs_var_name) = lookup_var_name(step_pre, wo.obs_var) else {
            return Err(CertError::InvalidObsFactor(
                "obs_var missing from step pre-density".into(),
            ));
        };
        if o.factor_id != wo.factor_id
            || o.obs_dim != odim
            || o.obs_dim_name != odim_name
            || o.obs_var != wo.obs_var
            || o.obs_var_name != obs_var_name
            || o.obs_sd != wo.obs_sd
            || o.offset != wo.offset
            || o.missing_mask != wo.missing_mask
            || o.terms.len() != wo.terms.len()
        {
            return Err(CertError::InvalidDynamicBlock(format!(
                "DynamicBlockElimination obs factor {:?} diverges from certified witness",
                o.factor_id
            )));
        }
        for (t, wt) in o.terms.iter().zip(&wo.terms) {
            if t.var_idx != wt.var_idx
                || t.access != wt.access
                || t.scale != wt.scale
                || t.negate != wt.negate
            {
                return Err(CertError::InvalidDynamicBlock(
                    "DynamicBlockElimination linear term diverges from certified witness".into(),
                ));
            }
        }
    }
    let expected_elim: Vec<VarId> = w.eliminated_vars.iter().map(|v| v.var_id).collect();
    let expected_first_dim = db.vars.first().map(|v| v.plate_dim);
    let recon_ok = matches!(
        &db.rewrite.reconstruct.kind,
        KernelKind::GaussianConditional {
            eliminated,
            precision: LinOp::Diag { dim, diag },
            linear,
        } if *eliminated == expected_elim
            && Some(*dim) == expected_first_dim
            && *diag == w.reconstruct_expr
            && *linear == w.reconstruct_expr
    );
    if !recon_ok {
        return Err(CertError::InvalidDynamicBlock(
            "DynamicBlockElimination reconstruct kernel diverges from certified witness".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn verify_conjugate_wrapper_matches_cert(
    step_pre: &Density<Constrained>,
    conj: &NonGaussianConjugateElimination,
) -> Result<(), CertError> {
    let CertWitness::NonGaussianConjugate(w) = &conj.certificate.witness else {
        return Err(CertError::InvalidConjugate(
            "NonGaussianConjugateElimination does not carry a NonGaussianConjugateWitness".into(),
        ));
    };
    let Some(name) = lookup_var_name(step_pre, w.eliminated_var) else {
        return Err(CertError::InvalidEliminatedVar(
            w.eliminated_var,
            "missing from step pre-density".into(),
        ));
    };
    let expected_plate_name = match w.plate_dim {
        None => None,
        Some(d) => Some(
            lookup_dim_name(step_pre, d)
                .ok_or_else(|| CertError::InvalidConjugate("plate_dim missing from pre".into()))?
                .to_owned(),
        ),
    };
    let expected_event_name = match w.event_dim {
        None => None,
        Some(d) => Some(
            lookup_dim_name(step_pre, d)
                .ok_or_else(|| CertError::InvalidConjugate("event_dim missing from pre".into()))?
                .to_owned(),
        ),
    };
    if conj.family != w.family
        || conj.eliminated_var != w.eliminated_var
        || conj.eliminated_name != name
        || conj.plate_dim != w.plate_dim
        || conj.plate_dim_name != expected_plate_name
        || conj.event_dim != w.event_dim
        || conj.event_dim_name != expected_event_name
        || conj.prior_factor_id != w.prior_factor_id
        || conj.prior_param1 != w.prior_param1
        || conj.prior_param2 != w.prior_param2
        || conj.marginal_factor_id != w.marginal_factor_id
        || conj.reconstruct_expr != w.reconstruct_expr
        || conj.pruned_det_vars != w.pruned_det_vars
        || conj.obs_factors.len() != w.obs_factors.len()
    {
        return Err(CertError::InvalidConjugate(format!(
            "NonGaussianConjugateElimination `{}` diverges from certified witness",
            conj.eliminated_name
        )));
    }
    for (o, wo) in conj.obs_factors.iter().zip(&w.obs_factors) {
        let Some(obs_var_name) = lookup_var_name(step_pre, wo.obs_var) else {
            return Err(CertError::InvalidObsFactor(
                "obs_var missing from step pre-density".into(),
            ));
        };
        let expected_index_name = match wo.access {
            ConjugateObsAccess::IndexedMap { index_map_var, .. } => Some(
                lookup_var_name(step_pre, index_map_var)
                    .ok_or_else(|| {
                        CertError::InvalidObsFactor("index_map_var missing from pre".into())
                    })?
                    .to_owned(),
            ),
            ConjugateObsAccess::Shared { .. }
            | ConjugateObsAccess::DirectPlate
            | ConjugateObsAccess::UnitDesignCol { .. } => None,
        };
        let expected_design_name = match wo.access {
            ConjugateObsAccess::UnitDesignCol { design_var, .. } => Some(
                lookup_var_name(step_pre, design_var)
                    .ok_or_else(|| {
                        CertError::InvalidObsFactor("design_var missing from pre".into())
                    })?
                    .to_owned(),
            ),
            ConjugateObsAccess::Shared { .. }
            | ConjugateObsAccess::DirectPlate
            | ConjugateObsAccess::IndexedMap { .. } => None,
        };
        if o.factor_id != wo.factor_id
            || o.access != wo.access
            || o.obs_var != wo.obs_var
            || o.obs_var_name != obs_var_name
            || o.aux_expr != wo.aux_expr
            || o.missing_mask != wo.missing_mask
            || o.index_map_name != expected_index_name
            || o.design_var_name != expected_design_name
        {
            return Err(CertError::InvalidConjugate(format!(
                "NonGaussianConjugateElimination obs factor {:?} diverges from certified witness",
                o.factor_id
            )));
        }
    }
    match &conj.rewrite.reconstruct.kind {
        KernelKind::ConjugateConditional {
            eliminated,
            family,
            spec,
        } if *eliminated == w.eliminated_var
            && *family == w.family.posterior_dist()
            && *spec == w.reconstruct_expr => {}
        _ => {
            return Err(CertError::InvalidConjugate(
                "NonGaussianConjugateElimination reconstruct kernel diverges from witness".into(),
            ));
        }
    }
    Ok(())
}

fn verify_non_center_wrapper_matches_post(nc: &NonCenterRewrite) -> Result<(), CertError> {
    let CertWitness::NonCenter(w) = &nc.certificate.witness else {
        return Err(CertError::InvalidNonCenter(format!(
            "NonCenterRewrite `{}` does not carry a NonCenterWitness",
            nc.centered_name
        )));
    };
    if nc.centered_var != w.centered_var
        || nc.non_centered_var != w.non_centered_var
        || nc.plate_dim != w.plate_dim
        || nc.prior_factor_id != w.prior_factor_id
        || nc.std_prior_factor_id != w.std_prior_factor_id
    {
        return Err(CertError::InvalidNonCenter(format!(
            "NonCenterRewrite `{}` metadata diverges from certified NonCenterWitness",
            nc.centered_name
        )));
    }
    let post = &nc.rewrite.post;
    let has_matching_z = post.state_vars.iter().any(|v| {
        v.id == nc.non_centered_var && v.name == nc.non_centered_name && v.ty.dims == [nc.plate_dim]
    });
    if !has_matching_z {
        return Err(CertError::InvalidNonCenter(format!(
            "NonCenterRewrite `{}` does not match certified state var `{}`",
            nc.centered_name, nc.non_centered_name
        )));
    }
    let Some(binding) = post.deterministic_vars.last() else {
        return Err(CertError::InvalidNonCenter(
            "missing certified deterministic binding in NonCenterRewrite.rewrite.post".into(),
        ));
    };
    if binding.id != nc.centered_var
        || binding.name != nc.centered_name
        || binding.ty.dims != [nc.plate_dim]
    {
        return Err(CertError::InvalidNonCenter(format!(
            "NonCenterRewrite `{}` does not match certified deterministic binding `{}`",
            nc.centered_name, binding.name
        )));
    }
    let matches_init = binding.init.is_some_and(|init| {
        matches!(
            post.exprs.get(init).map(|n| &n.kind),
            Some(ExprKind::Map {
                op: MapOp::Add,
                args,
            }) if args.len() == 2
                && args[0] == nc.loc
                && matches!(
                    post.exprs.get(args[1]).map(|n| &n.kind),
                    Some(ExprKind::Map {
                        op: MapOp::Mul,
                        args: mul_args,
                    }) if mul_args.len() == 2
                        && mul_args[0] == nc.scale
                        && matches!(
                            post.exprs.get(mul_args[1]).map(|n| &n.kind),
                            Some(ExprKind::Atom {
                                atom: Atom::Ref(vid),
                                ..
                            }) if *vid == nc.non_centered_var
                        )
                )
        )
    });
    if !matches_init {
        return Err(CertError::InvalidNonCenter(format!(
            "NonCenterRewrite `{}` loc/scale does not match certified deterministic binding init",
            nc.centered_name
        )));
    }
    let recon_ok = binding.init.is_some_and(|init| {
        matches!(
            &nc.rewrite.reconstruct.kind,
            KernelKind::Deterministic { bindings }
                if bindings.as_slice() == [(nc.centered_var, init)]
        )
    });
    if !recon_ok {
        return Err(CertError::InvalidNonCenter(format!(
            "NonCenterRewrite `{}` reconstruct kernel diverges from certified deterministic binding",
            nc.centered_name
        )));
    }
    Ok(())
}

fn verify_circulant_gp_wrapper_matches_cert(
    _pre: &Density<Constrained>,
    cg: &CirculantGpRewrite,
) -> Result<(), CertError> {
    let CertWitness::CirculantGp(w) = &cg.certificate.witness else {
        return Err(CertError::InvalidCirculantGp(format!(
            "CirculantGpRewrite `{}` does not carry a CirculantGpWitness",
            cg.gp_name
        )));
    };
    if cg.gp_var != w.gp_var
        || cg.whitened_var != w.whitened_var
        || cg.latent_dim != w.latent_dim
        || cg.embed_dim != w.embed_dim
        || cg.grid_n1 != w.grid_n1 as usize
        || cg.grid_n2 != w.grid_n2.map(|n| n as usize)
        || cg.embed_m1 != w.embed_m1 as usize
        || cg.embed_m2 != w.embed_m2 as usize
        || cg.kernel != w.kernel
        || cg.prior_factor_id != w.prior_factor_id
        || cg.std_prior_factor_id != w.std_prior_factor_id
    {
        return Err(CertError::InvalidCirculantGp(format!(
            "CirculantGpRewrite `{}` metadata diverges from certified CirculantGpWitness",
            cg.gp_name
        )));
    }
    let post = &cg.rewrite.post;
    let has_w = post.state_vars.iter().any(|v| {
        v.id == cg.whitened_var
            && v.name == cg.whitened_name
            && v.ty.dims.as_slice() == [cg.embed_dim]
    });
    if !has_w {
        return Err(CertError::InvalidCirculantGp(format!(
            "CirculantGpRewrite `{}` missing whitened state var `{}`",
            cg.gp_name, cg.whitened_name
        )));
    }
    let Some(binding) = post.deterministic_vars.iter().find(|v| v.id == cg.gp_var) else {
        return Err(CertError::InvalidCirculantGp(format!(
            "CirculantGpRewrite `{}` missing deterministic binding",
            cg.gp_name
        )));
    };
    let recon_ok = binding.init.is_some_and(|init_e| {
        matches!(
            &cg.rewrite.reconstruct.kind,
            KernelKind::Deterministic { bindings } if bindings.as_slice() == [(cg.gp_var, init_e)]
        )
    });
    if !recon_ok {
        return Err(CertError::InvalidCirculantGp(format!(
            "CirculantGpRewrite `{}` reconstruct kernel diverges from deterministic binding",
            cg.gp_name
        )));
    }
    Ok(())
}

fn count_state_coords_in_density(
    density: &Density<Constrained>,
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> usize {
    let mut total = 0usize;
    for v in &density.state_vars {
        let mut prod = 1usize;
        for &did in &v.ty.dims {
            let len = if let Some(d) = density.dims.iter().find(|dd| dd.id == did) {
                match &d.size {
                    Size::Static(n) => *n,
                    Size::Dynamic(name) => dim_sizes
                        .get(name)
                        .or_else(|| dim_sizes.get(&d.name))
                        .copied()
                        .unwrap_or(1),
                }
            } else {
                resolve_dim_len(model, did, dim_sizes)
            };
            prod *= len;
        }
        total += prod;
    }
    total
}

pub(crate) fn resolve_dim_len(
    model: &Model,
    dim_id: DimId,
    dim_sizes: &BTreeMap<String, usize>,
) -> usize {
    resolve_dim_len_checked(model, dim_id, dim_sizes).unwrap_or(1)
}

pub(crate) fn resolve_dim_len_checked(
    model: &Model,
    dim_id: DimId,
    dim_sizes: &BTreeMap<String, usize>,
) -> Result<usize, String> {
    let d = model
        .dim(dim_id)
        .ok_or_else(|| format!("unknown dimension {dim_id:?}"))?;
    match &d.size {
        Size::Static(n) => {
            if let Some(&provided) = dim_sizes.get(&d.name)
                && provided != *n
            {
                return Err(format!(
                    "static dimension `{}` has fixed size {n}, but bound data supplied {provided}",
                    d.name
                ));
            }
            Ok(*n)
        }
        Size::Dynamic(name) => dim_sizes
            .get(name)
            .copied()
            .ok_or_else(|| format!("missing concrete size for dynamic dimension `{name}`")),
    }
}

fn is_dynamic_dim_name(model: &Model, name: &str) -> bool {
    model.dims.iter().any(|d| match &d.size {
        Size::Dynamic(dyn_name) => dyn_name == name || d.name == name,
        Size::Static(_) => false,
    })
}

fn static_dim_size(model: &Model, name: &str) -> Option<usize> {
    model.dims.iter().find_map(|d| match d.size {
        Size::Static(n) if d.name == name => Some(n),
        _ => None,
    })
}

fn is_const_unit_or_zero(model: &Model, id: ExprId, expected_one: bool) -> bool {
    let Some(node) = model.exprs.get(id) else {
        return false;
    };
    let expected_f = if expected_one { 1.0 } else { 0.0 };
    let expected_i = i64::from(expected_one);
    match &node.kind {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            dims,
        } if dims.is_empty() => (*v - expected_f).abs() == 0.0,
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(v)),
            dims,
        } if dims.is_empty() => *v == expected_i,
        _ => false,
    }
}

fn extract_dim_size_id(model: &Model, id: ExprId) -> Option<DimId> {
    let ExprKind::Reduce {
        op: ReduceOp::Sum,
        arg,
        dims,
    } = &model.exprs.get(id)?.kind
    else {
        return None;
    };
    let [dim_id] = dims.as_slice() else {
        return None;
    };
    let ExprKind::Atom {
        atom: Atom::Fill { value },
        dims: fill_dims,
    } = &model.exprs.get(*arg)?.kind
    else {
        return None;
    };
    let is_one = matches!(value, Literal::Real(v) if (*v - 1.0).abs() == 0.0)
        || matches!(value, Literal::Int(1));
    (is_one && fill_dims.as_slice() == [*dim_id]).then_some(*dim_id)
}

/// Extracts zero-parameter, plate-free `sum(ones(D1)) == sum(ones(D2))` dimension-equality
/// guards attached to `model` (e.g. from unified `data` dimensions in imported Stan models).
#[must_use]
pub fn dim_equality_guards(model: &Model) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for factor in &model.factors {
        if !factor.plates.is_empty() {
            continue;
        }
        let FactorKind::Potential { expr, scope, .. } = &factor.kind else {
            continue;
        };
        if !scope.is_empty() {
            continue;
        }
        let Some(ExprKind::Map {
            op: MapOp::Log,
            args: log_args,
        }) = model.exprs.get(*expr).map(|n| &n.kind)
        else {
            continue;
        };
        let [sel_id] = log_args.as_slice() else {
            continue;
        };
        let Some(ExprKind::Map {
            op: MapOp::Select,
            args: sel_args,
        }) = model.exprs.get(*sel_id).map(|n| &n.kind)
        else {
            continue;
        };
        let [cond_id, one_id, zero_id] = sel_args.as_slice() else {
            continue;
        };
        if !is_const_unit_or_zero(model, *one_id, true)
            || !is_const_unit_or_zero(model, *zero_id, false)
        {
            continue;
        }
        let Some(ExprKind::Map {
            op: MapOp::Eq,
            args: eq_args,
        }) = model.exprs.get(*cond_id).map(|n| &n.kind)
        else {
            continue;
        };
        let [lhs_id, rhs_id] = eq_args.as_slice() else {
            continue;
        };
        let (Some(d1), Some(d2)) = (
            extract_dim_size_id(model, *lhs_id),
            extract_dim_size_id(model, *rhs_id),
        ) else {
            continue;
        };
        if let (Some(dim1), Some(dim2)) = (model.dim(d1), model.dim(d2))
            && dim1.name != dim2.name
        {
            pairs.push((dim1.name.clone(), dim2.name.clone()));
        }
    }
    pairs
}

/// Validates and propagates zero-parameter `sum(ones(D1)) == sum(ones(D2))` dim guards across
/// `dim_sizes` so conflicting unified data dimensions fail immediately at bind time and omitted
/// alias dimensions inherit their canonical peer's size.
///
/// # Errors
/// Returns an error string when two guarded dimensions have conflicting concrete sizes.
pub fn propagate_dim_equality_guards(
    model: &Model,
    dim_sizes: &mut BTreeMap<String, usize>,
) -> Result<(), String> {
    let eq_guards = dim_equality_guards(model);
    if eq_guards.is_empty() {
        return Ok(());
    }
    for _ in 0..=eq_guards.len() {
        let mut changed = false;
        for (d1, d2) in &eq_guards {
            let s1 = dim_sizes
                .get(d1)
                .copied()
                .or_else(|| static_dim_size(model, d1));
            let s2 = dim_sizes
                .get(d2)
                .copied()
                .or_else(|| static_dim_size(model, d2));
            match (s1, s2) {
                (Some(a), Some(b)) if a != b => {
                    return Err(format!(
                        "dimension `{d1}` ({a}) must equal dimension `{d2}` ({b})"
                    ));
                }
                (Some(a), None) if is_dynamic_dim_name(model, d2) => {
                    dim_sizes.insert(d2.clone(), a);
                    changed = true;
                }
                (None, Some(b)) if is_dynamic_dim_name(model, d1) => {
                    dim_sizes.insert(d1.clone(), b);
                    changed = true;
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }
    Ok(())
}

fn apply_pass6_bijectors(
    current: &Density<Constrained>,
    decisions: &mut Vec<Decision>,
) -> Vec<numenomics_model::BijectorTerm> {
    let bs = derive_bijectors(current);
    let summary: Vec<String> = bs
        .iter()
        .map(|b| {
            let name = current
                .state_vars
                .iter()
                .find(|v| v.id == b.var)
                .map_or("?", |v| v.name.as_str());
            let kind = match b.bijector {
                BijectorKind::LowerExp { .. } => "Exp",
                BijectorKind::UpperNegExp { .. } => "NegExp",
                BijectorKind::IntervalLogit { .. } => "Logit",
                BijectorKind::Simplex { .. } => "Simplex",
                BijectorKind::OrderedExp { .. } => "OrderedExp",
                BijectorKind::PositiveOrdered { .. } => "PositiveOrdered",
                BijectorKind::ZeroSum { .. } => "ZeroSum",
                BijectorKind::CholCorr { .. } => "CholCorr",
                BijectorKind::SpdChol { .. } => "SpdChol",
                BijectorKind::Spd { .. } => "Spd",
                BijectorKind::UnitVector { .. } => "UnitVector",
                BijectorKind::Identity => "Id",
            };
            format!("{name}: {kind}")
        })
        .collect();
    if !bs.is_empty() {
        decisions.push(Decision {
            pass: 6,
            rule: RuleId::new("bijectors"),
            status: DecisionStatus::Fired,
            reason: summary.join(", "),
            spans: bs.iter().map(|b| b.span).collect(),
            predicted_cost: Some(0.0),
        });
    }
    for v in &current.state_vars {
        if !matches!(v.ty.support, Support::Real | Support::Finite(_))
            && !bs.iter().any(|b| b.var == v.id)
        {
            decisions.push(Decision {
                pass: 6,
                rule: RuleId::new("bijectors"),
                status: DecisionStatus::Skipped,
                reason: format!("{}: unsupported bijector for {:?}", v.name, v.ty.support),
                spans: vec![v.span],
                predicted_cost: None,
            });
        }
    }
    bs
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_syntax::{ModuleRegistry, compile_source};

    #[test]
    fn certified_compile_refuses_unproved_rewrites() {
        let model = compile_source(
            r"
model schools[School](y: real[School]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
        observe y[g] ~ normal(alpha[g], 1)
    }
}
",
            &ModuleRegistry::new(),
            None,
        )
        .expect("compile");
        let certified = CompileOptions::default();
        assert!(certified.certified);
        let relaxed = CompileOptions {
            certified: false,
            ..certified
        };
        let plan = compile_plan(&model, certified).expect("proved rewrites compile");
        let elim = &plan.eliminations[0];
        certified
            .admit(&elim.rewrite, &elim.certificate)
            .expect("proved");

        let unproved = [
            Evidence::Tested {
                suite: "diff".to_owned(),
            },
            Evidence::Assumed {
                by: "import".to_owned(),
            },
            // `Proved`, but by a certificate other than the replayed one.
            Evidence::Proved {
                theorem: elim.certificate.theorem.clone(),
                witness_hash: ContentHash::default(),
            },
        ];
        for evidence in unproved {
            let mut rewrite = elim.rewrite.clone();
            rewrite.evidence = evidence;
            assert!(matches!(
                certified.admit(&rewrite, &elim.certificate),
                Err(PassError::Cert(CertError::UnprovedRewrite { .. }))
            ));
            relaxed
                .admit(&rewrite, &elim.certificate)
                .expect("allowed without --certified");
        }
    }

    #[test]
    fn verify_plan_certificates_rejects_forged_identity_reconstruct_on_thin_qr_and_non_center() {
        let reg = ModuleRegistry::new();

        // 1. ThinQrRewrite with forged `KernelKind::Identity` reconstruct kernel -> REJECTED.
        let qr_src = r"
model qr_tamper[N, P](X: real[N, P], y: real[N]) {
    beta: real[P] ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    eta = X @ beta
    plate i in N {
        observe y[i] ~ normal(eta[i], sigma)
    }
}
";
        let qr_model = compile_source(qr_src, &reg, Some("qr_tamper")).expect("compile qr");
        // Strongly correlated 2-column design matrix to trigger Thin-QR.
        let x_data = vec![
            1.0, 1.01, 2.0, 2.02, 3.0, 2.98, 4.0, 4.01, 5.0, 4.99, 6.0, 6.02,
        ];
        let qr_bound = BoundData::new()
            .with_dim("N", 6)
            .with_dim("P", 2)
            .with_reals("X", x_data)
            .with_reals("y", vec![1.0, 2.1, 2.9, 4.2, 5.0, 6.1]);
        let mut qr_plan =
            compile_plan_for_data(&qr_model, CompileOptions::default(), Some(&qr_bound))
                .expect("compile qr plan");
        assert!(
            !qr_plan.thin_qr_rewrites.is_empty(),
            "expected Thin-QR to fire on correlated X"
        );
        qr_plan
            .replay_certificates()
            .expect("untampered Thin-QR plan passes");
        qr_plan.thin_qr_rewrites[0].rewrite.reconstruct.kind = KernelKind::Identity;
        assert!(
            qr_plan.replay_certificates().is_err(),
            "verify_thin_qr_wrapper_matches_cert MUST reject forged KernelKind::Identity"
        );

        // 2. NonCenterRewrite with forged `KernelKind::Identity` reconstruct kernel -> REJECTED.
        let nc_src = r"
model nc_tamper[G, N](g: index[G][N], y: int[N]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    alpha: real[G] ~ normal(mu, tau)
    plate i in N {
        observe y[i] ~ poisson_log(alpha[g[i]])
    }
}
";
        let nc_model = compile_source(nc_src, &reg, Some("nc_tamper")).expect("compile nc");
        let mut nc_plan =
            compile_plan(&nc_model, CompileOptions::default()).expect("compile nc plan");
        assert!(
            !nc_plan.non_centerings.is_empty(),
            "expected NonCenter to fire on hierarchical Poisson model"
        );
        nc_plan
            .replay_certificates()
            .expect("untampered NonCenter plan passes");
        nc_plan.non_centerings[0].rewrite.reconstruct.kind = KernelKind::Identity;
        assert!(
            nc_plan.replay_certificates().is_err(),
            "verify_non_center_wrapper_matches_post MUST reject forged KernelKind::Identity"
        );
    }
}
