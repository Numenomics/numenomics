//! Fixed pass stack (Passes 0..6) for `ModelGraph` v2 (RFC-000).
//!
//! Untrusted optimization passes emit minimal structural certificates replayed
//! by `numenomics-cert::verify_certificate` before any rewrite is marked `Proved`.

#![forbid(unsafe_code)]

pub mod cache;
pub mod conjugate;
pub mod dense_gp;
pub mod dynamic_block;
pub mod fp_stabilize;
pub mod hmm_marginal;
pub mod logquad;
pub mod logquad_multi_obs;
pub mod logquad_mv;
pub mod logquad_nc;
mod lower_density;
pub mod non_center;
pub mod plan;
pub mod provenance;
pub mod runtime;

pub use cache::{COMPILER_ABI_VERSION, DEFAULT_PLAN_CACHE_CAP, PlanCache};
pub use conjugate::{
    ConjugateFamily, ConjugateObsAccess, ConjugateObsFactor, ConjugateObsWitness,
    ConjugateProofScope, NonGaussianConjugateElimination, NonGaussianConjugateWitness,
    RULE_CONJUGATE_BETA_BINOMIAL, RULE_CONJUGATE_DIRICHLET_MULTINOMIAL,
    RULE_CONJUGATE_GAMMA_POISSON, THEOREM_CONJUGATE_BETA_BINOMIAL,
    THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED, THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL,
    THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL_IDENTITY, THEOREM_CONJUGATE_GAMMA_POISSON,
    THEOREM_CONJUGATE_GAMMA_POISSON_PLATED, eliminate_non_gaussian_conjugate,
};
pub use dense_gp::{
    DenseGpAnalysis, DenseGpCertDecline, DenseGpCertDeclineReason, DenseGpDecline,
    DenseGpDeclineReason, DenseGpElimination, DenseGpKernelSummary, DenseGpMatch, DenseGpObsIndex,
    DenseGpObsKind, DenseGpObsSite, DenseGpPriorForm, RULE_DENSE_GP_MARGINAL, analyze_dense_gp,
    dense_gp_decline_decisions, eliminate_dense_gp,
};
pub use dynamic_block::{
    DynamicBlockElimObs, DynamicBlockElimTerm, DynamicBlockElimVar, DynamicBlockElimination,
    RULE_DYNAMIC_BLOCK_MARGINAL, eliminate_dynamic_block,
};
pub use fp_stabilize::{FpStabilizeRewrite, stabilize_fp_expressions};
pub use hmm_marginal::{HmmEmissionArgSpec, HmmMarginalElimination, eliminate_hmm_marginal};
pub use logquad::{BlockDiagElimination, derive_bijectors, eliminate_block_diag_logquad};
pub use logquad_multi_obs::{
    MultiObsBlockDiagElimination, MultiObsFactor, eliminate_multi_obs_block_diag_logquad,
};
pub use logquad_mv::{BlockDiagMvElimination, eliminate_block_diag_mv};
pub use logquad_nc::{
    BlockDiagNcMvElimination, NonCenteredMvTerm, eliminate_non_centered_block_diag_logquad,
    eliminate_non_centered_block_diag_mv,
};
pub use non_center::{NonCenterRewrite, non_center_one, non_center_one_with_reserved};
pub use numenomics_cert::{
    CertError, CertWitness, DenseGpWitness, DynamicBlockLinearTermWitness, DynamicBlockMarkovPrior,
    DynamicBlockObsWitness, DynamicBlockTermAccess, DynamicBlockVarWitness, DynamicBlockWitness,
    FpRewriteRule, FpRewriteSite, FpStabilizeWitness, HmmEmissionArg, HmmMarginalWitness,
    KERNEL_CONJUGATE_BETA_BINOMIAL_MARGINAL, KERNEL_CONJUGATE_BETA_BINOMIAL_RECONSTRUCT,
    KERNEL_CONJUGATE_DIRICHLET_MULTINOMIAL_MARGINAL,
    KERNEL_CONJUGATE_DIRICHLET_MULTINOMIAL_RECONSTRUCT, KERNEL_CONJUGATE_GAMMA_POISSON_MARGINAL,
    KERNEL_CONJUGATE_GAMMA_POISSON_RECONSTRUCT, KERNEL_DENSE_GP_MARGINAL, KERNEL_DENSE_GP_MATHERON,
    KERNEL_DYNAMIC_BLOCK_MARGINAL, KERNEL_DYNAMIC_BLOCK_RECONSTRUCT,
    KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR, KERNEL_LOGQUAD_MULTI_OBS_COND_PREC,
    KERNEL_LOGQUAD_MULTI_OBS_MARGINAL, LogQuadBlockDiagMvWitness, LogQuadBlockDiagWitness,
    LogQuadMultiObsBlockDiagWitness, LogQuadNonCenteredBlockDiagMvWitness,
    LogQuadNonCenteredBlockDiagWitness, MultiObsFactorWitness, NonCenterWitness,
    NonCenteredMvTermWitness, ObsIndexSpec, RULE_FP_STABILIZE, RULE_HMM_MARGINAL,
    RULE_LOGQUAD_BLOCK_DIAG, RULE_LOGQUAD_BLOCK_DIAG_MV, RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
    RULE_LOGQUAD_NC_BLOCK_DIAG, RULE_LOGQUAD_NC_BLOCK_DIAG_MV, RULE_NON_CENTER, RewriteCertificate,
    THEOREM_DENSE_GP_MARGINAL, THEOREM_DYNAMIC_BLOCK_MARGINAL, THEOREM_FP_STABILIZE,
    THEOREM_HMM_MARGINAL, THEOREM_LOGQUAD_BLOCK_DIAG, THEOREM_LOGQUAD_BLOCK_DIAG_MV,
    THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG, THEOREM_LOGQUAD_NC_BLOCK_DIAG,
    THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV, THEOREM_NON_CENTER, dense_gp_positivity_obligation,
    emit_dense_gp_positivity_cert, verify_certificate,
};
pub use numenomics_ir::ModelGraph;
pub use plan::{
    AblatablePass, AblatedPasses, CompileOptions, CompiledPlan, CoordinateSpace, PassError,
    PlanCertificateStep, compile_black_box, compile_plan,
};
pub use provenance::{audit_normalization_provenance, audit_normalization_provenance_with_data};
pub use runtime::{
    BoundData, FlatReconstructPlan, FlatUncSource, HmmDeletionEvaluator, PASS5_AUX_FACT_PREFIX,
    Pass4CollapsedCore1D, Pass4CollapsedGroup, Pass4CollapsedMu, Pass4ScalePrior1D,
    ReconstructScratch, ReducedEvaluator, ReducedPosterior, ReducedScratch,
    hmm_pointwise_deletion_log_lik, hmm_pointwise_deletion_log_lik_for_elimination,
    hmm_pointwise_deletion_log_lik_from_emissions, pass5_auxiliary_names, reconstruction_seed,
};
