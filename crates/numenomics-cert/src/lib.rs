//! Minimal trusted certificate format and replay verifier for `ModelGraph` v2.
//!
//! Designed under the RFC-000 Gate 2 Stop Condition: this crate is the small
//! trusted verification kernel replayed on every compile, strictly smaller and
//! simpler than the untrusted optimizer passes that emit its certificates.

#![forbid(unsafe_code)]

pub mod cert;
pub mod checker;
pub mod diffref;
pub mod fp;
pub mod plan_v3;
pub mod receipt;
pub mod sparse_gaussian;
pub mod tono;

pub use cert::{
    CertWitness, CirculantGpWitness, ConjugateFamily, ConjugateObsAccess, ConjugateObsWitness,
    ConjugateProofScope, DenseGpWitness, DynamicBlockLinearTermWitness, DynamicBlockMarkovPrior,
    DynamicBlockObsWitness, DynamicBlockTermAccess, DynamicBlockVarWitness, DynamicBlockWitness,
    FpRewriteSite, FpStabilizeWitness, HelmertCollapseWitness, HelmertZeroMeanWitness,
    HmmEmissionArg, HmmMarginalWitness, KERNEL_CIRCULANT_GP_WHITEN,
    KERNEL_CONJUGATE_BETA_BINOMIAL_MARGINAL, KERNEL_CONJUGATE_BETA_BINOMIAL_RECONSTRUCT,
    KERNEL_CONJUGATE_DIRICHLET_MULTINOMIAL_MARGINAL,
    KERNEL_CONJUGATE_DIRICHLET_MULTINOMIAL_RECONSTRUCT, KERNEL_CONJUGATE_GAMMA_POISSON_MARGINAL,
    KERNEL_CONJUGATE_GAMMA_POISSON_RECONSTRUCT, KERNEL_DENSE_GP_MARGINAL, KERNEL_DENSE_GP_MATHERON,
    KERNEL_DYNAMIC_BLOCK_MARGINAL, KERNEL_DYNAMIC_BLOCK_RECONSTRUCT, KERNEL_KRONECKER_GP_MARGINAL,
    KERNEL_KRONECKER_GP_RECONSTRUCT, KERNEL_LOGQUAD_COND_LINEAR, KERNEL_LOGQUAD_COND_PREC,
    KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR, KERNEL_LOGQUAD_MULTI_OBS_COND_PREC,
    KERNEL_LOGQUAD_MULTI_OBS_MARGINAL, KERNEL_LOGQUAD_MV_COND_LINEAR, KERNEL_LOGQUAD_MV_COND_PREC,
    KERNEL_LOGQUAD_NC_2D_COND_LINEAR, KERNEL_LOGQUAD_NC_2D_COND_PREC,
    KERNEL_LOGQUAD_NC_2D_MARGINAL, KERNEL_LOGQUAD_NC_COND_LINEAR, KERNEL_LOGQUAD_NC_COND_PREC,
    KERNEL_LOGQUAD_NC_MV_COND_LINEAR, KERNEL_LOGQUAD_NC_MV_COND_PREC, KroneckerGpWitness,
    LogQuadBlockDiagMvWitness, LogQuadBlockDiagWitness, LogQuadMultiObsBlockDiagWitness,
    LogQuadNonCentered2dBlockDiagWitness, LogQuadNonCenteredBlockDiagMvWitness,
    LogQuadNonCenteredBlockDiagWitness, MultiObsFactorWitness, NonCenterWitness,
    NonCentered2dCoupling, NonCentered2dTermWitness, NonCenteredMvTermWitness,
    NonGaussianConjugateWitness, ObsIndexSpec, PartialCenterWitness, RULE_CIRCULANT_GP_WHITEN,
    RULE_CONJUGATE_BETA_BINOMIAL, RULE_CONJUGATE_DIRICHLET_MULTINOMIAL,
    RULE_CONJUGATE_GAMMA_POISSON, RULE_DENSE_GP_MARGINAL, RULE_DYNAMIC_BLOCK_MARGINAL,
    RULE_FP_STABILIZE, RULE_HELMERT_COLLAPSE, RULE_HELMERT_ZERO_MEAN, RULE_HMM_MARGINAL,
    RULE_KRONECKER_GP_MARGINAL, RULE_LOGQUAD_BLOCK_DIAG, RULE_LOGQUAD_BLOCK_DIAG_MV,
    RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG, RULE_LOGQUAD_NC_2D_BLOCK_DIAG, RULE_LOGQUAD_NC_BLOCK_DIAG,
    RULE_LOGQUAD_NC_BLOCK_DIAG_MV, RULE_NON_CENTER, RULE_PARTIAL_CENTER, RULE_THIN_QR,
    RULE_TRANSPORT_GUARDED_BYM2, RULE_TRANSPORT_SPARSE_GAUSSIAN, RewriteCertificate,
    THEOREM_CIRCULANT_GP_WHITEN, THEOREM_CONJUGATE_BETA_BINOMIAL,
    THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED, THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL,
    THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL_IDENTITY, THEOREM_CONJUGATE_GAMMA_POISSON,
    THEOREM_CONJUGATE_GAMMA_POISSON_PLATED, THEOREM_DENSE_GP_MARGINAL,
    THEOREM_DYNAMIC_BLOCK_GROUPED_PRECISION, THEOREM_DYNAMIC_BLOCK_MARGINAL,
    THEOREM_DYNAMIC_BLOCK_SCALED_PRECISION, THEOREM_FP_STABILIZE,
    THEOREM_GUARDED_ROOT_RANK_ONE_INV, THEOREM_GUARDED_ROOT_SOFT_SUM,
    THEOREM_GUARDED_TRANSPORT_FORWARD, THEOREM_GUARDED_TRANSPORT_JOINT, THEOREM_HELMERT_COLLAPSE,
    THEOREM_HELMERT_ZERO_MEAN, THEOREM_HMM_MARGINAL, THEOREM_KRONECKER_GP_MARGINAL,
    THEOREM_LOGQUAD_BLOCK_DIAG, THEOREM_LOGQUAD_BLOCK_DIAG_MV,
    THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG, THEOREM_LOGQUAD_NC_2D_BLOCK_DIAG,
    THEOREM_LOGQUAD_NC_BLOCK_DIAG, THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV, THEOREM_NON_CENTER,
    THEOREM_PARTIAL_CENTER, THEOREM_PRIOR_WARP_BETA_HALF, THEOREM_SV_PRECISION_POS_DEF,
    THEOREM_THIN_QR, THEOREM_TRANSPORT_SPARSE_GAUSSIAN, ThinQrWitness,
};
pub use checker::{
    CertError, ObsScaleSpec, classify_obs_scale, is_circulant_nonneg_data_expr,
    is_circulant_positive_data_expr, is_circulant_positive_expr, is_strictly_data_mask_opt,
    verify_certificate,
};
pub use diffref::{
    CertCheckBatch, CertCheckCase, CertDistFamily, CertFactor, CertModifier, CertSupportKind,
    ConjugateCollapseInput, ConjugateCollapseVerdict, ConjugatePair,
    ESS_ASIS_SHARPNESS_THRESHOLD_X1000, EXACT_NORM_CERT_V1_SCHEMA, EssAsisGateInput, GpKernelKind,
    HelmertCollapseInput, HelmertCollapseVerdict, KroneckerGpInput, PartialCenteringInput,
    RedrawFamily, SAMPLER_GATES_DIFF_V1_SCHEMA, STRUCTURAL_DIFF_V1_SCHEMA, SamplerGateDiffBatch,
    SamplerGateDiffCase, SelectedKernel, StructuralDiffBatch, StructuralDiffCase,
    TargetEssExtensionMode, TargetEssGateInput, TargetEssReceiptTag, TargetEssTopology,
    ThinQrInput, WALNUTS_DIFF_V1_SCHEMA, WalnutsDiffBatch, WalnutsDiffCase, WalnutsStepVerdict,
    check_target_ess_gate, classify_target_ess_receipt_tag, spec_conformance,
};
pub use fp::FpRewriteRule;
pub use plan_v3::{
    CONTRACT_PROGRAM_V3_SCHEMA, ContractProgram, ContractStmt, DeclarativeInferencePlan,
    INFERENCE_PLAN_V3_SCHEMA, PINNED_PUDDING_COMMIT, PlanBasinMode, PlanElimPass, PlanFitScheme,
    PlanNode, PlanNormTag, PlanRewriteWitness, PlanSamplerKernel, PlanScheduleMetadata,
    PlanVarSupport, RewritePlanPair, TransportFamily,
};
pub use receipt::{
    AssumedEntry, AssumptionLedger, LEDGER_SCHEMA_VERSION, LedgerEntry, LedgerStatus,
    ProvenRewriteEntry, RECEIPT_SCHEMA_VERSION, UnverifiedEntry, VerificationReceipt,
};
pub use sparse_gaussian::{
    ArrowheadPartitionSpec, DynamicBlockAuditPoint, GuardedBym2AuditPoint, SparseGaussianCertError,
    SparseGaussianTransportAuditPoint, SparseGaussianTransportCert, SvPrecisionAuditParams,
    audit_dynamic_block_point, audit_guarded_bym2_transport_point,
    audit_sparse_gaussian_transport_point, verify_sparse_gaussian_transport_cert,
};
pub use tono::{
    MAX_TONO_OPS, MAX_TONO_WORDS, OP_ASSERT_GOAL, OP_ASSUME, OP_FARKAS_COMBINE, OP_NONNEG_DIV_SQ,
    OP_POS_INV_SQ, TONO_MAGIC, TONO_VERSION, TonoAtomKind, TonoError, TonoLinearFact,
    TonoObligationSpec, block_diag_precision_obligation, dense_gp_positivity_obligation,
    emit_block_diag_precision_cert, emit_dense_gp_positivity_cert, replay_tono_cert,
};
