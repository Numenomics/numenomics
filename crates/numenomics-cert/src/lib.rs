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
    CertWitness, DenseGpWitness, DynamicBlockLinearTermWitness, DynamicBlockMarkovPrior,
    DynamicBlockObsWitness, DynamicBlockTermAccess, DynamicBlockVarWitness, DynamicBlockWitness,
    FpRewriteSite, FpStabilizeWitness, HmmEmissionArg, HmmMarginalWitness,
    KERNEL_DENSE_GP_MARGINAL, KERNEL_DENSE_GP_MATHERON, KERNEL_DYNAMIC_BLOCK_MARGINAL,
    KERNEL_DYNAMIC_BLOCK_RECONSTRUCT, KERNEL_LOGQUAD_COND_LINEAR, KERNEL_LOGQUAD_COND_PREC,
    KERNEL_LOGQUAD_MULTI_OBS_COND_LINEAR, KERNEL_LOGQUAD_MULTI_OBS_COND_PREC,
    KERNEL_LOGQUAD_MULTI_OBS_MARGINAL, KERNEL_LOGQUAD_MV_COND_LINEAR, KERNEL_LOGQUAD_MV_COND_PREC,
    KERNEL_LOGQUAD_NC_COND_LINEAR, KERNEL_LOGQUAD_NC_COND_PREC, KERNEL_LOGQUAD_NC_MV_COND_LINEAR,
    KERNEL_LOGQUAD_NC_MV_COND_PREC, LogQuadBlockDiagMvWitness, LogQuadBlockDiagWitness,
    LogQuadMultiObsBlockDiagWitness, LogQuadNonCenteredBlockDiagMvWitness,
    LogQuadNonCenteredBlockDiagWitness, MultiObsFactorWitness, NonCenterWitness,
    NonCenteredMvTermWitness, ObsIndexSpec, RULE_DENSE_GP_MARGINAL, RULE_DYNAMIC_BLOCK_MARGINAL,
    RULE_FP_STABILIZE, RULE_HMM_MARGINAL, RULE_LOGQUAD_BLOCK_DIAG, RULE_LOGQUAD_BLOCK_DIAG_MV,
    RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG, RULE_LOGQUAD_NC_BLOCK_DIAG, RULE_LOGQUAD_NC_BLOCK_DIAG_MV,
    RULE_NON_CENTER, RULE_TRANSPORT_GUARDED_BYM2, RULE_TRANSPORT_SPARSE_GAUSSIAN,
    RewriteCertificate, THEOREM_DENSE_GP_MARGINAL, THEOREM_DYNAMIC_BLOCK_GROUPED_PRECISION,
    THEOREM_DYNAMIC_BLOCK_MARGINAL, THEOREM_DYNAMIC_BLOCK_SCALED_PRECISION, THEOREM_FP_STABILIZE,
    THEOREM_GUARDED_ROOT_RANK_ONE_INV, THEOREM_GUARDED_ROOT_SOFT_SUM,
    THEOREM_GUARDED_TRANSPORT_FORWARD, THEOREM_GUARDED_TRANSPORT_JOINT, THEOREM_HMM_MARGINAL,
    THEOREM_LOGQUAD_BLOCK_DIAG, THEOREM_LOGQUAD_BLOCK_DIAG_MV,
    THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG, THEOREM_LOGQUAD_NC_BLOCK_DIAG,
    THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV, THEOREM_NON_CENTER, THEOREM_PRIOR_WARP_BETA_HALF,
    THEOREM_SV_PRECISION_POS_DEF, THEOREM_TRANSPORT_SPARSE_GAUSSIAN,
};
pub use checker::{CertError, ObsScaleSpec, classify_obs_scale, verify_certificate};
pub use diffref::{
    CertCheckBatch, CertCheckCase, CertDistFamily, CertFactor, CertModifier, CertSupportKind,
    ConjugateCollapseInput, ConjugateCollapseVerdict, ConjugatePair,
    ESS_ASIS_SHARPNESS_THRESHOLD_X1000, EXACT_NORM_CERT_V1_SCHEMA, EssAsisGateInput, GpKernelKind,
    HelmertCollapseInput, HelmertCollapseVerdict, KroneckerGpInput, OmelyanMn2GateInput,
    PartialCenteringInput, RedrawFamily, SAMPLER_GATES_DIFF_V1_SCHEMA, STRUCTURAL_DIFF_V1_SCHEMA,
    SamplerGateDiffBatch, SamplerGateDiffCase, SelectedKernel, StructuralDiffBatch,
    StructuralDiffCase, ThinQrInput, WALNUTS_DIFF_V1_SCHEMA, WalnutsDiffBatch, WalnutsDiffCase,
    WalnutsStepVerdict, check_conjugate_collapse, check_helmert_collapse, check_kronecker_gp,
    check_omelyan_mn2_gate, check_partial_centering, check_thin_qr, select_ess_asis_or_walnuts,
    walnuts_deterministic_step, walnuts_energy_guard_int,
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
