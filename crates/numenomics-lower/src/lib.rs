//! Sampling and analysis layer of the Numenomics PPL: the Cascade / NUTS sampling bridge,
//! evidence-passing PPL effect handlers, persisted fits and prediction, PSIS-LOO and power-scaling
//! diagnostics, and simulation-based calibration.

#![forbid(unsafe_code)]

pub mod audit;
pub mod cascade;
mod dist_sample;
pub mod effects;
pub mod emit;
pub mod fit;
pub mod loo;
mod replicate;
pub mod sbc;
mod target;

pub use audit::{
    AUDIT_REL_TOL, AUDIT_TOL, AuditReport, VerifiedCertificate, audit_plan, max_discrepancy,
    replay_plan_certificates,
};

pub use cascade::{
    ParamSummary, PosteriorEvalAdapter, PosteriorOracle, RNG_ABI_VERSION, SAMPLER_ABI_VERSION,
    SampleConfig, SampleOutput, sample_posterior,
};
pub use effects::{
    Condition, PointwiseLogLik, PointwiseLogLikResult, PriorPredictive, PriorPredictiveSample,
    any_reachable,
};
pub use emit::attach_emits;
pub use fit::{
    FitParamSummary, NUMFIT_SCHEMA_VERSION, NumFit, PredictData, PredictKind, PredictObsSummary,
    PredictResult, posterior_epred, posterior_linpred, posterior_predict, predict_out_of_sample,
    predict_with_kind,
};
pub use loo::{
    DEFAULT_POWER_SCALE_ALPHA, LooCompareRow, LooResult, PowerScaleParam, PowerScaleResult,
    compute_loo, loo_compare, power_scale_sensitivity, stacking_weights,
};
pub use sbc::{
    JOINT_LOG_LIK_NAME, PosteriorSbcConfig, SBC_ABI_VERSION, SbcConfig, SbcMode, SbcQuantityResult,
    SbcReport, evaluate_sbc_ranks, run_posterior_sbc, run_sbc,
};
