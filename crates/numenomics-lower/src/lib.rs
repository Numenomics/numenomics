//! Tier 2 fused L1-tiled CPU megakernel lowering, compact `vec4<u32>` GPU-ready
//! bytecode, Blood-style evidence-passing PPL effect handlers, and the Cascade /
//! NUTS sampling bridge for `ModelGraph` v2.

#![forbid(unsafe_code)]

pub mod arena;
pub mod bytecode;
pub mod cascade;
pub mod effects;
pub mod fit;
pub mod loo;
pub mod sbc;

pub use arena::BumpArena;
pub use bytecode::{
    BytecodeProgram, BytecodeScratch, DEFAULT_TILE, FusedGlmmEvaluator, FusedGlmmPosterior,
    GlmmData, GlmmFusedPlan, GlmmLikelihood, GlmmSpec, INSTR_WORDS, bernoulli_logit_val_sig,
    compile_glmm_bytecode, gaussian_val_deriv,
};
pub use cascade::{
    ParamSummary, PosteriorEvalAdapter, PosteriorOracle, SampleConfig, SampleOutput,
    sample_posterior,
};
pub use effects::{
    Condition, PointwiseLogLik, PointwiseLogLikResult, PriorPredictive, PriorPredictiveSample,
};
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
    JOINT_LOG_LIK_NAME, PosteriorSbcConfig, SbcConfig, SbcMode, SbcQuantityResult, SbcReport,
    evaluate_sbc_ranks, run_posterior_sbc, run_sbc,
};
