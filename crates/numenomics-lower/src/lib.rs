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
pub mod tabular;
mod target;
pub mod workflow;

pub use audit::{
    AUDIT_REL_TOL, AUDIT_TOL, AuditReport, GRAD_AUDIT_REL_TOL, GRAD_AUDIT_TOL, VerifiedCertificate,
    audit_plan, count_reduced_coords, count_state_coords, interior_point, max_discrepancy,
    normalize_explain_dim_header, replay_plan_certificates, try_count_plan_state_coords,
    try_count_reduced_coords, try_count_state_coords, try_resolve_dim_len,
    try_resolve_plan_dim_len, with_charts,
};

pub use cascade::{
    EngineMeta, OptimizeResult, ParamSummary, PosteriorEvalAdapter, PosteriorOracle,
    PplLaplaceOptions, PplOptimizeOptions, PplPathfinderOptions, RNG_ABI_VERSION,
    SAMPLER_ABI_VERSION, SampleConfig, SampleOptions, SampleOutput, laplace_posterior,
    optimize_posterior, pathfinder_posterior, sample_posterior, sample_posterior_with_mode,
    sample_posterior_with_options, sample_reduced_posterior, sample_reduced_posterior_with_options,
};
pub use effects::{
    Condition, PointwiseLogLik, PointwiseLogLikResult, PriorPredictive, PriorPredictiveSample,
    any_reachable,
};
pub use emit::attach_emits;
pub use fit::{
    FitParamSummary, NUMFIT_SCHEMA_VERSION, NumFit, PredictData, PredictKind, PredictObsSummary,
    PredictObservableDraws, PredictResult, is_public_fit_quantity, parse_bound_data_str,
    parse_bound_data_value, posterior_epred, posterior_linpred, posterior_predict,
    predict_by_observable, predict_out_of_sample, predict_with_kind,
};
pub use loo::{
    DEFAULT_POWER_SCALE_ALPHA, LooCompareRow, LooResult, PowerScaleParam, PowerScaleResult,
    compute_loo, loo_compare, parse_loo_result_value, parse_named_loos_str, parse_named_loos_value,
    power_scale_sensitivity, stacking_weights,
};
pub use numenomics_cascade::{
    BasinExplorationSchedule, CascadeConfig, ESS_ASIS_SHARPNESS_THRESHOLD,
    ESS_ASIS_SHARPNESS_THRESHOLD_X1000, InferenceMode, LaplaceConfig, OptimizeConfig,
    OutputContract, PathfinderModeConfig, StaticWhiteboxTransport, TargetEssConfig,
    TargetEssExtensionMode, TargetEssGateInput, TargetEssReceipt, TargetEssReceiptTag,
    TargetEssTopology, TargetEssTopologyPreference, check_ess_asis_sharpness_gate_x1000,
    check_target_ess_gate, classify_target_ess_receipt_tag, compute_pilot_sized_horizon,
    ess_asis_sharpness_gate_admits,
};
pub use sbc::{
    BayesFactorSbcConfig, BayesFactorSbcReport, BayesFactorSimDraw, JOINT_LOG_LIK_NAME,
    PosteriorSbcConfig, ReliabilityBin, SBC_ABI_VERSION, SbcConfig, SbcMode, SbcQuantityResult,
    SbcReport, SeqSbcPolicy, evaluate_bayes_factor_calibration, evaluate_sbc_ranks,
    run_bayes_factor_sbc, run_bayes_factor_sbc_models, run_bayes_factor_sbc_with_models,
    run_posterior_sbc, run_sbc,
};
pub use tabular::{
    TABULAR_WIRE_KEY, TabularColumn, TabularColumnData, TabularFormat, TabularImportResult,
    TabularPredictResult, TabularTable, bind_tabular_payload_json,
    bind_tabular_predict_payload_json, bind_tabular_to_model, bind_tabular_to_predict_data,
    parse_column_map, parse_delimited_table, parse_known_encodings, parse_tabular_for_model_json,
};
