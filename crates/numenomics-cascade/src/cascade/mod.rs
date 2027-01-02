//! Machine-checked composable sampling mechanisms (`pudding/lean/src/Cascade`):
//!
//! * [`discover`] — **M1b** rotation-equivariant staged discovery of the driver subspace of a
//!   conditionally independent hierarchy, returning a fitted [`cgtt::MultiDriverCgtt`].
//! * [`cgtt`] — **M1a** multi-driver two-branch CGTT bijection (`Transforms/MultiDriverCgtt.lean`).
//! * [`harmonic_window`] — **M2** frozen DPLR split-harmonic flow and the antithetic
//!   random-origin windowed sampler `ROW-MHMC` (`Kernels/SplitHarmonicWindow.lean`).
//! * [`multichart_tail`] — **M3** `C^2` radial tail map and the multi-chart latent residual
//!   bridge with DEO tempering (`Bridges/MultiChartTailBridge.lean`).
//!
//! The pieces compose: a discovered CGTT pulls the target back to a near-isotropic latent
//! ([`cgtt::CgttTarget`]), on which `ROW-MHMC` or the residual bridge runs.

pub mod cgtt;
pub mod discover;
pub mod engine;
pub mod fast_modes;
pub mod harmonic_window;
pub mod heavy_tail_probe;
pub mod multichart_tail;
pub mod plan;
pub mod stereographic_mams;

pub use cgtt::{CgttChild, CgttTarget, MultiDriverCgtt};
pub use discover::{
    DiscoveryConfig, DiscoveryReport, discover_conditional_subspace,
    discover_conditional_subspace_with_cancel,
};
pub use engine::{
    CascadeConfig, CascadeDiagnostics, CascadeKernel, CascadeOutput, OutputContract, run_cascade,
    run_cascade_with_model,
};
pub use fast_modes::{
    InferenceMode, LaplaceConfig, LaplaceTargetOutput, OptimizeConfig, OptimizeTargetOutput,
    PathfinderModeConfig, PathfinderModeOutput, run_laplace, run_optimize, run_pathfinder,
};
pub use harmonic_window::{
    AntitheticWindowKernel, FrozenDplrHarmonic, RowIntegrator, RowMhmcConfig, RowMhmcSampler,
    RowState, RowTransition, WindowOrigin,
};
pub use heavy_tail_probe::{HeavyTailProbeResult, probe_affine_radial_score};
pub use multichart_tail::{
    BridgeBuildConfig, BridgeChart, BridgeRun, BridgeRunConfig, BridgeState, ChartScale,
    DEFAULT_SKEW_FIT_EPS, DEFAULT_SKEW_TILT_DELTA, DEFAULT_SKEW_TILT_GAMMA, MAX_SKEW_FIT_DIM,
    MIN_SKEW_FROB_NORM, MultiChartResidualBridge, RadialF2, RadialProfile, SkewCubicTilt,
    StudentTComponent, StudentTMixture, d_log_skew_tilt_dg, fit_skew_cubic_tilt, log_skew_tilt,
    skew_sign_flip_keep_prob,
};
pub use plan::{
    BudgetedTarget, ChainBudgetGuard, Deadline, EvalBudget, LocalBudgetGuard, Stopwatch,
};
pub use stereographic_mams::{
    ConvergedTailDiagnostic, DEFAULT_RAPIDITY_CAP, MANIFOLD_DRIFT_TOL, MAX_DELTA_E,
    MAX_RAPIDITY_CAP, MN2_LAMBDA, NORTH_POLE_EPS, StereoChart, StereoMamsWorkspace,
    StereographicConformalMamsHook, StereographicMamsChainStats, StereographicMamsConfig,
    StereographicMamsOutput, StereographicSuitability, diagnose_converged_tail_index,
    is_valid_tangent_state, stereographic_suitability_from_probe,
};
