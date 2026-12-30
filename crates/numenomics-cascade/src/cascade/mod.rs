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

/// Backwards-compatible module alias for [`engine`].
pub use engine as v06;

pub use cgtt::{CgttChild, CgttTarget, MultiDriverCgtt};
pub use discover::{
    DiscoveryConfig, DiscoveryReport, discover_conditional_subspace,
    discover_conditional_subspace_with_cancel,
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
    MultiChartResidualBridge, RadialF2, RadialProfile,
};
pub use plan::{
    BudgetedTarget, CascadeDiagnostics, CascadeKernel, CascadePlan, CascadeRunConfig,
    CascadeRunOutput, CoupledBurnInCertification, Deadline, EvalBudget, LatentGeometry,
    LatentTarget, PlanKernel, Stopwatch, certify_uncensored_coupled_burnin, fit_cascade_plan,
    run_cascade, run_cascade_with_plan,
};
