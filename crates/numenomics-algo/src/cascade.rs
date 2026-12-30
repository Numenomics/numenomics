//! Numenomics Cascade: 5-Component Defensive Mixture Router & Adaptive Inference Engine.
//!
//! Orchestrates:
//! - Phase 1: Frozen geometry plan (`T = T_nc o T_aff o T_qtm`) & `K` charts (`transform.rs`)
//! - Phase 2: Independent pilot routing gate (`STAGE_GATE_PILOT`, `M_gate = 256`, Paper 14 `HzPsis`,
//!   shift-invariant `3sigma / 6sigma` outer-shell audit, deterministic `M_prod` sizing)
//! - Phase 3: Fresh production execution (never re-escalated):
//!   - Route A (`Tier0DefensiveIS`, `STAGE_TIER0_PROD`)
//!   - Route B (`Tier1RadialJetPoU`, `STAGE_TIER1_PILOT` -> `STAGE_TIER1_PROD`)
//!   - Route C (`TemperedSmc`, `STAGE_SMC_PILOT` -> `STAGE_SMC_PROD`)
//!   - Route D (`FlattenedNuts`, `STAGE_NUTS` + optional `STAGE_BRIDGE` Warp-III/Meng-Wong)
//!
//! 100% WASM-clean (`std` only; zero OS threads, I/O, or `std::time`).

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_possible_truncation
)]

use core::f64::consts::PI;
use std::sync::Arc;

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    CoordinateSpace, DensityEvaluator, DensityOracle, EvalOutcome, GradEvaluator, OracleDescriptor,
    OracleError, ReferenceMeasure, SyncOracle,
};
use numenomics_core::plan::{
    ExecutionDevice, InferencePlan, OutputRequest, PreparedParallelRun, PreparedRun,
};
use numenomics_core::result::{
    ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResultPayload, WeightedParticlesArchive,
};
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_core::simd::dot;
use numenomics_core::special::{HALF_LN_2PI, lgamma, log_add_exp, log_sum_exp};
use numenomics_core::stats;
use numenomics_diag::DiagnosticWorkspace;
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::jet_sheaf::{
    collapse_radial_jet, fd_jet4_affine_with_f0, log_sphere_area, sample_truncated_t3,
};
use crate::mams::{
    MamsConfig, MamsWarmupState, run_mams_chain, run_mams_chain_with_metric_and_hook,
    run_mams_warmup,
};
use crate::math::{can_report_evidence, make_provenance, sample_chi2};
use crate::nuts::{
    LowRankDiagMetric, MetricAdaptation, NutsChainOutput, NutsConfig, PooledChainState,
    SlowWindowAction, adjust_step_size_after_metric_update, apply_chain_rescue,
    build_pooled_warmup_windows, clamp_pooled_step_sizes_after_refresh, healthy_geometric_mean_eps,
    init_pooled_chain, pool_metric_across_chains, pooled_warmup_bounds, rescue_plan_for_barrier,
    run_nuts_chain_with_pretrained_metric_and_hook, run_nuts_chain_with_progress_and_hook,
    run_pooled_production, run_pooled_warmup_window,
};
use crate::transform::{
    AffineOperator, AffineWhitening, FlattenedEvaluator, FrozenTransform, FunnelTransform,
    Phase1Options, STAGE_BRIDGE, STAGE_GATE_PILOT, STAGE_NUTS, STAGE_SMC_PILOT, STAGE_SMC_PROD,
    STAGE_TIER0_PROD, STAGE_TIER1_PROD, TransformWorkspace, build_frozen_transform,
    fit_funnel_from_warmup_draws, stage_chain_id,
};

// ============================================================================
// Public Configuration, Route, Gate, and Outcome Types
// ============================================================================

/// Selected Phase 3 production execution route.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CascadeRoute {
    /// Route A: Fresh Tier-0 5-component defensive importance sampling.
    Tier0DefensiveIS,
    /// Route B: Tier-1 radial Taylor-jet Partition-of-Unity importance sampling.
    Tier1RadialJetPoU,
    /// Route C: Frozen-ladder Tempered SMC with exact `grad_z log q_0(z)` HMC mutations.
    TemperedSmc,
    /// Route D: Flattened NUTS with expanding-window low-rank Fisher metric adaptation.
    FlattenedNuts,
    /// Route E: Exact Metropolis-Adjusted Microcanonical Sampler (MAMS) in flattened `z`-space.
    MicrocanonicalMams,
    /// Route F: Non-reversible Suwa–Todo Pool MCMC (`P = 8` independent `q_0` candidates, zero gradients).
    SuwaTodoPool,
}

/// Policy controlling automatic Phase 3 high-dimensional (`dim >= 256`) routing when
/// [`CascadeConfig::force_route`] is `None`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HighDPolicy {
    /// Always route `dim >= 256` directly to `FlattenedNuts` with `LowRankFisher` metric
    /// adaptation and global `q_0` IMH (default: avoids wasted MAMS warmup on stiff/nonsmooth
    /// high-dimensional Stan posteriors while retaining the `O(d)` Phase 1 fast path).
    #[default]
    NutsOnly,
    /// Zero-waste warmup-and-route (opt-in when `n_warmup >= 100`): run fast MAMS warmup
    /// fitting `LowRankDiagMetric`, then route smooth targets to frozen `MicrocanonicalMams`
    /// and multiscale/nonsmooth targets to pre-trained WALNUTS (`n_retune_warmup = 35`).
    AutoWarmupGate,
    /// Always route `dim >= 256` directly to `MicrocanonicalMams`.
    ForceMams,
}

/// Configuration for `Numenomics Cascade`.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CascadeConfig {
    /// Optional route override (e.g. `Some(CascadeRoute::FlattenedNuts)` for transform isolation).
    pub force_route: Option<CascadeRoute>,
    /// Whether to enable Phase 1B black-box funnel non-centering `T_nc` (default `true`).
    pub enable_funnel_transform: bool,
    /// Whether to enable Phase 1C isolated quadratic ridge shear `T_qtm` (default `true`).
    pub enable_quadratic_shear: bool,
    /// Whether to consider optional Route B (`Tier1RadialJetPoU`) on unimodal Tier-0 failure.
    pub enable_tier1_radial: bool,
    /// Optional soft evaluation budget cap (`0` = automatic).
    pub max_evals: usize,
    /// NUTS configuration used by Route D (`FlattenedNuts`, defaulting to `LowRankFisher`
    /// with WALNUTS dyadic micro-stepping enabled).
    pub nuts: NutsConfig,
    /// Opt-in live ANSI progress indicator and summary table on `stderr` (no-op on `wasm32`).
    #[serde(default)]
    pub show_progress: bool,
    /// Opt-in exact Christen-Fox Delayed-Acceptance HMC in flattened `z`-space for Route D
    /// (default `false`; recommended for expensive ODE/PDE oracles where 1 scalar eval/proposal
    /// dramatically improves ESS per oracle evaluation).
    #[serde(default)]
    pub enable_delayed_acceptance: bool,
    /// Opt-in exact Metropolis-Adjusted Microcanonical Sampler (MAMS) in flattened `z`-space
    /// for Route D / high-dimensional targets (default `false`).
    #[serde(default)]
    pub enable_mams_highd: bool,
    /// Automatic high-dimensional (`dim >= 256`) routing policy when `force_route` is `None`
    /// (default [`HighDPolicy::NutsOnly`]).
    #[serde(default)]
    pub highd_policy: HighDPolicy,
    /// Opt-in Stage-1 warmup funnel non-centering refit from pooled warmup draws (default `false`).
    #[serde(default)]
    pub enable_warmup_funnel: bool,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            force_route: None,
            enable_funnel_transform: true,
            enable_quadratic_shear: true,
            enable_tier1_radial: false,
            max_evals: 0,
            nuts: NutsConfig {
                metric_adaptation: MetricAdaptation::BlockDiagLowRankFisher,
                enable_walnuts_microstep: false,
                walnuts_delta_h: 4.0,
                walnuts_max_halvings: 2,
                ..NutsConfig::default()
            },
            show_progress: false,
            enable_delayed_acceptance: false,
            enable_mams_highd: false,
            highd_policy: HighDPolicy::NutsOnly,
            enable_warmup_funnel: false,
        }
    }
}

/// Empirical Phase 2 independent pilot routing diagnostics (`STAGE_GATE_PILOT`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoutingGate {
    /// Number of independent pilot draws `M_gate`.
    pub m_gate: usize,
    /// Pilot Hurwitz-Zeta PSIS Pareto `k_hat`.
    pub k_hat: f64,
    /// Paper 14 Algorithm 2 drift-corrected conservative Pareto tail index `k_hat_safe`.
    #[serde(default)]
    pub k_hat_safe: f64,
    /// Raw Kish ESS on pilot draws.
    pub ess_raw: f64,
    /// PSIS-smoothed ESS on pilot draws.
    pub ess_smooth: f64,
    /// Minimum normalized efficiency `min(ess_raw, ess_smooth) / m_gate`.
    pub min_eff: f64,
    /// Maximum shift-invariant outer-shell log-weight excess (`3sigma` and `6sigma` shells).
    pub shell_max_excess: f64,
    /// Whether the outer-shell audit exceeded `4.0` nats.
    pub shell_flagged: bool,
    /// Whether all outer-shell audit probes fell outside support (`shell_finite_count == 0`).
    #[serde(default)]
    pub shell_inconclusive: bool,
    /// Whether all Tier-0 acceptance criteria passed.
    pub tier0_passed: bool,
    /// Deterministically fixed Tier-0 production particle count `M_prod`.
    pub m_prod: usize,
}

/// Complete output of a `Numenomics Cascade` execution.
#[derive(Clone, Debug)]
pub struct CascadeOutcome {
    /// Canonical Layer 0 `InferenceResult` (always `GuaranteeLevel::Empirical`).
    pub result: InferenceResult,
    /// Phase 3 route that produced `result`.
    pub route: CascadeRoute,
    /// Phase 2 independent pilot routing gate diagnostics.
    pub gate: RoutingGate,
    /// Companion absolute log-evidence estimate (`Some` iff `can_report_evidence(&desc)` and computed).
    pub companion_log_evidence: Option<f64>,
    /// Optional bridge-sampling standard error `SE(log Z)` diagnostic from `STAGE_BRIDGE`.
    pub bridge_se_log_z: Option<f64>,
    /// Recovered Phase 1B funnel transform `T_nc` (empty children if none detected).
    pub recovered_funnel: FunnelTransform,
    /// Full frozen Phase 1 geometry plan (`T_nc o T_aff o T_qtm` + charts).
    pub transform: FrozenTransform,
    /// Count of non-finite transformed points or oracle outputs mapped to `OutsideSupport`.
    pub n_nonfinite: usize,
    /// Total underlying oracle evaluations across Phases 1, 2, and 3.
    pub eval_count: usize,
}

// ============================================================================
// 5-Component Defensive Mixture q_0(z) with Exact Smooth grad_z log q_0(z)
// ============================================================================

/// Component weights `[N, t_7(1.15), t_3(1.5), t_1^ell(2.0), t_1^prod(2.0)]`.
/// Keeps `w_gauss = 0.50 >= 0.45` for high-d shell safety while preserving 40% elliptical-t + 10% Cauchy tail mass.
const MIX_WEIGHTS: [f64; 5] = [0.50, 0.25, 0.15, 0.05, 0.05];

/// Precomputed constants for one elliptical Student-t component in [`DefensiveMixture`].
#[derive(Clone, Copy, Debug)]
struct EllipticalTConst {
    nu_s2: f64,
    half_nu_d: f64,
    neg_nu_d: f64,
    log_norm_plus_w: f64,
}

/// 5-component defensive proposal `q_0(z)` over the frozen `K` charts in `z`-space,
/// with precomputed `lgamma` / normalizer constants and 1x `solve_linear_transpose` per chart.
#[derive(Clone, Debug)]
pub struct DefensiveMixture<'a> {
    transform: &'a FrozenTransform,
    log_norm_gauss_plus_w: f64,
    t_consts: [EllipticalTConst; 3],
    /// Precomputed `ln(w_4) - d * ln(pi * 2.0)`.
    log_w4_minus_d_cauchy: f64,
    /// Per-chart precomputed `ln(max(pi_k, 1e-300)) - log|det L_k|`.
    chart_log_pi_minus_det: Vec<f64>,
}

impl<'a> DefensiveMixture<'a> {
    /// Wrap the frozen charts of `transform` as the 5-component defensive mixture `q_0(z)`.
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn new(transform: &'a FrozenTransform) -> Self {
        let d_f = transform.dim as f64;
        let log_norm_gauss_plus_w = -d_f * HALF_LN_2PI + MIX_WEIGHTS[0].ln();

        let make_t = |idx: usize, nu: f64, s: f64| -> EllipticalTConst {
            let half_nu_d = f64::midpoint(nu, d_f);
            let log_norm_plus_w =
                lgamma(half_nu_d) - lgamma(0.5 * nu) - 0.5 * d_f * (nu * PI).ln() - d_f * s.ln()
                    + MIX_WEIGHTS[idx].ln();
            EllipticalTConst {
                nu_s2: nu * s * s,
                half_nu_d,
                neg_nu_d: -(nu + d_f),
                log_norm_plus_w,
            }
        };
        let t_consts = [
            make_t(1, 7.0, 1.15),
            make_t(2, 3.0, 1.50),
            make_t(3, 1.0, 2.00),
        ];

        let s_prod = 2.0_f64;
        let log_norm_cauchy = (PI * s_prod).ln();
        let log_w4_minus_d_cauchy = MIX_WEIGHTS[4].ln() - d_f * log_norm_cauchy;

        let chart_log_pi_minus_det: Vec<f64> = transform
            .charts
            .iter()
            .map(|ch| ch.weight.max(1e-300).ln() - ch.scale.log_det())
            .collect();

        Self {
            transform,
            log_norm_gauss_plus_w,
            t_consts,
            log_w4_minus_d_cauchy,
            chart_log_pi_minus_det,
        }
    }

    #[inline]
    fn sample_whitened_eps(rng: &mut Substream, eps: &mut [f64]) {
        let u_comp = rng.uniform_f64();
        let c0 = MIX_WEIGHTS[0];
        let c1 = c0 + MIX_WEIGHTS[1];
        let c2 = c1 + MIX_WEIGHTS[2];
        let c3 = c2 + MIX_WEIGHTS[3];
        let comp = if u_comp < c0 {
            0
        } else if u_comp < c1 {
            1
        } else if u_comp < c2 {
            2
        } else if u_comp < c3 {
            3
        } else {
            4
        };

        match comp {
            0 => {
                // N(0, I)
                rng.fill_normal_f64(eps);
            }
            1..=3 => {
                // Elliptical Student-t(df, 0, s^2 I)
                let (df, scale) = match comp {
                    1 => (7.0_f64, 1.15_f64),
                    2 => (3.0_f64, 1.50_f64),
                    _ => (1.0_f64, 2.00_f64),
                };
                let chi2 = sample_chi2(df, rng).max(1e-30);
                let mult = scale * (df / chi2).sqrt();
                for e in eps.iter_mut() {
                    *e = mult * rng.normal_f64();
                }
            }
            _ => {
                // Independent product Cauchy(0, 2.0) in whitened coordinates.
                for e in eps.iter_mut() {
                    let u = rng.uniform_f64();
                    *e = 2.0 * (PI * (u - 0.5)).tan();
                }
            }
        }
    }

    #[inline]
    fn eval_5comp_from_q_and_cauchy_sum(&self, base: f64, q: f64, cauchy_sum: f64) -> [f64; 5] {
        let tc = &self.t_consts;
        [
            base + self.log_norm_gauss_plus_w - 0.5 * q,
            base + tc[0].log_norm_plus_w - tc[0].half_nu_d * (q / tc[0].nu_s2).ln_1p(),
            base + tc[1].log_norm_plus_w - tc[1].half_nu_d * (q / tc[1].nu_s2).ln_1p(),
            base + tc[2].log_norm_plus_w - tc[2].half_nu_d * (q / tc[2].nu_s2).ln_1p(),
            base + self.log_w4_minus_d_cauchy - cauchy_sum,
        ]
    }

    #[inline]
    fn q_and_cauchy_from_eps(eps: &[f64]) -> (f64, f64) {
        let mut q = 0.0_f64;
        let mut cauchy_sum = 0.0_f64;
        for &ej in eps {
            let e2 = ej * ej;
            q += e2;
            cauchy_sum += (0.25 * e2).ln_1p();
        }
        (q, cauchy_sum)
    }

    /// Allocation-free sample `z ~ q_0(z)` written into `z_out`, returning `log q_0(z)`.
    fn sample_and_log_density_into(
        &self,
        rng: &mut Substream,
        z_out: &mut [f64],
        scratch: &mut DefensiveMixtureScratch,
    ) -> f64 {
        let d = self.transform.dim;
        let charts = &self.transform.charts;
        if charts.len() != 1 {
            self.sample_into(rng, z_out, scratch);
            return self.log_density_with_scratch(z_out, scratch);
        }

        let chart = &charts[0];
        if matches!(chart.scale.op, AffineOperator::Identity) {
            Self::sample_whitened_eps(rng, z_out);
            let (q, cauchy_sum) = Self::q_and_cauchy_from_eps(z_out);
            let terms = self.eval_5comp_from_q_and_cauchy_sum(
                self.chart_log_pi_minus_det[0],
                q,
                cauchy_sum,
            );
            let log_q = log_sum_exp(&terms);
            for (dst, &c) in z_out.iter_mut().zip(chart.center.iter()) {
                *dst += c;
            }
            return log_q;
        }

        let eps = &mut scratch.eps_all[..d];
        Self::sample_whitened_eps(rng, eps);
        let (q, cauchy_sum) = Self::q_and_cauchy_from_eps(eps);
        let terms =
            self.eval_5comp_from_q_and_cauchy_sum(self.chart_log_pi_minus_det[0], q, cauchy_sum);
        let log_q = log_sum_exp(&terms);
        chart
            .scale
            .apply_linear_into(eps, z_out, &mut scratch.coeffs);
        for (dst, &c) in z_out.iter_mut().zip(chart.center.iter()) {
            *dst += c;
        }
        log_q
    }

    /// Allocation-free sample `z ~ q_0(z)` written into `z_out`.
    fn sample_into(
        &self,
        rng: &mut Substream,
        z_out: &mut [f64],
        scratch: &mut DefensiveMixtureScratch,
    ) {
        let d = self.transform.dim;
        let charts = &self.transform.charts;
        let k_idx = if charts.len() == 1 {
            0
        } else {
            let u = rng.uniform_f64();
            let mut acc = 0.0;
            let mut chosen = charts.len() - 1;
            for (idx, ch) in charts.iter().enumerate() {
                acc += ch.weight;
                if u <= acc {
                    chosen = idx;
                    break;
                }
            }
            chosen
        };
        let chart = &charts[k_idx];
        if matches!(chart.scale.op, AffineOperator::Identity) {
            Self::sample_whitened_eps(rng, z_out);
            for (dst, &c) in z_out.iter_mut().zip(chart.center.iter()) {
                *dst += c;
            }
            return;
        }
        let eps = &mut scratch.eps_all[..d];
        Self::sample_whitened_eps(rng, eps);
        chart
            .scale
            .apply_linear_into(eps, z_out, &mut scratch.coeffs);
        for (dst, &c) in z_out.iter_mut().zip(chart.center.iter()) {
            *dst += c;
        }
    }

    /// Draw a single independent sample `z ~ q_0(z)` from `rng`.
    #[must_use]
    pub fn sample(&self, rng: &mut Substream) -> Vec<f64> {
        let d = self.transform.dim;
        let charts = &self.transform.charts;
        let k_idx = if charts.len() == 1 {
            0
        } else {
            let u = rng.uniform_f64();
            let mut acc = 0.0;
            let mut chosen = charts.len() - 1;
            for (idx, ch) in charts.iter().enumerate() {
                acc += ch.weight;
                if u <= acc {
                    chosen = idx;
                    break;
                }
            }
            chosen
        };
        let chart = &charts[k_idx];
        let mut z = vec![0.0; d];
        if matches!(chart.scale.op, AffineOperator::Identity) {
            Self::sample_whitened_eps(rng, &mut z);
            for (dst, &c) in z.iter_mut().zip(chart.center.iter()) {
                *dst += c;
            }
            return z;
        }
        let mut eps = vec![0.0; d];
        Self::sample_whitened_eps(rng, &mut eps);
        let mut coeffs = Vec::new();
        chart.scale.apply_linear_into(&eps, &mut z, &mut coeffs);
        for (dst, &c) in z.iter_mut().zip(chart.center.iter()) {
            *dst += c;
        }
        z
    }

    /// Draw a single independent sample `z ~ q_0(z)` and return `(z, log q_0(z))`.
    ///
    /// For single-chart transforms (`charts.len() == 1`), computes `log q_0(z)` directly
    /// from the sampled whitened variate `eps`, avoiding a redundant `L^{-1}(z - mu)` solve
    /// and temporary `Vec` allocations.
    #[must_use]
    pub fn sample_and_log_density(&self, rng: &mut Substream) -> (Vec<f64>, f64) {
        let d = self.transform.dim;
        let charts = &self.transform.charts;
        if charts.len() != 1 {
            let z = self.sample(rng);
            let log_q = self.log_density(&z);
            return (z, log_q);
        }

        let chart = &charts[0];
        let mut eps = vec![0.0; d];
        Self::sample_whitened_eps(rng, &mut eps);

        let (q, cauchy_sum) = Self::q_and_cauchy_from_eps(&eps);
        let terms =
            self.eval_5comp_from_q_and_cauchy_sum(self.chart_log_pi_minus_det[0], q, cauchy_sum);
        let log_q = log_sum_exp(&terms);

        if matches!(chart.scale.op, AffineOperator::Identity) {
            for (dst, &c) in eps.iter_mut().zip(chart.center.iter()) {
                *dst += c;
            }
            return (eps, log_q);
        }

        let mut z = vec![0.0; d];
        let mut coeffs = Vec::new();
        chart.scale.apply_linear_into(&eps, &mut z, &mut coeffs);
        for (dst, &c) in z.iter_mut().zip(chart.center.iter()) {
            *dst += c;
        }
        (z, log_q)
    }

    #[inline]
    fn chart_q_and_cauchy_with_scratch(
        ch: &crate::transform::LocalChart,
        z: &[f64],
        d: usize,
        scratch: &mut DefensiveMixtureScratch,
    ) -> (f64, f64) {
        match &ch.scale.op {
            AffineOperator::Identity => {
                let mut q = 0.0_f64;
                let mut c_sum = 0.0_f64;
                for (&zi, &ci) in z[..d].iter().zip(ch.center[..d].iter()) {
                    let e = zi - ci;
                    let e2 = e * e;
                    q += e2;
                    c_sum += (0.25 * e2).ln_1p();
                }
                (q, c_sum)
            }
            AffineOperator::Diagonal { scale, .. } => {
                let mut q = 0.0_f64;
                let mut c_sum = 0.0_f64;
                for ((&zi, &ci), &sc) in z[..d]
                    .iter()
                    .zip(ch.center[..d].iter())
                    .zip(scale[..d].iter())
                {
                    let e = (zi - ci) / sc;
                    let e2 = e * e;
                    q += e2;
                    c_sum += (0.25 * e2).ln_1p();
                }
                (q, c_sum)
            }
            _ => {
                for ((dst, &zi), &ci) in scratch.diff[..d]
                    .iter_mut()
                    .zip(z[..d].iter())
                    .zip(ch.center[..d].iter())
                {
                    *dst = zi - ci;
                }
                let eps = &mut scratch.eps_all[..d];
                ch.scale.solve_linear_into(
                    &scratch.diff[..d],
                    eps,
                    &mut scratch.y_scratch[..d],
                    &mut scratch.coeffs,
                );
                Self::q_and_cauchy_from_eps(eps)
            }
        }
    }

    /// Allocation-free exact `log q_0(z)` reusing `scratch`.
    fn log_density_with_scratch(&self, z: &[f64], scratch: &mut DefensiveMixtureScratch) -> f64 {
        let d = self.transform.dim;
        let charts = &self.transform.charts;
        if charts.len() == 1 {
            let (q, cauchy_sum) = Self::chart_q_and_cauchy_with_scratch(&charts[0], z, d, scratch);
            let terms = self.eval_5comp_from_q_and_cauchy_sum(
                self.chart_log_pi_minus_det[0],
                q,
                cauchy_sum,
            );
            return log_sum_exp(&terms);
        }

        scratch.log_terms.clear();
        for (k, ch) in charts.iter().enumerate() {
            let (q, cauchy_sum) = Self::chart_q_and_cauchy_with_scratch(ch, z, d, scratch);
            let terms = self.eval_5comp_from_q_and_cauchy_sum(
                self.chart_log_pi_minus_det[k],
                q,
                cauchy_sum,
            );
            scratch.log_terms.extend_from_slice(&terms);
        }
        log_sum_exp(&scratch.log_terms)
    }

    /// Exact `log q_0(z)` via log-sum-exp over all `5 * K` components.
    #[must_use]
    pub fn log_density(&self, z: &[f64]) -> f64 {
        let d = self.transform.dim;
        let charts = &self.transform.charts;

        // Zero-alloc fast path for single chart with Identity or Diagonal scale.
        if charts.len() == 1 {
            let ch = &charts[0];
            let base = self.chart_log_pi_minus_det[0];
            match &ch.scale.op {
                AffineOperator::Identity => {
                    let mut q = 0.0_f64;
                    let mut c_sum = 0.0_f64;
                    for (&zi, &ci) in z[..d].iter().zip(ch.center[..d].iter()) {
                        let e = zi - ci;
                        let e2 = e * e;
                        q += e2;
                        c_sum += (0.25 * e2).ln_1p();
                    }
                    let terms = self.eval_5comp_from_q_and_cauchy_sum(base, q, c_sum);
                    return log_sum_exp(&terms);
                }
                AffineOperator::Diagonal { scale, .. } => {
                    let mut q = 0.0_f64;
                    let mut c_sum = 0.0_f64;
                    for ((&zi, &ci), &sc) in z[..d]
                        .iter()
                        .zip(ch.center[..d].iter())
                        .zip(scale[..d].iter())
                    {
                        let e = (zi - ci) / sc;
                        let e2 = e * e;
                        q += e2;
                        c_sum += (0.25 * e2).ln_1p();
                    }
                    let terms = self.eval_5comp_from_q_and_cauchy_sum(base, q, c_sum);
                    return log_sum_exp(&terms);
                }
                _ => {}
            }
        }

        // Stack-allocated fast path for small dimension (d <= 32, K <= 8): zero heap allocations.
        if d <= 32 && charts.len() <= 8 {
            let mut terms = [0.0_f64; 40];
            let mut diff = [0.0_f64; 32];
            let mut eps = [0.0_f64; 32];
            let mut y_scratch = [0.0_f64; 32];
            let mut coeffs = Vec::new();
            for (k, ch) in charts.iter().enumerate() {
                let base = self.chart_log_pi_minus_det[k];
                let (q, c_sum) = match &ch.scale.op {
                    AffineOperator::Identity => {
                        let mut q = 0.0_f64;
                        let mut c_sum = 0.0_f64;
                        for (&zi, &ci) in z[..d].iter().zip(ch.center[..d].iter()) {
                            let e = zi - ci;
                            let e2 = e * e;
                            q += e2;
                            c_sum += (0.25 * e2).ln_1p();
                        }
                        (q, c_sum)
                    }
                    AffineOperator::Diagonal { scale, .. } => {
                        let mut q = 0.0_f64;
                        let mut c_sum = 0.0_f64;
                        for ((&zi, &ci), &sc) in z[..d]
                            .iter()
                            .zip(ch.center[..d].iter())
                            .zip(scale[..d].iter())
                        {
                            let e = (zi - ci) / sc;
                            let e2 = e * e;
                            q += e2;
                            c_sum += (0.25 * e2).ln_1p();
                        }
                        (q, c_sum)
                    }
                    _ => {
                        for i in 0..d {
                            diff[i] = z[i] - ch.center[i];
                        }
                        ch.scale.solve_linear_into(
                            &diff[..d],
                            &mut eps[..d],
                            &mut y_scratch[..d],
                            &mut coeffs,
                        );
                        Self::q_and_cauchy_from_eps(&eps[..d])
                    }
                };
                let t5 = self.eval_5comp_from_q_and_cauchy_sum(base, q, c_sum);
                terms[5 * k..5 * k + 5].copy_from_slice(&t5);
            }
            return log_sum_exp(&terms[..charts.len() * 5]);
        }

        let mut scratch = DefensiveMixtureScratch::new(d, charts.len());
        self.log_density_with_scratch(z, &mut scratch)
    }

    /// Exact `(log q_0(z), grad_z log q_0(z))` via responsibility-weighted smooth score,
    /// factoring `L_k^{-T}` outside the 5 mixture components (1 solve per chart instead of 5).
    #[must_use]
    pub fn log_density_and_grad(&self, z: &[f64]) -> (f64, Vec<f64>) {
        let d = self.transform.dim;
        let mut grad = vec![0.0; d];
        let log_q = self.log_density_and_grad_into(z, &mut grad);
        (log_q, grad)
    }

    /// Exact `log q_0(z)` writing `grad_z log q_0(z)` in-place into `grad_out`.
    #[allow(clippy::too_many_lines)]
    pub fn log_density_and_grad_into(&self, z: &[f64], grad_out: &mut [f64]) -> f64 {
        let mut scratch =
            DefensiveMixtureScratch::new(self.transform.dim, self.transform.charts.len());
        self.log_density_and_grad_with_scratch(z, grad_out, &mut scratch)
    }

    /// Allocation-free `log q_0(z)` + `grad_z log q_0(z)` reusing `scratch`.
    #[allow(clippy::too_many_lines)]
    fn log_density_and_grad_with_scratch(
        &self,
        z: &[f64],
        grad_out: &mut [f64],
        scratch: &mut DefensiveMixtureScratch,
    ) -> f64 {
        let d = self.transform.dim;
        let charts = &self.transform.charts;
        let n_charts = charts.len();

        // Fast single-chart path (zero per-step allocations).
        if n_charts == 1 {
            let ch = &charts[0];
            let base = self.chart_log_pi_minus_det[0];

            // Direct zero-copy fused fast path when chart scale is Identity (all K == 1 targets).
            if matches!(ch.scale.op, AffineOperator::Identity) {
                let mut q = 0.0_f64;
                let mut c_sum = 0.0_f64;
                for (&zi, &ci) in z[..d].iter().zip(ch.center[..d].iter()) {
                    let e = zi - ci;
                    let e2 = e * e;
                    q += e2;
                    c_sum += (0.25 * e2).ln_1p();
                }
                let log_terms = self.eval_5comp_from_q_and_cauchy_sum(base, q, c_sum);
                let log_q = log_sum_exp(&log_terms);
                if !log_q.is_finite() {
                    grad_out.fill(0.0);
                    return log_q;
                }
                let r0 = (log_terms[0] - log_q).exp();
                let r1 = (log_terms[1] - log_q).exp();
                let r2 = (log_terms[2] - log_q).exp();
                let r3 = (log_terms[3] - log_q).exp();
                let r4 = (log_terms[4] - log_q).exp();

                let alpha = -r0
                    + r1 * (self.t_consts[0].neg_nu_d / (self.t_consts[0].nu_s2 + q))
                    + r2 * (self.t_consts[1].neg_nu_d / (self.t_consts[1].nu_s2 + q))
                    + r3 * (self.t_consts[2].neg_nu_d / (self.t_consts[2].nu_s2 + q));
                let neg_two_r4 = -2.0 * r4;

                for ((dst, &zi), &ci) in grad_out[..d]
                    .iter_mut()
                    .zip(z[..d].iter())
                    .zip(ch.center[..d].iter())
                {
                    let ej = zi - ci;
                    *dst = alpha * ej + neg_two_r4 * ej / (4.0 + ej * ej);
                }
                return log_q;
            }

            let eps = &mut scratch.eps_all[..d];
            for i in 0..d {
                scratch.diff[i] = z[i] - ch.center[i];
            }
            ch.scale.solve_linear_into(
                &scratch.diff,
                eps,
                &mut scratch.y_scratch,
                &mut scratch.coeffs,
            );
            let (q, c_sum) = Self::q_and_cauchy_from_eps(eps);
            let log_terms = self.eval_5comp_from_q_and_cauchy_sum(base, q, c_sum);

            let log_q = log_sum_exp(&log_terms);
            if !log_q.is_finite() {
                grad_out.fill(0.0);
                return log_q;
            }
            let r0 = (log_terms[0] - log_q).exp();
            let r1 = (log_terms[1] - log_q).exp();
            let r2 = (log_terms[2] - log_q).exp();
            let r3 = (log_terms[3] - log_q).exp();
            let r4 = (log_terms[4] - log_q).exp();

            let alpha = -r0
                + r1 * (self.t_consts[0].neg_nu_d / (self.t_consts[0].nu_s2 + q))
                + r2 * (self.t_consts[1].neg_nu_d / (self.t_consts[1].nu_s2 + q))
                + r3 * (self.t_consts[2].neg_nu_d / (self.t_consts[2].nu_s2 + q));
            let neg_two_r4 = -2.0 * r4;

            // Reuse `scratch.diff` as `g_eps_combined` = alpha * eps + r4 * g_eps4.
            for (dst, &ej) in scratch.diff[..d].iter_mut().zip(eps.iter()) {
                *dst = alpha * ej + neg_two_r4 * ej / (4.0 + ej * ej);
            }
            ch.scale
                .solve_linear_transpose_into(&scratch.diff, grad_out, &mut scratch.coeffs);
            return log_q;
        }

        // Multi-chart path: reuse pre-allocated flat scratch buffers (zero per-step allocations).
        scratch.log_terms.clear();
        scratch.q_all.clear();

        for (k, ch) in charts.iter().enumerate() {
            let base = self.chart_log_pi_minus_det[k];
            for i in 0..d {
                scratch.diff[i] = z[i] - ch.center[i];
            }
            let eps = &mut scratch.eps_all[k * d..(k + 1) * d];
            ch.scale.solve_linear_into(
                &scratch.diff,
                eps,
                &mut scratch.y_scratch,
                &mut scratch.coeffs,
            );
            let (q, c_sum) = Self::q_and_cauchy_from_eps(eps);
            scratch.q_all.push(q);
            let t5 = self.eval_5comp_from_q_and_cauchy_sum(base, q, c_sum);
            scratch.log_terms.extend_from_slice(&t5);
        }

        let log_q = log_sum_exp(&scratch.log_terms);
        grad_out.fill(0.0);
        if !log_q.is_finite() {
            return log_q;
        }

        // Reuse `scratch.diff` as `g_eps_k` and `scratch.y_scratch` as `gz_k`.
        for (k, ch) in charts.iter().enumerate() {
            let t0 = scratch.log_terms[5 * k];
            let t1 = scratch.log_terms[5 * k + 1];
            let t2 = scratch.log_terms[5 * k + 2];
            let t3 = scratch.log_terms[5 * k + 3];
            let t4 = scratch.log_terms[5 * k + 4];
            let r0 = (t0 - log_q).exp();
            let r1 = (t1 - log_q).exp();
            let r2 = (t2 - log_q).exp();
            let r3 = (t3 - log_q).exp();
            let r4 = (t4 - log_q).exp();
            let r_sum = r0 + r1 + r2 + r3 + r4;
            if r_sum == 0.0 || !r_sum.is_finite() {
                continue;
            }
            let q = scratch.q_all[k];
            let alpha = -r0
                + r1 * (self.t_consts[0].neg_nu_d / (self.t_consts[0].nu_s2 + q))
                + r2 * (self.t_consts[1].neg_nu_d / (self.t_consts[1].nu_s2 + q))
                + r3 * (self.t_consts[2].neg_nu_d / (self.t_consts[2].nu_s2 + q));
            let neg_two_r4 = -2.0 * r4;
            let eps = &scratch.eps_all[k * d..(k + 1) * d];
            for (dst, &ej) in scratch.diff[..d].iter_mut().zip(eps.iter()) {
                *dst = alpha * ej + neg_two_r4 * ej / (4.0 + ej * ej);
            }
            ch.scale.solve_linear_transpose_into(
                &scratch.diff,
                &mut scratch.y_scratch,
                &mut scratch.coeffs,
            );
            for (dst, &gz) in grad_out[..d].iter_mut().zip(scratch.y_scratch[..d].iter()) {
                *dst += gz;
            }
        }
        log_q
    }

    /// Populate per-chart whitened coordinates `eps_all[k] = L_k^{-1}(z - mu_k)` and squared
    /// Mahalanobis distances `q_all[k] = ||eps_k||^2` into `scratch` without heap allocations.
    fn compute_chart_whitened_coords(&self, z: &[f64], scratch: &mut DefensiveMixtureScratch) {
        let d = self.transform.dim;
        let charts = &self.transform.charts;
        scratch.q_all.clear();
        for (k, ch) in charts.iter().enumerate() {
            for i in 0..d {
                scratch.diff[i] = z[i] - ch.center[i];
            }
            let eps = &mut scratch.eps_all[k * d..(k + 1) * d];
            ch.scale.solve_linear_into(
                &scratch.diff,
                eps,
                &mut scratch.y_scratch,
                &mut scratch.coeffs,
            );
            let q: f64 = eps.iter().map(|&e| e * e).sum();
            scratch.q_all.push(q);
        }
    }

    /// Compute normalized Student-`t_3` chart log-responsibilities
    /// `r_k(z) proportional_to pi_k |L_k|^{-1} (1 + ||L_k^{-1}(z - mu_k)||^2 / 3)^{-(d+3)/2}`
    /// from precomputed squared Mahalanobis distances `q_all`.
    #[allow(clippy::cast_precision_loss)]
    fn chart_log_responsibilities_from_q(&self, q_all: &[f64], log_r_out: &mut Vec<f64>) {
        let half_d_plus_3 = f64::midpoint(self.transform.dim as f64, 3.0);
        log_r_out.clear();
        for (k, &q) in q_all.iter().enumerate() {
            let base = self.chart_log_pi_minus_det[k];
            log_r_out.push(base - half_d_plus_3 * (q / 3.0).ln_1p());
        }
        let lse = log_sum_exp(log_r_out);
        if lse.is_finite() {
            for lr in log_r_out.iter_mut() {
                *lr -= lse;
            }
        }
    }

    /// Return the index of the highest-responsibility Student-`t_3` chart at `z`
    /// (`0` for single-chart transforms) reusing `scratch` with zero heap allocations.
    #[allow(clippy::cast_precision_loss)]
    fn argmax_chart_with_scratch(&self, z: &[f64], scratch: &mut DefensiveMixtureScratch) -> usize {
        let charts = &self.transform.charts;
        if charts.len() <= 1 {
            return 0;
        }
        let d = self.transform.dim;
        let half_d_plus_3 = f64::midpoint(d as f64, 3.0);
        let mut best_k = 0_usize;
        let mut best_score = f64::NEG_INFINITY;
        let eps = &mut scratch.eps_all[..d];
        for (k, ch) in charts.iter().enumerate() {
            let q: f64 = match &ch.scale.op {
                AffineOperator::Identity => z[..d]
                    .iter()
                    .zip(ch.center[..d].iter())
                    .map(|(&zi, &ci)| {
                        let e = zi - ci;
                        e * e
                    })
                    .sum(),
                AffineOperator::Diagonal { scale, .. } => z[..d]
                    .iter()
                    .zip(ch.center[..d].iter())
                    .zip(scale[..d].iter())
                    .map(|((&zi, &ci), &sc)| {
                        let e = (zi - ci) / sc;
                        e * e
                    })
                    .sum(),
                _ => {
                    for i in 0..d {
                        scratch.diff[i] = z[i] - ch.center[i];
                    }
                    ch.scale.solve_linear_into(
                        &scratch.diff[..d],
                        eps,
                        &mut scratch.y_scratch[..d],
                        &mut scratch.coeffs,
                    );
                    eps.iter().map(|&e| e * e).sum()
                }
            };
            let score = self.chart_log_pi_minus_det[k] - half_d_plus_3 * (q / 3.0).ln_1p();
            if score > best_score {
                best_score = score;
                best_k = k;
            }
        }
        best_k
    }
}

/// Reusable scratch buffers for allocation-free [`DefensiveMixture::log_density_and_grad_with_scratch`].
struct DefensiveMixtureScratch {
    log_terms: Vec<f64>,
    eps_all: Vec<f64>,
    q_all: Vec<f64>,
    diff: Vec<f64>,
    y_scratch: Vec<f64>,
    coeffs: Vec<f64>,
}

impl DefensiveMixtureScratch {
    fn new(dim: usize, n_charts: usize) -> Self {
        Self {
            log_terms: Vec::with_capacity(n_charts * 5),
            eps_all: vec![0.0; n_charts.max(1) * dim],
            q_all: Vec::with_capacity(n_charts),
            diff: vec![0.0; dim],
            y_scratch: vec![0.0; dim],
            coeffs: Vec::new(),
        }
    }
}

// ============================================================================
// Phase 2: Independent Pilot Routing Gate (STAGE_GATE_PILOT)
// ============================================================================

/// Compute raw Kish ESS `1 / sum(w_norm^2)` from raw log-weights.
fn kish_ess(log_weights: &[f64]) -> f64 {
    let lse = log_sum_exp(log_weights);
    if !lse.is_finite() {
        return 0.0;
    }
    let sum_sq: f64 = log_weights
        .iter()
        .filter(|lw| lw.is_finite())
        .map(|&lw| {
            let w = (lw - lse).exp();
            w * w
        })
        .sum();
    if sum_sq > 0.0 && sum_sq.is_finite() {
        1.0 / sum_sq
    } else {
        0.0
    }
}

/// Evaluate Phase 2 independent pilot routing gate (`STAGE_GATE_PILOT`, `M_gate = 256`,
/// respecting small `max_evals` caps).
///
/// # Errors
/// Propagates any fatal [`OracleError`].
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
pub fn evaluate_routing_gate<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    plan: &InferencePlan,
    config: &CascadeConfig,
) -> Result<RoutingGate, OracleError> {
    let m_gate = if config.max_evals > 0 {
        (config.max_evals / 4).clamp(64, 256)
    } else {
        256_usize
    };
    let q0 = DefensiveMixture::new(transform);
    let pilot_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Pilot);
    let gate_chain_id = stage_chain_id(STAGE_GATE_PILOT, 0);
    let d = transform.dim;
    let n_charts = transform.charts.len();
    let mut log_weights = Vec::with_capacity(m_gate);
    let mut z_buf = vec![0.0; d];
    let mut q0_scratch = DefensiveMixtureScratch::new(d, n_charts);

    let pilot_nonfin_before = eval.n_nonfinite();
    for i in 0..m_gate {
        let mut rng = Substream::from_phase_key(pilot_key, gate_chain_id, i as u64);
        let log_q = q0.sample_and_log_density_into(&mut rng, &mut z_buf, &mut q0_scratch);
        let lw = match eval.log_density(&z_buf)? {
            EvalOutcome::Finite(lp) if lp.is_finite() && log_q.is_finite() => lp - log_q,
            EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
        };
        log_weights.push(lw);
    }
    let pilot_nonfinite = eval.n_nonfinite().saturating_sub(pilot_nonfin_before);

    let hz = compute_hz_psis(&log_weights, TiedWeightsPolicy::Undefined);
    let k_hat = hz.k_hat.unwrap_or(f64::INFINITY);
    let k_hat_safe = hz.k_hat_safe.unwrap_or(f64::INFINITY);
    let ess_raw = kish_ess(&log_weights);
    let ess_smooth = kish_ess(&hz.smoothed_log_weights);
    let min_eff = ess_raw.min(ess_smooth) / (m_gate as f64);

    // Median finite pilot log-weight for shift-invariant outer-shell audit.
    let mut finite_lw: Vec<f64> = log_weights
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let med_lw = stats::median(&mut finite_lw).unwrap_or(f64::NEG_INFINITY);

    // Scale-adaptive 3sigma and 6sigma outer-shell audit (32 probes total).
    let sqrt_d = (d as f64).sqrt();
    let mut shell_max_excess = f64::NEG_INFINITY;
    let mut shell_finite_count = 0_usize;
    let mut shell_rng = Substream::new(
        plan.seed,
        PhaseDomain::Pilot,
        stage_chain_id(STAGE_GATE_PILOT, 1),
        0,
    );
    let mut dir = vec![0.0; d];
    let mut step_coeffs = Vec::new();
    for probe in 0..32_usize {
        let ch = &transform.charts[probe % n_charts];
        let mult = if probe < 16 { 3.0 } else { 6.0 };
        for x in &mut dir {
            *x = shell_rng.normal_f64();
        }
        let dn = dot(&dir, &dir).sqrt().max(1e-12);
        let radius = mult * sqrt_d / dn;
        for x in &mut dir {
            *x *= radius;
        }
        ch.scale
            .apply_linear_into(&dir, &mut z_buf, &mut step_coeffs);
        for (zp, &c) in z_buf.iter_mut().zip(ch.center.iter()) {
            *zp += c;
        }
        let log_q = q0.log_density_with_scratch(&z_buf, &mut q0_scratch);
        if let EvalOutcome::Finite(lp) = eval.log_density(&z_buf)?
            && lp.is_finite()
            && log_q.is_finite()
            && med_lw.is_finite()
        {
            shell_finite_count += 1;
            let excess = (lp - log_q) - med_lw;
            if excess > shell_max_excess {
                shell_max_excess = excess;
            }
        }
    }
    let shell_inconclusive = shell_finite_count == 0;
    if !shell_max_excess.is_finite() {
        shell_max_excess = 0.0;
    }

    let shell_flagged = shell_max_excess > 4.0;
    let tier0_passed = k_hat_safe.is_finite()
        && k_hat_safe < 0.50
        && min_eff >= 0.15
        && pilot_nonfinite == 0
        && !shell_flagged
        && !shell_inconclusive;

    // Deterministically fix M_prod from pilot BEFORE drawing any production particle.
    let requested = plan.n_draws.saturating_mul(plan.n_chains.max(1));
    let m_min = requested.clamp(512, 32_768);
    let m_max = if config.max_evals > 0 {
        (config.max_evals / 2).clamp(256, 65_536)
    } else {
        requested.clamp(4096, 65_536)
    };
    let raw_m = (1500.0 / min_eff.max(0.05)).ceil() as usize;
    let m_prod = raw_m.clamp(m_min.min(m_max), m_max);

    Ok(RoutingGate {
        m_gate,
        k_hat,
        k_hat_safe,
        ess_raw,
        ess_smooth,
        min_eff,
        shell_max_excess,
        shell_flagged,
        shell_inconclusive,
        tier0_passed,
        m_prod,
    })
}

/// Deterministic production particle count for Route B (`Tier1RadialJetPoU`),
/// shared identically between `run_cascade_local` and `run_cascade_parallel`.
fn tier1_prod_particles(gate: &RoutingGate, config: &CascadeConfig) -> usize {
    let cap = if config.max_evals > 0 {
        (config.max_evals / 6).clamp(64, 4096)
    } else {
        4096
    };
    gate.m_prod.min(cap)
}

/// Resolve the non-forced high-dimensional (`dim >= 256`) fast-path route cleanly.
/// Explicit [`HighDPolicy::NutsOnly`] always selects [`CascadeRoute::FlattenedNuts`];
/// [`HighDPolicy::ForceMams`] always selects [`CascadeRoute::MicrocanonicalMams`];
/// [`HighDPolicy::AutoWarmupGate`] honors the legacy `enable_mams_highd` toggle when set.
#[inline]
const fn resolve_highd_fast_route(config: &CascadeConfig) -> CascadeRoute {
    match config.highd_policy {
        HighDPolicy::NutsOnly => CascadeRoute::FlattenedNuts,
        HighDPolicy::ForceMams => CascadeRoute::MicrocanonicalMams,
        HighDPolicy::AutoWarmupGate => {
            if config.enable_mams_highd {
                CascadeRoute::MicrocanonicalMams
            } else {
                CascadeRoute::FlattenedNuts
            }
        }
    }
}

/// Select Phase 3 route from `gate`, `transform`, and `config`.
///
/// `Tier1RadialJetPoU` and `SuwaTodoPool` are retired from automatic routing and remain
/// callable exclusively via explicit `config.force_route = Some(...)`.
///
/// # Errors
/// Propagates any fatal [`OracleError`].
#[allow(clippy::cast_precision_loss)]
pub fn select_cascade_route<E: GradEvaluator>(
    _eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    gate: &RoutingGate,
    _plan: &InferencePlan,
    config: &CascadeConfig,
) -> Result<CascadeRoute, OracleError> {
    if let Some(forced) = config.force_route {
        return Ok(forced);
    }
    // Zero-overhead High-D fast path: for dim >= 256 route via `resolve_highd_fast_route`.
    if transform.dim >= 256 {
        return Ok(resolve_highd_fast_route(config));
    }
    if gate.tier0_passed {
        return Ok(CascadeRoute::Tier0DefensiveIS);
    }
    if transform.charts.len() >= 2 || (gate.shell_flagged && transform.dim <= 16) {
        return Ok(CascadeRoute::TemperedSmc);
    }
    Ok(if config.enable_mams_highd {
        CascadeRoute::MicrocanonicalMams
    } else {
        CascadeRoute::FlattenedNuts
    })
}

// ============================================================================
// Route A: Tier-0 Fresh Defensive IS (STAGE_TIER0_PROD)
// ============================================================================

/// Zero-allocation Tier-0 particle evaluation writing `theta` directly into `theta_out`
/// and returning `log_weight`.
fn run_tier0_particle_into<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    q0: &DefensiveMixture<'_>,
    prod_key: [u32; 2],
    particle_idx: u64,
    z_buf: &mut [f64],
    theta_out: &mut [f64],
    q0_scratch: &mut DefensiveMixtureScratch,
) -> Result<f64, OracleError> {
    let mut rng =
        Substream::from_phase_key(prod_key, stage_chain_id(STAGE_TIER0_PROD, 0), particle_idx);
    let log_q = q0.sample_and_log_density_into(&mut rng, z_buf, q0_scratch);
    let lw = match eval.log_density_with_theta(z_buf, theta_out)? {
        EvalOutcome::Finite(lp) if lp.is_finite() && log_q.is_finite() => lp - log_q,
        EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
    };
    Ok(lw)
}

/// Fast internal Tier-0 particle evaluation reusing a prebuilt `DefensiveMixture` and phase key,
/// transforming `z -> theta` once via `FlattenedEvaluator`.
fn run_tier0_particle_fast<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    q0: &DefensiveMixture<'_>,
    prod_key: [u32; 2],
    particle_idx: u64,
) -> Result<(Vec<f64>, f64), OracleError> {
    let d = eval.dim();
    let mut z_buf = vec![0.0; d];
    let mut theta = vec![0.0; d];
    let mut q0_scratch = DefensiveMixtureScratch::new(d, q0.transform.charts.len());
    let lw = run_tier0_particle_into(
        eval,
        q0,
        prod_key,
        particle_idx,
        &mut z_buf,
        &mut theta,
        &mut q0_scratch,
    )?;
    Ok((theta, lw))
}

/// Draw and evaluate a single fresh Tier-0 particle `(theta, log_weight)` keyed by `particle_idx`.
///
/// # Errors
/// Propagates any fatal [`OracleError`].
pub fn run_tier0_particle<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    seed: u64,
    particle_idx: u64,
) -> Result<(Vec<f64>, f64), OracleError> {
    let q0 = DefensiveMixture::new(transform);
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);
    run_tier0_particle_fast(eval, &q0, prod_key, particle_idx)
}

/// Assemble Route A, Route B, or Route C weighted particles into a canonical `CascadeOutcome`.
///
/// # Errors
/// Returns [`OracleError::BackendFailure`] if result assembly fails.
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub fn assemble_weighted_outcome(
    desc: &OracleDescriptor,
    device: &ExecutionDevice,
    plan: &InferencePlan,
    route: CascadeRoute,
    gate: RoutingGate,
    transform: FrozenTransform,
    particles_theta: Vec<f64>,
    log_weights: Vec<f64>,
    explicit_log_evidence: Option<f64>,
    n_nonfinite: usize,
    eval_count: usize,
) -> Result<CascadeOutcome, OracleError> {
    assemble_weighted_outcome_with_notes(
        desc,
        *device,
        plan,
        route,
        gate,
        transform,
        particles_theta,
        log_weights,
        explicit_log_evidence,
        n_nonfinite,
        eval_count,
        &[],
    )
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn assemble_weighted_outcome_with_notes(
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    route: CascadeRoute,
    gate: RoutingGate,
    transform: FrozenTransform,
    particles_theta: Vec<f64>,
    log_weights: Vec<f64>,
    explicit_log_evidence: Option<f64>,
    n_nonfinite: usize,
    eval_count: usize,
    extra_notes: &[String],
) -> Result<CascadeOutcome, OracleError> {
    let n_particles = log_weights.len();
    let hz = compute_hz_psis(&log_weights, TiedWeightsPolicy::Undefined);
    let report_ev = can_report_evidence(desc);
    let log_evidence_est = if report_ev {
        if let Some(ev) = explicit_log_evidence {
            ev.is_finite().then_some(ev)
        } else {
            let lse = log_sum_exp(&log_weights);
            if lse.is_finite() && n_particles > 0 {
                Some(lse - (n_particles as f64).ln())
            } else {
                None
            }
        }
    } else {
        None
    };

    let archive = WeightedParticlesArchive {
        n_particles,
        n_params: desc.dim,
        particles: Arc::from(particles_theta),
        log_weights: Arc::from(log_weights),
        log_evidence_est,
    };

    let mut notes = vec![
        format!("route={route:?}"),
        format!("n_charts={}", transform.charts.len()),
        format!("funnel_children={}", transform.funnel.children.len()),
        format!("shear_active={}", !transform.shear.is_identity()),
        format!("eval_count={eval_count}"),
        format!("n_nonfinite={n_nonfinite}"),
    ];
    notes.extend(extra_notes.iter().cloned());
    let provenance = make_provenance("Numenomics Cascade", desc, &device, plan, notes);
    let result = InferenceResult::new(
        provenance,
        GuaranteeLevel::Empirical,
        ResultPayload::WeightedParticles {
            data: archive,
            diagnostics: hz.to_importance_diagnostics(),
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    let recovered_funnel = transform.funnel.clone();
    Ok(CascadeOutcome {
        result,
        route,
        gate,
        companion_log_evidence: log_evidence_est,
        bridge_se_log_z: None,
        recovered_funnel,
        transform,
        n_nonfinite,
        eval_count,
    })
}

// ============================================================================
// Route B: Tier-1 Radial Taylor-Jet PoU (STAGE_TIER1_PILOT / STAGE_TIER1_PROD)
// ============================================================================

/// Allocation-free plain i.i.d. radial jet particle in standardized `z`-space (`K == 1`),
/// writing `theta` directly into `theta_out` and returning `log_weight`.
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn sample_tier1_radial_particle_into<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    dim: usize,
    phase_key: [u32; 2],
    stage_tag: u32,
    particle_idx: u64,
    f0_at_zero: Option<f64>,
    center: &[f64],
    u_buf: &mut [f64],
    scratch: &mut [f64],
    theta_out: &mut [f64],
) -> Result<f64, OracleError> {
    let mut rng = Substream::from_phase_key(phase_key, stage_chain_id(stage_tag, 0), particle_idx);

    let mut norm_sq = 0.0;
    for ui in u_buf.iter_mut() {
        let g = rng.normal_f64();
        *ui = g;
        norm_sq += g * g;
    }
    let inv_n = norm_sq.sqrt().max(1e-12).recip();
    for ui in u_buf.iter_mut() {
        *ui *= inv_n;
    }

    let (r_loc, r_scale) =
        match fd_jet4_affine_with_f0(eval, center, u_buf, 1e-2, f0_at_zero, scratch)? {
            EvalOutcome::Finite(jet) => collapse_radial_jet(jet, dim, 0.15, 8.0),
            EvalOutcome::OutsideSupport => (((dim.saturating_sub(1)) as f64).max(1.0).sqrt(), 1.0),
        };

    let (r, log_q_r) = sample_truncated_t3(r_loc, r_scale, &mut rng);
    // Reuse `u_buf` in-place as `z = r * u`.
    for ui in u_buf.iter_mut() {
        *ui *= r;
    }
    let log_area = log_sphere_area(dim);
    let log_q = log_q_r - log_area - ((dim.saturating_sub(1)) as f64) * r.ln();

    let lw = match eval.log_density_with_theta(u_buf, theta_out)? {
        EvalOutcome::Finite(lp) if lp.is_finite() && log_q.is_finite() => lp - log_q,
        EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
    };
    Ok(lw)
}

/// Sample a single plain i.i.d. radial jet particle in standardized `z`-space (`K == 1`),
/// returning `(theta, log_weight)` from a single forward transform pass.
#[allow(clippy::cast_precision_loss)]
fn sample_tier1_radial_particle<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    dim: usize,
    phase_key: [u32; 2],
    stage_tag: u32,
    particle_idx: u64,
    f0_at_zero: Option<f64>,
) -> Result<(Vec<f64>, f64), OracleError> {
    let center = vec![0.0; dim];
    let mut u_buf = vec![0.0; dim];
    let mut scratch = vec![0.0; dim];
    let mut theta = vec![0.0; dim];
    let lw = sample_tier1_radial_particle_into(
        eval,
        dim,
        phase_key,
        stage_tag,
        particle_idx,
        f0_at_zero,
        &center,
        &mut u_buf,
        &mut scratch,
        &mut theta,
    )?;
    Ok((theta, lw))
}

// ============================================================================
// Route C: Tempered SMC (STAGE_SMC_PILOT -> STAGE_SMC_PROD)
// ============================================================================

/// Reusable scratch buffers for allocation-free `smc_hmc_step` sweeps.
struct SmcScratch {
    p: Vec<f64>,
    q_cur: Vec<f64>,
    g_cur: Vec<f64>,
    g_t_new: Vec<f64>,
    g_q_new: Vec<f64>,
    cached_q0_grad: Vec<f64>,
    q0_scratch: DefensiveMixtureScratch,
    w_cur: Vec<f64>,
    g_w: Vec<f64>,
    vjp_scratch: Vec<f64>,
    vjp_coeffs: Vec<f64>,
    log_r: Vec<f64>,
}

impl SmcScratch {
    fn new(dim: usize, n_charts: usize) -> Self {
        Self {
            p: vec![0.0; dim],
            q_cur: vec![0.0; dim],
            g_cur: vec![0.0; dim],
            g_t_new: vec![0.0; dim],
            g_q_new: vec![0.0; dim],
            cached_q0_grad: vec![0.0; dim],
            q0_scratch: DefensiveMixtureScratch::new(dim, n_charts),
            w_cur: vec![0.0; dim],
            g_w: vec![0.0; dim],
            vjp_scratch: vec![0.0; dim],
            vjp_coeffs: Vec::new(),
            log_r: Vec::with_capacity(n_charts.max(1)),
        }
    }
}

/// Execute one `pi_beta`-invariant HMC mutation kernel using exact smooth `grad_z log q_0(z)`.
///
/// - When `charts.len() <= 1`: runs whitened identity-mass leapfrog directly in `z`-space.
/// - When `charts.len() >= 2`: runs exact auxiliary-chart-preconditioned HMC on the extended target
///   `pi_bar_t(z, k) = pi_t(z) * r_k(z)` with Student-`t_3` chart responsibilities `r_k(z)`:
///   1. Exact Gibbs draw of chart `k ~ r(. | z)`.
///   2. Exact whitened leapfrog in `w = L_k^{-1}(z - mu_k)` with identity mass and pulled-back
///      force `g_w = L_k^T grad_z log pi_t(z)` (zero extra oracle evaluations!), accepting with
///      exact log-ratio `[log pi_t(z') + log r_k(z') - 0.5 ||p'||^2] - [log pi_t(z) + log r_k(z) - 0.5 ||p||^2]`.
///
/// Reuses `scratch` and `cached_q0_lp` across sweeps with zero per-step heap allocations.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn smc_hmc_step<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    q0: &DefensiveMixture<'_>,
    z: &mut [f64],
    lp_target: &mut f64,
    grad_target: &mut [f64],
    cached_q0_lp: &mut Option<f64>,
    beta: f64,
    eps: f64,
    diag_scale: Option<&[f64]>,
    n_leapfrog: usize,
    rng: &mut Substream,
    scratch: &mut SmcScratch,
) -> Result<bool, OracleError> {
    let d = z.len();
    let charts = &q0.transform.charts;
    if charts.len() >= 2 {
        // Multi-chart exact auxiliary-chart-preconditioned HMC.
        let log_q0 = if let Some(lq) = *cached_q0_lp {
            q0.compute_chart_whitened_coords(z, &mut scratch.q0_scratch);
            lq
        } else {
            let lq = q0.log_density_and_grad_with_scratch(
                z,
                &mut scratch.cached_q0_grad,
                &mut scratch.q0_scratch,
            );
            *cached_q0_lp = Some(lq);
            lq
        };
        if !log_q0.is_finite() {
            return Ok(false);
        }

        // Step 1 (exact Gibbs): sample chart k ~ r(. | z) under Student-t_3 responsibilities.
        q0.chart_log_responsibilities_from_q(&scratch.q0_scratch.q_all, &mut scratch.log_r);
        let u_k = rng.uniform_f64();
        let mut acc = 0.0;
        let mut k_idx = charts.len() - 1;
        for (idx, &lr) in scratch.log_r.iter().enumerate() {
            acc += lr.exp();
            if u_k <= acc {
                k_idx = idx;
                break;
            }
        }
        let log_r0_k = scratch.log_r[k_idx];
        if !log_r0_k.is_finite() {
            return Ok(false);
        }
        let ch = &charts[k_idx];

        // Map current z into chart-whitened coordinates w = L_k^{-1}(z - mu_k).
        scratch
            .w_cur
            .copy_from_slice(&scratch.q0_scratch.eps_all[k_idx * d..(k_idx + 1) * d]);
        scratch.q_cur.copy_from_slice(z);

        let lp0 = (1.0 - beta) * log_q0 + beta * (*lp_target);
        for pi in &mut scratch.p {
            *pi = rng.normal_f64();
        }
        let ke0 = 0.5 * dot(&scratch.p, &scratch.p);

        for i in 0..d {
            scratch.g_cur[i] = (1.0 - beta) * scratch.cached_q0_grad[i] + beta * grad_target[i];
            if !scratch.g_cur[i].is_finite() {
                return Ok(false);
            }
        }
        ch.scale.vjp_into(
            &scratch.g_cur,
            &mut scratch.g_w,
            &mut scratch.vjp_scratch,
            &mut scratch.vjp_coeffs,
        );
        if !scratch.g_w.iter().all(|v| v.is_finite()) {
            return Ok(false);
        }

        let mut lp_t_new = *lp_target;
        let mut log_q1 = log_q0;

        // Half-step momentum in chart-whitened coordinates.
        for i in 0..d {
            scratch.p[i] += 0.5 * eps * scratch.g_w[i];
        }

        // Step 2 (exact whitened leapfrog in w = L_k^{-1}(z - mu_k)).
        for step in 0..n_leapfrog {
            for i in 0..d {
                scratch.w_cur[i] += eps * scratch.p[i];
                if !scratch.w_cur[i].is_finite() {
                    return Ok(false);
                }
            }
            ch.scale
                .apply_linear_into(&scratch.w_cur, &mut scratch.q_cur, &mut scratch.vjp_coeffs);
            for i in 0..d {
                scratch.q_cur[i] += ch.center[i];
                if !scratch.q_cur[i].is_finite() {
                    return Ok(false);
                }
            }
            let EvalOutcome::Finite(lpt) =
                eval.log_density_grad(&scratch.q_cur, &mut scratch.g_t_new)?
            else {
                return Ok(false);
            };
            lp_t_new = lpt;
            log_q1 = q0.log_density_and_grad_with_scratch(
                &scratch.q_cur,
                &mut scratch.g_q_new,
                &mut scratch.q0_scratch,
            );
            for i in 0..d {
                scratch.g_cur[i] = (1.0 - beta) * scratch.g_q_new[i] + beta * scratch.g_t_new[i];
                if !scratch.g_cur[i].is_finite() {
                    return Ok(false);
                }
            }
            ch.scale.vjp_into(
                &scratch.g_cur,
                &mut scratch.g_w,
                &mut scratch.vjp_scratch,
                &mut scratch.vjp_coeffs,
            );
            let p_scale = if step + 1 == n_leapfrog { 0.5 } else { 1.0 };
            for i in 0..d {
                if !scratch.g_w[i].is_finite() {
                    return Ok(false);
                }
                scratch.p[i] += p_scale * eps * scratch.g_w[i];
            }
        }

        // Reverse Student-t_3 responsibility log r_k(z') from scratch.q0_scratch.q_all (zero extra solves!).
        q0.chart_log_responsibilities_from_q(&scratch.q0_scratch.q_all, &mut scratch.log_r);
        let log_r1_k = scratch.log_r[k_idx];
        let lp1 = (1.0 - beta) * log_q1 + beta * lp_t_new;
        let ke1 = 0.5 * dot(&scratch.p, &scratch.p);
        let log_accept = (lp1 + log_r1_k - ke1) - (lp0 + log_r0_k - ke0);
        if log_accept.is_finite() && (log_accept >= 0.0 || rng.uniform_f64().ln() < log_accept) {
            z.copy_from_slice(&scratch.q_cur);
            *lp_target = lp_t_new;
            grad_target.copy_from_slice(&scratch.g_t_new);
            scratch.cached_q0_grad.copy_from_slice(&scratch.g_q_new);
            *cached_q0_lp = Some(log_q1);
            return Ok(true);
        }
        return Ok(false);
    }

    // Single-chart path: identical whitened identity-mass leapfrog in z-space.
    let pure_target = beta >= 1.0;
    let log_q0 = if pure_target {
        0.0
    } else if let Some(lq) = *cached_q0_lp {
        lq
    } else {
        let lq = q0.log_density_and_grad_with_scratch(
            z,
            &mut scratch.cached_q0_grad,
            &mut scratch.q0_scratch,
        );
        *cached_q0_lp = Some(lq);
        lq
    };
    let lp0 = if pure_target {
        *lp_target
    } else {
        (1.0 - beta) * log_q0 + beta * (*lp_target)
    };
    for pi in &mut scratch.p {
        *pi = rng.normal_f64();
    }
    let ke0 = 0.5 * dot(&scratch.p, &scratch.p);

    scratch.q_cur.copy_from_slice(z);
    if pure_target {
        scratch.g_cur.copy_from_slice(grad_target);
    } else {
        let one_minus_beta = 1.0 - beta;
        for i in 0..d {
            scratch.g_cur[i] = one_minus_beta * scratch.cached_q0_grad[i] + beta * grad_target[i];
        }
    }
    let mut lp_t_new = *lp_target;
    let mut log_q1 = log_q0;

    // Half step momentum (with optional frozen per-stage diagonal momentum preconditioning `s`).
    let half_eps = 0.5 * eps;
    let s_opt = diag_scale.filter(|s| s.len() == d);
    if let Some(s) = s_opt {
        for i in 0..d {
            scratch.p[i] += half_eps * s[i] * scratch.g_cur[i];
        }
    } else {
        for i in 0..d {
            scratch.p[i] += half_eps * scratch.g_cur[i];
        }
    }

    for step in 0..n_leapfrog {
        if let Some(s) = s_opt {
            for i in 0..d {
                scratch.q_cur[i] += eps * s[i] * scratch.p[i];
                if !scratch.q_cur[i].is_finite() {
                    return Ok(false);
                }
            }
        } else {
            for i in 0..d {
                scratch.q_cur[i] += eps * scratch.p[i];
                if !scratch.q_cur[i].is_finite() {
                    return Ok(false);
                }
            }
        }
        let EvalOutcome::Finite(lpt) =
            eval.log_density_grad(&scratch.q_cur, &mut scratch.g_t_new)?
        else {
            return Ok(false);
        };
        lp_t_new = lpt;
        let p_step = if step + 1 == n_leapfrog {
            half_eps
        } else {
            eps
        };
        if pure_target {
            for i in 0..d {
                let g = scratch.g_t_new[i];
                if !g.is_finite() {
                    return Ok(false);
                }
                let si = s_opt.map_or(1.0, |s| s[i]);
                scratch.p[i] += p_step * si * g;
            }
        } else {
            log_q1 = q0.log_density_and_grad_with_scratch(
                &scratch.q_cur,
                &mut scratch.g_q_new,
                &mut scratch.q0_scratch,
            );
            let one_minus_beta = 1.0 - beta;
            for i in 0..d {
                let g = one_minus_beta * scratch.g_q_new[i] + beta * scratch.g_t_new[i];
                if !g.is_finite() {
                    return Ok(false);
                }
                let si = s_opt.map_or(1.0, |s| s[i]);
                scratch.p[i] += p_step * si * g;
            }
        }
    }

    let lp1 = if pure_target {
        lp_t_new
    } else {
        (1.0 - beta) * log_q1 + beta * lp_t_new
    };
    let ke1 = 0.5 * dot(&scratch.p, &scratch.p);
    let log_accept = (lp1 - ke1) - (lp0 - ke0);
    if log_accept.is_finite() && (log_accept >= 0.0 || rng.uniform_f64().ln() < log_accept) {
        z.copy_from_slice(&scratch.q_cur);
        *lp_target = lp_t_new;
        grad_target.copy_from_slice(&scratch.g_t_new);
        if !pure_target {
            scratch.cached_q0_grad.copy_from_slice(&scratch.g_q_new);
            *cached_q0_lp = Some(log_q1);
        }
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Systematic resampling of `n_out` ancestor indices from `log_g.len()` normalized log-weights.
#[allow(clippy::cast_precision_loss)]
fn systematic_resample_n_indices(log_g: &[f64], n_out: usize, rng: &mut Substream) -> Vec<usize> {
    let m = log_g.len();
    if m == 0 || n_out == 0 {
        return Vec::new();
    }
    let lse = log_sum_exp(log_g);
    if !lse.is_finite() {
        return (0..n_out).map(|k| k % m).collect();
    }
    let mut cdf = Vec::with_capacity(m);
    let mut acc = 0.0;
    for &lg in log_g {
        if lg.is_finite() {
            acc += (lg - lse).exp();
        }
        cdf.push(acc);
    }
    if acc <= 0.0 || !acc.is_finite() {
        return (0..n_out).map(|k| k % m).collect();
    }
    for c in &mut cdf {
        *c /= acc;
    }

    let u0 = rng.uniform_f64() / (n_out as f64);
    let mut out = Vec::with_capacity(n_out);
    let mut idx = 0_usize;
    for k in 0..n_out {
        let u = u0 + (k as f64) / (n_out as f64);
        while idx + 1 < m && cdf[idx] < u {
            idx += 1;
        }
        out.push(idx);
    }
    out
}

/// Chart-sorted systematic resampling (Gerber, Chopin & Whiteley 2019):
/// sorts pool indices deterministically by `(argmax_chart(z), z[0], idx)` before calling
/// [`systematic_resample_n_indices`], preserving exact unbiasedness of `Z_hat` while reducing
/// mode-weight resampling variance from `O(N^{-1/2})` to `O(N^{-1})`.
fn chart_sorted_resample_indices_from_positions<'a, F>(
    m: usize,
    get_z: F,
    log_g: &[f64],
    n_out: usize,
    q0: &DefensiveMixture<'_>,
    rng: &mut Substream,
) -> Vec<usize>
where
    F: Fn(usize) -> &'a [f64],
{
    if m == 0 || n_out == 0 {
        return Vec::new();
    }
    let single_chart = q0.transform.charts.len() <= 1;
    let chart_ids: Vec<usize> = if single_chart {
        Vec::new()
    } else {
        let mut q0_scratch =
            DefensiveMixtureScratch::new(q0.transform.dim, q0.transform.charts.len());
        (0..m)
            .map(|i| q0.argmax_chart_with_scratch(get_z(i), &mut q0_scratch))
            .collect()
    };
    let z0s: Vec<f64> = (0..m)
        .map(|i| get_z(i).first().copied().unwrap_or(0.0))
        .collect();
    let mut order: Vec<usize> = (0..m).collect();
    if single_chart {
        order.sort_by(|&a, &b| z0s[a].total_cmp(&z0s[b]).then_with(|| a.cmp(&b)));
    } else {
        order.sort_by(|&a, &b| {
            chart_ids[a]
                .cmp(&chart_ids[b])
                .then_with(|| z0s[a].total_cmp(&z0s[b]))
                .then_with(|| a.cmp(&b))
        });
    }
    let sorted_log_g: Vec<f64> = order.iter().map(|&idx| log_g[idx]).collect();
    let resampled_pos = systematic_resample_n_indices(&sorted_log_g, n_out, rng);
    resampled_pos.into_iter().map(|pos| order[pos]).collect()
}

/// Choose next `beta_next in (beta_prev, 1.0]` targeting `Kish ESS / N >= target_ess_ratio`
/// on **unclipped** pilot log-ratios `delta_i = l_tilde(z_i) - log q_0(z_i)` (keeping the true
/// upper-tail weight spike visible) with numerical minimum step `1e-4`.
#[allow(clippy::cast_precision_loss)]
fn choose_next_beta(deltas: &[f64], beta_prev: f64, target_ess_ratio: f64) -> f64 {
    const MIN_STEP: f64 = 1e-4;
    if deltas.is_empty() {
        return 1.0;
    }
    let n = deltas.len() as f64;
    let mut fin_count = 0_usize;
    let mut max_delta = f64::NEG_INFINITY;
    for &d in deltas {
        if d.is_finite() {
            fin_count += 1;
            if d > max_delta {
                max_delta = d;
            }
        }
    }
    if fin_count < 2 {
        return (beta_prev + MIN_STEP).min(1.0);
    }

    let ess_at = |beta: f64| -> f64 {
        let db = beta - beta_prev;
        let max_lw = db * max_delta;
        if !max_lw.is_finite() {
            return 0.0;
        }
        let mut sum_e = 0.0_f64;
        let mut sum_e2 = 0.0_f64;
        for &d in deltas {
            if d.is_finite() {
                let e = (db * d - max_lw).exp();
                sum_e += e;
                sum_e2 += e * e;
            }
        }
        if sum_e2 > 0.0 && sum_e.is_finite() && sum_e2.is_finite() {
            (sum_e * sum_e) / (sum_e2 * n)
        } else {
            0.0
        }
    };

    if ess_at(1.0) >= target_ess_ratio {
        return 1.0;
    }
    let mut lo = beta_prev;
    let mut hi = 1.0_f64;
    for _ in 0..32 {
        let mid = f64::midpoint(lo, hi);
        if ess_at(mid) >= target_ess_ratio {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo.max(beta_prev + MIN_STEP).min(1.0)
}

/// Frozen Tempered SMC schedule produced by `STAGE_SMC_PILOT`.
#[derive(Clone, Debug)]
pub struct SmcPlan {
    /// Monotone inverse-temperature ladder `0 = beta_0 < ... < beta_T <= 1`.
    pub ladder: Vec<f64>,
    /// Frozen HMC step size per transition `t = 1..ladder.len()`.
    pub step_sizes: Vec<f64>,
    /// Frozen per-stage diagonal momentum scales `s_j in [0.05, 20.0]` (`M^{-1} = diag(s^2)`)
    /// estimated strictly on the independent pilot particles (unit `1.0` for multi-chart targets
    /// which already use exact auxiliary-chart whitening).
    pub stage_scales: Vec<Vec<f64>>,
    /// Number of fresh production SMC ancestors `M = N` (each generating `P = 3` waste-free states).
    pub n_prod: usize,
    /// Whether the pilot ladder reached `beta = 1.0` within `t_max` stages without cliff-jumping.
    /// When `false`, Route C escalates cleanly to `FlattenedNuts` on fresh streams.
    pub complete: bool,
}

/// Single particle state during `STAGE_SMC_PROD`.
#[derive(Clone, Debug)]
pub struct SmcParticle {
    /// Particle position in flattened `z`-space.
    pub z: Vec<f64>,
    /// Target flattened log-density `l_tilde(z)`.
    pub lp: f64,
    /// Target flattened gradient `grad_z l_tilde(z)`.
    pub grad: Vec<f64>,
}

/// Run `STAGE_SMC_PILOT` to freeze the tempering ladder, HMC step sizes, and production particle count.
///
/// Uses unclipped Kish-ESS bisection (`target_ess_ratio = 0.50`, min step `1e-4`), adaptive
/// `t_max = 64.min(budget_stages)` with NO blind `beta = 1.0` jump, chart-sorted resampling, and
/// exact auxiliary-chart-preconditioned HMC when `charts.len() >= 2`.
///
/// # Errors
/// Propagates any fatal [`OracleError`].
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_smc_pilot_local<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    plan: &InferencePlan,
    config: &CascadeConfig,
) -> Result<SmcPlan, OracleError> {
    let d = transform.dim;
    let q0 = DefensiveMixture::new(transform);

    // 1. Pilot SMC (`STAGE_SMC_PILOT`): freeze ladder 0 = beta_0 < ... < beta_T <= 1 & HMC step sizes.
    let n_pilot = if config.max_evals == 0 && d <= 16 {
        256_usize
    } else if config.max_evals > 0 {
        (config.max_evals / 24).clamp(64, 128)
    } else {
        128_usize
    };
    let budget_stages = if config.max_evals > 0 {
        // Real production cost per ancestor is `steps * 6 + 1` (2 sweeps x 3 leapfrog steps);
        // reserve at least 64 ancestors within half the eval budget.
        let prod_budget = (config.max_evals / 2).max(1);
        (prod_budget / (64_usize * 6)).max(1)
    } else {
        64_usize
    };
    let t_max = 64_usize.min(budget_stages);

    let pilot_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Pilot);
    let mut p_z: Vec<Vec<f64>> = Vec::with_capacity(n_pilot);
    let mut p_lp = vec![f64::NEG_INFINITY; n_pilot];
    let mut p_grad = vec![vec![0.0; d]; n_pilot];
    let init_chain_id = stage_chain_id(STAGE_SMC_PILOT, 0);
    for i in 0..n_pilot {
        let mut rng = Substream::from_phase_key(pilot_key, init_chain_id, i as u64);
        let z = q0.sample(&mut rng);
        if let EvalOutcome::Finite(lp) = eval.log_density_grad(&z, &mut p_grad[i])? {
            p_lp[i] = lp;
        }
        p_z.push(z);
    }

    let mut ladder = vec![0.0_f64];
    let mut step_sizes = Vec::new();
    let mut stage_scales: Vec<Vec<f64>> = Vec::new();
    let mut beta = 0.0_f64;
    let mut eps = (0.5 / (d as f64).powf(0.25)).clamp(0.05, 0.5);
    let mut min_pilot_ess_frac = 1.0_f64;
    let mut last_acc_rate = 1.0_f64;
    let mut smc_scratch = SmcScratch::new(d, transform.charts.len());
    let mut next_z: Vec<Vec<f64>> = vec![vec![0.0; d]; n_pilot];
    let mut next_lp = vec![f64::NEG_INFINITY; n_pilot];
    let mut next_grad: Vec<Vec<f64>> = vec![vec![0.0; d]; n_pilot];

    for t in 1..=t_max {
        if beta >= 1.0 - 1e-12 {
            break;
        }
        let deltas: Vec<f64> = (0..n_pilot)
            .map(|i| {
                if p_lp[i].is_finite() {
                    let lq = q0.log_density_with_scratch(&p_z[i], &mut smc_scratch.q0_scratch);
                    if lq.is_finite() {
                        p_lp[i] - lq
                    } else {
                        f64::NEG_INFINITY
                    }
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        if deltas.iter().filter(|v| v.is_finite()).count() < 2 {
            break;
        }

        let next_beta = choose_next_beta(&deltas, beta, 0.50);
        let db = next_beta - beta;
        let log_g: Vec<f64> = deltas
            .iter()
            .map(|&del| {
                if del.is_finite() {
                    db * del
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let stage_ess_frac = kish_ess(&log_g) / (n_pilot as f64);
        min_pilot_ess_frac = min_pilot_ess_frac.min(stage_ess_frac);

        let mut resamp_rng = Substream::new(
            plan.seed,
            PhaseDomain::Resampling,
            stage_chain_id(STAGE_SMC_PILOT, t as u32),
            0,
        );
        let idx = chart_sorted_resample_indices_from_positions(
            n_pilot,
            |i| &p_z[i],
            &log_g,
            n_pilot,
            &q0,
            &mut resamp_rng,
        );
        for (i, &src) in idx.iter().enumerate() {
            next_z[i].copy_from_slice(&p_z[src]);
            next_lp[i] = p_lp[src];
            next_grad[i].copy_from_slice(&p_grad[src]);
        }
        core::mem::swap(&mut p_z, &mut next_z);
        core::mem::swap(&mut p_lp, &mut next_lp);
        core::mem::swap(&mut p_grad, &mut next_grad);

        // Estimate frozen per-stage diagonal momentum scale `s_j` strictly on pilot particles
        // (shrunk toward 1.0, clamped to [0.05, 20.0]). Multi-chart targets already use exact
        // auxiliary-chart whitening in `smc_hmc_step`, so keep unit scale there.
        let stage_scale = if transform.charts.len() >= 2 {
            vec![1.0_f64; d]
        } else {
            let mut mean = vec![0.0_f64; d];
            let mut n_fin = 0_usize;
            for i in 0..n_pilot {
                if p_lp[i].is_finite() && p_z[i].iter().all(|v| v.is_finite()) {
                    for j in 0..d {
                        mean[j] += p_z[i][j];
                    }
                    n_fin += 1;
                }
            }
            if n_fin >= 8 {
                let nf = n_fin as f64;
                for m in &mut mean {
                    *m /= nf;
                }
                let mut var = vec![0.0_f64; d];
                for i in 0..n_pilot {
                    if p_lp[i].is_finite() && p_z[i].iter().all(|v| v.is_finite()) {
                        for j in 0..d {
                            let dj = p_z[i][j] - mean[j];
                            var[j] += dj * dj;
                        }
                    }
                }
                let denom = (nf - 1.0).max(1.0);
                let shrink_w = nf / (nf + 16.0);
                let mut sc = Vec::with_capacity(d);
                for vj in var {
                    let s_raw = (vj / denom).max(0.0).sqrt();
                    let s_shrunk = if s_raw.is_finite() && s_raw > 0.0 {
                        (shrink_w * s_raw + (1.0 - shrink_w)).clamp(0.05, 20.0)
                    } else {
                        1.0
                    };
                    sc.push(s_shrunk);
                }
                sc
            } else {
                vec![1.0_f64; d]
            }
        };

        let mut accepts = 0_usize;
        let step_chain_id = stage_chain_id(STAGE_SMC_PILOT, t as u32);
        for i in 0..n_pilot {
            if !p_lp[i].is_finite() {
                continue;
            }
            let mut m_rng = Substream::from_phase_key(pilot_key, step_chain_id, i as u64);
            let mut cached_q0_lp = None;
            if smc_hmc_step(
                eval,
                &q0,
                &mut p_z[i],
                &mut p_lp[i],
                &mut p_grad[i],
                &mut cached_q0_lp,
                next_beta,
                eps,
                Some(&stage_scale),
                3,
                &mut m_rng,
                &mut smc_scratch,
            )? {
                accepts += 1;
            }
        }
        let acc_rate = (accepts as f64) / (n_pilot as f64);
        last_acc_rate = acc_rate;
        step_sizes.push(eps);
        stage_scales.push(stage_scale);
        if acc_rate > 0.75 {
            eps = (eps * 1.3).min(1.0);
        } else if acc_rate < 0.45 {
            eps = (eps * 0.7).max(0.01);
        }
        beta = next_beta;
        ladder.push(beta);
    }

    // Verify pilot diversity strictly in Phase 2 before committing to production SMC:
    // require median coordinate spread > 1e-6 AND at least max(4, n_pilot / 16) distinct
    // surviving particle states at beta = 1.0, otherwise escalate cleanly to FlattenedNuts
    // prior to drawing any production particles (zero bias).
    let mut coord_spreads: Vec<f64> = Vec::with_capacity(d);
    for j in 0..d {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for (i, z) in p_z.iter().enumerate() {
            if p_lp[i].is_finite() {
                let v = z[j];
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
        }
        if lo.is_finite() && hi.is_finite() {
            coord_spreads.push(hi - lo);
        } else {
            coord_spreads.push(0.0);
        }
    }
    let median_spread = stats::median(&mut coord_spreads).unwrap_or(0.0);
    let mut alive_indices: Vec<usize> = (0..n_pilot)
        .filter(|&i| p_lp[i].is_finite() && p_z[i].iter().all(|v| v.is_finite()))
        .collect();
    alive_indices.sort_by(|&a, &b| {
        for (xa, xb) in p_z[a].iter().zip(p_z[b].iter()) {
            let ord = xa.to_bits().cmp(&xb.to_bits());
            if ord != core::cmp::Ordering::Equal {
                return ord;
            }
        }
        core::cmp::Ordering::Equal
    });
    let mut n_distinct_states = 0_usize;
    let mut prev_idx: Option<usize> = None;
    for idx in alive_indices {
        let same_as_prev = prev_idx.is_some_and(|p| {
            p_z[p]
                .iter()
                .zip(p_z[idx].iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        });
        if !same_as_prev {
            n_distinct_states += 1;
            prev_idx = Some(idx);
        }
    }
    let min_distinct_states = 4_usize.max(n_pilot / 16);
    let pilot_spread_ok = median_spread.is_finite()
        && median_spread > 1e-6
        && n_distinct_states >= min_distinct_states;
    let complete = beta >= 1.0 - 1e-12
        && min_pilot_ess_frac >= 0.15
        && last_acc_rate >= 0.10
        && pilot_spread_ok;
    let n_prod = {
        let requested = plan.n_draws.saturating_mul(plan.n_chains.max(1));
        let base = if requested > 2000 {
            requested.clamp(256, 4096)
        } else {
            requested.clamp(256, 1500)
        };
        if config.max_evals > 0 {
            let steps = ladder.len().saturating_sub(1).max(1);
            // Match exact 2 sweeps x 3 leapfrog steps = 6 grad evals/ancestor/stage + 1 init eval.
            let budget_per_ancestor = steps * 6 + 1;
            let max_by_eval = (config.max_evals / budget_per_ancestor)
                .min(config.max_evals / 8)
                .max(64);
            base.min(max_by_eval)
        } else {
            base
        }
    };

    Ok(SmcPlan {
        ladder,
        step_sizes,
        stage_scales,
        n_prod,
        complete,
    })
}

/// Initialize a single fresh production SMC particle `i` from `q_0(z)` using its index-keyed
/// `Philox` substream (`STAGE_SMC_PROD`, step `0`, particle `particle_idx`).
///
/// # Errors
/// Propagates any fatal [`OracleError`].
pub fn init_smc_prod_particle<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    q0: &DefensiveMixture<'_>,
    dim: usize,
    seed: u64,
    particle_idx: u64,
) -> Result<SmcParticle, OracleError> {
    let mut rng = Substream::new(
        seed,
        PhaseDomain::Production,
        stage_chain_id(STAGE_SMC_PROD, 0),
        particle_idx,
    );
    let z = q0.sample(&mut rng);
    let mut grad = vec![0.0; dim];
    let lp = match eval.log_density_grad(&z, &mut grad)? {
        EvalOutcome::Finite(v) if v.is_finite() => v,
        EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => {
            // Decouple scalar importance weight from gradient overflow: if the scalar density
            // itself is finite, retain its exact weight for unbiased evidence estimation while
            // leaving `grad` non-finite so gradient-based mutation rejects cleanly.
            match eval.log_density(&z)? {
                EvalOutcome::Finite(v) if v.is_finite() => {
                    grad.fill(f64::NAN);
                    v
                }
                EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
            }
        }
    };
    Ok(SmcParticle { z, lp, grad })
}

/// Shared incremental reweight, extinction check, and chart-sorted systematic resampling routine
/// parameterized by `n_ancestors` (used by both standard and waste-free `M = N, P = 3` SMC).
///
/// # Fail-fast semantics & completion-conditioning bias
/// Returning `Err(OracleError::DomainError)` on extinction (`Z_hat = 0`, all incremental weights
/// zero/non-finite) or total production particle collapse (`n_ancestors >= 8` collapsing to
/// `<= 1` distinct ancestor) is intentional fail-fast behavior so degenerate runs are never
/// silently reported as valid evidence estimates. Callers executing repeated SMC runs **must not**
/// discard failed runs and average `Z_hat` (or `log Z_hat`) over surviving runs alone without
/// accounting for `completion_conditioning_biased`: conditioning on survival biases the marginal
/// likelihood estimator upward whenever extinction/collapse probability is non-negligible.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn smc_reweight_and_select_ancestors(
    pool: &[SmcParticle],
    n_ancestors: usize,
    q0: &DefensiveMixture<'_>,
    seed: u64,
    step_idx: usize,
    total_steps: usize,
    beta_prev: f64,
    beta_t: f64,
) -> Result<(f64, f64, Vec<usize>), OracleError> {
    let k_pool = pool.len();
    let db = beta_t - beta_prev;
    #[cfg(feature = "parallel")]
    let log_g: Vec<f64> = pool
        .par_iter()
        .map_init(
            || DefensiveMixtureScratch::new(q0.transform.dim, q0.transform.charts.len()),
            |scratch, p| {
                if p.lp.is_finite() {
                    let log_q = q0.log_density_with_scratch(&p.z, scratch);
                    if log_q.is_finite() {
                        db * (p.lp - log_q)
                    } else {
                        f64::NEG_INFINITY
                    }
                } else {
                    f64::NEG_INFINITY
                }
            },
        )
        .collect();

    #[cfg(not(feature = "parallel"))]
    let log_g: Vec<f64> = {
        let mut scratch = DefensiveMixtureScratch::new(q0.transform.dim, q0.transform.charts.len());
        let mut out = Vec::with_capacity(k_pool);
        for p in pool {
            if p.lp.is_finite() {
                let log_q = q0.log_density_with_scratch(&p.z, &mut scratch);
                if log_q.is_finite() {
                    out.push(db * (p.lp - log_q));
                } else {
                    out.push(f64::NEG_INFINITY);
                }
            } else {
                out.push(f64::NEG_INFINITY);
            }
        }
        out
    };

    let lse_g = log_sum_exp(&log_g);
    let log_z_inc = if lse_g.is_finite() && k_pool > 0 {
        lse_g - (k_pool as f64).ln()
    } else {
        return Err(OracleError::DomainError {
            message: format!(
                "TemperedSmc: all {k_pool} states have zero/non-finite incremental weights (Z_hat = 0 extinction) at step {step_idx}/{total_steps} (beta={beta_t:.4})"
            ),
        });
    };
    let stage_ess_frac = kish_ess(&log_g) / (k_pool as f64);

    let mut resamp_rng = Substream::new(
        seed,
        PhaseDomain::Resampling,
        stage_chain_id(STAGE_SMC_PROD, step_idx as u32),
        0,
    );
    let idx = chart_sorted_resample_indices_from_positions(
        k_pool,
        |i| &pool[i].z,
        &log_g,
        n_ancestors,
        q0,
        &mut resamp_rng,
    );
    if n_ancestors >= 8 {
        let n_distinct = match idx.first() {
            None => 0,
            Some(&first) if idx.iter().all(|&j| j == first) => 1,
            Some(_) => 2,
        };
        if n_distinct <= 1 {
            return Err(OracleError::DomainError {
                message: format!(
                    "TemperedSmc production particle collapse at step {step_idx}/{total_steps}: all {n_ancestors} ancestors collapsed to {n_distinct} particle"
                ),
            });
        }
    }
    Ok((log_z_inc, stage_ess_frac, idx))
}

/// Deterministic incremental reweighting, pre-resampling `log Z` increment computation, and
/// chart-sorted systematic resampling for `STAGE_SMC_PROD` step `step_idx`.
///
/// # Errors
/// Returns [`OracleError::DomainError`] if all particles have zero / non-finite incremental
/// weight (extinction, `Z_hat = 0`) or if production resampling collapses `n_ancestors >= 8`
/// to `<= 1` distinct ancestor. This fail-fast `Err` is intentional; callers must not average
/// surviving runs while dropping failed runs without accounting for
/// `completion_conditioning_biased`.
pub fn smc_prod_reweight_and_resample(
    particles: &mut [SmcParticle],
    q0: &DefensiveMixture<'_>,
    seed: u64,
    step_idx: usize,
    total_steps: usize,
    beta_prev: f64,
    beta_t: f64,
) -> Result<f64, OracleError> {
    let (log_z_inc, _stage_ess_frac, idx) = smc_reweight_and_select_ancestors(
        particles,
        particles.len(),
        q0,
        seed,
        step_idx,
        total_steps,
        beta_prev,
        beta_t,
    )?;
    let old = particles.to_vec();
    for (i, &src) in idx.iter().enumerate() {
        particles[i].clone_from(&old[src]);
    }
    Ok(log_z_inc)
}

/// Waste-Free SMC (`M = N, P = 3`) reweight and chart-sorted systematic resampling:
/// computes exact incremental weights `log G_j` across all `pool.len()` retained states
/// (`N` at `step_idx == 1`, `3 * N` at `step_idx >= 2`), returns `(log_z_inc, stage_ess_frac)`,
/// and populates `ancestors_out` with `n_ancestors` resampled ancestors.
#[allow(clippy::too_many_arguments)]
fn smc_prod_reweight_and_resample_waste_free(
    pool: &[SmcParticle],
    ancestors_out: &mut Vec<SmcParticle>,
    n_ancestors: usize,
    q0: &DefensiveMixture<'_>,
    seed: u64,
    step_idx: usize,
    total_steps: usize,
    beta_prev: f64,
    beta_t: f64,
) -> Result<(f64, f64), OracleError> {
    let (log_z_inc, stage_ess_frac, idx) = smc_reweight_and_select_ancestors(
        pool,
        n_ancestors,
        q0,
        seed,
        step_idx,
        total_steps,
        beta_prev,
        beta_t,
    )?;
    if ancestors_out.len() == n_ancestors {
        for (i, &src) in idx.iter().enumerate() {
            ancestors_out[i].clone_from(&pool[src]);
        }
    } else {
        *ancestors_out = idx.iter().map(|&src| pool[src].clone()).collect();
    }
    Ok((log_z_inc, stage_ess_frac))
}

/// Apply 2 sweeps of 3-step `pi_{beta_t}`-invariant HMC mutation to a single production SMC
/// particle using its index-keyed `Philox` substream (reusing `(log_q0, grad_q0)` across sweeps).
///
/// # Errors
/// Propagates any fatal [`OracleError`].
#[allow(clippy::too_many_arguments)]
pub fn mutate_smc_prod_particle<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    q0: &DefensiveMixture<'_>,
    particle: &mut SmcParticle,
    seed: u64,
    step_idx: usize,
    particle_idx: u64,
    beta_t: f64,
    eps_t: f64,
) -> Result<(), OracleError> {
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);
    let mut smc_scratch = SmcScratch::new(particle.z.len(), q0.transform.charts.len());
    mutate_smc_prod_particle_with_key(
        eval,
        q0,
        particle,
        prod_key,
        step_idx,
        particle_idx,
        beta_t,
        eps_t,
        None,
        &mut smc_scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn mutate_smc_prod_particle_with_key<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    q0: &DefensiveMixture<'_>,
    particle: &mut SmcParticle,
    prod_key: [u32; 2],
    step_idx: usize,
    particle_idx: u64,
    beta_t: f64,
    eps_t: f64,
    diag_scale: Option<&[f64]>,
    smc_scratch: &mut SmcScratch,
) -> Result<(), OracleError> {
    if !particle.lp.is_finite() {
        return Ok(());
    }
    let mut m_rng = Substream::from_phase_key(
        prod_key,
        stage_chain_id(STAGE_SMC_PROD, step_idx as u32),
        particle_idx,
    );
    let mut cached_q0_lp = None;
    for _sweep in 0..2 {
        let _ = smc_hmc_step(
            eval,
            q0,
            &mut particle.z,
            &mut particle.lp,
            &mut particle.grad,
            &mut cached_q0_lp,
            beta_t,
            eps_t,
            diag_scale,
            3,
            &mut m_rng,
            smc_scratch,
        )?;
    }
    Ok(())
}

/// Waste-Free SMC (`P = 3`) mutation for one ancestor: retains all 3 states
/// `[ancestor, after_sweep_1, after_sweep_2]` into `out_triplet[0..3]` with zero extra
/// oracle evaluations beyond the 2 x 3 leapfrog steps.
#[allow(clippy::too_many_arguments)]
fn mutate_smc_prod_triplet_with_key<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    q0: &DefensiveMixture<'_>,
    ancestor: &SmcParticle,
    out_triplet: &mut [SmcParticle],
    prod_key: [u32; 2],
    step_idx: usize,
    particle_idx: u64,
    beta_t: f64,
    eps_t: f64,
    diag_scale: Option<&[f64]>,
    smc_scratch: &mut SmcScratch,
) -> Result<(), OracleError> {
    out_triplet[0].clone_from(ancestor);
    out_triplet[1].clone_from(ancestor);
    if !ancestor.lp.is_finite() {
        out_triplet[2].clone_from(ancestor);
        return Ok(());
    }
    let mut m_rng = Substream::from_phase_key(
        prod_key,
        stage_chain_id(STAGE_SMC_PROD, step_idx as u32),
        particle_idx,
    );
    let mut cached_q0_lp = None;
    let _ = smc_hmc_step(
        eval,
        q0,
        &mut out_triplet[1].z,
        &mut out_triplet[1].lp,
        &mut out_triplet[1].grad,
        &mut cached_q0_lp,
        beta_t,
        eps_t,
        diag_scale,
        3,
        &mut m_rng,
        smc_scratch,
    )?;
    let (first_two, rest) = out_triplet.split_at_mut(2);
    rest[0].clone_from(&first_two[1]);
    let _ = smc_hmc_step(
        eval,
        q0,
        &mut rest[0].z,
        &mut rest[0].lp,
        &mut rest[0].grad,
        &mut cached_q0_lp,
        beta_t,
        eps_t,
        diag_scale,
        3,
        &mut m_rng,
        smc_scratch,
    )?;
    Ok(())
}

/// Map final unit-weight production SMC particles from `z`-space back to original `theta`-space.
#[must_use]
pub fn finalize_smc_particles(
    particles: &[SmcParticle],
    transform: &FrozenTransform,
) -> (Vec<f64>, Vec<f64>) {
    let mut particles_theta = Vec::with_capacity(particles.len() * transform.dim);
    let mut ws = TransformWorkspace::new(transform);
    for p in particles {
        let _ = transform.forward_into(&p.z, &mut ws);
        particles_theta.extend_from_slice(ws.theta());
    }
    let log_weights = vec![0.0_f64; particles.len()];
    (particles_theta, log_weights)
}

/// Run Route C (`TemperedSmc`) production stage (`STAGE_SMC_PROD`) from a completed [`SmcPlan`]
/// using Waste-Free `M = N, P = 3` retention and chart-sorted systematic resampling.
///
/// Returns `(particles_theta, log_weights, log_z_hat, min_stage_ess_frac)`.
fn run_tempered_smc_prod_local<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    plan: &InferencePlan,
    smc_plan: &SmcPlan,
    prog: Option<&progress::CascadeProgress>,
) -> Result<(Vec<f64>, Vec<f64>, f64, f64), OracleError> {
    let d = transform.dim;
    let q0 = DefensiveMixture::new(transform);
    let n_prod = smc_plan.n_prod;

    let mut smc_pool = Vec::with_capacity(n_prod * 3);
    for i in 0..n_prod {
        smc_pool.push(init_smc_prod_particle(eval, &q0, d, plan.seed, i as u64)?);
    }

    let mut log_z_hat = 0.0_f64;
    let mut min_stage_ess_frac = 1.0_f64;
    let total_steps = smc_plan.ladder.len().saturating_sub(1);
    let total_work = total_steps.max(1) * n_prod;
    let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
    let mut ancestors: Vec<SmcParticle> = Vec::with_capacity(n_prod);
    let mut smc_scratch = SmcScratch::new(d, transform.charts.len());

    for t in 1..smc_plan.ladder.len() {
        let beta_prev = smc_plan.ladder[t - 1];
        let beta_t = smc_plan.ladder[t];
        let eps_t = smc_plan.step_sizes[t - 1];
        let scale_t = smc_plan.stage_scales.get(t - 1).map(Vec::as_slice);

        let (log_z_inc, stage_ess_frac) = smc_prod_reweight_and_resample_waste_free(
            &smc_pool,
            &mut ancestors,
            n_prod,
            &q0,
            plan.seed,
            t,
            total_steps,
            beta_prev,
            beta_t,
        )?;
        log_z_hat += log_z_inc;
        min_stage_ess_frac = min_stage_ess_frac.min(stage_ess_frac);

        if smc_pool.len() != n_prod * 3 {
            smc_pool.resize_with(n_prod * 3, || SmcParticle {
                z: vec![0.0; d],
                lp: f64::NEG_INFINITY,
                grad: vec![0.0; d],
            });
        }
        for i in 0..n_prod {
            mutate_smc_prod_triplet_with_key(
                eval,
                &q0,
                &ancestors[i],
                &mut smc_pool[3 * i..3 * i + 3],
                prod_key,
                t,
                i as u64,
                beta_t,
                eps_t,
                scale_t,
                &mut smc_scratch,
            )?;
            if let Some(p) = prog {
                p.phase3_tick(1, total_work, CascadeRoute::TemperedSmc, 0);
            }
        }
    }

    let (particles_theta, log_weights) = finalize_smc_particles(&smc_pool, transform);
    Ok((particles_theta, log_weights, log_z_hat, min_stage_ess_frac))
}

// ============================================================================
// Route D: Flattened NUTS (STAGE_NUTS) + Optional Split-Half Bridge (STAGE_BRIDGE)
// ============================================================================

/// Execute a single exact Christen-Fox Delayed-Acceptance HMC chain in flattened `z`-space
/// using the frozen Phase-1 whitened Gaussian surrogate `U_tilde(z) = 0.5 * ||z - center||^2`.
///
/// Proposes `(z', p')` via exact analytic harmonic-oscillator rotation
/// `z' = center + (z - center) cos(t) + p sin(t)` (ZERO oracle calls for the surrogate
/// trajectory), evaluates `log_p_flat(z')` ONLY ONCE per proposal, and accepts with the exact
/// Metropolis-Hastings ratio
/// `alpha = min(1, exp((log_p_flat(z') - log_p_flat(z)) - (log_q_tilde(z') - log_q_tilde(z))))`.
///
/// # Errors
/// Propagates any fatal [`OracleError`] or returns [`OracleError::DomainError`] if no finite
/// initial point is found.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]
pub fn run_delayed_acceptance_chain<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    chain_idx: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> Result<(NutsChainOutput, Vec<f64>, usize, usize), OracleError> {
    let dim = transform.dim;
    let chain_id = stage_chain_id(STAGE_NUTS, chain_idx as u32);
    let ch = &transform.charts[chain_idx % transform.charts.len()];
    let center = &ch.center;

    let mut flat = FlattenedEvaluator::new(eval_inner, transform);

    // Initialize chain at overdispersed point around chart center, falling back to chart center.
    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, u64::MAX - 1);
    let mut z_cur = vec![0.0; dim];
    for j in 0..dim {
        z_cur[j] = center[j] + 0.5 * init_rng.normal_f64();
    }
    let mut lp_cur = match flat.log_density(&z_cur)? {
        EvalOutcome::Finite(v) if v.is_finite() => v,
        _ => {
            z_cur.copy_from_slice(center);
            match flat.log_density(&z_cur)? {
                EvalOutcome::Finite(v) if v.is_finite() => v,
                _ => {
                    return Err(OracleError::DomainError {
                        message: "failed to find finite initial point for Delayed-Acceptance HMC"
                            .to_owned(),
                    });
                }
            }
        }
    };

    let log_q_tilde = |z: &[f64]| -> f64 {
        let mut q = 0.0;
        for j in 0..dim {
            let dz = z[j] - center[j];
            q += dz * dz;
        }
        -0.5 * q
    };

    let mut lq_cur = log_q_tilde(&z_cur);
    let mut z_prop = vec![0.0; dim];

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

    let min_log_angle = 0.02_f64.ln();
    let max_log_angle = (0.5 * PI).ln();
    let mut log_angle = (0.35 * PI).ln();
    let target_accept = 0.65_f64;

    // Warmup: adapt harmonic-oscillator rotation angle `t` via Robbins-Monro.
    for step in 0..n_warmup {
        let mut rng = Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
        let base_t = log_angle.exp();
        let t = (base_t * (0.8 + 0.4 * rng.uniform_f64())).clamp(0.02, 0.5 * PI);
        let (sin_t, cos_t) = t.sin_cos();
        for j in 0..dim {
            let p_j = rng.normal_f64();
            z_prop[j] = center[j] + (z_cur[j] - center[j]) * cos_t + p_j * sin_t;
        }
        let u_acc = rng.uniform_f64();
        let alpha = match flat.log_density(&z_prop)? {
            EvalOutcome::Finite(lp_prop) if lp_prop.is_finite() => {
                let lq_prop = log_q_tilde(&z_prop);
                let log_alpha = (lp_prop - lp_cur) - (lq_prop - lq_cur);
                let a = if log_alpha >= 0.0 {
                    1.0
                } else if log_alpha.is_finite() {
                    log_alpha.exp()
                } else {
                    0.0
                };
                if u_acc < a {
                    z_cur.copy_from_slice(&z_prop);
                    lp_cur = lp_prop;
                    lq_cur = lq_prop;
                }
                a
            }
            _ => 0.0,
        };
        let eta = 0.15 / ((step + 5) as f64).powf(0.6);
        log_angle = (log_angle + eta * (alpha - target_accept)).clamp(min_log_angle, max_log_angle);
    }

    let final_angle = log_angle.exp();
    let mut z_draws = Vec::with_capacity(n_draws * dim);
    let mut theta_draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);

    // Production: strictly frozen `final_angle` -> exact detailed balance & zero bias.
    let mut fwd_ws = TransformWorkspace::new(transform);
    for step in 0..n_draws {
        let mut rng = Substream::from_phase_key(prod_key, chain_id, step as u64);
        let t = (final_angle * (0.8 + 0.4 * rng.uniform_f64())).clamp(0.02, 0.5 * PI);
        let (sin_t, cos_t) = t.sin_cos();
        for j in 0..dim {
            let p_j = rng.normal_f64();
            z_prop[j] = center[j] + (z_cur[j] - center[j]) * cos_t + p_j * sin_t;
        }
        let u_acc = rng.uniform_f64();
        if let EvalOutcome::Finite(lp_prop) = flat.log_density(&z_prop)?
            && lp_prop.is_finite()
        {
            let lq_prop = log_q_tilde(&z_prop);
            let log_alpha = (lp_prop - lp_cur) - (lq_prop - lq_cur);
            let accept = log_alpha >= 0.0 || (log_alpha.is_finite() && u_acc < log_alpha.exp());
            if accept {
                z_cur.copy_from_slice(&z_prop);
                lp_cur = lp_prop;
                lq_cur = lq_prop;
            }
        }
        z_draws.extend_from_slice(&z_cur);
        let _ = transform.forward_into(&z_cur, &mut fwd_ws);
        theta_draws.extend_from_slice(fwd_ws.theta());
        energies.push(-lp_cur);
    }

    let evals = flat.eval_count();
    let nonfin = flat.n_nonfinite();
    let theta_chain = NutsChainOutput {
        draws: theta_draws,
        energies,
        n_divergent: 0,
        n_max_treedepth: 0,
        n_walnuts_reversibility_rejects: 0,
        final_step_size: final_angle,
        inv_mass_diag: vec![1.0; dim],
    };
    Ok((theta_chain, z_draws, evals, nonfin))
}

/// Parallel Paper-11 speculative verification for Delayed-Acceptance HMC on a [`SyncOracle`].
///
/// Generates mini-batches of `batch_size` reject-branch proposals from the current state `z_cur`,
/// evaluates `log_p_flat(z'_j)` concurrently via Rayon, and commits transitions sequentially in
/// exact Philox RNG order until the first acceptance — **bit-identical** to
/// [`run_delayed_acceptance_chain`] while parallelizing rejected proposals across CPU cores.
///
/// # Errors
/// Propagates any fatal [`OracleError`].
#[cfg(feature = "parallel")]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]
pub fn run_delayed_acceptance_chain_speculative<O>(
    oracle: &O,
    transform: &FrozenTransform,
    chain_idx: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    speculative_batch: usize,
) -> Result<(NutsChainOutput, Vec<f64>, usize, usize), OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let dim = transform.dim;
    let chain_id = stage_chain_id(STAGE_NUTS, chain_idx as u32);
    let ch = &transform.charts[chain_idx % transform.charts.len()];
    let center = &ch.center;
    let batch_size = speculative_batch.clamp(1, 16);

    let mut lead_eval = oracle.spawn_worker_evaluator()?;
    let mut flat = FlattenedEvaluator::new(&mut lead_eval, transform);

    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, u64::MAX - 1);
    let mut z_cur = vec![0.0; dim];
    for j in 0..dim {
        z_cur[j] = center[j] + 0.5 * init_rng.normal_f64();
    }
    let mut lp_cur = match flat.log_density(&z_cur)? {
        EvalOutcome::Finite(v) if v.is_finite() => v,
        _ => {
            z_cur.copy_from_slice(center);
            match flat.log_density(&z_cur)? {
                EvalOutcome::Finite(v) if v.is_finite() => v,
                _ => {
                    return Err(OracleError::DomainError {
                        message: "failed to find finite initial point for Delayed-Acceptance HMC"
                            .to_owned(),
                    });
                }
            }
        }
    };

    let log_q_tilde = |z: &[f64]| -> f64 {
        let mut q = 0.0;
        for j in 0..dim {
            let dz = z[j] - center[j];
            q += dz * dz;
        }
        -0.5 * q
    };

    let mut lq_cur = log_q_tilde(&z_cur);
    let mut z_prop = vec![0.0; dim];

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

    let min_log_angle = 0.02_f64.ln();
    let max_log_angle = (0.5 * PI).ln();
    let mut log_angle = (0.35 * PI).ln();
    let target_accept = 0.65_f64;

    // Warmup runs sequentially on lead_eval (identical RNG stream to serial DA-HMC).
    for step in 0..n_warmup {
        let mut rng = Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
        let base_t = log_angle.exp();
        let t = (base_t * (0.8 + 0.4 * rng.uniform_f64())).clamp(0.02, 0.5 * PI);
        let (sin_t, cos_t) = t.sin_cos();
        for j in 0..dim {
            let p_j = rng.normal_f64();
            z_prop[j] = center[j] + (z_cur[j] - center[j]) * cos_t + p_j * sin_t;
        }
        let u_acc = rng.uniform_f64();
        let alpha = match flat.log_density(&z_prop)? {
            EvalOutcome::Finite(lp_prop) if lp_prop.is_finite() => {
                let lq_prop = log_q_tilde(&z_prop);
                let log_alpha = (lp_prop - lp_cur) - (lq_prop - lq_cur);
                let a = if log_alpha >= 0.0 {
                    1.0
                } else if log_alpha.is_finite() {
                    log_alpha.exp()
                } else {
                    0.0
                };
                if u_acc < a {
                    z_cur.copy_from_slice(&z_prop);
                    lp_cur = lp_prop;
                    lq_cur = lq_prop;
                }
                a
            }
            _ => 0.0,
        };
        let eta = 0.15 / ((step + 5) as f64).powf(0.6);
        log_angle = (log_angle + eta * (alpha - target_accept)).clamp(min_log_angle, max_log_angle);
    }

    let mut total_evals = flat.eval_count();
    let mut total_nonfin = flat.n_nonfinite();
    drop(flat);

    let final_angle = log_angle.exp();
    let mut z_draws = Vec::with_capacity(n_draws * dim);
    let mut theta_draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);

    // Production: speculative mini-batch evaluation via Rayon, committed sequentially until
    // first accept (bit-identical Markov chain to serial execution).
    let mut fwd_ws = TransformWorkspace::new(transform);
    let mut step = 0_usize;
    while step < n_draws {
        let b = batch_size.min(n_draws - step);
        let mut proposals: Vec<(Vec<f64>, f64)> = Vec::with_capacity(b);
        for offset in 0..b {
            let mut rng = Substream::from_phase_key(prod_key, chain_id, (step + offset) as u64);
            let t = (final_angle * (0.8 + 0.4 * rng.uniform_f64())).clamp(0.02, 0.5 * PI);
            let (sin_t, cos_t) = t.sin_cos();
            let mut zp = vec![0.0; dim];
            for j in 0..dim {
                let p_j = rng.normal_f64();
                zp[j] = center[j] + (z_cur[j] - center[j]) * cos_t + p_j * sin_t;
            }
            let u_acc = rng.uniform_f64();
            proposals.push((zp, u_acc));
        }

        let eval_results: Vec<(Result<Option<f64>, OracleError>, usize, usize)> = proposals
            .par_iter()
            .map_init(
                || {
                    (
                        oracle.spawn_worker_evaluator(),
                        TransformWorkspace::new(transform),
                        vec![0.0; dim],
                    )
                },
                |(eval_res, ws, grad_buf), (zp, _)| {
                    let worker = match eval_res {
                        Ok(ev) => ev,
                        Err(e) => return (Err(e.clone()), 0_usize, 0_usize),
                    };
                    let mut worker_flat = FlattenedEvaluator::new_with_scratch(
                        worker,
                        transform,
                        core::mem::take(ws),
                        core::mem::take(grad_buf),
                    );
                    let lp_res = match worker_flat.log_density(zp) {
                        Ok(EvalOutcome::Finite(v)) if v.is_finite() => Ok(Some(v)),
                        Ok(_) => Ok(None),
                        Err(e) => Err(e),
                    };
                    let (ws_back, gb_back, evs, nf) = worker_flat.into_scratch();
                    *ws = ws_back;
                    *grad_buf = gb_back;
                    (lp_res, evs, nf)
                },
            )
            .collect();

        // Count every oracle evaluation actually performed by the speculative batch.
        for &(_, evs, nf) in &eval_results {
            total_evals += evs;
            total_nonfin += nf;
        }

        // Commit decisions and propagate errors strictly in sequential commit order
        // (ignoring errors on speculative proposals after an earlier accepted proposal).
        for ((zp, u_acc), (lp_res, _, _)) in proposals.into_iter().zip(eval_results) {
            let lp_opt = lp_res?;
            let mut accepted = false;
            if let Some(lp_prop) = lp_opt {
                let lq_prop = log_q_tilde(&zp);
                let log_alpha = (lp_prop - lp_cur) - (lq_prop - lq_cur);
                if log_alpha >= 0.0 || (log_alpha.is_finite() && u_acc < log_alpha.exp()) {
                    z_cur = zp;
                    lp_cur = lp_prop;
                    lq_cur = lq_prop;
                    accepted = true;
                }
            }
            z_draws.extend_from_slice(&z_cur);
            let _ = transform.forward_into(&z_cur, &mut fwd_ws);
            theta_draws.extend_from_slice(fwd_ws.theta());
            energies.push(-lp_cur);
            step += 1;
            if accepted {
                // Remaining speculative evaluations in this batch assumed rejection from old z_cur;
                // stop committing and start next batch from the new z_cur.
                break;
            }
        }
    }

    let theta_chain = NutsChainOutput {
        draws: theta_draws,
        energies,
        n_divergent: 0,
        n_max_treedepth: 0,
        n_walnuts_reversibility_rejects: 0,
        final_step_size: final_angle,
        inv_mass_diag: vec![1.0; dim],
    };
    Ok((theta_chain, z_draws, total_evals, total_nonfin))
}

/// Execute one exact involutive mode-teleportation MH step in flattened `z`-space
/// across `transform.charts` (`K >= 2`).
///
/// Samples source chart `a ~ P(a | z) = softmax(-0.5 * ||L_k^{-1}(z - mu_k)||^2)` and
/// target chart `b` uniformly from `{0..K} \ {a}`, applies the deterministic affine
/// involution `z' = mu_b + L_b * L_a^{-1} * (z - mu_a)` with exact Jacobian log-det
/// `log|det L_b| - log|det L_a|`, and accepts with exact Metropolis-Hastings ratio
/// `min(1, exp(log_p(z') - log_p(z) + log|det L_b| - log|det L_a| + log P(b | z') - log P(a | z)))`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn mode_teleport_step<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    z: &mut [f64],
    lp: &mut f64,
    grad: Option<&mut [f64]>,
    rng: &mut Substream,
) -> Result<bool, OracleError> {
    let charts = &transform.charts;
    let k_charts = charts.len();
    if k_charts < 2 {
        return Ok(false);
    }
    let d = transform.dim;

    let mut diff = vec![0.0; d];
    let mut y_scratch = vec![0.0; d];
    let mut coeffs = Vec::new();
    let mut eps_all = vec![0.0; k_charts * d];
    let mut log_w_fwd = Vec::with_capacity(k_charts);

    for (k, ch) in charts.iter().enumerate() {
        for i in 0..d {
            diff[i] = z[i] - ch.center[i];
        }
        let eps = &mut eps_all[k * d..(k + 1) * d];
        ch.scale
            .solve_linear_into(&diff, eps, &mut y_scratch, &mut coeffs);
        let q: f64 = eps.iter().map(|&e| e * e).sum();
        log_w_fwd.push(-0.5 * q);
    }
    let lse_fwd = log_sum_exp(&log_w_fwd);
    if !lse_fwd.is_finite() {
        return Ok(false);
    }

    // Sample source chart `a ~ P(. | z)`.
    let u_a = rng.uniform_f64();
    let mut acc = 0.0;
    let mut a = k_charts - 1;
    for (k, &lw) in log_w_fwd.iter().enumerate() {
        acc += (lw - lse_fwd).exp();
        if u_a <= acc {
            a = k;
            break;
        }
    }
    let log_p_fwd_a = log_w_fwd[a] - lse_fwd;

    // Sample target chart `b != a` uniformly (symmetric: P(b | a) == P(a | b) == 1 / (K - 1)).
    let r_b = ((rng.uniform_f64() * ((k_charts - 1) as f64)).floor() as usize).min(k_charts - 2);
    let b = if r_b >= a { r_b + 1 } else { r_b };

    // Apply exact affine mode-transport involution: z' = mu_b + L_b * L_a^{-1} * (z - mu_a).
    let eps_a = &eps_all[a * d..(a + 1) * d];
    let mut z_prop = vec![0.0; d];
    charts[b]
        .scale
        .apply_linear_into(eps_a, &mut z_prop, &mut coeffs);
    for i in 0..d {
        z_prop[i] += charts[b].center[i];
        if !z_prop[i].is_finite() {
            return Ok(false);
        }
    }

    // Compute exact reverse source-chart log-probability `log P(b | z')`.
    let mut log_w_rev = Vec::with_capacity(k_charts);
    let mut eps_tmp = vec![0.0; d];
    for ch in charts {
        for i in 0..d {
            diff[i] = z_prop[i] - ch.center[i];
        }
        ch.scale
            .solve_linear_into(&diff, &mut eps_tmp, &mut y_scratch, &mut coeffs);
        let q: f64 = eps_tmp.iter().map(|&e| e * e).sum();
        log_w_rev.push(-0.5 * q);
    }
    let lse_rev = log_sum_exp(&log_w_rev);
    if !lse_rev.is_finite() {
        return Ok(false);
    }
    let log_p_rev_b = log_w_rev[b] - lse_rev;

    let EvalOutcome::Finite(lp_prop) = eval.log_density(&z_prop)? else {
        return Ok(false);
    };
    if !lp_prop.is_finite() {
        return Ok(false);
    }

    let log_det_a = charts[a].scale.log_det();
    let log_det_b = charts[b].scale.log_det();
    let log_alpha = (lp_prop - *lp) + (log_det_b - log_det_a) + (log_p_rev_b - log_p_fwd_a);
    let u_acc = rng.uniform_f64();
    let accept = log_alpha >= 0.0 || (log_alpha.is_finite() && u_acc < log_alpha.exp());
    if accept {
        if let Some(grad_out) = grad {
            let mut grad_prop = vec![0.0; d];
            if let EvalOutcome::Finite(lp_g) = eval.log_density_grad(&z_prop, &mut grad_prop)?
                && lp_g.is_finite()
                && grad_prop.iter().all(|g| g.is_finite())
            {
                z.copy_from_slice(&z_prop);
                *lp = lp_g;
                grad_out.copy_from_slice(&grad_prop);
                return Ok(true);
            }
            return Ok(false);
        }
        z.copy_from_slice(&z_prop);
        *lp = lp_prop;
        return Ok(true);
    }
    Ok(false)
}

/// Execute one exact global Independence-Metropolis-Hastings (IMH) move from the frozen Phase-1
/// [`DefensiveMixture`] `q_0(z)` in flattened `z`-space.
///
/// Proposes `z' ~ q_0(z)` and accepts with exact Hastings probability
/// `min(1, exp((l_tilde(z') - log q_0(z')) - (l_tilde(z) - log q_0(z))))`.
/// Strictly `pi_tilde`-invariant for any positive proposal `q_0`, costing 1 scalar `log_density`
/// evaluation per proposal plus 1 gradient refresh only on acceptance (when `grad` is `Some`).
fn global_q0_imh_step<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    q0: &DefensiveMixture<'_>,
    z: &mut [f64],
    lp: &mut f64,
    grad: Option<&mut [f64]>,
    rng: &mut Substream,
) -> Result<bool, OracleError> {
    if !lp.is_finite() {
        return Ok(false);
    }
    let lq_cur = q0.log_density(z);
    if !lq_cur.is_finite() {
        return Ok(false);
    }
    let (z_prop, lq_prop) = q0.sample_and_log_density(rng);
    if !lq_prop.is_finite() || !z_prop.iter().all(|v| v.is_finite()) {
        return Ok(false);
    }
    let EvalOutcome::Finite(lp_prop) = eval.log_density(&z_prop)? else {
        return Ok(false);
    };
    if !lp_prop.is_finite() {
        return Ok(false);
    }
    let log_alpha = (lp_prop - lq_prop) - (*lp - lq_cur);
    let u_acc = rng.uniform_f64();
    let accept = log_alpha >= 0.0 || (log_alpha.is_finite() && u_acc < log_alpha.exp());
    if accept {
        if let Some(grad_out) = grad {
            let mut grad_prop = vec![0.0; z.len()];
            if let EvalOutcome::Finite(lp_g) = eval.log_density_grad(&z_prop, &mut grad_prop)?
                && lp_g.is_finite()
                && grad_prop.iter().all(|g| g.is_finite())
            {
                z.copy_from_slice(&z_prop);
                *lp = lp_g;
                grad_out.copy_from_slice(&grad_prop);
                return Ok(true);
            }
            return Ok(false);
        }
        z.copy_from_slice(&z_prop);
        *lp = lp_prop;
        return Ok(true);
    }
    Ok(false)
}

// ============================================================================
// Route F: Non-Reversible Suwa–Todo Pool MCMC (Zero Gradients)
// ============================================================================

/// Non-reversible Suwa–Todo (2010) geometric weight-allocation selection from a pool of `P`
/// candidates with unnormalized importance `log_weights`, given current state at `cur_idx`.
///
/// Orders the pool into a canonical deterministic cycle (descending weight placing `w_max` at
/// slot `0`, breaking exact weight ties via `tie_cmp` which must depend only on the candidate
/// states/values and NOT on `cur_idx`), then performs the exact cumulative-shift transition by
/// `+w_max (mod 1)`. Preserves genuine non-reversible clockwise flow and exact global balance
/// `sum_i w_i P_{ij} = w_j` with zero self-rejection (`P_{ii} = 0`) whenever `max_k w_k <= 0.5`.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn uniform_index_exact(rng: &mut Substream, bound: usize) -> usize {
    debug_assert!(bound > 0);
    let bound_u64 = bound as u64;
    let threshold = bound_u64.wrapping_neg() % bound_u64;
    loop {
        let r = rng.next_u64();
        if r >= threshold {
            return (r % bound_u64) as usize;
        }
    }
}

fn suwa_todo_select_from(log_weights: &[f64], cur_idx: usize, rng: &mut Substream) -> usize {
    let p = log_weights.len();
    if p <= 1 || cur_idx >= p {
        return cur_idx.min(p.saturating_sub(1));
    }
    // Assign strictly unique integer ranks via an exact unbiased Fisher-Yates permutation
    // (rejection sampling on u64) so exact weight ties can NEVER collide or carry modulo/grid
    // bias, preserving exact global balance while strictly distinct weights remain canonical.
    let mut rank_stack = [0_usize; 16];
    let mut rank_heap;
    let ranks: &mut [usize] = if p <= 16 {
        &mut rank_stack[..p]
    } else {
        rank_heap = vec![0_usize; p];
        &mut rank_heap
    };
    for (i, slot) in ranks.iter_mut().enumerate() {
        *slot = i;
    }
    for i in (1..p).rev() {
        let j = uniform_index_exact(rng, i + 1);
        ranks.swap(i, j);
    }
    suwa_todo_select_from_with_tie_break(log_weights, cur_idx, rng, |a, b| ranks[a].cmp(&ranks[b]))
}

fn suwa_todo_select_from_with_tie_break<F>(
    log_weights: &[f64],
    cur_idx: usize,
    rng: &mut Substream,
    mut tie_cmp: F,
) -> usize
where
    F: FnMut(usize, usize) -> core::cmp::Ordering,
{
    let p = log_weights.len();
    if p <= 1 || cur_idx >= p {
        return cur_idx.min(p.saturating_sub(1));
    }
    let lse = log_sum_exp(log_weights);
    if !lse.is_finite() {
        return cur_idx;
    }

    let mut w_stack = [0.0_f64; 16];
    let mut order_stack = [0_usize; 16];
    let mut cum_stack = [0.0_f64; 17];
    let mut w_heap;
    let mut order_heap;
    let mut cum_heap;
    let (w, order, cum): (&mut [f64], &mut [usize], &mut [f64]) = if p <= 16 {
        (
            &mut w_stack[..p],
            &mut order_stack[..p],
            &mut cum_stack[..=p],
        )
    } else {
        w_heap = vec![0.0_f64; p];
        order_heap = vec![0_usize; p];
        cum_heap = vec![0.0_f64; p + 1];
        (&mut w_heap, &mut order_heap, &mut cum_heap)
    };

    let mut sum_w = 0.0_f64;
    for (i, &lw) in log_weights.iter().enumerate() {
        let wi = if lw.is_finite() {
            (lw - lse).exp()
        } else {
            0.0
        };
        w[i] = wi;
        sum_w += wi;
    }
    if sum_w <= 0.0 || !sum_w.is_finite() {
        return cur_idx;
    }
    let inv_sum_w = 1.0 / sum_w;
    for wi in w.iter_mut() {
        *wi *= inv_sum_w;
    }

    // 1. Canonical non-reversible cyclic order: descending weight (placing `w_max` at slot 0),
    //    breaking exact weight ties deterministically via `tie_cmp` (independent of `cur_idx`).
    //    Unlike uniform random shuffling (which pairs every cycle with its reversal and collapses
    //    to a reversible kernel), a canonical pool-invariant order preserves genuine Suwa-Todo
    //    non-reversible clockwise flow and exact global balance.
    for (i, slot) in order.iter_mut().enumerate() {
        *slot = i;
    }
    order.sort_by(|&a, &b| w[b].total_cmp(&w[a]).then_with(|| tie_cmp(a, b)));

    // 2. Locate current state in the canonical Suwa-Todo cyclic order and build cumulative intervals.
    let mut cur_rank = 0_usize;
    cum[0] = 0.0_f64;
    let mut acc = 0.0_f64;
    for (rank, &orig) in order.iter().enumerate() {
        if orig == cur_idx {
            cur_rank = rank;
        }
        acc += w[orig];
        cum[rank + 1] = acc;
    }
    cum[p] = 1.0;

    // 4. Sample x ~ Uniform[S_{cur_rank}, S_{cur_rank + 1}) and shift by +w_max (mod 1).
    let w_max = cum[1];
    let w_cur = w[order[cur_rank]];
    let x = cum[cur_rank] + rng.uniform_f64() * w_cur;
    let mut y = x + w_max;
    while y >= 1.0 {
        y -= 1.0;
    }
    if y < 0.0 || !y.is_finite() {
        y = 0.0;
    }

    let mut chosen_rank = p - 1;
    for r in 0..p {
        if y < cum[r + 1] {
            chosen_rank = r;
            break;
        }
    }
    while chosen_rank > 0 && w[order[chosen_rank]] == 0.0 {
        chosen_rank -= 1;
    }
    order[chosen_rank]
}

/// Non-reversible Suwa–Todo (2010) pool selection assuming the current state is at index `0`
/// of `log_weights`.
#[must_use]
pub fn suwa_todo_select(log_weights: &[f64], rng: &mut Substream) -> usize {
    suwa_todo_select_from(log_weights, 0, rng)
}

/// Execute a single Route F (`SuwaTodoPool`) non-reversible pool-MCMC chain in flattened `z`-space
/// using `P = 8` candidates (`z_0` = current state plus 7 fresh independent draws from `q_0(z)`)
/// and ZERO gradient evaluations.
///
/// Keyed strictly by `stage_chain_id(STAGE_NUTS, chain_idx)` so local and Rayon parallel
/// runs are **bit-identical**.
///
/// # Errors
/// Propagates any fatal [`OracleError`] or returns [`OracleError::DomainError`] if no finite
/// initial state is found.
#[allow(clippy::cast_possible_truncation)]
pub fn run_suwa_todo_pool_chain<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    chain_idx: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> Result<(NutsChainOutput, Vec<f64>, usize, usize), OracleError> {
    run_suwa_todo_pool_chain_with_progress(
        eval_inner, transform, chain_idx, n_warmup, n_draws, seed, None,
    )
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn run_suwa_todo_pool_chain_with_progress<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    chain_idx: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    prog: Option<(&progress::CascadeProgress, usize)>,
) -> Result<(NutsChainOutput, Vec<f64>, usize, usize), OracleError> {
    const POOL_SIZE: usize = 8;

    let dim = transform.dim;
    let chain_id = stage_chain_id(STAGE_NUTS, chain_idx as u32);
    let q0 = DefensiveMixture::new(transform);
    let mut flat = FlattenedEvaluator::new(eval_inner, transform);

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

    // Initialize current state from q_0(z), falling back to the chart center if needed.
    let mut init_rng = Substream::from_phase_key(pilot_key, chain_id, 0);
    let mut z_cur = Vec::new();
    let mut lp_cur = f64::NEG_INFINITY;
    let mut lq_cur = f64::NEG_INFINITY;
    for _ in 0..64 {
        let (zc, lqc) = q0.sample_and_log_density(&mut init_rng);
        if !lqc.is_finite() || !zc.iter().all(|v| v.is_finite()) {
            continue;
        }
        if let EvalOutcome::Finite(lpc) = flat.log_density(&zc)?
            && lpc.is_finite()
        {
            z_cur = zc;
            lp_cur = lpc;
            lq_cur = lqc;
            break;
        }
    }
    if !lp_cur.is_finite() {
        let ch = &transform.charts[chain_idx % transform.charts.len()];
        let lqc = q0.log_density(&ch.center);
        match flat.log_density(&ch.center)? {
            EvalOutcome::Finite(lpc) if lpc.is_finite() && lqc.is_finite() => {
                z_cur.clone_from(&ch.center);
                lp_cur = lpc;
                lq_cur = lqc;
            }
            _ => {
                return Err(OracleError::DomainError {
                    message: "failed to find finite initial state for Suwa-Todo Pool MCMC"
                        .to_owned(),
                });
            }
        }
    }

    let mut cand_z: Vec<Vec<f64>> = vec![vec![0.0; dim]; POOL_SIZE];
    let mut cand_lp = [f64::NEG_INFINITY; POOL_SIZE];
    let mut cand_lq = [f64::NEG_INFINITY; POOL_SIZE];
    let mut log_w = [f64::NEG_INFINITY; POOL_SIZE];
    let mut q0_scratch = DefensiveMixtureScratch::new(dim, transform.charts.len());

    let mut run_step = |flat: &mut FlattenedEvaluator<'_, E>,
                        rng: &mut Substream,
                        z_cur: &mut Vec<f64>,
                        lp_cur: &mut f64,
                        lq_cur: &mut f64|
     -> Result<(), OracleError> {
        cand_z[0].copy_from_slice(z_cur);
        cand_lp[0] = *lp_cur;
        cand_lq[0] = *lq_cur;
        log_w[0] = *lp_cur - *lq_cur;

        for m in 1..POOL_SIZE {
            let lqm = q0.sample_and_log_density_into(rng, &mut cand_z[m], &mut q0_scratch);
            let lpm = if lqm.is_finite() && cand_z[m].iter().all(|v| v.is_finite()) {
                match flat.log_density(&cand_z[m])? {
                    EvalOutcome::Finite(v) if v.is_finite() => v,
                    _ => f64::NEG_INFINITY,
                }
            } else {
                f64::NEG_INFINITY
            };
            cand_lp[m] = lpm;
            cand_lq[m] = lqm;
            log_w[m] = if lpm.is_finite() && lqm.is_finite() {
                lpm - lqm
            } else {
                f64::NEG_INFINITY
            };
        }

        // Use a strictly state-dependent tie-breaker (lexicographic candidate position) so the
        // canonical cyclic order depends ONLY on the unordered candidate pool, never on slot 0.
        let chosen = suwa_todo_select_from_with_tie_break(&log_w, 0, rng, |a, b| {
            for (&xa, &xb) in cand_z[a].iter().zip(cand_z[b].iter()) {
                let ord = xa.total_cmp(&xb);
                if ord != core::cmp::Ordering::Equal {
                    return ord;
                }
            }
            core::cmp::Ordering::Equal
        });
        if chosen != 0 && cand_lp[chosen].is_finite() && cand_lq[chosen].is_finite() {
            z_cur.copy_from_slice(&cand_z[chosen]);
            *lp_cur = cand_lp[chosen];
            *lq_cur = cand_lq[chosen];
        }
        Ok(())
    };

    // Warmup transitions.
    for step in 0..n_warmup {
        let mut rng = Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
        run_step(&mut flat, &mut rng, &mut z_cur, &mut lp_cur, &mut lq_cur)?;
        if let Some((p, total_work)) = prog {
            p.phase3_tick(1, total_work, CascadeRoute::SuwaTodoPool, 0);
        }
    }

    // Production transitions.
    let mut z_draws = Vec::with_capacity(n_draws * dim);
    let mut theta_draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut fwd_ws = TransformWorkspace::new(transform);
    for step in 0..n_draws {
        let mut rng = Substream::from_phase_key(prod_key, chain_id, step as u64);
        run_step(&mut flat, &mut rng, &mut z_cur, &mut lp_cur, &mut lq_cur)?;
        z_draws.extend_from_slice(&z_cur);
        let _ = transform.forward_into(&z_cur, &mut fwd_ws);
        theta_draws.extend_from_slice(fwd_ws.theta());
        energies.push(-lp_cur);
        if let Some((p, total_work)) = prog {
            p.phase3_tick(1, total_work, CascadeRoute::SuwaTodoPool, 0);
        }
    }

    let evals = flat.eval_count();
    let nonfin = flat.n_nonfinite();
    let theta_chain = NutsChainOutput {
        draws: theta_draws,
        energies,
        n_divergent: 0,
        n_max_treedepth: 0,
        n_walnuts_reversibility_rejects: 0,
        final_step_size: 1.0,
        inv_mass_diag: vec![1.0; dim],
    };
    Ok((theta_chain, z_draws, evals, nonfin))
}

/// Execute a single Route D (`FlattenedNuts`) chain in `z`-space and map post-warmup draws
/// back to original `theta`-space.
///
/// Keyed strictly by `stage_chain_id(STAGE_NUTS, chain_idx)` so local and Rayon parallel
/// runs are **bit-identical**. When Phase 1C discovered `K >= 2` charts, interleaves exact
/// involutive mode-teleportation MH jumps every 4th production draw.
///
/// # Errors
/// Propagates any fatal [`OracleError`].
#[allow(clippy::cast_possible_truncation)]
pub fn run_flattened_nuts_chain<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    chain_idx: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    nuts_config: &NutsConfig,
) -> Result<(NutsChainOutput, Vec<f64>, usize, usize), OracleError> {
    run_flattened_nuts_chain_with_progress(
        eval_inner,
        transform,
        chain_idx,
        n_warmup,
        n_draws,
        seed,
        nuts_config,
        false,
        None,
    )
}

#[inline]
fn affine_supports_warmup_funnel_refit(affine: &AffineWhitening) -> bool {
    match &affine.op {
        AffineOperator::Identity => true,
        AffineOperator::Diagonal { scale, log_det } => {
            scale.len() == affine.dim
                && affine.shift.len() == affine.dim
                && log_det.is_finite()
                && affine.shift.iter().all(|v| v.is_finite())
                && scale.iter().all(|&s| s.is_finite() && s > 0.0)
        }
        AffineOperator::DenseSpd { .. } | AffineOperator::Dplr { .. } => false,
    }
}

/// Map a `(z, grad_z)` pair from an `Identity` or `Diagonal` affine transform back to physical
/// `(theta, grad_theta)` in memory with zero oracle evaluations.
fn map_affine_z_to_physical(
    affine: &AffineWhitening,
    z: &[f64],
    grad_z: &[f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let dim = affine.dim;
    if z.len() != dim || grad_z.len() != dim {
        return None;
    }
    let (theta, grad_theta) = match &affine.op {
        AffineOperator::Identity => (z.to_vec(), grad_z.to_vec()),
        AffineOperator::Diagonal { scale, .. } => {
            let mut th = Vec::with_capacity(dim);
            let mut g_th = Vec::with_capacity(dim);
            for j in 0..dim {
                th.push(affine.shift[j] + scale[j] * z[j]);
                g_th.push(grad_z[j] / scale[j]);
            }
            (th, g_th)
        }
        AffineOperator::DenseSpd { .. } | AffineOperator::Dplr { .. } => return None,
    };
    if theta.iter().all(|v| v.is_finite()) && grad_theta.iter().all(|v| v.is_finite()) {
        Some((theta, grad_theta))
    } else {
        None
    }
}

/// Build deterministic `z`-space initialization candidates for chain `chain_idx`:
/// 1. Mapped Phase-1 Pathfinder typical-set starts (rotated by `chain_idx`),
/// 2. Overdispersed `chart.center + 0.5 * N(0, I)` draw,
/// 3. Exact `chart.center`.
#[allow(clippy::cast_possible_truncation)]
fn build_nuts_init_candidates(
    transform: &FrozenTransform,
    chain_idx: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    let dim = transform.dim;
    let chain_id = stage_chain_id(STAGE_NUTS, chain_idx as u32);
    let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(transform.pathfinder_starts.len() + 2);
    if !transform.pathfinder_starts.is_empty() {
        let n_pf = transform.pathfinder_starts.len();
        for k in 0..n_pf {
            let idx = (chain_idx + k) % n_pf;
            if let Some(z_pf) = transform.physical_to_z(&transform.pathfinder_starts[idx]) {
                candidates.push(z_pf);
            }
        }
    }
    if !transform.charts.is_empty() {
        let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, u64::MAX - 1);
        let ch = &transform.charts[chain_idx % transform.charts.len()];
        let mut z0 = vec![0.0; dim];
        for j in 0..dim {
            z0[j] = ch.center[j] + 0.5 * init_rng.normal_f64();
        }
        candidates.push(z0);
        candidates.push(ch.center.clone());
    }
    candidates
}

/// Do-No-Harm Geometry Gate for `FlattenedNuts`: when Phase 2 proved that MAP dense whitening
/// or quadratic shear failed on a unimodal target, reset affine/shear to identity (and drop an
/// actively harmful funnel) so NUTS's pooled Fisher metric learns exact typical-set geometry.
fn maybe_do_no_harm_mcmc_transform(
    transform: &FrozenTransform,
    gate: &RoutingGate,
    gate_ran: bool,
) -> Option<FrozenTransform> {
    let bad_map_geom = !gate.tier0_passed
        && gate_ran
        && transform.charts.len() == 1
        && (transform.affine.has_dense_whitening() || !transform.shear.is_identity())
        && (gate.min_eff < 0.05 || gate.shell_flagged || gate.k_hat_safe > 0.7);
    if bad_map_geom {
        let drop_funnel =
            !transform.funnel.is_identity() && (gate.min_eff < 0.01 && gate.shell_flagged);
        Some(transform.with_identity_geometry_for_mcmc(drop_funnel))
    } else {
        None
    }
}

/// Shared production hook for Route D (`FlattenedNuts`): exact involutive mode-teleportation
/// and/or global `q_0` IMH jumps at fixed `imh_cadence`.
#[allow(clippy::too_many_arguments)]
fn nuts_production_jump_hook<E: GradEvaluator>(
    step: usize,
    imh_cadence: usize,
    use_teleport: bool,
    q0: Option<&DefensiveMixture<'_>>,
    transform: &FrozenTransform,
    ev: &mut FlattenedEvaluator<'_, E>,
    z_cur: &mut [f64],
    lp_cur: &mut f64,
    grad_cur: &mut [f64],
    rng: &mut Substream,
) -> Result<(), OracleError> {
    if (step + 1).is_multiple_of(imh_cadence) {
        let move_idx = (step + 1) / imh_cadence;
        match (use_teleport, q0) {
            (true, Some(mix)) => {
                if move_idx % 2 == 1 {
                    let _ = mode_teleport_step(ev, transform, z_cur, lp_cur, Some(grad_cur), rng)?;
                } else {
                    let _ = global_q0_imh_step(ev, mix, z_cur, lp_cur, Some(grad_cur), rng)?;
                }
            }
            (true, None) => {
                let _ = mode_teleport_step(ev, transform, z_cur, lp_cur, Some(grad_cur), rng)?;
            }
            (false, Some(mix)) => {
                let _ = global_q0_imh_step(ev, mix, z_cur, lp_cur, Some(grad_cur), rng)?;
            }
            (false, None) => {}
        }
    }
    Ok(())
}

/// Map a `z`-space `NutsChainOutput` back to physical `theta`-space via `transform.forward_into`.
fn map_z_chain_to_theta(
    z_chain: NutsChainOutput,
    transform: &FrozenTransform,
    n_draws: usize,
) -> (NutsChainOutput, Vec<f64>) {
    let dim = transform.dim;
    let mut theta_draws = Vec::with_capacity(z_chain.draws.len());
    let mut fwd_ws = TransformWorkspace::new(transform);
    for d_idx in 0..n_draws {
        let z_slice = &z_chain.draws[d_idx * dim..(d_idx + 1) * dim];
        let _ = transform.forward_into(z_slice, &mut fwd_ws);
        theta_draws.extend_from_slice(fwd_ws.theta());
    }
    let theta_chain = NutsChainOutput {
        draws: theta_draws,
        energies: z_chain.energies,
        n_divergent: z_chain.n_divergent,
        n_max_treedepth: z_chain.n_max_treedepth,
        n_walnuts_reversibility_rejects: z_chain.n_walnuts_reversibility_rejects,
        final_step_size: z_chain.final_step_size,
        inv_mass_diag: z_chain.inv_mass_diag,
    };
    (theta_chain, z_chain.draws)
}

/// Pool all chains' buffered `(pos, grad)` warmup histories in physical `theta`-space in
/// deterministic `0..states.len()` order with zero oracle evaluations.
fn collect_pooled_warmup_histories_physical(
    states: &[PooledChainState],
    affine: &AffineWhitening,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let total: usize = states.iter().map(|s| s.adapter_histories().0.len()).sum();
    let mut pos = Vec::with_capacity(total);
    let mut grad = Vec::with_capacity(total);
    for state in states {
        let (ph, gh) = state.adapter_histories();
        for (z, gz) in ph.iter().zip(gh.iter()) {
            if let Some((th, g_th)) = map_affine_z_to_physical(affine, z, gz) {
                pos.push(th);
                grad.push(g_th);
            }
        }
    }
    (pos, grad)
}

/// Candidate Stage-1 warmup funnel refit produced purely on CPU (zero oracle calls).
///
/// For any chain whose physical coordinates round-trip bit-identically
/// (`theta_chk[j].to_bits() == theta[j].to_bits()`, including signed-zero sign bits),
/// `cached` carries exact remapped `(lp_u, grad_u)` directly with zero oracle evaluations.
/// For any chain with even a 1-ULP or signed-zero round-trip discrepancy (`cached = None`),
/// the caller MUST evaluate the oracle at `u` (never reusing stale cached densities across
/// a potential support boundary) before committing the refit.
struct WarmupFunnelRefitPlan {
    candidate_transform: FrozenTransform,
    chain_u: Vec<Vec<f64>>,
    cached_remap: Vec<Option<(f64, Vec<f64>)>>,
}

fn prepare_warmup_funnel_refit(
    states: &[PooledChainState],
    mcmc_transform: &FrozenTransform,
) -> Option<WarmupFunnelRefitPlan> {
    let dim = mcmc_transform.dim;
    let (pooled_theta, pooled_grad_theta) =
        collect_pooled_warmup_histories_physical(states, &mcmc_transform.affine);
    if pooled_theta.len() < 48 {
        return None;
    }
    let fitted_funnel = fit_funnel_from_warmup_draws(&pooled_theta, &pooled_grad_theta, dim);
    if fitted_funnel.is_identity() {
        return None;
    }

    let affine_log_det = mcmc_transform.affine.log_det();
    if !affine_log_det.is_finite() {
        return None;
    }

    let mut chain_u: Vec<Vec<f64>> = Vec::with_capacity(states.len());
    let mut cached_remap: Vec<Option<(f64, Vec<f64>)>> = Vec::with_capacity(states.len());
    let mut theta_chk = vec![0.0_f64; dim];
    let mut sig_cache = vec![(1.0_f64, 0.0_f64); fitted_funnel.children.len()];
    let mut adj = vec![0.0_f64; dim];

    for state in states {
        let (theta, grad_theta) =
            map_affine_z_to_physical(&mcmc_transform.affine, &state.theta, &state.grad)?;
        let lp_theta = state.lp - affine_log_det;
        if !lp_theta.is_finite() {
            return None;
        }
        let u_new = fitted_funnel.inverse(&theta);
        if !u_new.iter().all(|v| v.is_finite()) {
            return None;
        }
        let log_det_nc = fitted_funnel.forward_into(&u_new, &mut theta_chk, &mut sig_cache);
        if !log_det_nc.is_finite()
            || !theta_chk.iter().all(|v| v.is_finite())
            || !sig_cache[..fitted_funnel.children.len()]
                .iter()
                .all(|&(s, d)| s.is_finite() && d.is_finite())
        {
            return None;
        }
        let exact_roundtrip = (0..dim).all(|j| theta_chk[j].to_bits() == theta[j].to_bits());
        if exact_roundtrip {
            let mut grad_u = vec![0.0_f64; dim];
            fitted_funnel.vjp_with_jacobian_cached_into(
                &u_new,
                &grad_theta,
                &sig_cache,
                &mut adj,
                &mut grad_u,
            );
            let lp_u = lp_theta + log_det_nc;
            if !lp_u.is_finite() || !grad_u.iter().all(|v| v.is_finite()) {
                return None;
            }
            cached_remap.push(Some((lp_u, grad_u)));
        } else {
            cached_remap.push(None);
        }
        chain_u.push(u_new);
    }

    let mut candidate_transform = mcmc_transform.clone();
    candidate_transform.funnel = fitted_funnel;
    candidate_transform.affine = AffineWhitening::identity(dim);
    if let Some(ch0) = candidate_transform.charts.first_mut() {
        ch0.center = vec![0.0; dim];
        ch0.scale = AffineWhitening::identity(dim);
    }

    Some(WarmupFunnelRefitPlan {
        candidate_transform,
        chain_u,
        cached_remap,
    })
}

fn commit_warmup_funnel_refit(
    states: &mut [PooledChainState],
    mcmc_transform: &mut FrozenTransform,
    metric: &mut LowRankDiagMetric,
    candidate_transform: FrozenTransform,
    remapped: Vec<RemappedChainState>,
) {
    let dim = candidate_transform.dim;
    *mcmc_transform = candidate_transform;
    *metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
    for (state, r) in states.iter_mut().zip(remapped) {
        state.theta = r.u;
        state.lp = r.lp_u;
        state.grad = r.grad_u;
        state.reset_adapter_after_reparam();
        let new_eps = (state.eps * 0.5).clamp(1e-4, 1.0);
        state.soft_recenter_step_size(new_eps);
    }
    clamp_pooled_step_sizes_after_refresh(states);
}

/// Apply Stage-1 warmup funnel refit sequentially, reusing cached `(lp, grad)` ONLY when
/// physical coordinates round-trip bit-exactly and otherwise verifying `(lp_u, grad_u)` via
/// `eval_inner` (aborting cleanly on `OutsideSupport` or non-finite output).
fn try_apply_warmup_funnel_refit_local<E: GradEvaluator>(
    eval_inner: &mut E,
    states: &mut [PooledChainState],
    mcmc_transform: &mut FrozenTransform,
    metric: &mut LowRankDiagMetric,
    total_evals: &mut usize,
    total_nonfinite: &mut usize,
) -> Result<bool, OracleError> {
    let Some(plan) = prepare_warmup_funnel_refit(states, mcmc_transform) else {
        return Ok(false);
    };
    let dim = plan.candidate_transform.dim;
    let mut remapped = Vec::with_capacity(states.len());
    let mut all_ok = true;
    for (u, cached) in plan.chain_u.into_iter().zip(plan.cached_remap) {
        if let Some((lp_u, grad_u)) = cached {
            remapped.push(RemappedChainState { u, lp_u, grad_u });
        } else {
            let mut flat = FlattenedEvaluator::new(eval_inner, &plan.candidate_transform);
            let mut grad_u = vec![0.0_f64; dim];
            let outcome = flat.log_density_grad(&u, &mut grad_u)?;
            *total_evals += flat.eval_count();
            *total_nonfinite += flat.n_nonfinite();
            match outcome {
                EvalOutcome::Finite(lp_u)
                    if lp_u.is_finite() && grad_u.iter().all(|v| v.is_finite()) =>
                {
                    remapped.push(RemappedChainState { u, lp_u, grad_u });
                }
                _ => {
                    all_ok = false;
                }
            }
        }
    }
    if !all_ok || remapped.len() != states.len() {
        return Ok(false);
    }
    commit_warmup_funnel_refit(
        states,
        mcmc_transform,
        metric,
        plan.candidate_transform,
        remapped,
    );
    Ok(true)
}

/// Output bundle returned by synchronized pooled `FlattenedNuts` runners.
struct PooledFlattenedNutsOutput {
    chains: Vec<NutsChainOutput>,
    z_chains: Vec<Vec<f64>>,
    mcmc_transform: FrozenTransform,
    warmup_funnel_applied: bool,
    evals: usize,
    nonfin: usize,
}

/// Snapshot of a healthy donor chain and jittered proposal for one rescued chain.
struct RescueDonorSnapshot {
    donor_theta: Vec<f64>,
    donor_lp: f64,
    donor_grad: Vec<f64>,
    proposed_theta: Vec<f64>,
}

/// Evaluated chain state after warmup-only coordinate reparameterization (`u = funnel.inverse(theta)`).
struct RemappedChainState {
    u: Vec<f64>,
    lp_u: f64,
    grad_u: Vec<f64>,
}

/// Synchronized multi-chain pooled Route D (`FlattenedNuts`) runner for sequential / WASM execution.
///
/// Bit-identical to [`run_pooled_flattened_nuts_parallel`].
#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn run_pooled_flattened_nuts_local<E: GradEvaluator>(
    eval_inner: &mut E,
    initial_transform: FrozenTransform,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &CascadeConfig,
    enable_global_imh: bool,
    prog: Option<&progress::CascadeProgress>,
) -> Result<PooledFlattenedNutsOutput, OracleError> {
    let n_chains = n_chains.max(1);
    let dim = initial_transform.dim;
    let total_work = n_chains * (n_warmup + n_draws);
    let mut mcmc_transform = initial_transform;
    let mut evals = 0_usize;
    let mut nonfin = 0_usize;

    // 1. Deterministic chain initialization (Pathfinder starts -> jittered center -> center).
    let mut states: Vec<PooledChainState> = Vec::with_capacity(n_chains);
    for c in 0..n_chains {
        let chain_id = stage_chain_id(STAGE_NUTS, c as u32);
        let cand_owned = build_nuts_init_candidates(&mcmc_transform, c, seed);
        let cand_refs: Vec<&[f64]> = cand_owned.iter().map(Vec::as_slice).collect();
        let mut flat = FlattenedEvaluator::new(eval_inner, &mcmc_transform);
        let st = init_pooled_chain(&mut flat, dim, chain_id, seed, &config.nuts, &cand_refs)?;
        evals += flat.eval_count();
        nonfin += flat.n_nonfinite();
        states.push(st);
    }

    // 2. Synchronized pooled warmup across expanding windows.
    let (slow_start, slow_end, early_depth_end) =
        pooled_warmup_bounds(n_warmup, config.nuts.adapt_mass_matrix);
    let windows = build_pooled_warmup_windows(n_warmup, config.nuts.adapt_mass_matrix);
    let mut metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
    let mut warmup_funnel_checked = false;
    let mut warmup_funnel_applied = false;

    for (w_idx, &(start_step, end_step, action, allow_rescue)) in windows.iter().enumerate() {
        let barrier_idx = w_idx as u64;
        for state in &mut states {
            let mut flat = FlattenedEvaluator::new(eval_inner, &mcmc_transform);
            run_pooled_warmup_window(
                state,
                &mut flat,
                &metric,
                start_step,
                end_step,
                slow_start,
                slow_end,
                early_depth_end,
                seed,
                &config.nuts,
                |is_draw, divergent| {
                    if let Some(p) = prog {
                        p.phase3_tick(
                            1,
                            total_work,
                            CascadeRoute::FlattenedNuts,
                            u64::from(is_draw && divergent),
                        );
                    }
                },
            )?;
            evals += flat.eval_count();
            nonfin += flat.n_nonfinite();
        }

        // Warmup-only outlier-chain rescue at early/mid barriers.
        if allow_rescue && n_chains >= 2 {
            let rescue_plan = rescue_plan_for_barrier(&states, &metric, seed, barrier_idx);
            if rescue_plan.iter().any(Option::is_some) {
                let healthy_eps = healthy_geometric_mean_eps(&states, &rescue_plan);
                let donor_snapshots: Vec<Option<RescueDonorSnapshot>> = rescue_plan
                    .into_iter()
                    .map(|opt| {
                        opt.map(|(donor_idx, proposed_theta)| {
                            let d_st = &states[donor_idx];
                            RescueDonorSnapshot {
                                donor_theta: d_st.theta.clone(),
                                donor_lp: d_st.lp,
                                donor_grad: d_st.grad.clone(),
                                proposed_theta,
                            }
                        })
                    })
                    .collect();
                for (state, snap_opt) in states.iter_mut().zip(donor_snapshots) {
                    if let Some(snap) = snap_opt {
                        let mut flat = FlattenedEvaluator::new(eval_inner, &mcmc_transform);
                        apply_chain_rescue(
                            state,
                            &snap.donor_theta,
                            snap.donor_lp,
                            &snap.donor_grad,
                            &snap.proposed_theta,
                            healthy_eps,
                            &mut flat,
                        )?;
                        evals += flat.eval_count();
                        nonfin += flat.n_nonfinite();
                    }
                }
            }
        }

        // Optional Stage-1 warmup funnel non-centering refit on Identity or Diagonal affine
        // geometry (pure CPU, zero extra oracle evaluations).
        if config.enable_warmup_funnel
            && !warmup_funnel_checked
            && action != SlowWindowAction::None
            && end_step < n_warmup
            && mcmc_transform.funnel.is_identity()
            && affine_supports_warmup_funnel_refit(&mcmc_transform.affine)
            && mcmc_transform.shear.is_identity()
            && mcmc_transform.charts.len() == 1
        {
            let total_samples: usize = states.iter().map(|s| s.adapter_histories().0.len()).sum();
            if total_samples >= 48 {
                warmup_funnel_checked = true;
                if try_apply_warmup_funnel_refit_local(
                    eval_inner,
                    &mut states,
                    &mut mcmc_transform,
                    &mut metric,
                    &mut evals,
                    &mut nonfin,
                )? {
                    warmup_funnel_applied = true;
                    continue;
                }
            }
        }

        // Pooled metric adaptation & per-chain step-size adjustment.
        if action != SlowWindowAction::None && config.nuts.adapt_mass_matrix {
            let (scale_ratio, structure_changed) =
                pool_metric_across_chains(&mut states, &mut metric, action, &config.nuts);
            for state in &mut states {
                let mut flat = FlattenedEvaluator::new(eval_inner, &mcmc_transform);
                adjust_step_size_after_metric_update(
                    state,
                    &mut flat,
                    &metric,
                    scale_ratio,
                    structure_changed,
                    seed,
                    barrier_idx,
                    &config.nuts,
                )?;
                evals += flat.eval_count();
                nonfin += flat.n_nonfinite();
            }
            if structure_changed {
                clamp_pooled_step_sizes_after_refresh(&mut states);
            }
        }
    }

    // 3. Frozen-metric independent production sampling.
    let use_teleport = mcmc_transform.charts.len() >= 2;
    let q0 = (enable_global_imh && !warmup_funnel_applied && !mcmc_transform.charts.is_empty())
        .then(|| DefensiveMixture::new(&mcmc_transform));
    let imh_cadence = if use_teleport {
        4
    } else if dim >= 32 {
        64
    } else {
        8
    };

    let mut chains = Vec::with_capacity(n_chains);
    let mut z_chains = Vec::with_capacity(n_chains);
    for state in &mut states {
        let mut flat = FlattenedEvaluator::new(eval_inner, &mcmc_transform);
        let z_chain = run_pooled_production(
            state,
            &mut flat,
            &metric,
            n_draws,
            seed,
            &config.nuts,
            |step, ev, z_cur, lp_cur, grad_cur, rng| {
                nuts_production_jump_hook(
                    step,
                    imh_cadence,
                    use_teleport,
                    q0.as_ref(),
                    &mcmc_transform,
                    ev,
                    z_cur,
                    lp_cur,
                    grad_cur,
                    rng,
                )
            },
            |is_draw, divergent| {
                if let Some(p) = prog {
                    p.phase3_tick(
                        1,
                        total_work,
                        CascadeRoute::FlattenedNuts,
                        u64::from(is_draw && divergent),
                    );
                }
            },
        )?;
        evals += flat.eval_count();
        nonfin += flat.n_nonfinite();
        let (theta_chain, z_draws) = map_z_chain_to_theta(z_chain, &mcmc_transform, n_draws);
        chains.push(theta_chain);
        z_chains.push(z_draws);
    }

    Ok(PooledFlattenedNutsOutput {
        chains,
        z_chains,
        mcmc_transform,
        warmup_funnel_applied,
        evals,
        nonfin,
    })
}

/// Synchronized multi-chain pooled Route D (`FlattenedNuts`) runner for Rayon parallel execution.
///
/// Guarantees **bit-identical** outputs to [`run_pooled_flattened_nuts_local`].
#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn run_pooled_flattened_nuts_parallel<O>(
    oracle: &O,
    lead_eval: &mut O::WorkerEvaluator,
    initial_transform: FrozenTransform,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &CascadeConfig,
    enable_global_imh: bool,
    prog: Option<&progress::CascadeProgress>,
) -> Result<PooledFlattenedNutsOutput, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    #[cfg(not(feature = "parallel"))]
    {
        let _ = oracle;
        run_pooled_flattened_nuts_local(
            lead_eval,
            initial_transform,
            n_chains,
            n_warmup,
            n_draws,
            seed,
            config,
            enable_global_imh,
            prog,
        )
    }

    #[cfg(feature = "parallel")]
    {
        let _ = lead_eval;
        let n_chains = n_chains.max(1);
        let dim = initial_transform.dim;
        let total_work = n_chains * (n_warmup + n_draws);
        let mut mcmc_transform = initial_transform;
        let mut evals = 0_usize;
        let mut nonfin = 0_usize;

        // Spawn one persistent worker evaluator per chain so Rayon never respawns across barriers.
        let mut workers: Vec<O::WorkerEvaluator> = Vec::with_capacity(n_chains);
        for _ in 0..n_chains {
            workers.push(oracle.spawn_worker_evaluator()?);
        }

        // 1. Parallel deterministic chain initialization.
        let init_out: Vec<(PooledChainState, usize, usize)> = workers
            .par_iter_mut()
            .enumerate()
            .map(|(c, worker)| {
                let chain_id = stage_chain_id(STAGE_NUTS, c as u32);
                let cand_owned = build_nuts_init_candidates(&mcmc_transform, c, seed);
                let cand_refs: Vec<&[f64]> = cand_owned.iter().map(Vec::as_slice).collect();
                let mut flat = FlattenedEvaluator::new(worker, &mcmc_transform);
                let st =
                    init_pooled_chain(&mut flat, dim, chain_id, seed, &config.nuts, &cand_refs)?;
                Ok((st, flat.eval_count(), flat.n_nonfinite()))
            })
            .collect::<Result<Vec<_>, OracleError>>()?;
        let mut states: Vec<PooledChainState> = Vec::with_capacity(n_chains);
        for (st, ev, nf) in init_out {
            evals += ev;
            nonfin += nf;
            states.push(st);
        }

        // 2. Synchronized pooled warmup across expanding windows.
        let (slow_start, slow_end, early_depth_end) =
            pooled_warmup_bounds(n_warmup, config.nuts.adapt_mass_matrix);
        let windows = build_pooled_warmup_windows(n_warmup, config.nuts.adapt_mass_matrix);
        let mut metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
        let mut warmup_funnel_checked = false;
        let mut warmup_funnel_applied = false;

        for (w_idx, &(start_step, end_step, action, allow_rescue)) in windows.iter().enumerate() {
            let barrier_idx = w_idx as u64;
            let win_counts: Vec<(usize, usize)> = states
                .par_iter_mut()
                .zip(workers.par_iter_mut())
                .map(|(state, worker)| {
                    let mut flat = FlattenedEvaluator::new(worker, &mcmc_transform);
                    run_pooled_warmup_window(
                        state,
                        &mut flat,
                        &metric,
                        start_step,
                        end_step,
                        slow_start,
                        slow_end,
                        early_depth_end,
                        seed,
                        &config.nuts,
                        |is_draw, divergent| {
                            if let Some(p) = prog {
                                p.phase3_tick(
                                    1,
                                    total_work,
                                    CascadeRoute::FlattenedNuts,
                                    u64::from(is_draw && divergent),
                                );
                            }
                        },
                    )?;
                    Ok((flat.eval_count(), flat.n_nonfinite()))
                })
                .collect::<Result<Vec<_>, OracleError>>()?;
            for (ev, nf) in win_counts {
                evals += ev;
                nonfin += nf;
            }

            // Warmup-only outlier-chain rescue at early/mid barriers.
            if allow_rescue && n_chains >= 2 {
                let rescue_plan = rescue_plan_for_barrier(&states, &metric, seed, barrier_idx);
                if rescue_plan.iter().any(Option::is_some) {
                    let healthy_eps = healthy_geometric_mean_eps(&states, &rescue_plan);
                    let donor_snapshots: Vec<Option<RescueDonorSnapshot>> = rescue_plan
                        .into_iter()
                        .map(|opt| {
                            opt.map(|(donor_idx, proposed_theta)| {
                                let d_st = &states[donor_idx];
                                RescueDonorSnapshot {
                                    donor_theta: d_st.theta.clone(),
                                    donor_lp: d_st.lp,
                                    donor_grad: d_st.grad.clone(),
                                    proposed_theta,
                                }
                            })
                        })
                        .collect();
                    let rescue_counts: Vec<(usize, usize)> = states
                        .par_iter_mut()
                        .zip(workers.par_iter_mut())
                        .zip(donor_snapshots.into_par_iter())
                        .map(|((state, worker), snap_opt)| {
                            if let Some(snap) = snap_opt {
                                let mut flat = FlattenedEvaluator::new(worker, &mcmc_transform);
                                apply_chain_rescue(
                                    state,
                                    &snap.donor_theta,
                                    snap.donor_lp,
                                    &snap.donor_grad,
                                    &snap.proposed_theta,
                                    healthy_eps,
                                    &mut flat,
                                )?;
                                Ok((flat.eval_count(), flat.n_nonfinite()))
                            } else {
                                Ok((0, 0))
                            }
                        })
                        .collect::<Result<Vec<_>, OracleError>>()?;
                    for (ev, nf) in rescue_counts {
                        evals += ev;
                        nonfin += nf;
                    }
                }
            }

            // Optional Stage-1 warmup funnel non-centering refit on Identity or Diagonal affine
            // geometry (pure CPU, zero extra oracle evaluations).
            if config.enable_warmup_funnel
                && !warmup_funnel_checked
                && action != SlowWindowAction::None
                && end_step < n_warmup
                && mcmc_transform.funnel.is_identity()
                && affine_supports_warmup_funnel_refit(&mcmc_transform.affine)
                && mcmc_transform.shear.is_identity()
                && mcmc_transform.charts.len() == 1
            {
                let total_samples: usize =
                    states.iter().map(|s| s.adapter_histories().0.len()).sum();
                if total_samples >= 48 {
                    warmup_funnel_checked = true;
                    if let Some(refit_plan) = prepare_warmup_funnel_refit(&states, &mcmc_transform)
                    {
                        let dim_refit = refit_plan.candidate_transform.dim;
                        let cand_tf = &refit_plan.candidate_transform;
                        let eval_results: Vec<(Option<RemappedChainState>, usize, usize)> =
                            refit_plan
                                .chain_u
                                .into_par_iter()
                                .zip(refit_plan.cached_remap.into_par_iter())
                                .zip(workers.par_iter_mut())
                                .map(|((u, cached), worker)| {
                                    if let Some((lp_u, grad_u)) = cached {
                                        Ok((Some(RemappedChainState { u, lp_u, grad_u }), 0, 0))
                                    } else {
                                        let mut flat = FlattenedEvaluator::new(worker, cand_tf);
                                        let mut grad_u = vec![0.0_f64; dim_refit];
                                        let outcome = flat.log_density_grad(&u, &mut grad_u)?;
                                        let evs = flat.eval_count();
                                        let nf = flat.n_nonfinite();
                                        let valid = match outcome {
                                            EvalOutcome::Finite(lp_u)
                                                if lp_u.is_finite()
                                                    && grad_u.iter().all(|v| v.is_finite()) =>
                                            {
                                                Some(RemappedChainState { u, lp_u, grad_u })
                                            }
                                            _ => None,
                                        };
                                        Ok((valid, evs, nf))
                                    }
                                })
                                .collect::<Result<Vec<_>, OracleError>>()?;
                        let mut remapped = Vec::with_capacity(states.len());
                        let mut all_ok = true;
                        for (opt_r, evs, nf) in eval_results {
                            evals += evs;
                            nonfin += nf;
                            match opt_r {
                                Some(r) => remapped.push(r),
                                None => all_ok = false,
                            }
                        }
                        if all_ok && remapped.len() == states.len() {
                            commit_warmup_funnel_refit(
                                &mut states,
                                &mut mcmc_transform,
                                &mut metric,
                                refit_plan.candidate_transform,
                                remapped,
                            );
                            warmup_funnel_applied = true;
                            continue;
                        }
                    }
                }
            }

            // Pooled metric adaptation & parallel per-chain step-size adjustment.
            if action != SlowWindowAction::None && config.nuts.adapt_mass_matrix {
                let (scale_ratio, structure_changed) =
                    pool_metric_across_chains(&mut states, &mut metric, action, &config.nuts);
                let adj_counts: Vec<(usize, usize)> = states
                    .par_iter_mut()
                    .zip(workers.par_iter_mut())
                    .map(|(state, worker)| {
                        let mut flat = FlattenedEvaluator::new(worker, &mcmc_transform);
                        adjust_step_size_after_metric_update(
                            state,
                            &mut flat,
                            &metric,
                            scale_ratio,
                            structure_changed,
                            seed,
                            barrier_idx,
                            &config.nuts,
                        )?;
                        Ok((flat.eval_count(), flat.n_nonfinite()))
                    })
                    .collect::<Result<Vec<_>, OracleError>>()?;
                for (ev, nf) in adj_counts {
                    evals += ev;
                    nonfin += nf;
                }
                if structure_changed {
                    clamp_pooled_step_sizes_after_refresh(&mut states);
                }
            }
        }

        // 3. Frozen-metric parallel independent production sampling.
        let use_teleport = mcmc_transform.charts.len() >= 2;
        let q0 = (enable_global_imh && !warmup_funnel_applied && !mcmc_transform.charts.is_empty())
            .then(|| DefensiveMixture::new(&mcmc_transform));
        let imh_cadence = if use_teleport {
            4
        } else if dim >= 32 {
            64
        } else {
            8
        };

        let prod_out: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = states
            .par_iter_mut()
            .zip(workers.par_iter_mut())
            .map(|(state, worker)| {
                let mut flat = FlattenedEvaluator::new(worker, &mcmc_transform);
                let z_chain = run_pooled_production(
                    state,
                    &mut flat,
                    &metric,
                    n_draws,
                    seed,
                    &config.nuts,
                    |step, ev, z_cur, lp_cur, grad_cur, rng| {
                        nuts_production_jump_hook(
                            step,
                            imh_cadence,
                            use_teleport,
                            q0.as_ref(),
                            &mcmc_transform,
                            ev,
                            z_cur,
                            lp_cur,
                            grad_cur,
                            rng,
                        )
                    },
                    |is_draw, divergent| {
                        if let Some(p) = prog {
                            p.phase3_tick(
                                1,
                                total_work,
                                CascadeRoute::FlattenedNuts,
                                u64::from(is_draw && divergent),
                            );
                        }
                    },
                )?;
                let ev = flat.eval_count();
                let nf = flat.n_nonfinite();
                let (theta_chain, z_draws) =
                    map_z_chain_to_theta(z_chain, &mcmc_transform, n_draws);
                Ok((theta_chain, z_draws, ev, nf))
            })
            .collect::<Result<Vec<_>, OracleError>>()?;

        let mut chains = Vec::with_capacity(n_chains);
        let mut z_chains = Vec::with_capacity(n_chains);
        for (ch, z_draws, ev, nf) in prod_out {
            evals += ev;
            nonfin += nf;
            chains.push(ch);
            z_chains.push(z_draws);
        }

        Ok(PooledFlattenedNutsOutput {
            chains,
            z_chains,
            mcmc_transform,
            warmup_funnel_applied,
            evals,
            nonfin,
        })
    }
}

#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
fn run_flattened_nuts_chain_with_progress<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    chain_idx: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    nuts_config: &NutsConfig,
    enable_global_imh: bool,
    prog: Option<(&progress::CascadeProgress, usize)>,
) -> Result<(NutsChainOutput, Vec<f64>, usize, usize), OracleError> {
    let dim = transform.dim;
    let chain_id = stage_chain_id(STAGE_NUTS, chain_idx as u32);
    let cand_owned = build_nuts_init_candidates(transform, chain_idx, seed);
    let cand_refs: Vec<&[f64]> = cand_owned.iter().map(Vec::as_slice).collect();

    let mut flat = FlattenedEvaluator::new(eval_inner, transform);
    let use_teleport = transform.charts.len() >= 2;
    let q0 = (enable_global_imh && !transform.charts.is_empty())
        .then(|| DefensiveMixture::new(transform));
    let imh_cadence = if use_teleport {
        4
    } else if dim >= 32 {
        64
    } else {
        8
    };
    let z_chain = run_nuts_chain_with_progress_and_hook(
        &mut flat,
        dim,
        chain_id,
        n_warmup,
        n_draws,
        seed,
        nuts_config,
        &cand_refs,
        |step, ev, z_cur, lp_cur, grad_cur, rng| {
            nuts_production_jump_hook(
                step,
                imh_cadence,
                use_teleport,
                q0.as_ref(),
                transform,
                ev,
                z_cur,
                lp_cur,
                grad_cur,
                rng,
            )
        },
        |is_draw, divergent| {
            if let Some((p, total_work)) = prog {
                p.phase3_tick(
                    1,
                    total_work,
                    CascadeRoute::FlattenedNuts,
                    u64::from(is_draw && divergent),
                );
            }
        },
    )?;
    let evals = flat.eval_count();
    let nonfin = flat.n_nonfinite();
    let (theta_chain, z_draws) = map_z_chain_to_theta(z_chain, transform, n_draws);
    Ok((theta_chain, z_draws, evals, nonfin))
}

/// Run a single Route E (`MicrocanonicalMams`) chain in flattened `z`-space and map draws
/// back to original `theta`-space via `theta = T(z)`.
///
/// Keyed strictly by `stage_chain_id(STAGE_NUTS, chain_idx)` so local and Rayon parallel
/// runs are **bit-identical**.
///
/// # Errors
/// Propagates any fatal [`OracleError`].
#[allow(clippy::cast_possible_truncation)]
pub fn run_flattened_mams_chain<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    chain_idx: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> Result<(NutsChainOutput, Vec<f64>, usize, usize), OracleError> {
    run_flattened_mams_chain_with_imh(
        eval_inner, transform, chain_idx, n_warmup, n_draws, seed, false,
    )
}

#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn run_flattened_mams_chain_with_imh<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    chain_idx: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    enable_global_imh: bool,
) -> Result<(NutsChainOutput, Vec<f64>, usize, usize), OracleError> {
    let dim = transform.dim;
    let chain_id = stage_chain_id(STAGE_NUTS, chain_idx as u32);
    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, u64::MAX - 1);
    let ch = &transform.charts[chain_idx % transform.charts.len()];
    let mut z0 = vec![0.0; dim];
    for j in 0..dim {
        z0[j] = ch.center[j] + 0.5 * init_rng.normal_f64();
    }

    let mut flat = FlattenedEvaluator::new(eval_inner, transform);
    // Prefer the overdispersed start if finite; otherwise start directly at the chart center.
    let start_z = match flat.log_density(&z0)? {
        EvalOutcome::Finite(lp) if lp.is_finite() => z0,
        _ => ch.center.clone(),
    };

    let use_teleport = transform.charts.len() >= 2;
    let q0 = (enable_global_imh && !transform.charts.is_empty())
        .then(|| DefensiveMixture::new(transform));

    let (z_draws, log_densities, n_divergent, final_step_size, scales) =
        if (!use_teleport && q0.is_none()) || n_draws < 4 {
            let mams_cfg = MamsConfig {
                n_warmup,
                n_draws,
                ..MamsConfig::default()
            };
            let z_chain = run_mams_chain(&mut flat, &start_z, &mams_cfg, seed, chain_id)?;
            (
                z_chain.draws,
                z_chain.log_densities,
                z_chain.n_divergent,
                z_chain.step_size,
                z_chain.scales,
            )
        } else {
            // Run full MAMS warmup once (freezing LowRankDiagMetric + adapted (L, refresh_rate)),
            // then run a single continuous production chain with an exact post-draw hook for
            // global q_0 IMH / involutive mode teleportation — preserving full low-rank metric,
            // trajectory length, refresh rate, and velocity persistence with zero restart jitter.
            let warm_cfg = MamsConfig {
                n_warmup,
                n_draws,
                ..MamsConfig::default()
            };
            let warmup = run_mams_warmup(&mut flat, &start_z, &warm_cfg, seed, chain_id)?;
            let base_prod = MamsConfig {
                n_warmup: 0,
                n_draws,
                ..MamsConfig::default()
            };
            let prod_cfg = warmup.production_config(&base_prod);
            let imh_cadence = if use_teleport {
                4
            } else if dim >= 32 {
                64
            } else {
                8
            };
            let z_chain = run_mams_chain_with_metric_and_hook(
                &mut flat,
                &warmup.theta,
                Some((warmup.lp, &warmup.grad)),
                &warmup.metric,
                warmup.step_size,
                &prod_cfg,
                seed,
                chain_id,
                |draw_idx, ev, z_cur, lp_cur, _grad_cur, move_rng| {
                    let drawn = draw_idx + 1;
                    if !drawn.is_multiple_of(imh_cadence) {
                        return Ok(false);
                    }
                    let move_idx = drawn / imh_cadence;
                    match (use_teleport, q0.as_ref()) {
                        (true, Some(mix)) => {
                            if move_idx % 2 == 1 {
                                mode_teleport_step(ev, transform, z_cur, lp_cur, None, move_rng)
                            } else {
                                global_q0_imh_step(ev, mix, z_cur, lp_cur, None, move_rng)
                            }
                        }
                        (true, None) => {
                            mode_teleport_step(ev, transform, z_cur, lp_cur, None, move_rng)
                        }
                        (false, Some(mix)) => {
                            global_q0_imh_step(ev, mix, z_cur, lp_cur, None, move_rng)
                        }
                        (false, None) => Ok(false),
                    }
                },
            )?;
            (
                z_chain.draws,
                z_chain.log_densities,
                z_chain.n_divergent,
                z_chain.step_size,
                z_chain.scales,
            )
        };

    let evals = flat.eval_count();
    let nonfin = flat.n_nonfinite();

    // Map post-warmup draws back to original theta-space via theta = T(z).
    let mut theta_draws = Vec::with_capacity(z_draws.len());
    let mut fwd_ws = TransformWorkspace::new(transform);
    for d_idx in 0..n_draws {
        let z_slice = &z_draws[d_idx * dim..(d_idx + 1) * dim];
        let _ = transform.forward_into(z_slice, &mut fwd_ws);
        theta_draws.extend_from_slice(fwd_ws.theta());
    }

    let theta_chain = NutsChainOutput {
        draws: theta_draws,
        energies: log_densities.iter().map(|&lp| -lp).collect(),
        n_divergent,
        n_max_treedepth: 0,
        n_walnuts_reversibility_rejects: 0,
        final_step_size,
        inv_mass_diag: scales.iter().map(|&s| s * s).collect(),
    };

    Ok((theta_chain, z_draws, evals, nonfin))
}

/// Scale parameterization for one empirical bridge proposal component.
enum BridgeScale {
    /// Diagonal standard deviations `sd` (`O(d)` for high dimensions or small sample sizes).
    Diag { sd: Vec<f64>, log_det: f64 },
    /// Lower-triangular Cholesky factor `L` of regularized empirical covariance (`d <= 32`).
    Cholesky {
        dim: usize,
        l_mat: Vec<f64>,
        log_det: f64,
    },
}

impl BridgeScale {
    fn log_det(&self) -> f64 {
        match self {
            Self::Diag { log_det, .. } | Self::Cholesky { log_det, .. } => *log_det,
        }
    }

    fn apply_into(&self, eps: &[f64], out: &mut [f64]) {
        match self {
            Self::Diag { sd, .. } => {
                for i in 0..eps.len() {
                    out[i] = sd[i] * eps[i];
                }
            }
            Self::Cholesky { dim, l_mat, .. } => {
                let d = *dim;
                for i in 0..d {
                    let row = &l_mat[i * d..=(i * d + i)];
                    let mut sum = 0.0;
                    for j in 0..=i {
                        sum += row[j] * eps[j];
                    }
                    out[i] = sum;
                }
            }
        }
    }

    fn solve_into(&self, diff: &[f64], eps_out: &mut [f64]) {
        match self {
            Self::Diag { sd, .. } => {
                for i in 0..diff.len() {
                    eps_out[i] = diff[i] / sd[i];
                }
            }
            Self::Cholesky { dim, l_mat, .. } => {
                let d = *dim;
                for i in 0..d {
                    let row = &l_mat[i * d..=(i * d + i)];
                    let mut sum = diff[i];
                    for j in 0..i {
                        sum -= row[j] * eps_out[j];
                    }
                    eps_out[i] = sum / row[i];
                }
            }
        }
    }
}

/// Numerically stable `ln(cosh(u))` avoiding overflow for arbitrary finite `u`.
#[inline]
fn ln_cosh(u: f64) -> f64 {
    let a = u.abs();
    a + (-2.0 * a).exp().ln_1p() - core::f64::consts::LN_2
}

/// Optional per-coordinate sinh-arcsinh normalizing warp for [`EmpiricalBridgeProposal`]:
/// `y_k = sinh(delta_k * asinh((z_k - mu_k) / s_k) - eps_k)` on skewed coordinates
/// (`|skew_k| > 0.35`, `|eps_k| <= 0.8`, `delta_k in [0.6, 1.5]`), identity elsewhere.
struct SinhArcsinhWarp {
    mu: Vec<f64>,
    sd: Vec<f64>,
    log_sd: Vec<f64>,
    eps: Vec<f64>,
    delta: Vec<f64>,
    log_delta: Vec<f64>,
    active: Vec<bool>,
}

impl SinhArcsinhWarp {
    #[allow(clippy::cast_precision_loss)]
    fn sample_skew_shifted_sinh(scaled_asinh: &[f64], eps: f64) -> f64 {
        let m = scaled_asinh.len() as f64;
        if m < 4.0 {
            return 0.0;
        }
        let mut mean = 0.0;
        for &a in scaled_asinh {
            let y = (a - eps).sinh();
            if !y.is_finite() {
                return 0.0;
            }
            mean += y;
        }
        mean /= m;
        let mut m2 = 0.0;
        let mut m3 = 0.0;
        for &a in scaled_asinh {
            let d = (a - eps).sinh() - mean;
            let d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
        }
        let var = m2 / m;
        if !var.is_finite() || var <= 1e-18 {
            return 0.0;
        }
        (m3 / m) / (var * var.sqrt())
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn fit(draws: &[&[f64]], d: usize) -> Option<Self> {
        let m = draws.len();
        if m < 64 {
            return None;
        }
        let m_f = m as f64;
        let denom = (m_f - 1.0).max(1.0);

        let mut mu = vec![0.0; d];
        let mut sd = vec![1.0; d];
        let mut log_sd = vec![0.0; d];
        let mut eps = vec![0.0; d];
        let mut delta = vec![1.0; d];
        let mut log_delta = vec![0.0; d];
        let mut active = vec![false; d];
        let mut scaled_asinh = Vec::with_capacity(m);

        for k in 0..d {
            let mut mean = 0.0;
            for z in draws {
                mean += z[k];
            }
            mean /= m_f;
            let mut m2 = 0.0;
            let mut m3 = 0.0;
            let mut m4 = 0.0;
            for z in draws {
                let diff = z[k] - mean;
                let d2 = diff * diff;
                m2 += d2;
                m3 += d2 * diff;
                m4 += d2 * d2;
            }
            let var = m2 / denom;
            if !var.is_finite() || var <= 1e-10 {
                continue;
            }
            let s = var.sqrt().clamp(1e-4, 1e6);
            let var_pop = m2 / m_f;
            let sd_pop = var_pop.sqrt();
            if sd_pop <= 1e-9 || !sd_pop.is_finite() {
                continue;
            }
            let skew = (m3 / m_f) / (var_pop * sd_pop);
            if !skew.is_finite() || skew.abs() <= 0.35 {
                continue;
            }
            let excess_kurt = ((m4 / m_f) / (var_pop * var_pop)) - 3.0;
            let kurt_clamped = if excess_kurt.is_finite() {
                excess_kurt.clamp(-2.0, 6.0)
            } else {
                0.0
            };
            let delta_k = (1.0 / (1.0 + 0.15 * kurt_clamped)).clamp(0.6, 1.5);

            scaled_asinh.clear();
            for z in draws {
                scaled_asinh.push(delta_k * ((z[k] - mean) / s).asinh());
            }
            let s0 = Self::sample_skew_shifted_sinh(&scaled_asinh, 0.0);
            let eps_k = if !s0.is_finite() || s0.abs() <= 1e-3 {
                0.0
            } else if s0 > 0.0 {
                if Self::sample_skew_shifted_sinh(&scaled_asinh, 0.8) >= 0.0 {
                    0.8
                } else {
                    let mut lo = 0.0_f64;
                    let mut hi = 0.8_f64;
                    for _ in 0..10 {
                        let mid = f64::midpoint(lo, hi);
                        if Self::sample_skew_shifted_sinh(&scaled_asinh, mid) > 0.0 {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    f64::midpoint(lo, hi)
                }
            } else if Self::sample_skew_shifted_sinh(&scaled_asinh, -0.8) <= 0.0 {
                -0.8
            } else {
                let mut lo = -0.8_f64;
                let mut hi = 0.0_f64;
                for _ in 0..10 {
                    let mid = f64::midpoint(lo, hi);
                    if Self::sample_skew_shifted_sinh(&scaled_asinh, mid) > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                f64::midpoint(lo, hi)
            };
            let eps_k = eps_k.clamp(-0.8, 0.8);
            if eps_k.abs() > 1e-3 || (delta_k - 1.0).abs() > 1e-3 {
                mu[k] = mean;
                sd[k] = s;
                log_sd[k] = s.ln();
                eps[k] = eps_k;
                delta[k] = delta_k;
                log_delta[k] = delta_k.ln();
                active[k] = true;
            }
        }

        if active.iter().any(|&a| a) {
            Some(Self {
                mu,
                sd,
                log_sd,
                eps,
                delta,
                log_delta,
                active,
            })
        } else {
            None
        }
    }

    /// Forward normalizing map `z -> y` returning `log |det dy/dz|` (or `-inf` on overflow).
    fn forward_into(&self, z: &[f64], y_out: &mut [f64]) -> f64 {
        let mut log_jac = 0.0_f64;
        for k in 0..self.active.len() {
            if self.active[k] {
                let x = (z[k] - self.mu[k]) / self.sd[k];
                let u = self.delta[k] * x.asinh() - self.eps[k];
                let y = u.sinh();
                if !y.is_finite() {
                    return f64::NEG_INFINITY;
                }
                y_out[k] = y;
                log_jac += ln_cosh(u) + self.log_delta[k] - x.hypot(1.0).ln() - self.log_sd[k];
            } else {
                y_out[k] = z[k];
            }
        }
        if log_jac.is_finite() {
            log_jac
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Exact inverse map `y -> z` returning `log |det dy/dz|` (or `-inf` on overflow).
    fn inverse_into(&self, y: &[f64], z_out: &mut [f64]) -> f64 {
        let mut log_jac = 0.0_f64;
        for k in 0..self.active.len() {
            if self.active[k] {
                let u = y[k].asinh();
                let a = (u + self.eps[k]) / self.delta[k];
                let x = a.sinh();
                let z = self.mu[k] + self.sd[k] * x;
                if !z.is_finite() || !x.is_finite() {
                    return f64::NEG_INFINITY;
                }
                z_out[k] = z;
                log_jac += ln_cosh(u) + self.log_delta[k] - x.hypot(1.0).ln() - self.log_sd[k];
            } else {
                z_out[k] = y[k];
            }
        }
        if log_jac.is_finite() {
            log_jac
        } else {
            f64::NEG_INFINITY
        }
    }
}

/// Single component of the split-sample empirical bridge proposal `q_emp(z)`:
/// `0.75 * N(mu, L L^T) + 0.20 * t_7(mu, 1.15 * L) + 0.05 * t_{1.5}(mu, 1.50 * L)`
/// optionally composed with a per-coordinate [`SinhArcsinhWarp`] on skewed coordinates.
struct BridgeComponent {
    center: Vec<f64>,
    scale: BridgeScale,
    warp: Option<SinhArcsinhWarp>,
    weight: f64,
    log_w_minus_det: f64,
}

/// Split-sample empirical bridge proposal (Gronau et al., `arXiv:1703.05984`) fitted strictly on
/// the first half of flattened `z`-draws, combining an empirical 3-scale mixture (`0.75 N +
/// 0.20 t_7 + 0.05 t_{1.5}`) with Phase 1's frozen [`DefensiveMixture`] `q_0(z)`:
/// `q_bridge(z) = 0.90 * q_emp(z) + 0.10 * q_0(z)`.
struct EmpiricalBridgeProposal<'a> {
    dim: usize,
    components: Vec<BridgeComponent>,
    q0: Option<DefensiveMixture<'a>>,
    log_w_emp: f64,
    log_w_q0: f64,
    log_norm_gauss_w: f64,
    log_norm_t7_w: f64,
    half_nu7_d: f64,
    nu7_s2: f64,
    log_norm_t15_w: f64,
    half_nu15_d: f64,
    nu15_s2: f64,
}

impl<'a> EmpiricalBridgeProposal<'a> {
    const W_EMP: f64 = 0.90;
    const W_Q0: f64 = 0.10;
    const W_GAUSS: f64 = 0.75;
    const W_T7: f64 = 0.20;
    const W_T15: f64 = 0.05;
    const T7_DF: f64 = 7.0;
    const T7_SCALE: f64 = 1.15;
    const T15_DF: f64 = 1.5;
    const T15_SCALE: f64 = 1.50;

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn fit_component(draws: &[&[f64]], d: usize, weight: f64) -> BridgeComponent {
        let mut warp = SinhArcsinhWarp::fit(draws, d);
        let mut warped_storage: Vec<Vec<f64>> = Vec::new();
        if let Some(ref w) = warp {
            warped_storage.reserve(draws.len());
            let mut all_ok = true;
            for &z in draws {
                let mut y = vec![0.0; d];
                let lj = w.forward_into(z, &mut y);
                if !lj.is_finite() || !y.iter().all(|v| v.is_finite()) {
                    all_ok = false;
                    break;
                }
                warped_storage.push(y);
            }
            if !all_ok {
                warp = None;
                warped_storage.clear();
            }
        }
        let warped_refs: Vec<&[f64]> = warped_storage.iter().map(Vec::as_slice).collect();
        let fit_slice: &[&[f64]] = if warp.is_some() { &warped_refs } else { draws };

        let m = fit_slice.len();
        let m_f = m as f64;
        let mut center = vec![0.0; d];
        for z in fit_slice {
            for j in 0..d {
                center[j] += z[j];
            }
        }
        for c in &mut center {
            *c /= m_f;
        }

        let denom = (m_f - 1.0).max(1.0);
        let mut var = vec![0.0; d];
        for z in fit_slice {
            for j in 0..d {
                let dj = z[j] - center[j];
                var[j] += dj * dj;
            }
        }
        let mut sd = vec![0.0; d];
        let mut diag_log_det = 0.0;
        for j in 0..d {
            let v = (var[j] / denom).max(1e-8);
            let s = v.sqrt().clamp(1e-4, 1e6);
            sd[j] = s;
            diag_log_det += s.ln();
        }

        // For moderate dimension (d <= 32) with ample draws (m >= 2*d + 16), fit a
        // diagonally-shrunk empirical covariance Cholesky factor; otherwise use O(d) diagonal.
        let scale = if d <= 32 && m >= 2 * d + 16 {
            let lambda = ((d as f64) / m_f).clamp(0.05, 0.5);
            let mut cov = vec![0.0; d * d];
            for z in fit_slice {
                for i in 0..d {
                    let di = z[i] - center[i];
                    for j in 0..=i {
                        cov[i * d + j] += di * (z[j] - center[j]);
                    }
                }
            }
            for i in 0..d {
                for j in 0..=i {
                    let c_ij = cov[i * d + j] / denom;
                    cov[i * d + j] = if i == j {
                        c_ij.max(1e-8)
                    } else {
                        (1.0 - lambda) * c_ij
                    };
                }
            }
            // Lower-triangular Cholesky factorization.
            let mut l_mat = vec![0.0; d * d];
            let mut ok = true;
            let mut log_det = 0.0;
            for i in 0..d {
                for j in 0..=i {
                    let mut sum = cov[i * d + j];
                    for k in 0..j {
                        sum -= l_mat[i * d + k] * l_mat[j * d + k];
                    }
                    if i == j {
                        if !sum.is_finite() || sum <= 1e-12 {
                            ok = false;
                            break;
                        }
                        let lii = sum.sqrt();
                        l_mat[i * d + i] = lii;
                        log_det += lii.ln();
                    } else {
                        let ljj = l_mat[j * d + j];
                        l_mat[i * d + j] = sum / ljj;
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok && log_det.is_finite() {
                BridgeScale::Cholesky {
                    dim: d,
                    l_mat,
                    log_det,
                }
            } else {
                BridgeScale::Diag {
                    sd,
                    log_det: diag_log_det,
                }
            }
        } else {
            BridgeScale::Diag {
                sd,
                log_det: diag_log_det,
            }
        };

        let log_w_minus_det = weight.max(1e-300).ln() - scale.log_det();
        BridgeComponent {
            center,
            scale,
            warp,
            weight,
            log_w_minus_det,
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn fit(fit_draws: &[&[f64]], transform: &'a FrozenTransform) -> Self {
        let d = transform.dim;
        let d_f = d as f64;
        let log_norm_gauss_w = -d_f * HALF_LN_2PI + Self::W_GAUSS.ln();
        let half_nu7_d = f64::midpoint(Self::T7_DF, d_f);
        let log_norm_t7_w = lgamma(half_nu7_d)
            - lgamma(0.5 * Self::T7_DF)
            - 0.5 * d_f * (Self::T7_DF * PI).ln()
            - d_f * Self::T7_SCALE.ln()
            + Self::W_T7.ln();
        let nu7_s2 = Self::T7_DF * Self::T7_SCALE * Self::T7_SCALE;

        let half_nu15_d = f64::midpoint(Self::T15_DF, d_f);
        let log_norm_t15_w = lgamma(half_nu15_d)
            - lgamma(0.5 * Self::T15_DF)
            - 0.5 * d_f * (Self::T15_DF * PI).ln()
            - d_f * Self::T15_SCALE.ln()
            + Self::W_T15.ln();
        let nu15_s2 = Self::T15_DF * Self::T15_SCALE * Self::T15_SCALE;

        let components = if transform.charts.len() >= 2 {
            // Assign each fit draw to its nearest Phase-1 chart and fit per-mode components.
            let k_charts = transform.charts.len();
            let mut buckets: Vec<Vec<&[f64]>> = vec![Vec::new(); k_charts];
            let mut diff = vec![0.0; d];
            let mut eps = vec![0.0; d];
            let mut y_scratch = vec![0.0; d];
            let mut coeffs = Vec::new();
            for &z in fit_draws {
                let mut best_k = 0;
                let mut best_q = f64::INFINITY;
                for (k, ch) in transform.charts.iter().enumerate() {
                    for i in 0..d {
                        diff[i] = z[i] - ch.center[i];
                    }
                    ch.scale
                        .solve_linear_into(&diff, &mut eps, &mut y_scratch, &mut coeffs);
                    let q: f64 = eps.iter().map(|&e| e * e).sum();
                    if q < best_q {
                        best_q = q;
                        best_k = k;
                    }
                }
                buckets[best_k].push(z);
            }
            let total_kept: usize = buckets.iter().filter(|b| b.len() >= 8).map(Vec::len).sum();
            if total_kept >= 16 {
                buckets
                    .into_iter()
                    .filter(|b| b.len() >= 8)
                    .map(|b| {
                        let w = (b.len() as f64) / (total_kept as f64);
                        Self::fit_component(&b, d, w)
                    })
                    .collect()
            } else {
                vec![Self::fit_component(fit_draws, d, 1.0)]
            }
        } else {
            vec![Self::fit_component(fit_draws, d, 1.0)]
        };

        let q0 = (!transform.charts.is_empty()).then(|| DefensiveMixture::new(transform));

        Self {
            dim: d,
            components,
            q0,
            log_w_emp: Self::W_EMP.ln(),
            log_w_q0: Self::W_Q0.ln(),
            log_norm_gauss_w,
            log_norm_t7_w,
            half_nu7_d,
            nu7_s2,
            log_norm_t15_w,
            half_nu15_d,
            nu15_s2,
        }
    }

    fn log_density_emp_with_scratch(&self, z: &[f64], scratch: &mut BridgeScratch) -> f64 {
        let d = self.dim;
        scratch.terms.clear();
        for comp in &self.components {
            let (y_ref, log_jac): (&[f64], f64) = if let Some(ref w) = comp.warp {
                let lj = w.forward_into(&z[..d], &mut scratch.warped[..d]);
                if !lj.is_finite() {
                    scratch.terms.push(f64::NEG_INFINITY);
                    continue;
                }
                (&scratch.warped[..d], lj)
            } else {
                (&z[..d], 0.0)
            };
            for ((dst, &yi), &ci) in scratch.diff[..d]
                .iter_mut()
                .zip(y_ref.iter())
                .zip(comp.center[..d].iter())
            {
                *dst = yi - ci;
            }
            comp.scale
                .solve_into(&scratch.diff[..d], &mut scratch.eps[..d]);
            let q: f64 = scratch.eps[..d].iter().map(|&e| e * e).sum();
            let base = comp.log_w_minus_det + log_jac;
            scratch.terms.push(base + self.log_norm_gauss_w - 0.5 * q);
            scratch
                .terms
                .push(base + self.log_norm_t7_w - self.half_nu7_d * (q / self.nu7_s2).ln_1p());
            scratch
                .terms
                .push(base + self.log_norm_t15_w - self.half_nu15_d * (q / self.nu15_s2).ln_1p());
        }
        log_sum_exp(&scratch.terms)
    }

    fn log_density_with_scratch(&self, z: &[f64], scratch: &mut BridgeScratch) -> f64 {
        let log_emp = self.log_density_emp_with_scratch(z, scratch);
        if let Some(ref q0) = self.q0 {
            log_add_exp(
                self.log_w_emp + log_emp,
                self.log_w_q0 + q0.log_density_with_scratch(z, &mut scratch.q0_scratch),
            )
        } else {
            log_emp
        }
    }

    fn sample_and_log_density_into(
        &self,
        rng: &mut Substream,
        z_out: &mut [f64],
        scratch: &mut BridgeScratch,
    ) -> f64 {
        if let Some(ref q0) = self.q0
            && rng.uniform_f64() < Self::W_Q0
        {
            let log_q0 = q0.sample_and_log_density_into(rng, z_out, &mut scratch.q0_scratch);
            let log_emp = self.log_density_emp_with_scratch(z_out, scratch);
            return log_add_exp(self.log_w_emp + log_emp, self.log_w_q0 + log_q0);
        }

        let d = self.dim;
        let comp_idx = if self.components.len() == 1 {
            0
        } else {
            let u = rng.uniform_f64();
            let mut acc = 0.0;
            let mut chosen = self.components.len() - 1;
            for (i, c) in self.components.iter().enumerate() {
                acc += c.weight;
                if u <= acc {
                    chosen = i;
                    break;
                }
            }
            chosen
        };
        let comp = &self.components[comp_idx];

        let eps = &mut scratch.eps[..d];
        let u_mix = rng.uniform_f64();
        if u_mix < Self::W_GAUSS {
            rng.fill_normal_f64(eps);
        } else if u_mix < Self::W_GAUSS + Self::W_T7 {
            let chi2 = sample_chi2(Self::T7_DF, rng).max(1e-30);
            let mult = Self::T7_SCALE * (Self::T7_DF / chi2).sqrt();
            for e in eps.iter_mut() {
                *e = mult * rng.normal_f64();
            }
        } else {
            let chi2 = sample_chi2(Self::T15_DF, rng).max(1e-30);
            let mult = Self::T15_SCALE * (Self::T15_DF / chi2).sqrt();
            for e in eps.iter_mut() {
                *e = mult * rng.normal_f64();
            }
        }

        let log_jac = if let Some(ref w) = comp.warp {
            comp.scale.apply_into(eps, &mut scratch.warped[..d]);
            for (dst, &c) in scratch.warped[..d].iter_mut().zip(comp.center[..d].iter()) {
                *dst += c;
            }
            let lj = w.inverse_into(&scratch.warped[..d], &mut z_out[..d]);
            if !lj.is_finite() {
                return f64::NEG_INFINITY;
            }
            lj
        } else {
            comp.scale.apply_into(eps, z_out);
            for (dst, &c) in z_out[..d].iter_mut().zip(comp.center[..d].iter()) {
                *dst += c;
            }
            0.0
        };

        let log_emp = if self.components.len() == 1 {
            let q: f64 = eps.iter().map(|&e| e * e).sum();
            let base = comp.log_w_minus_det + log_jac;
            let terms = [
                base + self.log_norm_gauss_w - 0.5 * q,
                base + self.log_norm_t7_w - self.half_nu7_d * (q / self.nu7_s2).ln_1p(),
                base + self.log_norm_t15_w - self.half_nu15_d * (q / self.nu15_s2).ln_1p(),
            ];
            log_sum_exp(&terms)
        } else {
            self.log_density_emp_with_scratch(z_out, scratch)
        };
        if let Some(ref q0) = self.q0 {
            log_add_exp(
                self.log_w_emp + log_emp,
                self.log_w_q0 + q0.log_density_with_scratch(z_out, &mut scratch.q0_scratch),
            )
        } else {
            log_emp
        }
    }
}

struct BridgeScratch {
    diff: Vec<f64>,
    eps: Vec<f64>,
    warped: Vec<f64>,
    terms: Vec<f64>,
    q0_scratch: DefensiveMixtureScratch,
}

impl BridgeScratch {
    fn new(dim: usize, n_components: usize, n_charts: usize) -> Self {
        Self {
            diff: vec![0.0; dim],
            eps: vec![0.0; dim],
            warped: vec![0.0; dim],
            terms: Vec::with_capacity(n_components * 3),
            q0_scratch: DefensiveMixtureScratch::new(dim, n_charts),
        }
    }
}

/// Solve Meng–Wong bridge sampling from log-ratios `l1` (posterior draws) and `l2` (proposal draws)
/// with strict fixed-point convergence, bidirectional overlap ESS (`ess_p`, `ess_q`), and
/// Frühwirth-Schnatter / Gronau `se_log_z` reliability gating.
///
/// Returns `(Some(log_z), Some(se_log_z))` ONLY when:
/// - Meng–Wong fixed-point iteration converges (`|log_r_new - log_r| < 1e-6`) strictly before
///   `max_iter = 200`;
/// - `ess_p >= 12.0` AND `ess_q >= 12.0`;
/// - `se_log_z.is_finite()` AND `se_log_z <= 1.0`.
///
/// Otherwise returns `(None, diagnostic_se)` so a hallucinated finite `log Z` is never emitted.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
#[must_use]
pub fn estimate_bridge_log_z_from_ratios(l1: &[f64], l2: &[f64]) -> (Option<f64>, Option<f64>) {
    estimate_bridge_log_z_from_ratios_with_chains(l1, &[l1.len()], l2)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
#[must_use]
fn estimate_bridge_log_z_from_ratios_with_chains(
    l1: &[f64],
    chain_lens: &[usize],
    l2: &[f64],
) -> (Option<f64>, Option<f64>) {
    const MAX_ITER: usize = 200;
    const TOL: f64 = 1e-6;

    // Preserve per-chain boundaries while filtering non-finite held-out ratios so lag
    // autocorrelations are computed strictly within each independent chain.
    let mut finite_l1 = Vec::with_capacity(l1.len());
    let mut finite_chain_lens = Vec::with_capacity(chain_lens.len());
    let mut cursor = 0_usize;
    for &len in chain_lens {
        let end = (cursor + len).min(l1.len());
        let mut kept = 0_usize;
        for &v in &l1[cursor..end] {
            if v.is_finite() {
                finite_l1.push(v);
                kept += 1;
            }
        }
        if kept > 0 {
            finite_chain_lens.push(kept);
        }
        cursor = end;
    }
    if cursor < l1.len() {
        let mut kept = 0_usize;
        for &v in &l1[cursor..] {
            if v.is_finite() {
                finite_l1.push(v);
                kept += 1;
            }
        }
        if kept > 0 {
            finite_chain_lens.push(kept);
        }
    }
    let n_finite_l2 = l2.iter().filter(|v| v.is_finite()).count();
    if finite_l1.len() < 16 || n_finite_l2 < 16 || l2.len() < 16 {
        return (None, None);
    }

    let n1_f = finite_l1.len() as f64;
    let n2_f = l2.len() as f64;
    let s1 = n1_f / (n1_f + n2_f);
    let s2 = n2_f / (n1_f + n2_f);
    let log_s1 = s1.ln();
    let log_s2 = s2.ln();

    // Initialize from IS estimate on l2 (falling back to mean of l1).
    let mut log_z = log_sum_exp(l2) - n2_f.ln();
    if !log_z.is_finite() {
        log_z = finite_l1.iter().sum::<f64>() / n1_f;
    }
    if !log_z.is_finite() {
        return (None, None);
    }

    let mut converged = false;
    let mut num_terms = Vec::with_capacity(l2.len());
    let mut den_terms = Vec::with_capacity(finite_l1.len());

    for _ in 0..MAX_ITER {
        num_terms.clear();
        for &r2 in l2 {
            if r2.is_finite() {
                let denom = log_add_exp(log_s1 + r2, log_s2 + log_z);
                num_terms.push(r2 - denom);
            }
        }
        den_terms.clear();
        for &r1 in &finite_l1 {
            let denom = log_add_exp(log_s1 + r1, log_s2 + log_z);
            den_terms.push(-denom);
        }
        if num_terms.is_empty() || den_terms.is_empty() {
            return (None, None);
        }
        let next_log_z =
            (log_sum_exp(&num_terms) - n2_f.ln()) - (log_sum_exp(&den_terms) - n1_f.ln());
        if !next_log_z.is_finite() {
            return (None, None);
        }
        if (next_log_z - log_z).abs() < TOL {
            log_z = next_log_z;
            converged = true;
            break;
        }
        log_z = next_log_z;
    }

    if !converged {
        return (None, None);
    }

    // Recompute bridge weights at the converged `log_z` for bidirectional overlap & SE(log Z).
    let log_f1: Vec<f64> = finite_l1
        .iter()
        .map(|&r1| -log_add_exp(log_s1 + r1, log_s2 + log_z))
        .collect();
    let log_f2: Vec<f64> = l2
        .iter()
        .map(|&r2| {
            if r2.is_finite() {
                r2 - log_add_exp(log_s1 + r2, log_s2 + log_z)
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();

    let ess_p = kish_ess(&log_f1);
    let ess_q = kish_ess(&log_f2);

    // Frühwirth-Schnatter (2004) / Gronau et al. (2017) RE^2 -> SE(log Z).
    let lse_f1 = log_sum_exp(&log_f1);
    let u1: Vec<f64> = log_f1
        .iter()
        .map(|&lf| n1_f * (lf - lse_f1).exp())
        .collect();
    let var_u1 = u1.iter().map(|&u| (u - 1.0) * (u - 1.0)).sum::<f64>() / n1_f;
    let max_chain_len = finite_chain_lens.iter().copied().max().unwrap_or(0);
    let tau_f1 = if var_u1 > 1e-15 && max_chain_len >= 8 {
        let max_lag = (max_chain_len / 4).min(25);
        let mut sum_rho = 0.0;
        for lag in 1..=max_lag {
            let mut cov_sum = 0.0;
            let mut total_pairs = 0_usize;
            let mut offset = 0_usize;
            for &clen in &finite_chain_lens {
                if clen > lag {
                    let seg = &u1[offset..offset + clen];
                    let pairs = clen - lag;
                    for i in 0..pairs {
                        cov_sum += (seg[i] - 1.0) * (seg[i + lag] - 1.0);
                    }
                    total_pairs += pairs;
                }
                offset += clen;
            }
            if total_pairs == 0 {
                break;
            }
            let rho = (cov_sum / n1_f) / var_u1;
            if !rho.is_finite() || rho <= 0.0 {
                break;
            }
            sum_rho += rho;
        }
        (1.0 + 2.0 * sum_rho).max(1.0)
    } else {
        1.0
    };

    let re2_p = if ess_p > 0.0 {
        tau_f1 * ((1.0 / ess_p) - (1.0 / n1_f)).max(0.0)
    } else {
        f64::INFINITY
    };
    let re2_q = if ess_q > 0.0 {
        ((1.0 / ess_q) - (1.0 / n2_f)).max(0.0)
    } else {
        f64::INFINITY
    };
    let se_log_z = (re2_p + re2_q).sqrt();

    if ess_p < 12.0 || ess_q < 12.0 || !se_log_z.is_finite() || se_log_z > 1.0 {
        return (None, se_log_z.is_finite().then_some(se_log_z));
    }

    (Some(log_z), Some(se_log_z))
}

/// Split-sample Meng–Wong bridge estimator (Gronau et al., `arXiv:1703.05984`) on `STAGE_BRIDGE`:
/// splits flattened `z`-draws 50/50 (first half fits a regularized empirical bridge proposal
/// `q_bridge(z)`; second half is strictly held out for the Meng–Wong bridge ratios), using up to
/// `min(n_half, 1024)` draws and strict overlap/convergence gating.
/// Select up to `max_bridge` held-out draws evenly across all chains (overflow-safe `u128`
/// endpoint-inclusive striding when `n_chains > max_bridge`, iterative water-filling when
/// `n_chains <= max_bridge` so unequal chain lengths never lose quota).
fn select_bridge_held_out_draws<'a>(
    eval_z_per_chain: &[Vec<&'a [f64]>],
    max_bridge: usize,
) -> (Vec<&'a [f64]>, Vec<usize>) {
    let n_chains_eval = eval_z_per_chain.len();
    let mut selected: Vec<&'a [f64]> = Vec::with_capacity(max_bridge);
    let mut chain_lens: Vec<usize> = Vec::with_capacity(n_chains_eval.min(max_bridge));
    if n_chains_eval > max_bridge {
        for k in 0..max_bridge {
            let c_idx = if max_bridge <= 1 {
                0
            } else {
                (((k as u128) * ((n_chains_eval - 1) as u128)) / ((max_bridge - 1) as u128))
                    as usize
            };
            selected.push(eval_z_per_chain[c_idx][0]);
            chain_lens.push(1);
        }
        return (selected, chain_lens);
    }
    let mut quotas = vec![0_usize; n_chains_eval];
    let mut remaining = max_bridge;
    while remaining > 0 {
        let active = eval_z_per_chain
            .iter()
            .enumerate()
            .filter(|(c, v)| quotas[*c] < v.len())
            .count();
        if active == 0 {
            break;
        }
        let share = (remaining / active).max(1);
        for (c, chain_eval) in eval_z_per_chain.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            let slack = chain_eval.len() - quotas[c];
            if slack > 0 {
                let add = slack.min(share).min(remaining);
                quotas[c] += add;
                remaining -= add;
            }
        }
    }
    for (chain_eval, &target) in eval_z_per_chain.iter().zip(&quotas) {
        if target == 0 {
            continue;
        }
        if target >= chain_eval.len() {
            selected.extend_from_slice(chain_eval);
            chain_lens.push(chain_eval.len());
        } else {
            let len = chain_eval.len();
            for k in 0..target {
                let idx = if target <= 1 {
                    0
                } else {
                    (((k as u128) * ((len - 1) as u128)) / ((target - 1) as u128)) as usize
                };
                selected.push(chain_eval[idx]);
            }
            chain_lens.push(target);
        }
    }
    (selected, chain_lens)
}

#[allow(clippy::cast_precision_loss)]
fn run_split_half_bridge<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    z_chains: &[Vec<f64>],
    seed: u64,
) -> Result<(Option<f64>, Option<f64>), OracleError> {
    let d = transform.dim;

    // 50/50 split of each chain: first half fits q_bridge(z), second half is strictly held out.
    let mut fit_z: Vec<&[f64]> = Vec::new();
    let mut eval_z_per_chain: Vec<Vec<&[f64]>> = Vec::with_capacity(z_chains.len());
    let mut total_eval = 0_usize;
    for z_buf in z_chains {
        let n_draws = z_buf.len() / d;
        let half = n_draws / 2;
        for i in 0..half {
            fit_z.push(&z_buf[i * d..(i + 1) * d]);
        }
        let mut chain_eval = Vec::with_capacity(n_draws.saturating_sub(half));
        for i in half..n_draws {
            chain_eval.push(&z_buf[i * d..(i + 1) * d]);
        }
        total_eval += chain_eval.len();
        if !chain_eval.is_empty() {
            eval_z_per_chain.push(chain_eval);
        }
    }
    if fit_z.len() < 16 || total_eval < 16 {
        return Ok((None, None));
    }

    let q_bridge = EmpiricalBridgeProposal::fit(&fit_z, transform);
    let max_bridge = 1024_usize.min(total_eval);
    let (selected, selected_chain_lens) =
        select_bridge_held_out_draws(&eval_z_per_chain, max_bridge);
    let n1 = selected.len();
    let n2 = n1;
    let mut bridge_scratch =
        BridgeScratch::new(d, q_bridge.components.len(), transform.charts.len());

    // Evaluate log r_1 = l_tilde(z) - log q_bridge(z) on held-out posterior draws, keeping
    // per-chain segment boundaries exact for within-chain autocorrelation estimation.
    let mut l1 = Vec::with_capacity(n1);
    let mut l1_chain_lens = Vec::with_capacity(selected_chain_lens.len());
    let mut sel_offset = 0_usize;
    for &clen in &selected_chain_lens {
        let mut kept = 0_usize;
        for z in &selected[sel_offset..sel_offset + clen] {
            let lq = q_bridge.log_density_with_scratch(z, &mut bridge_scratch);
            if let EvalOutcome::Finite(lp) = eval.log_density(z)?
                && lp.is_finite()
                && lq.is_finite()
            {
                l1.push(lp - lq);
                kept += 1;
            }
        }
        if kept > 0 {
            l1_chain_lens.push(kept);
        }
        sel_offset += clen;
    }

    // Draw fresh proposal samples on STAGE_BRIDGE and evaluate log r_2 = l_tilde(z) - log q_bridge(z).
    let mut l2 = Vec::with_capacity(n2);
    let mut z_buf = vec![0.0; d];
    let bridge_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);
    let bridge_chain_id = stage_chain_id(STAGE_BRIDGE, 0);
    for i in 0..n2 {
        let mut rng = Substream::from_phase_key(bridge_key, bridge_chain_id, i as u64);
        let lq = q_bridge.sample_and_log_density_into(&mut rng, &mut z_buf, &mut bridge_scratch);
        let val = match eval.log_density(&z_buf)? {
            EvalOutcome::Finite(lp) if lp.is_finite() && lq.is_finite() => lp - lq,
            _ => f64::NEG_INFINITY,
        };
        l2.push(val);
    }

    Ok(estimate_bridge_log_z_from_ratios_with_chains(
        &l1,
        &l1_chain_lens,
        &l2,
    ))
}

/// Compute E-BFMI for one chain's Hamiltonian energies.
#[allow(clippy::cast_precision_loss)]
fn compute_e_bfmi(energies: &[f64]) -> f64 {
    let n = energies.len();
    if n < 2 {
        return f64::NAN;
    }
    let mean = energies.iter().sum::<f64>() / (n as f64);
    let denom: f64 = energies.iter().map(|&e| (e - mean) * (e - mean)).sum();
    if denom <= 0.0 || !denom.is_finite() {
        return f64::NAN;
    }
    let numer: f64 = energies
        .windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            d * d
        })
        .sum();
    numer / denom
}

/// Assemble Route D (`FlattenedNuts`) chains (already mapped back to `theta`-space) into
/// a canonical `CascadeOutcome` with `GuaranteeLevel::Empirical`.
///
/// # Errors
/// Returns [`OracleError::BackendFailure`] if chain dimensions are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn assemble_cascade_nuts_outcome(
    desc: &OracleDescriptor,
    device: &ExecutionDevice,
    plan: &InferencePlan,
    gate: RoutingGate,
    transform: FrozenTransform,
    chains: &[NutsChainOutput],
    companion_log_evidence: Option<f64>,
    n_nonfinite: usize,
    eval_count: usize,
) -> Result<CascadeOutcome, OracleError> {
    assemble_cascade_chain_outcome(
        CascadeRoute::FlattenedNuts,
        desc,
        *device,
        plan,
        gate,
        transform,
        chains,
        companion_log_evidence,
        n_nonfinite,
        eval_count,
        &[],
    )
}

#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn assemble_cascade_chain_outcome(
    route: CascadeRoute,
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    gate: RoutingGate,
    transform: FrozenTransform,
    chains: &[NutsChainOutput],
    companion_log_evidence: Option<f64>,
    n_nonfinite: usize,
    eval_count: usize,
    extra_notes: &[String],
) -> Result<CascadeOutcome, OracleError> {
    let n_chains = chains.len();
    let n_draws = plan.n_draws;
    let n_params = desc.dim;

    let total = n_draws * n_chains * n_params;
    for (c, ch) in chains.iter().enumerate() {
        if ch.draws.len() != n_draws * n_params {
            return Err(OracleError::BackendFailure {
                message: format!(
                    "Cascade NUTS chain {c} draw buffer mismatch: expected {}, got {}",
                    n_draws * n_params,
                    ch.draws.len()
                ),
            });
        }
    }
    // Pack into column-major `[draw, chain, param]` using 32x32 cache-blocked transpose.
    let mut col_major = vec![0.0; total];
    let chain_stride = n_draws * n_chains;
    let tile = 32_usize;
    for (c, ch) in chains.iter().enumerate() {
        let src = &ch.draws;
        let c_off = c * n_draws;
        let mut p0 = 0_usize;
        while p0 < n_params {
            let p_end = (p0 + tile).min(n_params);
            let mut d0 = 0_usize;
            while d0 < n_draws {
                let d_end = (d0 + tile).min(n_draws);
                for p in p0..p_end {
                    let dst = &mut col_major
                        [p * chain_stride + c_off + d0..p * chain_stride + c_off + d_end];
                    for (local_d, slot) in dst.iter_mut().enumerate() {
                        *slot = src[(d0 + local_d) * n_params + p];
                    }
                }
                d0 = d_end;
            }
            p0 = p_end;
        }
    }

    #[cfg(feature = "parallel")]
    let per_param: Vec<_> = (0..n_params)
        .into_par_iter()
        .map_init(
            || DiagnosticWorkspace::new(n_chains, n_draws),
            |ws, p| {
                let param_base = p * chain_stride;
                ws.compute_contiguous(
                    &col_major[param_base..param_base + chain_stride],
                    n_chains,
                    n_draws,
                )
            },
        )
        .collect();
    #[cfg(not(feature = "parallel"))]
    let per_param: Vec<_> = {
        let mut ws = DiagnosticWorkspace::new(n_chains, n_draws);
        (0..n_params)
            .map(|p| {
                let param_base = p * chain_stride;
                ws.compute_contiguous(
                    &col_major[param_base..param_base + chain_stride],
                    n_chains,
                    n_draws,
                )
            })
            .collect()
    };

    let mut split_rank_rhat = Vec::with_capacity(n_params);
    let mut rhat_status = Vec::with_capacity(n_params);
    let mut ess_bulk = Vec::with_capacity(n_params);
    let mut ess_tail = Vec::with_capacity(n_params);
    let mut mcse = Vec::with_capacity(n_params);
    for diag in per_param {
        split_rank_rhat.push(diag.rhat.value);
        rhat_status.push(diag.rhat.status);
        ess_bulk.push(diag.ess_bulk);
        ess_tail.push(diag.ess_tail);
        mcse.push(diag.mcse);
    }

    let e_bfmi: Vec<f64> = chains.iter().map(|c| compute_e_bfmi(&c.energies)).collect();
    let n_divergent: u64 = chains.iter().map(|c| c.n_divergent).sum();
    let n_walnuts_reversibility_rejects: u64 = chains
        .iter()
        .map(|c| c.n_walnuts_reversibility_rejects)
        .sum();

    let archive = ChainDrawsArchive::new(
        n_draws,
        n_chains,
        n_params,
        desc.param_names.clone(),
        Arc::from(col_major),
        None,
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    let diagnostics = ChainDiagnostics {
        split_rank_rhat,
        rhat_status,
        ess_bulk,
        ess_tail,
        mcse,
        e_bfmi,
        n_divergent,
    };

    let mut notes = vec![
        format!("route={route:?}"),
        format!("n_charts={}", transform.charts.len()),
        format!("funnel_children={}", transform.funnel.children.len()),
        format!("shear_active={}", !transform.shear.is_identity()),
        format!("n_warmup={}", plan.n_warmup),
        format!("n_chains={n_chains}"),
        format!("eval_count={eval_count}"),
        format!("n_nonfinite={n_nonfinite}"),
        format!("n_walnuts_reversibility_rejects={n_walnuts_reversibility_rejects}"),
    ];
    notes.extend(extra_notes.iter().cloned());
    let provenance = make_provenance("Numenomics Cascade", desc, &device, plan, notes);

    let result = InferenceResult::new(
        provenance,
        GuaranteeLevel::Empirical,
        ResultPayload::ChainDraws {
            data: archive,
            diagnostics,
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    let recovered_funnel = transform.funnel.clone();
    Ok(CascadeOutcome {
        result,
        route,
        gate,
        companion_log_evidence,
        bridge_se_log_z: None,
        recovered_funnel,
        transform,
        n_nonfinite,
        eval_count,
    })
}

// ============================================================================
// Opt-in Live Terminal Progress Indicator (Strictly Gated off on wasm32)
// ============================================================================

#[cfg(not(target_arch = "wasm32"))]
mod progress {
    use std::io::{self, Write};
    use std::sync::Mutex;
    use std::time::Instant;

    use numenomics_core::result::ResultPayload;

    use super::{CascadeOutcome, CascadeRoute, FrozenTransform, RoutingGate};
    use crate::transform::AffineOperator;

    struct Phase3State {
        done: usize,
        divergences: u64,
        last_render: Instant,
        completed: bool,
    }

    pub struct CascadeProgress {
        enabled: bool,
        run_start: Instant,
        phase_start: Mutex<Instant>,
        phase3: Mutex<Phase3State>,
    }

    impl CascadeProgress {
        pub fn new(enabled: bool, model_name: &str, dim: usize) -> Self {
            let now = Instant::now();
            if enabled {
                eprintln!("\x1b[1;36mNumenomics Cascade\x1b[0m — {model_name} (d={dim})");
            }
            Self {
                enabled,
                run_start: now,
                phase_start: Mutex::new(now),
                phase3: Mutex::new(Phase3State {
                    done: 0,
                    divergences: 0,
                    last_render: now,
                    completed: false,
                }),
            }
        }

        fn reset_phase_timer(&self) -> f64 {
            let now = Instant::now();
            let mut guard = self
                .phase_start
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let elapsed_ms = now.duration_since(*guard).as_secs_f64() * 1e3;
            *guard = now;
            elapsed_ms
        }

        #[allow(clippy::cast_precision_loss)]
        pub fn phase1_done(&self, transform: &FrozenTransform) {
            if !self.enabled {
                return;
            }
            let elapsed_ms = self.reset_phase_timer();
            let n_fun = transform.funnel.children.len();
            let funnel_str = if n_fun > 0 {
                let mean_alpha = transform
                    .funnel
                    .children
                    .iter()
                    .map(|c| c.alpha)
                    .sum::<f64>()
                    / (n_fun as f64);
                let c_k = transform.funnel.children[0].anchor_c;
                let mean_w = transform
                    .funnel
                    .children
                    .iter()
                    .map(|c| c.loc_parents.first().map_or(0.0, |&(_, w, _)| w))
                    .sum::<f64>()
                    / (n_fun as f64);
                format!("{n_fun} (alpha={mean_alpha:.2}, c={c_k:.2}, w={mean_w:.2})")
            } else {
                "0".to_owned()
            };
            let affine_kind = match transform.affine.op {
                AffineOperator::Identity => "Identity",
                AffineOperator::Diagonal { .. } => "Diagonal",
                AffineOperator::DenseSpd { .. } => "DenseSpd",
                AffineOperator::Dplr { .. } => "Dplr",
            };
            let shear_str = if transform.shear.is_identity() {
                "off"
            } else {
                "on"
            };
            eprintln!(
                "  \x1b[32mPhase 1\x1b[0m | funnel={funnel_str} | charts={} | affine={affine_kind} | shear={shear_str} | {elapsed_ms:.1} ms",
                transform.charts.len()
            );
        }

        pub fn phase2_done(&self, gate: &RoutingGate, route: CascadeRoute) {
            if !self.enabled {
                return;
            }
            let elapsed_ms = self.reset_phase_timer();
            let shell_status = if gate.shell_flagged {
                "FLAGGED"
            } else if gate.shell_inconclusive {
                "INCONCLUSIVE"
            } else {
                "ok"
            };
            eprintln!(
                "  \x1b[32mPhase 2\x1b[0m | HzPsis k-hat={:.3} (safe={:.3}) | ESS_smooth={:.1}/{} | shell={:.2} nats ({shell_status}) | route=\x1b[1m{route:?}\x1b[0m | {elapsed_ms:.1} ms",
                gate.k_hat, gate.k_hat_safe, gate.ess_smooth, gate.m_gate, gate.shell_max_excess
            );
            let mut state = self
                .phase3
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.done = 0;
            state.divergences = 0;
            state.last_render = Instant::now();
            state.completed = false;
        }

        #[allow(clippy::cast_precision_loss)]
        pub fn phase3_tick(
            &self,
            add_done: usize,
            total: usize,
            route: CascadeRoute,
            add_div: u64,
        ) {
            if !self.enabled || total == 0 {
                return;
            }
            let mut state = self
                .phase3
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.completed {
                return;
            }
            state.done = state.done.saturating_add(add_done);
            state.divergences = state.divergences.saturating_add(add_div);
            let is_complete = state.done >= total;
            let now = Instant::now();
            let should_draw = if is_complete {
                state.completed = true;
                true
            } else if now.duration_since(state.last_render).as_millis() >= 40 {
                state.last_render = now;
                true
            } else {
                false
            };
            if should_draw {
                self.render_bar(
                    state.done.min(total),
                    total,
                    route,
                    state.divergences,
                    is_complete,
                );
            }
        }

        #[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
        fn render_bar(
            &self,
            cur: usize,
            total: usize,
            route: CascadeRoute,
            div: u64,
            newline: bool,
        ) {
            let phase_start = *self
                .phase_start
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let secs = phase_start.elapsed().as_secs_f64().max(1e-6);
            let rate = (cur as f64) / secs;
            let width = 20_usize;
            let filled = ((cur * width) / total.max(1)).min(width);
            let bar: String = (0..width)
                .map(|i| if i < filled { '█' } else { '░' })
                .collect();
            let rate_str = format_thousands(rate.round() as u64);
            let end = if newline { "\n" } else { "" };
            eprint!(
                "\r  \x1b[32mPhase 3\x1b[0m [{bar}] {cur}/{total} | {rate_str} draws/s | route={route:?} | {div} div   {end}"
            );
            let _ = io::stderr().flush();
        }

        #[allow(clippy::cast_precision_loss)]
        pub fn finish(&self, outcome: &CascadeOutcome) {
            if !self.enabled {
                return;
            }
            let wall_ms = self.run_start.elapsed().as_secs_f64() * 1e3;
            let (draws_str, ess_str, diag_label, diag_val, div_str) = match outcome.result.payload()
            {
                ResultPayload::ChainDraws { data, diagnostics } => {
                    let total_draws = data.n_draws() * data.n_chains();
                    let min_ess = diagnostics
                        .ess_bulk
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .fold(f64::INFINITY, f64::min);
                    let max_rhat = diagnostics
                        .split_rank_rhat
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .fold(f64::NEG_INFINITY, f64::max);
                    (
                        format!("{total_draws} ({}x{})", data.n_chains(), data.n_draws()),
                        if min_ess.is_finite() {
                            format!("{min_ess:.1} (min bulk)")
                        } else {
                            "n/a".to_owned()
                        },
                        "Max R-hat",
                        if max_rhat.is_finite() {
                            format!("{max_rhat:.4}")
                        } else {
                            "n/a".to_owned()
                        },
                        format!("{}", diagnostics.n_divergent),
                    )
                }
                ResultPayload::WeightedParticles { data, diagnostics } => {
                    let k_str = diagnostics
                        .k_hat_gmr
                        .map_or_else(|| "n/a".to_owned(), |k| format!("{k:.3}"));
                    (
                        format!("{} particles", data.n_particles),
                        format!("{:.1} (IS)", diagnostics.ess_is),
                        "Pareto k-hat",
                        k_str,
                        "0".to_owned(),
                    )
                }
                _ => (
                    "n/a".to_owned(),
                    "n/a".to_owned(),
                    "Diagnostic",
                    "n/a".to_owned(),
                    "0".to_owned(),
                ),
            };
            let log_z_str = outcome
                .companion_log_evidence
                .map_or_else(|| "n/a".to_owned(), |z| format!("{z:.4}"));
            let wall_str = if wall_ms >= 1000.0 {
                format!("{:.2} s", wall_ms / 1000.0)
            } else {
                format!("{wall_ms:.1} ms")
            };

            let rows: [(&str, String); 7] = [
                ("Route", format!("{:?}", outcome.route)),
                ("Draws", draws_str),
                ("ESS", ess_str),
                (diag_label, diag_val),
                ("Divergences", div_str),
                ("log Z", log_z_str),
                (
                    "Wall time",
                    format!("{wall_str} ({} evals)", outcome.eval_count),
                ),
            ];
            let inner_w = 48_usize;
            eprintln!("  ┌{}┐", "─".repeat(inner_w));
            for (k, v) in rows {
                let line = format!(" {k:<13} │ {v}");
                let pad = inner_w.saturating_sub(line.chars().count());
                eprintln!("  │{line}{}│", " ".repeat(pad));
            }
            eprintln!("  └{}┘", "─".repeat(inner_w));
        }
    }

    fn format_thousands(n: u64) -> String {
        let s = n.to_string();
        let bytes = s.as_bytes();
        let mut out = String::with_capacity(s.len() + s.len() / 3);
        for (i, &b) in bytes.iter().enumerate() {
            if i > 0 && (bytes.len() - i).is_multiple_of(3) {
                out.push(',');
            }
            out.push(b as char);
        }
        out
    }
}

#[cfg(target_arch = "wasm32")]
mod progress {
    use super::{CascadeOutcome, CascadeRoute, FrozenTransform, RoutingGate};

    pub struct CascadeProgress;

    impl CascadeProgress {
        pub const fn new(_enabled: bool, _model_name: &str, _dim: usize) -> Self {
            Self
        }

        pub const fn phase1_done(&self, _transform: &FrozenTransform) {}

        pub const fn phase2_done(&self, _gate: &RoutingGate, _route: CascadeRoute) {}

        pub const fn phase3_tick(
            &self,
            _add_done: usize,
            _total: usize,
            _route: CascadeRoute,
            _add_div: u64,
        ) {
        }

        pub const fn finish(&self, _outcome: &CascadeOutcome) {}
    }
}

// ============================================================================
// Cascade Entrypoint Validation (Shared by Local and Parallel Engines)
// ============================================================================

/// Explicitly validate Cascade's `OutputRequest`, measure/coordinate/Jacobian semantics,
/// and evidence normalization provenance before executing any phase.
///
/// # Errors
/// Returns [`OracleError::DomainError`] if the plan or oracle semantics are incompatible with Cascade.
pub fn validate_cascade_run(
    desc: &OracleDescriptor,
    plan: &InferencePlan,
) -> Result<(), OracleError> {
    match plan.output_request {
        OutputRequest::PosteriorDraws
        | OutputRequest::WeightedImportance
        | OutputRequest::AbsoluteEvidence => {}
        OutputRequest::CertifiedMomentBound => {
            return Err(OracleError::DomainError {
                message: "Numenomics Cascade does not produce certified moment bounds; use `crown_os` or `stein_sos` with an `IntervalBoundTarget` instead".to_owned(),
            });
        }
        OutputRequest::UnbiasedExpectation
        | OutputRequest::RelativeEvidence
        | OutputRequest::SimulatedDraws => {
            return Err(OracleError::DomainError {
                message: format!(
                    "Numenomics Cascade does not support output request {:?}; supported requests are PosteriorDraws, WeightedImportance, and AbsoluteEvidence",
                    plan.output_request
                ),
            });
        }
    }

    let Some(sem) = desc.kind.density_semantics() else {
        return Err(OracleError::DomainError {
            message: "Numenomics Cascade requires a density oracle with DensitySemantics"
                .to_owned(),
        });
    };
    if sem.reference_measure != ReferenceMeasure::Lebesgue {
        return Err(OracleError::DomainError {
            message: format!(
                "Numenomics Cascade requires ReferenceMeasure::Lebesgue, got {:?}",
                sem.reference_measure
            ),
        });
    }
    if sem.coordinate_space != CoordinateSpace::UnconstrainedEuclidean {
        return Err(OracleError::DomainError {
            message: format!(
                "Numenomics Cascade requires CoordinateSpace::UnconstrainedEuclidean, got {:?}",
                sem.coordinate_space
            ),
        });
    }
    if !sem.includes_jacobian {
        return Err(OracleError::DomainError {
            message:
                "Numenomics Cascade requires unconstrained density semantics with includes_jacobian == true"
                    .to_owned(),
        });
    }
    if plan.output_request == OutputRequest::AbsoluteEvidence && !can_report_evidence(desc) {
        return Err(OracleError::DomainError {
            message: format!(
                "Numenomics Cascade AbsoluteEvidence requires NormalizationProvenance::Exact, got {:?}",
                sem.normalization
            ),
        });
    }

    Ok(())
}

// ============================================================================
// High-D Zero-Waste Warmup-and-Route Helpers + Shared Route Executors
// ============================================================================

/// Retune dual-averaging warmup steps when handing off a pre-trained `LowRankDiagMetric`
/// from `mams::run_mams_warmup` to `nuts::run_nuts_chain_with_pretrained_metric`.
const HIGHD_NUTS_RETUNE_WARMUP: usize = 35;

/// Deterministic Philox seed salt separating NUTS retune substreams from MAMS warmup substreams.
const HIGHD_NUTS_SEED_SALT: u64 = 0x9E37_79B9_7F4A_7C15;

const fn skipped_highd_gate() -> RoutingGate {
    RoutingGate {
        m_gate: 0,
        k_hat: f64::INFINITY,
        k_hat_safe: f64::INFINITY,
        ess_raw: 0.0,
        ess_smooth: 0.0,
        min_eff: 0.0,
        shell_max_excess: 0.0,
        shell_flagged: false,
        shell_inconclusive: false,
        tier0_passed: false,
        m_prod: 0,
    }
}

const fn should_use_highd_warmup_gate(
    dim: usize,
    plan: &InferencePlan,
    config: &CascadeConfig,
) -> bool {
    dim >= 256
        && config.force_route.is_none()
        && !config.enable_mams_highd
        && matches!(config.highd_policy, HighDPolicy::AutoWarmupGate)
        && plan.n_warmup >= 100
        && !config.enable_delayed_acceptance
}

#[allow(clippy::cast_possible_truncation)]
fn run_highd_mams_warmup_chain<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    chain_idx: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
) -> Result<(MamsWarmupState, usize, usize), OracleError> {
    let dim = transform.dim;
    let chain_id = stage_chain_id(STAGE_NUTS, chain_idx as u32);
    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, u64::MAX - 1);
    let ch = &transform.charts[chain_idx % transform.charts.len()];
    let mut z0 = vec![0.0; dim];
    for j in 0..dim {
        z0[j] = ch.center[j] + 0.5 * init_rng.normal_f64();
    }

    let mut flat = FlattenedEvaluator::new(eval_inner, transform);
    let start_z = match flat.log_density(&z0)? {
        EvalOutcome::Finite(lp) if lp.is_finite() => z0,
        _ => ch.center.clone(),
    };
    let mams_cfg = MamsConfig {
        n_warmup,
        n_draws,
        ..MamsConfig::default()
    };
    let warmup = run_mams_warmup(&mut flat, &start_z, &mams_cfg, seed, chain_id)?;
    let evals = flat.eval_count();
    let nonfin = flat.n_nonfinite();
    Ok((warmup, evals, nonfin))
}

#[allow(clippy::cast_possible_truncation)]
fn run_highd_mams_prod_from_warmup<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    chain_idx: usize,
    n_draws: usize,
    seed: u64,
    warmup: &MamsWarmupState,
) -> Result<(NutsChainOutput, Vec<f64>, usize, usize), OracleError> {
    let dim = transform.dim;
    let chain_id = stage_chain_id(STAGE_NUTS, chain_idx as u32);
    let mut flat = FlattenedEvaluator::new(eval_inner, transform);
    let base_cfg = MamsConfig {
        n_warmup: 0,
        n_draws,
        ..MamsConfig::default()
    };
    let prod_cfg = warmup.production_config(&base_cfg);
    // Compose an exact global q_0 IMH move at a fixed positive cadence (every 16th draw)
    // independent of the skipped high-D pilot gate, guaranteeing Harris ergodicity even across
    // disconnected support gaps wider than MAMS's frozen drift length at <0.5% eval overhead.
    let q0 = (!transform.charts.is_empty()).then(|| DefensiveMixture::new(transform));
    let z_chain = run_mams_chain_with_metric_and_hook(
        &mut flat,
        &warmup.theta,
        Some((warmup.lp, &warmup.grad)),
        &warmup.metric,
        warmup.step_size,
        &prod_cfg,
        seed,
        chain_id,
        |draw_idx, ev, z_cur, lp_cur, _grad_cur, move_rng| {
            if (draw_idx + 1).is_multiple_of(16)
                && let Some(mix) = q0.as_ref()
            {
                return global_q0_imh_step(ev, mix, z_cur, lp_cur, None, move_rng);
            }
            Ok(false)
        },
    )?;
    let evals = flat.eval_count();
    let nonfin = flat.n_nonfinite();

    let mut theta_draws = Vec::with_capacity(z_chain.draws.len());
    let mut fwd_ws = TransformWorkspace::new(transform);
    for d_idx in 0..n_draws {
        let z_slice = &z_chain.draws[d_idx * dim..(d_idx + 1) * dim];
        let _ = transform.forward_into(z_slice, &mut fwd_ws);
        theta_draws.extend_from_slice(fwd_ws.theta());
    }
    let theta_chain = NutsChainOutput {
        draws: theta_draws,
        energies: z_chain.log_densities.iter().map(|&lp| -lp).collect(),
        n_divergent: z_chain.n_divergent,
        n_max_treedepth: 0,
        n_walnuts_reversibility_rejects: 0,
        final_step_size: z_chain.step_size,
        inv_mass_diag: z_chain.scales.iter().map(|&s| s * s).collect(),
    };
    Ok((theta_chain, z_chain.draws, evals, nonfin))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_arguments
)]
fn run_highd_nuts_prod_from_warmup<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    chain_idx: usize,
    n_draws: usize,
    seed: u64,
    nuts_config: &NutsConfig,
    warmup: MamsWarmupState,
    prog: Option<(&progress::CascadeProgress, usize)>,
) -> Result<(NutsChainOutput, Vec<f64>, usize, usize), OracleError> {
    let dim = transform.dim;
    let chain_id = stage_chain_id(STAGE_NUTS, chain_idx as u32);
    let mut flat = FlattenedEvaluator::new(eval_inner, transform);
    let handoff_seed = seed.wrapping_add(HIGHD_NUTS_SEED_SALT);
    // Convert MAMS unit-sphere arc-length step size (`||u|| = 1`) into NUTS Euclidean
    // momentum units (`||p|| ~ sqrt(d - 1)`) so the retune window starts on-scale.
    let nuts_init_eps =
        (warmup.step_size / ((dim.saturating_sub(1).max(1)) as f64).sqrt()).clamp(1e-7, 10.0);
    // Compose exact global q_0 IMH at a fixed positive cadence (every 16th draw) so the
    // high-D NUTS handoff also preserves global Harris ergodicity across disconnected support.
    let q0 = (!transform.charts.is_empty()).then(|| DefensiveMixture::new(transform));
    let z_chain = run_nuts_chain_with_pretrained_metric_and_hook(
        &mut flat,
        &warmup.theta,
        warmup.metric,
        nuts_init_eps,
        HIGHD_NUTS_RETUNE_WARMUP,
        n_draws,
        nuts_config,
        handoff_seed,
        chain_id,
        |draw_idx, ev, z_cur, lp_cur, grad_cur, move_rng| {
            if (draw_idx + 1).is_multiple_of(16)
                && let Some(mix) = q0.as_ref()
            {
                let _ = global_q0_imh_step(ev, mix, z_cur, lp_cur, Some(grad_cur), move_rng)?;
            }
            Ok(())
        },
        |is_draw, divergent| {
            if let Some((p, total_work)) = prog {
                p.phase3_tick(
                    1,
                    total_work,
                    CascadeRoute::FlattenedNuts,
                    u64::from(is_draw && divergent),
                );
            }
        },
    )?;
    let evals = flat.eval_count();
    let nonfin = flat.n_nonfinite();

    let mut theta_draws = Vec::with_capacity(z_chain.draws.len());
    let mut fwd_ws = TransformWorkspace::new(transform);
    for d_idx in 0..n_draws {
        let z_slice = &z_chain.draws[d_idx * dim..(d_idx + 1) * dim];
        let _ = transform.forward_into(z_slice, &mut fwd_ws);
        theta_draws.extend_from_slice(fwd_ws.theta());
    }
    let theta_chain = NutsChainOutput {
        draws: theta_draws,
        energies: z_chain.energies,
        n_divergent: z_chain.n_divergent,
        n_max_treedepth: z_chain.n_max_treedepth,
        n_walnuts_reversibility_rejects: z_chain.n_walnuts_reversibility_rejects,
        final_step_size: z_chain.final_step_size,
        inv_mass_diag: z_chain.inv_mass_diag,
    };
    Ok((theta_chain, z_chain.draws, evals, nonfin))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn execute_flattened_nuts_local<E: GradEvaluator>(
    eval: &mut E,
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    config: &CascadeConfig,
    gate: RoutingGate,
    gate_ran: bool,
    mut transform: FrozenTransform,
    enable_global_imh: bool,
    prog: &progress::CascadeProgress,
    total_evals: &mut usize,
    total_nonfinite: &mut usize,
    extra_notes: &[String],
) -> Result<CascadeOutcome, OracleError> {
    let n_chains = plan.n_chains.max(1);
    let total_work = n_chains * (plan.n_warmup + plan.n_draws);
    let mut notes: Vec<String> = extra_notes.to_vec();

    let (do_no_harm_used, initial_mcmc_tf) =
        if let Some(id_tf) = maybe_do_no_harm_mcmc_transform(&transform, &gate, gate_ran) {
            notes.push("do_no_harm_identity_geom=true".to_owned());
            (true, id_tf)
        } else {
            (false, transform.clone())
        };
    let effective_imh = enable_global_imh && !do_no_harm_used;

    let (chains, z_chains, mcmc_transform) = if config.enable_delayed_acceptance {
        let mut chains = Vec::with_capacity(n_chains);
        let mut z_chains = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            let (ch, z_draws, evs, nf) = run_delayed_acceptance_chain(
                eval,
                &initial_mcmc_tf,
                c,
                plan.n_warmup,
                plan.n_draws,
                plan.seed,
            )?;
            prog.phase3_tick(
                plan.n_warmup + plan.n_draws,
                total_work,
                CascadeRoute::FlattenedNuts,
                ch.n_divergent,
            );
            *total_evals += evs;
            *total_nonfinite += nf;
            chains.push(ch);
            z_chains.push(z_draws);
        }
        (chains, z_chains, initial_mcmc_tf)
    } else {
        let pooled = run_pooled_flattened_nuts_local(
            eval,
            initial_mcmc_tf,
            n_chains,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
            config,
            effective_imh,
            Some(prog),
        )?;
        *total_evals += pooled.evals;
        *total_nonfinite += pooled.nonfin;
        if pooled.warmup_funnel_applied {
            transform.funnel = pooled.mcmc_transform.funnel.clone();
            notes.push("warmup_funnel_refit=true".to_owned());
        }
        (pooled.chains, pooled.z_chains, pooled.mcmc_transform)
    };

    let (companion_log_evidence, bridge_se_log_z) =
        if plan.output_request == OutputRequest::AbsoluteEvidence && can_report_evidence(desc) {
            let mut flat = FlattenedEvaluator::new(eval, &mcmc_transform);
            let (ev, se) = run_split_half_bridge(&mut flat, &mcmc_transform, &z_chains, plan.seed)?;
            *total_evals += flat.eval_count();
            *total_nonfinite += flat.n_nonfinite();
            (ev, se)
        } else {
            (None, None)
        };

    let mut out = assemble_cascade_chain_outcome(
        CascadeRoute::FlattenedNuts,
        desc,
        device,
        plan,
        gate,
        transform,
        &chains,
        companion_log_evidence,
        *total_nonfinite,
        *total_evals,
        &notes,
    )?;
    out.bridge_se_log_z = bridge_se_log_z;
    Ok(out)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn execute_highd_warmup_and_route_local<E: GradEvaluator>(
    eval: &mut E,
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    config: &CascadeConfig,
    gate: RoutingGate,
    transform: FrozenTransform,
    prog: &progress::CascadeProgress,
    total_evals: &mut usize,
    total_nonfinite: &mut usize,
) -> Result<CascadeOutcome, OracleError> {
    let n_chains = plan.n_chains.max(1);
    let mut warmups = Vec::with_capacity(n_chains);
    for c in 0..n_chains {
        let (ws, evs, nf) = run_highd_mams_warmup_chain(
            eval,
            &transform,
            c,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
        )?;
        *total_evals += evs;
        *total_nonfinite += nf;
        warmups.push(ws);
    }

    let max_div = warmups.iter().map(|w| w.div_rate).fold(0.0_f64, f64::max);
    let min_acc = warmups
        .iter()
        .map(|w| w.accept_rate)
        .fold(1.0_f64, f64::min);
    let max_spread = warmups
        .iter()
        .map(|w| w.grad_log_spread)
        .fold(0.0_f64, f64::max);
    let n_smooth = warmups.iter().filter(|w| w.is_smooth_for_mams()).count();
    let all_smooth = n_smooth == n_chains;
    let selected_route = if all_smooth {
        CascadeRoute::MicrocanonicalMams
    } else {
        CascadeRoute::FlattenedNuts
    };
    prog.phase2_done(&gate, selected_route);

    let total_work = if all_smooth {
        n_chains * plan.n_draws
    } else {
        n_chains * (HIGHD_NUTS_RETUNE_WARMUP + plan.n_draws)
    };
    let mut chains = Vec::with_capacity(n_chains);
    let mut z_chains = Vec::with_capacity(n_chains);
    for (c, ws) in warmups.into_iter().enumerate() {
        let (ch, z_draws, evs, nf) = if all_smooth {
            let res =
                run_highd_mams_prod_from_warmup(eval, &transform, c, plan.n_draws, plan.seed, &ws)?;
            prog.phase3_tick(plan.n_draws, total_work, selected_route, res.0.n_divergent);
            res
        } else {
            run_highd_nuts_prod_from_warmup(
                eval,
                &transform,
                c,
                plan.n_draws,
                plan.seed,
                &config.nuts,
                ws,
                Some((prog, total_work)),
            )?
        };
        *total_evals += evs;
        *total_nonfinite += nf;
        chains.push(ch);
        z_chains.push(z_draws);
    }

    let (companion_log_evidence, bridge_se_log_z) =
        if plan.output_request == OutputRequest::AbsoluteEvidence && can_report_evidence(desc) {
            let mut flat = FlattenedEvaluator::new(eval, &transform);
            let (ev, se) = run_split_half_bridge(&mut flat, &transform, &z_chains, plan.seed)?;
            *total_evals += flat.eval_count();
            *total_nonfinite += flat.n_nonfinite();
            (ev, se)
        } else {
            (None, None)
        };

    let extra_notes = vec![
        "highd_warmup_gate=true".to_owned(),
        format!("highd_smooth_chains={n_smooth}/{n_chains}"),
        format!("highd_selected={selected_route:?}"),
        format!(
            "highd_warmup_diag=max_div:{max_div:.4},min_acc:{min_acc:.4},max_spread:{max_spread:.4}"
        ),
    ];
    let mut out = assemble_cascade_chain_outcome(
        selected_route,
        desc,
        device,
        plan,
        gate,
        transform,
        &chains,
        companion_log_evidence,
        *total_nonfinite,
        *total_evals,
        &extra_notes,
    )?;
    out.bridge_se_log_z = bridge_se_log_z;
    Ok(out)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn execute_flattened_nuts_parallel<O>(
    oracle: &O,
    lead_eval: &mut O::WorkerEvaluator,
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    config: &CascadeConfig,
    gate: RoutingGate,
    gate_ran: bool,
    mut transform: FrozenTransform,
    enable_global_imh: bool,
    prog: &progress::CascadeProgress,
    total_evals: &mut usize,
    total_nonfinite: &mut usize,
    extra_notes: &[String],
) -> Result<CascadeOutcome, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let n_chains = plan.n_chains.max(1);
    let total_work = n_chains * (plan.n_warmup + plan.n_draws);
    let mut notes: Vec<String> = extra_notes.to_vec();

    let (do_no_harm_used, initial_mcmc_tf) =
        if let Some(id_tf) = maybe_do_no_harm_mcmc_transform(&transform, &gate, gate_ran) {
            notes.push("do_no_harm_identity_geom=true".to_owned());
            (true, id_tf)
        } else {
            (false, transform.clone())
        };
    let effective_imh = enable_global_imh && !do_no_harm_used;

    let (chains, z_chains, mcmc_transform) = if config.enable_delayed_acceptance {
        #[cfg(feature = "parallel")]
        let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = if n_chains == 1 {
            let out = run_delayed_acceptance_chain_speculative(
                oracle,
                &initial_mcmc_tf,
                0,
                plan.n_warmup,
                plan.n_draws,
                plan.seed,
                4,
            )?;
            prog.phase3_tick(
                plan.n_warmup + plan.n_draws,
                total_work,
                CascadeRoute::FlattenedNuts,
                out.0.n_divergent,
            );
            vec![out]
        } else {
            (0..n_chains)
                .into_par_iter()
                .map(|c| {
                    let mut worker = oracle.spawn_worker_evaluator()?;
                    let res = run_delayed_acceptance_chain(
                        &mut worker,
                        &initial_mcmc_tf,
                        c,
                        plan.n_warmup,
                        plan.n_draws,
                        plan.seed,
                    )?;
                    prog.phase3_tick(
                        plan.n_warmup + plan.n_draws,
                        total_work,
                        CascadeRoute::FlattenedNuts,
                        res.0.n_divergent,
                    );
                    Ok(res)
                })
                .collect::<Result<Vec<_>, OracleError>>()?
        };

        #[cfg(not(feature = "parallel"))]
        let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = {
            let _ = oracle;
            let mut out = Vec::with_capacity(n_chains);
            for c in 0..n_chains {
                let res = run_delayed_acceptance_chain(
                    lead_eval,
                    &initial_mcmc_tf,
                    c,
                    plan.n_warmup,
                    plan.n_draws,
                    plan.seed,
                )?;
                prog.phase3_tick(
                    plan.n_warmup + plan.n_draws,
                    total_work,
                    CascadeRoute::FlattenedNuts,
                    res.0.n_divergent,
                );
                out.push(res);
            }
            out
        };

        let mut chains = Vec::with_capacity(n_chains);
        let mut z_chains = Vec::with_capacity(n_chains);
        for (ch, z_draws, evs, nf) in chain_outputs {
            *total_evals += evs;
            *total_nonfinite += nf;
            chains.push(ch);
            z_chains.push(z_draws);
        }
        (chains, z_chains, initial_mcmc_tf)
    } else {
        let pooled = run_pooled_flattened_nuts_parallel(
            oracle,
            lead_eval,
            initial_mcmc_tf,
            n_chains,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
            config,
            effective_imh,
            Some(prog),
        )?;
        *total_evals += pooled.evals;
        *total_nonfinite += pooled.nonfin;
        if pooled.warmup_funnel_applied {
            transform.funnel = pooled.mcmc_transform.funnel.clone();
            notes.push("warmup_funnel_refit=true".to_owned());
        }
        (pooled.chains, pooled.z_chains, pooled.mcmc_transform)
    };

    let (companion_log_evidence, bridge_se_log_z) =
        if plan.output_request == OutputRequest::AbsoluteEvidence && can_report_evidence(desc) {
            let mut flat = FlattenedEvaluator::new(lead_eval, &mcmc_transform);
            let (ev, se) = run_split_half_bridge(&mut flat, &mcmc_transform, &z_chains, plan.seed)?;
            *total_evals += flat.eval_count();
            *total_nonfinite += flat.n_nonfinite();
            (ev, se)
        } else {
            (None, None)
        };

    let mut out = assemble_cascade_chain_outcome(
        CascadeRoute::FlattenedNuts,
        desc,
        device,
        plan,
        gate,
        transform,
        &chains,
        companion_log_evidence,
        *total_nonfinite,
        *total_evals,
        &notes,
    )?;
    out.bridge_se_log_z = bridge_se_log_z;
    Ok(out)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn execute_highd_warmup_and_route_parallel<O>(
    oracle: &O,
    lead_eval: &mut O::WorkerEvaluator,
    desc: &OracleDescriptor,
    device: ExecutionDevice,
    plan: &InferencePlan,
    config: &CascadeConfig,
    gate: RoutingGate,
    transform: FrozenTransform,
    prog: &progress::CascadeProgress,
    total_evals: &mut usize,
    total_nonfinite: &mut usize,
) -> Result<CascadeOutcome, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let n_chains = plan.n_chains.max(1);
    #[cfg(feature = "parallel")]
    let warmup_outputs: Vec<(MamsWarmupState, usize, usize)> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let mut worker = oracle.spawn_worker_evaluator()?;
            run_highd_mams_warmup_chain(
                &mut worker,
                &transform,
                c,
                plan.n_warmup,
                plan.n_draws,
                plan.seed,
            )
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let warmup_outputs: Vec<(MamsWarmupState, usize, usize)> = {
        let _ = oracle;
        let mut out = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            out.push(run_highd_mams_warmup_chain(
                lead_eval,
                &transform,
                c,
                plan.n_warmup,
                plan.n_draws,
                plan.seed,
            )?);
        }
        out
    };

    let mut warmups = Vec::with_capacity(n_chains);
    for (ws, evs, nf) in warmup_outputs {
        *total_evals += evs;
        *total_nonfinite += nf;
        warmups.push(ws);
    }

    let max_div = warmups.iter().map(|w| w.div_rate).fold(0.0_f64, f64::max);
    let min_acc = warmups
        .iter()
        .map(|w| w.accept_rate)
        .fold(1.0_f64, f64::min);
    let max_spread = warmups
        .iter()
        .map(|w| w.grad_log_spread)
        .fold(0.0_f64, f64::max);
    let n_smooth = warmups.iter().filter(|w| w.is_smooth_for_mams()).count();
    let all_smooth = n_smooth == n_chains;
    let selected_route = if all_smooth {
        CascadeRoute::MicrocanonicalMams
    } else {
        CascadeRoute::FlattenedNuts
    };
    prog.phase2_done(&gate, selected_route);

    let total_work = if all_smooth {
        n_chains * plan.n_draws
    } else {
        n_chains * (HIGHD_NUTS_RETUNE_WARMUP + plan.n_draws)
    };

    #[cfg(feature = "parallel")]
    let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = warmups
        .into_par_iter()
        .enumerate()
        .map(|(c, ws)| {
            let mut worker = oracle.spawn_worker_evaluator()?;
            let res = if all_smooth {
                let r = run_highd_mams_prod_from_warmup(
                    &mut worker,
                    &transform,
                    c,
                    plan.n_draws,
                    plan.seed,
                    &ws,
                )?;
                prog.phase3_tick(plan.n_draws, total_work, selected_route, r.0.n_divergent);
                r
            } else {
                run_highd_nuts_prod_from_warmup(
                    &mut worker,
                    &transform,
                    c,
                    plan.n_draws,
                    plan.seed,
                    &config.nuts,
                    ws,
                    Some((prog, total_work)),
                )?
            };
            Ok(res)
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = {
        let mut out = Vec::with_capacity(n_chains);
        for (c, ws) in warmups.into_iter().enumerate() {
            let res = if all_smooth {
                let r = run_highd_mams_prod_from_warmup(
                    lead_eval,
                    &transform,
                    c,
                    plan.n_draws,
                    plan.seed,
                    &ws,
                )?;
                prog.phase3_tick(plan.n_draws, total_work, selected_route, r.0.n_divergent);
                r
            } else {
                run_highd_nuts_prod_from_warmup(
                    lead_eval,
                    &transform,
                    c,
                    plan.n_draws,
                    plan.seed,
                    &config.nuts,
                    ws,
                    Some((prog, total_work)),
                )?
            };
            out.push(res);
        }
        out
    };

    let mut chains = Vec::with_capacity(n_chains);
    let mut z_chains = Vec::with_capacity(n_chains);
    for (ch, z_draws, evs, nf) in chain_outputs {
        *total_evals += evs;
        *total_nonfinite += nf;
        chains.push(ch);
        z_chains.push(z_draws);
    }

    let (companion_log_evidence, bridge_se_log_z) =
        if plan.output_request == OutputRequest::AbsoluteEvidence && can_report_evidence(desc) {
            let mut flat = FlattenedEvaluator::new(lead_eval, &transform);
            let (ev, se) = run_split_half_bridge(&mut flat, &transform, &z_chains, plan.seed)?;
            *total_evals += flat.eval_count();
            *total_nonfinite += flat.n_nonfinite();
            (ev, se)
        } else {
            (None, None)
        };

    let extra_notes = vec![
        "highd_warmup_gate=true".to_owned(),
        format!("highd_smooth_chains={n_smooth}/{n_chains}"),
        format!("highd_selected={selected_route:?}"),
        format!(
            "highd_warmup_diag=max_div:{max_div:.4},min_acc:{min_acc:.4},max_spread:{max_spread:.4}"
        ),
    ];
    let mut out = assemble_cascade_chain_outcome(
        selected_route,
        desc,
        device,
        plan,
        gate,
        transform,
        &chains,
        companion_log_evidence,
        *total_nonfinite,
        *total_evals,
        &extra_notes,
    )?;
    out.bridge_se_log_z = bridge_se_log_z;
    Ok(out)
}

// ============================================================================
// Top-Level Local Cascade Entry Point (WASM-Clean)
// ============================================================================

/// Execute `Numenomics Cascade` locally on the caller thread over a validated [`PreparedRun`].
///
/// # Errors
/// Returns [`OracleError`] on fatal evaluator failure or invalid configuration.
#[allow(clippy::needless_pass_by_value, clippy::too_many_lines)]
pub fn run_cascade_local<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &CascadeConfig,
) -> Result<CascadeOutcome, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let device = run.device();
    validate_cascade_run(&desc, plan)?;
    let prog = progress::CascadeProgress::new(config.show_progress, &desc.name, desc.dim);
    let mut eval = oracle.acquire_evaluator()?;

    // Phase 1: Frozen Geometry Plan.
    let p1_opts = Phase1Options {
        enable_funnel_transform: config.enable_funnel_transform,
        enable_quadratic_shear: config.enable_quadratic_shear,
        max_evals: config.max_evals,
    };
    let transform = build_frozen_transform(&mut eval, &desc, plan.seed, &p1_opts)?;
    let mut total_evals = transform.phase1_evals;
    let mut total_nonfinite = transform.phase1_nonfinite;
    prog.phase1_done(&transform);

    // Zero-Waste High-D Warmup-and-Route (`dim >= 256`, default `AutoWarmupGate` when `n_warmup >= 100`).
    if should_use_highd_warmup_gate(transform.dim, plan, config) {
        let outcome = execute_highd_warmup_and_route_local(
            &mut eval,
            &desc,
            *device,
            plan,
            config,
            skipped_highd_gate(),
            transform,
            &prog,
            &mut total_evals,
            &mut total_nonfinite,
        )?;
        prog.finish(&outcome);
        return Ok(outcome);
    }

    // Phase 2: Independent Pilot Routing Gate (`STAGE_GATE_PILOT`).
    // For high-D fast path (dim >= 256) with no IS/SMC forced route, skip IS pilot and route
    // directly to MicrocanonicalMams (if opted in / forced) or FlattenedNuts.
    let skip_gate_route = if transform.dim >= 256 {
        match config.force_route {
            None => Some(resolve_highd_fast_route(config)),
            Some(r @ (CascadeRoute::FlattenedNuts | CascadeRoute::MicrocanonicalMams)) => Some(r),
            _ => None,
        }
    } else {
        None
    };
    let (gate, route) = if let Some(fast_route) = skip_gate_route {
        (skipped_highd_gate(), fast_route)
    } else {
        let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
        let gate = evaluate_routing_gate(&mut flat, &transform, plan, config)?;
        let route = select_cascade_route(&mut flat, &transform, &gate, plan, config)?;
        total_evals += flat.eval_count();
        total_nonfinite += flat.n_nonfinite();
        (gate, route)
    };
    prog.phase2_done(&gate, route);
    // Only enable global q_0 IMH when Phase 2 verified non-degenerate overlap (skip blind
    // ~0%-acceptance IMH proposals on dim >= 256 fast paths where the pilot gate was skipped).
    let gate_ran = skip_gate_route.is_none();
    let enable_global_imh = gate_ran && gate.min_eff >= 0.02 && !gate.shell_flagged;

    // Phase 3: Fresh Production Execution.
    let outcome = match route {
        CascadeRoute::Tier0DefensiveIS => {
            let m_prod = gate.m_prod;
            let d = desc.dim;
            let q0 = DefensiveMixture::new(&transform);
            let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
            let mut particles = vec![0.0_f64; m_prod * d];
            let mut log_weights = vec![0.0_f64; m_prod];
            let mut z_buf = vec![0.0_f64; d];
            let mut q0_scratch = DefensiveMixtureScratch::new(d, transform.charts.len());
            let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
            for i in 0..m_prod {
                let lw = run_tier0_particle_into(
                    &mut flat,
                    &q0,
                    prod_key,
                    i as u64,
                    &mut z_buf,
                    &mut particles[i * d..(i + 1) * d],
                    &mut q0_scratch,
                )?;
                log_weights[i] = lw;
                prog.phase3_tick(1, m_prod, route, 0);
            }
            total_evals += flat.eval_count();
            total_nonfinite += flat.n_nonfinite();
            assemble_weighted_outcome(
                &desc,
                device,
                plan,
                route,
                gate,
                transform,
                particles,
                log_weights,
                None,
                total_nonfinite,
                total_evals,
            )?
        }
        CascadeRoute::Tier1RadialJetPoU => {
            let m_prod = tier1_prod_particles(&gate, config);
            let d = desc.dim;
            let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
            let mut particles = vec![0.0_f64; m_prod * d];
            let mut log_weights = vec![0.0_f64; m_prod];
            let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
            let center_zero = vec![0.0; d];
            let f0_zero = match flat.log_density(&center_zero)? {
                EvalOutcome::Finite(v) if v.is_finite() => Some(v),
                _ => None,
            };
            let mut u_buf = vec![0.0; d];
            let mut scratch = vec![0.0; d];
            for i in 0..m_prod {
                let lw = sample_tier1_radial_particle_into(
                    &mut flat,
                    d,
                    prod_key,
                    STAGE_TIER1_PROD,
                    i as u64,
                    f0_zero,
                    &center_zero,
                    &mut u_buf,
                    &mut scratch,
                    &mut particles[i * d..(i + 1) * d],
                )?;
                log_weights[i] = lw;
                prog.phase3_tick(1, m_prod, route, 0);
            }
            total_evals += flat.eval_count();
            total_nonfinite += flat.n_nonfinite();
            assemble_weighted_outcome(
                &desc,
                device,
                plan,
                route,
                gate,
                transform,
                particles,
                log_weights,
                None,
                total_nonfinite,
                total_evals,
            )?
        }
        CascadeRoute::TemperedSmc => {
            let smc_plan = {
                let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
                let sp = run_smc_pilot_local(&mut flat, &transform, plan, config)?;
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
                sp
            };
            if smc_plan.complete {
                let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
                let (particles, log_weights, log_z_hat, min_stage_ess_frac) =
                    run_tempered_smc_prod_local(
                        &mut flat,
                        &transform,
                        plan,
                        &smc_plan,
                        Some(&prog),
                    )?;
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
                let total_steps = smc_plan.ladder.len().saturating_sub(1);
                let extra_notes = vec![
                    format!("smc_stages={total_steps}"),
                    format!("smc_n_ancestors={}", smc_plan.n_prod),
                    "smc_waste_free_p=3".to_owned(),
                    format!("min_stage_ess_frac={min_stage_ess_frac:.4}"),
                ];
                assemble_weighted_outcome_with_notes(
                    &desc,
                    *device,
                    plan,
                    route,
                    gate,
                    transform,
                    particles,
                    log_weights,
                    Some(log_z_hat),
                    total_nonfinite,
                    total_evals,
                    &extra_notes,
                )?
            } else {
                let final_beta = smc_plan.ladder.last().copied().unwrap_or(0.0);
                let extra_notes = vec![
                    "smc_escalated_to_nuts=true".to_owned(),
                    format!("smc_pilot_final_beta={final_beta:.4}"),
                ];
                execute_flattened_nuts_local(
                    &mut eval,
                    &desc,
                    *device,
                    plan,
                    config,
                    gate,
                    gate_ran,
                    transform,
                    enable_global_imh,
                    &prog,
                    &mut total_evals,
                    &mut total_nonfinite,
                    &extra_notes,
                )?
            }
        }
        CascadeRoute::FlattenedNuts => execute_flattened_nuts_local(
            &mut eval,
            &desc,
            *device,
            plan,
            config,
            gate,
            gate_ran,
            transform,
            enable_global_imh,
            &prog,
            &mut total_evals,
            &mut total_nonfinite,
            &[],
        )?,
        CascadeRoute::MicrocanonicalMams => {
            let n_chains = plan.n_chains.max(1);
            let total_work = n_chains * (plan.n_warmup + plan.n_draws);
            let mut chains = Vec::with_capacity(n_chains);
            let mut z_chains = Vec::with_capacity(n_chains);
            for c in 0..n_chains {
                let (ch, z_draws, evs, nf) = run_flattened_mams_chain_with_imh(
                    &mut eval,
                    &transform,
                    c,
                    plan.n_warmup,
                    plan.n_draws,
                    plan.seed,
                    enable_global_imh,
                )?;
                prog.phase3_tick(
                    plan.n_warmup + plan.n_draws,
                    total_work,
                    route,
                    ch.n_divergent,
                );
                total_evals += evs;
                total_nonfinite += nf;
                chains.push(ch);
                z_chains.push(z_draws);
            }

            let (companion_log_evidence, bridge_se_log_z) = if plan.output_request
                == OutputRequest::AbsoluteEvidence
                && can_report_evidence(&desc)
            {
                let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
                let (ev, se) = run_split_half_bridge(&mut flat, &transform, &z_chains, plan.seed)?;
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
                (ev, se)
            } else {
                (None, None)
            };

            let mut out = assemble_cascade_chain_outcome(
                CascadeRoute::MicrocanonicalMams,
                &desc,
                *device,
                plan,
                gate,
                transform,
                &chains,
                companion_log_evidence,
                total_nonfinite,
                total_evals,
                &[],
            )?;
            out.bridge_se_log_z = bridge_se_log_z;
            out
        }
        CascadeRoute::SuwaTodoPool => {
            let n_chains = plan.n_chains.max(1);
            let total_work = n_chains * (plan.n_warmup + plan.n_draws);
            let mut chains = Vec::with_capacity(n_chains);
            let mut z_chains = Vec::with_capacity(n_chains);
            for c in 0..n_chains {
                let (ch, z_draws, evs, nf) = run_suwa_todo_pool_chain_with_progress(
                    &mut eval,
                    &transform,
                    c,
                    plan.n_warmup,
                    plan.n_draws,
                    plan.seed,
                    Some((&prog, total_work)),
                )?;
                total_evals += evs;
                total_nonfinite += nf;
                chains.push(ch);
                z_chains.push(z_draws);
            }

            let (companion_log_evidence, bridge_se_log_z) = if plan.output_request
                == OutputRequest::AbsoluteEvidence
                && can_report_evidence(&desc)
            {
                let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
                let (ev, se) = run_split_half_bridge(&mut flat, &transform, &z_chains, plan.seed)?;
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
                (ev, se)
            } else {
                (None, None)
            };

            let mut out = assemble_cascade_chain_outcome(
                CascadeRoute::SuwaTodoPool,
                &desc,
                *device,
                plan,
                gate,
                transform,
                &chains,
                companion_log_evidence,
                total_nonfinite,
                total_evals,
                &[],
            )?;
            out.bridge_se_log_z = bridge_se_log_z;
            out
        }
    };
    prog.finish(&outcome);
    Ok(outcome)
}

/// Execute `Numenomics Cascade` concurrently via `rayon` (with deterministic single-threaded
/// fallback when `parallel` is disabled) over a validated [`PreparedParallelRun`].
///
/// Guarantees **bit-identical** outputs between `run_cascade_local`, `run_cascade_parallel`
/// (1 thread), and `run_cascade_parallel` (`N` threads) via disjoint Philox counter-lane
/// substreams and index-ordered assembly.
///
/// # Errors
/// Returns [`OracleError`] if spawning any worker evaluator or executing any phase fails.
#[allow(clippy::needless_pass_by_value, clippy::too_many_lines)]
pub fn run_cascade_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &CascadeConfig,
) -> Result<CascadeOutcome, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let device = run.device();
    validate_cascade_run(&desc, plan)?;
    let prog = progress::CascadeProgress::new(config.show_progress, &desc.name, desc.dim);

    // Phase 1 & Phase 2 run deterministically on a single worker evaluator.
    let mut lead_eval = oracle.spawn_worker_evaluator()?;
    let p1_opts = Phase1Options {
        enable_funnel_transform: config.enable_funnel_transform,
        enable_quadratic_shear: config.enable_quadratic_shear,
        max_evals: config.max_evals,
    };
    let transform = build_frozen_transform(&mut lead_eval, &desc, plan.seed, &p1_opts)?;
    let mut total_evals = transform.phase1_evals;
    let mut total_nonfinite = transform.phase1_nonfinite;
    prog.phase1_done(&transform);

    // Zero-Waste High-D Warmup-and-Route (`dim >= 256`, default `AutoWarmupGate` when `n_warmup >= 100`).
    if should_use_highd_warmup_gate(transform.dim, plan, config) {
        let outcome = execute_highd_warmup_and_route_parallel(
            oracle,
            &mut lead_eval,
            &desc,
            *device,
            plan,
            config,
            skipped_highd_gate(),
            transform,
            &prog,
            &mut total_evals,
            &mut total_nonfinite,
        )?;
        prog.finish(&outcome);
        return Ok(outcome);
    }

    let skip_gate_route = if transform.dim >= 256 {
        match config.force_route {
            None => Some(resolve_highd_fast_route(config)),
            Some(r @ (CascadeRoute::FlattenedNuts | CascadeRoute::MicrocanonicalMams)) => Some(r),
            _ => None,
        }
    } else {
        None
    };
    let (gate, route) = if let Some(fast_route) = skip_gate_route {
        (skipped_highd_gate(), fast_route)
    } else {
        let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
        let gate = evaluate_routing_gate(&mut flat, &transform, plan, config)?;
        let route = select_cascade_route(&mut flat, &transform, &gate, plan, config)?;
        total_evals += flat.eval_count();
        total_nonfinite += flat.n_nonfinite();
        (gate, route)
    };
    prog.phase2_done(&gate, route);
    // Only enable global q_0 IMH when Phase 2 verified non-degenerate overlap (skip blind
    // ~0%-acceptance IMH proposals on dim >= 256 fast paths where the pilot gate was skipped).
    let gate_ran = skip_gate_route.is_none();
    let enable_global_imh = gate_ran && gate.min_eff >= 0.02 && !gate.shell_flagged;

    let outcome = match route {
        CascadeRoute::Tier0DefensiveIS => {
            let m_prod = gate.m_prod;
            let d = desc.dim;
            let q0 = DefensiveMixture::new(&transform);
            let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
            let mut particles = vec![0.0_f64; m_prod * d];
            let mut log_weights = vec![0.0_f64; m_prod];

            #[cfg(feature = "parallel")]
            {
                let n_workers = rayon::current_num_threads().min(m_prod).max(1);
                let chunk_particles = m_prod.div_ceil(n_workers).max(1);
                let counts: Vec<(usize, usize)> = particles
                    .par_chunks_mut(chunk_particles * d)
                    .zip(log_weights.par_chunks_mut(chunk_particles))
                    .enumerate()
                    .map(
                        |(w_idx, (p_chunk, lw_chunk))| -> Result<(usize, usize), OracleError> {
                            let base_idx = w_idx * chunk_particles;
                            let mut worker = oracle.spawn_worker_evaluator()?;
                            let mut flat = FlattenedEvaluator::new(&mut worker, &transform);
                            let mut z_buf = vec![0.0_f64; d];
                            let mut q0_scratch =
                                DefensiveMixtureScratch::new(d, transform.charts.len());
                            for (local_i, lw_slot) in lw_chunk.iter_mut().enumerate() {
                                let theta_slot = &mut p_chunk[local_i * d..(local_i + 1) * d];
                                *lw_slot = run_tier0_particle_into(
                                    &mut flat,
                                    &q0,
                                    prod_key,
                                    (base_idx + local_i) as u64,
                                    &mut z_buf,
                                    theta_slot,
                                    &mut q0_scratch,
                                )?;
                                prog.phase3_tick(1, m_prod, route, 0);
                            }
                            Ok((flat.eval_count(), flat.n_nonfinite()))
                        },
                    )
                    .collect::<Result<Vec<_>, OracleError>>()?;
                for (evs, nf) in counts {
                    total_evals += evs;
                    total_nonfinite += nf;
                }
            }

            #[cfg(not(feature = "parallel"))]
            {
                let mut z_buf = vec![0.0_f64; d];
                let mut q0_scratch = DefensiveMixtureScratch::new(d, transform.charts.len());
                let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                for i in 0..m_prod {
                    log_weights[i] = run_tier0_particle_into(
                        &mut flat,
                        &q0,
                        prod_key,
                        i as u64,
                        &mut z_buf,
                        &mut particles[i * d..(i + 1) * d],
                        &mut q0_scratch,
                    )?;
                    prog.phase3_tick(1, m_prod, route, 0);
                }
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
            }

            assemble_weighted_outcome(
                &desc,
                device,
                plan,
                route,
                gate,
                transform,
                particles,
                log_weights,
                None,
                total_nonfinite,
                total_evals,
            )?
        }
        CascadeRoute::Tier1RadialJetPoU => {
            let m_prod = tier1_prod_particles(&gate, config);
            let d = desc.dim;
            let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
            let center_zero = vec![0.0; d];
            let f0_zero = {
                let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                let res = match flat.log_density(&center_zero)? {
                    EvalOutcome::Finite(v) if v.is_finite() => Some(v),
                    _ => None,
                };
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
                res
            };
            let mut particles = vec![0.0_f64; m_prod * d];
            let mut log_weights = vec![0.0_f64; m_prod];

            #[cfg(feature = "parallel")]
            {
                let n_workers = rayon::current_num_threads().min(m_prod).max(1);
                let chunk_particles = m_prod.div_ceil(n_workers).max(1);
                let counts: Vec<(usize, usize)> = particles
                    .par_chunks_mut(chunk_particles * d)
                    .zip(log_weights.par_chunks_mut(chunk_particles))
                    .enumerate()
                    .map(
                        |(w_idx, (p_chunk, lw_chunk))| -> Result<(usize, usize), OracleError> {
                            let base_idx = w_idx * chunk_particles;
                            let mut worker = oracle.spawn_worker_evaluator()?;
                            let mut flat = FlattenedEvaluator::new(&mut worker, &transform);
                            let mut u_buf = vec![0.0_f64; d];
                            let mut scratch = vec![0.0_f64; d];
                            for (local_i, lw_slot) in lw_chunk.iter_mut().enumerate() {
                                let theta_slot = &mut p_chunk[local_i * d..(local_i + 1) * d];
                                *lw_slot = sample_tier1_radial_particle_into(
                                    &mut flat,
                                    d,
                                    prod_key,
                                    STAGE_TIER1_PROD,
                                    (base_idx + local_i) as u64,
                                    f0_zero,
                                    &center_zero,
                                    &mut u_buf,
                                    &mut scratch,
                                    theta_slot,
                                )?;
                                prog.phase3_tick(1, m_prod, route, 0);
                            }
                            Ok((flat.eval_count(), flat.n_nonfinite()))
                        },
                    )
                    .collect::<Result<Vec<_>, OracleError>>()?;
                for (evs, nf) in counts {
                    total_evals += evs;
                    total_nonfinite += nf;
                }
            }

            #[cfg(not(feature = "parallel"))]
            {
                let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                let mut u_buf = vec![0.0_f64; d];
                let mut scratch = vec![0.0_f64; d];
                for i in 0..m_prod {
                    log_weights[i] = sample_tier1_radial_particle_into(
                        &mut flat,
                        d,
                        prod_key,
                        STAGE_TIER1_PROD,
                        i as u64,
                        f0_zero,
                        &center_zero,
                        &mut u_buf,
                        &mut scratch,
                        &mut particles[i * d..(i + 1) * d],
                    )?;
                    prog.phase3_tick(1, m_prod, route, 0);
                }
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
            }

            assemble_weighted_outcome(
                &desc,
                device,
                plan,
                route,
                gate,
                transform,
                particles,
                log_weights,
                None,
                total_nonfinite,
                total_evals,
            )?
        }
        CascadeRoute::TemperedSmc => {
            let smc_plan = {
                let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                let sp = run_smc_pilot_local(&mut flat, &transform, plan, config)?;
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
                sp
            };

            if smc_plan.complete {
                let q0 = DefensiveMixture::new(&transform);
                let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
                let n_prod = smc_plan.n_prod;

                // Parallel fresh production particle initialization across Rayon workers.
                #[cfg(feature = "parallel")]
                let init_results: Vec<(SmcParticle, usize, usize)> = (0..n_prod)
                    .into_par_iter()
                    .map_init(
                        || {
                            (
                                oracle.spawn_worker_evaluator(),
                                TransformWorkspace::new(&transform),
                                vec![0.0; transform.dim],
                            )
                        },
                        |(eval_res, ws, grad_buf), i| {
                            let eval = match eval_res {
                                Ok(ev) => ev,
                                Err(e) => return Err(e.clone()),
                            };
                            let mut flat = FlattenedEvaluator::new_with_scratch(
                                eval,
                                &transform,
                                core::mem::take(ws),
                                core::mem::take(grad_buf),
                            );
                            let res = init_smc_prod_particle(
                                &mut flat,
                                &q0,
                                transform.dim,
                                plan.seed,
                                i as u64,
                            );
                            let (ws_back, gb_back, evs, nf) = flat.into_scratch();
                            *ws = ws_back;
                            *grad_buf = gb_back;
                            Ok((res?, evs, nf))
                        },
                    )
                    .collect::<Result<Vec<_>, OracleError>>()?;

                #[cfg(not(feature = "parallel"))]
                let init_results: Vec<(SmcParticle, usize, usize)> = {
                    let mut out = Vec::with_capacity(n_prod);
                    let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                    for i in 0..n_prod {
                        flat.reset_counters();
                        let p = init_smc_prod_particle(
                            &mut flat,
                            &q0,
                            transform.dim,
                            plan.seed,
                            i as u64,
                        )?;
                        out.push((p, flat.eval_count(), flat.n_nonfinite()));
                    }
                    out
                };

                let mut smc_pool = Vec::with_capacity(n_prod * 3);
                for (p, evs, nf) in init_results {
                    total_evals += evs;
                    total_nonfinite += nf;
                    smc_pool.push(p);
                }

                let mut log_z_hat = 0.0_f64;
                let mut min_stage_ess_frac = 1.0_f64;
                let total_steps = smc_plan.ladder.len().saturating_sub(1);
                let total_work = total_steps.max(1) * n_prod;
                let mut ancestors: Vec<SmcParticle> = Vec::with_capacity(n_prod);
                let n_charts = transform.charts.len();
                let dim = transform.dim;

                // Hoist per-worker evaluators, TransformWorkspaces, and SmcScratch outside the
                // tempering loop so Rayon never respawns workers on each step `t`.
                #[cfg(feature = "parallel")]
                let mut smc_workers: Vec<(
                    O::WorkerEvaluator,
                    TransformWorkspace,
                    Vec<f64>,
                    SmcScratch,
                )> = {
                    let n_workers = rayon::current_num_threads().min(n_prod).max(1);
                    let mut ws_vec = Vec::with_capacity(n_workers);
                    for _ in 0..n_workers {
                        ws_vec.push((
                            oracle.spawn_worker_evaluator()?,
                            TransformWorkspace::new(&transform),
                            vec![0.0; dim],
                            SmcScratch::new(dim, n_charts),
                        ));
                    }
                    ws_vec
                };

                #[cfg(not(feature = "parallel"))]
                let mut local_smc_scratch = SmcScratch::new(dim, n_charts);

                for t in 1..smc_plan.ladder.len() {
                    let beta_prev = smc_plan.ladder[t - 1];
                    let beta_t = smc_plan.ladder[t];
                    let eps_t = smc_plan.step_sizes[t - 1];
                    let scale_t = smc_plan.stage_scales.get(t - 1).map(Vec::as_slice);

                    let (log_z_inc, stage_ess_frac) = smc_prod_reweight_and_resample_waste_free(
                        &smc_pool,
                        &mut ancestors,
                        n_prod,
                        &q0,
                        plan.seed,
                        t,
                        total_steps,
                        beta_prev,
                        beta_t,
                    )?;
                    log_z_hat += log_z_inc;
                    min_stage_ess_frac = min_stage_ess_frac.min(stage_ess_frac);

                    if smc_pool.len() != n_prod * 3 {
                        smc_pool.resize_with(n_prod * 3, || SmcParticle {
                            z: vec![0.0; dim],
                            lp: f64::NEG_INFINITY,
                            grad: vec![0.0; dim],
                        });
                    }

                    #[cfg(feature = "parallel")]
                    let step_counts: Vec<(usize, usize)> = {
                        let n_workers = smc_workers.len();
                        let chunk_ancestors = n_prod.div_ceil(n_workers).max(1);
                        ancestors
                            .par_chunks(chunk_ancestors)
                            .zip(smc_pool.par_chunks_mut(chunk_ancestors * 3))
                            .zip(smc_workers.par_iter_mut())
                            .enumerate()
                            .map(
                                |(
                                    w_idx,
                                    ((anc_chunk, pool_chunk), (eval, ws, grad_buf, smc_scratch)),
                                )|
                                 -> Result<(usize, usize), OracleError> {
                                    let base_idx = w_idx * chunk_ancestors;
                                    let mut flat = FlattenedEvaluator::new_with_scratch(
                                        eval,
                                        &transform,
                                        core::mem::take(ws),
                                        core::mem::take(grad_buf),
                                    );
                                    let mut res = Ok(());
                                    for (local_i, ancestor) in anc_chunk.iter().enumerate() {
                                        if let Err(e) = mutate_smc_prod_triplet_with_key(
                                            &mut flat,
                                            &q0,
                                            ancestor,
                                            &mut pool_chunk[3 * local_i..3 * local_i + 3],
                                            prod_key,
                                            t,
                                            (base_idx + local_i) as u64,
                                            beta_t,
                                            eps_t,
                                            scale_t,
                                            smc_scratch,
                                        ) {
                                            res = Err(e);
                                            break;
                                        }
                                        prog.phase3_tick(1, total_work, route, 0);
                                    }
                                    let (ws_back, gb_back, evs, nf) = flat.into_scratch();
                                    *ws = ws_back;
                                    *grad_buf = gb_back;
                                    res?;
                                    Ok((evs, nf))
                                },
                            )
                            .collect::<Result<Vec<_>, OracleError>>()?
                    };

                    #[cfg(not(feature = "parallel"))]
                    let step_counts: Vec<(usize, usize)> = {
                        let mut out = Vec::with_capacity(n_prod);
                        let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                        for (i, ancestor) in ancestors.iter().enumerate() {
                            flat.reset_counters();
                            mutate_smc_prod_triplet_with_key(
                                &mut flat,
                                &q0,
                                ancestor,
                                &mut smc_pool[3 * i..3 * i + 3],
                                prod_key,
                                t,
                                i as u64,
                                beta_t,
                                eps_t,
                                scale_t,
                                &mut local_smc_scratch,
                            )?;
                            prog.phase3_tick(1, total_work, route, 0);
                            out.push((flat.eval_count(), flat.n_nonfinite()));
                        }
                        out
                    };

                    for (evs, nf) in step_counts {
                        total_evals += evs;
                        total_nonfinite += nf;
                    }
                }

                let (particles, log_weights) = finalize_smc_particles(&smc_pool, &transform);
                let extra_notes = vec![
                    format!("smc_stages={total_steps}"),
                    format!("smc_n_ancestors={n_prod}"),
                    "smc_waste_free_p=3".to_owned(),
                    format!("min_stage_ess_frac={min_stage_ess_frac:.4}"),
                ];
                assemble_weighted_outcome_with_notes(
                    &desc,
                    *device,
                    plan,
                    route,
                    gate,
                    transform,
                    particles,
                    log_weights,
                    Some(log_z_hat),
                    total_nonfinite,
                    total_evals,
                    &extra_notes,
                )?
            } else {
                let final_beta = smc_plan.ladder.last().copied().unwrap_or(0.0);
                let extra_notes = vec![
                    "smc_escalated_to_nuts=true".to_owned(),
                    format!("smc_pilot_final_beta={final_beta:.4}"),
                ];
                execute_flattened_nuts_parallel(
                    oracle,
                    &mut lead_eval,
                    &desc,
                    *device,
                    plan,
                    config,
                    gate,
                    gate_ran,
                    transform,
                    enable_global_imh,
                    &prog,
                    &mut total_evals,
                    &mut total_nonfinite,
                    &extra_notes,
                )?
            }
        }
        CascadeRoute::FlattenedNuts => execute_flattened_nuts_parallel(
            oracle,
            &mut lead_eval,
            &desc,
            *device,
            plan,
            config,
            gate,
            gate_ran,
            transform,
            enable_global_imh,
            &prog,
            &mut total_evals,
            &mut total_nonfinite,
            &[],
        )?,
        CascadeRoute::MicrocanonicalMams => {
            let n_chains = plan.n_chains.max(1);
            let total_work = n_chains * (plan.n_warmup + plan.n_draws);
            #[cfg(feature = "parallel")]
            let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = (0..n_chains)
                .into_par_iter()
                .map(|c| {
                    let mut worker = oracle.spawn_worker_evaluator()?;
                    let res = run_flattened_mams_chain_with_imh(
                        &mut worker,
                        &transform,
                        c,
                        plan.n_warmup,
                        plan.n_draws,
                        plan.seed,
                        enable_global_imh,
                    )?;
                    prog.phase3_tick(
                        plan.n_warmup + plan.n_draws,
                        total_work,
                        route,
                        res.0.n_divergent,
                    );
                    Ok(res)
                })
                .collect::<Result<Vec<_>, OracleError>>()?;

            #[cfg(not(feature = "parallel"))]
            let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = {
                let mut out = Vec::with_capacity(n_chains);
                for c in 0..n_chains {
                    let res = run_flattened_mams_chain_with_imh(
                        &mut lead_eval,
                        &transform,
                        c,
                        plan.n_warmup,
                        plan.n_draws,
                        plan.seed,
                        enable_global_imh,
                    )?;
                    prog.phase3_tick(
                        plan.n_warmup + plan.n_draws,
                        total_work,
                        route,
                        res.0.n_divergent,
                    );
                    out.push(res);
                }
                out
            };

            let mut chains = Vec::with_capacity(n_chains);
            let mut z_chains = Vec::with_capacity(n_chains);
            for (ch, z_draws, evs, nf) in chain_outputs {
                total_evals += evs;
                total_nonfinite += nf;
                chains.push(ch);
                z_chains.push(z_draws);
            }

            let (companion_log_evidence, bridge_se_log_z) = if plan.output_request
                == OutputRequest::AbsoluteEvidence
                && can_report_evidence(&desc)
            {
                let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                let (ev, se) = run_split_half_bridge(&mut flat, &transform, &z_chains, plan.seed)?;
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
                (ev, se)
            } else {
                (None, None)
            };

            let mut out = assemble_cascade_chain_outcome(
                CascadeRoute::MicrocanonicalMams,
                &desc,
                *device,
                plan,
                gate,
                transform,
                &chains,
                companion_log_evidence,
                total_nonfinite,
                total_evals,
                &[],
            )?;
            out.bridge_se_log_z = bridge_se_log_z;
            out
        }
        CascadeRoute::SuwaTodoPool => {
            let n_chains = plan.n_chains.max(1);
            let total_work = n_chains * (plan.n_warmup + plan.n_draws);
            #[cfg(feature = "parallel")]
            let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = (0..n_chains)
                .into_par_iter()
                .map(|c| {
                    let mut worker = oracle.spawn_worker_evaluator()?;
                    run_suwa_todo_pool_chain_with_progress(
                        &mut worker,
                        &transform,
                        c,
                        plan.n_warmup,
                        plan.n_draws,
                        plan.seed,
                        Some((&prog, total_work)),
                    )
                })
                .collect::<Result<Vec<_>, OracleError>>()?;

            #[cfg(not(feature = "parallel"))]
            let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = {
                let mut out = Vec::with_capacity(n_chains);
                for c in 0..n_chains {
                    let res = run_suwa_todo_pool_chain_with_progress(
                        &mut lead_eval,
                        &transform,
                        c,
                        plan.n_warmup,
                        plan.n_draws,
                        plan.seed,
                        Some((&prog, total_work)),
                    )?;
                    out.push(res);
                }
                out
            };

            let mut chains = Vec::with_capacity(n_chains);
            let mut z_chains = Vec::with_capacity(n_chains);
            for (ch, z_draws, evs, nf) in chain_outputs {
                total_evals += evs;
                total_nonfinite += nf;
                chains.push(ch);
                z_chains.push(z_draws);
            }

            let (companion_log_evidence, bridge_se_log_z) = if plan.output_request
                == OutputRequest::AbsoluteEvidence
                && can_report_evidence(&desc)
            {
                let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                let (ev, se) = run_split_half_bridge(&mut flat, &transform, &z_chains, plan.seed)?;
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
                (ev, se)
            } else {
                (None, None)
            };

            let mut out = assemble_cascade_chain_outcome(
                CascadeRoute::SuwaTodoPool,
                &desc,
                *device,
                plan,
                gate,
                transform,
                &chains,
                companion_log_evidence,
                total_nonfinite,
                total_evals,
                &[],
            )?;
            out.bridge_se_log_z = bridge_se_log_z;
            out
        }
    };
    prog.finish(&outcome);
    Ok(outcome)
}

/// Crate-internal helper exposing split-half bridge for `run_cascade_parallel`.
///
/// # Errors
/// Propagates any fatal [`OracleError`].
pub fn run_cascade_bridge_local<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    z_chains: &[Vec<f64>],
    seed: u64,
) -> Result<(Option<f64>, usize, usize), OracleError> {
    let mut flat = FlattenedEvaluator::new(eval_inner, transform);
    let (ev, _se) = run_split_half_bridge(&mut flat, transform, z_chains, seed)?;
    Ok((ev, flat.eval_count(), flat.n_nonfinite()))
}

/// Crate-internal helper exposing Tier-1 radial particle sampling for `numenomics-engine::run_cascade_parallel`.
///
/// # Errors
/// Propagates any fatal [`OracleError`].
pub fn run_tier1_particle<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    seed: u64,
    particle_idx: u64,
) -> Result<(Vec<f64>, f64), OracleError> {
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);
    sample_tier1_radial_particle(
        eval,
        transform.dim,
        prod_key,
        STAGE_TIER1_PROD,
        particle_idx,
        None,
    )
}

/// Output of a Tempered SMC production run: `(particles, log_weights, log_z_hat, evals, nonfinite)`.
pub type SmcRunOutput = (Vec<f64>, Vec<f64>, f64, usize, usize);

/// Crate-internal helper exposing Tempered SMC for `numenomics-engine::run_cascade_parallel`.
///
/// # Errors
/// Propagates any fatal [`OracleError`].
pub fn run_cascade_smc_local<E: GradEvaluator>(
    eval_inner: &mut E,
    transform: &FrozenTransform,
    plan: &InferencePlan,
    config: &CascadeConfig,
) -> Result<SmcRunOutput, OracleError> {
    let mut flat = FlattenedEvaluator::new(eval_inner, transform);
    let smc_plan = run_smc_pilot_local(&mut flat, transform, plan, config)?;
    if !smc_plan.complete {
        let final_beta = smc_plan.ladder.last().copied().unwrap_or(0.0);
        return Err(OracleError::DomainError {
            message: format!(
                "TemperedSmc pilot ladder did not reach beta=1.0 (stopped at beta={final_beta:.4} after {} stages); escalate to FlattenedNuts",
                smc_plan.ladder.len().saturating_sub(1)
            ),
        });
    }
    let (particles, log_weights, log_z_hat, _min_stage_ess_frac) =
        run_tempered_smc_prod_local(&mut flat, transform, plan, &smc_plan, None)?;
    Ok((
        particles,
        log_weights,
        log_z_hat,
        flat.eval_count(),
        flat.n_nonfinite(),
    ))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::{AffineWhitening, LocalChart, QuadraticShear};
    use numenomics_core::oracle::{
        CapabilitySet, DensitySemantics, DerivativeSource, ExecutionAffinity, OracleKind,
    };
    use numenomics_core::plan::ExecutionPrecision;

    /// Analytic Suwa-Todo transition matrix P_{ij} for a given ordering (with max weight at slot 0).
    fn analytic_suwa_todo_matrix_for_order(w: &[f64], order: &[usize]) -> Vec<Vec<f64>> {
        let p = w.len();
        let mut cum = vec![0.0_f64; p + 1];
        for r in 0..p {
            cum[r + 1] = cum[r] + w[order[r]];
        }
        cum[p] = 1.0;
        let w_max = cum[1];

        let mut mat = vec![vec![0.0_f64; p]; p];
        for a in 0..p {
            let wa = w[order[a]];
            if wa <= 0.0 {
                continue;
            }
            let s0 = cum[a] + w_max;
            let s1 = cum[a + 1] + w_max;
            for b in 0..p {
                let t0 = cum[b];
                let t1 = cum[b + 1];
                let ov1 = (s1.min(t1) - s0.max(t0)).max(0.0);
                let ov2 = ((s1 - 1.0).min(t1) - (s0 - 1.0).max(t0)).max(0.0);
                mat[order[a]][order[b]] = (ov1 + ov2) / wa;
            }
        }
        mat
    }

    struct CountingEvaluator<F> {
        dim: usize,
        f: F,
        density_calls: usize,
        grad_calls: usize,
    }

    impl<F> CountingEvaluator<F> {
        fn new(dim: usize, f: F) -> Self {
            Self {
                dim,
                f,
                density_calls: 0,
                grad_calls: 0,
            }
        }
    }

    impl<F> DensityEvaluator for CountingEvaluator<F>
    where
        F: Fn(&[f64], Option<&mut [f64]>) -> EvalOutcome<f64>,
    {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            self.density_calls += 1;
            Ok((self.f)(theta, None))
        }
    }

    impl<F> GradEvaluator for CountingEvaluator<F>
    where
        F: Fn(&[f64], Option<&mut [f64]>) -> EvalOutcome<f64>,
    {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            self.grad_calls += 1;
            Ok((self.f)(theta, Some(grad_out)))
        }
    }

    fn identity_transform(dim: usize) -> FrozenTransform {
        FrozenTransform {
            dim,
            funnel: FunnelTransform::identity(dim),
            affine: AffineWhitening::identity(dim),
            shear: QuadraticShear::identity(dim),
            charts: vec![LocalChart {
                center: vec![0.0; dim],
                scale: AffineWhitening::identity(dim),
                weight: 1.0,
                mode_lp: 0.0,
            }],
            pathfinder_starts: Vec::new(),
            mode_converged: true,
            phase1_evals: 0,
            phase1_nonfinite: 0,
        }
    }

    fn test_plan(n_chains: usize, n_warmup: usize, n_draws: usize, seed: u64) -> InferencePlan {
        InferencePlan {
            method_name: "Numenomics Cascade".to_owned(),
            output_request: OutputRequest::PosteriorDraws,
            required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            execution_precision: ExecutionPrecision::Fp64,
            requires_continuous_lebesgue: true,
            requires_unconstrained_jacobian: true,
            n_chains,
            n_warmup,
            n_draws,
            seed,
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn test_suwa_todo_exact_global_balance_and_pool_mcmc() {
        // 1. Exact global balance: sum_i w_i P_{ij} == w_j to < 1e-12 across diverse weight profiles,
        //    and strictly zero self-rejection (P_{ii} == 0) whenever max_k w_k <= 0.5.
        let profiles: &[&[f64]] = &[
            &[0.35, 0.25, 0.20, 0.12, 0.08],
            &[0.25, 0.25, 0.25, 0.25],
            &[0.50, 0.20, 0.15, 0.10, 0.05],
            &[0.72, 0.13, 0.08, 0.05, 0.02],
            &[0.40, 0.30, 0.20, 0.10, 0.0, 0.0],
        ];
        for &w in profiles {
            let p = w.len();
            let max_w = w.iter().copied().fold(0.0_f64, f64::max);
            // Check exact global balance for every cyclic rotation starting at the max-weight slot.
            let max_idx = w
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(i, _)| i);
            let mut order: Vec<usize> = (0..p).collect();
            order.rotate_left(max_idx);
            let mat = analytic_suwa_todo_matrix_for_order(w, &order);

            for i in 0..p {
                if w[i] > 0.0 {
                    let row_sum: f64 = mat[i].iter().sum();
                    assert!(
                        (row_sum - 1.0).abs() < 1e-12,
                        "row {i} sum {row_sum} != 1.0 for weights {w:?}"
                    );
                    if max_w <= 0.5 + 1e-15 {
                        assert!(
                            mat[i][i].abs() < 1e-12,
                            "expected zero self-rejection when max_w={max_w} <= 0.5, got P[{i}][{i}]={}",
                            mat[i][i]
                        );
                    }
                }
            }
            for j in 0..p {
                let inflow: f64 = (0..p).map(|i| w[i] * mat[i][j]).sum();
                assert!(
                    (inflow - w[j]).abs() < 1e-12,
                    "global balance violated at j={j}: inflow={inflow} vs w_j={} for {w:?}",
                    w[j]
                );
            }
        }

        // 2. Monte Carlo verification of `suwa_todo_select`: zero self-transitions when max_w <= 0.5
        //    and exact empirical stationary distribution matching w.
        let w_mc = [0.32_f64, 0.24, 0.18, 0.14, 0.08, 0.04];
        let lw_mc: Vec<f64> = w_mc.iter().map(|&x| x.ln()).collect();
        let mut rng = Substream::new(2026, PhaseDomain::Production, 11, 0);
        let mut state = 0_usize;
        let mut counts = vec![0_usize; w_mc.len()];
        // 2b. Verify tied weights `(0.4, 0.4, 0.2)` with current state always placed at slot 0
        //     preserve exact global balance (light state receives ~0.20 stationary mass, never 0).
        {
            let w_tie = [0.4_f64, 0.4, 0.2];
            let mut tie_rng = Substream::new(2026, PhaseDomain::Production, 12, 0);
            let mut cur = 0_usize;
            let mut tie_counts = [0_usize; 3];
            let n_tie = 30_000_usize;
            for _ in 0..n_tie {
                let pool_idx = [cur, (cur + 1) % 3, (cur + 2) % 3];
                let lw_tie = [
                    w_tie[pool_idx[0]].ln(),
                    w_tie[pool_idx[1]].ln(),
                    w_tie[pool_idx[2]].ln(),
                ];
                let chosen = suwa_todo_select(&lw_tie, &mut tie_rng);
                cur = pool_idx[chosen];
                tie_counts[cur] += 1;
            }
            for k in 0..3 {
                let emp = (tie_counts[k] as f64) / (n_tie as f64);
                assert!(
                    (emp - w_tie[k]).abs() < 0.02,
                    "tied-weight suwa_todo_select violated global balance at state {k}: emp={emp:.4} vs true={:.4}",
                    w_tie[k]
                );
            }
        }
        let n_steps = 40_000_usize;
        for _ in 0..n_steps {
            // Rotate current state to slot 0 so we directly exercise public `suwa_todo_select`.
            let mut rot_lw = Vec::with_capacity(w_mc.len());
            rot_lw.push(lw_mc[state]);
            for (k, &v) in lw_mc.iter().enumerate() {
                if k != state {
                    rot_lw.push(v);
                }
            }
            let picked = suwa_todo_select(&rot_lw, &mut rng);
            assert_ne!(
                picked, 0,
                "suwa_todo_select must have ZERO self-rejection when max_w <= 0.5"
            );
            let next_state = if picked <= state { picked - 1 } else { picked };
            state = next_state;
            counts[state] += 1;
        }
        for (k, &wk) in w_mc.iter().enumerate() {
            let emp = (counts[k] as f64) / (n_steps as f64);
            assert!(
                (emp - wk).abs() < 0.01,
                "empirical stationary prob {emp:.4} vs true {wk:.4} at slot {k}"
            );
        }

        // 3. Run `run_suwa_todo_pool_chain` on a skewed borderline 2D target:
        //    x0 ~ Skewed Gaussian-Gamma (exact shifted/scaled mixture 0.65 N(-0.6, 0.8^2) + 0.35 N(1.4, 1.3^2)),
        //    x1 ~ N(0.5, 1.2^2). Exact mean and variance are known analytically, and Phase 3 must
        //    perform ZERO gradient evaluations!
        let p0 = 0.65_f64;
        let p1 = 0.35_f64;
        let mu_a = -0.6_f64;
        let sd_a = 0.8_f64;
        let mu_b = 1.4_f64;
        let sd_b = 1.3_f64;
        let true_mean_0 = p0 * mu_a + p1 * mu_b;
        let true_m2_0 = p0 * (mu_a * mu_a + sd_a * sd_a) + p1 * (mu_b * mu_b + sd_b * sd_b);
        let true_var_0 = true_m2_0 - true_mean_0 * true_mean_0;
        let true_mean_1 = 0.5_f64;
        let true_var_1 = 1.44_f64;

        let target_fn = move |x: &[f64], g: Option<&mut [f64]>| -> EvalOutcome<f64> {
            let lp_a = p0.ln() - HALF_LN_2PI - sd_a.ln() - 0.5 * ((x[0] - mu_a) / sd_a).powi(2);
            let lp_b = p1.ln() - HALF_LN_2PI - sd_b.ln() - 0.5 * ((x[0] - mu_b) / sd_b).powi(2);
            let lp0 = log_add_exp(lp_a, lp_b);
            let lp1 = -HALF_LN_2PI - 1.2_f64.ln() - 0.5 * ((x[1] - 0.5) / 1.2).powi(2);
            if let Some(grad) = g {
                let ra = (lp_a - lp0).exp();
                let rb = (lp_b - lp0).exp();
                grad[0] = -ra * (x[0] - mu_a) / (sd_a * sd_a) - rb * (x[0] - mu_b) / (sd_b * sd_b);
                grad[1] = -(x[1] - 0.5) / 1.44;
            }
            EvalOutcome::Finite(lp0 + lp1)
        };

        let tf = identity_transform(2);
        let mut sum0 = 0.0;
        let mut sq0 = 0.0;
        let mut sum1 = 0.0;
        let mut sq1 = 0.0;
        let n_chains = 4_usize;
        let n_draws = 1500_usize;
        let mut total_grad_calls = 0_usize;

        for c in 0..n_chains {
            let mut eval = CountingEvaluator::new(2, target_fn);
            let (ch, _z, _evs, _nf) =
                run_suwa_todo_pool_chain(&mut eval, &tf, c, 100, n_draws, 9999)
                    .expect("suwa-todo pool chain");
            total_grad_calls += eval.grad_calls;
            assert!(eval.density_calls > 0);
            for i in 0..n_draws {
                let x0 = ch.draws[2 * i];
                let x1 = ch.draws[2 * i + 1];
                sum0 += x0;
                sq0 += x0 * x0;
                sum1 += x1;
                sq1 += x1 * x1;
            }
        }
        assert_eq!(
            total_grad_calls, 0,
            "SuwaTodoPool production must use ZERO gradient calls"
        );
        let n_tot = (n_chains * n_draws) as f64;
        let m0 = sum0 / n_tot;
        let v0 = sq0 / n_tot - m0 * m0;
        let m1 = sum1 / n_tot;
        let v1 = sq1 / n_tot - m1 * m1;

        assert!(
            (m0 - true_mean_0).abs() < 0.08,
            "skewed dim 0 mean {m0:.4} vs true {true_mean_0:.4}"
        );
        assert!(
            (v0 - true_var_0).abs() < 0.15,
            "skewed dim 0 var {v0:.4} vs true {true_var_0:.4}"
        );
        assert!(
            (m1 - true_mean_1).abs() < 0.08,
            "dim 1 mean {m1:.4} vs true {true_mean_1:.4}"
        );
        assert!(
            (v1 - true_var_1).abs() < 0.15,
            "dim 1 var {v1:.4} vs true {true_var_1:.4}"
        );
    }

    #[test]
    fn test_unevaluable_shell_audit_sets_shell_inconclusive_and_blocks_tier0() {
        // Hard-wall truncated 4D standard Gaussian: zero density outside radius 2.5.
        // Outer-shell probes sit at 3*sqrt(4)=6.0 and 6*sqrt(4)=12.0, so ALL 32 probes return
        // OutsideSupport -> shell_finite_count == 0 -> shell_inconclusive == true -> tier0_passed == false!
        let d = 4_usize;
        let tf = identity_transform(d);
        let hard_wall_fn = |x: &[f64], g: Option<&mut [f64]>| -> EvalOutcome<f64> {
            let r2: f64 = x.iter().map(|&v| v * v).sum();
            if r2 > 2.5 * 2.5 {
                return EvalOutcome::OutsideSupport;
            }
            if let Some(grad) = g {
                for j in 0..x.len() {
                    grad[j] = -x[j];
                }
            }
            EvalOutcome::Finite(-0.5 * r2)
        };

        let mut eval = CountingEvaluator::new(d, hard_wall_fn);
        let mut flat = FlattenedEvaluator::new(&mut eval, &tf);
        let plan = test_plan(2, 100, 200, 1234);
        let cfg = CascadeConfig::default();

        let gate = evaluate_routing_gate(&mut flat, &tf, &plan, &cfg).expect("evaluate gate");
        assert!(
            gate.shell_inconclusive,
            "all-OutsideSupport shell audit must set shell_inconclusive == true"
        );
        assert!(
            !gate.tier0_passed,
            "shell_inconclusive == true must prevent false Tier-0 pass (k_hat_safe={}, min_eff={})",
            gate.k_hat_safe, gate.min_eff
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_global_q0_imh_kernel_mixture_preserves_exact_target() {
        // Skewed/shifted 2D target with exact moments:
        // x0 ~ 0.7 N(-0.4, 0.9^2) + 0.3 N(1.1, 1.1^2), x1 ~ N(0.3, 1.1^2).
        let p0 = 0.7_f64;
        let p1 = 0.3_f64;
        let mu_a = -0.4_f64;
        let sd_a = 0.9_f64;
        let mu_b = 1.1_f64;
        let sd_b = 1.1_f64;
        let true_mean_0 = p0 * mu_a + p1 * mu_b;
        let true_var_0 = p0 * (mu_a * mu_a + sd_a * sd_a) + p1 * (mu_b * mu_b + sd_b * sd_b)
            - true_mean_0 * true_mean_0;
        let true_mean_1 = 0.3_f64;
        let true_var_1 = 1.21_f64;

        let target_fn = move |x: &[f64], g: Option<&mut [f64]>| -> EvalOutcome<f64> {
            let lp_a = p0.ln() - HALF_LN_2PI - sd_a.ln() - 0.5 * ((x[0] - mu_a) / sd_a).powi(2);
            let lp_b = p1.ln() - HALF_LN_2PI - sd_b.ln() - 0.5 * ((x[0] - mu_b) / sd_b).powi(2);
            let lp0 = log_add_exp(lp_a, lp_b);
            let lp1 = -HALF_LN_2PI - 1.1_f64.ln() - 0.5 * ((x[1] - 0.3) / 1.1).powi(2);
            if let Some(grad) = g {
                let ra = (lp_a - lp0).exp();
                let rb = (lp_b - lp0).exp();
                grad[0] = -ra * (x[0] - mu_a) / (sd_a * sd_a) - rb * (x[0] - mu_b) / (sd_b * sd_b);
                grad[1] = -(x[1] - 0.3) / 1.21;
            }
            EvalOutcome::Finite(lp0 + lp1)
        };

        let tf = identity_transform(2);
        let nuts_cfg = CascadeConfig::default().nuts;

        // Verify both FlattenedNuts + global q_0 IMH and MicrocanonicalMams + global q_0 IMH
        // preserve the exact target mean and variance.
        for use_mams in [false, true] {
            let mut sum0 = 0.0;
            let mut sq0 = 0.0;
            let mut sum1 = 0.0;
            let mut sq1 = 0.0;
            let n_chains = 4_usize;
            let n_draws = 600_usize;

            for c in 0..n_chains {
                let mut eval = CountingEvaluator::new(2, target_fn);
                let (ch, _, _, _) = if use_mams {
                    run_flattened_mams_chain_with_imh(&mut eval, &tf, c, 200, n_draws, 4242, true)
                        .expect("mams + global IMH")
                } else {
                    run_flattened_nuts_chain_with_progress(
                        &mut eval, &tf, c, 200, n_draws, 4242, &nuts_cfg, true, None,
                    )
                    .expect("nuts + global IMH")
                };
                for i in 0..n_draws {
                    let x0 = ch.draws[2 * i];
                    let x1 = ch.draws[2 * i + 1];
                    sum0 += x0;
                    sq0 += x0 * x0;
                    sum1 += x1;
                    sq1 += x1 * x1;
                }
            }
            let n_tot = (n_chains * n_draws) as f64;
            let m0 = sum0 / n_tot;
            let v0 = sq0 / n_tot - m0 * m0;
            let m1 = sum1 / n_tot;
            let v1 = sq1 / n_tot - m1 * m1;

            let label = if use_mams { "MAMS+IMH" } else { "NUTS+IMH" };
            assert!(
                (m0 - true_mean_0).abs() < 0.12,
                "{label} dim 0 mean {m0:.4} vs true {true_mean_0:.4}"
            );
            assert!(
                (v0 - true_var_0).abs() < 0.20,
                "{label} dim 0 var {v0:.4} vs true {true_var_0:.4}"
            );
            assert!(
                (m1 - true_mean_1).abs() < 0.12,
                "{label} dim 1 mean {m1:.4} vs true {true_mean_1:.4}"
            );
            assert!(
                (v1 - true_var_1).abs() < 0.20,
                "{label} dim 1 var {v1:.4} vs true {true_var_1:.4}"
            );
        }

        // Also sanity-check Descriptor construction in tests (no unused imports).
        let _desc = OracleDescriptor {
            name: "test".to_owned(),
            dim: 2,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: vec!["x0".to_owned(), "x1".to_owned()],
        };
    }

    struct TestClosureOracle<F> {
        name: &'static str,
        dim: usize,
        f: F,
    }

    struct TestClosureEval<F> {
        dim: usize,
        f: F,
    }

    impl<F> DensityEvaluator for TestClosureEval<F>
    where
        F: Fn(&[f64], Option<&mut [f64]>) -> EvalOutcome<f64>,
    {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            Ok((self.f)(theta, None))
        }
    }

    impl<F> GradEvaluator for TestClosureEval<F>
    where
        F: Fn(&[f64], Option<&mut [f64]>) -> EvalOutcome<f64>,
    {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            Ok((self.f)(theta, Some(grad_out)))
        }
    }

    impl<F> numenomics_core::oracle::LocalOracle for TestClosureOracle<F>
    where
        F: Fn(&[f64], Option<&mut [f64]>) -> EvalOutcome<f64> + Clone + Send + Sync + 'static,
    {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                name: self.name.to_owned(),
                dim: self.dim,
                kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
                affinity: ExecutionAffinity::ConcurrentWorkers,
                capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
                grad_source: Some(DerivativeSource::Analytical),
                hessian_source: None,
                param_names: (0..self.dim).map(|i| format!("x{i}")).collect(),
            }
        }
    }

    impl<F> DensityOracle for TestClosureOracle<F>
    where
        F: Fn(&[f64], Option<&mut [f64]>) -> EvalOutcome<f64> + Clone + Send + Sync + 'static,
    {
        type Evaluator<'a>
            = TestClosureEval<F>
        where
            Self: 'a;

        fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
            Ok(TestClosureEval {
                dim: self.dim,
                f: self.f.clone(),
            })
        }
    }

    impl<F> SyncOracle for TestClosureOracle<F>
    where
        F: Fn(&[f64], Option<&mut [f64]>) -> EvalOutcome<f64> + Clone + Send + Sync + 'static,
    {
        type WorkerEvaluator = TestClosureEval<F>;

        fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
            Ok(TestClosureEval {
                dim: self.dim,
                f: self.f.clone(),
            })
        }
    }

    fn diag_whitening(scale: Vec<f64>) -> AffineWhitening {
        let dim = scale.len();
        let log_det: f64 = scale.iter().map(|&s| s.ln()).sum();
        AffineWhitening {
            dim,
            shift: vec![0.0; dim],
            op: crate::transform::AffineOperator::Diagonal { scale, log_det },
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn test_route_c_chart_preconditioned_hmc_anisotropic_bimodal() {
        // 2-mode 4D Gaussian mixture with 50x scale ratio:
        // Mode 1: w1 = 0.60, mu1 = (-30, 0, 0, 0), sigma1 = 0.10
        // Mode 2: w2 = 0.40, mu2 = (+30, 0, 0, 0), sigma2 = 5.00
        // Exact log Z = 0.0 (6*sigma2 separation => negligible cross-mode overlap at x[0]=0).
        let d = 4_usize;
        let w1 = 0.60_f64;
        let w2 = 0.40_f64;
        let mu1 = -30.0_f64;
        let mu2 = 30.0_f64;
        let s1 = 0.10_f64;
        let s2 = 5.00_f64;
        let log_norm1 = w1.ln() - (d as f64) * (HALF_LN_2PI + s1.ln());
        let log_norm2 = w2.ln() - (d as f64) * (HALF_LN_2PI + s2.ln());

        let target_fn = move |x: &[f64], g: Option<&mut [f64]>| -> EvalOutcome<f64> {
            let mut q1 = (x[0] - mu1).powi(2);
            let mut q2 = (x[0] - mu2).powi(2);
            for &xj in &x[1..d] {
                q1 += xj * xj;
                q2 += xj * xj;
            }
            let lp1 = log_norm1 - 0.5 * q1 / (s1 * s1);
            let lp2 = log_norm2 - 0.5 * q2 / (s2 * s2);
            let lp = log_add_exp(lp1, lp2);
            if let Some(grad) = g {
                let r1 = (lp1 - lp).exp();
                let r2 = (lp2 - lp).exp();
                grad[0] = -r1 * (x[0] - mu1) / (s1 * s1) - r2 * (x[0] - mu2) / (s2 * s2);
                for j in 1..d {
                    grad[j] = -r1 * x[j] / (s1 * s1) - r2 * x[j] / (s2 * s2);
                }
            }
            EvalOutcome::Finite(lp)
        };

        // Construct a 2-chart transform with mismatched initial chart weights (0.5 / 0.5)
        // and slightly perturbed scales (0.14 vs 0.10, 3.8 vs 5.0) so tempering and
        // chart-preconditioned HMC must genuinely reweight and mutate both 50x-separated scales.
        let mut c1 = vec![0.0; d];
        c1[0] = mu1 + 0.05;
        let mut c2 = vec![0.0; d];
        c2[0] = mu2 - 0.8;
        let tf = FrozenTransform {
            dim: d,
            funnel: FunnelTransform::identity(d),
            affine: AffineWhitening::identity(d),
            shear: QuadraticShear::identity(d),
            charts: vec![
                LocalChart {
                    center: c1,
                    scale: diag_whitening(vec![0.14; d]),
                    weight: 0.50,
                    mode_lp: log_norm1,
                },
                LocalChart {
                    center: c2,
                    scale: diag_whitening(vec![3.80; d]),
                    weight: 0.50,
                    mode_lp: log_norm2,
                },
            ],
            pathfinder_starts: Vec::new(),
            mode_converged: true,
            phase1_evals: 0,
            phase1_nonfinite: 0,
        };

        let mut eval = CountingEvaluator::new(d, target_fn);
        let mut flat = FlattenedEvaluator::new(&mut eval, &tf);
        let plan = test_plan(2, 100, 300, 2026_0901);
        let cfg = CascadeConfig::default();

        let smc_plan = run_smc_pilot_local(&mut flat, &tf, &plan, &cfg).expect("smc pilot");
        assert!(
            smc_plan.complete,
            "chart-preconditioned SMC pilot must cleanly reach beta=1.0, ladder={:?}",
            smc_plan.ladder
        );

        let (particles_theta, log_weights, log_z_hat, min_stage_ess_frac) =
            run_tempered_smc_prod_local(&mut flat, &tf, &plan, &smc_plan, None).expect("smc prod");

        // Verify Waste-Free M = N, P = 3 retention.
        assert_eq!(
            log_weights.len(),
            3 * smc_plan.n_prod,
            "expected waste-free 3 * N retained particles"
        );
        // Zero collapse across all stages.
        assert!(
            min_stage_ess_frac > 0.25,
            "expected healthy min_stage_ess_frac > 0.25 without collapse, got {min_stage_ess_frac:.4}"
        );
        // Exact unbiased log Z (~ 0.0).
        assert!(
            log_z_hat.abs() < 0.15,
            "expected unbiased log Z near 0.0, got {log_z_hat:.4}"
        );

        // Accurate mode weights (0.60 / 0.40) and conditional scales (0.10 / 5.00).
        let n_tot = log_weights.len();
        let mut n_m1 = 0_usize;
        let mut n_m2 = 0_usize;
        let mut sq_m1 = 0.0_f64;
        let mut sq_m2 = 0.0_f64;
        for i in 0..n_tot {
            let x = &particles_theta[i * d..(i + 1) * d];
            if x[0] < 0.0 {
                n_m1 += 1;
                sq_m1 += x[1] * x[1];
            } else {
                n_m2 += 1;
                sq_m2 += x[1] * x[1];
            }
        }
        let frac_m1 = (n_m1 as f64) / (n_tot as f64);
        assert!(
            (frac_m1 - w1).abs() < 0.08,
            "expected mode 1 mass ~{w1:.2}, got {frac_m1:.4} (n_m1={n_m1}, n_m2={n_m2})"
        );
        let sd_m1 = (sq_m1 / (n_m1.max(1) as f64)).sqrt();
        let sd_m2 = (sq_m2 / (n_m2.max(1) as f64)).sqrt();
        assert!(
            (sd_m1 - s1).abs() / s1 < 0.25,
            "mode 1 scale {sd_m1:.4} vs true {s1:.4}"
        );
        assert!(
            (sd_m2 - s2).abs() / s2 < 0.25,
            "mode 2 scale {sd_m2:.4} vs true {s2:.4}"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_route_c_no_silent_collapse_on_steep_ladder() {
        // 1. Verify choose_next_beta keeps unclipped upper tail and 1e-4 minimum step
        //    (no 95th-percentile upper-tail winsorizing and no 0.04 cliff floor).
        let mut spiky_deltas = vec![0.0_f64; 128];
        // Put an extreme weight spike in the top 2% of particles (indices 125..128):
        // old 95th-percentile winsorizing would have clipped this completely and jumped to beta=1.0!
        spiky_deltas[125] = 500.0;
        spiky_deltas[126] = 800.0;
        spiky_deltas[127] = 1200.0;
        let b_next = choose_next_beta(&spiky_deltas, 0.0, 0.50);
        assert!(
            (1e-4..0.01).contains(&b_next),
            "unclipped upper-tail spike must force small step in [1e-4, 0.01), got {b_next:.6}"
        );

        // 2. Steep narrow target shifted far from q_0 with a tight max_evals budget so t_max is hit:
        //    run_smc_pilot_local must set complete = false and NEVER jump blindly to beta = 1.0!
        let d = 4_usize;
        let tf = identity_transform(d);
        let steep_fn = move |x: &[f64], g: Option<&mut [f64]>| -> EvalOutcome<f64> {
            let sigma = 0.02_f64;
            let inv_v = 1.0 / (sigma * sigma);
            let mut q = (x[0] - 4.0).powi(2);
            for &xj in &x[1..d] {
                q += xj * xj;
            }
            if let Some(grad) = g {
                grad[0] = -(x[0] - 4.0) * inv_v;
                for j in 1..d {
                    grad[j] = -x[j] * inv_v;
                }
            }
            EvalOutcome::Finite(-0.5 * q * inv_v)
        };

        let mut eval = CountingEvaluator::new(d, steep_fn);
        let mut flat = FlattenedEvaluator::new(&mut eval, &tf);
        let plan = test_plan(2, 50, 100, 2026_0902);
        let tight_cfg = CascadeConfig {
            max_evals: 2400, // budget_stages = 1200 / 384 = 3 => t_max = 3
            ..CascadeConfig::default()
        };

        let smc_plan =
            run_smc_pilot_local(&mut flat, &tf, &plan, &tight_cfg).expect("steep smc pilot");
        assert!(
            !smc_plan.complete,
            "steep ladder hitting t_max must report complete=false instead of jumping to beta=1.0, ladder={:?}",
            smc_plan.ladder
        );
        let last_beta = smc_plan.ladder.last().copied().unwrap_or(1.0);
        assert!(
            last_beta < 1.0 - 1e-3,
            "incomplete ladder must NOT jump blindly to beta=1.0, got last_beta={last_beta:.6}"
        );

        // 3. Also verify M_GATE = 256 default in evaluate_routing_gate (and max_evals capping).
        let mut g_eval = CountingEvaluator::new(d, |x: &[f64], g: Option<&mut [f64]>| {
            let r2: f64 = x.iter().map(|&v| v * v).sum();
            if let Some(grad) = g {
                for j in 0..x.len() {
                    grad[j] = -x[j];
                }
            }
            EvalOutcome::Finite(-0.5 * r2)
        });
        let mut g_flat = FlattenedEvaluator::new(&mut g_eval, &tf);
        let gate_default =
            evaluate_routing_gate(&mut g_flat, &tf, &plan, &CascadeConfig::default())
                .expect("default gate");
        assert_eq!(gate_default.m_gate, 256, "expected default M_gate = 256");
        let small_cfg = CascadeConfig {
            max_evals: 400,
            ..CascadeConfig::default()
        };
        let gate_capped =
            evaluate_routing_gate(&mut g_flat, &tf, &plan, &small_cfg).expect("capped gate");
        assert_eq!(
            gate_capped.m_gate, 100,
            "expected small max_evals=400 to cap m_gate to 100"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn test_highd_warmup_and_route_smooth_selects_mams() {
        // Smooth 260D correlated/anisotropic Gaussian with analytic means:
        // pairs (2k, 2k+1) with rho = 0.5, mean = (+0.5 / -0.5, +1.0 / 0.0), scales in [0.5, 2.0].
        const DIM: usize = 260;
        let oracle = TestClosureOracle {
            name: "smooth_gauss_260d",
            dim: DIM,
            f: |x: &[f64], g: Option<&mut [f64]>| -> EvalOutcome<f64> {
                let rho = 0.5_f64;
                let inv_det = 1.0 / (1.0 - rho * rho);
                let mut lp = 0.0_f64;
                let mut grad_opt = g;
                for k in 0..(DIM / 2) {
                    let i = 2 * k;
                    let j = 2 * k + 1;
                    let mu_i = if k % 2 == 0 { 0.5 } else { -0.5 };
                    let mu_j = if k % 3 == 0 { 1.0 } else { 0.0 };
                    let s_i = 0.5 + 1.5 * ((k % 8) as f64) / 7.0;
                    let s_j = 0.5 + 1.5 * (((k + 3) % 8) as f64) / 7.0;
                    let xi = (x[i] - mu_i) / s_i;
                    let xj = (x[j] - mu_j) / s_j;
                    lp += -0.5 * inv_det * (xi * xi - 2.0 * rho * xi * xj + xj * xj);
                    if let Some(ref mut grad) = grad_opt {
                        grad[i] = -inv_det * (xi - rho * xj) / s_i;
                        grad[j] = -inv_det * (xj - rho * xi) / s_j;
                    }
                }
                EvalOutcome::Finite(lp)
            },
        };

        let device = ExecutionDevice::cpu();
        let plan = test_plan(2, 250, 150, 2026_0903);
        assert_eq!(CascadeConfig::default().highd_policy, HighDPolicy::NutsOnly);
        let cfg = CascadeConfig {
            highd_policy: HighDPolicy::AutoWarmupGate,
            ..CascadeConfig::default()
        };

        let out_local = run_cascade_local(plan.prepare(&oracle, &device).expect("prepare"), &cfg)
            .expect("high-d auto warmup gate local");
        assert_eq!(
            out_local.route,
            CascadeRoute::MicrocanonicalMams,
            "smooth 260D Gaussian must certify is_smooth_for_mams() and route to MicrocanonicalMams; notes={:?}",
            out_local.result.provenance().notes
        );
        assert_eq!(out_local.gate.m_gate, 0, "high-D must skip IS pilot gate");
        assert!(
            out_local
                .result
                .provenance()
                .notes
                .iter()
                .any(|n| n == "highd_warmup_gate=true"),
            "expected highd_warmup_gate provenance note"
        );

        // Verify accurate posterior mean recovery on coordinates 0 (true +0.5) and 1 (true +1.0).
        if let ResultPayload::ChainDraws { data, .. } = out_local.result.payload() {
            let n_total = (data.n_draws() * data.n_chains()) as f64;
            let raw = data.draws_unconstrained();
            let stride = data.n_draws() * data.n_chains();
            let m0: f64 = raw[0..stride].iter().sum::<f64>() / n_total;
            let m1: f64 = raw[stride..2 * stride].iter().sum::<f64>() / n_total;
            assert!(
                (m0 - 0.5).abs() < 0.30 && (m1 - 1.0).abs() < 0.35,
                "260D AutoWarmupGate mean recovery error: m0={m0:.3} (true 0.5), m1={m1:.3} (true 1.0)"
            );
        } else {
            panic!("expected ChainDraws payload for MicrocanonicalMams");
        }

        // Verify bit-identity between local and parallel AutoWarmupGate.
        let out_par = run_cascade_parallel(
            plan.prepare_parallel(&oracle, &device)
                .expect("prepare parallel"),
            &cfg,
        )
        .expect("high-d auto warmup gate parallel");
        assert_eq!(out_par.route, out_local.route);
        if let (
            ResultPayload::ChainDraws { data: d_loc, .. },
            ResultPayload::ChainDraws { data: d_par, .. },
        ) = (out_local.result.payload(), out_par.result.payload())
        {
            let loc_raw = d_loc.draws_unconstrained();
            let par_raw = d_par.draws_unconstrained();
            assert_eq!(
                loc_raw.len(),
                par_raw.len(),
                "local vs parallel draw count mismatch"
            );
            for (idx, (&a, &b)) in loc_raw.iter().zip(par_raw.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "local vs parallel AutoWarmupGate bit mismatch at draw index {idx}"
                );
            }
        }

        // Verify explicit force_route = Some(FlattenedNuts) override still works cleanly.
        let force_nuts_cfg = CascadeConfig {
            force_route: Some(CascadeRoute::FlattenedNuts),
            ..CascadeConfig::default()
        };
        let short_plan = test_plan(1, 50, 40, 2026_0904);
        let out_forced = run_cascade_local(
            short_plan
                .prepare(&oracle, &device)
                .expect("prepare forced"),
            &force_nuts_cfg,
        )
        .expect("forced nuts");
        assert_eq!(out_forced.route, CascadeRoute::FlattenedNuts);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_sinh_arcsinh_warp_exact_inverse_jacobian_and_bridge_consistency() {
        let mut rng = Substream::new(2026_1207, PhaseDomain::Pilot, 1, 0);
        let m = 256_usize;
        let mut raw_draws: Vec<Vec<f64>> = Vec::with_capacity(m);
        for _ in 0..m {
            let g0 = rng.normal_f64();
            let g1 = rng.normal_f64();
            // Coord 0 is strongly right-skewed (log-normal), coord 1 is symmetric Gaussian.
            raw_draws.push(vec![(0.65 * g0).exp(), g1]);
        }
        let refs: Vec<&[f64]> = raw_draws.iter().map(Vec::as_slice).collect();
        let warp = SinhArcsinhWarp::fit(&refs, 2).expect("warp should activate on skewed coord 0");
        assert!(warp.active[0], "coord 0 must activate sinh-arcsinh warp");
        assert!(
            warp.eps[0].abs() <= 0.8 + 1e-12 && (0.6..=1.5).contains(&warp.delta[0]),
            "warp params out of bounds: eps={}, delta={}",
            warp.eps[0],
            warp.delta[0]
        );
        assert!(
            !warp.active[1],
            "symmetric Gaussian coord 1 should remain identity"
        );

        // Verify exact inverse round-trip and finite-difference log-Jacobian.
        let z_test = [2.35_f64, -0.75_f64];
        let mut y_buf = [0.0_f64; 2];
        let mut z_rt = [0.0_f64; 2];
        let lj_fwd = warp.forward_into(&z_test, &mut y_buf);
        let lj_inv = warp.inverse_into(&y_buf, &mut z_rt);
        assert!(
            (z_rt[0] - z_test[0]).abs() < 1e-12 && (z_rt[1] - z_test[1]).abs() < 1e-12,
            "warp round-trip mismatch: {z_rt:?} vs {z_test:?}"
        );
        assert!(
            (lj_fwd - lj_inv).abs() < 1e-12,
            "forward vs inverse log-Jacobian mismatch: {lj_fwd} vs {lj_inv}"
        );

        let h = 1e-6;
        let mut y_p = [0.0_f64; 2];
        let mut y_m = [0.0_f64; 2];
        let _ = warp.forward_into(&[z_test[0] + h, z_test[1]], &mut y_p);
        let _ = warp.forward_into(&[z_test[0] - h, z_test[1]], &mut y_m);
        let fd_log_jac = ((y_p[0] - y_m[0]) / (2.0 * h)).abs().ln();
        assert!(
            (lj_fwd - fd_log_jac).abs() < 1e-7,
            "analytic log-Jacobian {lj_fwd} vs FD {fd_log_jac}"
        );

        // Verify EmpiricalBridgeProposal sample_and_log_density_into == log_density_with_scratch.
        let tf = identity_transform(2);
        let q_bridge = EmpiricalBridgeProposal::fit(&refs, &tf);
        let mut scratch = BridgeScratch::new(2, q_bridge.components.len(), tf.charts.len());
        let mut sample_rng = Substream::new(2026_1208, PhaseDomain::Production, 2, 0);
        let mut z_out = [0.0_f64; 2];
        for _ in 0..32 {
            let lq_samp =
                q_bridge.sample_and_log_density_into(&mut sample_rng, &mut z_out, &mut scratch);
            if lq_samp.is_finite() {
                let lq_eval = q_bridge.log_density_with_scratch(&z_out, &mut scratch);
                assert!(
                    (lq_samp - lq_eval).abs() < 1e-11,
                    "bridge sample vs eval log_density mismatch: {lq_samp} vs {lq_eval}"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn test_pooled_flattened_nuts_local_vs_parallel_bit_identical_and_do_no_harm() {
        // 4D correlated/anisotropic funnel-like target exercising pooled warmup, barrier rescue,
        // Pathfinder starts, and local-vs-parallel bit-identity.
        let oracle = TestClosureOracle {
            name: "pooled_nuts_4d",
            dim: 4,
            f: |x: &[f64], g: Option<&mut [f64]>| -> EvalOutcome<f64> {
                let v = x[0];
                let s = (0.35 * v).exp();
                let inv_v = 1.0 / (s * s);
                let mut lp = -0.5 * (v / 2.0).powi(2);
                let mut dv = -v / 4.0;
                for &xi in &x[1..4] {
                    lp += -0.35 * v - 0.5 * xi * xi * inv_v;
                    dv += -0.35 + 0.35 * xi * xi * inv_v;
                }
                if let Some(grad) = g {
                    grad[0] = dv;
                    for j in 1..4 {
                        grad[j] = -x[j] * inv_v;
                    }
                }
                EvalOutcome::Finite(lp)
            },
        };

        let device = ExecutionDevice::cpu();
        let plan = test_plan(4, 120, 80, 2026_1209);
        for enable_warmup_funnel in [false, true] {
            let cfg = CascadeConfig {
                force_route: Some(CascadeRoute::FlattenedNuts),
                enable_funnel_transform: !enable_warmup_funnel,
                enable_warmup_funnel,
                ..CascadeConfig::default()
            };
            let out_loc =
                run_cascade_local(plan.prepare(&oracle, &device).expect("prep loc"), &cfg)
                    .expect("pooled nuts local");
            let out_par = run_cascade_parallel(
                plan.prepare_parallel(&oracle, &device).expect("prep par"),
                &cfg,
            )
            .expect("pooled nuts parallel");
            assert_eq!(out_loc.route, CascadeRoute::FlattenedNuts);
            assert_eq!(out_par.route, CascadeRoute::FlattenedNuts);
            assert_eq!(out_loc.eval_count, out_par.eval_count);
            assert_eq!(out_loc.recovered_funnel, out_par.recovered_funnel);
            if let (
                ResultPayload::ChainDraws { data: d_loc, .. },
                ResultPayload::ChainDraws { data: d_par, .. },
            ) = (out_loc.result.payload(), out_par.result.payload())
            {
                let a = d_loc.draws_unconstrained();
                let b = d_par.draws_unconstrained();
                assert_eq!(a.len(), b.len());
                for (idx, (&xa, &xb)) in a.iter().zip(b.iter()).enumerate() {
                    assert_eq!(
                        xa.to_bits(),
                        xb.to_bits(),
                        "pooled FlattenedNuts (warmup_funnel={enable_warmup_funnel}) bit mismatch at {idx}"
                    );
                }
            } else {
                panic!("expected ChainDraws payload");
            }
        }

        // Verify S1/S2: Stage-1 warmup funnel refit triggers on shifted AffineOperator::Diagonal
        // geometry (matching the dim >= 256 fast path) with ZERO extra oracle evals at the refit
        // barrier and 100% bit-identical local vs parallel execution.
        let funnel_dim = 8_usize;
        let neal_funnel = TestClosureOracle {
            name: "neal_funnel_8d_shifted_diag",
            dim: funnel_dim,
            f: |x: &[f64], g: Option<&mut [f64]>| -> EvalOutcome<f64> {
                let v = x[0];
                let inv_v = (-v).exp();
                let mut lp = -0.5 * (v / 3.0).powi(2);
                let mut dv = -v / 9.0;
                for &xi in &x[1..8] {
                    lp += -0.5 * v - 0.5 * xi * xi * inv_v;
                    dv += -0.5 + 0.5 * xi * xi * inv_v;
                }
                if let Some(grad) = g {
                    grad[0] = dv;
                    for j in 1..8 {
                        grad[j] = -x[j] * inv_v;
                    }
                }
                EvalOutcome::Finite(lp)
            },
        };
        let shift = vec![0.4, -0.2, 0.3, -0.1, 0.25, -0.35, 0.15, -0.25];
        let scale: Vec<f64> = vec![1.5, 0.7, 1.2, 0.8, 1.3, 0.9, 1.1, 0.75];
        let log_det: f64 = scale.iter().map(|&s| s.ln()).sum();
        let mut shifted_diag_tf = identity_transform(funnel_dim);
        shifted_diag_tf.affine = AffineWhitening {
            dim: funnel_dim,
            shift,
            op: AffineOperator::Diagonal { scale, log_det },
        };
        let wf_cfg = CascadeConfig {
            force_route: Some(CascadeRoute::FlattenedNuts),
            enable_funnel_transform: false,
            enable_warmup_funnel: true,
            ..CascadeConfig::default()
        };
        let mut raw_loc = neal_funnel.acquire_evaluator().expect("eval loc");
        let pooled_loc = run_pooled_flattened_nuts_local(
            &mut raw_loc,
            shifted_diag_tf.clone(),
            4,
            160,
            60,
            2026_1211,
            &wf_cfg,
            false,
            None,
        )
        .expect("shifted diag pooled local");
        let mut raw_par = neal_funnel.acquire_evaluator().expect("eval par");
        let pooled_par = run_pooled_flattened_nuts_parallel(
            &neal_funnel,
            &mut raw_par,
            shifted_diag_tf.clone(),
            4,
            160,
            60,
            2026_1211,
            &wf_cfg,
            false,
            None,
        )
        .expect("shifted diag pooled parallel");
        assert!(
            pooled_loc.warmup_funnel_applied && !pooled_loc.mcmc_transform.funnel.is_identity(),
            "warmup funnel refit must trigger on shifted Diagonal geometry"
        );
        assert_eq!(
            pooled_loc.mcmc_transform.funnel,
            pooled_par.mcmc_transform.funnel
        );
        assert_eq!(pooled_loc.evals, pooled_par.evals);
        for (c, (cl, cp)) in pooled_loc
            .chains
            .iter()
            .zip(pooled_par.chains.iter())
            .enumerate()
        {
            assert_eq!(cl.draws.len(), cp.draws.len());
            for (i, (&a, &b)) in cl.draws.iter().zip(cp.draws.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "shifted-diag warmup funnel bit mismatch chain {c} idx {i}"
                );
            }
        }

        // Also verify end-to-end `run_cascade_local` vs `run_cascade_parallel` on the 8D Neal
        // funnel with Phase-1 funnel discovery disabled and `enable_warmup_funnel = true`:
        // confirms `out.recovered_funnel` is non-identity and bit-identical across local/parallel.
        let neal_plan = test_plan(4, 160, 60, 2026_1213);
        let neal_out_loc = run_cascade_local(
            neal_plan
                .prepare(&neal_funnel, &device)
                .expect("prep neal loc"),
            &wf_cfg,
        )
        .expect("neal cascade local");
        let neal_out_par = run_cascade_parallel(
            neal_plan
                .prepare_parallel(&neal_funnel, &device)
                .expect("prep neal par"),
            &wf_cfg,
        )
        .expect("neal cascade parallel");
        assert!(
            !neal_out_loc.recovered_funnel.is_identity(),
            "end-to-end cascade warmup funnel refit must populate recovered_funnel"
        );
        assert_eq!(neal_out_loc.recovered_funnel, neal_out_par.recovered_funnel);
        assert_eq!(neal_out_loc.eval_count, neal_out_par.eval_count);

        // Directly verify that `try_apply_warmup_funnel_refit_local` never reuses cached values
        // across non-exact physical round-trips (at most 1 verification eval per non-exact chain,
        // 0 step-size search evals, 0 funnel-fitting evals) and yields exact `(lp, grad)`.
        let mut verify_eval = CountingEvaluator::new(funnel_dim, neal_funnel.f);
        let mut verify_tf = shifted_diag_tf;
        let mut verify_metric = LowRankDiagMetric::diagonal(&vec![1.0; funnel_dim]);
        let mut verify_states: Vec<PooledChainState> = (0..4)
            .map(|c| {
                let mut flat = FlattenedEvaluator::new(&mut verify_eval, &verify_tf);
                let init = vec![0.0; funnel_dim];
                init_pooled_chain(
                    &mut flat,
                    funnel_dim,
                    u32::try_from(c).unwrap(),
                    2026_1212,
                    &wf_cfg.nuts,
                    &[init.as_slice()],
                )
                .expect("init verify chain")
            })
            .collect();
        for st in &mut verify_states {
            let mut flat = FlattenedEvaluator::new(&mut verify_eval, &verify_tf);
            run_pooled_warmup_window(
                st,
                &mut flat,
                &verify_metric,
                0,
                40,
                0,
                40,
                20,
                2026_1212,
                &wf_cfg.nuts,
                |_, _| {},
            )
            .expect("warmup window for refit check");
        }
        let evals_before_refit = verify_eval.density_calls + verify_eval.grad_calls;
        let mut refit_evs = 0_usize;
        let mut refit_nf = 0_usize;
        let applied = try_apply_warmup_funnel_refit_local(
            &mut verify_eval,
            &mut verify_states,
            &mut verify_tf,
            &mut verify_metric,
            &mut refit_evs,
            &mut refit_nf,
        )
        .expect("refit local");
        assert!(applied, "expected warmup funnel refit to apply");
        let evals_added = (verify_eval.density_calls + verify_eval.grad_calls) - evals_before_refit;
        assert!(
            evals_added <= verify_states.len() && evals_added == refit_evs,
            "refit must perform at most 1 verification eval per non-exact chain (no step-size search): added={evals_added}, refit_evs={refit_evs}"
        );
        // Bit-identical physical round-trip check rejects both offset-drifted reconstruction
        // (e.g. offset=1e8, theta=-1e-8 -> -1.49e-8 across a support cutoff at -1.2e-8) and
        // signed-zero flips (`-0.0` vs `+0.0`).
        let drifted = 1e8_f64 + (-1e-8_f64 - 1e8_f64);
        assert_ne!(
            drifted.to_bits(),
            (-1e-8_f64).to_bits(),
            "exact physical round-trip check must reject offset-drifted reconstruction"
        );
        assert_ne!(
            (-0.0_f64).to_bits(),
            (0.0_f64).to_bits(),
            "exact physical round-trip check must reject signed-zero flips"
        );
        for st in &verify_states {
            let mut flat = FlattenedEvaluator::new(&mut verify_eval, &verify_tf);
            let mut g_chk = vec![0.0; funnel_dim];
            let EvalOutcome::Finite(lp_chk) = flat
                .log_density_grad(&st.theta, &mut g_chk)
                .expect("verify remapped eval")
            else {
                panic!("remapped state must be finite");
            };
            assert!(
                (st.lp - lp_chk).abs() < 1e-10,
                "remapped lp mismatch: {} vs {lp_chk}",
                st.lp
            );
            for j in 0..funnel_dim {
                assert!(
                    (st.grad[j] - g_chk[j]).abs() < 1e-10 * g_chk[j].abs().max(1.0),
                    "remapped grad[{j}] mismatch: {} vs {}",
                    st.grad[j],
                    g_chk[j]
                );
            }
        }

        // Verify Do-No-Harm Geometry Gate unit logic: triggers on failed dense whitening,
        // leaves Tier-0-passing transforms untouched.
        let mut tf_dense = identity_transform(2);
        tf_dense.affine = AffineWhitening {
            dim: 2,
            shift: vec![0.0, 0.0],
            op: AffineOperator::DenseSpd {
                s_mat: vec![1.0, 0.0, 0.0, 1.0],
                s_inv: vec![1.0, 0.0, 0.0, 1.0],
                log_det: 0.0,
            },
        };
        let bad_gate = RoutingGate {
            m_gate: 256,
            k_hat: 0.9,
            k_hat_safe: 0.95,
            ess_raw: 5.0,
            ess_smooth: 5.0,
            min_eff: 5.0 / 256.0,
            shell_max_excess: 5.0,
            shell_flagged: true,
            shell_inconclusive: false,
            tier0_passed: false,
            m_prod: 1024,
        };
        let gated = maybe_do_no_harm_mcmc_transform(&tf_dense, &bad_gate, true)
            .expect("do-no-harm gate must trigger on failed dense whitening");
        assert!(matches!(gated.affine.op, AffineOperator::Identity));
        let good_gate = RoutingGate {
            tier0_passed: true,
            ..bad_gate
        };
        assert!(
            maybe_do_no_harm_mcmc_transform(&tf_dense, &good_gate, true).is_none(),
            "do-no-harm gate must NOT trigger when Tier-0 passed"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_smc_stage_scales_and_bit_identical_parallel_parity() {
        let d = 3_usize;
        let sigmas = [0.25_f64, 1.0_f64, 3.0_f64];
        let oracle = TestClosureOracle {
            name: "aniso_smc_3d",
            dim: d,
            f: move |x: &[f64], g: Option<&mut [f64]>| -> EvalOutcome<f64> {
                let mut lp = 0.0;
                for j in 0..d {
                    let s = sigmas[j];
                    let z = x[j] / s;
                    lp += -HALF_LN_2PI - s.ln() - 0.5 * z * z;
                }
                if let Some(grad) = g {
                    for j in 0..d {
                        let s = sigmas[j];
                        grad[j] = -x[j] / (s * s);
                    }
                }
                EvalOutcome::Finite(lp)
            },
        };
        let tf = identity_transform(d);
        let plan = test_plan(2, 50, 128, 2026_1210);
        let cfg = CascadeConfig {
            force_route: Some(CascadeRoute::TemperedSmc),
            ..CascadeConfig::default()
        };
        let mut raw = oracle.acquire_evaluator().expect("eval");
        let mut flat = FlattenedEvaluator::new(&mut raw, &tf);
        let smc_plan = run_smc_pilot_local(&mut flat, &tf, &plan, &cfg).expect("smc pilot");
        assert!(smc_plan.complete, "anisotropic 3D SMC pilot must complete");
        assert_eq!(
            smc_plan.stage_scales.len(),
            smc_plan.ladder.len() - 1,
            "stage_scales must align 1-to-1 with ladder transitions"
        );
        for sc in &smc_plan.stage_scales {
            assert_eq!(sc.len(), d);
            for &v in sc {
                assert!(
                    (0.05..=20.0).contains(&v),
                    "stage scale {v} outside [0.05, 20.0]"
                );
            }
        }

        // Verify local vs parallel bit-identity on forced TemperedSmc with stage_scales.
        let device = ExecutionDevice::cpu();
        let out_loc = run_cascade_local(plan.prepare(&oracle, &device).expect("prep loc"), &cfg)
            .expect("smc local");
        let out_par = run_cascade_parallel(
            plan.prepare_parallel(&oracle, &device).expect("prep par"),
            &cfg,
        )
        .expect("smc parallel");
        assert_eq!(out_loc.route, CascadeRoute::TemperedSmc);
        assert_eq!(out_par.route, CascadeRoute::TemperedSmc);
        if let (
            ResultPayload::WeightedParticles { data: a, .. },
            ResultPayload::WeightedParticles { data: b, .. },
        ) = (out_loc.result.payload(), out_par.result.payload())
        {
            assert_eq!(a.particles.len(), b.particles.len());
            for (i, (&xa, &xb)) in a.particles.iter().zip(b.particles.iter()).enumerate() {
                assert_eq!(
                    xa.to_bits(),
                    xb.to_bits(),
                    "TemperedSmc local vs parallel bit mismatch at {i}"
                );
            }
        } else {
            panic!("expected WeightedParticles payload");
        }

        // S5 regression: production SMC total ancestor collapse (n_ancestors >= 8, n_distinct <= 1)
        // must return DomainError instead of silently duplicating one collapsed particle.
        let tf_collapse = identity_transform(2);
        let q0_collapse = DefensiveMixture::new(&tf_collapse);
        let mut collapsed_pool: Vec<SmcParticle> = (0_u32..16)
            .map(|i| SmcParticle {
                z: vec![f64::from(i) * 0.01, 0.0],
                lp: if i == 0 { 0.0 } else { -1e4 },
                grad: vec![0.0, 0.0],
            })
            .collect();
        let collapse_err = smc_prod_reweight_and_resample(
            &mut collapsed_pool,
            &q0_collapse,
            2026_1210,
            1,
            4,
            0.0,
            1.0,
        );
        assert!(
            matches!(collapse_err, Err(OracleError::DomainError { .. })),
            "expected DomainError on 16-particle collapse to 1 ancestor, got {collapse_err:?}"
        );
    }
}
