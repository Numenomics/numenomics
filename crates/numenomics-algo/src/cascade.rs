//! Numenomics Cascade: 5-Component Defensive Mixture Router & Adaptive Inference Engine.
//!
//! Orchestrates:
//! - Phase 1: Frozen geometry plan (`T = T_nc o T_aff o T_qtm`) & `K` charts (`transform.rs`)
//! - Phase 2: Independent pilot routing gate (`STAGE_GATE_PILOT`, `M_gate = 128`, Paper 14 `HzPsis`,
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
use numenomics_core::golden::lgamma_pos;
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
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use numenomics_diag::rhat::rank_split_rhat;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::jet_sheaf::{
    collapse_radial_jet, fd_jet4_affine_with_f0, log_sphere_area, sample_truncated_t3,
};
use crate::math::{
    HALF_LN_2PI, can_report_evidence, dot, log_sum_exp, make_provenance, sample_chi2,
};
use crate::nuts::{
    MetricAdaptation, NutsChainOutput, NutsConfig, run_nuts_chain_with_progress_and_hook,
};
#[cfg(feature = "parallel")]
use crate::transform::TransformWorkspace;
use crate::transform::{
    FlattenedEvaluator, FrozenTransform, FunnelTransform, Phase1Options, STAGE_BRIDGE,
    STAGE_GATE_PILOT, STAGE_NUTS, STAGE_SMC_PILOT, STAGE_SMC_PROD, STAGE_TIER0_PROD,
    STAGE_TIER1_PILOT, STAGE_TIER1_PROD, build_frozen_transform, stage_chain_id,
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
    /// Route D: Flattened NUTS with expanding-window Fisher geometric-mean metric adaptation.
    FlattenedNuts,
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
    /// NUTS configuration used by Route D (`FlattenedNuts`, defaulting to `FisherGeometricMean`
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
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            force_route: None,
            enable_funnel_transform: true,
            enable_quadratic_shear: true,
            enable_tier1_radial: true,
            max_evals: 0,
            nuts: NutsConfig {
                metric_adaptation: MetricAdaptation::FisherGeometricMean,
                enable_walnuts_microstep: true,
                walnuts_delta_h: 4.0,
                walnuts_max_halvings: 2,
                ..NutsConfig::default()
            },
            show_progress: false,
            enable_delayed_acceptance: false,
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
/// with precomputed `lgamma_pos` / normalizer constants and 1x `solve_linear_transpose` per chart.
#[derive(Clone, Debug)]
pub struct DefensiveMixture<'a> {
    transform: &'a FrozenTransform,
    log_norm_gauss_plus_w: f64,
    t_consts: [EllipticalTConst; 3],
    log_w4: f64,
    log_norm_cauchy: f64,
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
            let log_norm_plus_w = lgamma_pos(half_nu_d)
                - lgamma_pos(0.5 * nu)
                - 0.5 * d_f * (nu * PI).ln()
                - d_f * s.ln()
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
        let log_w4 = MIX_WEIGHTS[4].ln();

        let chart_log_pi_minus_det: Vec<f64> = transform
            .charts
            .iter()
            .map(|ch| ch.weight.max(1e-300).ln() - ch.scale.log_det())
            .collect();

        Self {
            transform,
            log_norm_gauss_plus_w,
            t_consts,
            log_w4,
            log_norm_cauchy,
            chart_log_pi_minus_det,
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

        let mut eps = vec![0.0; d];
        match comp {
            0 => {
                // N(0, I)
                rng.fill_normal_f64(&mut eps);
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
                for e in &mut eps {
                    *e = mult * rng.normal_f64();
                }
            }
            _ => {
                // Independent product Cauchy(0, 2.0) in whitened coordinates.
                for e in &mut eps {
                    let u = rng.uniform_f64();
                    *e = 2.0 * (PI * (u - 0.5)).tan();
                }
            }
        }

        let mut z = vec![0.0; d];
        let mut coeffs = Vec::new();
        chart.scale.apply_linear_into(&eps, &mut z, &mut coeffs);
        for i in 0..d {
            z[i] += chart.center[i];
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

        let mut eps = vec![0.0; d];
        match comp {
            0 => {
                rng.fill_normal_f64(&mut eps);
            }
            1..=3 => {
                let (df, scale) = match comp {
                    1 => (7.0_f64, 1.15_f64),
                    2 => (3.0_f64, 1.50_f64),
                    _ => (1.0_f64, 2.00_f64),
                };
                let chi2 = sample_chi2(df, rng).max(1e-30);
                let mult = scale * (df / chi2).sqrt();
                for e in &mut eps {
                    *e = mult * rng.normal_f64();
                }
            }
            _ => {
                for e in &mut eps {
                    let u = rng.uniform_f64();
                    *e = 2.0 * (PI * (u - 0.5)).tan();
                }
            }
        }

        // Compute log q_0(z) directly from eps (since L^{-1}(z - mu) == eps).
        let base = self.chart_log_pi_minus_det[0];
        let q: f64 = eps.iter().map(|&e| e * e).sum();
        let mut terms = [0.0_f64; 5];
        terms[0] = base + self.log_norm_gauss_plus_w - 0.5 * q;
        for (m, tc) in self.t_consts.iter().enumerate() {
            terms[1 + m] = base + tc.log_norm_plus_w - tc.half_nu_d * (q / tc.nu_s2).ln_1p();
        }
        let mut lp4 = base + self.log_w4;
        for &ej in &eps {
            let r = 0.5 * ej;
            lp4 -= self.log_norm_cauchy + (r * r).ln_1p();
        }
        terms[4] = lp4;
        let log_q = log_sum_exp(&terms);

        let mut z = vec![0.0; d];
        let mut coeffs = Vec::new();
        chart.scale.apply_linear_into(&eps, &mut z, &mut coeffs);
        for i in 0..d {
            z[i] += chart.center[i];
        }
        (z, log_q)
    }

    /// Exact `log q_0(z)` via log-sum-exp over all `5 * K` components.
    #[must_use]
    pub fn log_density(&self, z: &[f64]) -> f64 {
        let d = self.transform.dim;
        let charts = &self.transform.charts;
        let mut terms = Vec::with_capacity(charts.len() * 5);
        let mut diff = vec![0.0; d];
        let mut eps = vec![0.0; d];
        let mut y_scratch = vec![0.0; d];
        let mut coeffs = Vec::new();

        for (k, ch) in charts.iter().enumerate() {
            let base = self.chart_log_pi_minus_det[k];
            for i in 0..d {
                diff[i] = z[i] - ch.center[i];
            }
            ch.scale
                .solve_linear_into(&diff, &mut eps, &mut y_scratch, &mut coeffs);
            let q: f64 = eps.iter().map(|&e| e * e).sum();

            // 0: N(mu_k, L_k)
            terms.push(base + self.log_norm_gauss_plus_w - 0.5 * q);

            // 1, 2, 3: Elliptical t_nu(mu_k, s * L_k)
            for tc in &self.t_consts {
                terms.push(base + tc.log_norm_plus_w - tc.half_nu_d * (q / tc.nu_s2).ln_1p());
            }

            // 4: Independent product Cauchy(0, 2.0) mapped by L_k
            let mut lp4 = base + self.log_w4;
            for &ej in &eps {
                let r = 0.5 * ej;
                lp4 -= self.log_norm_cauchy + (r * r).ln_1p();
            }
            terms.push(lp4);
        }

        log_sum_exp(&terms)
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
            let q: f64 = eps.iter().map(|&e| e * e).sum();

            let mut log_terms = [0.0_f64; 5];
            log_terms[0] = base + self.log_norm_gauss_plus_w - 0.5 * q;
            for (m, tc) in self.t_consts.iter().enumerate() {
                log_terms[1 + m] =
                    base + tc.log_norm_plus_w - tc.half_nu_d * (q / tc.nu_s2).ln_1p();
            }
            let mut lp4 = base + self.log_w4;
            for &ej in eps.iter() {
                let r = 0.5 * ej;
                lp4 -= self.log_norm_cauchy + (r * r).ln_1p();
            }
            log_terms[4] = lp4;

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

            // Reuse `scratch.diff` as `g_eps_combined` = alpha * eps + r4 * g_eps4.
            for i in 0..d {
                let ej = eps[i];
                let g4 = -2.0 * ej / (4.0 + ej * ej);
                scratch.diff[i] = alpha * ej + r4 * g4;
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
            let q: f64 = eps.iter().map(|&e| e * e).sum();
            scratch.q_all.push(q);

            scratch
                .log_terms
                .push(base + self.log_norm_gauss_plus_w - 0.5 * q);
            for tc in &self.t_consts {
                scratch
                    .log_terms
                    .push(base + tc.log_norm_plus_w - tc.half_nu_d * (q / tc.nu_s2).ln_1p());
            }
            let mut lp4 = base + self.log_w4;
            for &ej in eps.iter() {
                let r = 0.5 * ej;
                lp4 -= self.log_norm_cauchy + (r * r).ln_1p();
            }
            scratch.log_terms.push(lp4);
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
            let eps = &scratch.eps_all[k * d..(k + 1) * d];
            for i in 0..d {
                let ej = eps[i];
                let g4 = -2.0 * ej / (4.0 + ej * ej);
                scratch.diff[i] = alpha * ej + r4 * g4;
            }
            ch.scale.solve_linear_transpose_into(
                &scratch.diff,
                &mut scratch.y_scratch,
                &mut scratch.coeffs,
            );
            for i in 0..d {
                grad_out[i] += scratch.y_scratch[i];
            }
        }
        log_q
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

/// Evaluate Phase 2 independent pilot routing gate (`STAGE_GATE_PILOT`, `M_gate = 128`).
///
/// # Errors
/// Propagates any fatal [`OracleError`].
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn evaluate_routing_gate<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    plan: &InferencePlan,
    config: &CascadeConfig,
) -> Result<RoutingGate, OracleError> {
    let m_gate = 128_usize;
    let q0 = DefensiveMixture::new(transform);
    let pilot_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Pilot);
    let gate_chain_id = stage_chain_id(STAGE_GATE_PILOT, 0);
    let mut log_weights = Vec::with_capacity(m_gate);

    for i in 0..m_gate {
        let mut rng = Substream::from_phase_key(pilot_key, gate_chain_id, i as u64);
        let z = q0.sample(&mut rng);
        let log_q = q0.log_density(&z);
        let lw = match eval.log_density(&z)? {
            EvalOutcome::Finite(lp) if lp.is_finite() && log_q.is_finite() => lp - log_q,
            EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
        };
        log_weights.push(lw);
    }

    let hz = compute_hz_psis(&log_weights, TiedWeightsPolicy::Undefined);
    let k_hat = hz.k_hat.unwrap_or(f64::INFINITY);
    let ess_raw = kish_ess(&log_weights);
    let ess_smooth = kish_ess(&hz.smoothed_log_weights);
    let min_eff = ess_raw.min(ess_smooth) / (m_gate as f64);

    // Median finite pilot log-weight for shift-invariant outer-shell audit.
    let mut finite_lw: Vec<f64> = log_weights
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let med_lw = if finite_lw.is_empty() {
        f64::NEG_INFINITY
    } else {
        finite_lw.sort_by(f64::total_cmp);
        let m = finite_lw.len();
        if m % 2 == 1 {
            finite_lw[m / 2]
        } else {
            f64::midpoint(finite_lw[m / 2 - 1], finite_lw[m / 2])
        }
    };

    // Scale-adaptive 3sigma and 6sigma outer-shell audit (32 probes total).
    let d = transform.dim;
    let sqrt_d = (d as f64).sqrt();
    let mut shell_max_excess = f64::NEG_INFINITY;
    let mut shell_rng = Substream::new(
        plan.seed,
        PhaseDomain::Pilot,
        stage_chain_id(STAGE_GATE_PILOT, 1),
        0,
    );
    let n_charts = transform.charts.len();
    for probe in 0..32_usize {
        let ch = &transform.charts[probe % n_charts];
        let mult = if probe < 16 { 3.0 } else { 6.0 };
        let mut dir: Vec<f64> = (0..d).map(|_| shell_rng.normal_f64()).collect();
        let dn = dot(&dir, &dir).sqrt().max(1e-12);
        let radius = mult * sqrt_d / dn;
        for x in &mut dir {
            *x *= radius;
        }
        let step = ch.scale.apply_linear(&dir);
        let z_probe: Vec<f64> = (0..d).map(|i| ch.center[i] + step[i]).collect();
        let log_q = q0.log_density(&z_probe);
        if let EvalOutcome::Finite(lp) = eval.log_density(&z_probe)?
            && lp.is_finite()
            && log_q.is_finite()
            && med_lw.is_finite()
        {
            let excess = (lp - log_q) - med_lw;
            if excess > shell_max_excess {
                shell_max_excess = excess;
            }
        }
    }
    if !shell_max_excess.is_finite() {
        shell_max_excess = 0.0;
    }

    let shell_flagged = shell_max_excess > 4.0;
    let tier0_passed = k_hat.is_finite() && k_hat < 0.50 && min_eff >= 0.15 && !shell_flagged;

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
        ess_raw,
        ess_smooth,
        min_eff,
        shell_max_excess,
        shell_flagged,
        tier0_passed,
        m_prod,
    })
}

/// Fast deterministic multi-direction outer-mode check in flattened `z`-space.
///
/// Probes 16 unit directions on `S^{d-1}` (8 antithetic pairs `+/- u`) at radii
/// `r = [2.0, 4.5, 7.5]` (at most 48 scalar `log_density` evaluations, respecting `max_evals`).
/// Returns `true` if log-density rises significantly between an inner and outer radius along
/// any ray (`lp(r_outer) > lp(r_inner) + 1.0`, or `OutsideSupport` -> `Finite`), signaling a
/// saddle / hidden second mode missed by single-chart Phase 1.
fn detect_outer_mode_along_rays<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    seed: u64,
    max_evals: usize,
) -> Result<bool, OracleError> {
    const RADII: [f64; 3] = [2.0, 4.5, 7.5];
    const N_PAIRS: usize = 8; // 8 antithetic pairs = 16 rays on S^{d-1}
    let d = transform.dim;
    let center = &transform.charts[0].center;
    let mut rng = Substream::new(
        seed,
        PhaseDomain::Pilot,
        stage_chain_id(STAGE_TIER1_PILOT, 1),
        0,
    );
    let mut z = vec![0.0; d];

    for _ in 0..N_PAIRS {
        let mut u = vec![0.0; d];
        let mut norm_sq = 0.0;
        for ui in &mut u {
            let g = rng.normal_f64();
            *ui = g;
            norm_sq += g * g;
        }
        let inv_n = norm_sq.sqrt().max(1e-12).recip();
        for ui in &mut u {
            *ui *= inv_n;
        }

        for sign in [1.0_f64, -1.0_f64] {
            let mut lps = [f64::NEG_INFINITY; 3];
            let mut n_done = 0_usize;
            for (ri, &r) in RADII.iter().enumerate() {
                if max_evals > 0 && transform.phase1_evals + eval.eval_count() >= max_evals {
                    return Ok(false);
                }
                for j in 0..d {
                    z[j] = center[j] + sign * r * u[j];
                }
                lps[ri] = match eval.log_density(&z)? {
                    EvalOutcome::Finite(lp) if lp.is_finite() => lp,
                    EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
                };
                n_done = ri + 1;
            }
            for inner in 0..n_done {
                for outer in (inner + 1)..n_done {
                    if lps[outer].is_finite()
                        && (!lps[inner].is_finite() || lps[outer] > lps[inner] + 1.0)
                    {
                        return Ok(true);
                    }
                }
            }
        }
    }
    Ok(false)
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

/// Select Phase 3 route from `gate`, `transform`, and `config` (running optional `STAGE_TIER1_PILOT`
/// when `K == 1` and Tier-0 fails).
///
/// # Errors
/// Propagates any fatal [`OracleError`].
#[allow(clippy::cast_precision_loss)]
pub fn select_cascade_route<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    gate: &RoutingGate,
    plan: &InferencePlan,
    config: &CascadeConfig,
) -> Result<CascadeRoute, OracleError> {
    if let Some(forced) = config.force_route {
        return Ok(forced);
    }
    // Zero-overhead High-D fast path: for dim >= 256 route directly to FlattenedNuts.
    if transform.dim >= 256 {
        return Ok(CascadeRoute::FlattenedNuts);
    }
    if gate.tier0_passed {
        return Ok(CascadeRoute::Tier0DefensiveIS);
    }
    if transform.charts.len() >= 2 || gate.shell_flagged {
        return Ok(CascadeRoute::TemperedSmc);
    }
    // Optional Route B (`Tier1RadialJetPoU`) on unimodal localized failure.
    if config.enable_tier1_radial
        && transform.charts.len() == 1
        && transform.mode_converged
        && transform.dim <= 32
    {
        let pilot_n = 64_usize;
        let center_zero = vec![0.0; transform.dim];
        let f0_zero = match eval.log_density(&center_zero)? {
            EvalOutcome::Finite(v) if v.is_finite() => Some(v),
            _ => None,
        };
        let pilot_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Pilot);
        let mut lws = Vec::with_capacity(pilot_n);
        for i in 0..pilot_n {
            let (_theta, lw) = sample_tier1_radial_particle(
                eval,
                transform.dim,
                pilot_key,
                STAGE_TIER1_PILOT,
                i as u64,
                f0_zero,
            )?;
            lws.push(lw);
        }
        let hz = compute_hz_psis(&lws, TiedWeightsPolicy::Undefined);
        let k_hat = hz.k_hat.unwrap_or(f64::INFINITY);
        let ess_raw = kish_ess(&lws);
        let ess_smooth = kish_ess(&hz.smoothed_log_weights);
        let eff = ess_raw.min(ess_smooth) / (pilot_n as f64);
        if k_hat.is_finite() && k_hat < 0.50 && eff >= 0.15 {
            if detect_outer_mode_along_rays(eval, transform, plan.seed, config.max_evals)? {
                return Ok(CascadeRoute::TemperedSmc);
            }
            return Ok(CascadeRoute::Tier1RadialJetPoU);
        }
    }
    Ok(CascadeRoute::FlattenedNuts)
}

// ============================================================================
// Route A: Tier-0 Fresh Defensive IS (STAGE_TIER0_PROD)
// ============================================================================

/// Fast internal Tier-0 particle evaluation reusing a prebuilt `DefensiveMixture` and phase key,
/// transforming `z -> theta` once via `FlattenedEvaluator`.
fn run_tier0_particle_fast<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    q0: &DefensiveMixture<'_>,
    prod_key: [u32; 2],
    particle_idx: u64,
) -> Result<(Vec<f64>, f64), OracleError> {
    let mut rng =
        Substream::from_phase_key(prod_key, stage_chain_id(STAGE_TIER0_PROD, 0), particle_idx);
    let (z, log_q) = q0.sample_and_log_density(&mut rng);
    let mut theta = vec![0.0; eval.dim()];
    let lw = match eval.log_density_with_theta(&z, &mut theta)? {
        EvalOutcome::Finite(lp) if lp.is_finite() && log_q.is_finite() => lp - log_q,
        EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
    };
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

/// Assemble Route A or Route B weighted particles into a canonical `CascadeOutcome`.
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

    let notes = vec![
        format!("route={route:?}"),
        format!("n_charts={}", transform.charts.len()),
        format!("funnel_children={}", transform.funnel.children.len()),
        format!("shear_active={}", !transform.shear.is_identity()),
        format!("eval_count={eval_count}"),
        format!("n_nonfinite={n_nonfinite}"),
    ];
    let provenance = make_provenance("Numenomics Cascade", desc, device, plan, notes);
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
    let mut rng = Substream::from_phase_key(phase_key, stage_chain_id(stage_tag, 0), particle_idx);

    let mut u = vec![0.0; dim];
    let mut norm_sq = 0.0;
    for ui in &mut u {
        let g = rng.normal_f64();
        *ui = g;
        norm_sq += g * g;
    }
    let inv_n = norm_sq.sqrt().max(1e-12).recip();
    for ui in &mut u {
        *ui *= inv_n;
    }

    let center = vec![0.0; dim];
    let mut scratch = vec![0.0; dim];
    let (r_loc, r_scale) =
        match fd_jet4_affine_with_f0(eval, &center, &u, 1e-2, f0_at_zero, &mut scratch)? {
            EvalOutcome::Finite(jet) => collapse_radial_jet(jet, dim, 0.15, 8.0),
            EvalOutcome::OutsideSupport => (((dim.saturating_sub(1)) as f64).max(1.0).sqrt(), 1.0),
        };

    let (r, log_q_r) = sample_truncated_t3(r_loc, r_scale, &mut rng);
    // Reuse `u` in-place as `z = r * u`.
    for ui in &mut u {
        *ui *= r;
    }
    let log_area = log_sphere_area(dim);
    let log_q = log_q_r - log_area - ((dim.saturating_sub(1)) as f64) * r.ln();

    let mut theta = vec![0.0; dim];
    let lw = match eval.log_density_with_theta(&u, &mut theta)? {
        EvalOutcome::Finite(lp) if lp.is_finite() && log_q.is_finite() => lp - log_q,
        EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
    };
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
        }
    }
}

/// Execute one `pi_beta`-invariant HMC mutation kernel using exact smooth `grad_z log q_0(z)`.
///
/// Reuses `scratch` and `cached_q0_lp` across sweeps with zero per-step heap allocations.
#[allow(clippy::too_many_arguments)]
fn smc_hmc_step<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    q0: &DefensiveMixture<'_>,
    z: &mut [f64],
    lp_target: &mut f64,
    grad_target: &mut [f64],
    cached_q0_lp: &mut Option<f64>,
    beta: f64,
    eps: f64,
    n_leapfrog: usize,
    rng: &mut Substream,
    scratch: &mut SmcScratch,
) -> Result<bool, OracleError> {
    let d = z.len();
    let log_q0 = if let Some(lq) = *cached_q0_lp {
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
    let lp0 = (1.0 - beta) * log_q0 + beta * (*lp_target);
    for pi in &mut scratch.p {
        *pi = rng.normal_f64();
    }
    let ke0 = 0.5 * dot(&scratch.p, &scratch.p);

    scratch.q_cur.copy_from_slice(z);
    for i in 0..d {
        scratch.g_cur[i] = (1.0 - beta) * scratch.cached_q0_grad[i] + beta * grad_target[i];
    }
    let mut lp_t_new = *lp_target;
    let mut log_q1 = log_q0;

    // Half step momentum.
    for i in 0..d {
        scratch.p[i] += 0.5 * eps * scratch.g_cur[i];
    }

    for step in 0..n_leapfrog {
        for i in 0..d {
            scratch.q_cur[i] += eps * scratch.p[i];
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
        let p_scale = if step + 1 == n_leapfrog { 0.5 } else { 1.0 };
        for i in 0..d {
            scratch.p[i] += p_scale * eps * scratch.g_cur[i];
        }
    }

    let lp1 = (1.0 - beta) * log_q1 + beta * lp_t_new;
    let ke1 = 0.5 * dot(&scratch.p, &scratch.p);
    let log_accept = (lp1 - ke1) - (lp0 - ke0);
    if log_accept.is_finite() && (log_accept >= 0.0 || rng.uniform_f64().ln() < log_accept) {
        z.copy_from_slice(&scratch.q_cur);
        *lp_target = lp_t_new;
        grad_target.copy_from_slice(&scratch.g_t_new);
        scratch.cached_q0_grad.copy_from_slice(&scratch.g_q_new);
        *cached_q0_lp = Some(log_q1);
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Full systematic resampling from normalized log-weights.
#[allow(clippy::cast_precision_loss)]
fn systematic_resample_indices(log_g: &[f64], rng: &mut Substream) -> Vec<usize> {
    let n = log_g.len();
    let lse = log_sum_exp(log_g);
    if !lse.is_finite() || n == 0 {
        return (0..n).collect();
    }
    let mut cdf = Vec::with_capacity(n);
    let mut acc = 0.0;
    for &lg in log_g {
        if lg.is_finite() {
            acc += (lg - lse).exp();
        }
        cdf.push(acc);
    }
    if acc <= 0.0 || !acc.is_finite() {
        return (0..n).collect();
    }
    for c in &mut cdf {
        *c /= acc;
    }

    let u0 = rng.uniform_f64() / (n as f64);
    let mut out = Vec::with_capacity(n);
    let mut idx = 0_usize;
    for k in 0..n {
        let u = u0 + (k as f64) / (n as f64);
        while idx + 1 < n && cdf[idx] < u {
            idx += 1;
        }
        out.push(idx);
    }
    out
}

/// Choose next `beta_next in (beta_prev, 1.0]` targeting `ESS / N >= target_ess_ratio`
/// on Winsorized pilot log-ratios `delta_i = l_tilde(z_i) - log q_0(z_i)`.
#[allow(clippy::cast_precision_loss)]
fn choose_next_beta(deltas: &[f64], beta_prev: f64, target_ess_ratio: f64) -> f64 {
    let n = deltas.len() as f64;
    // Winsorize extreme finite deltas at [5%, 95%] for robust pilot ladder tuning.
    let mut fin: Vec<f64> = deltas.iter().copied().filter(|v| v.is_finite()).collect();
    if fin.len() < 4 {
        return 1.0;
    }
    fin.sort_by(f64::total_cmp);
    let lo_w = fin[(fin.len() * 5) / 100];
    let hi_w = fin[((fin.len() * 95) / 100).min(fin.len() - 1)];
    let clipped: Vec<f64> = deltas
        .iter()
        .map(|&d| {
            if d.is_finite() {
                d.clamp(lo_w, hi_w)
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();

    let ess_at = |beta: f64| -> f64 {
        let db = beta - beta_prev;
        let lws: Vec<f64> = clipped
            .iter()
            .map(|&d| {
                if d.is_finite() {
                    db * d
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        kish_ess(&lws) / n
    };

    if ess_at(1.0) >= target_ess_ratio {
        return 1.0;
    }
    let mut lo = beta_prev;
    let mut hi = 1.0_f64;
    for _ in 0..24 {
        let mid = f64::midpoint(lo, hi);
        if ess_at(mid) >= target_ess_ratio {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo.max(beta_prev + 0.04).min(1.0)
}

/// Frozen Tempered SMC schedule produced by `STAGE_SMC_PILOT`.
#[derive(Clone, Debug)]
pub struct SmcPlan {
    /// Monotone inverse-temperature ladder `0 = beta_0 < ... < beta_T = 1`.
    pub ladder: Vec<f64>,
    /// Frozen HMC step size per transition `t = 1..ladder.len()`.
    pub step_sizes: Vec<f64>,
    /// Number of fresh production SMC particles.
    pub n_prod: usize,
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

    // 1. Pilot SMC (`STAGE_SMC_PILOT`): freeze ladder 0 = beta_0 < ... < beta_T = 1 & HMC step sizes.
    let n_pilot = 64_usize;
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
    let mut beta = 0.0_f64;
    let mut eps = (0.5 / (d as f64).powf(0.25)).clamp(0.05, 0.5);
    let mut smc_scratch = SmcScratch::new(d, transform.charts.len());

    for t in 1..=20_usize {
        if beta >= 1.0 - 1e-12 {
            break;
        }
        let deltas: Vec<f64> = (0..n_pilot)
            .map(|i| {
                if p_lp[i].is_finite() {
                    p_lp[i] - q0.log_density(&p_z[i])
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let next_beta = if t == 20 {
            1.0
        } else {
            choose_next_beta(&deltas, beta, 0.60)
        };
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

        let mut resamp_rng = Substream::new(
            plan.seed,
            PhaseDomain::Resampling,
            stage_chain_id(STAGE_SMC_PILOT, t as u32),
            0,
        );
        let idx = systematic_resample_indices(&log_g, &mut resamp_rng);
        let old_z = p_z.clone();
        let old_lp = p_lp.clone();
        let old_g = p_grad.clone();
        for (i, &src) in idx.iter().enumerate() {
            p_z[i].clone_from(&old_z[src]);
            p_lp[i] = old_lp[src];
            p_grad[i].clone_from(&old_g[src]);
        }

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
                3,
                &mut m_rng,
                &mut smc_scratch,
            )? {
                accepts += 1;
            }
        }
        let acc_rate = (accepts as f64) / (n_pilot as f64);
        step_sizes.push(eps);
        if acc_rate > 0.75 {
            eps = (eps * 1.3).min(1.0);
        } else if acc_rate < 0.45 {
            eps = (eps * 0.7).max(0.01);
        }
        beta = next_beta;
        ladder.push(beta);
    }

    let n_prod = {
        let requested = plan.n_draws.saturating_mul(plan.n_chains.max(1));
        let base = if requested > 2000 {
            requested.clamp(256, 4096)
        } else {
            requested.clamp(256, 1500)
        };
        if config.max_evals > 0 {
            let steps = ladder.len().saturating_sub(1).max(1);
            let max_by_eval = (config.max_evals / (steps * 4 + 2))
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
        n_prod,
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
        EvalOutcome::Finite(v) => v,
        EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
    };
    Ok(SmcParticle { z, lp, grad })
}

/// Deterministic incremental reweighting, pre-resampling `log Z` increment computation, and full
/// systematic resampling for `STAGE_SMC_PROD` step `step_idx` in particle-index order.
///
/// # Errors
/// Returns [`OracleError::DomainError`] if all particles have zero / non-finite incremental weight.
#[allow(clippy::cast_precision_loss)]
pub fn smc_prod_reweight_and_resample(
    particles: &mut [SmcParticle],
    q0: &DefensiveMixture<'_>,
    seed: u64,
    step_idx: usize,
    total_steps: usize,
    beta_prev: f64,
    beta_t: f64,
) -> Result<f64, OracleError> {
    let n_prod = particles.len();
    let db = beta_t - beta_prev;
    let ln_n = (n_prod as f64).ln();

    // 1. Compute log G_i = (beta_t - beta_{t-1}) * (l_tilde(z_i) - log q_0(z_i)).
    #[cfg(feature = "parallel")]
    let log_g: Vec<f64> = particles
        .par_iter()
        .map(|p| {
            if p.lp.is_finite() {
                let lq = q0.log_density(&p.z);
                if lq.is_finite() {
                    db * (p.lp - lq)
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();

    #[cfg(not(feature = "parallel"))]
    let log_g: Vec<f64> = particles
        .iter()
        .map(|p| {
            if p.lp.is_finite() {
                let lq = q0.log_density(&p.z);
                if lq.is_finite() {
                    db * (p.lp - lq)
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();

    // 2. Accumulate log Z_hat BEFORE resampling; fail explicitly on zero total weight.
    let lse_g = log_sum_exp(&log_g);
    if !lse_g.is_finite() {
        return Err(OracleError::DomainError {
            message: format!(
                "Tempered SMC production step {step_idx}/{total_steps} (beta={beta_t:.4}) has zero total incremental weight (all particles outside support or non-finite)"
            ),
        });
    }
    let log_z_inc = lse_g - ln_n;

    // 3. Full systematic resampling in deterministic particle-index order.
    let mut resamp_rng = Substream::new(
        seed,
        PhaseDomain::Resampling,
        stage_chain_id(STAGE_SMC_PROD, step_idx as u32),
        0,
    );
    let idx = systematic_resample_indices(&log_g, &mut resamp_rng);
    let old = particles.to_vec();
    for (i, &src) in idx.iter().enumerate() {
        particles[i].clone_from(&old[src]);
    }

    Ok(log_z_inc)
}

/// Double-buffered production SMC reweight + resample avoiding full `Vec<SmcParticle>` clones.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn smc_prod_reweight_and_resample_buffered(
    particles: &mut Vec<SmcParticle>,
    scratch_particles: &mut Vec<SmcParticle>,
    q0: &DefensiveMixture<'_>,
    seed: u64,
    step_idx: usize,
    total_steps: usize,
    beta_prev: f64,
    beta_t: f64,
) -> Result<f64, OracleError> {
    let n = particles.len();
    let db = beta_t - beta_prev;
    let mut log_g = Vec::with_capacity(n);
    for p in particles.iter() {
        if p.lp.is_finite() {
            let log_q = q0.log_density(&p.z);
            if log_q.is_finite() {
                log_g.push(db * (p.lp - log_q));
            } else {
                log_g.push(f64::NEG_INFINITY);
            }
        } else {
            log_g.push(f64::NEG_INFINITY);
        }
    }

    let lse_g = log_sum_exp(&log_g);
    let log_z_inc = if lse_g.is_finite() && n > 0 {
        lse_g - (n as f64).ln()
    } else {
        return Err(OracleError::BackendFailure {
            message: format!(
                "TemperedSmc: all {n} particles have non-finite incremental weights at step {step_idx}/{total_steps} (beta={beta_t:.4})"
            ),
        });
    };

    let mut resamp_rng = Substream::new(
        seed,
        PhaseDomain::Resampling,
        stage_chain_id(STAGE_SMC_PROD, step_idx as u32),
        0,
    );
    let idx = systematic_resample_indices(&log_g, &mut resamp_rng);
    if scratch_particles.len() != n {
        *scratch_particles = particles.clone();
    }
    for (i, &src) in idx.iter().enumerate() {
        scratch_particles[i].clone_from(&particles[src]);
    }
    core::mem::swap(particles, scratch_particles);

    Ok(log_z_inc)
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
            3,
            &mut m_rng,
            smc_scratch,
        )?;
    }
    Ok(())
}

/// Map final unit-weight production SMC particles from `z`-space back to original `theta`-space.
#[must_use]
pub fn finalize_smc_particles(
    particles: &[SmcParticle],
    transform: &FrozenTransform,
) -> (Vec<f64>, Vec<f64>) {
    let mut particles_theta = Vec::with_capacity(particles.len() * transform.dim);
    for p in particles {
        let (theta, _) = transform.forward(&p.z);
        particles_theta.extend_from_slice(&theta);
    }
    let log_weights = vec![0.0_f64; particles.len()];
    (particles_theta, log_weights)
}

/// Run Route C (`TemperedSmc`): freeze ladder & step sizes on `STAGE_SMC_PILOT`, then run
/// fresh unit-weight particles on `STAGE_SMC_PROD`.
fn run_tempered_smc_local<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    plan: &InferencePlan,
    config: &CascadeConfig,
    prog: Option<&progress::CascadeProgress>,
) -> Result<(Vec<f64>, Vec<f64>, f64), OracleError> {
    let d = transform.dim;
    let q0 = DefensiveMixture::new(transform);
    let smc_plan = run_smc_pilot_local(eval, transform, plan, config)?;

    let mut particles = Vec::with_capacity(smc_plan.n_prod);
    for i in 0..smc_plan.n_prod {
        particles.push(init_smc_prod_particle(eval, &q0, d, plan.seed, i as u64)?);
    }

    let mut log_z_hat = 0.0_f64;
    let total_steps = smc_plan.ladder.len().saturating_sub(1);
    let total_work = total_steps.max(1) * smc_plan.n_prod;
    let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
    let mut resample_buf: Vec<SmcParticle> = Vec::new();
    let mut smc_scratch = SmcScratch::new(d, transform.charts.len());
    for t in 1..smc_plan.ladder.len() {
        let beta_prev = smc_plan.ladder[t - 1];
        let beta_t = smc_plan.ladder[t];
        let eps_t = smc_plan.step_sizes[t - 1];

        log_z_hat += smc_prod_reweight_and_resample_buffered(
            &mut particles,
            &mut resample_buf,
            &q0,
            plan.seed,
            t,
            total_steps,
            beta_prev,
            beta_t,
        )?;

        for (i, particle) in particles.iter_mut().enumerate() {
            mutate_smc_prod_particle_with_key(
                eval,
                &q0,
                particle,
                prod_key,
                t,
                i as u64,
                beta_t,
                eps_t,
                &mut smc_scratch,
            )?;
            if let Some(p) = prog {
                p.phase3_tick(1, total_work, CascadeRoute::TemperedSmc, 0);
            }
        }
    }

    let (particles_theta, log_weights) = finalize_smc_particles(&particles, transform);
    Ok((particles_theta, log_weights, log_z_hat))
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
        let (theta, _) = transform.forward(&z_cur);
        theta_draws.extend_from_slice(&theta);
        energies.push(-lp_cur);
    }

    let evals = flat.eval_count();
    let nonfin = flat.n_nonfinite();
    let theta_chain = NutsChainOutput {
        draws: theta_draws,
        energies,
        n_divergent: 0,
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
            let (theta, _) = transform.forward(&z_cur);
            theta_draws.extend_from_slice(&theta);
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
    grad: &mut [f64],
    rng: &mut Substream,
) -> Result<(), OracleError> {
    let charts = &transform.charts;
    let k_charts = charts.len();
    if k_charts < 2 {
        return Ok(());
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
        return Ok(());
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
            return Ok(());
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
        return Ok(());
    }
    let log_p_rev_b = log_w_rev[b] - lse_rev;

    let EvalOutcome::Finite(lp_prop) = eval.log_density(&z_prop)? else {
        return Ok(());
    };
    if !lp_prop.is_finite() {
        return Ok(());
    }

    let log_det_a = charts[a].scale.log_det();
    let log_det_b = charts[b].scale.log_det();
    let log_alpha = (lp_prop - *lp) + (log_det_b - log_det_a) + (log_p_rev_b - log_p_fwd_a);
    let u_acc = rng.uniform_f64();
    let accept = log_alpha >= 0.0 || (log_alpha.is_finite() && u_acc < log_alpha.exp());
    if accept {
        let mut grad_prop = vec![0.0; d];
        if let EvalOutcome::Finite(lp_g) = eval.log_density_grad(&z_prop, &mut grad_prop)?
            && lp_g.is_finite()
            && grad_prop.iter().all(|g| g.is_finite())
        {
            z.copy_from_slice(&z_prop);
            *lp = lp_g;
            grad.copy_from_slice(&grad_prop);
        }
    }
    Ok(())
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
        None,
    )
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
    prog: Option<(&progress::CascadeProgress, usize)>,
) -> Result<(NutsChainOutput, Vec<f64>, usize, usize), OracleError> {
    let dim = transform.dim;
    let chain_id = stage_chain_id(STAGE_NUTS, chain_idx as u32);
    // Overdispersed start in z-space around chart center.
    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, u64::MAX - 1);
    let ch = &transform.charts[chain_idx % transform.charts.len()];
    let mut z0 = vec![0.0; dim];
    for j in 0..dim {
        z0[j] = ch.center[j] + 0.5 * init_rng.normal_f64();
    }

    let mut flat = FlattenedEvaluator::new(eval_inner, transform);
    // Try overdispersed start first, then fall back to the selected chart center before random
    // zero-centered retries so narrow bounded targets where Phase 1 found a valid center never fail.
    let use_teleport = transform.charts.len() >= 2;
    let z_chain = run_nuts_chain_with_progress_and_hook(
        &mut flat,
        dim,
        chain_id,
        n_warmup,
        n_draws,
        seed,
        nuts_config,
        &[z0.as_slice(), ch.center.as_slice()],
        |step, ev, z_cur, lp_cur, grad_cur, rng| {
            if use_teleport && (step + 1) % 4 == 0 {
                mode_teleport_step(ev, transform, z_cur, lp_cur, grad_cur, rng)?;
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

    // Map post-warmup draws back to original theta-space via theta = T(z).
    let mut theta_draws = Vec::with_capacity(z_chain.draws.len());
    for d_idx in 0..n_draws {
        let z_slice = &z_chain.draws[d_idx * dim..(d_idx + 1) * dim];
        let (theta, _) = transform.forward(z_slice);
        theta_draws.extend_from_slice(&theta);
    }

    let theta_chain = NutsChainOutput {
        draws: theta_draws,
        energies: z_chain.energies,
        n_divergent: z_chain.n_divergent,
        final_step_size: z_chain.final_step_size,
        inv_mass_diag: z_chain.inv_mass_diag,
    };

    Ok((theta_chain, z_chain.draws, evals, nonfin))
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

/// Single component of the split-sample empirical bridge proposal `q_bridge(z)`:
/// `0.85 * N(mu, L L^T) + 0.15 * t_7(mu, 1.15 * L)`.
struct BridgeComponent {
    center: Vec<f64>,
    scale: BridgeScale,
    weight: f64,
    log_w_minus_det: f64,
}

/// Split-sample empirical bridge proposal (Gronau et al., `arXiv:1703.05984`) fitted strictly on
/// the first half of flattened `z`-draws, combining an 85% Gaussian core with a 15% elliptical
/// Student-t (`df = 7, scale = 1.15`) defensive tail.
struct EmpiricalBridgeProposal {
    dim: usize,
    components: Vec<BridgeComponent>,
    log_norm_gauss_w: f64,
    log_norm_t_w: f64,
    half_nu_d: f64,
    nu_s2: f64,
}

impl EmpiricalBridgeProposal {
    const W_GAUSS: f64 = 0.85;
    const W_T: f64 = 0.15;
    const T_DF: f64 = 7.0;
    const T_SCALE: f64 = 1.15;

    #[allow(clippy::cast_precision_loss)]
    fn fit_component(draws: &[&[f64]], d: usize, weight: f64) -> BridgeComponent {
        let m = draws.len();
        let m_f = m as f64;
        let mut center = vec![0.0; d];
        for z in draws {
            for j in 0..d {
                center[j] += z[j];
            }
        }
        for c in &mut center {
            *c /= m_f;
        }

        let denom = (m_f - 1.0).max(1.0);
        let mut var = vec![0.0; d];
        for z in draws {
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
            for z in draws {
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
            weight,
            log_w_minus_det,
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn fit(fit_draws: &[&[f64]], transform: &FrozenTransform) -> Self {
        let d = transform.dim;
        let d_f = d as f64;
        let log_norm_gauss_w = -d_f * HALF_LN_2PI + Self::W_GAUSS.ln();
        let half_nu_d = f64::midpoint(Self::T_DF, d_f);
        let log_norm_t_w = lgamma_pos(half_nu_d)
            - lgamma_pos(0.5 * Self::T_DF)
            - 0.5 * d_f * (Self::T_DF * PI).ln()
            - d_f * Self::T_SCALE.ln()
            + Self::W_T.ln();
        let nu_s2 = Self::T_DF * Self::T_SCALE * Self::T_SCALE;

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

        Self {
            dim: d,
            components,
            log_norm_gauss_w,
            log_norm_t_w,
            half_nu_d,
            nu_s2,
        }
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        let d = self.dim;
        let mut diff = vec![0.0; d];
        let mut eps = vec![0.0; d];
        let mut terms = Vec::with_capacity(self.components.len() * 2);
        for comp in &self.components {
            for i in 0..d {
                diff[i] = z[i] - comp.center[i];
            }
            comp.scale.solve_into(&diff, &mut eps);
            let q: f64 = eps.iter().map(|&e| e * e).sum();
            terms.push(comp.log_w_minus_det + self.log_norm_gauss_w - 0.5 * q);
            terms.push(
                comp.log_w_minus_det + self.log_norm_t_w
                    - self.half_nu_d * (q / self.nu_s2).ln_1p(),
            );
        }
        log_sum_exp(&terms)
    }

    fn sample_and_log_density(&self, rng: &mut Substream) -> (Vec<f64>, f64) {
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

        let mut eps = vec![0.0; d];
        if rng.uniform_f64() < Self::W_GAUSS {
            rng.fill_normal_f64(&mut eps);
        } else {
            let chi2 = sample_chi2(Self::T_DF, rng).max(1e-30);
            let mult = Self::T_SCALE * (Self::T_DF / chi2).sqrt();
            for e in &mut eps {
                *e = mult * rng.normal_f64();
            }
        }

        let mut z = vec![0.0; d];
        comp.scale.apply_into(&eps, &mut z);
        for i in 0..d {
            z[i] += comp.center[i];
        }

        let log_q = if self.components.len() == 1 {
            let q: f64 = eps.iter().map(|&e| e * e).sum();
            crate::math::log_add_exp(
                comp.log_w_minus_det + self.log_norm_gauss_w - 0.5 * q,
                comp.log_w_minus_det + self.log_norm_t_w
                    - self.half_nu_d * (q / self.nu_s2).ln_1p(),
            )
        } else {
            self.log_density(&z)
        };
        (z, log_q)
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
    const MAX_ITER: usize = 200;
    const TOL: f64 = 1e-6;

    let finite_l1: Vec<f64> = l1.iter().copied().filter(|v| v.is_finite()).collect();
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
                let denom = crate::math::log_add_exp(log_s1 + r2, log_s2 + log_z);
                num_terms.push(r2 - denom);
            }
        }
        den_terms.clear();
        for &r1 in &finite_l1 {
            let denom = crate::math::log_add_exp(log_s1 + r1, log_s2 + log_z);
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
        .map(|&r1| -crate::math::log_add_exp(log_s1 + r1, log_s2 + log_z))
        .collect();
    let log_f2: Vec<f64> = l2
        .iter()
        .map(|&r2| {
            if r2.is_finite() {
                r2 - crate::math::log_add_exp(log_s1 + r2, log_s2 + log_z)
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
    let tau_f1 = if var_u1 > 1e-15 && u1.len() >= 8 {
        let max_lag = (u1.len() / 4).min(25);
        let mut sum_rho = 0.0;
        for lag in 1..=max_lag {
            let n_pairs = u1.len() - lag;
            let cov: f64 = u1[..n_pairs]
                .iter()
                .zip(u1[lag..].iter())
                .map(|(&a, &b)| (a - 1.0) * (b - 1.0))
                .sum::<f64>()
                / n1_f;
            let rho = cov / var_u1;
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
) -> Vec<&'a [f64]> {
    let n_chains_eval = eval_z_per_chain.len();
    let mut selected: Vec<&'a [f64]> = Vec::with_capacity(max_bridge);
    if n_chains_eval > max_bridge {
        for k in 0..max_bridge {
            let c_idx = if max_bridge <= 1 {
                0
            } else {
                (((k as u128) * ((n_chains_eval - 1) as u128)) / ((max_bridge - 1) as u128))
                    as usize
            };
            selected.push(eval_z_per_chain[c_idx][0]);
        }
        return selected;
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
        }
    }
    selected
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
    let selected = select_bridge_held_out_draws(&eval_z_per_chain, max_bridge);
    let n1 = selected.len();
    let n2 = n1;

    // Evaluate log r_1 = l_tilde(z) - log q_bridge(z) on held-out posterior draws.
    let mut l1 = Vec::with_capacity(n1);
    for z in &selected {
        let lq = q_bridge.log_density(z);
        if let EvalOutcome::Finite(lp) = eval.log_density(z)?
            && lp.is_finite()
            && lq.is_finite()
        {
            l1.push(lp - lq);
        }
    }

    // Draw fresh proposal samples on STAGE_BRIDGE and evaluate log r_2 = l_tilde(z) - log q_bridge(z).
    let mut l2 = Vec::with_capacity(n2);
    for i in 0..n2 {
        let mut rng = Substream::new(
            seed,
            PhaseDomain::Production,
            stage_chain_id(STAGE_BRIDGE, 0),
            i as u64,
        );
        let (z, lq) = q_bridge.sample_and_log_density(&mut rng);
        let val = match eval.log_density(&z)? {
            EvalOutcome::Finite(lp) if lp.is_finite() && lq.is_finite() => lp - lq,
            _ => f64::NEG_INFINITY,
        };
        l2.push(val);
    }

    Ok(estimate_bridge_log_z_from_ratios(&l1, &l2))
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
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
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
    // Pack into column-major `[draw, chain, param]` with sequential writes (`p` outer, `c` middle, `d` inner).
    let mut col_major = vec![0.0; total];
    for p in 0..n_params {
        let param_base = p * n_draws * n_chains;
        for (c, ch) in chains.iter().enumerate() {
            let dst_base = param_base + c * n_draws;
            let dst = &mut col_major[dst_base..dst_base + n_draws];
            for (d_idx, slot) in dst.iter_mut().enumerate() {
                *slot = ch.draws[d_idx * n_params + p];
            }
        }
    }

    let compute_param_diag = |p: usize| {
        let param_base = p * n_draws * n_chains;
        let chain_slices: Vec<&[f64]> = (0..n_chains)
            .map(|c| {
                let start = param_base + c * n_draws;
                &col_major[start..start + n_draws]
            })
            .collect();

        let rhat = rank_split_rhat(&chain_slices);
        let ess = bulk_tail_ess(&chain_slices);

        let param_all = &col_major[param_base..param_base + n_draws * n_chains];
        let total_n = param_all.len() as f64;
        let mean = param_all.iter().sum::<f64>() / total_n;
        let var = if param_all.len() > 1 {
            param_all
                .iter()
                .map(|&x| (x - mean) * (x - mean))
                .sum::<f64>()
                / (total_n - 1.0)
        } else {
            0.0
        };
        let param_mcse = if ess.ess_bulk > 0.0 && ess.ess_bulk.is_finite() {
            var.sqrt() / ess.ess_bulk.sqrt()
        } else {
            f64::NAN
        };
        (
            rhat.value,
            rhat.status,
            ess.ess_bulk,
            ess.ess_tail,
            param_mcse,
        )
    };

    #[cfg(feature = "parallel")]
    let per_param: Vec<_> = (0..n_params)
        .into_par_iter()
        .map(compute_param_diag)
        .collect();
    #[cfg(not(feature = "parallel"))]
    let per_param: Vec<_> = (0..n_params).map(compute_param_diag).collect();

    let mut split_rank_rhat = Vec::with_capacity(n_params);
    let mut rhat_status = Vec::with_capacity(n_params);
    let mut ess_bulk = Vec::with_capacity(n_params);
    let mut ess_tail = Vec::with_capacity(n_params);
    let mut mcse = Vec::with_capacity(n_params);
    for (rv, rs, eb, et, pm) in per_param {
        split_rank_rhat.push(rv);
        rhat_status.push(rs);
        ess_bulk.push(eb);
        ess_tail.push(et);
        mcse.push(pm);
    }

    let e_bfmi: Vec<f64> = chains.iter().map(|c| compute_e_bfmi(&c.energies)).collect();
    let n_divergent: u64 = chains.iter().map(|c| c.n_divergent).sum();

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

    let notes = vec![
        "route=FlattenedNuts".to_owned(),
        format!("n_charts={}", transform.charts.len()),
        format!("funnel_children={}", transform.funnel.children.len()),
        format!("shear_active={}", !transform.shear.is_identity()),
        format!("n_warmup={}", plan.n_warmup),
        format!("n_chains={n_chains}"),
        format!("eval_count={eval_count}"),
        format!("n_nonfinite={n_nonfinite}"),
    ];
    let provenance = make_provenance("Numenomics Cascade", desc, device, plan, notes);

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
        route: CascadeRoute::FlattenedNuts,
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
            let shell_status = if gate.shell_flagged { "FLAGGED" } else { "ok" };
            eprintln!(
                "  \x1b[32mPhase 2\x1b[0m | HzPsis k-hat={:.3} | ESS_smooth={:.1}/{} | shell={:.2} nats ({shell_status}) | route=\x1b[1m{route:?}\x1b[0m | {elapsed_ms:.1} ms",
                gate.k_hat, gate.ess_smooth, gate.m_gate, gate.shell_max_excess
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

    // Phase 2: Independent Pilot Routing Gate (`STAGE_GATE_PILOT`).
    // For high-D fast path (dim >= 256) with no forced route, skip IS pilot and route directly
    // to FlattenedNuts with FisherGeometricMean diagonal adaptation.
    let (gate, route) = if transform.dim >= 256 && config.force_route.is_none() {
        (
            RoutingGate {
                m_gate: 0,
                k_hat: f64::INFINITY,
                ess_raw: 0.0,
                ess_smooth: 0.0,
                min_eff: 0.0,
                shell_max_excess: 0.0,
                shell_flagged: false,
                tier0_passed: false,
                m_prod: 0,
            },
            CascadeRoute::FlattenedNuts,
        )
    } else {
        let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
        let gate = evaluate_routing_gate(&mut flat, &transform, plan, config)?;
        let route = select_cascade_route(&mut flat, &transform, &gate, plan, config)?;
        total_evals += flat.eval_count();
        total_nonfinite += flat.n_nonfinite();
        (gate, route)
    };
    prog.phase2_done(&gate, route);

    // Phase 3: Fresh Production Execution (Always Reported, Never Re-Escalated).
    let outcome = match route {
        CascadeRoute::Tier0DefensiveIS => {
            let m_prod = gate.m_prod;
            let q0 = DefensiveMixture::new(&transform);
            let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
            let mut particles = Vec::with_capacity(m_prod * desc.dim);
            let mut log_weights = Vec::with_capacity(m_prod);
            let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
            for i in 0..m_prod {
                let (theta, lw) = run_tier0_particle_fast(&mut flat, &q0, prod_key, i as u64)?;
                particles.extend_from_slice(&theta);
                log_weights.push(lw);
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
            let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
            let mut particles = Vec::with_capacity(m_prod * desc.dim);
            let mut log_weights = Vec::with_capacity(m_prod);
            let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
            let center_zero = vec![0.0; desc.dim];
            let f0_zero = match flat.log_density(&center_zero)? {
                EvalOutcome::Finite(v) if v.is_finite() => Some(v),
                _ => None,
            };
            for i in 0..m_prod {
                let (theta, lw) = sample_tier1_radial_particle(
                    &mut flat,
                    desc.dim,
                    prod_key,
                    STAGE_TIER1_PROD,
                    i as u64,
                    f0_zero,
                )?;
                particles.extend_from_slice(&theta);
                log_weights.push(lw);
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
            let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
            let (particles, log_weights, log_z_hat) =
                run_tempered_smc_local(&mut flat, &transform, plan, config, Some(&prog))?;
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
                Some(log_z_hat),
                total_nonfinite,
                total_evals,
            )?
        }
        CascadeRoute::FlattenedNuts => {
            let n_chains = plan.n_chains.max(1);
            let total_work = n_chains * (plan.n_warmup + plan.n_draws);
            let mut chains = Vec::with_capacity(n_chains);
            let mut z_chains = Vec::with_capacity(n_chains);
            for c in 0..n_chains {
                let (ch, z_draws, evs, nf) = if config.enable_delayed_acceptance {
                    let res = run_delayed_acceptance_chain(
                        &mut eval,
                        &transform,
                        c,
                        plan.n_warmup,
                        plan.n_draws,
                        plan.seed,
                    )?;
                    prog.phase3_tick(
                        plan.n_warmup + plan.n_draws,
                        total_work,
                        route,
                        res.0.n_divergent,
                    );
                    res
                } else {
                    run_flattened_nuts_chain_with_progress(
                        &mut eval,
                        &transform,
                        c,
                        plan.n_warmup,
                        plan.n_draws,
                        plan.seed,
                        &config.nuts,
                        Some((&prog, total_work)),
                    )?
                };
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

            let mut out = assemble_cascade_nuts_outcome(
                &desc,
                device,
                plan,
                gate,
                transform,
                &chains,
                companion_log_evidence,
                total_nonfinite,
                total_evals,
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

    let (gate, route) = if transform.dim >= 256 && config.force_route.is_none() {
        (
            RoutingGate {
                m_gate: 0,
                k_hat: f64::INFINITY,
                ess_raw: 0.0,
                ess_smooth: 0.0,
                min_eff: 0.0,
                shell_max_excess: 0.0,
                shell_flagged: false,
                tier0_passed: false,
                m_prod: 0,
            },
            CascadeRoute::FlattenedNuts,
        )
    } else {
        let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
        let gate = evaluate_routing_gate(&mut flat, &transform, plan, config)?;
        let route = select_cascade_route(&mut flat, &transform, &gate, plan, config)?;
        total_evals += flat.eval_count();
        total_nonfinite += flat.n_nonfinite();
        (gate, route)
    };
    prog.phase2_done(&gate, route);

    let outcome = match route {
        CascadeRoute::Tier0DefensiveIS => {
            let m_prod = gate.m_prod;
            let q0 = DefensiveMixture::new(&transform);
            let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
            #[cfg(feature = "parallel")]
            let results: Vec<(Vec<f64>, f64, usize, usize)> = (0..m_prod)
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
                        let res = run_tier0_particle_fast(&mut flat, &q0, prod_key, i as u64);
                        let (ws_back, gb_back, evs, nf) = flat.into_scratch();
                        *ws = ws_back;
                        *grad_buf = gb_back;
                        let (theta, lw) = res?;
                        prog.phase3_tick(1, m_prod, route, 0);
                        Ok((theta, lw, evs, nf))
                    },
                )
                .collect::<Result<Vec<_>, OracleError>>()?;

            #[cfg(not(feature = "parallel"))]
            let results: Vec<(Vec<f64>, f64, usize, usize)> = {
                let mut out = Vec::with_capacity(m_prod);
                let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                for i in 0..m_prod {
                    flat.reset_counters();
                    let (theta, lw) = run_tier0_particle_fast(&mut flat, &q0, prod_key, i as u64)?;
                    prog.phase3_tick(1, m_prod, route, 0);
                    out.push((theta, lw, flat.eval_count(), flat.n_nonfinite()));
                }
                out
            };

            let mut particles = Vec::with_capacity(m_prod * desc.dim);
            let mut log_weights = Vec::with_capacity(m_prod);
            for (theta, lw, evs, nf) in results {
                particles.extend_from_slice(&theta);
                log_weights.push(lw);
                total_evals += evs;
                total_nonfinite += nf;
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
            let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
            let f0_zero = {
                let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                let center_zero = vec![0.0; desc.dim];
                let res = match flat.log_density(&center_zero)? {
                    EvalOutcome::Finite(v) if v.is_finite() => Some(v),
                    _ => None,
                };
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
                res
            };
            #[cfg(feature = "parallel")]
            let results: Vec<(Vec<f64>, f64, usize, usize)> = (0..m_prod)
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
                        let res = sample_tier1_radial_particle(
                            &mut flat,
                            transform.dim,
                            prod_key,
                            STAGE_TIER1_PROD,
                            i as u64,
                            f0_zero,
                        );
                        let (ws_back, gb_back, evs, nf) = flat.into_scratch();
                        *ws = ws_back;
                        *grad_buf = gb_back;
                        let (theta, lw) = res?;
                        prog.phase3_tick(1, m_prod, route, 0);
                        Ok((theta, lw, evs, nf))
                    },
                )
                .collect::<Result<Vec<_>, OracleError>>()?;

            #[cfg(not(feature = "parallel"))]
            let results: Vec<(Vec<f64>, f64, usize, usize)> = {
                let mut out = Vec::with_capacity(m_prod);
                let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                for i in 0..m_prod {
                    flat.reset_counters();
                    let (theta, lw) = sample_tier1_radial_particle(
                        &mut flat,
                        transform.dim,
                        prod_key,
                        STAGE_TIER1_PROD,
                        i as u64,
                        f0_zero,
                    )?;
                    prog.phase3_tick(1, m_prod, route, 0);
                    out.push((theta, lw, flat.eval_count(), flat.n_nonfinite()));
                }
                out
            };

            let mut particles = Vec::with_capacity(m_prod * desc.dim);
            let mut log_weights = Vec::with_capacity(m_prod);
            for (theta, lw, evs, nf) in results {
                particles.extend_from_slice(&theta);
                log_weights.push(lw);
                total_evals += evs;
                total_nonfinite += nf;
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
            let q0 = DefensiveMixture::new(&transform);
            let prod_key = Philox4x32::derive_phase_key(plan.seed, PhaseDomain::Production);
            let smc_plan = {
                let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                let sp = run_smc_pilot_local(&mut flat, &transform, plan, config)?;
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
                sp
            };

            // Parallel fresh production particle initialization across Rayon workers.
            #[cfg(feature = "parallel")]
            let init_results: Vec<(SmcParticle, usize, usize)> = (0..smc_plan.n_prod)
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
                let mut out = Vec::with_capacity(smc_plan.n_prod);
                let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                for i in 0..smc_plan.n_prod {
                    flat.reset_counters();
                    let p =
                        init_smc_prod_particle(&mut flat, &q0, transform.dim, plan.seed, i as u64)?;
                    out.push((p, flat.eval_count(), flat.n_nonfinite()));
                }
                out
            };

            let mut smc_particles = Vec::with_capacity(smc_plan.n_prod);
            for (p, evs, nf) in init_results {
                total_evals += evs;
                total_nonfinite += nf;
                smc_particles.push(p);
            }

            let mut log_z_hat = 0.0_f64;
            let total_steps = smc_plan.ladder.len().saturating_sub(1);
            let total_work = total_steps.max(1) * smc_plan.n_prod;
            let mut smc_resample_buf: Vec<SmcParticle> = Vec::new();
            let n_charts = transform.charts.len();

            // Hoist per-worker evaluators, TransformWorkspaces, and SmcScratch outside the
            // tempering loop so Rayon never respawns workers on each step `t`.
            #[cfg(feature = "parallel")]
            let mut smc_workers: Vec<(
                O::WorkerEvaluator,
                TransformWorkspace,
                Vec<f64>,
                SmcScratch,
            )> = {
                let n_workers = rayon::current_num_threads().min(smc_plan.n_prod).max(1);
                let mut ws_vec = Vec::with_capacity(n_workers);
                for _ in 0..n_workers {
                    ws_vec.push((
                        oracle.spawn_worker_evaluator()?,
                        TransformWorkspace::new(&transform),
                        vec![0.0; transform.dim],
                        SmcScratch::new(transform.dim, n_charts),
                    ));
                }
                ws_vec
            };

            #[cfg(not(feature = "parallel"))]
            let mut local_smc_scratch = SmcScratch::new(transform.dim, n_charts);

            for t in 1..smc_plan.ladder.len() {
                let beta_prev = smc_plan.ladder[t - 1];
                let beta_t = smc_plan.ladder[t];
                let eps_t = smc_plan.step_sizes[t - 1];

                log_z_hat += smc_prod_reweight_and_resample_buffered(
                    &mut smc_particles,
                    &mut smc_resample_buf,
                    &q0,
                    plan.seed,
                    t,
                    total_steps,
                    beta_prev,
                    beta_t,
                )?;

                #[cfg(feature = "parallel")]
                let step_counts: Vec<(usize, usize)> = {
                    let n_workers = smc_workers.len();
                    let chunk_len = smc_particles.len().div_ceil(n_workers).max(1);
                    smc_particles
                        .par_chunks_mut(chunk_len)
                        .zip(smc_workers.par_iter_mut())
                        .enumerate()
                        .map(
                            |(w_idx, (chunk, (eval, ws, grad_buf, smc_scratch)))| -> Result<(usize, usize), OracleError> {
                                let base_idx = w_idx * chunk_len;
                                let mut flat = FlattenedEvaluator::new_with_scratch(
                                    eval,
                                    &transform,
                                    core::mem::take(ws),
                                    core::mem::take(grad_buf),
                                );
                                let mut res = Ok(());
                                for (local_i, particle) in chunk.iter_mut().enumerate() {
                                    if let Err(e) = mutate_smc_prod_particle_with_key(
                                        &mut flat,
                                        &q0,
                                        particle,
                                        prod_key,
                                        t,
                                        (base_idx + local_i) as u64,
                                        beta_t,
                                        eps_t,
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
                    let mut out = Vec::with_capacity(smc_particles.len());
                    let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                    for (i, particle) in smc_particles.iter_mut().enumerate() {
                        flat.reset_counters();
                        mutate_smc_prod_particle_with_key(
                            &mut flat,
                            &q0,
                            particle,
                            prod_key,
                            t,
                            i as u64,
                            beta_t,
                            eps_t,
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

            let (particles, log_weights) = finalize_smc_particles(&smc_particles, &transform);
            assemble_weighted_outcome(
                &desc,
                device,
                plan,
                route,
                gate,
                transform,
                particles,
                log_weights,
                Some(log_z_hat),
                total_nonfinite,
                total_evals,
            )?
        }
        CascadeRoute::FlattenedNuts => {
            let n_chains = plan.n_chains.max(1);
            let total_work = n_chains * (plan.n_warmup + plan.n_draws);
            #[cfg(feature = "parallel")]
            let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> =
                if config.enable_delayed_acceptance && n_chains == 1 {
                    let out = run_delayed_acceptance_chain_speculative(
                        oracle,
                        &transform,
                        0,
                        plan.n_warmup,
                        plan.n_draws,
                        plan.seed,
                        4,
                    )?;
                    prog.phase3_tick(
                        plan.n_warmup + plan.n_draws,
                        total_work,
                        route,
                        out.0.n_divergent,
                    );
                    vec![out]
                } else {
                    (0..n_chains)
                        .into_par_iter()
                        .map(|c| {
                            let mut worker = oracle.spawn_worker_evaluator()?;
                            let out = if config.enable_delayed_acceptance {
                                let res = run_delayed_acceptance_chain(
                                    &mut worker,
                                    &transform,
                                    c,
                                    plan.n_warmup,
                                    plan.n_draws,
                                    plan.seed,
                                )?;
                                prog.phase3_tick(
                                    plan.n_warmup + plan.n_draws,
                                    total_work,
                                    route,
                                    res.0.n_divergent,
                                );
                                res
                            } else {
                                run_flattened_nuts_chain_with_progress(
                                    &mut worker,
                                    &transform,
                                    c,
                                    plan.n_warmup,
                                    plan.n_draws,
                                    plan.seed,
                                    &config.nuts,
                                    Some((&prog, total_work)),
                                )?
                            };
                            Ok(out)
                        })
                        .collect::<Result<Vec<_>, OracleError>>()?
                };

            #[cfg(not(feature = "parallel"))]
            let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = {
                let mut out = Vec::with_capacity(n_chains);
                for c in 0..n_chains {
                    let res = if config.enable_delayed_acceptance {
                        let res = run_delayed_acceptance_chain(
                            &mut lead_eval,
                            &transform,
                            c,
                            plan.n_warmup,
                            plan.n_draws,
                            plan.seed,
                        )?;
                        prog.phase3_tick(
                            plan.n_warmup + plan.n_draws,
                            total_work,
                            route,
                            res.0.n_divergent,
                        );
                        res
                    } else {
                        run_flattened_nuts_chain_with_progress(
                            &mut lead_eval,
                            &transform,
                            c,
                            plan.n_warmup,
                            plan.n_draws,
                            plan.seed,
                            &config.nuts,
                            Some((&prog, total_work)),
                        )?
                    };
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

            let mut out = assemble_cascade_nuts_outcome(
                &desc,
                device,
                plan,
                gate,
                transform,
                &chains,
                companion_log_evidence,
                total_nonfinite,
                total_evals,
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
    let (particles, log_weights, log_z_hat) =
        run_tempered_smc_local(&mut flat, transform, plan, config, None)?;
    Ok((
        particles,
        log_weights,
        log_z_hat,
        flat.eval_count(),
        flat.n_nonfinite(),
    ))
}
