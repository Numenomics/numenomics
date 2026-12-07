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
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use numenomics_diag::rhat::rank_split_rhat;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::jet_sheaf::{collapse_radial_jet, fd_jet4_affine, log_sphere_area, sample_truncated_t3};
use crate::math::{
    HALF_LN_2PI, can_report_evidence, dot, log_sum_exp, make_provenance, sample_chi2,
};
use crate::nuts::{MetricAdaptation, NutsChainOutput, NutsConfig, run_nuts_chain_core};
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
    /// NUTS configuration used by Route D (`FlattenedNuts`, defaulting to `FisherGeometricMean`).
    pub nuts: NutsConfig,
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
                ..NutsConfig::default()
            },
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
const MIX_WEIGHTS: [f64; 5] = [0.50, 0.25, 0.15, 0.05, 0.05];

/// 5-component defensive proposal `q_0(z)` over the frozen `K` charts in `z`-space.
#[derive(Clone, Debug)]
pub struct DefensiveMixture<'a> {
    transform: &'a FrozenTransform,
}

impl<'a> DefensiveMixture<'a> {
    /// Wrap the frozen charts of `transform` as the 5-component defensive mixture `q_0(z)`.
    #[must_use]
    pub const fn new(transform: &'a FrozenTransform) -> Self {
        Self { transform }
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
        let comp = if u_comp < 0.50 {
            0
        } else if u_comp < 0.75 {
            1
        } else if u_comp < 0.90 {
            2
        } else if u_comp < 0.95 {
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

        let mapped = chart.scale.apply_linear(&eps);
        let mut z = Vec::with_capacity(d);
        for i in 0..d {
            z.push(chart.center[i] + mapped[i]);
        }
        z
    }

    /// Exact `log q_0(z)` via log-sum-exp over all `5 * K` components.
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn log_density(&self, z: &[f64]) -> f64 {
        let d = self.transform.dim;
        let d_f = d as f64;
        let charts = &self.transform.charts;
        let mut terms = Vec::with_capacity(charts.len() * 5);
        let mut diff = vec![0.0; d];

        for ch in charts {
            let log_pi = ch.weight.max(1e-300).ln();
            let log_det_l = ch.scale.log_det();
            for i in 0..d {
                diff[i] = z[i] - ch.center[i];
            }
            let eps = ch.scale.solve_linear(&diff);
            let q: f64 = eps.iter().map(|&e| e * e).sum();

            // 0: N(mu_k, L_k)
            let lp0 = -d_f * HALF_LN_2PI - log_det_l - 0.5 * q;
            terms.push(log_pi + MIX_WEIGHTS[0].ln() + lp0);

            // 1, 2, 3: Elliptical t_nu(mu_k, s * L_k)
            for &(idx, nu, s) in &[(1, 7.0_f64, 1.15_f64), (2, 3.0, 1.50), (3, 1.0, 2.00)] {
                let half_nu_d = f64::midpoint(nu, d_f);
                let lp_t = lgamma_pos(half_nu_d)
                    - lgamma_pos(0.5 * nu)
                    - 0.5 * d_f * (nu * PI).ln()
                    - log_det_l
                    - d_f * s.ln()
                    - half_nu_d * (q / (nu * s * s)).ln_1p();
                terms.push(log_pi + MIX_WEIGHTS[idx].ln() + lp_t);
            }

            // 4: Independent product Cauchy(0, 2.0) mapped by L_k
            let s_prod = 2.0_f64;
            let log_norm_c = (PI * s_prod).ln();
            let mut lp4 = -log_det_l;
            for &ej in &eps {
                let r = ej / s_prod;
                lp4 -= log_norm_c + (r * r).ln_1p();
            }
            terms.push(log_pi + MIX_WEIGHTS[4].ln() + lp4);
        }

        log_sum_exp(&terms)
    }

    /// Exact `(log q_0(z), grad_z log q_0(z))` via responsibility-weighted smooth score.
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn log_density_and_grad(&self, z: &[f64]) -> (f64, Vec<f64>) {
        let d = self.transform.dim;
        let d_f = d as f64;
        let charts = &self.transform.charts;
        let n_terms = charts.len() * 5;
        let mut log_terms = Vec::with_capacity(n_terms);
        let mut grads_z: Vec<Vec<f64>> = Vec::with_capacity(n_terms);
        let mut diff = vec![0.0; d];

        for ch in charts {
            let log_pi = ch.weight.max(1e-300).ln();
            let log_det_l = ch.scale.log_det();
            for i in 0..d {
                diff[i] = z[i] - ch.center[i];
            }
            let eps = ch.scale.solve_linear(&diff);
            let q: f64 = eps.iter().map(|&e| e * e).sum();

            // 0: N(mu_k, L_k)
            let lp0 = -d_f * HALF_LN_2PI - log_det_l - 0.5 * q;
            let g_eps0: Vec<f64> = eps.iter().map(|&e| -e).collect();
            log_terms.push(log_pi + MIX_WEIGHTS[0].ln() + lp0);
            grads_z.push(ch.scale.solve_linear_transpose(&g_eps0));

            // 1, 2, 3: Elliptical t_nu(mu_k, s * L_k)
            for &(idx, nu, s) in &[(1, 7.0_f64, 1.15_f64), (2, 3.0, 1.50), (3, 1.0, 2.00)] {
                let half_nu_d = f64::midpoint(nu, d_f);
                let lp_t = lgamma_pos(half_nu_d)
                    - lgamma_pos(0.5 * nu)
                    - 0.5 * d_f * (nu * PI).ln()
                    - log_det_l
                    - d_f * s.ln()
                    - half_nu_d * (q / (nu * s * s)).ln_1p();
                let factor = -(nu + d_f) / (nu * s * s + q);
                let g_eps: Vec<f64> = eps.iter().map(|&e| factor * e).collect();
                log_terms.push(log_pi + MIX_WEIGHTS[idx].ln() + lp_t);
                grads_z.push(ch.scale.solve_linear_transpose(&g_eps));
            }

            // 4: Independent product Cauchy(0, 2.0)
            let s_prod = 2.0_f64;
            let s2 = s_prod * s_prod;
            let log_norm_c = (PI * s_prod).ln();
            let mut lp4 = -log_det_l;
            let mut g_eps4 = Vec::with_capacity(d);
            for &ej in &eps {
                let r = ej / s_prod;
                lp4 -= log_norm_c + (r * r).ln_1p();
                g_eps4.push(-2.0 * ej / (s2 + ej * ej));
            }
            log_terms.push(log_pi + MIX_WEIGHTS[4].ln() + lp4);
            grads_z.push(ch.scale.solve_linear_transpose(&g_eps4));
        }

        let log_q = log_sum_exp(&log_terms);
        let mut grad = vec![0.0; d];
        if log_q.is_finite() {
            for (lt, gz) in log_terms.iter().zip(grads_z.iter()) {
                let resp = (lt - log_q).exp();
                if resp > 0.0 && resp.is_finite() {
                    for i in 0..d {
                        grad[i] += resp * gz[i];
                    }
                }
            }
        }
        (log_q, grad)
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
    let mut log_weights = Vec::with_capacity(m_gate);

    for i in 0..m_gate {
        let mut rng = Substream::new(
            plan.seed,
            PhaseDomain::Pilot,
            stage_chain_id(STAGE_GATE_PILOT, 0),
            i as u64,
        );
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
    let m_min = (plan.n_draws * plan.n_chains.max(1)).clamp(512, 2048);
    let m_max = if config.max_evals > 0 {
        (config.max_evals / 2).clamp(256, 4096)
    } else {
        4096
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
        let mut lws = Vec::with_capacity(pilot_n);
        for i in 0..pilot_n {
            let (_z, lw) = sample_tier1_radial_particle(
                eval,
                transform.dim,
                plan.seed,
                STAGE_TIER1_PILOT,
                i as u64,
            )?;
            lws.push(lw);
        }
        let hz = compute_hz_psis(&lws, TiedWeightsPolicy::Undefined);
        let k_hat = hz.k_hat.unwrap_or(f64::INFINITY);
        let ess_raw = kish_ess(&lws);
        let ess_smooth = kish_ess(&hz.smoothed_log_weights);
        let eff = ess_raw.min(ess_smooth) / (pilot_n as f64);
        if k_hat.is_finite() && k_hat < 0.50 && eff >= 0.15 {
            return Ok(CascadeRoute::Tier1RadialJetPoU);
        }
    }
    Ok(CascadeRoute::FlattenedNuts)
}

// ============================================================================
// Route A: Tier-0 Fresh Defensive IS (STAGE_TIER0_PROD)
// ============================================================================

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
    let mut rng = Substream::new(
        seed,
        PhaseDomain::Production,
        stage_chain_id(STAGE_TIER0_PROD, 0),
        particle_idx,
    );
    let z = q0.sample(&mut rng);
    let log_q = q0.log_density(&z);
    let (theta, _) = transform.forward(&z);
    let lw = match eval.log_density(&z)? {
        EvalOutcome::Finite(lp) if lp.is_finite() && log_q.is_finite() => lp - log_q,
        EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
    };
    Ok((theta, lw))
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
        recovered_funnel,
        transform,
        n_nonfinite,
        eval_count,
    })
}

// ============================================================================
// Route B: Tier-1 Radial Taylor-Jet PoU (STAGE_TIER1_PILOT / STAGE_TIER1_PROD)
// ============================================================================

/// Sample a single plain i.i.d. radial jet particle in standardized `z`-space (`K == 1`).
#[allow(clippy::cast_precision_loss)]
fn sample_tier1_radial_particle<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    dim: usize,
    seed: u64,
    stage_tag: u32,
    particle_idx: u64,
) -> Result<(Vec<f64>, f64), OracleError> {
    let phase = if stage_tag == STAGE_TIER1_PILOT {
        PhaseDomain::Pilot
    } else {
        PhaseDomain::Production
    };
    let mut rng = Substream::new(seed, phase, stage_chain_id(stage_tag, 0), particle_idx);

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
    let (r_loc, r_scale) = match fd_jet4_affine(eval, &center, &u, 1e-2, &mut scratch)? {
        EvalOutcome::Finite(jet) => collapse_radial_jet(jet, dim, 0.15, 8.0),
        EvalOutcome::OutsideSupport => (((dim.saturating_sub(1)) as f64).max(1.0).sqrt(), 1.0),
    };

    let (r, log_q_r) = sample_truncated_t3(r_loc, r_scale, &mut rng);
    let z: Vec<f64> = u.iter().map(|&ui| r * ui).collect();
    let log_area = log_sphere_area(dim);
    let log_q = log_q_r - log_area - ((dim.saturating_sub(1)) as f64) * r.ln();

    let lw = match eval.log_density(&z)? {
        EvalOutcome::Finite(lp) if lp.is_finite() && log_q.is_finite() => lp - log_q,
        EvalOutcome::Finite(_) | EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
    };
    Ok((z, lw))
}

// ============================================================================
// Route C: Tempered SMC (STAGE_SMC_PILOT -> STAGE_SMC_PROD)
// ============================================================================

/// Execute one `pi_beta`-invariant HMC mutation kernel (3 leapfrog steps) using exact
/// smooth `grad_z log q_0(z)`.
#[allow(clippy::too_many_arguments)]
fn smc_hmc_step<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    q0: &DefensiveMixture<'_>,
    z: &mut Vec<f64>,
    lp_target: &mut f64,
    grad_target: &mut Vec<f64>,
    beta: f64,
    eps: f64,
    n_leapfrog: usize,
    rng: &mut Substream,
) -> Result<bool, OracleError> {
    let d = z.len();
    let (log_q0, grad_q0) = q0.log_density_and_grad(z);
    let lp0 = (1.0 - beta) * log_q0 + beta * (*lp_target);
    let mut p: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
    let ke0 = 0.5 * dot(&p, &p);

    let mut q_cur = z.clone();
    let mut g_cur: Vec<f64> = (0..d)
        .map(|i| (1.0 - beta) * grad_q0[i] + beta * grad_target[i])
        .collect();
    let mut g_t_new = vec![0.0; d];
    let mut lp_t_new = *lp_target;

    // Half step momentum.
    for i in 0..d {
        p[i] += 0.5 * eps * g_cur[i];
    }

    for step in 0..n_leapfrog {
        for i in 0..d {
            q_cur[i] += eps * p[i];
            if !q_cur[i].is_finite() {
                return Ok(false);
            }
        }
        let EvalOutcome::Finite(lpt) = eval.log_density_grad(&q_cur, &mut g_t_new)? else {
            return Ok(false);
        };
        lp_t_new = lpt;
        let (_lq, gq) = q0.log_density_and_grad(&q_cur);
        for i in 0..d {
            g_cur[i] = (1.0 - beta) * gq[i] + beta * g_t_new[i];
            if !g_cur[i].is_finite() {
                return Ok(false);
            }
        }
        let p_scale = if step + 1 == n_leapfrog { 0.5 } else { 1.0 };
        for i in 0..d {
            p[i] += p_scale * eps * g_cur[i];
        }
    }

    let (log_q1, _) = q0.log_density_and_grad(&q_cur);
    let lp1 = (1.0 - beta) * log_q1 + beta * lp_t_new;
    let ke1 = 0.5 * dot(&p, &p);
    let log_accept = (lp1 - ke1) - (lp0 - ke0);
    if log_accept.is_finite() && (log_accept >= 0.0 || rng.uniform_f64().ln() < log_accept) {
        *z = q_cur;
        *lp_target = lp_t_new;
        *grad_target = g_t_new;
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
    let mut p_z: Vec<Vec<f64>> = Vec::with_capacity(n_pilot);
    let mut p_lp = vec![f64::NEG_INFINITY; n_pilot];
    let mut p_grad = vec![vec![0.0; d]; n_pilot];
    for i in 0..n_pilot {
        let mut rng = Substream::new(
            plan.seed,
            PhaseDomain::Pilot,
            stage_chain_id(STAGE_SMC_PILOT, 0),
            i as u64,
        );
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
            choose_next_beta(&deltas, beta, 0.65)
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
        for i in 0..n_pilot {
            if !p_lp[i].is_finite() {
                continue;
            }
            let mut m_rng = Substream::new(
                plan.seed,
                PhaseDomain::Pilot,
                stage_chain_id(STAGE_SMC_PILOT, t as u32),
                i as u64,
            );
            if smc_hmc_step(
                eval,
                &q0,
                &mut p_z[i],
                &mut p_lp[i],
                &mut p_grad[i],
                next_beta,
                eps,
                3,
                &mut m_rng,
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
        let base = (plan.n_draws * plan.n_chains.max(1)).clamp(256, 1024);
        if config.max_evals > 0 {
            let steps = ladder.len().saturating_sub(1).max(1);
            let max_by_eval = (config.max_evals / (steps * 4 + 2)).max(64);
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
    let mut log_g = Vec::with_capacity(n_prod);
    for p in particles.iter() {
        if p.lp.is_finite() {
            let lq = q0.log_density(&p.z);
            if lq.is_finite() {
                log_g.push(db * (p.lp - lq));
            } else {
                log_g.push(f64::NEG_INFINITY);
            }
        } else {
            log_g.push(f64::NEG_INFINITY);
        }
    }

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

/// Apply 2 sweeps of 3-step `pi_{beta_t}`-invariant HMC mutation to a single production SMC
/// particle using its index-keyed `Philox` substream.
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
    if !particle.lp.is_finite() {
        return Ok(());
    }
    let mut m_rng = Substream::new(
        seed,
        PhaseDomain::Production,
        stage_chain_id(STAGE_SMC_PROD, step_idx as u32),
        particle_idx,
    );
    for _sweep in 0..2 {
        let _ = smc_hmc_step(
            eval,
            q0,
            &mut particle.z,
            &mut particle.lp,
            &mut particle.grad,
            beta_t,
            eps_t,
            3,
            &mut m_rng,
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
    for t in 1..smc_plan.ladder.len() {
        let beta_prev = smc_plan.ladder[t - 1];
        let beta_t = smc_plan.ladder[t];
        let eps_t = smc_plan.step_sizes[t - 1];

        log_z_hat += smc_prod_reweight_and_resample(
            &mut particles,
            &q0,
            plan.seed,
            t,
            total_steps,
            beta_prev,
            beta_t,
        )?;

        for (i, particle) in particles.iter_mut().enumerate() {
            mutate_smc_prod_particle(eval, &q0, particle, plan.seed, t, i as u64, beta_t, eps_t)?;
        }
    }

    let (particles_theta, log_weights) = finalize_smc_particles(&particles, transform);
    Ok((particles_theta, log_weights, log_z_hat))
}

// ============================================================================
// Route D: Flattened NUTS (STAGE_NUTS) + Optional Split-Half Bridge (STAGE_BRIDGE)
// ============================================================================

/// Execute a single Route D (`FlattenedNuts`) chain in `z`-space and map post-warmup draws
/// back to original `theta`-space.
///
/// Keyed strictly by `stage_chain_id(STAGE_NUTS, chain_idx)` so local and Rayon parallel
/// runs are **bit-identical**.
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
    let z_chain = run_nuts_chain_core(
        &mut flat,
        dim,
        chain_id,
        n_warmup,
        n_draws,
        seed,
        nuts_config,
        &[z0.as_slice(), ch.center.as_slice()],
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

/// Optional split-half Meng-Wong bridge estimator on `STAGE_BRIDGE` using `z`-space draws
/// and `q_0(z)` (evaluated strictly on the second half of draws, independent of proposal fit).
#[allow(clippy::cast_precision_loss)]
fn run_split_half_bridge<E: GradEvaluator>(
    eval: &mut FlattenedEvaluator<'_, E>,
    transform: &FrozenTransform,
    z_chains: &[Vec<f64>],
    seed: u64,
) -> Result<Option<f64>, OracleError> {
    let d = transform.dim;
    let q0 = DefensiveMixture::new(transform);

    // Collect second half of draws across chains (capped at 512 total).
    let mut post_z: Vec<&[f64]> = Vec::new();
    for z_buf in z_chains {
        let n_draws = z_buf.len() / d;
        let half = n_draws / 2;
        for i in half..n_draws {
            post_z.push(&z_buf[i * d..(i + 1) * d]);
        }
    }
    if post_z.len() < 16 {
        return Ok(None);
    }
    let step = (post_z.len() / 256).max(1);
    let selected: Vec<&[f64]> = post_z.into_iter().step_by(step).take(256).collect();
    let n1 = selected.len();
    let n2 = n1;

    // Evaluate log r_1 = l_tilde(z) - log q_0(z) on posterior draws.
    let mut l1 = Vec::with_capacity(n1);
    for z in &selected {
        let lq = q0.log_density(z);
        if let EvalOutcome::Finite(lp) = eval.log_density(z)?
            && lp.is_finite()
            && lq.is_finite()
        {
            l1.push(lp - lq);
        }
    }
    // Draw fresh proposal samples on STAGE_BRIDGE and evaluate log r_2 = l_tilde(z) - log q_0(z).
    let mut l2 = Vec::with_capacity(n2);
    for i in 0..n2 {
        let mut rng = Substream::new(
            seed,
            PhaseDomain::Production,
            stage_chain_id(STAGE_BRIDGE, 0),
            i as u64,
        );
        let z = q0.sample(&mut rng);
        let lq = q0.log_density(&z);
        let val = match eval.log_density(&z)? {
            EvalOutcome::Finite(lp) if lp.is_finite() && lq.is_finite() => lp - lq,
            _ => f64::NEG_INFINITY,
        };
        l2.push(val);
    }

    if l1.is_empty() || l2.iter().all(|v| !v.is_finite()) {
        return Ok(None);
    }

    // Meng-Wong fixed-point iteration for log Z.
    let n1_f = l1.len() as f64;
    let n2_f = l2.len() as f64;
    let s1 = n1_f / (n1_f + n2_f);
    let s2 = n2_f / (n1_f + n2_f);
    let log_s1 = s1.ln();
    let log_s2 = s2.ln();

    // Initialize from IS estimate on l2.
    let mut log_z = log_sum_exp(&l2) - n2_f.ln();
    if !log_z.is_finite() {
        log_z = l1.iter().sum::<f64>() / n1_f;
    }

    for _ in 0..100 {
        let mut num_terms = Vec::with_capacity(l2.len());
        for &r2 in &l2 {
            if r2.is_finite() {
                let denom = crate::math::log_add_exp(log_s1 + r2, log_s2 + log_z);
                num_terms.push(r2 - denom);
            }
        }
        let mut den_terms = Vec::with_capacity(l1.len());
        for &r1 in &l1 {
            let denom = crate::math::log_add_exp(log_s1 + r1, log_s2 + log_z);
            den_terms.push(-denom);
        }
        if num_terms.is_empty() || den_terms.is_empty() {
            return Ok(None);
        }
        let next_log_z =
            (log_sum_exp(&num_terms) - n2_f.ln()) - (log_sum_exp(&den_terms) - n1_f.ln());
        if !next_log_z.is_finite() {
            return Ok(None);
        }
        if (next_log_z - log_z).abs() < 1e-8 {
            return Ok(Some(next_log_z));
        }
        log_z = next_log_z;
    }

    Ok(log_z.is_finite().then_some(log_z))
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
    let mut col_major = vec![0.0; total];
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
        for d_idx in 0..n_draws {
            for p in 0..n_params {
                let src = d_idx * n_params + p;
                let dst = d_idx + c * n_draws + p * n_draws * n_chains;
                col_major[dst] = ch.draws[src];
            }
        }
    }

    let mut split_rank_rhat = Vec::with_capacity(n_params);
    let mut rhat_status = Vec::with_capacity(n_params);
    let mut ess_bulk = Vec::with_capacity(n_params);
    let mut ess_tail = Vec::with_capacity(n_params);
    let mut mcse = Vec::with_capacity(n_params);

    for p in 0..n_params {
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

        split_rank_rhat.push(rhat.value);
        rhat_status.push(rhat.status);
        ess_bulk.push(ess.ess_bulk);
        ess_tail.push(ess.ess_tail);
        mcse.push(param_mcse);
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
        recovered_funnel,
        transform,
        n_nonfinite,
        eval_count,
    })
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

    // Phase 2: Independent Pilot Routing Gate (`STAGE_GATE_PILOT`).
    let (gate, route) = {
        let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
        let gate = evaluate_routing_gate(&mut flat, &transform, plan, config)?;
        let route = select_cascade_route(&mut flat, &transform, &gate, plan, config)?;
        total_evals += flat.eval_count();
        total_nonfinite += flat.n_nonfinite();
        (gate, route)
    };

    // Phase 3: Fresh Production Execution (Always Reported, Never Re-Escalated).
    match route {
        CascadeRoute::Tier0DefensiveIS => {
            let m_prod = gate.m_prod;
            let mut particles = Vec::with_capacity(m_prod * desc.dim);
            let mut log_weights = Vec::with_capacity(m_prod);
            let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
            for i in 0..m_prod {
                let (theta, lw) = run_tier0_particle(&mut flat, &transform, plan.seed, i as u64)?;
                particles.extend_from_slice(&theta);
                log_weights.push(lw);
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
            )
        }
        CascadeRoute::Tier1RadialJetPoU => {
            let m_prod = gate.m_prod.min(1024);
            let mut particles = Vec::with_capacity(m_prod * desc.dim);
            let mut log_weights = Vec::with_capacity(m_prod);
            let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
            for i in 0..m_prod {
                let (z, lw) = sample_tier1_radial_particle(
                    &mut flat,
                    desc.dim,
                    plan.seed,
                    STAGE_TIER1_PROD,
                    i as u64,
                )?;
                let (theta, _) = transform.forward(&z);
                particles.extend_from_slice(&theta);
                log_weights.push(lw);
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
            )
        }
        CascadeRoute::TemperedSmc => {
            let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
            let (particles, log_weights, log_z_hat) =
                run_tempered_smc_local(&mut flat, &transform, plan, config)?;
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
            )
        }
        CascadeRoute::FlattenedNuts => {
            let n_chains = plan.n_chains.max(1);
            let mut chains = Vec::with_capacity(n_chains);
            let mut z_chains = Vec::with_capacity(n_chains);
            for c in 0..n_chains {
                let (ch, z_draws, evs, nf) = run_flattened_nuts_chain(
                    &mut eval,
                    &transform,
                    c,
                    plan.n_warmup,
                    plan.n_draws,
                    plan.seed,
                    &config.nuts,
                )?;
                total_evals += evs;
                total_nonfinite += nf;
                chains.push(ch);
                z_chains.push(z_draws);
            }

            let companion_log_evidence = if plan.output_request == OutputRequest::AbsoluteEvidence
                && can_report_evidence(&desc)
            {
                let mut flat = FlattenedEvaluator::new(&mut eval, &transform);
                let bridge = run_split_half_bridge(&mut flat, &transform, &z_chains, plan.seed)?;
                total_evals += flat.eval_count();
                total_nonfinite += flat.n_nonfinite();
                bridge
            } else {
                None
            };

            assemble_cascade_nuts_outcome(
                &desc,
                device,
                plan,
                gate,
                transform,
                &chains,
                companion_log_evidence,
                total_nonfinite,
                total_evals,
            )
        }
    }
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

    let (gate, route) = {
        let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
        let gate = evaluate_routing_gate(&mut flat, &transform, plan, config)?;
        let route = select_cascade_route(&mut flat, &transform, &gate, plan, config)?;
        total_evals += flat.eval_count();
        total_nonfinite += flat.n_nonfinite();
        (gate, route)
    };

    match route {
        CascadeRoute::Tier0DefensiveIS => {
            let m_prod = gate.m_prod;
            #[cfg(feature = "parallel")]
            let results: Vec<(Vec<f64>, f64, usize, usize)> = (0..m_prod)
                .into_par_iter()
                .map_init(
                    || oracle.spawn_worker_evaluator(),
                    |eval_res, i| {
                        let eval = match eval_res {
                            Ok(ev) => ev,
                            Err(e) => return Err(e.clone()),
                        };
                        let mut flat = FlattenedEvaluator::new(eval, &transform);
                        let (theta, lw) =
                            run_tier0_particle(&mut flat, &transform, plan.seed, i as u64)?;
                        Ok((theta, lw, flat.eval_count(), flat.n_nonfinite()))
                    },
                )
                .collect::<Result<Vec<_>, OracleError>>()?;

            #[cfg(not(feature = "parallel"))]
            let results: Vec<(Vec<f64>, f64, usize, usize)> = {
                let mut out = Vec::with_capacity(m_prod);
                for i in 0..m_prod {
                    let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                    let (theta, lw) =
                        run_tier0_particle(&mut flat, &transform, plan.seed, i as u64)?;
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
            )
        }
        CascadeRoute::Tier1RadialJetPoU => {
            let m_prod = gate.m_prod.min(1024);
            #[cfg(feature = "parallel")]
            let results: Vec<(Vec<f64>, f64, usize, usize)> = (0..m_prod)
                .into_par_iter()
                .map_init(
                    || oracle.spawn_worker_evaluator(),
                    |eval_res, i| {
                        let eval = match eval_res {
                            Ok(ev) => ev,
                            Err(e) => return Err(e.clone()),
                        };
                        let mut flat = FlattenedEvaluator::new(eval, &transform);
                        let (theta, lw) =
                            run_tier1_particle(&mut flat, &transform, plan.seed, i as u64)?;
                        Ok((theta, lw, flat.eval_count(), flat.n_nonfinite()))
                    },
                )
                .collect::<Result<Vec<_>, OracleError>>()?;

            #[cfg(not(feature = "parallel"))]
            let results: Vec<(Vec<f64>, f64, usize, usize)> = {
                let mut out = Vec::with_capacity(m_prod);
                for i in 0..m_prod {
                    let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                    let (theta, lw) =
                        run_tier1_particle(&mut flat, &transform, plan.seed, i as u64)?;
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
            )
        }
        CascadeRoute::TemperedSmc => {
            let q0 = DefensiveMixture::new(&transform);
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
                    || oracle.spawn_worker_evaluator(),
                    |eval_res, i| {
                        let eval = match eval_res {
                            Ok(ev) => ev,
                            Err(e) => return Err(e.clone()),
                        };
                        let mut flat = FlattenedEvaluator::new(eval, &transform);
                        let p = init_smc_prod_particle(
                            &mut flat,
                            &q0,
                            transform.dim,
                            plan.seed,
                            i as u64,
                        )?;
                        Ok((p, flat.eval_count(), flat.n_nonfinite()))
                    },
                )
                .collect::<Result<Vec<_>, OracleError>>()?;

            #[cfg(not(feature = "parallel"))]
            let init_results: Vec<(SmcParticle, usize, usize)> = {
                let mut out = Vec::with_capacity(smc_plan.n_prod);
                for i in 0..smc_plan.n_prod {
                    let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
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
            for t in 1..smc_plan.ladder.len() {
                let beta_prev = smc_plan.ladder[t - 1];
                let beta_t = smc_plan.ladder[t];
                let eps_t = smc_plan.step_sizes[t - 1];

                log_z_hat += smc_prod_reweight_and_resample(
                    &mut smc_particles,
                    &q0,
                    plan.seed,
                    t,
                    total_steps,
                    beta_prev,
                    beta_t,
                )?;

                #[cfg(feature = "parallel")]
                let step_counts: Vec<(usize, usize)> = smc_particles
                    .par_iter_mut()
                    .enumerate()
                    .map_init(
                        || oracle.spawn_worker_evaluator(),
                        |eval_res, (i, particle)| {
                            let eval = match eval_res {
                                Ok(ev) => ev,
                                Err(e) => return Err(e.clone()),
                            };
                            let mut flat = FlattenedEvaluator::new(eval, &transform);
                            mutate_smc_prod_particle(
                                &mut flat, &q0, particle, plan.seed, t, i as u64, beta_t, eps_t,
                            )?;
                            Ok((flat.eval_count(), flat.n_nonfinite()))
                        },
                    )
                    .collect::<Result<Vec<_>, OracleError>>()?;

                #[cfg(not(feature = "parallel"))]
                let step_counts: Vec<(usize, usize)> = {
                    let mut out = Vec::with_capacity(smc_particles.len());
                    for (i, particle) in smc_particles.iter_mut().enumerate() {
                        let mut flat = FlattenedEvaluator::new(&mut lead_eval, &transform);
                        mutate_smc_prod_particle(
                            &mut flat, &q0, particle, plan.seed, t, i as u64, beta_t, eps_t,
                        )?;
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
            )
        }
        CascadeRoute::FlattenedNuts => {
            let n_chains = plan.n_chains.max(1);
            #[cfg(feature = "parallel")]
            let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = (0..n_chains)
                .into_par_iter()
                .map(|c| {
                    let mut worker = oracle.spawn_worker_evaluator()?;
                    run_flattened_nuts_chain(
                        &mut worker,
                        &transform,
                        c,
                        plan.n_warmup,
                        plan.n_draws,
                        plan.seed,
                        &config.nuts,
                    )
                })
                .collect::<Result<Vec<_>, OracleError>>()?;

            #[cfg(not(feature = "parallel"))]
            let chain_outputs: Vec<(NutsChainOutput, Vec<f64>, usize, usize)> = {
                let mut out = Vec::with_capacity(n_chains);
                for c in 0..n_chains {
                    out.push(run_flattened_nuts_chain(
                        &mut lead_eval,
                        &transform,
                        c,
                        plan.n_warmup,
                        plan.n_draws,
                        plan.seed,
                        &config.nuts,
                    )?);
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

            let companion_log_evidence = if plan.output_request == OutputRequest::AbsoluteEvidence
                && can_report_evidence(&desc)
            {
                let (ev, evs, nf) =
                    run_cascade_bridge_local(&mut lead_eval, &transform, &z_chains, plan.seed)?;
                total_evals += evs;
                total_nonfinite += nf;
                ev
            } else {
                None
            };

            assemble_cascade_nuts_outcome(
                &desc,
                device,
                plan,
                gate,
                transform,
                &chains,
                companion_log_evidence,
                total_nonfinite,
                total_evals,
            )
        }
    }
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
    let ev = run_split_half_bridge(&mut flat, transform, z_chains, seed)?;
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
    let (z, lw) =
        sample_tier1_radial_particle(eval, transform.dim, seed, STAGE_TIER1_PROD, particle_idx)?;
    let (theta, _) = transform.forward(&z);
    Ok((theta, lw))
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
        run_tempered_smc_local(&mut flat, transform, plan, config)?;
    Ok((
        particles,
        log_weights,
        log_z_hat,
        flat.eval_count(),
        flat.n_nonfinite(),
    ))
}
