//! Deterministic dispatcher: `(ModelInput, HardwareProfile, UserContract) -> Route`, and
//! the three public entry points [`infer`], [`infer_fast_approx`], [`infer_sbi`].
//!
//! Routing rules (first match wins):
//!
//! 1. `Simulator` → SBI (`infer` refuses with [`VNextError::SimulatorRequiresSbi`]).
//! 2. `Spdmp` → AutoHorizon sticky PDMP.
//! 3. `Plan` with `T1` requested whose IR interval enclosure on the Laplace box passes the
//!    certified cost-admission law → CertifiedCore.
//! 4. `Plan` with `DiracAtom` blocks or log-barriers → AutoHorizon sticky PDMP.
//! 5. `Plan` with a plate of `>= 2` instances → ILT Sampler A; a latent Gaussian-prior
//!    field of dimension `>= 2` → ILT Sampler B.
//! 6. Otherwise (and every `Opaque` input) → TCE.

use std::sync::Arc;

use numenomics_cert_pdmp::cert_core::{
    CertifiedCoreConfig, CertifiedCoreOutcome, ClaimScope, assess_cost_admission,
    run_certified_core,
};
use numenomics_cert_pdmp::enclosure::{
    Interval as CInterval, ReferenceMeasureKind, ResidualEnclosure, ResidualEnclosureTarget,
};
use numenomics_cert_pdmp::spdmp::{
    LinearRateBound, StickyBpsConfig, StickyBpsTarget, run_sticky_bps,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::PhaseDomain;
use numenomics_ir::CompiledModelPlan;
use numenomics_ir::graph::FactorGraph;
use numenomics_ir::interval::{Interval, RayQuantity};
use numenomics_ir::schema::VarType;
use numenomics_sbi::{
    CalibrationReport, Lc2stConfig, Lc2stTest, SbiAmortizedResult, SbiEvidenceTier,
    SplitConformalCalibrator, TailFlowConfig, TailFlowSbi,
};

use crate::error::VNextError;
use crate::ilt_csir::{IltConfig, IltSampler, IltStructure, run_ilt};
use crate::laws::{
    HardwareProfile, RequestedTier, UserContract, evaluate_fast_approx_discrepancy,
    optimal_warmup_length,
};
use crate::num::norm_quantile;
use crate::sampling::{self, StreamTag};
use crate::target::{GraphTarget, Target};
use crate::tce::hmc::QUARTER_PERIOD;
use crate::tce::pathfinder::{PathfinderConfig, PathfinderResult, pathfinder};
use crate::tce::proposal::Proposal;
use crate::tce::{TceConfig, run_tce};
use crate::types::{
    ClaimKind, ClaimResult, EvidenceTier, FastApproxResult, IncompleteResult, InferenceOutcome,
    ModelInput, Route, RunDiagnostics, UnresolvedClaim, VNextResult,
};

/// Dispatcher decision.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteDecision {
    /// Route.
    pub route: Route,
    /// Human-readable reason (auditable).
    pub reason: String,
}

// ------------------------------------------------------------------ IR adapters

/// `numenomics-ir` graph as a certified-core residual target (Lebesgue reference, constant
/// interval enclosures from the IR's sound interval semantics).
#[derive(Debug)]
pub struct IrEnclosureTarget {
    graph: Arc<FactorGraph>,
}

impl IrEnclosureTarget {
    /// Wrap a continuous graph.
    pub fn new(graph: Arc<FactorGraph>) -> Self {
        Self { graph }
    }
}

impl ResidualEnclosureTarget for IrEnclosureTarget {
    fn target_digest(&self) -> [u8; 32] {
        // FNV-1a over the coordinate names, factor labels and dimension (structural digest).
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |s: &str| {
            for b in s.bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        for n in self.graph.coord_names() {
            feed(&n);
        }
        for f in self.graph.factors() {
            feed(&f.label);
        }
        let mut out = [0u8; 32];
        for (k, chunk) in out.chunks_mut(8).enumerate() {
            chunk.copy_from_slice(
                &(h.rotate_left(8 * k as u32) ^ self.graph.dim() as u64).to_le_bytes(),
            );
        }
        out
    }
    fn dim(&self) -> usize {
        self.graph.dim()
    }
    fn reference_measure(&self) -> ReferenceMeasureKind {
        ReferenceMeasureKind::Lebesgue
    }
    fn eval_log_residual(&self, z: &[f64]) -> Option<f64> {
        self.graph.eval_log_density(z).ok().filter(|v| !v.is_nan())
    }
    fn residual_enclosure(&self, cell_lo: &[f64], cell_hi: &[f64]) -> Option<ResidualEnclosure> {
        let boxes: Vec<Interval> = cell_lo
            .iter()
            .zip(cell_hi)
            .map(|(&l, &h)| Interval::new(l, h))
            .collect::<Result<_, _>>()
            .ok()?;
        let iv = self.graph.eval_interval_enclosure(&boxes).ok()?;
        if iv.lo.is_nan() || iv.hi.is_nan() || iv.hi == f64::INFINITY {
            return None;
        }
        Some(ResidualEnclosure::Constant(CInterval {
            lo: iv.lo,
            hi: iv.hi,
        }))
    }
    fn exterior_tail_upper_bound(&self, _lo: &[f64], _hi: &[f64]) -> Option<f64> {
        None
    }
}

/// `numenomics-ir` spike-and-slab graph as a sticky-BPS target. The IR reference measure of
/// a `DiracAtom` coordinate is `Lebesgue + delta_0`, i.e. atom weight `1 / kappa` with
/// `kappa = 1`. Rate bounds come from the IR's rigorous first-order ray Taylor model of the
/// directional slope, on the horizon `h = 1 / sqrt(|c_1|)` (curvature scale of the ray).
#[derive(Debug)]
pub struct IrStickyTarget {
    graph: Arc<FactorGraph>,
}

impl IrStickyTarget {
    /// Wrap a graph.
    pub fn new(graph: Arc<FactorGraph>) -> Self {
        Self { graph }
    }

    fn bound(&self, x: &[f64], v: &[f64], h: f64) -> Option<(LinearRateBound, f64, f64)> {
        let m = self
            .graph
            .ray_taylor1(x, v, h, RayQuantity::Slope, &[])
            .ok()?;
        // <grad U, v> = -slope <= -c0 - c1 s - rem.lo on s in [0, h].
        let a = -m.c0 - m.rem.lo;
        let b = -m.c1;
        (a.is_finite() && b.is_finite()).then_some((LinearRateBound::new(a, b), h, m.c1))
    }
}

impl StickyBpsTarget for IrStickyTarget {
    fn dim(&self) -> usize {
        self.graph.dim()
    }
    fn grad_u(&self, x: &[f64], grad_out: &mut [f64]) {
        if self.graph.eval_log_density_grad(x, grad_out).is_err() {
            grad_out.fill(0.0);
            return;
        }
        for g in grad_out.iter_mut() {
            *g = -*g;
        }
    }
    fn ray_rate_bound(&self, x: &[f64], v: &[f64]) -> (LinearRateBound, f64) {
        match self.bound(x, v, 1.0) {
            Some((lb, _, c1)) => {
                let h = if c1.abs() > 0.0 {
                    1.0 / c1.abs().sqrt()
                } else {
                    1.0
                };
                self.bound(x, v, h).map_or((lb, 1.0), |(b, h, _)| (b, h))
            }
            // Unbounded slope: a vanishing horizon with a huge constant rate forces an
            // immediate (rejected-or-reflected) event check rather than an unsafe move.
            None => (LinearRateBound::constant(f64::MAX.sqrt()), f64::EPSILON),
        }
    }
    fn sticky_rate(&self, _coord: usize, _x: &[f64]) -> f64 {
        1.0
    }
}

// ------------------------------------------------------------------ routing helpers

fn has_atoms_or_barriers(plan: &CompiledModelPlan) -> bool {
    !plan.barriers.is_empty()
        || plan
            .reduced()
            .blocks()
            .iter()
            .any(|b| matches!(b.ty, VarType::DiracAtom { .. }))
}

fn latent_field_dim(g: &FactorGraph) -> usize {
    g.blocks()
        .iter()
        .filter(|b| b.replicated && b.disc_offset.is_none())
        .map(|b| b.unc_dim)
        .sum()
}

fn laplace(target: &dyn Target, contract: &UserContract) -> Option<PathfinderResult> {
    pathfinder(
        target,
        None,
        &PathfinderConfig {
            max_evals: contract.budget_evals / 20,
            seed: contract.seed,
        },
    )
    .ok()
}

/// Box `mode +- Phi^{-1}(1 - alpha eps / (2 d)) sd` (Bonferroni over coordinates).
fn laplace_box(pf: &PathfinderResult, contract: &UserContract) -> (Vec<f64>, Vec<f64>) {
    let d = pf.mode.len();
    let cov = pf.q.cov();
    let z = norm_quantile(1.0 - contract.alpha * contract.epsilon / (2.0 * d.max(1) as f64));
    let lo = (0..d)
        .map(|i| pf.q.mean[i] - z * cov[i * d + i].sqrt())
        .collect();
    let hi = (0..d)
        .map(|i| pf.q.mean[i] + z * cov[i * d + i].sqrt())
        .collect();
    (lo, hi)
}

fn certified_config(contract: &UserContract, graph: &FactorGraph) -> CertifiedCoreConfig {
    CertifiedCoreConfig {
        target_eps: contract.epsilon,
        cost_budget: contract.budget_evals as f64,
        // Costs in target-evaluation units: an interval enclosure evaluates every factor
        // once with two-sided arithmetic.
        cell_cost: 2.0,
        eval_cost: 1.0,
        enclosure_order: 1,
        max_cells: (contract.memory_bytes / (64 * (graph.dim().max(1) + 4))).max(16),
        target_relative_gap: contract.epsilon,
        n_strat_samples: contract.n_req() * 16,
        n_rejection_samples: contract.n_req(),
        max_rejection_proposals: contract.budget_evals / 4,
        claim_scope: ClaimScope::BoxConditional,
        seed: contract.seed,
    }
}

fn t1_admitted(plan: &CompiledModelPlan, contract: &UserContract) -> Option<(Vec<f64>, Vec<f64>)> {
    let g = Arc::new(plan.reduced().clone());
    if g.n_discrete() > 0 || g.has_opaque() || g.dim() == 0 {
        return None;
    }
    let t = GraphTarget::new(Arc::clone(&g));
    let pf = laplace(&t, contract)?;
    let (lo, hi) = laplace_box(&pf, contract);
    let enc = IrEnclosureTarget::new(Arc::clone(&g)).residual_enclosure(&lo, &hi)?;
    let adm = assess_cost_admission(&lo, &hi, &enc, &certified_config(contract, &g));
    adm.admitted.then_some((lo, hi))
}

/// Choose the engine.
pub fn dispatch(
    input: &ModelInput,
    hw: &HardwareProfile,
    contract: &UserContract,
) -> RouteDecision {
    let _ = hw;
    let (route, reason) = match input {
        ModelInput::Simulator(_) => (Route::Sbi, "likelihood-free simulator".to_string()),
        ModelInput::Spdmp(_) => (Route::AutoHorizonSpdmp, "spike-and-slab input".to_string()),
        ModelInput::Opaque(_) => (Route::Tce, "opaque target: ensemble engine".to_string()),
        ModelInput::Plan(plan) => {
            let g = plan.reduced();
            if contract.target_tier == RequestedTier::T1 && t1_admitted(plan, contract).is_some() {
                (
                    Route::CertifiedCore,
                    "T1 requested and IR enclosure admitted by the cost law".to_string(),
                )
            } else if has_atoms_or_barriers(plan) {
                (
                    Route::AutoHorizonSpdmp,
                    "DiracAtom blocks or log-barriers".to_string(),
                )
            } else if g.plates().iter().any(|p| p.count >= 2) {
                (
                    Route::IltCsir(IltSampler::A),
                    format!(
                        "plate with {} instances",
                        g.plates().iter().map(|p| p.count).max().unwrap_or(0)
                    ),
                )
            } else if latent_field_dim(g) >= 2 {
                (
                    Route::IltCsir(IltSampler::B),
                    format!("latent field of dimension {}", latent_field_dim(g)),
                )
            } else {
                (
                    Route::Tce,
                    "no exploitable structure: ensemble engine".to_string(),
                )
            }
        }
    };
    RouteDecision { route, reason }
}

// ------------------------------------------------------------------ result assembly

fn moments(draws: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let d = draws.first().map_or(0, Vec::len);
    let n = draws.len().max(1) as f64;
    let mut m = vec![0.0; d];
    for x in draws {
        for j in 0..d {
            m[j] += x[j] / n;
        }
    }
    let mut v = vec![0.0; d];
    for x in draws {
        for j in 0..d {
            v[j] += (x[j] - m[j]).powi(2) / (n - 1.0).max(1.0);
        }
    }
    (m, v.iter().map(|x| x.sqrt()).collect())
}

fn back_sample(plan: &CompiledModelPlan, draws: &[Vec<f64>], seed: u64) -> Vec<Vec<f64>> {
    let bs = plan.back_sampler();
    draws
        .iter()
        .enumerate()
        .filter_map(|(i, th)| {
            let mut rng = sampling::stream(
                seed,
                PhaseDomain::Production,
                i as u64,
                StreamTag::BackSample,
                0,
            );
            bs.sample(th, &[], &mut rng).ok().map(|(t, _)| t)
        })
        .collect()
}

fn required(tier: RequestedTier) -> Vec<(ClaimKind, EvidenceTier)> {
    match tier {
        RequestedTier::T0 => vec![
            (ClaimKind::PosteriorDraws, EvidenceTier::T2),
            (ClaimKind::Evidence, EvidenceTier::T0),
            (ClaimKind::UnbiasedExpectation, EvidenceTier::T0),
        ],
        RequestedTier::T1 => vec![
            (ClaimKind::EvidenceBounds, EvidenceTier::T1),
            (ClaimKind::TvBound, EvidenceTier::T1),
        ],
        RequestedTier::T2 => vec![(ClaimKind::PosteriorDraws, EvidenceTier::T2)],
    }
}

fn finish(
    mut res: VNextResult,
    contract: &UserContract,
    mut unresolved: Vec<UnresolvedClaim>,
) -> InferenceOutcome {
    for (kind, tier) in required(contract.target_tier) {
        let ok = res.claims.iter().any(|c| c.kind == kind && c.tier <= tier);
        if !ok && !unresolved.iter().any(|u| u.kind == kind) {
            unresolved.push(UnresolvedClaim {
                kind,
                requested: tier,
                reason: format!(
                    "{kind:?} not established at tier {tier:?} by route {:?}",
                    res.route
                ),
            });
        }
    }
    res.claims.sort_by_key(|c| c.tier);
    if unresolved.is_empty() {
        InferenceOutcome::Completed(res)
    } else {
        InferenceOutcome::Incomplete(IncompleteResult {
            partial: res,
            unresolved_claims: unresolved,
        })
    }
}

fn base_result(
    route: Route,
    reason: &str,
    names: Vec<String>,
    draws: Vec<Vec<f64>>,
) -> VNextResult {
    let (mean, sd) = moments(&draws);
    VNextResult {
        route,
        route_reason: reason.to_string(),
        param_names: names,
        draws,
        full_draws: Vec::new(),
        mean,
        sd,
        claims: Vec::new(),
        diagnostics: RunDiagnostics::default(),
    }
}

// ------------------------------------------------------------------ engines

fn run_tce_route(
    target: &dyn Target,
    reason: &str,
    hw: &HardwareProfile,
    contract: &UserContract,
) -> Result<(VNextResult, Vec<UnresolvedClaim>), VNextError> {
    let cfg = TceConfig::new(contract.clone(), hw.clone());
    let out = run_tce(target, &cfg)?;
    let mut res = base_result(Route::Tce, reason, target.param_names(), out.draws.clone());
    res.mean.clone_from(&out.mean);
    res.sd = out.var.iter().map(|v| v.max(0.0).sqrt()).collect();
    res.diagnostics.n_evals = out.n_evals;
    let mut unresolved = Vec::new();
    let z = contract.z_alpha();
    if target.normalization() == NormalizationProvenance::Exact && out.log_z.is_finite() {
        res.claims.push(ClaimResult {
            kind: ClaimKind::Evidence,
            tier: EvidenceTier::T0,
            value: out.log_z,
            interval: Some((out.log_z - z * out.log_z_se, out.log_z + z * out.log_z_se)),
            detail: format!(
                "frozen-ladder SMC, {} islands (unbiased Z)",
                out.smc_runs.len().max(1)
            ),
        });
    }
    if let Some(g) = &out.gls {
        res.claims.push(ClaimResult {
            kind: ClaimKind::Holonomy,
            tier: EvidenceTier::T2,
            value: g.holonomy_chi2,
            interval: None,
            detail: format!("dof {}, p = {:.4}", g.dof, g.p_value),
        });
    }
    if let Some(s) = &out.stationary {
        res.diagnostics.rhat = Some(s.convergence.nested_rhat.max(s.convergence.split_rhat));
        res.diagnostics.ess = Some(s.convergence.ess_bulk);
        res.diagnostics.divergences = s.n_divergent;
        if s.converged {
            res.claims.push(ClaimResult {
                kind: ClaimKind::PosteriorDraws,
                tier: EvidenceTier::T2,
                value: s.convergence.ess_bulk,
                interval: None,
                detail: format!(
                    "{:?} kernel, nested R-hat {:.4}",
                    s.kernel, s.convergence.nested_rhat
                ),
            });
        } else {
            unresolved.push(UnresolvedClaim {
                kind: ClaimKind::PosteriorDraws,
                requested: EvidenceTier::T2,
                reason: "stationary diagnostics not met within the evaluation budget".into(),
            });
        }
    }
    if let Some(c) = &out.coupled {
        if c.complete() {
            res.claims.push(ClaimResult {
                kind: ClaimKind::UnbiasedExpectation,
                tier: EvidenceTier::T0,
                value: c.mean.first().copied().unwrap_or(f64::NAN),
                interval: c
                    .mean_se
                    .first()
                    .map(|s| (c.mean[0] - z * s, c.mean[0] + z * s)),
                detail: format!(
                    "L-lag coupled HMC, L = {}, {} pairs",
                    c.lag,
                    c.meeting_times.len()
                ),
            });
            res.claims.push(ClaimResult {
                kind: ClaimKind::TvBound,
                tier: EvidenceTier::T0,
                value: c.tv_bound(0),
                interval: None,
                detail: "Biswas–Jacob–Vanetti bound at t = 0 (estimated)".into(),
            });
        } else {
            unresolved.push(UnresolvedClaim {
                kind: ClaimKind::UnbiasedExpectation,
                requested: EvidenceTier::T0,
                reason: format!("{} censored coupled pairs", c.n_censored),
            });
        }
    }
    if !out.completed && unresolved.is_empty() {
        unresolved.push(UnresolvedClaim {
            kind: ClaimKind::PosteriorDraws,
            requested: EvidenceTier::from(contract.target_tier),
            reason: format!("evaluation budget exhausted ({} evaluations)", out.n_evals),
        });
    }
    Ok((res, unresolved))
}

fn run_certified_route(
    plan: &CompiledModelPlan,
    reason: &str,
    contract: &UserContract,
    lo: &[f64],
    hi: &[f64],
) -> Option<VNextResult> {
    let g = Arc::new(plan.reduced().clone());
    let t = IrEnclosureTarget::new(Arc::clone(&g));
    let cfg = certified_config(contract, &g);
    let CertifiedCoreOutcome::Certified(ok) = run_certified_core(&t, lo, hi, &cfg) else {
        return None;
    };
    let d = g.dim();
    let draws: Vec<Vec<f64>> = ok
        .rejection_samples
        .chunks(d)
        .map(<[f64]>::to_vec)
        .collect();
    let mut res = base_result(Route::CertifiedCore, reason, g.coord_names(), draws);
    res.full_draws = back_sample(plan, &res.draws, contract.seed);
    res.claims.push(ClaimResult {
        kind: ClaimKind::EvidenceBounds,
        tier: EvidenceTier::T1,
        value: ok.z_hi.ln(),
        interval: Some((ok.z_lo.ln(), ok.z_hi.ln())),
        detail: format!("box-conditional, {:?}", ok.scope),
    });
    res.claims.push(ClaimResult {
        kind: ClaimKind::TvBound,
        tier: EvidenceTier::T1,
        value: ok.tv_cert.tv_bound,
        interval: None,
        detail: "all-events TV certificate of the enclosure envelope".into(),
    });
    let z = contract.z_alpha();
    let zs = &ok.stratified;
    res.claims.push(ClaimResult {
        kind: ClaimKind::Evidence,
        tier: EvidenceTier::T0,
        value: zs.z_hat.ln(),
        interval: Some((
            (zs.z_hat - z * zs.sd_upper_bound)
                .max(f64::MIN_POSITIVE)
                .ln(),
            (zs.z_hat + z * zs.sd_upper_bound).ln(),
        )),
        detail: "Theorem-B stratified estimate".into(),
    });
    if !res.draws.is_empty() {
        res.claims.push(ClaimResult {
            kind: ClaimKind::PosteriorDraws,
            tier: EvidenceTier::T1,
            value: res.draws.len() as f64,
            interval: None,
            detail: "exact i.i.d. rejection draws (box-conditional)".into(),
        });
    }
    Some(res)
}

fn run_spdmp_route(graph: &Arc<FactorGraph>, reason: &str, contract: &UserContract) -> VNextResult {
    let t = IrStickyTarget::new(Arc::clone(graph));
    let d = graph.dim();
    // AutoHorizon: double the horizon until the posterior means of two successive horizons
    // agree within epsilon posterior sds (or the event budget is spent).
    let mut horizon = contract.n_req() as f64;
    let mut prev: Option<numenomics_cert_pdmp::spdmp::StickyBpsResult> = None;
    let mut out;
    loop {
        out = run_sticky_bps(
            &t,
            &StickyBpsConfig {
                total_time: horizon,
                burnin_time: horizon / 5.0,
                refresh_rate: 1.0,
                max_events: contract.budget_evals as u64,
                seed: contract.seed,
                init_x: Some(vec![0.1; d]),
            },
        );
        let sd: Vec<f64> = (0..d)
            .map(|j| {
                (out.posterior_second_moments[j] - out.posterior_means[j].powi(2))
                    .max(0.0)
                    .sqrt()
            })
            .collect();
        let agree = prev.as_ref().is_some_and(|p| {
            (0..d).all(|j| {
                (p.posterior_means[j] - out.posterior_means[j]).abs()
                    <= contract.epsilon * sd[j].max(f64::MIN_POSITIVE)
            })
        });
        let spent = out.n_reflections + out.n_refreshes + out.n_sticks + out.n_unsticks;
        if agree || spent as usize >= contract.budget_evals / 2 {
            let mut res = base_result(
                Route::AutoHorizonSpdmp,
                reason,
                graph.coord_names(),
                Vec::new(),
            );
            res.mean.clone_from(&out.posterior_means);
            res.sd = sd;
            res.diagnostics.n_evals = spent;
            if agree {
                res.claims.push(ClaimResult {
                    kind: ClaimKind::PosteriorDraws,
                    tier: EvidenceTier::T2,
                    value: horizon,
                    interval: None,
                    detail: format!("sticky BPS, horizon {horizon} (successive-horizon agreement)"),
                });
            }
            return res;
        }
        prev = Some(out);
        horizon *= 2.0;
    }
}

fn run_ilt_route(
    plan: &CompiledModelPlan,
    sampler: IltSampler,
    reason: &str,
    hw: &HardwareProfile,
    contract: &UserContract,
) -> Result<(VNextResult, Vec<UnresolvedClaim>), VNextError> {
    let g = Arc::new(plan.reduced().clone());
    let s = match sampler {
        IltSampler::A => IltStructure::from_plates(Arc::clone(&g))?,
        IltSampler::B => IltStructure::latent_field(Arc::clone(&g))?,
    };
    let t = GraphTarget::new(Arc::clone(&g));
    let n_req = contract.n_req();
    let chains = hw
        .free_width(contract.memory_bytes)
        .map_or(4, |(w, _)| w)
        .clamp(4, 64);
    // Overdispersed starts from the Pathfinder approximation.
    let inits: Vec<Vec<f64>> = match laplace(&t, contract) {
        Some(pf) => (0..chains)
            .map(|c| {
                let mut rng = sampling::stream(
                    contract.seed,
                    PhaseDomain::Pilot,
                    c as u64,
                    StreamTag::Fit,
                    1,
                );
                pf.q.sample(&mut rng)
            })
            .collect(),
        None => vec![vec![0.0; g.dim()]],
    };
    let n_warm = optimal_warmup_length(s.globals.len(), n_req).max(100);
    let n_draws = (2 * n_req).div_ceil(chains).max(n_warm);
    // Continuation cap from the evaluation budget: one iteration costs about one typical
    // trajectory (`QUARTER_PERIOD d^{1/4}` gradients) plus one CSIR/Newton sweep (one more).
    let per_iter = (QUARTER_PERIOD * (g.dim().max(1) as f64).powf(0.25)).ceil() as usize + 1;
    let max_draws = (contract.budget_evals / (chains * per_iter))
        .saturating_sub(n_warm)
        .max(n_draws);
    let cfg = IltConfig {
        sampler,
        chains,
        n_warmup: n_warm,
        n_draws,
        max_draws,
        newton_steps: 8,
        n_req,
        seed: contract.seed,
    };
    let out = run_ilt(&s, &inits, &cfg)?;
    let draws = out.pooled();
    let mut res = base_result(Route::IltCsir(sampler), reason, g.coord_names(), draws);
    res.mean.clone_from(&out.rb_mean);
    res.full_draws = back_sample(plan, &res.draws, contract.seed);
    res.diagnostics.rhat = Some(out.rhat_globals);
    res.diagnostics.ess = Some(out.ess_globals);
    res.diagnostics.divergences = out.n_divergent as u64;
    let mut unresolved = Vec::new();
    if out.converged {
        res.claims.push(ClaimResult {
            kind: ClaimKind::PosteriorDraws,
            tier: EvidenceTier::T2,
            value: out.ess_globals,
            interval: None,
            detail: format!(
                "ILT {sampler:?}, R-hat {:.4}, K = {:?}",
                out.rhat_globals,
                out.k_per_block.iter().max()
            ),
        });
    } else {
        unresolved.push(UnresolvedClaim {
            kind: ClaimKind::PosteriorDraws,
            requested: EvidenceTier::T2,
            reason: format!(
                "R-hat {:.4} / ESS {:.1} below target",
                out.rhat_globals, out.ess_globals
            ),
        });
    }
    Ok((res, unresolved))
}

/// Full inference with typestate outcome.
///
/// # Errors
/// [`VNextError::SimulatorRequiresSbi`] for simulator inputs; invalid prices; engine
/// failures that leave no usable result.
pub fn infer(
    input: &ModelInput,
    hw: &HardwareProfile,
    contract: &UserContract,
) -> Result<InferenceOutcome, VNextError> {
    contract.validate()?;
    let decision = dispatch(input, hw, contract);
    let reason = decision.reason.as_str();
    match (input, decision.route) {
        (ModelInput::Simulator(_), _) => Err(VNextError::SimulatorRequiresSbi),
        (ModelInput::Spdmp(g), _) => Ok(finish(
            run_spdmp_route(g, reason, contract),
            contract,
            Vec::new(),
        )),
        (ModelInput::Opaque(t), _) => {
            let (res, un) = run_tce_route(t.as_ref(), reason, hw, contract)?;
            Ok(finish(res, contract, un))
        }
        (ModelInput::Plan(plan), route) => {
            let g = Arc::new(plan.reduced().clone());
            match route {
                Route::CertifiedCore => {
                    let box_ = t1_admitted(plan, contract);
                    if let Some(res) = box_
                        .and_then(|(lo, hi)| run_certified_route(plan, reason, contract, &lo, &hi))
                    {
                        return Ok(finish(res, contract, Vec::new()));
                    }
                    let t = GraphTarget::new(g);
                    let (mut res, mut un) =
                        run_tce_route(&t, "certified core refused: TCE fallback", hw, contract)?;
                    res.full_draws = back_sample(plan, &res.draws, contract.seed);
                    un.push(UnresolvedClaim {
                        kind: ClaimKind::EvidenceBounds,
                        requested: EvidenceTier::T1,
                        reason: "certified core refused".into(),
                    });
                    Ok(finish(res, contract, un))
                }
                Route::AutoHorizonSpdmp => Ok(finish(
                    run_spdmp_route(&g, reason, contract),
                    contract,
                    Vec::new(),
                )),
                Route::IltCsir(s) => {
                    let (res, un) = run_ilt_route(plan, s, reason, hw, contract)?;
                    Ok(finish(res, contract, un))
                }
                Route::Tce | Route::Sbi => {
                    let t = GraphTarget::new(g);
                    let (mut res, un) = run_tce_route(&t, reason, hw, contract)?;
                    res.full_draws = back_sample(plan, &res.draws, contract.seed);
                    let mut un = un;
                    if contract.target_tier == RequestedTier::T1 {
                        un.push(UnresolvedClaim {
                            kind: ClaimKind::EvidenceBounds,
                            requested: EvidenceTier::T1,
                            reason: "IR enclosure not admitted by the certified cost law".into(),
                        });
                    }
                    Ok(finish(res, contract, un))
                }
            }
        }
    }
}

/// FastApprox: Pathfinder draws with the mandatory depth-1 IS discrepancy check
/// (estimands = coordinates). Reports `Unverifiable` whenever `k_hat >= 1/2`.
///
/// # Errors
/// [`VNextError::SimulatorRequiresSbi`] / [`VNextError::Unsupported`] for inputs without a
/// density; Pathfinder failures.
pub fn infer_fast_approx(
    input: &ModelInput,
    hw: &HardwareProfile,
    contract: &UserContract,
) -> Result<FastApproxResult, VNextError> {
    let _ = hw;
    contract.validate()?;
    let target: Arc<dyn Target> = match input {
        ModelInput::Plan(p) => Arc::new(GraphTarget::new(Arc::new(p.reduced().clone()))),
        ModelInput::Opaque(t) => Arc::clone(t),
        ModelInput::Spdmp(_) => {
            return Err(VNextError::Unsupported(
                "FastApprox on spike-and-slab".into(),
            ));
        }
        ModelInput::Simulator(_) => return Err(VNextError::SimulatorRequiresSbi),
    };
    let pf = pathfinder(
        target.as_ref(),
        None,
        &PathfinderConfig {
            max_evals: contract.budget_evals / 20,
            seed: contract.seed,
        },
    )?;
    let s = contract.n_req() * 10;
    let rows: Vec<(Vec<f64>, f64)> = crate::par::par_map(s, |i| {
        let mut rng = sampling::stream(
            contract.seed,
            PhaseDomain::Production,
            i as u64,
            StreamTag::Proposal,
            7,
        );
        let x = pf.q.sample(&mut rng);
        let lw = target.log_density(&x) - pf.q.log_prob(&x);
        (x, if lw.is_nan() { f64::NEG_INFINITY } else { lw })
    });
    let (draws, log_weights): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    let report =
        evaluate_fast_approx_discrepancy(&draws, &log_weights, contract.epsilon, contract.alpha);
    let (mean, _) = moments(&draws);
    Ok(FastApproxResult {
        draws,
        log_weights,
        mean,
        report,
    })
}

/// Amortized SBI with dataset-local LC2ST and split-conformal calibration.
///
/// # Errors
/// [`VNextError::InvalidInput`] for non-simulator inputs; SBI training / calibration errors.
pub fn infer_sbi(
    input: &ModelInput,
    contract: &UserContract,
) -> Result<SbiAmortizedResult, VNextError> {
    let ModelInput::Simulator(m) = input else {
        return Err(VNextError::InvalidInput(
            "infer_sbi needs a simulator input".into(),
        ));
    };
    let n = m.n_simulations.max(64);
    let n_cal = (n / 4).max(16);
    let n_train = n - n_cal;
    let sim = |i: usize| {
        let mut rng = sampling::stream(
            contract.seed,
            PhaseDomain::Pilot,
            i as u64,
            StreamTag::Proposal,
            11,
        );
        let th = m.prior.sample(&mut rng);
        let y = (m.simulate)(&th, &mut rng);
        (y, th)
    };
    let pairs: Vec<(Vec<f64>, Vec<f64>)> = crate::par::par_map(n, sim);
    let (ys, ths): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    let mut flow = TailFlowSbi::new(TailFlowConfig {
        data_dim: m.y_obs.len(),
        param_dim: m.prior.dim(),
        seed: contract.seed,
        ..TailFlowConfig::default()
    })?;
    flow.fit(&ys[..n_train], &ths[..n_train], None)?;
    let mut rng = sampling::stream(
        contract.seed,
        PhaseDomain::Production,
        0,
        StreamTag::Proposal,
        12,
    );
    let mut post_cal = Vec::with_capacity(n_cal);
    let mut scores = Vec::with_capacity(n_cal);
    for i in n_train..n {
        post_cal.push(flow.sample_posterior(1, &ys[i], &mut rng)?.remove(0));
        scores.push(
            -flow
                .log_prob_posterior(&ths[i], &ys[i])
                .unwrap_or(f64::NEG_INFINITY)
                .max(-f64::MAX),
        );
    }
    let lc = Lc2stTest::fit(
        &ys[n_train..],
        &ths[n_train..],
        &post_cal,
        Lc2stConfig {
            alpha: contract.alpha,
            seed: contract.seed,
            ..Lc2stConfig::default()
        },
    )?;
    let draws = flow.sample_posterior(contract.n_req() * 10, &m.y_obs, &mut rng)?;
    let local = lc.evaluate_local(&m.y_obs, &draws)?;
    let conf = SplitConformalCalibrator::from_scores(&scores, contract.alpha)?.summary();
    let tier = if local.passed {
        SbiEvidenceTier::T4LocalCalibrated
    } else {
        SbiEvidenceTier::T5AmortizedUnverified
    };
    let report = CalibrationReport {
        lc2st_stat: local.statistic,
        lc2st_p_value: local.p_value,
        lc2st_alpha: contract.alpha,
        lc2st_passed: local.passed,
        conformal_threshold: conf.threshold,
        conformal_alpha: contract.alpha,
        n_calibration: n_cal,
        proper_log_score: Some(-scores.iter().sum::<f64>() / scores.len() as f64),
        sharpness_volume: None,
    };
    Ok(SbiAmortizedResult::new(
        draws,
        tier,
        local.statistic,
        local.p_value,
        conf.threshold,
        contract.alpha,
        0.0,
        report,
        vec![format!(
            "TailFlow-SBI trained on {n_train} simulations, {n_cal} calibration pairs"
        )],
    )?)
}
