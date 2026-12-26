//! Deterministic dispatcher: `(ModelInput, HardwareProfile, UserContract) -> Route`, and
//! the three public entry points [`infer`], [`infer_fast_approx`], [`infer_sbi`].
//!
//! Routing rules (first match wins):
//!
//! 1. `Simulator` → SBI (`infer` refuses with [`VNextError::SimulatorRequiresSbi`]).
//! 2. `Spdmp` → AutoHorizon sticky PDMP.
//! 3. `Plan` with `T1` requested whose IR interval enclosure on the Laplace box passes the
//!    certified cost-admission law **and** whose requested domain is certifiable (a full-space
//!    request needs a verified exterior tail ceiling; a box-conditional one is an explicit
//!    [`CertifiedScope::BoxConditional`] opt-in) → CertifiedCore.
//! 4. `Plan` with residual discrete coordinates → TCE's mixed CDO-Kinetic kernel (sampled
//!    jointly with the continuous coordinates, never held fixed).
//! 5. `Plan` with `DiracAtom` blocks → AutoHorizon sticky PDMP (only `DiracAtom` coordinates
//!    stick; log-barrier-only graphs stay on the support-preserving continuous kernels).
//! 6. `Plan` with a plate of `>= 2` instances → ILT Sampler A; a latent Gaussian-prior
//!    field of dimension `>= 2` → ILT Sampler B.
//! 7. Otherwise (and every `Opaque` input) → TCE.

use std::sync::Arc;

use numenomics_cert_pdmp::cert_core::{
    CertifiedCoreConfig, CertifiedCoreOutcome, ClaimScope, DomainScope, assess_cost_admission,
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
use numenomics_ir::graph::{FactorGraph, FactorKind, LocalTape, SlotSource, TNode};
use numenomics_ir::interval::{Interval, RayQuantity};
use numenomics_ir::schema::VarType;
use numenomics_sbi::{
    CalibrationReport, Lc2stConfig, Lc2stTest, SbiAmortizedResult, SbiEvidenceTier,
    SplitConformalCalibrator, TailFlowConfig, TailFlowSbi,
};

use crate::error::VNextError;
use crate::ilt_csir::{
    IltConfig, IltSampler, IltStructure, is_std_normal_block, run_ilt_with_full_metric,
};
use crate::laws::StationaryKernel;
use crate::laws::{
    CertifiedScope, HardwareProfile, RequestedTier, UserContract, evaluate_fast_approx_discrepancy,
    optimal_warmup_length, target_rhat,
};
use crate::num::{bulk_ess, split_rhat};
use crate::sampling::{self, StreamTag};
use crate::target::{
    Conditioned, Counted, DiscreteKind, EvalCounter, GraphTarget, MixedTarget, Target,
};
use crate::tce::cdo::{CdoConfig, run_cdo_kinetic_budgeted};
use crate::tce::hmc::Metric;
use crate::tce::hmc::QUARTER_PERIOD;
use crate::tce::pathfinder::{PathfinderConfig, PathfinderResult, pathfinder};
use crate::tce::proposal::Proposal;
use crate::tce::stationary::{StationaryConfig, run_stationary};
use crate::tce::{Readout, TceConfig, run_tce};
use crate::types::{
    ClaimDomain, ClaimKind, ClaimResult, EvidenceTier, FastApproxResult, IncompleteResult,
    InferenceOutcome, ModelInput, Route, RunDiagnostics, TvSubject, UnresolvedClaim, VNextResult,
};
use numenomics_core::special::normal_quantile;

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
    /// Sound geometric-slab + exponential-tail-majorization upper bound on the exterior
    /// integral mass `int_{R^d \ [lo, hi]} pi_tilde(z) dz` for 1–2D continuous graphs.
    ///
    /// Returns `None` when `d > 2`, discrete variables are present, any slab enclosure is
    /// non-finite, or the uniform derivative bound on the infinite tail cannot certify
    /// strictly negative log-density decay.
    fn exterior_tail_upper_bound(&self, lo: &[f64], hi: &[f64]) -> Option<f64> {
        let d = self.graph.dim();
        if !(1..=2).contains(&d) || lo.len() != d || hi.len() != d || self.graph.n_discrete() > 0 {
            return None;
        }
        for j in 0..d {
            if !(lo[j].is_finite() && hi[j].is_finite() && lo[j] < hi[j]) {
                return None;
            }
        }
        match d {
            1 => exterior_tail_1d(&self.graph, lo[0], hi[0]),
            2 => exterior_tail_2d(&self.graph, [lo[0], lo[1]], [hi[0], hi[1]]),
            _ => None,
        }
    }
}

/// `numenomics-ir` spike-and-slab graph as a sticky-BPS target. The IR reference measure of
/// a `DiracAtom` coordinate is `Lebesgue + delta_0`, i.e. atom weight `1 / kappa` with
/// `kappa = 1`; every other coordinate has the plain Lebesgue reference (`kappa = 0`: it
/// crosses zero without sticking). Rate bounds come from the IR's rigorous first-order ray
/// Taylor model of the directional slope, on the horizon `h = 1 / sqrt(|c_1|)` (curvature
/// scale of the ray).
#[derive(Debug)]
pub struct IrStickyTarget {
    graph: Arc<FactorGraph>,
    /// `kappa_i` per unconstrained coordinate (`1` on `DiracAtom` blocks, else `0`).
    kappa: Vec<f64>,
}

impl IrStickyTarget {
    /// Wrap a graph; stickiness is derived from the blocks' [`VarType::DiracAtom`] types.
    pub fn new(graph: Arc<FactorGraph>) -> Self {
        let mut kappa = vec![0.0; graph.dim()];
        for b in graph.blocks() {
            if matches!(b.ty, VarType::DiracAtom { .. }) {
                kappa[b.unc_offset..b.unc_offset + b.unc_dim].fill(1.0);
            }
        }
        Self { graph, kappa }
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
    fn sticky_rate(&self, coord: usize, _x: &[f64]) -> f64 {
        self.kappa.get(coord).copied().unwrap_or(0.0)
    }
}

// ------------------------------------------------------------------ routing helpers

fn has_dirac_atoms(g: &FactorGraph) -> bool {
    g.blocks()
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
            alpha: contract.alpha,
        },
    )
    .ok()
}

/// Box `mode +- Phi^{-1}(1 - alpha eps / (2 d)) sd` (Bonferroni over coordinates),
/// expanded along any heavy-tailed / skewed coordinate slice until the log-density
/// drops by at least `ln(1 / p_tail)` below the mode (or enclosure/cost admission stops).
fn laplace_box(
    t: &dyn Target,
    enc_target: &IrEnclosureTarget,
    pf: &PathfinderResult,
    contract: &UserContract,
    cfg: &CertifiedCoreConfig,
) -> (Vec<f64>, Vec<f64>, bool) {
    let d = pf.mode.len();
    let cov = pf.q.cov();
    let p_tail = (contract.alpha * contract.epsilon / (2.0 * d.max(1) as f64)).clamp(1e-12, 0.25);
    let z = normal_quantile(1.0 - p_tail);
    let mut lo: Vec<f64> = (0..d)
        .map(|i| pf.q.mean[i] - z * cov[i * d + i].sqrt())
        .collect();
    let mut hi: Vec<f64> = (0..d)
        .map(|i| pf.q.mean[i] + z * cov[i * d + i].sqrt())
        .collect();
    let lp_mode = t.log_density(&pf.mode);
    if !lp_mode.is_finite() {
        return (lo, hi, false);
    }
    let log_drop = p_tail.ln();
    let mut probe = pf.mode.clone();
    let mut admitted_last = false;
    let can_admit = |lo_c: &[f64], hi_c: &[f64]| -> bool {
        if contract.certified_scope == CertifiedScope::FullSpace
            && !enc_target
                .exterior_tail_upper_bound(lo_c, hi_c)
                .is_some_and(|u| u.is_finite() && u >= 0.0)
        {
            return false;
        }
        enc_target
            .residual_enclosure(lo_c, hi_c)
            .is_some_and(|enc| assess_cost_admission(lo_c, hi_c, &enc, cfg).admitted)
    };
    let max_probes_per_side = (contract.budget_evals / (4 * d.max(1))).max(1);
    for i in 0..d {
        let sd = cov[i * d + i].sqrt();
        if !(sd.is_finite() && sd > 0.0) {
            continue;
        }
        let mut step_lo = (pf.mode[i] - lo[i]).max(sd);
        let mut probes = 0usize;
        while probes < max_probes_per_side {
            probe[i] = lo[i];
            let lp = t.log_density(&probe);
            probes += 1;
            if !lp.is_finite() || lp - lp_mode <= log_drop {
                break;
            }
            let cand_val = lo[i] - step_lo;
            if !cand_val.is_finite() || cand_val >= lo[i] {
                break;
            }
            let mut lo_cand = lo.clone();
            lo_cand[i] = cand_val;
            if !can_admit(&lo_cand, &hi) {
                break;
            }
            lo[i] = cand_val;
            admitted_last = true;
            step_lo *= 2.0;
        }
        probe[i] = pf.mode[i];
        let mut step_hi = (hi[i] - pf.mode[i]).max(sd);
        probes = 0;
        while probes < max_probes_per_side {
            probe[i] = hi[i];
            let lp = t.log_density(&probe);
            probes += 1;
            if !lp.is_finite() || lp - lp_mode <= log_drop {
                break;
            }
            let cand_val = hi[i] + step_hi;
            if !cand_val.is_finite() || cand_val <= hi[i] {
                break;
            }
            let mut hi_cand = hi.clone();
            hi_cand[i] = cand_val;
            if !can_admit(&lo, &hi_cand) {
                break;
            }
            hi[i] = cand_val;
            admitted_last = true;
            step_hi *= 2.0;
        }
        probe[i] = pf.mode[i];
    }
    (lo, hi, admitted_last)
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
        // Exact rejection draws sized for the tail-quantile estimands of every coordinate
        // (simultaneous Bahadur–Kiefer law), not just for posterior means.
        n_rejection_samples: contract.n_req_quantile(graph.dim()),
        max_rejection_proposals: contract.budget_evals / 4,
        claim_scope: match contract.certified_scope {
            CertifiedScope::FullSpace => ClaimScope::FullSpace,
            CertifiedScope::BoxConditional => ClaimScope::BoxConditional,
        },
        seed: contract.seed,
    }
}

/// `T1` admission: the certified box, or why the certified core cannot serve the request.
fn t1_admission(
    plan: &CompiledModelPlan,
    contract: &UserContract,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let g = Arc::new(plan.reduced().clone());
    if g.n_discrete() > 0 || g.has_opaque() || g.dim() == 0 {
        return Err("certified core needs a non-empty white-box continuous graph".into());
    }
    if has_dirac_atoms(&g) {
        return Err("certified core does not support DiracAtom point-mass measures".into());
    }
    let t = GraphTarget::new(Arc::clone(&g));
    let pf = laplace(&t, contract).ok_or("Pathfinder found no Laplace box")?;
    let enc_target = IrEnclosureTarget::new(Arc::clone(&g));
    let cfg = certified_config(contract, &g);
    let (lo, hi, already_admitted) = laplace_box(&t, &enc_target, &pf, contract, &cfg);
    if already_admitted {
        return Ok((lo, hi));
    }
    if contract.certified_scope == CertifiedScope::FullSpace
        && !enc_target
            .exterior_tail_upper_bound(&lo, &hi)
            .is_some_and(|u| u.is_finite() && u >= 0.0)
    {
        return Err(
            "full-space T1 needs a verified exterior tail ceiling for the Pathfinder \
                    box and none is available (request CertifiedScope::BoxConditional for \
                    box-conditional claims)"
                .into(),
        );
    }
    let enc = enc_target
        .residual_enclosure(&lo, &hi)
        .ok_or("no finite IR interval enclosure on the Laplace box")?;
    let adm = assess_cost_admission(&lo, &hi, &enc, &cfg);
    if adm.admitted {
        Ok((lo, hi))
    } else {
        Err("IR enclosure not admitted by the certified cost law".into())
    }
}

/// Choose the engine and retain any computed `T1` admission outcome so `infer` does not
/// execute `t1_admission` a second time.
fn dispatch_with_t1(
    input: &ModelInput,
    hw: &HardwareProfile,
    contract: &UserContract,
) -> (RouteDecision, Option<Result<(Vec<f64>, Vec<f64>), String>>) {
    let _ = hw;
    let mut t1_cache = None;
    let (route, reason) = match input {
        ModelInput::Simulator(_) => (Route::Sbi, "likelihood-free simulator".to_string()),
        ModelInput::Spdmp(_) => (Route::AutoHorizonSpdmp, "spike-and-slab input".to_string()),
        ModelInput::Opaque(_) => (Route::Tce, "opaque target: ensemble engine".to_string()),
        ModelInput::Plan(plan) => {
            let g = plan.reduced();
            let t1_ok = if contract.target_tier == RequestedTier::T1 {
                let res = t1_admission(plan, contract);
                let ok = res.is_ok();
                t1_cache = Some(res);
                ok
            } else {
                false
            };
            if t1_ok {
                (
                    Route::CertifiedCore,
                    "T1 requested and IR enclosure admitted by the cost law".to_string(),
                )
            } else if g.n_discrete() > 0 {
                (
                    Route::Tce,
                    format!(
                        "{} residual discrete coordinates: CDO-Kinetic mixed kernel",
                        g.n_discrete()
                    ),
                )
            } else if has_dirac_atoms(g) {
                (Route::AutoHorizonSpdmp, "DiracAtom blocks".to_string())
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
    (RouteDecision { route, reason }, t1_cache)
}

/// Choose the engine.
pub fn dispatch(
    input: &ModelInput,
    hw: &HardwareProfile,
    contract: &UserContract,
) -> RouteDecision {
    dispatch_with_t1(input, hw, contract).0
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

/// Exact back-sampling of the eliminated blocks for every draw `(theta_i, disc_i)` of the
/// reduced graph (`disc` aligned with `draws`; empty iff the reduced graph is continuous).
/// Restored discrete values are kept; any restoration failure is an error, never a dropped
/// row (which would misalign `full_draws` with `draws`).
///
/// Each draw uses its own counter-based Philox substream keyed by draw index `i`, so
/// parallel evaluation via [`crate::par::par_map`] is bit-exact with serial evaluation.
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] if residual discrete draws are misaligned, or any
/// IR restoration error from [`numenomics_ir::planner::BackSampler::sample`].
pub fn back_sample(
    plan: &CompiledModelPlan,
    res: &mut VNextResult,
    seed: u64,
) -> Result<(), VNextError> {
    let n_disc = plan.reduced().n_discrete();
    if n_disc > 0 && res.discrete_draws.len() != res.draws.len() {
        return Err(VNextError::InvalidInput(format!(
            "back-sampling needs the {n_disc} residual discrete coordinates of every draw"
        )));
    }
    let bs = plan.back_sampler();
    let draws = &res.draws;
    let discrete_draws = &res.discrete_draws;
    let rows = crate::par::par_map(draws.len(), |i| {
        let mut rng = sampling::stream(
            seed,
            PhaseDomain::Production,
            i as u64,
            StreamTag::BackSample,
            0,
        );
        let disc = discrete_draws.get(i).map_or(&[][..], Vec::as_slice);
        bs.sample(&draws[i], disc, &mut rng)
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    let (full, full_disc): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    res.full_draws = full;
    res.full_discrete_draws = if plan.graphs.first().is_some_and(|g| g.n_discrete() > 0) {
        full_disc
    } else {
        Vec::new()
    };
    Ok(())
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
            (
                ClaimKind::TvBound(TvSubject::ReturnedDraws),
                EvidenceTier::T1,
            ),
        ],
        RequestedTier::T2 => vec![(ClaimKind::PosteriorDraws, EvidenceTier::T2)],
    }
}

fn finish(
    mut res: VNextResult,
    contract: &UserContract,
    mut unresolved: Vec<UnresolvedClaim>,
) -> InferenceOutcome {
    // A box-conditional claim answers a request only after the explicit opt-in.
    let domain_ok = |d: ClaimDomain| {
        d == ClaimDomain::FullSpace || contract.certified_scope == CertifiedScope::BoxConditional
    };
    for (kind, tier) in required(contract.target_tier) {
        let ok = res
            .claims
            .iter()
            .any(|c| c.kind == kind && c.tier <= tier && domain_ok(c.domain));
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
        discrete_draws: Vec::new(),
        full_draws: Vec::new(),
        full_discrete_draws: Vec::new(),
        mean,
        sd,
        claims: Vec::new(),
        diagnostics: RunDiagnostics::default(),
    }
}

fn unresolved(
    kind: ClaimKind,
    requested: EvidenceTier,
    reason: impl Into<String>,
) -> UnresolvedClaim {
    UnresolvedClaim {
        kind,
        requested,
        reason: reason.into(),
    }
}

// ------------------------------------------------------------------ engines

fn run_tce_route(
    target: &dyn Target,
    reason: &str,
    hw: &HardwareProfile,
    contract: &UserContract,
) -> Result<(VNextResult, Vec<UnresolvedClaim>), VNextError> {
    let mut cfg = TceConfig::new(contract.clone(), hw.clone());
    // An exactly normalized target publishes its unbiased `T0` evidence at every tier, so
    // its ensemble path is kept; the unimodal `T2` fast path serves the other targets.
    cfg.require_evidence |= target.normalization() == NormalizationProvenance::Exact;
    let out = run_tce(target, &cfg)?;
    let result = tce_result(&out, target, reason, contract);
    #[cfg(feature = "benchmark")]
    crate::tce::experiment::capture(out);
    Ok(result)
}

/// Claims a TCE run establishes (and the requested ones it leaves unresolved).
fn tce_result(
    out: &crate::tce::TceOutput,
    target: &dyn Target,
    reason: &str,
    contract: &UserContract,
) -> (VNextResult, Vec<UnresolvedClaim>) {
    let mut res = base_result(Route::Tce, reason, target.param_names(), out.draws.clone());
    res.mean.clone_from(&out.mean);
    res.sd = out.var.iter().map(|v| v.max(0.0).sqrt()).collect();
    res.diagnostics.n_evals = out.n_evals;
    let mut un = Vec::new();
    let z = contract.z_alpha();
    if target.normalization() == NormalizationProvenance::Exact && out.log_z.is_finite() {
        if out.evidence_complete {
            res.claims.push(ClaimResult::new(
                ClaimKind::Evidence,
                EvidenceTier::T0,
                out.log_z,
                Some((out.log_z - z * out.log_z_se, out.log_z + z * out.log_z_se)),
                match &out.production_is {
                    Some(_) => "fresh production Depth-1 IS batch (unbiased Z)".to_string(),
                    None => format!(
                        "frozen-ladder SMC, {} islands at beta = 1 (unbiased Z)",
                        out.smc_runs.len()
                    ),
                },
            ));
        } else {
            let short = out.smc_runs.iter().filter(|r| !r.reached_beta_one).count();
            un.push(unresolved(
                ClaimKind::Evidence,
                EvidenceTier::T0,
                format!(
                    "{short} of {} production islands stopped below beta = 1 (their estimates \
                     normalize intermediate tempered laws, not the posterior)",
                    out.smc_runs.len()
                ),
            ));
        }
    }
    if let Some(g) = &out.gls {
        res.claims.push(ClaimResult::new(
            ClaimKind::Holonomy,
            EvidenceTier::T2,
            g.holonomy_chi2,
            None,
            format!("dof {}, p = {:.4}", g.dof, g.p_value),
        ));
    }
    if let Some(s) = &out.stationary {
        res.diagnostics.rhat = Some(s.convergence.nested_rhat.max(s.convergence.split_rhat));
        res.diagnostics.ess = Some(out.polish.map_or(s.convergence.ess_bulk, |p| p.ess));
        res.diagnostics.divergences = s.n_divergent;
        let verified = out.readout == Readout::Stationary
            && (out.stationary_consistent == Some(true) || !out.ensemble_certified);
        if s.converged && verified {
            let (claim_ess, detail) = if let Some(pol) = out.polish {
                (
                    pol.ess,
                    format!(
                        "{:?} kernel (nested R-hat {:.4}) + stratified IS polish ({} comps, \
                         k_hat {:.3}, {} draws)",
                        s.kernel,
                        s.convergence.nested_rhat,
                        pol.n_components,
                        pol.k_hat.unwrap_or(f64::NAN),
                        pol.n_draws,
                    ),
                )
            } else {
                (
                    s.convergence.ess_bulk,
                    format!(
                        "{:?} kernel, nested R-hat {:.4}, moments match the {} ensemble",
                        s.kernel,
                        s.convergence.nested_rhat,
                        if out.fast_path {
                            if out.pilot_k_hat.is_some_and(|k| k < 0.7) {
                                "single-basin pilot IS"
                            } else {
                                "single-basin Pathfinder (zero-divergence pooled chains)"
                            }
                        } else if out.production_is.is_some() {
                            "IS"
                        } else {
                            "SMC"
                        }
                    ),
                )
            };
            res.claims.push(ClaimResult::new(
                ClaimKind::PosteriorDraws,
                EvidenceTier::T2,
                claim_ess,
                None,
                detail,
            ));
        } else if s.converged {
            un.push(unresolved(
                ClaimKind::PosteriorDraws,
                EvidenceTier::T2,
                if out.stationary_consistent == Some(false) && out.readout != Readout::Stationary {
                    format!(
                        "stationary chains did not reproduce the ensemble's moments (they did \
                         not cross between basins); returning the {:?} ensemble draws",
                        out.readout
                    )
                } else {
                    "no valid ensemble to verify the stationary chains' mode masses".to_string()
                },
            ));
        } else {
            un.push(unresolved(
                ClaimKind::PosteriorDraws,
                EvidenceTier::T2,
                if s.trapped {
                    "stationary chains mixed within themselves but stayed in separated modes \
                     (across-chain R-hat plateaued); returning the ensemble draws"
                } else {
                    "stationary diagnostics not met within the evaluation budget"
                },
            ));
        }
    }
    if let Some(pol) = out.polish {
        res.diagnostics.ess = Some(pol.ess);
        let already_claimed = res
            .claims
            .iter()
            .any(|c| c.kind == ClaimKind::PosteriorDraws);
        if !already_claimed {
            res.claims.push(ClaimResult::new(
                ClaimKind::PosteriorDraws,
                EvidenceTier::T2,
                pol.ess,
                None,
                format!(
                    "{:?} readout + stratified IS polish ({} comps, k_hat {:.3}, {} draws)",
                    out.readout,
                    pol.n_components,
                    pol.k_hat.unwrap_or(f64::NAN),
                    pol.n_draws,
                ),
            ));
        }
    }
    if let Some(c) = &out.coupled {
        res.diagnostics.mean_lagged_meeting_count_at_zero = c.mean_lagged_meeting_count(0);
        if c.unbiased_complete
            && c.n_censored == 0
            && !c.states.is_empty()
            && c.mean.iter().all(|v| v.is_finite())
        {
            res.claims.push(ClaimResult::new(
                ClaimKind::UnbiasedExpectation,
                EvidenceTier::T0,
                c.mean.first().copied().unwrap_or(f64::NAN),
                c.mean_se
                    .first()
                    .map(|s| (c.mean[0] - z * s, c.mean[0] + z * s)),
                format!(
                    "L-lag coupled HMC, L = {}, {} pairs (0 censored)",
                    c.lag,
                    c.meeting_times.len()
                ),
            ));
        } else {
            let reason = if c.states.is_empty() {
                "0 coupled pairs executed".to_string()
            } else {
                format!(
                    "{} of {} coupled pairs censored (conditioned done-only estimate withheld)",
                    c.n_censored,
                    c.states.len()
                )
            };
            un.push(unresolved(
                ClaimKind::UnbiasedExpectation,
                EvidenceTier::T0,
                reason,
            ));
        }
    }
    if !out.completed && un.is_empty() {
        un.push(unresolved(
            ClaimKind::PosteriorDraws,
            EvidenceTier::from(contract.target_tier),
            format!("evaluation budget exhausted ({} evaluations)", out.n_evals),
        ));
    }
    (res, un)
}

struct ConstOnlySlots;

impl SlotSource<f64> for ConstOnlySlots {
    fn slot(&self, _s: usize) -> f64 {
        f64::NAN
    }
    fn disc(&self, _s: usize) -> i64 {
        0
    }
}

/// Evaluate a parameter-independent tape subgraph rooted at `node` via `numenomics-ir`'s
/// own [`LocalTape::eval`] (`S27`), returning literal constants in `O(1)` with zero allocation
/// and cloning only the `|R|` reachable nodes for compound expressions (`S33`, `S36`).
fn tape_const_value(tape: &LocalTape, node: u32) -> Option<f64> {
    let root_idx = node as usize;
    let root_node = *tape.nodes.get(root_idx)?;
    if let TNode::Const(c) = root_node {
        return Some(c);
    }
    let mut visited = std::collections::HashSet::new();
    let mut stack = vec![root_idx];
    while let Some(idx) = stack.pop() {
        if !visited.insert(idx) {
            continue;
        }
        match *tape.nodes.get(idx)? {
            TNode::Const(_) => {}
            TNode::Slot(_) | TNode::Hole => return None,
            TNode::Un(_, a) => {
                let ai = a as usize;
                if ai >= idx {
                    return None;
                }
                if !visited.contains(&ai) {
                    stack.push(ai);
                }
            }
            TNode::Bin(_, a, b) => {
                let (ai, bi) = (a as usize, b as usize);
                if ai >= idx || bi >= idx {
                    return None;
                }
                if !visited.contains(&ai) {
                    stack.push(ai);
                }
                if !visited.contains(&bi) {
                    stack.push(bi);
                }
            }
        }
    }
    let mut ordered: Vec<usize> = visited.into_iter().collect();
    ordered.sort_unstable();
    let mut sub = LocalTape::new();
    let mut remap = std::collections::HashMap::with_capacity(ordered.len());
    for idx in ordered {
        let new_id = match tape.nodes[idx] {
            TNode::Const(c) => sub.push_const(c),
            TNode::Un(op, a) => sub.push_un(op, remap[&(a as usize)]),
            TNode::Bin(op, a, b) => sub.push_bin(op, remap[&(a as usize)], remap[&(b as usize)]),
            TNode::Slot(_) | TNode::Hole => return None,
        };
        remap.insert(idx, new_id);
    }
    let vals = sub.eval::<f64>(&ConstOnlySlots, None).ok()?;
    vals.get(remap[&root_idx] as usize).copied()
}

/// Returns `true` iff `level` of discrete coordinate `disc_idx` is proven to have
/// identically zero support everywhere in the joint space (constant `-inf` slice in a
/// `FiniteDiscreteTable` factor or outside its domain).
fn is_structurally_impossible_level(g: &FactorGraph, disc_idx: usize, level: i64) -> bool {
    let Some(con_slot) = g.blocks().iter().find_map(|b| {
        let o = b.disc_offset?;
        (disc_idx >= o && disc_idx < o + b.con_dim).then_some(b.con_offset + (disc_idx - o))
    }) else {
        return false;
    };
    for f in g.factors() {
        let FactorKind::FiniteDiscreteTable(table) = &f.kind else {
            continue;
        };
        let Some(axis) = table.vars.iter().position(|&s| s == con_slot) else {
            continue;
        };
        let lo = table.los[axis];
        let card = table.cards[axis];
        if level < lo || level >= lo + card as i64 {
            return true;
        }
        let target_idx = (level - lo) as usize;
        let stride: usize = table.cards[axis + 1..].iter().product();
        let block = stride * card;
        let mut any_entry = false;
        let mut all_neg_inf = true;
        for (idx, &arg) in f.args.iter().enumerate() {
            if (idx % block) / stride == target_idx {
                any_entry = true;
                let is_neg_inf = tape_const_value(&f.tape, arg)
                    .is_some_and(|v| v.is_infinite() && v.is_sign_negative());
                if !is_neg_inf {
                    all_neg_inf = false;
                    break;
                }
            }
        }
        if any_entry && all_neg_inf {
            return true;
        }
    }
    false
}

/// Search for a finite joint starting state `(x0, k0)` within the remaining evaluation
/// budget (`S13`, `S22`). Returns `Ok(Some((x, k)))` on success, `Ok(None)` if the budget
/// ran out before finishing the search, or `Err(NoFinitePoint)` if the joint support was
/// exhausted with no finite point.
fn find_finite_mixed_start(
    t: &GraphTarget,
    g: &FactorGraph,
    kinds: &[DiscreteKind],
    contract: &UserContract,
    counter: &EvalCounter,
) -> Result<Option<(Vec<f64>, Vec<i64>)>, VNextError> {
    let budget = contract.budget_evals as u64;
    let counted = Counted::new(t, counter);
    let supports: Vec<Vec<i64>> = kinds
        .iter()
        .enumerate()
        .map(|(j, kind)| {
            let vals: Vec<i64> = kind
                .values()
                .into_iter()
                .filter(|&v| !is_structurally_impossible_level(g, j, v))
                .collect();
            if vals.is_empty() { kind.values() } else { vals }
        })
        .collect();
    let d = g.dim();
    let x_zero = vec![0.0; d];

    let mut found: Option<(Vec<f64>, Vec<i64>)> = None;
    let mut exhausted_space = false;

    // Walk distinct discrete assignments via an O(m)-memory mixed-radix odometer within
    // remaining budget (`S13`): never drops into small-cap random probing when exhaustive
    // distinct search fits the budget, and never reports `NoFinitePoint` unless the entire
    // discrete space of a pure-discrete (`d == 0`) model was actually checked.
    if !supports.is_empty() && supports.iter().all(|s| !s.is_empty()) {
        let odo_limit = if d == 0 { budget } else { (budget / 2).max(1) };
        let mut idx = vec![0usize; supports.len()];
        let mut k = vec![0i64; supports.len()];
        loop {
            if counter.total() >= odo_limit {
                break;
            }
            for (j, &i) in idx.iter().enumerate() {
                k[j] = supports[j][i];
            }
            if counted.log_density_mixed(&x_zero, &k).is_finite() {
                found = Some((x_zero.clone(), k));
                break;
            }
            let mut carry = true;
            for j in (0..supports.len()).rev() {
                if carry {
                    idx[j] += 1;
                    if idx[j] < supports[j].len() {
                        carry = false;
                    } else {
                        idx[j] = 0;
                    }
                }
            }
            if carry {
                exhausted_space = d == 0;
                break;
            }
        }
    }

    // If continuous coordinates exist and x = 0 was outside support, probe jittered x values
    // within remaining budget.
    if found.is_none() && d > 0 {
        let mut rng =
            sampling::stream(contract.seed, PhaseDomain::Pilot, 1, StreamTag::Fit, 0x4D49);
        let mut step = 0usize;
        while counter.total() < budget {
            let scale = 0.5_f64.powi(((step / 64) % 8) as i32 - 2);
            let x_try: Vec<f64> = (0..d).map(|_| scale * rng.normal_f64()).collect();
            let k_try: Vec<i64> = supports
                .iter()
                .map(|s| {
                    let i = ((rng.uniform_f64() * s.len() as f64) as usize).min(s.len() - 1);
                    s[i]
                })
                .collect();
            if counted.log_density_mixed(&x_try, &k_try).is_finite() {
                found = Some((x_try, k_try));
                break;
            }
            step += 1;
        }
    }

    let Some((mut x0, k0)) = found else {
        if exhausted_space {
            return Err(VNextError::NoFinitePoint("CDO initial state".into()));
        }
        return Ok(None);
    };

    // Refine continuous starting point via conditioned Pathfinder strictly bounded by the
    // actual remaining budget (`S22`), reserving 1 evaluation for the post-fit finite check.
    let pf_avail = budget.saturating_sub(counter.total()).saturating_sub(1) as usize;
    let pf_budget = pf_avail.min((contract.budget_evals / 20).max(1));
    if d > 0 && pf_budget >= d + 2 {
        let cond = Conditioned::new(&counted, k0.clone());
        let pf_cfg = PathfinderConfig {
            max_evals: pf_budget,
            seed: contract.seed,
            alpha: contract.alpha,
        };
        if let Ok(pf) = pathfinder(&cond, Some(&x0), &pf_cfg)
            && counter.total() < budget
            && counted.log_density_mixed(&pf.mode, &k0).is_finite()
        {
            x0 = pf.mode;
        }
    }

    Ok(Some((x0, k0)))
}

/// Residual discrete coordinates: CDO-Kinetic samples `(x, k)` jointly (the discrete state
/// is never held at a fixed value), and the sampled `k` feed exact back-sampling.
#[allow(clippy::too_many_lines)]
fn run_mixed_route(
    plan: &CompiledModelPlan,
    reason: &str,
    hw: &HardwareProfile,
    contract: &UserContract,
) -> Result<(VNextResult, Vec<UnresolvedClaim>), VNextError> {
    let g = Arc::new(plan.reduced().clone());
    if has_dirac_atoms(&g) {
        return Err(VNextError::Unsupported(
            "DiracAtom blocks together with residual discrete coordinates".into(),
        ));
    }
    let t = GraphTarget::new(Arc::clone(&g));
    let kinds = t.discrete();
    let counter = EvalCounter::new();
    let budget = contract.budget_evals as u64;

    let Some((x0, k0)) = find_finite_mixed_start(&t, &g, &kinds, contract, &counter)? else {
        let mut res = base_result(Route::Tce, reason, g.coord_names(), Vec::new());
        res.diagnostics.n_evals = counter.total();
        let un = vec![unresolved(
            ClaimKind::PosteriorDraws,
            EvidenceTier::T2,
            format!(
                "evaluation budget exhausted during initialization ({} evaluations)",
                counter.total()
            ),
        )];
        return Ok((res, un));
    };

    let n_req = contract.n_req();
    let chains = hw
        .free_width(contract.memory_bytes)
        .map_or(4, |(w, _)| w)
        .clamp(4, 64);
    let n_warmup = optimal_warmup_length(g.dim() + kinds.len(), n_req).max(100);
    let remaining = budget.saturating_sub(counter.total());
    let (out, (cdo_evals, budget_exhausted)) = run_cdo_kinetic_budgeted(
        &t,
        &x0,
        &k0,
        &CdoConfig {
            chains,
            n_warmup,
            n_draws: (4 * n_req).div_ceil(chains).max(n_warmup),
            seed: contract.seed,
        },
        Some(remaining),
    )?;
    let total_evals = counter.total() + cdo_evals;

    // Diagnostics over every continuous coordinate, every ordinal value, and every
    // structurally feasible categorical indicator (`S27`: proven zero-support levels are
    // excluded, while unvisited feasible levels keep their zero-ESS indicator and stay
    // unresolved).
    let mut traces: Vec<Vec<Vec<f64>>> = (0..g.dim())
        .map(|j| {
            out.x
                .iter()
                .map(|c| c.iter().map(|x| x[j]).collect())
                .collect()
        })
        .collect();
    let mut deterministic_discrete_ok = true;
    for (j, kind) in kinds.iter().enumerate() {
        match *kind {
            DiscreteKind::Ordinal { .. } => {
                traces.push(
                    out.k
                        .iter()
                        .map(|c| c.iter().map(|z| z[j] as f64).collect())
                        .collect(),
                );
            }
            DiscreteKind::Categorical { k } => {
                let feasible: Vec<i64> = (0..k as i64)
                    .filter(|&v| !is_structurally_impossible_level(&g, j, v))
                    .collect();
                if feasible.len() <= 1 {
                    if let Some(&only) = feasible.first() {
                        deterministic_discrete_ok &= out.k.iter().flatten().all(|z| z[j] == only);
                    }
                } else {
                    for v in feasible {
                        traces.push(
                            out.k
                                .iter()
                                .map(|c| c.iter().map(|z| f64::from(u8::from(z[j] == v))).collect())
                                .collect(),
                        );
                    }
                }
            }
        }
    }
    let has_draws = out.k.iter().all(|c| !c.is_empty());
    let (rhat, ess) = if !has_draws {
        (f64::NAN, 0.0)
    } else if traces.is_empty() {
        let total_draws: usize = out.k.iter().map(Vec::len).sum();
        if deterministic_discrete_ok {
            (1.0, total_draws as f64)
        } else {
            (f64::INFINITY, 0.0)
        }
    } else {
        let rhat = traces
            .iter()
            .map(|tr| split_rhat(tr))
            .filter(|r| r.is_finite())
            .fold(1.0_f64, f64::max);
        let ess = traces
            .iter()
            .map(|tr| bulk_ess(tr))
            .filter(|e| e.is_finite())
            .fold(f64::INFINITY, f64::min);
        (rhat, ess)
    };
    let draws: Vec<Vec<f64>> = out.x.iter().flatten().cloned().collect();
    let mut res = base_result(Route::Tce, reason, g.coord_names(), draws);
    res.discrete_draws = out.k.iter().flatten().cloned().collect();
    if has_draws {
        back_sample(plan, &mut res, contract.seed)?;
    }
    res.diagnostics.n_evals = total_evals;
    res.diagnostics.rhat = rhat.is_finite().then_some(rhat);
    res.diagnostics.ess = Some(ess);
    let mut un = Vec::new();
    if !budget_exhausted
        && total_evals <= budget
        && has_draws
        && deterministic_discrete_ok
        && rhat <= target_rhat(n_req)
        && ess >= n_req as f64
    {
        res.claims.push(ClaimResult::new(
            ClaimKind::PosteriorDraws,
            EvidenceTier::T2,
            ess,
            None,
            format!("CDO-Kinetic mixed kernel, split R-hat {rhat:.4}"),
        ));
    } else if budget_exhausted || total_evals > budget {
        un.push(unresolved(
            ClaimKind::PosteriorDraws,
            EvidenceTier::T2,
            format!("evaluation budget exhausted ({total_evals} evaluations)"),
        ));
    } else {
        un.push(unresolved(
            ClaimKind::PosteriorDraws,
            EvidenceTier::T2,
            format!("CDO-Kinetic R-hat {rhat:.4} / ESS {ess:.1} below target"),
        ));
    }
    Ok((res, un))
}

fn run_certified_route(
    plan: &CompiledModelPlan,
    reason: &str,
    contract: &UserContract,
    lo: &[f64],
    hi: &[f64],
) -> Result<Option<VNextResult>, VNextError> {
    let g = Arc::new(plan.reduced().clone());
    let t = IrEnclosureTarget::new(Arc::clone(&g));
    let cfg = certified_config(contract, &g);
    let CertifiedCoreOutcome::Certified(ok) = run_certified_core(&t, lo, hi, &cfg) else {
        return Ok(None);
    };
    let (domain, u_ext) = match ok.scope {
        DomainScope::FullSpace {
            exterior_tail_ceiling,
        } => (ClaimDomain::FullSpace, Some(exterior_tail_ceiling)),
        DomainScope::BoxConditional => (ClaimDomain::BoxConditional, None),
    };
    let d = g.dim();
    let draws: Vec<Vec<f64>> = ok
        .rejection_samples
        .chunks(d)
        .map(<[f64]>::to_vec)
        .collect();
    let mut res = base_result(Route::CertifiedCore, reason, g.coord_names(), draws);
    back_sample(plan, &mut res, contract.seed)?;
    res.claims.push(
        ClaimResult::new(
            ClaimKind::EvidenceBounds,
            EvidenceTier::T1,
            ok.z_hi.ln(),
            Some((ok.z_lo.ln(), ok.z_hi.ln())),
            format!("{:?}", ok.scope),
        )
        .on(domain),
    );
    res.claims.push(
        ClaimResult::new(
            ClaimKind::TvBound(TvSubject::NormalizedMinorant),
            EvidenceTier::T1,
            ok.tv_cert.tv_bound,
            None,
            "all-events certificate d_TV(p_D, g / M) <= U / (M + U) of the normalized lower \
             envelope g / M (not a bound on the returned draws)",
        )
        .on(domain),
    );
    let z = contract.z_alpha();
    let zs = &ok.stratified;
    // Exact Pythagorean split of the per-draw variance: the empirical sd (kept `within`
    // leg) must sit below the a-priori bound, and the removed `between` leg is the
    // falsifiable stratification gain over plain importance sampling.
    let vs = zs.variance_split;
    // Theorem-B stratifies the box cells only: it estimates Z_Omega whatever the scope.
    res.claims.push(
        ClaimResult::new(
            ClaimKind::Evidence,
            EvidenceTier::T0,
            zs.z_hat.ln(),
            Some((
                (zs.z_hat - z * zs.sd_upper_bound)
                    .max(f64::MIN_POSITIVE)
                    .ln(),
                (zs.z_hat + z * zs.sd_upper_bound).ln(),
            )),
            format!(
                "Theorem-B stratified estimate of Z_Omega: sd <= {:e} (empirical sd {:e}); \
                 per-draw Var = within {:e} + between {:e}, stratification variance \
                 reduction {:.6}",
                zs.sd_upper_bound,
                zs.empirical_sd(),
                vs.within,
                vs.between,
                vs.stratification_reduction(),
            ),
        )
        .on(ClaimDomain::BoxConditional),
    );
    if !res.draws.is_empty() {
        res.claims.push(
            ClaimResult::new(
                ClaimKind::PosteriorDraws,
                EvidenceTier::T1,
                res.draws.len() as f64,
                None,
                "exact i.i.d. rejection draws from p( . | theta in Omega)",
            )
            .on(domain),
        );
        // The draws are exact for p(. | Omega); against the full posterior they miss the
        // exterior mass p(R^d \ Omega) = E / (I + E) <= u_ext / (M + u_ext).
        let (tv, detail) = match u_ext {
            None => (
                0.0,
                "rejection draws are exact for p( . | theta in Omega)".to_string(),
            ),
            Some(u) => (
                u / (ok.tv_cert.m_lower + u),
                format!(
                    "exterior mass of the exact box draws <= u_ext / (M + u_ext), u_ext = {u:e}"
                ),
            ),
        };
        res.claims.push(
            ClaimResult::new(
                ClaimKind::TvBound(TvSubject::ReturnedDraws),
                EvidenceTier::T1,
                tv,
                None,
                detail,
            )
            .on(domain),
        );
    }
    Ok(Some(res))
}

/// SplitMix64 finalizer (distinct sticky-BPS seeds per AutoHorizon segment).
const fn mix_seed(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One AutoHorizon pass of sticky BPS.
struct SpdmpPass {
    /// Skeleton draws (segment end points after burn-in).
    draws: Vec<Vec<f64>>,
    /// Time-averaged `E[x]` and `E[x^2]` after burn-in.
    mean: Vec<f64>,
    second: Vec<f64>,
    /// Events used (reflections + refreshments + sticks + unsticks).
    events: u64,
    /// The event cap ended the pass before its horizon.
    exhausted: bool,
}

/// `segments` chained sticky-BPS runs of length `horizon / segments`, each restarted at the
/// previous end point with fresh velocities for the free coordinates. That restart is a full
/// velocity refreshment (it leaves `pi x N(0, I)` invariant), and a stuck coordinate
/// restarts stuck with a fresh memoryless unstick clock, so the end points form a
/// `pi`-invariant skeleton chain: they are the returned draws. The first fifth of the
/// segments is burn-in.
fn spdmp_pass(
    t: &IrStickyTarget,
    horizon: f64,
    segments: usize,
    max_events: u64,
    seed: u64,
) -> SpdmpPass {
    let d = t.dim();
    let seg_t = horizon / segments as f64;
    let burn = segments.div_ceil(5);
    let mut x = vec![0.1; d];
    let (mut s1, mut s2, mut w) = (vec![0.0; d], vec![0.0; d], 0.0);
    let mut draws = Vec::with_capacity(segments - burn.min(segments));
    let mut events = 0u64;
    let mut exhausted = false;
    for s in 0..segments {
        let out = run_sticky_bps(
            t,
            &StickyBpsConfig {
                total_time: seg_t,
                burnin_time: 0.0,
                refresh_rate: 1.0,
                max_events: max_events.saturating_sub(events),
                seed: mix_seed(seed ^ (s as u64).rotate_left(32)),
                init_x: Some(x),
            },
        );
        events += out.n_events;
        if out.budget_exhausted {
            exhausted = true;
            break;
        }
        if s >= burn {
            for j in 0..d {
                s1[j] += seg_t * out.posterior_means[j];
                s2[j] += seg_t * out.posterior_second_moments[j];
            }
            w += seg_t;
            draws.push(out.final_x.clone());
        }
        x = out.final_x;
    }
    let w = if w > 0.0 { w } else { f64::NAN };
    SpdmpPass {
        draws,
        mean: s1.iter().map(|v| v / w).collect(),
        second: s2.iter().map(|v| v / w).collect(),
        events,
        exhausted,
    }
}

fn run_spdmp_route(
    graph: &Arc<FactorGraph>,
    reason: &str,
    contract: &UserContract,
) -> (VNextResult, Vec<UnresolvedClaim>) {
    let t = IrStickyTarget::new(Arc::clone(graph));
    let d = graph.dim();
    let n_req = contract.n_req();
    let budget = contract.budget_evals as u64;
    // AutoHorizon: double the horizon until the posterior means of two successive horizons
    // agree within epsilon posterior sds (or the event budget is spent).
    let mut horizon = n_req as f64;
    let mut spent = 0u64;
    let mut prev: Option<SpdmpPass> = None;
    let mut pass_idx = 0u64;
    loop {
        let out = spdmp_pass(
            &t,
            horizon,
            n_req,
            budget.saturating_sub(spent),
            mix_seed(contract.seed ^ pass_idx),
        );
        spent += out.events;
        let sd: Vec<f64> = (0..d)
            .map(|j| (out.second[j] - out.mean[j].powi(2)).max(0.0).sqrt())
            .collect();
        let agree = !out.exhausted
            && prev.as_ref().is_some_and(|p| {
                (0..d).all(|j| {
                    (p.mean[j] - out.mean[j]).abs()
                        <= contract.epsilon * sd[j].max(f64::MIN_POSITIVE)
                })
            });
        if agree || out.exhausted || spent >= budget / 2 {
            let mut res = base_result(
                Route::AutoHorizonSpdmp,
                reason,
                graph.coord_names(),
                out.draws,
            );
            res.mean = out.mean;
            res.sd = sd;
            res.diagnostics.n_evals = spent;
            let mut un = Vec::new();
            // A draws claim needs draws, a pass that reached its horizon, and agreement.
            if agree && !res.draws.is_empty() {
                res.claims.push(ClaimResult::new(
                    ClaimKind::PosteriorDraws,
                    EvidenceTier::T2,
                    horizon,
                    None,
                    format!("sticky BPS, horizon {horizon} (successive-horizon agreement)"),
                ));
            } else {
                un.push(unresolved(
                    ClaimKind::PosteriorDraws,
                    EvidenceTier::T2,
                    if out.exhausted {
                        format!("sticky BPS event budget exhausted at horizon {horizon}")
                    } else if res.draws.is_empty() {
                        "sticky BPS produced no post-burn-in draws".to_string()
                    } else {
                        format!("successive horizons disagree at horizon {horizon}")
                    },
                ));
            }
            return (res, un);
        }
        prev = Some(out);
        horizon *= 2.0;
        pass_idx += 1;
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
    struct SharedCountTarget<'a, T: Target> {
        inner: &'a T,
        evals: core::sync::atomic::AtomicU64,
    }
    impl<T: Target> SharedCountTarget<'_, T> {
        fn count(&self) -> u64 {
            self.evals.load(core::sync::atomic::Ordering::Relaxed)
        }
    }
    impl<T: Target> Target for SharedCountTarget<'_, T> {
        fn dim(&self) -> usize {
            self.inner.dim()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.evals
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            self.inner.log_density(x)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.evals
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            self.inner.log_density_grad(x, grad)
        }
    }
    let counted = SharedCountTarget {
        inner: &t,
        evals: core::sync::atomic::AtomicU64::new(0),
    };
    let n_req = contract.n_req();
    let chains = hw
        .free_width(contract.memory_bytes)
        .map_or(4, |(w, _)| w)
        .clamp(4, 64);
    // Overdispersed starts and pre-trained global diagonal metric (or full dense metric
    // for already non-centered StdNormal latent fields under Sampler B) from Pathfinder.
    let (inits, init_global_var, _init_full_metric): (
        Vec<Vec<f64>>,
        Option<Vec<f64>>,
        Option<Metric>,
    ) = match laplace(&counted, contract) {
        Some(pf) => {
            let full_dim = g.dim();
            let gvar: Vec<f64> = s
                .globals
                .iter()
                .map(|&coord| {
                    let row = &pf.q.chol[coord * full_dim..(coord + 1) * full_dim];
                    row.iter().map(|v| v * v).sum::<f64>()
                })
                .collect();
            let full_metric =
                if sampler == IltSampler::B && s.blocks.iter().all(is_std_normal_block) {
                    Some(Metric::Dense(pf.q.chol.clone()))
                } else {
                    None
                };
            let starts = (0..chains)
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
                .collect();
            (starts, Some(gvar), full_metric)
        }
        None => (vec![vec![0.0; g.dim()]], None, None),
    };
    if sampler == IltSampler::B && s.blocks.iter().all(is_std_normal_block) {
        let init_evals = counted.count();
        let rem_evals = (contract.budget_evals as u64).saturating_sub(init_evals);
        let n_warm = optimal_warmup_length(g.dim(), n_req).max(50);
        let batch_draws = n_req.div_ceil(chains).max(50);
        let scfg = StationaryConfig {
            kernel: StationaryKernel::PooledNuts,
            use_mams: false,
            chains,
            superchains: chains,
            n_req,
            n_warmup: n_warm,
            batch_draws,
            max_evals: rem_evals,
            seed: contract.seed,
            init_metric: None,
            alpha: contract.alpha,
            asis_blocks: Vec::new(),
            high_curvature: false,
        };
        let out = run_stationary(&counted, &inits, &scfg)?;
        let draws = out.pooled();
        let mut res = base_result(Route::IltCsir(sampler), reason, g.coord_names(), draws);
        back_sample(plan, &mut res, contract.seed)?;
        res.diagnostics.rhat = Some(out.convergence.split_rhat);
        res.diagnostics.ess = Some(out.convergence.ess_bulk);
        res.diagnostics.divergences = out.n_divergent;
        res.diagnostics.n_evals = counted.count();
        let mut un = Vec::new();
        if out.converged {
            res.claims.push(ClaimResult::new(
                ClaimKind::PosteriorDraws,
                EvidenceTier::T2,
                out.convergence.ess_bulk,
                None,
                format!(
                    "ILT {sampler:?} (non-centered PooledNuts), R-hat {:.4}",
                    out.convergence.split_rhat
                ),
            ));
        } else {
            un.push(unresolved(
                ClaimKind::PosteriorDraws,
                EvidenceTier::T2,
                format!(
                    "R-hat {:.4} / ESS {:.1} below target",
                    out.convergence.split_rhat, out.convergence.ess_bulk
                ),
            ));
        }
        return Ok((res, un));
    }
    let hmc_dim = match sampler {
        IltSampler::A => s.globals.len(),
        IltSampler::B => g.dim(),
    };
    let n_warm = optimal_warmup_length(hmc_dim, n_req).max(100);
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
    let out = run_ilt_with_full_metric(&s, &inits, &cfg, init_global_var.as_deref(), None)?;
    let draws = out.pooled();
    let mut res = base_result(Route::IltCsir(sampler), reason, g.coord_names(), draws);
    res.mean.clone_from(&out.rb_mean);
    back_sample(plan, &mut res, contract.seed)?;
    res.diagnostics.rhat = Some(out.rhat_globals);
    res.diagnostics.ess = Some(out.ess_globals);
    res.diagnostics.divergences = out.n_divergent as u64;
    let mut un = Vec::new();
    if out.converged {
        res.claims.push(ClaimResult::new(
            ClaimKind::PosteriorDraws,
            EvidenceTier::T2,
            out.ess_globals,
            None,
            format!(
                "ILT {sampler:?}, R-hat {:.4}, K = {:?}",
                out.rhat_globals,
                out.k_per_block.iter().max()
            ),
        ));
    } else {
        un.push(unresolved(
            ClaimKind::PosteriorDraws,
            EvidenceTier::T2,
            format!(
                "R-hat {:.4} / ESS {:.1} below target",
                out.rhat_globals, out.ess_globals
            ),
        ));
    }
    Ok((res, un))
}

/// Full inference with typestate outcome.
///
/// # Errors
/// [`VNextError::SimulatorRequiresSbi`] for simulator inputs; invalid prices; engine
/// failures that leave no usable result; back-sampling (restoration) failures.
pub fn infer(
    input: &ModelInput,
    hw: &HardwareProfile,
    contract: &UserContract,
) -> Result<InferenceOutcome, VNextError> {
    contract.validate()?;
    let (decision, t1_cached) = dispatch_with_t1(input, hw, contract);
    let reason = decision.reason.as_str();
    match (input, decision.route) {
        (ModelInput::Simulator(_), _) => Err(VNextError::SimulatorRequiresSbi),
        (ModelInput::Spdmp(g), _) => {
            let (res, un) = run_spdmp_route(g, reason, contract);
            Ok(finish(res, contract, un))
        }
        (ModelInput::Opaque(t), _) => {
            let (res, un) = run_tce_route(t.as_ref(), reason, hw, contract)?;
            Ok(finish(res, contract, un))
        }
        (ModelInput::Plan(plan), route) => {
            let g = Arc::new(plan.reduced().clone());
            match route {
                Route::CertifiedCore => {
                    if let Some(Ok((lo, hi))) = t1_cached
                        && let Some(res) = run_certified_route(plan, reason, contract, &lo, &hi)?
                    {
                        return Ok(finish(res, contract, Vec::new()));
                    }
                    let t = GraphTarget::new(g);
                    let (mut res, mut un) =
                        run_tce_route(&t, "certified core refused: TCE fallback", hw, contract)?;
                    back_sample(plan, &mut res, contract.seed)?;
                    un.push(unresolved(
                        ClaimKind::EvidenceBounds,
                        EvidenceTier::T1,
                        "certified core refused",
                    ));
                    Ok(finish(res, contract, un))
                }
                Route::AutoHorizonSpdmp => {
                    let (mut res, mut un) = run_spdmp_route(&g, reason, contract);
                    back_sample(plan, &mut res, contract.seed)?;
                    if contract.target_tier == RequestedTier::T1 {
                        let why = t1_cached
                            .and_then(Result::err)
                            .unwrap_or_else(|| "certified core not selected".into());
                        un.push(unresolved(
                            ClaimKind::EvidenceBounds,
                            EvidenceTier::T1,
                            why.clone(),
                        ));
                        un.push(unresolved(
                            ClaimKind::TvBound(TvSubject::ReturnedDraws),
                            EvidenceTier::T1,
                            why,
                        ));
                    }
                    Ok(finish(res, contract, un))
                }
                Route::IltCsir(s) => {
                    let (res, un) = run_ilt_route(plan, s, reason, hw, contract)?;
                    Ok(finish(res, contract, un))
                }
                Route::Tce | Route::Sbi => {
                    let (mut res, mut un) = if g.n_discrete() > 0 {
                        run_mixed_route(plan, reason, hw, contract)?
                    } else {
                        let t = GraphTarget::new(g);
                        let (mut res, un) = run_tce_route(&t, reason, hw, contract)?;
                        back_sample(plan, &mut res, contract.seed)?;
                        (res, un)
                    };
                    res.route = Route::Tce;
                    if contract.target_tier == RequestedTier::T1 {
                        let why = t1_cached
                            .and_then(Result::err)
                            .unwrap_or_else(|| "certified core not selected".into());
                        un.push(unresolved(
                            ClaimKind::EvidenceBounds,
                            EvidenceTier::T1,
                            why.clone(),
                        ));
                        un.push(unresolved(
                            ClaimKind::TvBound(TvSubject::ReturnedDraws),
                            EvidenceTier::T1,
                            why,
                        ));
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
        ModelInput::Plan(p) if p.reduced().n_discrete() > 0 => {
            return Err(VNextError::Unsupported(
                "FastApprox on a plan with residual discrete coordinates".into(),
            ));
        }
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
            alpha: contract.alpha,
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

const SLAB_DOUBLINGS: usize = 14;

fn slab_axis_partition(lo: f64, hi: f64) -> (Vec<(i32, Interval)>, f64, f64) {
    let w = ((hi - lo) * 0.25).max(0.25);
    let mut parts = Vec::with_capacity(2 * SLAB_DOUBLINGS + 1);
    let mut prev_l = lo;
    let mut prev_r = hi;
    for k in 1..=SLAB_DOUBLINGS {
        let step = w * f64::from(1_u32 << (k - 1));
        let next_l = prev_l - step;
        let next_r = prev_r + step;
        parts.push((
            -(k as i32),
            Interval {
                lo: next_l,
                hi: prev_l,
            },
        ));
        parts.push((
            k as i32,
            Interval {
                lo: prev_r,
                hi: next_r,
            },
        ));
        prev_l = next_l;
        prev_r = next_r;
    }
    parts.push((0, Interval { lo, hi }));
    (parts, prev_l, prev_r)
}

fn ray_decay_rate(
    graph: &FactorGraph,
    box_iv: &[Interval],
    axis: usize,
    right: bool,
) -> Option<f64> {
    let jet = match graph.eval_box_axis_jet(box_iv, axis) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("eval_box_axis_jet err: {e:?}");
            return None;
        }
    };
    let rate = if right { -jet.d.hi } else { jet.d.lo };
    if !(rate.is_finite() && rate > 0.0) {
        eprintln!(
            "ray_decay_rate non-pos: rate={rate} jet.d={:?} box={box_iv:?} axis={axis} right={right}",
            jet.d
        );
        return None;
    }
    Some(rate)
}

fn log_sum_exp_hi(log_terms: &[Interval]) -> Option<f64> {
    use numenomics_ir::scalar::Real;
    if log_terms.is_empty() {
        return Some(0.0);
    }
    let total_log = Interval::logsumexp(log_terms);
    if total_log.hi.is_nan() || total_log.hi == f64::INFINITY {
        return None;
    }
    let mass = total_log.exp().hi;
    (mass.is_finite() && mass >= 0.0).then_some(mass)
}

fn interval_width_ln(lo: f64, hi: f64) -> Option<Interval> {
    use numenomics_ir::scalar::Real;
    let w_iv = Interval::point(hi) - Interval::point(lo);
    if !(w_iv.lo > 0.0 && w_iv.hi.is_finite()) {
        return None;
    }
    let ln_w = w_iv.ln();
    (ln_w.lo.is_finite() && ln_w.hi.is_finite()).then_some(ln_w)
}

fn exterior_tail_1d(graph: &FactorGraph, lo: f64, hi: f64) -> Option<f64> {
    use numenomics_ir::scalar::Real;
    let (parts, r_lo, r_hi) = slab_axis_partition(lo, hi);
    let mut log_terms = Vec::with_capacity(parts.len() + 2);
    for &(idx, iv) in &parts {
        if idx == 0 {
            continue;
        }
        let log_iv = graph.eval_interval_enclosure(&[iv]).ok()?;
        if log_iv.hi.is_nan() || log_iv.hi == f64::INFINITY {
            return None;
        }
        if log_iv.hi == f64::NEG_INFINITY {
            continue;
        }
        let ln_w = interval_width_ln(iv.lo, iv.hi)?;
        log_terms.push(Interval::point(log_iv.hi) + ln_w);
    }
    // Infinite tails: (-inf, r_lo] and [r_hi, +inf).
    let right_iv = Interval::new(r_hi, f64::INFINITY).ok()?;
    let alpha_r = ray_decay_rate(graph, &[right_iv], 0, true)?;
    let b_r = graph
        .eval_interval_enclosure(&[Interval::point(r_hi)])
        .ok()?;
    if b_r.hi.is_nan() || b_r.hi == f64::INFINITY {
        return None;
    }
    if b_r.hi != f64::NEG_INFINITY {
        log_terms.push(Interval::point(b_r.hi) - Interval::point(alpha_r).ln());
    }

    let left_iv = Interval::new(f64::NEG_INFINITY, r_lo).ok()?;
    let alpha_l = ray_decay_rate(graph, &[left_iv], 0, false)?;
    let b_l = graph
        .eval_interval_enclosure(&[Interval::point(r_lo)])
        .ok()?;
    if b_l.hi.is_nan() || b_l.hi == f64::INFINITY {
        return None;
    }
    if b_l.hi != f64::NEG_INFINITY {
        log_terms.push(Interval::point(b_l.hi) - Interval::point(alpha_l).ln());
    }

    log_sum_exp_hi(&log_terms)
}

fn exterior_tail_2d(graph: &FactorGraph, lo: [f64; 2], hi: [f64; 2]) -> Option<f64> {
    use numenomics_ir::scalar::Real;
    let (parts0, r_lo0, r_hi0) = slab_axis_partition(lo[0], hi[0]);
    let (parts1, r_lo1, r_hi1) = slab_axis_partition(lo[1], hi[1]);
    // Hoist per-axis log-widths out of the 2D slab inner loop.
    let ln_w0s: Vec<Option<Interval>> = parts0
        .iter()
        .map(|&(_, iv)| interval_width_ln(iv.lo, iv.hi))
        .collect();
    let ln_w1s: Vec<Option<Interval>> = parts1
        .iter()
        .map(|&(_, iv)| interval_width_ln(iv.lo, iv.hi))
        .collect();

    // Parallelize over outer slabs and flatten in deterministic index order `0..parts0.len()`
    // for bit-exact `Interval::logsumexp` parity with sequential evaluation.
    let slab_chunks: Option<Vec<Vec<Interval>>> =
        crate::par::par_map(parts0.len(), |idx0| -> Option<Vec<Interval>> {
            let (i0, iv0) = parts0[idx0];
            let ln_w0_opt = ln_w0s[idx0];
            let mut local = Vec::with_capacity(parts1.len());
            for (idx1, &(i1, iv1)) in parts1.iter().enumerate() {
                if i0 == 0 && i1 == 0 {
                    continue;
                }
                let log_iv = graph.eval_interval_enclosure(&[iv0, iv1]).ok()?;
                if log_iv.hi.is_nan() || log_iv.hi == f64::INFINITY {
                    return None;
                }
                if log_iv.hi == f64::NEG_INFINITY {
                    continue;
                }
                let ln_w0 = ln_w0_opt?;
                let ln_w1 = ln_w1s[idx1]?;
                local.push(Interval::point(log_iv.hi) + ln_w0 + ln_w1);
            }
            Some(local)
        })
        .into_iter()
        .collect();
    let slab_chunks = slab_chunks?;
    let mut log_terms = Vec::with_capacity(parts0.len() * parts1.len() + 8);
    for chunk in slab_chunks {
        log_terms.extend(chunk);
    }

    let core0 = Interval {
        lo: r_lo0,
        hi: r_hi0,
    };
    let core1 = Interval {
        lo: r_lo1,
        hi: r_hi1,
    };
    let ln_w0 = interval_width_ln(r_lo0, r_hi0)?;
    let ln_w1 = interval_width_ln(r_lo1, r_hi1)?;

    // 4 half-strips outside [r_lo0, r_hi0] x [r_lo1, r_hi1].
    let strips = [
        (
            0usize,
            true,
            Interval::new(r_hi0, f64::INFINITY).ok()?,
            core1,
            Interval::point(r_hi0),
            core1,
            ln_w1,
        ),
        (
            0usize,
            false,
            Interval::new(f64::NEG_INFINITY, r_lo0).ok()?,
            core1,
            Interval::point(r_lo0),
            core1,
            ln_w1,
        ),
        (
            1usize,
            true,
            core0,
            Interval::new(r_hi1, f64::INFINITY).ok()?,
            core0,
            Interval::point(r_hi1),
            ln_w0,
        ),
        (
            1usize,
            false,
            core0,
            Interval::new(f64::NEG_INFINITY, r_lo1).ok()?,
            core0,
            Interval::point(r_lo1),
            ln_w0,
        ),
    ];
    let strip_terms: Option<Vec<Option<Interval>>> =
        crate::par::par_map(strips.len(), |k| -> Option<Option<Interval>> {
            let (axis, right, iv0, iv1, b0, b1, ln_width) = strips[k];
            let alpha = ray_decay_rate(graph, &[iv0, iv1], axis, right)?;
            let b_iv = graph.eval_interval_enclosure(&[b0, b1]).ok()?;
            if b_iv.hi.is_nan() || b_iv.hi == f64::INFINITY {
                return None;
            }
            if b_iv.hi != f64::NEG_INFINITY {
                Some(Some(
                    Interval::point(b_iv.hi) + ln_width - Interval::point(alpha).ln(),
                ))
            } else {
                Some(None)
            }
        })
        .into_iter()
        .collect();
    for term in strip_terms?.into_iter().flatten() {
        log_terms.push(term);
    }

    // 4 corner quadrants.
    let corners = [(false, false), (false, true), (true, false), (true, true)];
    let corner_terms: Option<Vec<Option<Interval>>> =
        crate::par::par_map(corners.len(), |k| -> Option<Option<Interval>> {
            let (right0, right1) = corners[k];
            let iv0 = if right0 {
                Interval::new(r_hi0, f64::INFINITY).ok()?
            } else {
                Interval::new(f64::NEG_INFINITY, r_lo0).ok()?
            };
            let p0 = if right0 { r_hi0 } else { r_lo0 };
            let iv1 = if right1 {
                Interval::new(r_hi1, f64::INFINITY).ok()?
            } else {
                Interval::new(f64::NEG_INFINITY, r_lo1).ok()?
            };
            let p1 = if right1 { r_hi1 } else { r_lo1 };
            let a0 = ray_decay_rate(graph, &[iv0, iv1], 0, right0)?;
            let a1 = ray_decay_rate(graph, &[iv0, iv1], 1, right1)?;
            let b_iv = graph
                .eval_interval_enclosure(&[Interval::point(p0), Interval::point(p1)])
                .ok()?;
            if b_iv.hi.is_nan() || b_iv.hi == f64::INFINITY {
                return None;
            }
            if b_iv.hi != f64::NEG_INFINITY {
                Some(Some(
                    Interval::point(b_iv.hi) - Interval::point(a0).ln() - Interval::point(a1).ln(),
                ))
            } else {
                Some(None)
            }
        })
        .into_iter()
        .collect();
    for term in corner_terms?.into_iter().flatten() {
        log_terms.push(term);
    }

    log_sum_exp_hi(&log_terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::FnTarget;
    use crate::tce::proposal::GaussianProposal;
    use numenomics_core::special::HALF_LN_2PI;
    use numenomics_ir::graph::{Expr, FactorKind};

    fn std_gaussian(d: usize) -> impl Target {
        let lp =
            move |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>() - d as f64 * HALF_LN_2PI;
        let g = move |x: &[f64], gr: &mut [f64]| {
            for (o, v) in gr.iter_mut().zip(x) {
                *o = -v;
            }
            -0.5 * x.iter().map(|v| v * v).sum::<f64>() - d as f64 * HALF_LN_2PI
        };
        FnTarget::new(d, lp, g).with_normalization(NormalizationProvenance::Exact)
    }

    fn hw() -> HardwareProfile {
        HardwareProfile::multicore(1e-5, 2, 16, 1 << 16)
    }

    /// S1: islands starved of budget stop below `beta = 1` (an island that takes no step
    /// reports `Z = 1`); no `T0` evidence may be published from them.
    #[test]
    fn evidence_needs_every_island_at_beta_one() {
        let t = std_gaussian(2);
        let contract = UserContract {
            epsilon: 0.2,
            budget_evals: 400,
            target_tier: RequestedTier::T0,
            seed: 11,
            ..UserContract::default()
        };
        let mut cfg = TceConfig::new(contract.clone(), hw());
        cfg.q0 = Some(Arc::new(GaussianProposal::isotropic(vec![3.0, 3.0], 1.0)));
        cfg.force_depth = Some(2);
        cfg.stationary = false;
        cfg.coupled = false;
        let out = run_tce(&t, &cfg).unwrap();
        assert_eq!(out.smc_runs.len(), 2);
        assert!(!out.evidence_complete);
        assert!(out.smc_runs.iter().any(|r| !r.reached_beta_one));
        assert!(out.log_z.is_finite(), "the bug needs a finite island mean");
        let (res, un) = tce_result(&out, &t, "starved", &contract);
        assert!(res.claim(ClaimKind::Evidence).is_none(), "{:?}", res.claims);
        assert!(
            un.iter()
                .any(|u| u.kind == ClaimKind::Evidence && u.reason.contains("below beta = 1")),
            "{un:?}"
        );
        assert!(!finish(res, &contract, un).is_completed());
    }

    /// S2: depth 0 reports a fresh production batch, independent of the pilot batch whose
    /// weights select the depth.
    #[test]
    fn depth_zero_reports_a_fresh_production_batch() {
        let t = std_gaussian(2);
        let contract = UserContract {
            epsilon: 0.1,
            seed: 12,
            ..UserContract::default()
        };
        let mut cfg = TceConfig::new(contract.clone(), hw());
        cfg.q0 = Some(Arc::new(GaussianProposal::isotropic(vec![0.0, 0.0], 1.05)));
        cfg.force_depth = Some(0);
        cfg.stationary = false;
        let out = run_tce(&t, &cfg).unwrap();
        assert!(out.smc_runs.is_empty());
        assert!(out.evidence_complete);
        let prod = out.production_is.as_ref().expect("production batch");
        assert_eq!(out.log_z.to_bits(), prod.log_z.to_bits());
        assert_ne!(out.log_z.to_bits(), out.pilot_is.log_z.to_bits());
        assert_eq!(prod.draws.len(), out.pilot_is.draws.len());
        assert!(
            prod.draws
                .iter()
                .zip(&out.pilot_is.draws)
                .all(|(a, b)| a != b),
            "production draws must come from disjoint substreams"
        );
        // ln Z = 0 for the normalized target.
        assert!(out.log_z.abs() < 4.0 * out.log_z_se + 1e-3, "{}", out.log_z);
        let (res, _) = tce_result(&out, &t, "depth 0", &contract);
        let ev = res.claim(ClaimKind::Evidence).expect("T0 evidence");
        assert_eq!(ev.value.to_bits(), prod.log_z.to_bits());
    }

    /// S11: only `DiracAtom` coordinates stick; barrier-only graphs are not routed to sticky
    /// PDMP.
    #[test]
    fn stickiness_comes_from_dirac_atoms_only() {
        let mut g = FactorGraph::new();
        let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
        let beta = g
            .add_block("beta", VarType::DiracAtom { slab_scale: 1.0 }, &[2], false)
            .unwrap();
        g.add_factor(
            "mu_prior",
            FactorKind::Normal,
            &[g.var(mu, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        for j in 0..2 {
            g.add_factor(
                format!("beta_prior[{j}]"),
                FactorKind::Normal,
                &[g.var(beta, j), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        }
        let t = IrStickyTarget::new(Arc::new(g));
        let x = [0.0; 3];
        assert_eq!(t.sticky_rate(0, &x), 0.0, "continuous mu has no atom");
        assert_eq!(t.sticky_rate(1, &x), 1.0);
        assert_eq!(t.sticky_rate(2, &x), 1.0);

        // Barrier-only continuous graph: support-preserving continuous route, not SPDMP.
        let mut b = FactorGraph::new();
        let x = b.add_block("x", VarType::Continuous, &[], false).unwrap();
        b.add_factor(
            "x_prior",
            FactorKind::Normal,
            &[b.var(x, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        b.add_factor(
            "barrier",
            FactorKind::LogBarrier { n: 1.0 },
            &[Expr::c(3.0) - b.var(x, 0)],
        )
        .unwrap();
        let input = ModelInput::from_graph(&b, 256 << 20).unwrap();
        let ModelInput::Plan(plan) = &input else {
            unreachable!()
        };
        assert!(!plan.barriers.is_empty(), "barrier metadata present");
        let dec = dispatch(&input, &hw(), &UserContract::default());
        assert_eq!(dec.route, Route::Tce, "{dec:?}");
        assert!(
            IrStickyTarget::new(Arc::new(plan.reduced().clone()))
                .kappa
                .iter()
                .all(|&k| k == 0.0)
        );
    }

    /// S33 (R4): a 30-node doubling DAG (`x_{k+1} = x_k + x_k`) must evaluate in O(|V|)
    /// time and memory instead of exponentially duplicating shared nodes.
    #[test]
    fn tape_const_value_handles_shared_doubling_dag() {
        let mut tape = LocalTape::new();
        let mut cur = tape.push_const(1.0);
        for _ in 0..30 {
            cur = tape.push_bin(numenomics_ir::graph::BinOp::Add, cur, cur);
        }
        let val = tape_const_value(&tape, cur).expect("constant DAG evaluates");
        assert!((val - f64::from(1_i32 << 30)).abs() < 1e-6, "got {val}");
    }

    #[test]
    fn exterior_tail_upper_bound_bounds_1d_and_2d_gaussian_cores_soundly() {
        // 1-D standard normal: exterior of [-2, 2] has exact mass 2 * Phi(-2) ~ 0.04550026.
        let mut g1 = FactorGraph::new();
        let x = g1.add_block("x", VarType::Continuous, &[], false).unwrap();
        g1.add_factor("prior", FactorKind::StdNormal, &[g1.var(x, 0)])
            .unwrap();
        let t1 = IrEnclosureTarget::new(Arc::new(g1));
        let u1 = t1
            .exterior_tail_upper_bound(&[-2.0], &[2.0])
            .expect("1D normal exterior bound");
        let exact_1d = 0.045_500_263_896_358_4;
        assert!(u1 >= exact_1d, "bound {u1} must majorize exact {exact_1d}");
        assert!(u1 < 0.15, "bound {u1} should be reasonably tight");

        // 2-D non-collapsible core: mu ~ N(0, 2), phi ~ N(0, 1.5), y ~ BernoulliLogit(mu).
        let mut g2 = FactorGraph::new();
        let mu = g2.add_block("mu", VarType::Continuous, &[], false).unwrap();
        let phi = g2
            .add_block("phi", VarType::Continuous, &[], false)
            .unwrap();
        g2.add_factor(
            "mu_prior",
            FactorKind::Normal,
            &[g2.var(mu, 0), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
        g2.add_factor(
            "phi_prior",
            FactorKind::Normal,
            &[g2.var(phi, 0), Expr::c(0.0), Expr::c(1.5)],
        )
        .unwrap();
        g2.add_factor(
            "lik",
            FactorKind::BernoulliLogit { y: true },
            &[g2.var(mu, 0)],
        )
        .unwrap();
        let g2 = Arc::new(g2);
        let t2 = IrEnclosureTarget::new(Arc::clone(&g2));
        let u2 = t2
            .exterior_tail_upper_bound(&[-4.0, -3.0], &[4.0, 3.0])
            .expect("2D Gaussian core exterior bound");
        assert!(u2.is_finite() && u2 > 0.0, "got {u2}");

        // Full-space T1 CertifiedCore now completes on this 2-D core!
        let input = ModelInput::from_graph(&g2, 256 << 20).unwrap();
        let c = UserContract {
            target_tier: RequestedTier::T1,
            certified_scope: CertifiedScope::FullSpace,
            seed: 42,
            ..UserContract::default()
        };
        let dec = dispatch(&input, &hw(), &c);
        assert_eq!(dec.route, Route::CertifiedCore, "{dec:?}");
        let out = infer(&input, &hw(), &c).unwrap();
        assert!(out.is_completed(), "{out:?}");
    }

    #[test]
    fn exterior_tail_upper_bound_avoids_exp_underflow_in_log_domain() {
        // S1 regression: Normal(0, 1e150) + additive log-density constant -400 over core [-1, 1].
        // True exterior mass is ~exp(-400) ~ 1.915e-174; exp(log_bound) in linear domain underflows to 0.0.
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[], false).unwrap();
        g.add_factor(
            "prior",
            FactorKind::Normal,
            &[g.var(x, 0), Expr::c(0.0), Expr::c(1e150)],
        )
        .unwrap();
        g.add_factor("shift", FactorKind::Expression, &[Expr::c(-400.0)])
            .unwrap();
        let target = IrEnclosureTarget::new(Arc::new(g));
        let u = target
            .exterior_tail_upper_bound(&[-1.0], &[1.0])
            .expect("log-domain exterior bound must succeed");
        let expected_floor = (-400.0_f64).exp();
        assert!(
            u.is_finite() && u >= expected_floor,
            "exterior bound {u} must be finite and >= {expected_floor}"
        );
    }

    #[test]
    fn coupled_t0_claims_require_completion_and_exclude_empirical_tv() {
        use crate::tce::coupled::{CoupledConfig, run_coupled};
        use crate::tce::hmc::Metric;

        let t = std_gaussian(1);
        let contract = UserContract {
            epsilon: 0.2,
            budget_evals: 4_000,
            target_tier: RequestedTier::T0,
            seed: 51,
            ..UserContract::default()
        };
        let mut cfg = TceConfig::new(contract.clone(), hw());
        cfg.coupled = false;
        let mut out = run_tce(&t, &cfg).unwrap();

        // A completed batch supports the expectation claim alone. Its sample mean
        // of lagged counts can even exceed one and supplies no TV certificate.
        let q = GaussianProposal::isotropic(vec![0.0], 1.0);
        let full_cfg = CoupledConfig::from_kernel(1.0, 1, Metric::identity(1), 1, 1, 4, 77);
        out.coupled = Some(run_coupled(&t, &q, &full_cfg));
        let (mut res, _) = tce_result(&out, &t, "complete-t0", &contract);
        assert!(res.claim(ClaimKind::UnbiasedExpectation).is_some());
        assert_eq!(
            res.diagnostics.mean_lagged_meeting_count_at_zero,
            out.coupled.as_ref().unwrap().mean_lagged_meeting_count(0)
        );
        assert!(
            res.claim(ClaimKind::TvBound(TvSubject::ChainMarginal))
                .is_none()
        );

        res.claims.push(ClaimResult::new(
            ClaimKind::TvBound(TvSubject::ChainMarginal),
            EvidenceTier::T0,
            0.0,
            None,
            "legacy meeting-count mean",
        ));
        let saved = serde_json::to_string(&res).unwrap();
        let restored: VNextResult = serde_json::from_str(&saved).unwrap();
        assert!(restored.claim(ClaimKind::UnbiasedExpectation).is_some());
        assert!(
            restored
                .claim(ClaimKind::TvBound(TvSubject::ChainMarginal))
                .is_none()
        );
        for (subject, tier) in [
            (TvSubject::ReturnedDraws, EvidenceTier::T0),
            (TvSubject::NormalizedMinorant, EvidenceTier::T0),
            (TvSubject::ChainMarginal, EvidenceTier::T1),
        ] {
            res.claims.push(ClaimResult::new(
                ClaimKind::TvBound(subject),
                tier,
                0.1,
                None,
                "preserved bound",
            ));
        }
        let saved = serde_json::to_string(&res).unwrap();
        let restored: VNextResult = serde_json::from_str(&saved).unwrap();
        assert_eq!(restored.claims.len() + 1, res.claims.len());
        assert_eq!(
            restored
                .claim(ClaimKind::TvBound(TvSubject::ChainMarginal))
                .unwrap()
                .tier,
            EvidenceTier::T1
        );

        // Inject a partially censored coupled run (some pairs met, some censored).
        let q0 = GaussianProposal::isotropic(vec![6.0], 0.2);
        let mut ccfg = CoupledConfig::from_kernel(0.05, 1, Metric::identity(1), 1, 1, 16, 77);
        ccfg.imh_share = 0.0;
        ccfg.rwm_prob = 0.5;
        ccfg.m = 2;
        ccfg.max_iters = 3;
        let censored = run_coupled(&t, &q0, &ccfg);
        assert!(censored.n_censored > 0 && !censored.unbiased_complete);
        assert!(censored.mean[0].is_nan());
        out.coupled = Some(censored);
        out.completed = false;

        let (res, un) = tce_result(&out, &t, "censored-t0", &contract);
        assert_eq!(res.diagnostics.mean_lagged_meeting_count_at_zero, None);
        assert!(
            res.claim(ClaimKind::UnbiasedExpectation).is_none(),
            "censored coupled pairs must never publish a T0 UnbiasedExpectation claim: {:?}",
            res.claims
        );
        assert!(
            un.iter().any(|u| {
                u.kind == ClaimKind::UnbiasedExpectation
                    && u.requested == EvidenceTier::T0
                    && u.reason.contains("censored")
            }),
            "expected unresolved T0 UnbiasedExpectation reason mentioning censoring, got {un:?}"
        );
        let outcome = finish(res, &contract, un);
        assert!(
            !outcome.is_completed(),
            "T0 verification must fail (Incomplete) when coupled pairs are censored"
        );
    }
}
