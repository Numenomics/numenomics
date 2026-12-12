//! Method runners: `Cascade_vNext`, `RustNuts_Welford`, `RustNuts_FisherGM`,
//! `RustMultiPathfinder_IS`, `TailFlow_SBI`.
//!
//! Every baseline here is an in-house Rust sampler from this workspace; none calls the external
//! `nutpie`, Stan, or Pathfinder packages. The labels say which in-house configuration ran:
//! - `RustNuts_Welford`: `numenomics-algo` NUTS with Stan-style Welford diagonal adaptation.
//! - `RustNuts_FisherGM`: the same NUTS with nutpie-style Fisher geometric-mean adaptation.
//! - `RustMultiPathfinder_IS`: `numenomics-vnext` multi-path Pathfinder + importance resampling.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

use numenomics_algo::nuts::{MetricAdaptation, NutsConfig, run_nuts_parallel};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_sbi::SbiEvidenceTier;
use numenomics_vnext::target::Target;
use numenomics_vnext::tce::pathfinder::{PathfinderConfig, multipath_basins};
use numenomics_vnext::tce::smc::depth1_is;
use numenomics_vnext::types::ModelInput;
use numenomics_vnext::{HardwareProfile, UserContract, infer, infer_sbi};

use crate::math::{SplitMix64, log_sum_exp};
use crate::{
    EvalRecord, EvalTarget, Suite, compute_marginal_w1, compute_moment_errors, compute_rhat_ess,
};

/// Methods evaluated on each suite.
pub fn methods_for_suite(suite: Suite) -> &'static [&'static str] {
    match suite {
        Suite::NutsHmc | Suite::OodHeldout => {
            &["Cascade_vNext", "RustNuts_Welford", "RustNuts_FisherGM"]
        }
        Suite::ChallengingGeometries => {
            &["Cascade_vNext", "RustNuts_FisherGM", "RustNuts_Welford"]
        }
        Suite::Pathfinder => &["Cascade_vNext", "RustMultiPathfinder_IS", "RustNuts_Welford"],
        Suite::BayesflowSbi => &[
            "Cascade_vNext",
            "RustNuts_Welford",
            "RustNuts_FisherGM",
            "TailFlow_SBI",
        ],
    }
}

/// Counting wrapper implementing `numenomics_vnext::Target`.
struct CountedTarget {
    inner: Arc<dyn EvalTarget>,
    evals: AtomicU64,
}

impl CountedTarget {
    fn new(inner: Arc<dyn EvalTarget>) -> Self {
        Self {
            inner,
            evals: AtomicU64::new(0),
        }
    }

    fn count(&self) -> u64 {
        self.evals.load(Ordering::Relaxed)
    }
}

impl Target for CountedTarget {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        self.evals.fetch_add(1, Ordering::Relaxed);
        self.inner.log_density(x)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.evals.fetch_add(1, Ordering::Relaxed);
        self.inner.log_density_grad(x, grad)
    }
}

/// `SyncOracle` adapter for `numenomics_algo::nuts::run_nuts_parallel`.
struct TargetOracle {
    inner: Arc<dyn EvalTarget>,
    evals: Arc<AtomicU64>,
}

struct TargetEval {
    inner: Arc<dyn EvalTarget>,
    evals: Arc<AtomicU64>,
    scratch_grad: Vec<f64>,
}

impl DensityEvaluator for TargetEval {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        self.evals.fetch_add(1, Ordering::Relaxed);
        let lp = self.inner.log_density_grad(theta, &mut self.scratch_grad);
        if lp.is_finite() {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl GradEvaluator for TargetEval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.evals.fetch_add(1, Ordering::Relaxed);
        let lp = self.inner.log_density_grad(theta, grad_out);
        if lp.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl LocalOracle for TargetOracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: self.inner.name().to_string(),
            dim: self.inner.dim(),
            kind: OracleKind::Density(DensitySemantics::unnormalized_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: (0..self.inner.dim()).map(|i| format!("x_{i}")).collect(),
        }
    }
}

impl DensityOracle for TargetOracle {
    type Evaluator<'a> = TargetEval;
    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        self.spawn_worker_evaluator()
    }
}

impl SyncOracle for TargetOracle {
    type WorkerEvaluator = TargetEval;
    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(TargetEval {
            inner: Arc::clone(&self.inner),
            evals: Arc::clone(&self.evals),
            scratch_grad: vec![0.0; self.inner.dim()],
        })
    }
}

fn hw_profile() -> HardwareProfile {
    let cores = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(2);
    HardwareProfile::multicore(1e-5, cores, 16, 1 << 16)
}

fn score_moments(
    target: &dyn EvalTarget,
    draws: &[Vec<f64>],
) -> (Option<f64>, Option<f64>, Option<f64>) {
    if let Some((ref_m, ref_s)) = target.ref_moments() {
        let (me, se) = compute_moment_errors(draws, &ref_m, &ref_s);
        let w1 = if target.has_gaussian_marginals() {
            compute_marginal_w1(draws, &ref_m, &ref_s)
        } else {
            None
        };
        (me, se, w1)
    } else {
        (None, None, None)
    }
}

fn finalize_status(
    base_status: &str,
    max_rhat: Option<f64>,
    min_ess: Option<f64>,
    mean_err: Option<f64>,
    sd_err: Option<f64>,
) -> String {
    let any_non_finite = [max_rhat, min_ess, mean_err, sd_err]
        .into_iter()
        .flatten()
        .any(|v| !v.is_finite());
    if any_non_finite {
        "invalid".to_string()
    } else {
        base_status.to_string()
    }
}

/// Validate log-weights and perform systematic importance resampling, returning
/// `(resampled_draws, ess_is)` or an error if weights are all-zero or non-finite.
pub fn importance_resample(
    draws: &[Vec<f64>],
    log_weights: &[f64],
    seed: u64,
) -> Result<(Vec<Vec<f64>>, f64), &'static str> {
    let n = draws.len();
    if n == 0 || log_weights.len() != n {
        return Err("empty or mismatched draws/log_weights");
    }
    if log_weights
        .iter()
        .any(|w| w.is_nan() || *w == f64::INFINITY)
    {
        return Err("non-finite (NaN or +Inf) log-weight");
    }
    let lse = log_sum_exp(log_weights);
    if !lse.is_finite() {
        return Err("all-zero importance weights");
    }
    let mut weights: Vec<f64> = log_weights.iter().map(|&lw| (lw - lse).exp()).collect();
    let w_sum: f64 = weights.iter().sum();
    if !(w_sum > 0.0 && w_sum.is_finite()) || weights.iter().any(|w| !w.is_finite()) {
        return Err("invalid importance-weight sum");
    }
    for w in &mut weights {
        *w /= w_sum;
    }
    let w_sq_sum: f64 = weights.iter().map(|w| w * w).sum();
    if !(w_sq_sum > 0.0 && w_sq_sum.is_finite()) {
        return Err("invalid squared importance-weight sum");
    }
    let ess_is = 1.0 / w_sq_sum;

    let mut rng = SplitMix64::new(seed);
    let mut resampled = Vec::with_capacity(n);
    let u0 = rng.next_f64() / (n as f64);
    let mut cdf = 0.0;
    let mut idx = 0usize;
    for i in 0..n {
        let target_u = u0 + (i as f64) / (n as f64);
        while idx + 1 < n && cdf + weights[idx] < target_u {
            cdf += weights[idx];
            idx += 1;
        }
        resampled.push(draws[idx].clone());
    }
    Ok((resampled, ess_is))
}

/// Run a single `(target, method, seed)` evaluation synchronously.
pub fn run_method(target: &Arc<dyn EvalTarget>, method: &str, seed: u64) -> EvalRecord {
    match method {
        "Cascade_vNext" => run_cascade_vnext(target, seed),
        "RustNuts_Welford" => run_nuts_variant(
            target,
            "RustNuts_Welford",
            MetricAdaptation::WelfordPosition,
            seed,
        ),
        "RustNuts_FisherGM" => run_nuts_variant(
            target,
            "RustNuts_FisherGM",
            MetricAdaptation::FisherGeometricMean,
            seed,
        ),
        "RustMultiPathfinder_IS" => run_multipathfinder(target, seed),
        "TailFlow_SBI" => run_tailflow_sbi(target, seed),
        _ => EvalRecord {
            suite: target.suite().as_str().to_string(),
            target: target.name().to_string(),
            dim: target.dim(),
            locked_ood: target.locked_ood(),
            method: method.to_string(),
            seed,
            time_s: 0.0,
            evals: 0,
            divs: 0,
            max_rhat: None,
            min_ess: None,
            ess_per_s: None,
            mean_err: None,
            sd_err: None,
            sliced_w1: None,
            draws: None,
            status: "unknown_method".to_string(),
        },
    }
}

fn run_cascade_vnext(target: &Arc<dyn EvalTarget>, seed: u64) -> EvalRecord {
    let counted = Arc::new(CountedTarget::new(Arc::clone(target)));
    let hw = hw_profile();
    let contract = UserContract {
        seed: 0x5EED_0000_u64.wrapping_add(seed),
        ..UserContract::default()
    };
    let t0 = Instant::now();
    let outcome = infer(
        &ModelInput::Opaque(Arc::clone(&counted) as Arc<dyn Target>),
        &hw,
        &contract,
    );
    let time_s = t0.elapsed().as_secs_f64();
    let evals = counted.count();

    match outcome {
        Ok(out) => {
            let completed = out.is_completed();
            let res = out.result();
            let divs = res.diagnostics.divergences;
            let max_rhat = res.diagnostics.rhat;
            let min_ess = res.diagnostics.ess;
            let ess_per_s = min_ess.map(|e| e / time_s.max(1e-9));
            let (mean_err, sd_err, sliced_w1) = score_moments(target.as_ref(), &res.draws);
            let status = finalize_status(
                if completed { "ok" } else { "incomplete" },
                max_rhat,
                min_ess,
                mean_err,
                sd_err,
            );
            EvalRecord {
                suite: target.suite().as_str().to_string(),
                target: target.name().to_string(),
                dim: target.dim(),
                locked_ood: target.locked_ood(),
                method: "Cascade_vNext".to_string(),
                seed,
                time_s,
                evals: evals.max(res.diagnostics.n_evals),
                divs,
                max_rhat,
                min_ess,
                ess_per_s,
                mean_err,
                sd_err,
                sliced_w1,
                draws: Some(res.draws.len()),
                status,
            }
        }
        Err(e) => EvalRecord {
            suite: target.suite().as_str().to_string(),
            target: target.name().to_string(),
            dim: target.dim(),
            locked_ood: target.locked_ood(),
            method: "Cascade_vNext".to_string(),
            seed,
            time_s,
            evals,
            divs: 0,
            max_rhat: None,
            min_ess: None,
            ess_per_s: None,
            mean_err: None,
            sd_err: None,
            sliced_w1: None,
            draws: None,
            status: format!("error:{e}"),
        },
    }
}

fn run_nuts_variant(
    target: &Arc<dyn EvalTarget>,
    method_name: &str,
    metric: MetricAdaptation,
    seed: u64,
) -> EvalRecord {
    let evals = Arc::new(AtomicU64::new(0));
    let oracle = TargetOracle {
        inner: Arc::clone(target),
        evals: Arc::clone(&evals),
    };
    let n_chains = 4usize;
    let n_warmup = 500usize;
    let n_draws = 500usize;
    let plan = InferencePlan::nuts(n_chains, n_warmup, n_draws, 0xA075_0000_u64 + seed);
    let cfg = NutsConfig {
        metric_adaptation: metric,
        ..NutsConfig::default()
    };

    let t0 = Instant::now();
    let prep = match plan.prepare_parallel(&oracle, &ExecutionDevice::cpu()) {
        Ok(p) => p,
        Err(e) => {
            return EvalRecord {
                suite: target.suite().as_str().to_string(),
                target: target.name().to_string(),
                dim: target.dim(),
                locked_ood: target.locked_ood(),
                method: method_name.to_string(),
                seed,
                time_s: t0.elapsed().as_secs_f64(),
                evals: evals.load(Ordering::Relaxed),
                divs: 0,
                max_rhat: None,
                min_ess: None,
                ess_per_s: None,
                mean_err: None,
                sd_err: None,
                sliced_w1: None,
                draws: None,
                status: format!("error:{e}"),
            };
        }
    };

    let res = run_nuts_parallel(prep, &cfg);
    let time_s = t0.elapsed().as_secs_f64();
    let total_evals = evals.load(Ordering::Relaxed);

    match res {
        Ok(inf) => {
            let ResultPayload::ChainDraws { data, diagnostics } = inf.payload() else {
                unreachable!("NUTS always returns ChainDraws");
            };
            let dim = target.dim();
            let mut chains = Vec::with_capacity(n_chains);
            let mut pooled = Vec::with_capacity(n_chains * n_draws);
            for c in 0..n_chains {
                let mut ch = Vec::with_capacity(n_draws);
                for d_idx in 0..n_draws {
                    let mut row = Vec::with_capacity(dim);
                    for p in 0..dim {
                        row.push(data.get(d_idx, c, p).unwrap_or(0.0));
                    }
                    pooled.push(row.clone());
                    ch.push(row);
                }
                chains.push(ch);
            }
            let (max_rhat, min_ess) = compute_rhat_ess(&chains, dim);
            let ess_per_s = min_ess.map(|e| e / time_s.max(1e-9));
            let (mean_err, sd_err, sliced_w1) = score_moments(target.as_ref(), &pooled);
            let status = finalize_status("ok", max_rhat, min_ess, mean_err, sd_err);

            EvalRecord {
                suite: target.suite().as_str().to_string(),
                target: target.name().to_string(),
                dim,
                locked_ood: target.locked_ood(),
                method: method_name.to_string(),
                seed,
                time_s,
                evals: total_evals,
                divs: diagnostics.n_divergent,
                max_rhat,
                min_ess,
                ess_per_s,
                mean_err,
                sd_err,
                sliced_w1,
                draws: Some(pooled.len()),
                status,
            }
        }
        Err(e) => EvalRecord {
            suite: target.suite().as_str().to_string(),
            target: target.name().to_string(),
            dim: target.dim(),
            locked_ood: target.locked_ood(),
            method: method_name.to_string(),
            seed,
            time_s,
            evals: total_evals,
            divs: 0,
            max_rhat: None,
            min_ess: None,
            ess_per_s: None,
            mean_err: None,
            sd_err: None,
            sliced_w1: None,
            draws: None,
            status: format!("error:{e}"),
        },
    }
}

fn run_multipathfinder(target: &Arc<dyn EvalTarget>, seed: u64) -> EvalRecord {
    let counted = CountedTarget::new(Arc::clone(target));
    let pf_cfg = PathfinderConfig::new(20_000, 0x5046_0000_u64 + seed, 0.05);
    let t0 = Instant::now();
    let mp = multipath_basins(&counted, None, &pf_cfg, 0.1);
    match mp {
        Ok(m) => {
            let is_run = depth1_is(&counted, &m.mixture, 1000, 0x5046_1000_u64 + seed);
            let time_s = t0.elapsed().as_secs_f64();
            let evals = counted.count();

            match importance_resample(&is_run.draws, &is_run.log_weights, 0x5046_2000_u64 + seed) {
                Ok((resampled, ess_is)) => {
                    let (mean_err, sd_err, sliced_w1) = score_moments(target.as_ref(), &resampled);
                    let status = finalize_status("ok", None, Some(ess_is), mean_err, sd_err);
                    EvalRecord {
                        suite: target.suite().as_str().to_string(),
                        target: target.name().to_string(),
                        dim: target.dim(),
                        locked_ood: target.locked_ood(),
                        method: "RustMultiPathfinder_IS".to_string(),
                        seed,
                        time_s,
                        evals,
                        divs: 0,
                        max_rhat: None,
                        min_ess: Some(ess_is),
                        ess_per_s: Some(ess_is / time_s.max(1e-9)),
                        mean_err,
                        sd_err,
                        sliced_w1,
                        draws: Some(resampled.len()),
                        status,
                    }
                }
                Err(_) => EvalRecord {
                    suite: target.suite().as_str().to_string(),
                    target: target.name().to_string(),
                    dim: target.dim(),
                    locked_ood: target.locked_ood(),
                    method: "RustMultiPathfinder_IS".to_string(),
                    seed,
                    time_s,
                    evals,
                    divs: 0,
                    max_rhat: None,
                    min_ess: Some(f64::NAN),
                    ess_per_s: Some(f64::NAN),
                    mean_err: None,
                    sd_err: None,
                    sliced_w1: None,
                    draws: None,
                    status: "failed".to_string(),
                },
            }
        }
        Err(e) => EvalRecord {
            suite: target.suite().as_str().to_string(),
            target: target.name().to_string(),
            dim: target.dim(),
            locked_ood: target.locked_ood(),
            method: "RustMultiPathfinder_IS".to_string(),
            seed,
            time_s: t0.elapsed().as_secs_f64(),
            evals: counted.count(),
            divs: 0,
            max_rhat: None,
            min_ess: None,
            ess_per_s: None,
            mean_err: None,
            sd_err: None,
            sliced_w1: None,
            draws: None,
            status: format!("error:{e}"),
        },
    }
}

fn run_tailflow_sbi(target: &Arc<dyn EvalTarget>, seed: u64) -> EvalRecord {
    let Some(sim) = target.simulator() else {
        return EvalRecord {
            suite: target.suite().as_str().to_string(),
            target: target.name().to_string(),
            dim: target.dim(),
            locked_ood: target.locked_ood(),
            method: "TailFlow_SBI".to_string(),
            seed,
            time_s: 0.0,
            evals: 0,
            divs: 0,
            max_rhat: None,
            min_ess: None,
            ess_per_s: None,
            mean_err: None,
            sd_err: None,
            sliced_w1: None,
            draws: None,
            status: "no_simulator".to_string(),
        };
    };
    let n_sims = sim.n_simulations as u64;
    let contract = UserContract {
        seed: 0x5B10_0000_u64 + seed,
        ..UserContract::default()
    };
    let t0 = Instant::now();
    let res = infer_sbi(&ModelInput::Simulator(sim), &contract);
    let time_s = t0.elapsed().as_secs_f64();

    match res {
        Ok(sbi) => {
            let (mean_err, sd_err, sliced_w1) = score_moments(target.as_ref(), &sbi.draws);
            let n_draws = sbi.draws.len() as f64;
            let base_status =
                if sbi.tier == SbiEvidenceTier::T4LocalCalibrated && sbi.calibration.lc2st_passed {
                    "ok"
                } else {
                    "unverified"
                };
            let status = finalize_status(base_status, None, Some(n_draws), mean_err, sd_err);
            EvalRecord {
                suite: target.suite().as_str().to_string(),
                target: target.name().to_string(),
                dim: target.dim(),
                locked_ood: target.locked_ood(),
                method: "TailFlow_SBI".to_string(),
                seed,
                time_s,
                evals: n_sims,
                divs: 0,
                max_rhat: None,
                min_ess: Some(n_draws),
                ess_per_s: Some(n_draws / time_s.max(1e-9)),
                mean_err,
                sd_err,
                sliced_w1,
                draws: Some(sbi.draws.len()),
                status,
            }
        }
        Err(e) => EvalRecord {
            suite: target.suite().as_str().to_string(),
            target: target.name().to_string(),
            dim: target.dim(),
            locked_ood: target.locked_ood(),
            method: "TailFlow_SBI".to_string(),
            seed,
            time_s,
            evals: n_sims,
            divs: 0,
            max_rhat: None,
            min_ess: None,
            ess_per_s: None,
            mean_err: None,
            sd_err: None,
            sliced_w1: None,
            draws: None,
            status: format!("error:{e}"),
        },
    }
}
