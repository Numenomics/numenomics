#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

use std::io::{BufReader, Read};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use friends_benchmark::models::{
    Bnn2LayerMoons, FewGroupMultilevel, GpLengthscaleFunnel, HmetadCrossedSdt, MultilevelOrdinal,
    sigmoid,
};
use friends_benchmark::nn_baselines::{
    BaselineRng, PredictiveMetrics, lbfgs_maximize, sample_diagonal_laplace, train_deep_ensemble,
};
use friends_benchmark::nn_models::{BreastCancerBnn, DigitsBnn};
use numenomics_algo::nuts::{NutsConfig, run_nuts_parallel};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_engine::{CascadeConfig, run_cascade_parallel};
use numenomics_vnext::num::{bulk_ess, split_rhat};
use numenomics_vnext::symmetry::{
    CoordinatePermutation, FoldedDomainTarget, PermutedTarget, SymmetryGroup,
    run_fundamental_domain_tce,
};
use numenomics_vnext::target::{FnTarget, Target};
use numenomics_vnext::tce::{Readout, TceConfig};
use numenomics_vnext::types::ModelInput;
use numenomics_vnext::{HardwareProfile, UserContract, infer};

type LogProbGradFn = Arc<dyn Fn(&[f64], &mut [f64]) -> f64 + Send + Sync>;

struct FnOracle {
    name: String,
    dim: usize,
    eval_counter: Arc<AtomicU64>,
    cancelled: Arc<AtomicBool>,
    func: LogProbGradFn,
}

struct FnEval {
    dim: usize,
    eval_counter: Arc<AtomicU64>,
    cancelled: Arc<AtomicBool>,
    func: LogProbGradFn,
    scratch_grad: Vec<f64>,
}

impl DensityEvaluator for FnEval {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, params: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(OracleError::DomainError {
                message: "benchmark timeout".to_owned(),
            });
        }
        self.eval_counter.fetch_add(1, Ordering::Relaxed);
        if self.scratch_grad.len() != self.dim {
            self.scratch_grad.resize(self.dim, 0.0);
        }
        let lp = (self.func)(params, &mut self.scratch_grad);
        if lp.is_finite() {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl GradEvaluator for FnEval {
    fn log_density_grad(
        &mut self,
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(OracleError::DomainError {
                message: "benchmark timeout".to_owned(),
            });
        }
        self.eval_counter.fetch_add(1, Ordering::Relaxed);
        let lp = (self.func)(params, grad_out);
        if lp.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl LocalOracle for FnOracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: self.name.clone(),
            dim: self.dim,
            kind: OracleKind::Density(DensitySemantics::unnormalized_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: (0..self.dim).map(|i| format!("x_{i}")).collect(),
        }
    }
}

impl DensityOracle for FnOracle {
    type Evaluator<'a> = FnEval;
    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(FnEval {
            dim: self.dim,
            eval_counter: Arc::clone(&self.eval_counter),
            cancelled: Arc::clone(&self.cancelled),
            func: Arc::clone(&self.func),
            scratch_grad: vec![0.0; self.dim],
        })
    }
}

impl SyncOracle for FnOracle {
    type WorkerEvaluator = FnEval;
    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(FnEval {
            dim: self.dim,
            eval_counter: Arc::clone(&self.eval_counter),
            cancelled: Arc::clone(&self.cancelled),
            func: Arc::clone(&self.func),
            scratch_grad: vec![0.0; self.dim],
        })
    }
}

struct RunResult {
    model: String,
    method: String,
    exec_s: f64,
    evals: u64,
    n_div: u64,
    max_rhat: f64,
    min_ess: f64,
    ess_per_s: f64,
    extra: String,
    /// Real per-chain draws when the sampler produced chains; empty
    /// when only pooled draws exist (never fabricated by chunking).
    chains: Vec<Vec<Vec<f64>>>,
    /// Pooled draws (all chains flattened, or the sampler's pooled
    /// readout when it produced no chains) for predictive metrics.
    draws: Vec<Vec<f64>>,
}

fn hw_profile() -> HardwareProfile {
    let cores = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(2);
    HardwareProfile::multicore(1e-5, cores, 16, 1 << 16)
}

fn chunk_to_chains(flat: &[Vec<f64>], n_chains: usize) -> Vec<Vec<Vec<f64>>> {
    if flat.is_empty() {
        return Vec::new();
    }
    let total = flat.len();
    if total < n_chains * 4 {
        return vec![flat.to_vec()];
    }
    let per = total / n_chains;
    (0..n_chains)
        .map(|c| flat[c * per..(c + 1) * per].to_vec())
        .collect()
}

fn compute_rhat_ess(chains: &[Vec<Vec<f64>>], dim: usize) -> (f64, f64, Vec<f64>, Vec<f64>) {
    if chains.is_empty() || chains[0].is_empty() {
        return (f64::NAN, 0.0, vec![f64::NAN; dim], vec![0.0; dim]);
    }
    let mut max_rhat = 0.0_f64;
    let mut min_ess = f64::INFINITY;
    let mut means = vec![0.0_f64; dim];
    let mut sds = vec![0.0_f64; dim];

    for p in 0..dim {
        let coord_chains: Vec<Vec<f64>> = chains
            .iter()
            .map(|c| c.iter().map(|d| d[p]).collect())
            .collect();
        let rhat = split_rhat(&coord_chains);
        let ess = bulk_ess(&coord_chains);
        if rhat.is_finite() {
            max_rhat = max_rhat.max(rhat);
        } else {
            max_rhat = f64::NAN;
        }
        min_ess = min_ess.min(ess);

        let all: Vec<f64> = coord_chains.iter().flatten().copied().collect();
        let n = all.len() as f64;
        let m = all.iter().sum::<f64>() / n;
        let v = all.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0).max(1.0);
        means[p] = m;
        sds[p] = v.sqrt();
    }
    if min_ess == f64::INFINITY {
        min_ess = 0.0;
    }
    (max_rhat, min_ess, means, sds)
}

fn run_plain_nuts(
    name: &str,
    dim: usize,
    func: LogProbGradFn,
    seed: u64,
    timeout_s: u64,
) -> RunResult {
    let oracle = Arc::new(FnOracle {
        name: name.to_owned(),
        dim,
        eval_counter: Arc::new(AtomicU64::new(0)),
        cancelled: Arc::new(AtomicBool::new(false)),
        func,
    });
    let oracle_bg = Arc::clone(&oracle);
    let (tx, rx) = mpsc::channel();
    let t0 = Instant::now();
    let handle = thread::spawn(move || {
        let device = ExecutionDevice::cpu();
        let plan = InferencePlan::nuts(4, 500, 500, seed);
        let cfg = NutsConfig::default();
        let res = plan
            .prepare_parallel(oracle_bg.as_ref(), &device)
            .map_err(|e| e.to_string())
            .and_then(|p| run_nuts_parallel(p, &cfg).map_err(|e| e.to_string()));
        let _ = tx.send((res, t0.elapsed().as_secs_f64()));
    });
    extract_oracle_result(name, "Plain_NUTS", dim, oracle, rx, handle, timeout_s, t0)
}

fn run_v02(name: &str, dim: usize, func: LogProbGradFn, seed: u64, timeout_s: u64) -> RunResult {
    let oracle = Arc::new(FnOracle {
        name: name.to_owned(),
        dim,
        eval_counter: Arc::new(AtomicU64::new(0)),
        cancelled: Arc::new(AtomicBool::new(false)),
        func,
    });
    let oracle_bg = Arc::clone(&oracle);
    let (tx, rx) = mpsc::channel();
    let t0 = Instant::now();
    let handle = thread::spawn(move || {
        let device = ExecutionDevice::cpu();
        let plan = InferencePlan::nuts(4, 500, 500, seed);
        let cfg = CascadeConfig::default();
        let res = plan
            .prepare_parallel(oracle_bg.as_ref(), &device)
            .map_err(|e| e.to_string())
            .and_then(|p| {
                run_cascade_parallel(p, &cfg)
                    .map(|c| c.result)
                    .map_err(|e| e.to_string())
            });
        let _ = tx.send((res, t0.elapsed().as_secs_f64()));
    });
    extract_oracle_result(name, "Cascade_v02", dim, oracle, rx, handle, timeout_s, t0)
}

#[allow(clippy::too_many_arguments)]
fn extract_oracle_result(
    name: &str,
    method: &str,
    dim: usize,
    oracle: Arc<FnOracle>,
    rx: mpsc::Receiver<(
        Result<numenomics_core::result::InferenceResult, String>,
        f64,
    )>,
    handle: thread::JoinHandle<()>,
    timeout_s: u64,
    t0: Instant,
) -> RunResult {
    match rx.recv_timeout(Duration::from_secs(timeout_s)) {
        Ok((Ok(out), exec_s)) => {
            let _ = handle.join();
            let evals = oracle.eval_counter.load(Ordering::Relaxed);
            let mut chains = Vec::new();
            let mut n_div = 0;
            if let ResultPayload::ChainDraws { data, diagnostics } = out.payload() {
                n_div = diagnostics.n_divergent;
                let n_draws = data.n_draws();
                let n_chains = data.n_chains();
                chains = (0..n_chains)
                    .map(|c| {
                        (0..n_draws)
                            .map(|d| {
                                (0..dim)
                                    .map(|p| data.get(d, c, p).unwrap_or(f64::NAN))
                                    .collect()
                            })
                            .collect()
                    })
                    .collect();
            }
            let (max_rhat, min_ess, _, _) = compute_rhat_ess(&chains, dim);
            RunResult {
                model: name.to_owned(),
                method: method.to_owned(),
                exec_s,
                evals,
                n_div,
                max_rhat,
                min_ess,
                ess_per_s: min_ess / exec_s.max(1e-6),
                extra: String::new(),
                draws: chains.iter().flatten().cloned().collect(),
                chains,
            }
        }
        _ => {
            oracle.cancelled.store(true, Ordering::Relaxed);
            let _ = handle.join();
            RunResult {
                model: name.to_owned(),
                method: method.to_owned(),
                exec_s: t0.elapsed().as_secs_f64(),
                evals: oracle.eval_counter.load(Ordering::Relaxed),
                n_div: 0,
                max_rhat: f64::NAN,
                min_ess: 0.0,
                ess_per_s: 0.0,
                extra: "TIMEOUT/ERR".to_owned(),
                chains: Vec::new(),
                draws: Vec::new(),
            }
        }
    }
}

fn run_vnext(name: &str, dim: usize, func: LogProbGradFn, seed: u64) -> RunResult {
    let hw = hw_profile();
    let contract = UserContract {
        seed,
        ..UserContract::default()
    };
    let evals = Arc::new(AtomicU64::new(0));
    let ev1 = Arc::clone(&evals);
    let ev2 = Arc::clone(&evals);
    let f1 = Arc::clone(&func);
    let f2 = Arc::clone(&func);

    let target = FnTarget::new(
        dim,
        move |x: &[f64]| {
            ev1.fetch_add(1, Ordering::Relaxed);
            let mut g = vec![0.0; x.len()];
            f1(x, &mut g)
        },
        move |x: &[f64], g: &mut [f64]| {
            ev2.fetch_add(1, Ordering::Relaxed);
            f2(x, g)
        },
    );
    let input = ModelInput::Opaque(Arc::new(target));
    let t0 = Instant::now();
    let out = infer(&input, &hw, &contract).expect("vnext infer");
    let exec_s = t0.elapsed().as_secs_f64();
    let res = out.result();
    eprintln!(
        "[vnext] {name} time={exec_s:.2}s evals={} div={} ok={}",
        res.diagnostics.n_evals,
        res.diagnostics.divergences,
        out.is_completed()
    );
    let chains = chunk_to_chains(&res.draws, 4);
    let (max_rhat, min_ess, _, _) = compute_rhat_ess(&chains, dim);
    let total_evals = res.diagnostics.n_evals.max(evals.load(Ordering::Relaxed));
    RunResult {
        model: name.to_owned(),
        method: "Cascade_vNext".to_owned(),
        exec_s,
        evals: total_evals,
        n_div: res.diagnostics.divergences,
        max_rhat,
        min_ess,
        ess_per_s: min_ess / exec_s.max(1e-6),
        extra: format!("route={:?} ok={}", res.route, out.is_completed()),
        draws: chains.iter().flatten().cloned().collect(),
        chains,
    }
}

fn enrich_extra(r: &mut RunResult, model_id: usize) {
    // Models 1/3 need real chains; model 5 (moons) keeps pooled draws
    // for predictive metrics even when no chains exist (Fn diagnostics
    // then report NaN, below).
    if r.chains.is_empty() && model_id != 5 {
        return;
    }
    match model_id {
        1 => {
            let m = FewGroupMultilevel::new();
            let (ex_mean, ex_sd) = m.exact_moments();
            let (_, _, means, sds) = compute_rhat_ess(&r.chains, m.dim());
            let mut max_z = 0.0_f64;
            let mut max_sd_err = 0.0_f64;
            for i in 0..m.dim() {
                max_z = max_z.max((means[i] - ex_mean[i]).abs() / ex_sd[i].max(1e-12));
                max_sd_err = max_sd_err.max((sds[i] - ex_sd[i]).abs() / ex_sd[i].max(1e-12));
            }
            r.extra = format!(
                "{} max_z_err={:.3} max_sd_rel={:.3}",
                r.extra, max_z, max_sd_err
            );
        }
        3 => {
            let _m = HmetadCrossedSdt::new();
            // Coordinate 14 is logM_0 (low-d' subject)
            let c_logm0: Vec<Vec<f64>> = r
                .chains
                .iter()
                .map(|c| c.iter().map(|d| d[14]).collect())
                .collect();
            let ess_m0 = bulk_ess(&c_logm0);
            r.extra = format!("{} low_d_logM_ess={:.1}", r.extra, ess_m0);
        }
        5 => {
            let m = Bnn2LayerMoons::new();
            // Predictive metrics use pooled draws (real chains flattened
            // when present, else the sampler's pooled readout).
            let flat: Vec<Vec<f64>> = if !r.draws.is_empty() {
                r.draws.clone()
            } else {
                r.chains.iter().flatten().cloned().collect()
            };
            if flat.is_empty() {
                return;
            }
            let (elpd, brier) = m.test_metrics(&flat);
            if r.chains.is_empty() {
                // No real per-chain draws: function-space ESS/Rhat are
                // unavailable (never fabricated by chunking pooled draws).
                r.extra = format!(
                    "{} elpd={:.2} brier={:.4} fn_ess={:.1} fn_rhat={:.3}",
                    r.extra,
                    elpd,
                    brier,
                    f64::NAN,
                    f64::NAN
                );
                return;
            }
            // Function-space ESS / Rhat on first 8 test points' predicted probabilities
            let mut f_min_ess = f64::INFINITY;
            let mut f_max_rhat = 0.0_f64;
            for pt in m.x_test.iter().take(8) {
                let f_chains: Vec<Vec<f64>> = r
                    .chains
                    .iter()
                    .map(|c| c.iter().map(|d| sigmoid(m.forward_logit(d, *pt))).collect())
                    .collect();
                let rh = split_rhat(&f_chains);
                let es = bulk_ess(&f_chains);
                f_min_ess = f_min_ess.min(es);
                f_max_rhat = f_max_rhat.max(rh);
            }
            r.extra = format!(
                "{} elpd={:.2} brier={:.4} fn_ess={:.1} fn_rhat={:.3}",
                r.extra, elpd, brier, f_min_ess, f_max_rhat
            );
        }
        _ => {}
    }
}

fn compute_fn_rhat_ess<F>(chains: &[Vec<Vec<f64>>], n_pts: usize, eval_fn: F) -> (f64, f64)
where
    F: Fn(&[f64], usize) -> f64,
{
    if chains.is_empty() || chains[0].is_empty() || n_pts == 0 {
        return (f64::NAN, f64::NAN);
    }
    let mut max_rhat = 0.0_f64;
    let mut any_undef_rhat = false;
    let mut min_ess = f64::INFINITY;
    let mut any_undef_ess = false;
    for pt_idx in 0..n_pts {
        let f_chains: Vec<Vec<f64>> = chains
            .iter()
            .map(|c| c.iter().map(|d| eval_fn(d, pt_idx)).collect())
            .collect();
        let rh = split_rhat(&f_chains);
        let es = bulk_ess(&f_chains);
        if !rh.is_finite() {
            any_undef_rhat = true;
        } else {
            max_rhat = max_rhat.max(rh);
        }
        if !es.is_finite() {
            any_undef_ess = true;
        } else {
            min_ess = min_ess.min(es);
        }
    }
    let final_rhat = if any_undef_rhat { f64::NAN } else { max_rhat };
    let final_ess = if any_undef_ess { f64::NAN } else { min_ess };
    (final_rhat, final_ess)
}

fn compute_fn_rhat_ess_opt<F>(
    chains: Option<&[Vec<Vec<f64>>]>,
    n_pts: usize,
    eval_fn: F,
) -> (f64, f64)
where
    F: Fn(&[f64], usize) -> f64,
{
    match chains {
        Some(c) => compute_fn_rhat_ess(c, n_pts, eval_fn),
        None => (f64::NAN, f64::NAN),
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct NnWorkerOutput {
    exec_s: f64,
    evals: u64,
    n_div: u64,
    details: String,
    draws: Vec<Vec<f64>>,
    chains: Option<Vec<Vec<Vec<f64>>>>,
}

struct NnBenchRow {
    model: String,
    method: String,
    exec_s: f64,
    evals: u64,
    n_div: Option<u64>,
    metrics: PredictiveMetrics,
    fn_rhat: Option<f64>,
    fn_ess: Option<f64>,
    fn_ess_per_s: Option<f64>,
    details: String,
}

/// Symmetry-quotiented Cascade vNext: verify the model's declared
/// hyperoctahedral group at runtime, run TCE on the folded target in
/// blocked (hidden-unit-contiguous) coordinates with the quotiented
/// basin reference, and return exact full-space draws (canonicalize +
/// uniform group pushforward, unpermuted back to the layer-major layout).
/// Function-space predictions are invariant under the pushforward, so
/// predictive/Fn diagnostics are unaffected.
struct QuotientRun {
    exec_s: f64,
    evals: u64,
    n_div: u64,
    details: String,
    draws: Vec<Vec<f64>>,
    chains: Option<Vec<Vec<Vec<f64>>>>,
}

fn run_symmetry_quotient_core(
    name: &str,
    dim: usize,
    func: LogProbGradFn,
    seed: u64,
    group: &SymmetryGroup,
    blocked_perm: Vec<usize>,
) -> QuotientRun {
    let hw = hw_profile();
    let evals = Arc::new(AtomicU64::new(0));
    let ev1 = Arc::clone(&evals);
    let ev2 = Arc::clone(&evals);
    let f1 = Arc::clone(&func);
    let f2 = Arc::clone(&func);
    let target = FnTarget::new(
        dim,
        move |x: &[f64]| {
            ev1.fetch_add(1, Ordering::Relaxed);
            let mut g = vec![0.0; x.len()];
            f1(x, &mut g)
        },
        move |x: &[f64], g: &mut [f64]| {
            ev2.fetch_add(1, Ordering::Relaxed);
            f2(x, g)
        },
    );
    let t0 = Instant::now();
    let perm = match CoordinatePermutation::new(dim, blocked_perm) {
        Ok(p) => p,
        Err(e) => {
            return QuotientRun {
                exec_s: t0.elapsed().as_secs_f64(),
                evals: evals.load(Ordering::Relaxed),
                n_div: 0,
                details: format!("ERR: symmetry layout: {e}"),
                draws: Vec::new(),
                chains: None,
            };
        }
    };
    let blocked_target = PermutedTarget::new(&target, &perm);
    // Price the evaluation budget from measured folded-eval cost (class M)
    // against the harness wall budget (class P, passed by the parent
    // subprocess as `FB_WALL_S`, defaulting to the 60s NN budget).
    let wall_s: f64 = std::env::var("FB_WALL_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60.0);
    let folded_timing = FoldedDomainTarget::new(&blocked_target, group);
    let probe_zero = vec![0.0; dim];
    let mut grad_timing = vec![0.0; dim];
    let t_measure = Instant::now();
    for _ in 0..200 {
        std::hint::black_box(folded_timing.log_density_grad(&probe_zero, &mut grad_timing));
    }
    let sec_per_eval = (t_measure.elapsed().as_secs_f64() / 200.0).max(f64::MIN_POSITIVE);
    let default_budget = UserContract::default().budget_evals;
    // Measured conversion (class M): the TCE phases spend about two
    // serial folded-eval costs per budgeted eval in wall time on these
    // models (serial reference/SMC phases dominate; parallel batches only
    // partially credit), so price at `wall / (2 * sec_per_eval)`.
    let budget_evals = ((wall_s / (2.0 * sec_per_eval)) as usize).clamp(1, default_budget);
    eprintln!(
        "[vnext-quotient] {name} priced budget_evals={budget_evals} from {sec_per_eval:.2e}s/eval wall={wall_s:.0}s"
    );
    let contract = UserContract {
        seed,
        budget_evals,
        ..UserContract::default()
    };
    let cfg = TceConfig::new(contract, hw);
    // Zero probe: `verify_invariance` also audits seeded nondegenerate
    // perturbations, so the wall-fixed zero point cannot hide asymmetry.
    let probe = vec![0.0; dim];
    match run_fundamental_domain_tce(&blocked_target, group, &cfg, &probe, seed) {
        Ok(out) => {
            let exec_s = t0.elapsed().as_secs_f64();
            let n_div = out.chamber.stationary.as_ref().map_or(0, |s| s.n_divergent);
            let total_evals = out.chamber.n_evals.max(evals.load(Ordering::Relaxed));
            let unpermute = |draws: &[Vec<f64>]| -> Vec<Vec<f64>> {
                draws
                    .iter()
                    .map(|d| {
                        perm.apply_inverse(d)
                            .expect("quotient draw dimension matches layout")
                    })
                    .collect()
            };
            let draws = unpermute(&out.draws);
            // Chains are reported only when they are the readout (as in the
            // pre-quotient runner); otherwise Fn diagnostics stay `None`.
            let chains = if out.chamber.readout == Readout::Stationary {
                out.chains.as_ref().map(|cs| {
                    cs.iter()
                        .map(|c| unpermute(c))
                        .collect::<Vec<Vec<Vec<f64>>>>()
                })
            } else {
                None
            };
            eprintln!(
                "[vnext-quotient] {name} time={exec_s:.2}s evals={total_evals} div={n_div} readout={:?} ok={} k_hat={:?} invariance_n={} lnG={:.3}",
                out.chamber.readout,
                out.chamber.completed,
                out.chamber.pilot_k_hat,
                out.invariance.n_checked,
                group.log_order()
            );
            QuotientRun {
                exec_s,
                evals: total_evals,
                n_div,
                details: format!(
                    "route=TceSymmetryQuotient readout={:?} ok={} k_hat={:?} invariance_n={} lnG={:.3}",
                    out.chamber.readout,
                    out.chamber.completed,
                    out.chamber.pilot_k_hat,
                    out.invariance.n_checked,
                    group.log_order()
                ),
                draws,
                chains,
            }
        }
        Err(e) => QuotientRun {
            exec_s: t0.elapsed().as_secs_f64(),
            evals: evals.load(Ordering::Relaxed),
            n_div: 0,
            details: format!("ERR: {e}"),
            draws: Vec::new(),
            chains: None,
        },
    }
}

fn run_vnext_symmetry_nn_direct(
    name: &str,
    dim: usize,
    func: LogProbGradFn,
    seed: u64,
    group: Result<SymmetryGroup, numenomics_vnext::symmetry::SymmetryError>,
    blocked_perm: Vec<usize>,
) -> NnWorkerOutput {
    let group = match group {
        Ok(g) => g,
        Err(e) => {
            return NnWorkerOutput {
                exec_s: 0.0,
                evals: 0,
                n_div: 0,
                details: format!("ERR: symmetry group: {e}"),
                draws: Vec::new(),
                chains: None,
            };
        }
    };
    let r = run_symmetry_quotient_core(name, dim, func, seed, &group, blocked_perm);
    NnWorkerOutput {
        exec_s: r.exec_s,
        evals: r.evals,
        n_div: r.n_div,
        details: r.details,
        draws: r.draws,
        chains: r.chains,
    }
}

/// `bnn_2layer_xor_moons` Cascade_vNext row via the same quotient driver
/// (the dispatcher `infer` path has no symmetry hook).
fn run_vnext_moons_quotient(name: &str, dim: usize, func: LogProbGradFn, seed: u64) -> RunResult {
    let group = match Bnn2LayerMoons::symmetry_group() {
        Ok(g) => g,
        Err(e) => {
            return RunResult {
                model: name.to_owned(),
                method: "Cascade_vNext".to_owned(),
                exec_s: 0.0,
                evals: 0,
                n_div: 0,
                max_rhat: f64::NAN,
                min_ess: 0.0,
                ess_per_s: 0.0,
                extra: format!("ERR: symmetry group: {e}"),
                chains: Vec::new(),
                draws: Vec::new(),
            };
        }
    };
    let r = run_symmetry_quotient_core(
        name,
        dim,
        func,
        seed,
        &group,
        Bnn2LayerMoons::symmetry_blocked_perm(),
    );
    moons_result_from_quotient(name, dim, r)
}

/// Convert a quotient run into the moons `RunResult` row. Real chains
/// are kept as-is; when the sampler produced only pooled draws
/// (`chains: None`) they stay pooled — never chunked into fabricated
/// chains — and the chain diagnostics (`max_rhat`/`min_ess`, and the
/// function-space diagnostics in `enrich_extra`) report `NaN`.
fn moons_result_from_quotient(name: &str, dim: usize, r: QuotientRun) -> RunResult {
    let chains = r.chains.unwrap_or_default();
    let (max_rhat, min_ess) = if chains.is_empty() {
        (f64::NAN, f64::NAN)
    } else {
        let (rhat, ess, _, _) = compute_rhat_ess(&chains, dim);
        (rhat, ess)
    };
    RunResult {
        model: name.to_owned(),
        method: "Cascade_vNext".to_owned(),
        exec_s: r.exec_s,
        evals: r.evals,
        n_div: r.n_div,
        max_rhat,
        min_ess,
        ess_per_s: min_ess / r.exec_s.max(1e-6),
        extra: r.details,
        draws: r.draws,
        chains,
    }
}

fn run_nuts_nn_direct(name: &str, dim: usize, func: LogProbGradFn, seed: u64) -> NnWorkerOutput {
    let oracle = FnOracle {
        name: name.to_owned(),
        dim,
        eval_counter: Arc::new(AtomicU64::new(0)),
        cancelled: Arc::new(AtomicBool::new(false)),
        func,
    };
    let t0 = Instant::now();
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(4, 500, 500, seed);
    let cfg = NutsConfig::default();
    let res = plan
        .prepare_parallel(&oracle, &device)
        .map_err(|e| e.to_string())
        .and_then(|p| run_nuts_parallel(p, &cfg).map_err(|e| e.to_string()));
    let exec_s = t0.elapsed().as_secs_f64();
    let evals = oracle.eval_counter.load(Ordering::Relaxed);
    match res {
        Ok(out) => {
            let mut chains = Vec::new();
            let mut n_div = 0;
            if let ResultPayload::ChainDraws { data, diagnostics } = out.payload() {
                n_div = diagnostics.n_divergent;
                let n_draws = data.n_draws();
                let n_chains = data.n_chains();
                chains = (0..n_chains)
                    .map(|c| {
                        (0..n_draws)
                            .map(|d| {
                                (0..dim)
                                    .map(|p| data.get(d, c, p).unwrap_or(f64::NAN))
                                    .collect()
                            })
                            .collect()
                    })
                    .collect();
            }
            let draws: Vec<Vec<f64>> = chains.iter().flatten().cloned().collect();
            let chains_opt = (!chains.is_empty()).then_some(chains);
            NnWorkerOutput {
                exec_s,
                evals,
                n_div,
                details: String::new(),
                draws,
                chains: chains_opt,
            }
        }
        Err(e) => NnWorkerOutput {
            exec_s,
            evals,
            n_div: 0,
            details: format!("ERR: {e}"),
            draws: Vec::new(),
            chains: None,
        },
    }
}

fn run_nn_worker(model: &str, method: &str, seed: u64) -> Result<NnWorkerOutput, String> {
    match (model, method) {
        ("digits", "vnext") => {
            let m = Arc::new(DigitsBnn::new());
            let dim = m.dim();
            let f: LogProbGradFn = Arc::new(move |x, g| m.log_density_grad(x, g));
            Ok(run_vnext_symmetry_nn_direct(
                "digits_bnn_64_8_10",
                dim,
                f,
                seed,
                DigitsBnn::symmetry_group(),
                DigitsBnn::symmetry_blocked_perm(),
            ))
        }
        ("moons", "vnext") => {
            let m = Arc::new(Bnn2LayerMoons::new());
            let dim = m.dim();
            let f: LogProbGradFn = Arc::new(move |x, g| m.log_density_grad(x, g));
            Ok(run_vnext_symmetry_nn_direct(
                "bnn_2layer_xor_moons",
                dim,
                f,
                seed,
                Bnn2LayerMoons::symmetry_group(),
                Bnn2LayerMoons::symmetry_blocked_perm(),
            ))
        }
        ("digits", "nuts") => {
            let m = Arc::new(DigitsBnn::new());
            let dim = m.dim();
            let f: LogProbGradFn = Arc::new(move |x, g| m.log_density_grad(x, g));
            Ok(run_nuts_nn_direct("digits_bnn_64_8_10", dim, f, seed))
        }
        ("breast_cancer", "vnext") => {
            let m = Arc::new(BreastCancerBnn::new());
            let dim = m.dim();
            let f: LogProbGradFn = Arc::new(move |x, g| m.log_density_grad(x, g));
            Ok(run_vnext_symmetry_nn_direct(
                "breast_cancer_bnn",
                dim,
                f,
                seed,
                BreastCancerBnn::symmetry_group(),
                BreastCancerBnn::symmetry_blocked_perm(),
            ))
        }
        ("breast_cancer", "nuts") => {
            let m = Arc::new(BreastCancerBnn::new());
            let dim = m.dim();
            let f: LogProbGradFn = Arc::new(move |x, g| m.log_density_grad(x, g));
            Ok(run_nuts_nn_direct("breast_cancer_bnn", dim, f, seed))
        }
        _ => Err(format!("unknown worker target: {model}/{method}")),
    }
}

fn run_command_with_hard_timeout(
    mut cmd: Command,
    timeout: Duration,
) -> Result<Option<String>, String> {
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("spawn failed: {e}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "missing piped stdout".to_owned())?;
    let reader = thread::spawn(move || {
        let mut buf = String::new();
        let _ = BufReader::new(stdout).read_to_string(&mut buf);
        buf
    });

    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let buf = reader.join().unwrap_or_default();
                if status.success() {
                    return Ok(Some(buf));
                }
                return Err(format!("worker exited with {status}"));
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = reader.join();
                    return Ok(None);
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return Err(format!("try_wait failed: {e}"));
            }
        }
    }
}

fn run_nn_subprocess(model: &str, method: &str, seed: u64, timeout_s: u64) -> NnWorkerOutput {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            return NnWorkerOutput {
                exec_s: 0.0,
                evals: 0,
                n_div: 0,
                details: format!("ERR: current_exe: {e}"),
                draws: Vec::new(),
                chains: None,
            };
        }
    };
    let mut cmd = Command::new(exe);
    cmd.args(["--worker-nn", model, method, &seed.to_string()]);
    cmd.env("FB_WALL_S", timeout_s.to_string());
    let t0 = Instant::now();
    match run_command_with_hard_timeout(cmd, Duration::from_secs(timeout_s)) {
        Ok(Some(buf)) => {
            let line = buf
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("");
            serde_json::from_str::<NnWorkerOutput>(line).unwrap_or_else(|e| NnWorkerOutput {
                exec_s: t0.elapsed().as_secs_f64(),
                evals: 0,
                n_div: 0,
                details: format!("ERR: parse worker json: {e}"),
                draws: Vec::new(),
                chains: None,
            })
        }
        Ok(None) => {
            let exec_s = t0.elapsed().as_secs_f64();
            eprintln!("[nn] {model}/{method} TIMEOUT after {exec_s:.2}s (hard kill)");
            NnWorkerOutput {
                exec_s,
                evals: 0,
                n_div: 0,
                details: "TIMEOUT".to_owned(),
                draws: Vec::new(),
                chains: None,
            }
        }
        Err(e) => NnWorkerOutput {
            exec_s: t0.elapsed().as_secs_f64(),
            evals: 0,
            n_div: 0,
            details: format!("ERR: {e}"),
            draws: Vec::new(),
            chains: None,
        },
    }
}

fn run_digits_suite(seed: u64, timeout_s: u64) -> Vec<NnBenchRow> {
    let m = Arc::new(DigitsBnn::new());
    let dim = m.dim();
    let map_dim = m.map_dim();
    let prior_sigma = 1.0_f64;
    let mut rows = Vec::new();

    // Micro-benchmark 100 evals
    {
        let x = vec![0.05_f64; dim];
        let mut g = vec![0.0_f64; dim];
        let t0 = Instant::now();
        for _ in 0..100 {
            std::hint::black_box(m.log_density_grad(&x, &mut g));
        }
        let ms_per_eval = t0.elapsed().as_secs_f64() * 1000.0 / 100.0;
        eprintln!("[bench] digits_bnn (d={dim}, N=500): {ms_per_eval:.4} ms/eval");
    }

    // 1. Cascade vNext
    eprintln!("[run] digits_bnn -> Cascade_vNext (timeout={timeout_s}s)...");
    {
        let r = run_nn_subprocess("digits", "vnext", seed, timeout_s);
        let metrics = m.evaluate_predictive(&r.draws);
        let (fn_rhat, fn_ess) =
            compute_fn_rhat_ess_opt(r.chains.as_deref(), 20.min(m.x_test.len()), |d, i| {
                m.forward_probs(d, &m.x_test[i])[m.y_test[i]]
            });
        rows.push(NnBenchRow {
            model: "digits_bnn_64_8_10".to_owned(),
            method: "Cascade_vNext".to_owned(),
            exec_s: r.exec_s,
            evals: r.evals,
            n_div: Some(r.n_div),
            metrics,
            fn_rhat: Some(fn_rhat),
            fn_ess: Some(fn_ess),
            fn_ess_per_s: Some(fn_ess / r.exec_s.max(1e-6)),
            details: r.details,
        });
    }

    // 2. Plain NUTS
    eprintln!("[run] digits_bnn -> Plain_NUTS (timeout={timeout_s}s)...");
    {
        let r = run_nn_subprocess("digits", "nuts", seed, timeout_s);
        let metrics = m.evaluate_predictive(&r.draws);
        let (fn_rhat, fn_ess) =
            compute_fn_rhat_ess_opt(r.chains.as_deref(), 20.min(m.x_test.len()), |d, i| {
                m.forward_probs(d, &m.x_test[i])[m.y_test[i]]
            });
        rows.push(NnBenchRow {
            model: "digits_bnn_64_8_10".to_owned(),
            method: "Plain_NUTS".to_owned(),
            exec_s: r.exec_s,
            evals: r.evals,
            n_div: Some(r.n_div),
            metrics,
            fn_rhat: Some(fn_rhat),
            fn_ess: Some(fn_ess),
            fn_ess_per_s: Some(fn_ess / r.exec_s.max(1e-6)),
            details: r.details,
        });
    }

    // 3. L-BFGS MAP (non-Bayesian regularized NN) + 4. Diagonal Laplace
    eprintln!("[run] digits_bnn -> LBFGS_MAP & Laplace_Diag...");
    {
        let mut rng = BaselineRng::new(seed + 11);
        let x0: Vec<f64> = (0..map_dim).map(|_| 0.2 * rng.normal()).collect();
        let t0 = Instant::now();
        let (x_map, lp_map, map_evals) = lbfgs_maximize(
            &x0,
            |w, g| m.map_log_density_grad(w, g, prior_sigma),
            400,
            1e-4,
        );
        let map_s = t0.elapsed().as_secs_f64();
        let map_metrics = m.evaluate_predictive(std::slice::from_ref(&x_map));
        rows.push(NnBenchRow {
            model: "digits_nn_map".to_owned(),
            method: "LBFGS_MAP".to_owned(),
            exec_s: map_s,
            evals: map_evals,
            n_div: None,
            metrics: map_metrics,
            fn_rhat: None,
            fn_ess: None,
            fn_ess_per_s: None,
            details: format!("lp_map={lp_map:.1}"),
        });

        let t_lap = Instant::now();
        let prec = m.fisher_diag(&x_map, prior_sigma);
        let lap_draws = sample_diagonal_laplace(&x_map, &prec, 200, seed + 29);
        let lap_s = map_s + t_lap.elapsed().as_secs_f64();
        let lap_metrics = m.evaluate_predictive(&lap_draws);
        rows.push(NnBenchRow {
            model: "digits_nn_laplace".to_owned(),
            method: "Laplace_Diag".to_owned(),
            exec_s: lap_s,
            evals: map_evals + m.x_train.len() as u64,
            n_div: None,
            metrics: lap_metrics,
            fn_rhat: None,
            fn_ess: None,
            fn_ess_per_s: None,
            details: "draws=200".to_owned(),
        });
    }

    // 5. 5-member Deep Ensemble
    eprintln!("[run] digits_bnn -> Deep_Ens_5...");
    {
        let t0 = Instant::now();
        let (members, ens_evals) = train_deep_ensemble(
            map_dim,
            5,
            0.2,
            seed + 101,
            |w, g| m.map_log_density_grad(w, g, prior_sigma),
            400,
        );
        let ens_s = t0.elapsed().as_secs_f64();
        let ens_metrics = m.evaluate_predictive(&members);
        rows.push(NnBenchRow {
            model: "digits_deep_ens".to_owned(),
            method: "Deep_Ens_5".to_owned(),
            exec_s: ens_s,
            evals: ens_evals,
            n_div: None,
            metrics: ens_metrics,
            fn_rhat: None,
            fn_ess: None,
            fn_ess_per_s: None,
            details: "K=5".to_owned(),
        });
    }

    rows
}

fn run_breast_cancer_suite(seed: u64, timeout_s: u64) -> Vec<NnBenchRow> {
    let m = Arc::new(BreastCancerBnn::new());
    let dim = m.dim();
    let map_dim = m.map_dim();
    let prior_sigma = 1.0_f64;
    let mut rows = Vec::new();

    // Micro-benchmark 100 evals
    {
        let x = vec![0.05_f64; dim];
        let mut g = vec![0.0_f64; dim];
        let t0 = Instant::now();
        for _ in 0..100 {
            std::hint::black_box(m.log_density_grad(&x, &mut g));
        }
        let ms_per_eval = t0.elapsed().as_secs_f64() * 1000.0 / 100.0;
        eprintln!("[bench] breast_cancer_bnn (d={dim}, N=455): {ms_per_eval:.4} ms/eval");
    }

    // 1. Cascade vNext
    eprintln!("[run] breast_cancer_bnn -> Cascade_vNext (timeout={timeout_s}s)...");
    {
        let r = run_nn_subprocess("breast_cancer", "vnext", seed, timeout_s);
        let metrics = m.evaluate_predictive(&r.draws);
        let (fn_rhat, fn_ess) =
            compute_fn_rhat_ess_opt(r.chains.as_deref(), 20.min(m.x_test.len()), |d, i| {
                m.forward_prob(d, &m.x_test[i])
            });
        rows.push(NnBenchRow {
            model: "breast_cancer_bnn".to_owned(),
            method: "Cascade_vNext".to_owned(),
            exec_s: r.exec_s,
            evals: r.evals,
            n_div: Some(r.n_div),
            metrics,
            fn_rhat: Some(fn_rhat),
            fn_ess: Some(fn_ess),
            fn_ess_per_s: Some(fn_ess / r.exec_s.max(1e-6)),
            details: r.details,
        });
    }

    // 2. Plain NUTS
    eprintln!("[run] breast_cancer_bnn -> Plain_NUTS (timeout={timeout_s}s)...");
    {
        let r = run_nn_subprocess("breast_cancer", "nuts", seed, timeout_s);
        let metrics = m.evaluate_predictive(&r.draws);
        let (fn_rhat, fn_ess) =
            compute_fn_rhat_ess_opt(r.chains.as_deref(), 20.min(m.x_test.len()), |d, i| {
                m.forward_prob(d, &m.x_test[i])
            });
        rows.push(NnBenchRow {
            model: "breast_cancer_bnn".to_owned(),
            method: "Plain_NUTS".to_owned(),
            exec_s: r.exec_s,
            evals: r.evals,
            n_div: Some(r.n_div),
            metrics,
            fn_rhat: Some(fn_rhat),
            fn_ess: Some(fn_ess),
            fn_ess_per_s: Some(fn_ess / r.exec_s.max(1e-6)),
            details: r.details,
        });
    }

    // 3. L-BFGS MAP + 4. Diagonal Laplace
    eprintln!("[run] breast_cancer_bnn -> LBFGS_MAP & Laplace_Diag...");
    {
        let mut rng = BaselineRng::new(seed + 17);
        let x0: Vec<f64> = (0..map_dim).map(|_| 0.2 * rng.normal()).collect();
        let t0 = Instant::now();
        let (x_map, lp_map, map_evals) = lbfgs_maximize(
            &x0,
            |w, g| m.map_log_density_grad(w, g, prior_sigma),
            400,
            1e-4,
        );
        let map_s = t0.elapsed().as_secs_f64();
        let map_metrics = m.evaluate_predictive(std::slice::from_ref(&x_map));
        rows.push(NnBenchRow {
            model: "breast_cancer_map".to_owned(),
            method: "LBFGS_MAP".to_owned(),
            exec_s: map_s,
            evals: map_evals,
            n_div: None,
            metrics: map_metrics,
            fn_rhat: None,
            fn_ess: None,
            fn_ess_per_s: None,
            details: format!("lp_map={lp_map:.1}"),
        });

        let t_lap = Instant::now();
        let prec = m.fisher_diag(&x_map, prior_sigma);
        let lap_draws = sample_diagonal_laplace(&x_map, &prec, 200, seed + 31);
        let lap_s = map_s + t_lap.elapsed().as_secs_f64();
        let lap_metrics = m.evaluate_predictive(&lap_draws);
        rows.push(NnBenchRow {
            model: "breast_cancer_lap".to_owned(),
            method: "Laplace_Diag".to_owned(),
            exec_s: lap_s,
            evals: map_evals + m.x_train.len() as u64,
            n_div: None,
            metrics: lap_metrics,
            fn_rhat: None,
            fn_ess: None,
            fn_ess_per_s: None,
            details: "draws=200".to_owned(),
        });
    }

    // 5. 5-member Deep Ensemble
    eprintln!("[run] breast_cancer_bnn -> Deep_Ens_5...");
    {
        let t0 = Instant::now();
        let (members, ens_evals) = train_deep_ensemble(
            map_dim,
            5,
            0.2,
            seed + 203,
            |w, g| m.map_log_density_grad(w, g, prior_sigma),
            400,
        );
        let ens_s = t0.elapsed().as_secs_f64();
        let ens_metrics = m.evaluate_predictive(&members);
        rows.push(NnBenchRow {
            model: "breast_cancer_ens".to_owned(),
            method: "Deep_Ens_5".to_owned(),
            exec_s: ens_s,
            evals: ens_evals,
            n_div: None,
            metrics: ens_metrics,
            fn_rhat: None,
            fn_ess: None,
            fn_ess_per_s: None,
            details: "K=5".to_owned(),
        });
    }

    rows
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--worker-nn") {
        let model = args.get(pos + 1).map(String::as_str).unwrap_or("");
        let method = args.get(pos + 2).map(String::as_str).unwrap_or("");
        let seed = args
            .get(pos + 3)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(42);
        match run_nn_worker(model, method, seed) {
            Ok(out) => {
                println!(
                    "{}",
                    serde_json::to_string(&out).expect("serialize worker output")
                );
                return;
            }
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(2);
            }
        }
    }
    let nn_only = args.iter().any(|a| a == "--nn-only");
    let seed = 42_u64;
    let timeout_s = 45_u64;
    let nn_timeout_s = 60_u64;
    let mut results = Vec::new();
    if !nn_only {
        // 1. Few-group Multilevel Normal (J = 4)
        {
            let m = Arc::new(FewGroupMultilevel::new());
            let dim = m.dim();
            let (ex_mean, ex_sd) = m.exact_moments();
            eprintln!(
                "[truth] few_group_multilevel_J4 exact mu={:.4}({:.4}) log_tau={:.4}({:.4})",
                ex_mean[0], ex_sd[0], ex_mean[1], ex_sd[1]
            );
            let f: LogProbGradFn = Arc::new(move |x, g| m.log_density_grad(x, g));
            for mut r in [
                run_vnext("few_group_multilevel_J4", dim, Arc::clone(&f), seed),
                run_v02(
                    "few_group_multilevel_J4",
                    dim,
                    Arc::clone(&f),
                    seed,
                    timeout_s,
                ),
                run_plain_nuts(
                    "few_group_multilevel_J4",
                    dim,
                    Arc::clone(&f),
                    seed,
                    timeout_s,
                ),
            ] {
                enrich_extra(&mut r, 1);
                results.push(r);
            }
        }

        // 2. Multilevel Ordinal Cumulative Logit (J = 5, K = 4)
        {
            let m = Arc::new(MultilevelOrdinal::new());
            let dim = m.dim();
            let f: LogProbGradFn = Arc::new(move |x, g| m.log_density_grad(x, g));
            for r in [
                run_vnext("multilevel_ordinal_J5_K4", dim, Arc::clone(&f), seed),
                run_v02(
                    "multilevel_ordinal_J5_K4",
                    dim,
                    Arc::clone(&f),
                    seed,
                    timeout_s,
                ),
                run_plain_nuts(
                    "multilevel_ordinal_J5_K4",
                    dim,
                    Arc::clone(&f),
                    seed,
                    timeout_s,
                ),
            ] {
                results.push(r);
            }
        }

        // 3. hmetad Crossed SDT
        {
            let m = Arc::new(HmetadCrossedSdt::new());
            let dim = m.dim();
            let f: LogProbGradFn = Arc::new(move |x, g| m.log_density_grad(x, g));
            for mut r in [
                run_vnext("hmetad_crossed_sdt", dim, Arc::clone(&f), seed),
                run_v02("hmetad_crossed_sdt", dim, Arc::clone(&f), seed, timeout_s),
                run_plain_nuts("hmetad_crossed_sdt", dim, Arc::clone(&f), seed, timeout_s),
            ] {
                enrich_extra(&mut r, 3);
                results.push(r);
            }
        }

        // 4. GP Lengthscale Funnel (uncollapsed brms-style)
        {
            let m = Arc::new(GpLengthscaleFunnel::new());
            let dim = m.dim();
            let f: LogProbGradFn = Arc::new(move |x, g| m.log_density_grad(x, g));
            for r in [
                run_vnext("gp_lengthscale_funnel", dim, Arc::clone(&f), seed),
                run_v02(
                    "gp_lengthscale_funnel",
                    dim,
                    Arc::clone(&f),
                    seed,
                    timeout_s,
                ),
                run_plain_nuts(
                    "gp_lengthscale_funnel",
                    dim,
                    Arc::clone(&f),
                    seed,
                    timeout_s,
                ),
            ] {
                results.push(r);
            }
        }

        // 5. BNN 2-layer XOR / Moons (d = 28)
        {
            let m = Arc::new(Bnn2LayerMoons::new());
            let dim = m.dim();
            let f: LogProbGradFn = Arc::new(move |x, g| m.log_density_grad(x, g));
            for mut r in [
                run_vnext_moons_quotient("bnn_2layer_xor_moons", dim, Arc::clone(&f), seed),
                run_v02("bnn_2layer_xor_moons", dim, Arc::clone(&f), seed, timeout_s),
                run_plain_nuts("bnn_2layer_xor_moons", dim, Arc::clone(&f), seed, timeout_s),
            ] {
                enrich_extra(&mut r, 5);
                results.push(r);
            }
        }
    }

    if !nn_only {
        println!("\n=== FRIENDS BENCHMARK SCOREBOARD ===");
        println!(
            "{:<26} {:<14} {:>7} {:>9} {:>5} {:>7} {:>8} {:>8}  Details",
            "Model", "Method", "Time(s)", "Evals", "Div", "MaxRhat", "MinESS", "ESS/s"
        );
        println!("{}", "-".repeat(115));
        for r in &results {
            println!(
                "{:<26} {:<14} {:>7.3} {:>9} {:>5} {:>7.3} {:>8.1} {:>8.1}  {}",
                r.model,
                r.method,
                r.exec_s,
                r.evals,
                r.n_div,
                r.max_rhat,
                r.min_ess,
                r.ess_per_s,
                r.extra.trim()
            );
        }
    }

    let mut nn_rows = Vec::new();
    nn_rows.extend(run_digits_suite(seed, nn_timeout_s));
    nn_rows.extend(run_breast_cancer_suite(seed, nn_timeout_s));

    println!("\n=== REAL NEURAL NETWORK BENCHMARKS (FUNCTION-SPACE & PREDICTIVE) ===");
    println!(
        "{:<20} {:<14} {:>7} {:>9} {:>5} {:>7} {:>7} {:>8} {:>7} {:>7} {:>7} {:>8}  Details",
        "Model",
        "Method",
        "Time(s)",
        "Evals",
        "Div",
        "Acc(%)",
        "NLL",
        "ELPD",
        "ECE",
        "FnRhat",
        "FnESS",
        "FnESS/s"
    );
    println!("{}", "-".repeat(140));
    for r in &nn_rows {
        let div_str = r.n_div.map_or_else(|| "-".to_owned(), |d| d.to_string());
        let rhat_str = r
            .fn_rhat
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.3}"));
        let ess_str = r
            .fn_ess
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.1}"));
        let ess_s_str = r
            .fn_ess_per_s
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.1}"));
        println!(
            "{:<20} {:<14} {:>7.3} {:>9} {:>5} {:>7.2} {:>7.4} {:>8.2} {:>7.4} {:>7} {:>7} {:>8}  {}",
            r.model,
            r.method,
            r.exec_s,
            r.evals,
            div_str,
            r.metrics.accuracy_pct,
            r.metrics.mean_nll,
            r.metrics.total_elpd,
            r.metrics.ece_10bin,
            rhat_str,
            ess_str,
            ess_s_str,
            r.details.trim()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fn_rhat_four_separated_chains_and_none_unavailable() {
        let chains: Vec<Vec<Vec<f64>>> = (0..4)
            .map(|c| {
                (0..40)
                    .map(|i| vec![(c as f64) * 10.0 + ((i % 2) as f64) * 0.01])
                    .collect()
            })
            .collect();
        let (fn_rhat, fn_ess) = compute_fn_rhat_ess_opt(Some(&chains), 1, |d, _| d[0]);
        assert!(
            fn_rhat > 2.0,
            "four separated chains should yield high FnRhat (> 2.0), got {fn_rhat}"
        );
        assert!(fn_ess.is_finite());

        let (none_rhat, none_ess) = compute_fn_rhat_ess_opt(None, 2, |d, _| d[0]);
        assert!(
            none_rhat.is_nan(),
            "None chain metadata should report NaN FnRhat, got {none_rhat}"
        );
        assert!(
            none_ess.is_nan(),
            "None chain metadata should report NaN FnESS, got {none_ess}"
        );
    }

    #[test]
    fn moons_quotient_none_chains_yields_nan_fn_diagnostics() {
        // Pooled draws with no real chains: no fabricated chains, NaN
        // chain/Fn diagnostics, pooled draws kept for predictive metrics.
        let dim = Bnn2LayerMoons::new().dim();
        let draws: Vec<Vec<f64>> = (0..40)
            .map(|i| {
                (0..dim)
                    .map(|j| 0.3 * ((i * 17 + j * 7) as f64).sin())
                    .collect()
            })
            .collect();
        let r = QuotientRun {
            exec_s: 1.0,
            evals: 400,
            n_div: 0,
            details: "readout=ImportanceSampling; chains=None".to_owned(),
            draws: draws.clone(),
            chains: None,
        };
        let mut result = moons_result_from_quotient("bnn_2layer_xor_moons", dim, r);
        assert!(
            result.chains.is_empty(),
            "chains=None must not fabricate chains, got {} chains",
            result.chains.len()
        );
        assert_eq!(result.draws, draws);
        assert!(result.max_rhat.is_nan(), "MaxRhat must be NaN without chains");
        assert!(result.min_ess.is_nan(), "MinESS must be NaN without chains");
        enrich_extra(&mut result, 5);
        assert!(
            result.extra.contains("elpd="),
            "pooled predictive metrics must be kept: {}",
            result.extra
        );
        assert!(
            result.extra.contains("fn_rhat=NaN"),
            "FnRhat must be NaN without chains: {}",
            result.extra
        );
        assert!(
            result.extra.contains("fn_ess=NaN"),
            "FnESS must be NaN without chains: {}",
            result.extra
        );
    }

    #[test]
    fn fn_rhat_propagates_nan_from_constant_first_prediction() {
        let chains: Vec<Vec<Vec<f64>>> = (0..4)
            .map(|c| {
                (0..40)
                    .map(|i| vec![0.5, (c as f64) * 0.1 + (i as f64) * 0.05])
                    .collect()
            })
            .collect();
        let (fn_rhat, fn_ess) = compute_fn_rhat_ess(&chains, 2, |d, pt_idx| d[pt_idx]);
        assert!(
            fn_rhat.is_nan(),
            "constant first prediction must propagate NaN aggregate FnRhat, got {fn_rhat}"
        );
        assert!(
            fn_ess == 0.0 || fn_ess.is_nan(),
            "constant first prediction should yield 0 or NaN FnESS, got {fn_ess}"
        );
    }

    #[test]
    fn hard_timeout_kills_slow_subprocess() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "sleep 10"]);
        let t0 = Instant::now();
        let res = run_command_with_hard_timeout(cmd, Duration::from_millis(120));
        let elapsed = t0.elapsed().as_secs_f64();
        assert!(
            matches!(res, Ok(None)),
            "expected Ok(None) timeout, got {res:?}"
        );
        assert!(
            elapsed < 2.0,
            "hard timeout should kill subprocess promptly, took {elapsed:.2}s"
        );
    }
}
