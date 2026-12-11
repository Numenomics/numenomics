#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use friends_benchmark::models::{
    Bnn2LayerMoons, FewGroupMultilevel, GpLengthscaleFunnel, HmetadCrossedSdt, MultilevelOrdinal,
    sigmoid,
};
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
use numenomics_vnext::target::FnTarget;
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
    chains: Vec<Vec<Vec<f64>>>,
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

fn run_plain_nuts(name: &str, dim: usize, func: LogProbGradFn, seed: u64, timeout_s: u64) -> RunResult {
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

fn extract_oracle_result(
    name: &str,
    method: &str,
    dim: usize,
    oracle: Arc<FnOracle>,
    rx: mpsc::Receiver<(Result<numenomics_core::result::InferenceResult, String>, f64)>,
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
                            .map(|d| (0..dim).map(|p| data.get(d, c, p).unwrap_or(f64::NAN)).collect())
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
        res.diagnostics.n_evals, res.diagnostics.divergences, out.is_completed()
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
        chains,
    }
}

fn enrich_extra(r: &mut RunResult, model_id: usize) {
    if r.chains.is_empty() {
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
            let c_logm0: Vec<Vec<f64>> = r.chains.iter().map(|c| c.iter().map(|d| d[14]).collect()).collect();
            let ess_m0 = bulk_ess(&c_logm0);
            r.extra = format!("{} low_d_logM_ess={:.1}", r.extra, ess_m0);
        }
        5 => {
            let m = Bnn2LayerMoons::new();
            let flat: Vec<Vec<f64>> = r.chains.iter().flatten().cloned().collect();
            let (elpd, brier) = m.test_metrics(&flat);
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

fn main() {
    let seed = 42_u64;
    let timeout_s = 45_u64;
    let mut results = Vec::new();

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
            run_v02("few_group_multilevel_J4", dim, Arc::clone(&f), seed, timeout_s),
            run_plain_nuts("few_group_multilevel_J4", dim, Arc::clone(&f), seed, timeout_s),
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
            run_v02("multilevel_ordinal_J5_K4", dim, Arc::clone(&f), seed, timeout_s),
            run_plain_nuts("multilevel_ordinal_J5_K4", dim, Arc::clone(&f), seed, timeout_s),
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
            run_v02("gp_lengthscale_funnel", dim, Arc::clone(&f), seed, timeout_s),
            run_plain_nuts("gp_lengthscale_funnel", dim, Arc::clone(&f), seed, timeout_s),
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
            run_vnext("bnn_2layer_xor_moons", dim, Arc::clone(&f), seed),
            run_v02("bnn_2layer_xor_moons", dim, Arc::clone(&f), seed, timeout_s),
            run_plain_nuts("bnn_2layer_xor_moons", dim, Arc::clone(&f), seed, timeout_s),
        ] {
            enrich_extra(&mut r, 5);
            results.push(r);
        }
    }

    println!("\n=== FRIENDS BENCHMARK SCOREBOARD ===");
    println!(
        "{:<26} {:<14} {:>7} {:>9} {:>5} {:>7} {:>8} {:>8}  {}",
        "Model", "Method", "Time(s)", "Evals", "Div", "MaxRhat", "MinESS", "ESS/s", "Details"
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
