#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

use std::env;
use std::f64::consts::PI;
use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, NormalizationProvenance,
    OracleDescriptor, OracleError, OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_engine::{CascadeConfig, run_cascade_parallel};
use numenomics_ir::graph::{
    Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind,
};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_ir::stan_mir::lift_stan_mir;
use numenomics_vnext::laws::RequestedTier;
use numenomics_vnext::target::FnTarget;
use numenomics_vnext::types::{ClaimKind, ModelInput};
use numenomics_vnext::{HardwareProfile, UserContract, infer};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Input / Output Schemas
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct BirthdaysInput {
    n: usize,
    m: usize,
    phi: Vec<f64>,
    y: Vec<f64>,
    lam: Vec<f64>,
}

#[derive(Deserialize)]
struct MotorcycleInput {
    n: usize,
    m_f: usize,
    m_g: usize,
    phi_f: Vec<f64>,
    lam_f: Vec<f64>,
    phi_g: Vec<f64>,
    lam_g: Vec<f64>,
    y: Vec<f64>,
}

#[derive(Deserialize)]
struct DdmInput {
    n_person: usize,
    n_trials: usize,
    data_json: String,
    ddm_mir: String,
    ddm_info: String,
}

#[derive(Deserialize)]
struct BakeoffInputs {
    ill_cond_prec: Vec<f64>,
    birthdays: BirthdaysInput,
    motorcycle: MotorcycleInput,
    ddm: DdmInput,
}

#[derive(Serialize)]
struct ClaimSummary {
    kind: String,
    tier: String,
    value: f64,
    interval: Option<(f64, f64)>,
}

#[derive(Serialize)]
struct BakeoffRun {
    target_name: String,
    method: String,
    seed: u64,
    compile_time_s: f64,
    exec_time_s: f64,
    evals: u64,
    n_divergences: u64,
    route: String,
    completed: bool,
    timed_out: bool,
    log_z_est: Option<f64>,
    vnext_rhat: Option<f64>,
    vnext_ess: Option<f64>,
    claims: Vec<ClaimSummary>,
    draws: Vec<Vec<Vec<f64>>>, // (n_chains, n_draws, dim)
}

// ---------------------------------------------------------------------------
// Generic FnOracle for Cascade v0.2
// ---------------------------------------------------------------------------

type LogProbGradFn = Arc<dyn Fn(&[f64], &mut [f64]) -> Option<f64> + Send + Sync>;

struct FnOracle {
    name: String,
    dim: usize,
    eval_counter: Arc<AtomicU64>,
    func: LogProbGradFn,
}

struct FnEval {
    dim: usize,
    eval_counter: Arc<AtomicU64>,
    func: LogProbGradFn,
    scratch_grad: Vec<f64>,
}

impl DensityEvaluator for FnEval {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_counter.fetch_add(1, Ordering::Relaxed);
        match (self.func)(theta, &mut self.scratch_grad) {
            Some(lp) if lp.is_finite() => Ok(EvalOutcome::Finite(lp)),
            _ => Ok(EvalOutcome::OutsideSupport),
        }
    }
}

impl GradEvaluator for FnEval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_counter.fetch_add(1, Ordering::Relaxed);
        match (self.func)(theta, grad_out) {
            Some(lp) if lp.is_finite() && grad_out.iter().all(|g| g.is_finite()) => {
                Ok(EvalOutcome::Finite(lp))
            }
            _ => Ok(EvalOutcome::OutsideSupport),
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
            func: Arc::clone(&self.func),
            scratch_grad: vec![0.0; self.dim],
        })
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn colab_hw() -> HardwareProfile {
    let cores = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(2);
    HardwareProfile::multicore(1e-5, cores, 16, 1 << 16)
}

fn chunk_to_chains(flat: Vec<Vec<f64>>, n_chains: usize) -> Vec<Vec<Vec<f64>>> {
    if flat.is_empty() {
        return Vec::new();
    }
    let total = flat.len();
    if total < n_chains * 4 {
        return vec![flat];
    }
    let per_chain = total / n_chains;
    let mut chains = Vec::with_capacity(n_chains);
    for c in 0..n_chains {
        let start = c * per_chain;
        let end = start + per_chain;
        chains.push(flat[start..end].to_vec());
    }
    chains
}

fn run_with_timeout<F>(
    target_name: &str,
    method: &str,
    seed: u64,
    dim: usize,
    timeout_s: u64,
    f: F,
) -> BakeoffRun
where
    F: FnOnce() -> BakeoffRun + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    let t0 = Instant::now();
    thread::spawn(move || {
        let r = f();
        let _ = tx.send(r);
    });
    match rx.recv_timeout(Duration::from_secs(timeout_s)) {
        Ok(r) => {
            eprintln!(
                "[bakeoff]   -> {} {} seed={} time={:.2}s evals={} route={} ok={}",
                r.target_name, r.method, r.seed, r.compile_time_s + r.exec_time_s, r.evals, r.route, r.completed
            );
            r
        }
        Err(_) => {
            let elapsed = t0.elapsed().as_secs_f64();
            eprintln!(
                "[bakeoff]   -> {target_name} {method} seed={seed} TIMED OUT after {elapsed:.1}s"
            );
            BakeoffRun {
                target_name: target_name.to_owned(),
                method: method.to_owned(),
                seed,
                compile_time_s: 0.0,
                exec_time_s: elapsed,
                evals: 0,
                n_divergences: 0,
                route: "TIMEOUT".to_owned(),
                completed: false,
                timed_out: true,
                log_z_est: None,
                vnext_rhat: None,
                vnext_ess: None,
                claims: Vec::new(),
                draws: vec![vec![vec![f64::NAN; dim]; 8]; 4],
            }
        }
    }
}

fn run_v02(
    oracle: Arc<FnOracle>,
    seed: u64,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    timeout_s: u64,
) -> BakeoffRun {
    let target_name = oracle.name.clone();
    let dim = oracle.dim;
    oracle.eval_counter.store(0, Ordering::Relaxed);
    let oracle_bg = Arc::clone(&oracle);

    let (tx, rx) = mpsc::channel();
    let t0 = Instant::now();
    thread::spawn(move || {
        let device = ExecutionDevice::cpu();
        let plan = InferencePlan::nuts(n_chains, n_warmup, n_draws, seed);
        let cfg = CascadeConfig::default();
        let prep = plan.prepare_parallel(oracle_bg.as_ref(), &device);
        let res = prep
            .map_err(|e| format!("{e:?}"))
            .and_then(|p| run_cascade_parallel(p, &cfg).map_err(|e| format!("{e:?}")));
        let elapsed = t0.elapsed().as_secs_f64();
        let _ = tx.send((res, elapsed));
    });

    match rx.recv_timeout(Duration::from_secs(timeout_s)) {
        Ok((Ok(out), exec_time_s)) => {
            let evals = oracle.eval_counter.load(Ordering::Relaxed);
            let mut draws_out = vec![vec![vec![0.0; dim]; n_draws]; n_chains];
            let mut n_div = 0_u64;
            if let ResultPayload::ChainDraws { data, diagnostics } = out.result.payload() {
                n_div = diagnostics.n_divergent;
                for c in 0..n_chains {
                    for d in 0..n_draws {
                        for p in 0..dim {
                            draws_out[c][d][p] = data.get(d, c, p).unwrap_or(f64::NAN);
                        }
                    }
                }
            }
            BakeoffRun {
                target_name,
                method: "Cascade_v02_Rust".to_owned(),
                seed,
                compile_time_s: 0.0,
                exec_time_s,
                evals,
                n_divergences: n_div,
                route: "CascadeV02".to_owned(),
                completed: true,
                timed_out: false,
                log_z_est: None,
                vnext_rhat: None,
                vnext_ess: None,
                claims: Vec::new(),
                draws: draws_out,
            }
        }
        Ok((Err(_), _)) | Err(_) => {
            let timed_out = t0.elapsed().as_secs() >= timeout_s;
            BakeoffRun {
                target_name,
                method: "Cascade_v02_Rust".to_owned(),
                seed,
                compile_time_s: 0.0,
                exec_time_s: t0.elapsed().as_secs_f64().min(timeout_s as f64),
                evals: oracle.eval_counter.load(Ordering::Relaxed),
                n_divergences: 0,
                route: "CascadeV02".to_owned(),
                completed: false,
                timed_out,
                log_z_est: None,
                vnext_rhat: None,
                vnext_ess: None,
                claims: Vec::new(),
                draws: vec![vec![vec![f64::NAN; dim]; 8]; n_chains],
            }
        }
    }
}

fn run_vnext_opaque(
    name: &str,
    dim: usize,
    seed: u64,
    exact_norm: bool,
    func: LogProbGradFn,
) -> BakeoffRun {
    let hw = colab_hw();
    let contract = UserContract {
        seed,
        ..UserContract::default()
    };
    let f_lp = Arc::clone(&func);
    let f_gr = Arc::clone(&func);
    let evals = Arc::new(AtomicU64::new(0));
    let ev1 = Arc::clone(&evals);
    let ev2 = Arc::clone(&evals);

    let mut target = FnTarget::new(
        dim,
        move |x: &[f64]| {
            use std::cell::RefCell;
            thread_local! {
                static SCRATCH_G: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
            }
            ev1.fetch_add(1, Ordering::Relaxed);
            SCRATCH_G.with(|cell| {
                let mut g = cell.borrow_mut();
                if g.len() != x.len() {
                    g.resize(x.len(), 0.0);
                } else {
                    g.fill(0.0);
                }
                f_lp(x, &mut g).unwrap_or(f64::NEG_INFINITY)
            })
        },
        move |x: &[f64], g: &mut [f64]| {
            ev2.fetch_add(1, Ordering::Relaxed);
            f_gr(x, g).unwrap_or(f64::NEG_INFINITY)
        },
    );
    if exact_norm {
        target = target.with_normalization(NormalizationProvenance::Exact);
    }

    let input = ModelInput::Opaque(Arc::new(target));
    let t0 = Instant::now();
    let out = infer(&input, &hw, &contract).expect("vnext infer");
    let exec_time_s = t0.elapsed().as_secs_f64();
    let completed = out.is_completed();
    let res = out.result();

    let log_z_est = res.claim(ClaimKind::Evidence).map(|c| c.value);
    let claims = res
        .claims
        .iter()
        .map(|c| ClaimSummary {
            kind: format!("{:?}", c.kind),
            tier: format!("{:?}", c.tier),
            value: c.value,
            interval: c.interval,
        })
        .collect();

    BakeoffRun {
        target_name: name.to_owned(),
        method: "Cascade_vNext".to_owned(),
        seed,
        compile_time_s: 0.0,
        exec_time_s,
        evals: res.diagnostics.n_evals.max(evals.load(Ordering::Relaxed)),
        n_divergences: res.diagnostics.divergences,
        route: format!("{:?}", res.route),
        completed,
        timed_out: false,
        log_z_est,
        vnext_rhat: res.diagnostics.rhat,
        vnext_ess: res.diagnostics.ess,
        claims,
        draws: chunk_to_chains(res.draws.clone(), 4),
    }
}

// ---------------------------------------------------------------------------
// 1. Eight Schools (Centered)
// ---------------------------------------------------------------------------

const ES_Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
const ES_S: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];

fn eight_schools_fn() -> LogProbGradFn {
    Arc::new(|x: &[f64], g: &mut [f64]| {
        let mu = x[0];
        let ltau = x[1].clamp(-20.0, 20.0);
        let tau = ltau.exp();
        let inv_tau2 = 1.0 / (tau * tau);

        let mut lp = -0.5 * (mu / 5.0).powi(2);
        lp += -(1.0 + (tau / 5.0).powi(2)).ln() + ltau;

        let mut g_mu = -mu / 25.0;
        let mut g_ltau = 1.0 - (2.0 * (tau / 5.0).powi(2)) / (1.0 + (tau / 5.0).powi(2));

        for i in 0..8 {
            let th = x[2 + i];
            let diff = th - mu;
            lp += -0.5 * diff * diff * inv_tau2 - ltau;
            let s2 = ES_S[i] * ES_S[i];
            let dy = ES_Y[i] - th;
            lp += -0.5 * dy * dy / s2;

            g_mu += diff * inv_tau2;
            g_ltau += diff * diff * inv_tau2 - 1.0;
            g[2 + i] = -diff * inv_tau2 + dy / s2;
        }
        g[0] = g_mu;
        g[1] = if x[1].abs() > 20.0 { 0.0 } else { g_ltau };
        Some(lp)
    })
}

fn eight_schools_graph() -> FactorGraph {
    let mut g = FactorGraph::new();
    let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let tau = g
        .add_block(
            "tau",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    g.add_factor(
        "mu_prior",
        FactorKind::Normal,
        &[g.var(mu, 0), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    g.add_factor(
        "tau_prior",
        FactorKind::StudentT,
        &[g.var(tau, 0), Expr::c(1.0), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    for j in 0..8 {
        let sd = (Expr::c(ES_S[j] * ES_S[j]) + g.var(tau, 0).square()).sqrt();
        g.add_factor(
            format!("y[{j}]"),
            FactorKind::Normal,
            &[Expr::c(ES_Y[j]), g.var(mu, 0), sd],
        )
        .unwrap();
    }
    g
}

fn run_eight_schools_vnext(seed: u64) -> BakeoffRun {
    let hw = colab_hw();
    let contract = UserContract {
        target_tier: RequestedTier::T1,
        certified_scope: numenomics_vnext::CertifiedScope::BoxConditional,
        seed,
        ..UserContract::default()
    };
    let tc = Instant::now();
    let graph = eight_schools_graph();
    let input = ModelInput::from_graph(&graph, contract.memory_bytes).expect("es graph");
    let compile_time_s = tc.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let out = infer(&input, &hw, &contract).expect("es infer");
    let exec_time_s = t0.elapsed().as_secs_f64();
    let completed = out.is_completed();
    let res = out.result();

    // Exact conjugate back-sampling of theta_0..theta_7 | mu, tau, y
    // Note: numenomics-ir may collapse `mu` analytically, so `full_draws` has [mu, log_tau].
    let draws_2d = if res.full_draws.is_empty() {
        &res.draws
    } else {
        &res.full_draws
    };
    let mut rng = Substream::new(seed, PhaseDomain::Production, 99, 0);
    let mut full10 = Vec::with_capacity(draws_2d.len());
    for d in draws_2d {
        let mu = d[0];
        let ltau = d[1].clamp(-20.0, 20.0);
        let tau = ltau.exp();
        let tau2 = tau * tau;
        let mut row = Vec::with_capacity(10);
        row.push(mu);
        row.push(ltau); // python transform_draws will exp() col 1 -> tau, matching v0.2!
        for i in 0..8 {
            let s2 = ES_S[i] * ES_S[i];
            let v_i = 1.0 / (1.0 / s2 + 1.0 / tau2);
            let m_i = v_i * (ES_Y[i] / s2 + mu / tau2);
            row.push(m_i + v_i.sqrt() * rng.normal_f64());
        }
        full10.push(row);
    }

    let log_z_est = res.claim(ClaimKind::Evidence).map(|c| c.value);
    let claims = res
        .claims
        .iter()
        .map(|c| ClaimSummary {
            kind: format!("{:?}", c.kind),
            tier: format!("{:?}", c.tier),
            value: c.value,
            interval: c.interval,
        })
        .collect();

    BakeoffRun {
        target_name: "eight_schools_centered".to_owned(),
        method: "Cascade_vNext".to_owned(),
        seed,
        compile_time_s,
        exec_time_s,
        evals: res.diagnostics.n_evals,
        n_divergences: res.diagnostics.divergences,
        route: format!("{:?}", res.route),
        completed,
        timed_out: false,
        log_z_est,
        vnext_rhat: res.diagnostics.rhat,
        vnext_ess: res.diagnostics.ess,
        claims,
        draws: chunk_to_chains(full10, 4),
    }
}

// ---------------------------------------------------------------------------
// 2. Rosenbrock 20D
// ---------------------------------------------------------------------------

fn rosenbrock_20d_fn() -> LogProbGradFn {
    let b = 10.0_f64;
    Arc::new(move |x: &[f64], g: &mut [f64]| {
        let mut lp = 0.0;
        for k in 0..10 {
            let xe = x[2 * k];
            let xo = x[2 * k + 1];
            let r = xo - xe * xe;
            lp += -0.5 * xe * xe - b * r * r;
            g[2 * k] = -xe + 4.0 * b * r * xe;
            g[2 * k + 1] = -2.0 * b * r;
        }
        Some(lp)
    })
}

// ---------------------------------------------------------------------------
// 3. Ill-Conditioned Gaussian 100D
// ---------------------------------------------------------------------------

fn ill_cond_100d_fn(prec_flat: Vec<f64>) -> LogProbGradFn {
    let dim = 100;
    let prec = Arc::new(prec_flat);
    Arc::new(move |x: &[f64], g: &mut [f64]| {
        let mut lp = 0.0;
        for i in 0..dim {
            let row = &prec[i * dim..(i + 1) * dim];
            let mut dot = 0.0;
            for j in 0..dim {
                dot += row[j] * x[j];
            }
            g[i] = -dot;
            lp += -0.5 * x[i] * dot;
        }
        Some(lp)
    })
}

// ---------------------------------------------------------------------------
// 4. Bimodal Separated 20D
// ---------------------------------------------------------------------------

fn bimodal_20d_fn() -> LogProbGradFn {
    let dim = 20;
    let w0 = 0.7_f64;
    let w1 = 0.3_f64;
    let lw0 = w0.ln();
    let lw1 = w1.ln();
    let c = -0.5 * (dim as f64) * (2.0 * PI).ln();
    Arc::new(move |x: &[f64], g: &mut [f64]| {
        let mut rest = 0.0;
        for i in 1..dim {
            rest += x[i] * x[i];
            g[i] = -x[i];
        }
        let lp0 = lw0 + c - 0.5 * ((x[0] + 4.0).powi(2) + rest);
        let lp1 = lw1 + c - 0.5 * ((x[0] - 4.0).powi(2) + rest);
        let m = lp0.max(lp1);
        let e0 = (lp0 - m).exp();
        let e1 = (lp1 - m).exp();
        let sum_e = e0 + e1;
        let p0 = e0 / sum_e;
        let p1 = e1 / sum_e;
        g[0] = -p0 * (x[0] + 4.0) - p1 * (x[0] - 4.0);
        Some(m + sum_e.ln())
    })
}

// ---------------------------------------------------------------------------
// 5. Birthdays Additive GP (N=3650, K=120, raw dim 127 -> IR collapsed 7)
// ---------------------------------------------------------------------------

fn birthdays_graph(inp: &BirthdaysInput) -> FactorGraph {
    let k_tot = 3 * inp.m;
    let mut graph = FactorGraph::new();
    let log_sig = graph
        .add_block("log_sig", VarType::Continuous, &[], false)
        .unwrap();
    let hyp = graph
        .add_block("hyp", VarType::Continuous, &[6], false)
        .unwrap();
    let w = graph
        .add_block("w", VarType::Continuous, &[k_tot], false)
        .unwrap();

    graph
        .add_factor(
            "log_sig_prior",
            FactorKind::Normal,
            &[graph.var(log_sig, 0), Expr::c(-1.0), Expr::c(1.0)],
        )
        .unwrap();
    for i in 0..6 {
        graph
            .add_factor(
                format!("hyp_prior[{i}]"),
                FactorKind::StdNormal,
                &[graph.var(hyp, i)],
            )
            .unwrap();
    }
    let sqrt_2pi = (2.0 * PI).sqrt();
    for c in 0..3 {
        let a = graph.var(hyp, 2 * c).exp();
        let l = graph.var(hyp, 2 * c + 1).exp();
        for j in 0..inp.m {
            let k = c * inp.m + j;
            let lam = inp.lam[k];
            let s2 = a.clone().square()
                * Expr::c(sqrt_2pi)
                * l.clone()
                * (Expr::c(-0.5 * lam) * l.clone().square()).exp()
                + Expr::c(1e-10);
            graph
                .add_factor(
                    format!("w_prior[{k}]"),
                    FactorKind::Normal,
                    &[graph.var(w, k), Expr::c(0.0), s2.sqrt()],
                )
                .unwrap();
        }
    }
    let mut args: Vec<Expr> = (0..k_tot).map(|k| graph.var(w, k)).collect();
    args.push(graph.var(log_sig, 0).exp());
    let spec = LinearGaussianSpec {
        y: inp.y.clone(),
        design: inp.phi.clone(),
        n: inp.n,
        p: k_tot,
        offset: OffsetKind::None,
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    graph
        .add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();
    graph
}

fn birthdays_raw_fn(inp: &BirthdaysInput) -> LogProbGradFn {
    let n = inp.n;
    let m = inp.m;
    let k_tot = 3 * m;
    let phi = Arc::new(inp.phi.clone());
    let y = Arc::new(inp.y.clone());
    let lam = Arc::new(inp.lam.clone());
    let sqrt_2pi = (2.0 * PI).sqrt();

    Arc::new(move |theta: &[f64], grad: &mut [f64]| {
        grad.fill(0.0);
        let log_sig_raw = theta[0];
        let log_sig = log_sig_raw.clamp(-6.0, 4.0);
        let sig = log_sig.exp();
        let inv_sig2 = 1.0 / (sig * sig);

        let mut s = vec![0.0; k_tot];
        let mut ds_da = vec![0.0; k_tot];
        let mut ds_dl = vec![0.0; k_tot];
        for c in 0..3 {
            let la = theta[1 + 2 * c].clamp(-6.0, 4.0);
            let ll = theta[1 + 2 * c + 1].clamp(-6.0, 4.0);
            let a = la.exp();
            let l = ll.exp();
            for j in 0..m {
                let k = c * m + j;
                let lk = lam[k];
                let sp = a * a * sqrt_2pi * l * (-0.5 * l * l * lk).exp();
                let sk = (sp + 1e-10).sqrt();
                s[k] = sk;
                // ds/d(log_a) = sp / sk
                ds_da[k] = if theta[1 + 2 * c].abs() > 6.0 { 0.0 } else { sp / sk };
                // ds/d(log_l) = 0.5 * sp * (1 - l^2 * lam) / sk
                ds_dl[k] = if theta[1 + 2 * c + 1].abs() > 6.0 {
                    0.0
                } else {
                    0.5 * sp * (1.0 - l * l * lk) / sk
                };
            }
        }

        let z = &theta[7..7 + k_tot];
        let mut sz = vec![0.0; k_tot];
        for k in 0..k_tot {
            sz[k] = s[k] * z[k];
        }

        let mut lp = 0.0;
        let mut g_lsig = 0.0;
        let mut g_sz = vec![0.0; k_tot];

        for r in 0..n {
            let row = &phi[r * k_tot..(r + 1) * k_tot];
            let mut f_r = 0.0;
            for k in 0..k_tot {
                f_r += row[k] * sz[k];
            }
            let res = y[r] - f_r;
            let r2_inv = res * res * inv_sig2;
            lp += -0.5 * r2_inv - log_sig;
            g_lsig += r2_inv - 1.0;
            let coeff = res * inv_sig2;
            for k in 0..k_tot {
                g_sz[k] += coeff * row[k];
            }
        }

        // Priors
        lp += -0.5 * (log_sig_raw + 1.0).powi(2);
        grad[0] = -(log_sig_raw + 1.0) + if log_sig_raw.abs() > 6.0 { 0.0 } else { g_lsig };
        for i in 0..6 {
            lp += -0.5 * theta[1 + i] * theta[1 + i];
            grad[1 + i] = -theta[1 + i];
        }
        for c in 0..3 {
            let mut ga = 0.0;
            let mut gl = 0.0;
            for j in 0..m {
                let k = c * m + j;
                lp += -0.5 * z[k] * z[k];
                grad[7 + k] = -z[k] + g_sz[k] * s[k];
                ga += g_sz[k] * z[k] * ds_da[k];
                gl += g_sz[k] * z[k] * ds_dl[k];
            }
            grad[1 + 2 * c] += ga;
            grad[1 + 2 * c + 1] += gl;
        }
        Some(lp)
    })
}

fn run_ir_vnext(name: &str, graph: FactorGraph, seed: u64) -> BakeoffRun {
    let hw = colab_hw();
    let contract = UserContract {
        seed,
        ..UserContract::default()
    };
    let tc = Instant::now();
    let input = ModelInput::from_graph(&graph, contract.memory_bytes).expect("ir compile");
    let compile_time_s = tc.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let out = infer(&input, &hw, &contract).expect("vnext infer");
    let exec_time_s = t0.elapsed().as_secs_f64();
    let completed = out.is_completed();
    let res = out.result();

    let draws_vec = if res.full_draws.is_empty() {
        res.draws.clone()
    } else {
        res.full_draws.clone()
    };
    let log_z_est = res.claim(ClaimKind::Evidence).map(|c| c.value);
    let claims = res
        .claims
        .iter()
        .map(|c| ClaimSummary {
            kind: format!("{:?}", c.kind),
            tier: format!("{:?}", c.tier),
            value: c.value,
            interval: c.interval,
        })
        .collect();

    BakeoffRun {
        target_name: name.to_owned(),
        method: "Cascade_vNext".to_owned(),
        seed,
        compile_time_s,
        exec_time_s,
        evals: res.diagnostics.n_evals,
        n_divergences: res.diagnostics.divergences,
        route: format!("{:?}", res.route),
        completed,
        timed_out: false,
        log_z_est,
        vnext_rhat: res.diagnostics.rhat,
        vnext_ess: res.diagnostics.ess,
        claims,
        draws: chunk_to_chains(draws_vec, 4),
    }
}

// ---------------------------------------------------------------------------
// 6. Motorcycle HSGP (N=133, M_f=20, M_g=12, raw dim 37 -> collapsed 17)
// ---------------------------------------------------------------------------

fn motorcycle_graph(inp: &MotorcycleInput) -> FactorGraph {
    let mut graph = FactorGraph::new();
    let log_af = graph.add_block("log_af", VarType::Continuous, &[], false).unwrap();
    let log_lf = graph.add_block("log_lf", VarType::Continuous, &[], false).unwrap();
    let log_ag = graph.add_block("log_ag", VarType::Continuous, &[], false).unwrap();
    let log_lg = graph.add_block("log_lg", VarType::Continuous, &[], false).unwrap();
    let mu_g = graph.add_block("mu_g", VarType::Continuous, &[], false).unwrap();
    let f = graph.add_block("f", VarType::Continuous, &[inp.m_f], false).unwrap();
    let z_g = graph.add_block("z_g", VarType::Continuous, &[inp.m_g], true).unwrap();

    graph.add_factor("p_af", FactorKind::Normal, &[graph.var(log_af, 0), Expr::c(0.0), Expr::c(1.0)]).unwrap();
    graph.add_factor("p_lf", FactorKind::Normal, &[graph.var(log_lf, 0), Expr::c(-0.7), Expr::c(1.0)]).unwrap();
    graph.add_factor("p_ag", FactorKind::Normal, &[graph.var(log_ag, 0), Expr::c(0.0), Expr::c(1.0)]).unwrap();
    graph.add_factor("p_lg", FactorKind::Normal, &[graph.var(log_lg, 0), Expr::c(-0.5), Expr::c(1.0)]).unwrap();
    graph.add_factor("p_mug", FactorKind::Normal, &[graph.var(mu_g, 0), Expr::c(-1.0), Expr::c(1.0)]).unwrap();

    let sqrt_2pi = (2.0 * PI).sqrt();
    let af = graph.var(log_af, 0).exp();
    let lf = graph.var(log_lf, 0).exp();
    for k in 0..inp.m_f {
        let s2 = af.clone().square()
            * Expr::c(sqrt_2pi)
            * lf.clone()
            * (Expr::c(-0.5 * inp.lam_f[k]) * lf.clone().square()).exp()
            + Expr::c(1e-10);
        graph
            .add_factor(
                format!("f_prior[{k}]"),
                FactorKind::Normal,
                &[graph.var(f, k), Expr::c(0.0), s2.sqrt()],
            )
            .unwrap();
    }

    let ag = graph.var(log_ag, 0).exp();
    let lg = graph.var(log_lg, 0).exp();
    let mut sg_exprs = Vec::with_capacity(inp.m_g);
    for k in 0..inp.m_g {
        graph
            .add_factor(
                format!("zg_prior[{k}]"),
                FactorKind::StdNormal,
                &[graph.var(z_g, k)],
            )
            .unwrap();
        let s2 = ag.clone().square()
            * Expr::c(sqrt_2pi)
            * lg.clone()
            * (Expr::c(-0.5 * inp.lam_g[k]) * lg.clone().square()).exp()
            + Expr::c(1e-10);
        sg_exprs.push(s2.sqrt());
    }

    let mut args: Vec<Expr> = (0..inp.m_f).map(|k| graph.var(f, k)).collect();
    for r in 0..inp.n {
        let mut lv = graph.var(mu_g, 0);
        for k in 0..inp.m_g {
            lv = lv + Expr::c(inp.phi_g[r * inp.m_g + k]) * sg_exprs[k].clone() * graph.var(z_g, k);
        }
        // PerRowLogVariance expects log(sigma^2) = 2 * log_sig.
        args.push(lv * Expr::c(2.0));
    }

    let spec = LinearGaussianSpec {
        y: inp.y.clone(),
        design: inp.phi_f.clone(),
        n: inp.n,
        p: inp.m_f,
        offset: OffsetKind::None,
        noise: NoiseKind::PerRowLogVariance,
        hoisted: None,
    };
    graph
        .add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();
    graph
}

fn motorcycle_raw_fn(inp: &MotorcycleInput) -> LogProbGradFn {
    let n = inp.n;
    let mf = inp.m_f;
    let mg = inp.m_g;
    let phi_f = Arc::new(inp.phi_f.clone());
    let lam_f = Arc::new(inp.lam_f.clone());
    let phi_g = Arc::new(inp.phi_g.clone());
    let lam_g = Arc::new(inp.lam_g.clone());
    let y = Arc::new(inp.y.clone());
    let sqrt_2pi = (2.0 * PI).sqrt();

    Arc::new(move |theta: &[f64], grad: &mut [f64]| {
        grad.fill(0.0);
        let laf = theta[0].clamp(-6.0, 4.0);
        let llf = theta[1].clamp(-6.0, 4.0);
        let lag = theta[2].clamp(-6.0, 4.0);
        let llg = theta[3].clamp(-6.0, 4.0);
        let mu_g = theta[4];
        let af = laf.exp();
        let lf = llf.exp();
        let ag = lag.exp();
        let lg = llg.exp();

        let mut sf = vec![0.0; mf];
        let mut dsf_da = vec![0.0; mf];
        let mut dsf_dl = vec![0.0; mf];
        for k in 0..mf {
            let sp = af * af * sqrt_2pi * lf * (-0.5 * lf * lf * lam_f[k]).exp();
            let s = (sp + 1e-10).sqrt();
            sf[k] = s;
            dsf_da[k] = if theta[0].abs() > 6.0 { 0.0 } else { sp / s };
            dsf_dl[k] = if theta[1].abs() > 6.0 { 0.0 } else { 0.5 * sp * (1.0 - lf * lf * lam_f[k]) / s };
        }

        let mut sg = vec![0.0; mg];
        let mut dsg_da = vec![0.0; mg];
        let mut dsg_dl = vec![0.0; mg];
        for k in 0..mg {
            let sp = ag * ag * sqrt_2pi * lg * (-0.5 * lg * lg * lam_g[k]).exp();
            let s = (sp + 1e-10).sqrt();
            sg[k] = s;
            dsg_da[k] = if theta[2].abs() > 6.0 { 0.0 } else { sp / s };
            dsg_dl[k] = if theta[3].abs() > 6.0 { 0.0 } else { 0.5 * sp * (1.0 - lg * lg * lam_g[k]) / s };
        }

        let zf = &theta[5..5 + mf];
        let zg = &theta[5 + mf..5 + mf + mg];
        let mut sf_zf = vec![0.0; mf];
        let mut sg_zg = vec![0.0; mg];
        for k in 0..mf { sf_zf[k] = sf[k] * zf[k]; }
        for k in 0..mg { sg_zg[k] = sg[k] * zg[k]; }

        let mut lp = 0.0;
        let mut g_sfzf = vec![0.0; mf];
        let mut g_sgzg = vec![0.0; mg];
        let mut g_mug = -(mu_g + 1.0);

        for r in 0..n {
            let rf = &phi_f[r * mf..(r + 1) * mf];
            let rg = &phi_g[r * mg..(r + 1) * mg];
            let mut f_r = 0.0;
            for k in 0..mf { f_r += rf[k] * sf_zf[k]; }
            let mut lsig_r = mu_g;
            for k in 0..mg { lsig_r += rg[k] * sg_zg[k]; }
            let lsig_c = lsig_r.clamp(-8.0, 4.0);
            let sig = lsig_c.exp();
            let inv_sig2 = 1.0 / (sig * sig);
            let res = y[r] - f_r;
            let r2_inv = res * res * inv_sig2;
            lp += -0.5 * r2_inv - lsig_c;

            let coeff_f = res * inv_sig2;
            for k in 0..mf { g_sfzf[k] += coeff_f * rf[k]; }
            let g_lsig = if lsig_r < -8.0 || lsig_r > 4.0 { 0.0 } else { r2_inv - 1.0 };
            g_mug += g_lsig;
            for k in 0..mg { g_sgzg[k] += g_lsig * rg[k]; }
        }

        lp += -0.5 * (theta[0].powi(2) + (theta[1] + 0.7).powi(2) + theta[2].powi(2) + (theta[3] + 0.5).powi(2) + (mu_g + 1.0).powi(2));
        grad[0] = -theta[0];
        grad[1] = -(theta[1] + 0.7);
        grad[2] = -theta[2];
        grad[3] = -(theta[3] + 0.5);
        grad[4] = g_mug;

        for k in 0..mf {
            lp += -0.5 * zf[k] * zf[k];
            grad[5 + k] = -zf[k] + g_sfzf[k] * sf[k];
            grad[0] += g_sfzf[k] * zf[k] * dsf_da[k];
            grad[1] += g_sfzf[k] * zf[k] * dsf_dl[k];
        }
        for k in 0..mg {
            lp += -0.5 * zg[k] * zg[k];
            grad[5 + mf + k] = -zg[k] + g_sgzg[k] * sg[k];
            grad[2] += g_sgzg[k] * zg[k] * dsg_da[k];
            grad[3] += g_sgzg[k] * zg[k] * dsg_dl[k];
        }
        Some(lp)
    })
}

// ---------------------------------------------------------------------------
// 7. DDM Hierarchical (real ddm.mir L2 lift -> Girsanov + WallChart + ILT-A)
// ---------------------------------------------------------------------------

fn ddm_global_indices(names: &[String]) -> Vec<usize> {
    let wanted = [
        "alpha[1]", "alpha[2]", "alpha[3]",
        "tau[1]", "tau[2]", "tau[3]",
        "beta0",
        "beta[1]", "beta[2]", "beta[3]",
        "sigma",
    ];
    wanted
        .iter()
        .map(|w| {
            names
                .iter()
                .position(|n| n == w)
                .unwrap_or_else(|| panic!("missing {w} in {names:?}"))
        })
        .collect()
}

fn reorder_globals(draws: Vec<Vec<Vec<f64>>>, idx: &[usize]) -> Vec<Vec<Vec<f64>>> {
    draws
        .into_iter()
        .map(|chain| {
            chain
                .into_iter()
                .map(|row| idx.iter().map(|&j| row[j]).collect())
                .collect()
        })
        .collect()
}

fn run_ddm_vnext(ddm: &DdmInput, seed: u64) -> BakeoffRun {
    let hw = colab_hw();
    let contract = UserContract {
        seed,
        ..UserContract::default()
    };
    let tc = Instant::now();
    let lifted = lift_stan_mir(&ddm.ddm_mir, Some(&ddm.ddm_info), &ddm.data_json).expect("lift ddm");
    let graph = lifted.graph;
    let input = ModelInput::from_graph(&graph, contract.memory_bytes).expect("ddm compile");
    let compile_time_s = tc.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let out = infer(&input, &hw, &contract).expect("ddm infer");
    let exec_time_s = t0.elapsed().as_secs_f64();
    let completed = out.is_completed();
    let res = out.result();

    let g_idx = ddm_global_indices(&res.param_names);
    let chains = chunk_to_chains(res.draws.clone(), 4);
    let reordered = reorder_globals(chains, &g_idx);

    let log_z_est = res.claim(ClaimKind::Evidence).map(|c| c.value);
    let claims = res
        .claims
        .iter()
        .map(|c| ClaimSummary {
            kind: format!("{:?}", c.kind),
            tier: format!("{:?}", c.tier),
            value: c.value,
            interval: c.interval,
        })
        .collect();

    BakeoffRun {
        target_name: format!("ddm_hierarchical_N{}_M{}", ddm.n_person, ddm.n_trials),
        method: "Cascade_vNext".to_owned(),
        seed,
        compile_time_s,
        exec_time_s,
        evals: res.diagnostics.n_evals,
        n_divergences: res.diagnostics.divergences,
        route: format!("{:?}", res.route),
        completed,
        timed_out: false,
        log_z_est,
        vnext_rhat: res.diagnostics.rhat,
        vnext_ess: res.diagnostics.ess,
        claims,
        draws: reordered,
    }
}

fn run_ddm_v02(ddm: &DdmInput, seed: u64) -> BakeoffRun {
    let lifted = lift_stan_mir(&ddm.ddm_mir, Some(&ddm.ddm_info), &ddm.data_json).expect("lift ddm");
    let graph = Arc::new(lifted.graph);
    let names = graph.coord_names();
    let g_idx = ddm_global_indices(&names);
    let dim = graph.dim();
    let g_ref = Arc::clone(&graph);

    let oracle = Arc::new(FnOracle {
        name: format!("ddm_hierarchical_N{}_M{}", ddm.n_person, ddm.n_trials),
        dim,
        eval_counter: Arc::new(AtomicU64::new(0)),
        func: Arc::new(move |x: &[f64], grad: &mut [f64]| {
            g_ref.eval_log_density_grad(x, grad).ok()
        }),
    });

    let mut run = run_v02(oracle, seed, 4, 300, 300, 60);
    run.draws = reorder_globals(run.draws, &g_idx);
    run
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let args: Vec<String> = env::args().collect();
    let in_path = args.get(1).expect("usage: vnext_rust_bakeoff <inputs_json> <out_json> [target_filter]");
    let out_path = args.get(2).expect("usage: vnext_rust_bakeoff <inputs_json> <out_json> [target_filter]");
    let filter = args.get(3).map(String::as_str);
    let want = |name: &str| filter.is_none_or(|f| name.contains(f));

    let text = fs::read_to_string(in_path).expect("read inputs_json");
    let inputs: BakeoffInputs = serde_json::from_str(&text).expect("parse inputs_json");

    let seeds = [0_u64, 1, 2];
    let mut runs = Vec::new();
    let vnext_timeout_s = 90_u64;

    // 1. Eight Schools
    if want("eight_schools") {
        let es_fn = eight_schools_fn();
        let es_oracle = Arc::new(FnOracle {
            name: "eight_schools_centered".to_owned(),
            dim: 10,
            eval_counter: Arc::new(AtomicU64::new(0)),
            func: Arc::clone(&es_fn),
        });
        for &seed in &seeds {
            eprintln!("[bakeoff] eight_schools_centered vNext seed={seed}");
            runs.push(run_with_timeout("eight_schools_centered", "Cascade_vNext", seed, 10, vnext_timeout_s, move || {
                run_eight_schools_vnext(seed)
            }));
            eprintln!("[bakeoff] eight_schools_centered v0.2  seed={seed}");
            runs.push(run_v02(Arc::clone(&es_oracle), seed, 4, 1000, 1000, 60));
        }
    }

    // 2. Rosenbrock 20D
    if want("rosenbrock") {
        let rb_fn = rosenbrock_20d_fn();
        let rb_oracle = Arc::new(FnOracle {
            name: "rosenbrock_20d".to_owned(),
            dim: 20,
            eval_counter: Arc::new(AtomicU64::new(0)),
            func: Arc::clone(&rb_fn),
        });
        for &seed in &seeds {
            eprintln!("[bakeoff] rosenbrock_20d vNext seed={seed}");
            let f = Arc::clone(&rb_fn);
            runs.push(run_with_timeout("rosenbrock_20d", "Cascade_vNext", seed, 20, vnext_timeout_s, move || {
                run_vnext_opaque("rosenbrock_20d", 20, seed, false, f)
            }));
            eprintln!("[bakeoff] rosenbrock_20d v0.2  seed={seed}");
            runs.push(run_v02(Arc::clone(&rb_oracle), seed, 4, 1000, 1000, 60));
        }
    }

    // 3. Ill-Conditioned Gaussian 100D
    if want("ill_cond") {
        let ic_fn = ill_cond_100d_fn(inputs.ill_cond_prec.clone());
        let ic_oracle = Arc::new(FnOracle {
            name: "ill_cond_gauss_100d".to_owned(),
            dim: 100,
            eval_counter: Arc::new(AtomicU64::new(0)),
            func: Arc::clone(&ic_fn),
        });
        for &seed in &seeds {
            eprintln!("[bakeoff] ill_cond_gauss_100d vNext seed={seed}");
            let f = Arc::clone(&ic_fn);
            runs.push(run_with_timeout("ill_cond_gauss_100d", "Cascade_vNext", seed, 100, vnext_timeout_s, move || {
                run_vnext_opaque("ill_cond_gauss_100d", 100, seed, true, f)
            }));
            eprintln!("[bakeoff] ill_cond_gauss_100d v0.2  seed={seed}");
            runs.push(run_v02(Arc::clone(&ic_oracle), seed, 4, 1000, 1000, 60));
        }
    }

    // 4. Bimodal Separated 20D
    if want("bimodal") {
        let bm_fn = bimodal_20d_fn();
        let bm_oracle = Arc::new(FnOracle {
            name: "bimodal_separated_20d".to_owned(),
            dim: 20,
            eval_counter: Arc::new(AtomicU64::new(0)),
            func: Arc::clone(&bm_fn),
        });
        for &seed in &seeds {
            eprintln!("[bakeoff] bimodal_separated_20d vNext seed={seed}");
            let f = Arc::clone(&bm_fn);
            runs.push(run_with_timeout("bimodal_separated_20d", "Cascade_vNext", seed, 20, vnext_timeout_s, move || {
                run_vnext_opaque("bimodal_separated_20d", 20, seed, true, f)
            }));
            eprintln!("[bakeoff] bimodal_separated_20d v0.2  seed={seed}");
            runs.push(run_v02(Arc::clone(&bm_oracle), seed, 4, 1000, 1000, 60));
        }
    }

    // 5. Birthdays Additive GP
    if want("birthdays") {
        let bd_raw_fn = birthdays_raw_fn(&inputs.birthdays);
        let bd_dim = 7 + 3 * inputs.birthdays.m;
        let bd_oracle = Arc::new(FnOracle {
            name: "birthdays_additive_gp".to_owned(),
            dim: bd_dim,
            eval_counter: Arc::new(AtomicU64::new(0)),
            func: Arc::clone(&bd_raw_fn),
        });
        let bd_graph = birthdays_graph(&inputs.birthdays);
        for &seed in &seeds {
            eprintln!("[bakeoff] birthdays_additive_gp vNext seed={seed}");
            let g = bd_graph.clone();
            runs.push(run_with_timeout("birthdays_additive_gp", "Cascade_vNext", seed, bd_dim, vnext_timeout_s, move || {
                run_ir_vnext("birthdays_additive_gp", g, seed)
            }));
            eprintln!("[bakeoff] birthdays_additive_gp v0.2  seed={seed}");
            runs.push(run_v02(Arc::clone(&bd_oracle), seed, 4, 800, 800, 60));
        }
    }

    // 6. Motorcycle HSGP
    if want("motorcycle") {
        let mc_raw_fn = motorcycle_raw_fn(&inputs.motorcycle);
        let mc_dim = 5 + inputs.motorcycle.m_f + inputs.motorcycle.m_g;
        let mc_oracle = Arc::new(FnOracle {
            name: "motorcycle_hsgp".to_owned(),
            dim: mc_dim,
            eval_counter: Arc::new(AtomicU64::new(0)),
            func: Arc::clone(&mc_raw_fn),
        });
        let mc_graph = motorcycle_graph(&inputs.motorcycle);
        for &seed in &seeds {
            eprintln!("[bakeoff] motorcycle_hsgp vNext seed={seed}");
            let g = mc_graph.clone();
            runs.push(run_with_timeout("motorcycle_hsgp", "Cascade_vNext", seed, mc_dim, vnext_timeout_s, move || {
                run_ir_vnext("motorcycle_hsgp", g, seed)
            }));
            eprintln!("[bakeoff] motorcycle_hsgp v0.2  seed={seed}");
            runs.push(run_v02(Arc::clone(&mc_oracle), seed, 4, 800, 800, 60));
        }
    }

    // 7. DDM Hierarchical
    if want("ddm") {
        let ddm_arc = Arc::new(inputs.ddm);
        let ddm_tname = format!("ddm_hierarchical_N{}_M{}", ddm_arc.n_person, ddm_arc.n_trials);
        for &seed in &seeds {
            eprintln!("[bakeoff] ddm_hierarchical vNext seed={seed}");
            let d = Arc::clone(&ddm_arc);
            runs.push(run_with_timeout(&ddm_tname, "Cascade_vNext", seed, 11, 180, move || {
                run_ddm_vnext(&d, seed)
            }));
            eprintln!("[bakeoff] ddm_hierarchical v0.2  seed={seed}");
            runs.push(run_ddm_v02(&ddm_arc, seed));
        }
    }

    let json = serde_json::to_string(&runs).expect("serialize");
    fs::write(out_path, json).expect("write out_json");
    eprintln!("[bakeoff] wrote {} runs to {}", runs.len(), out_path);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn motorcycle_graph_matches_motorcycle_raw_fn_density_deltas() {
        let inp = MotorcycleInput {
            n: 4,
            m_f: 2,
            m_g: 2,
            y: vec![-0.4, 0.25, 0.9, -1.1],
            phi_f: vec![0.6, -0.3, 0.2, 0.5, -0.4, 0.7, 0.1, -0.8],
            lam_f: vec![0.5, 2.0],
            phi_g: vec![0.4, 0.2, -0.5, 0.3, 0.7, -0.1, -0.2, 0.6],
            lam_g: vec![0.5, 2.0],
        };
        let graph = motorcycle_graph(&inp);
        let raw_fn = motorcycle_raw_fn(&inp);
        let sqrt_2pi = (2.0 * PI).sqrt();

        // Map non-centered theta_raw = [laf, llf, lag, llg, mu_g, z_f..., z_g...]
        // to centered graph coords [laf, llf, lag, llg, mu_g, f=sf*z_f..., z_g...],
        // accounting for the Jacobian sum_k ln(sf_k).
        let eval_diff = |theta_raw: &[f64]| -> f64 {
            let af = theta_raw[0].exp();
            let lf = theta_raw[1].exp();
            let mut theta_graph = theta_raw.to_vec();
            let mut log_jac = 0.0;
            for k in 0..inp.m_f {
                let sp = af * af * sqrt_2pi * lf * (-0.5 * lf * lf * inp.lam_f[k]).exp();
                let sf = (sp + 1e-10).sqrt();
                theta_graph[5 + k] = sf * theta_raw[5 + k];
                log_jac += sf.ln();
            }
            let lp_graph = graph.eval_log_density(&theta_graph).unwrap() + log_jac;
            let mut grad = vec![0.0; theta_raw.len()];
            let lp_raw = raw_fn(theta_raw, &mut grad).unwrap();
            lp_graph - lp_raw
        };

        let base = vec![-0.2, 0.1, -0.4, 0.2, -0.8, 0.3, -0.5, 0.4, -0.2];
        let base_diff = eval_diff(&base);
        let probes = [
            vec![-0.2, 0.1, -0.4, 0.2, -1.6, 0.3, -0.5, 0.4, -0.2],
            vec![0.3, -0.4, 0.1, -0.2, 0.4, -0.7, 0.2, -0.3, 0.8],
            vec![-0.6, 0.5, -0.1, 0.3, -1.2, 0.9, 0.4, -0.6, -0.5],
        ];
        for (i, probe) in probes.iter().enumerate() {
            let delta = (eval_diff(probe) - base_diff).abs();
            assert!(
                delta < 1e-11,
                "probe {i}: motorcycle_graph vs motorcycle_raw_fn log-density delta mismatch = {delta}"
            );
        }
    }
}
