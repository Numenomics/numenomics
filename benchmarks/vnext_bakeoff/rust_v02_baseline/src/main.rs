#![allow(clippy::cast_precision_loss)]

use std::env;
use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_engine::{CascadeConfig, run_cascade_parallel};
use serde::Serialize;

#[derive(Serialize)]
struct RustBenchRun {
    target_name: String,
    seed: u64,
    exec_time_s: f64,
    evals: u64,
    n_divergences: u64,
    draws: Vec<Vec<Vec<f64>>>, // (n_chains, n_draws, dim)
}

// ---------------------------------------------------------------------------
// Generic Fn-backed Oracle for clean, zero-boilerplate targets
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

fn make_eight_schools() -> FnOracle {
    const Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    const S: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
    FnOracle {
        name: "eight_schools_centered".to_owned(),
        dim: 10,
        eval_counter: Arc::new(AtomicU64::new(0)),
        func: Arc::new(|x: &[f64], g: &mut [f64]| {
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
                let s2 = S[i] * S[i];
                let dy = Y[i] - th;
                lp += -0.5 * dy * dy / s2;

                g_mu += diff * inv_tau2;
                g_ltau += diff * diff * inv_tau2 - 1.0;
                g[2 + i] = -diff * inv_tau2 + dy / s2;
            }
            g[0] = g_mu;
            g[1] = if x[1].abs() > 20.0 { 0.0 } else { g_ltau };
            Some(lp)
        }),
    }
}

fn make_rosenbrock_20d() -> FnOracle {
    let b = 10.0_f64;
    FnOracle {
        name: "rosenbrock_20d".to_owned(),
        dim: 20,
        eval_counter: Arc::new(AtomicU64::new(0)),
        func: Arc::new(move |x: &[f64], g: &mut [f64]| {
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
        }),
    }
}

fn make_ill_cond_gauss_100d(prec_flat: Vec<f64>) -> FnOracle {
    let dim = 100;
    let prec = Arc::new(prec_flat);
    FnOracle {
        name: "ill_cond_gauss_100d".to_owned(),
        dim,
        eval_counter: Arc::new(AtomicU64::new(0)),
        func: Arc::new(move |x: &[f64], g: &mut [f64]| {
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
        }),
    }
}

fn make_bimodal_20d() -> FnOracle {
    let dim = 20;
    let w0 = 0.7_f64;
    let w1 = 0.3_f64;
    let lw0 = w0.ln();
    let lw1 = w1.ln();
    let c = -0.5 * (dim as f64) * (2.0 * std::f64::consts::PI).ln();
    FnOracle {
        name: "bimodal_separated_20d".to_owned(),
        dim,
        eval_counter: Arc::new(AtomicU64::new(0)),
        func: Arc::new(move |x: &[f64], g: &mut [f64]| {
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
        }),
    }
}

fn run_target(oracle: &FnOracle, seed: u64, n_chains: usize, n_warmup: usize, n_draws: usize) -> RustBenchRun {
    oracle.eval_counter.store(0, Ordering::Relaxed);
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(n_chains, n_warmup, n_draws, seed);
    let cfg = CascadeConfig::default();
    let prep = plan.prepare_parallel(oracle, &device).expect("prepare_parallel");
    let t0 = Instant::now();
    let out = run_cascade_parallel(prep, &cfg).expect("run_cascade_parallel");
    let exec_time_s = t0.elapsed().as_secs_f64();
    let evals = oracle.eval_counter.load(Ordering::Relaxed);

    let mut draws_out = vec![vec![vec![0.0; oracle.dim]; n_draws]; n_chains];
    let mut n_div = 0_u64;
    if let ResultPayload::ChainDraws { data, diagnostics } = out.result.payload() {
        n_div = diagnostics.n_divergent;
        for c in 0..n_chains {
            for d in 0..n_draws {
                for p in 0..oracle.dim {
                    draws_out[c][d][p] = data.get(d, c, p).unwrap_or(f64::NAN);
                }
            }
        }
    }

    RustBenchRun {
        target_name: oracle.name.clone(),
        seed,
        exec_time_s,
        evals,
        n_divergences: n_div,
        draws: draws_out,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let prec_path = args.get(1).expect("usage: vnext_rust_v02_baseline <prec_json> <out_json>");
    let out_path = args.get(2).expect("usage: vnext_rust_v02_baseline <prec_json> <out_json>");

    let prec_text = fs::read_to_string(prec_path).expect("read prec_json");
    let prec_flat: Vec<f64> = serde_json::from_str(&prec_text).expect("parse prec_json");

    let oracles = vec![
        make_eight_schools(),
        make_rosenbrock_20d(),
        make_ill_cond_gauss_100d(prec_flat),
        make_bimodal_20d(),
    ];

    let seeds = [0_u64, 1, 2];
    let mut runs = Vec::new();
    for oracle in &oracles {
        for &seed in &seeds {
            eprintln!("[rust_v02] running {} seed={}", oracle.name, seed);
            runs.push(run_target(oracle, seed, 4, 1000, 1000));
        }
    }

    let json = serde_json::to_string(&runs).expect("serialize");
    fs::write(out_path, json).expect("write out_json");
    eprintln!("[rust_v02] wrote {} runs to {}", runs.len(), out_path);
}
