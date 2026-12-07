//! High-dimensional native Rust scaling benchmark suite (v5.4).
//!
//! Measures real multi-core native Rust performance (4 parallel chains via Rayon, zero Python GIL)
//! across five canonical high-dimensional benchmarks:
//! 1. `arXiv:2510.21598` Sec 4.2 Sinh-Arcsinh (eps=0.3, tau=0.7, AR(1) rho=0.5) at
//!    D in {50, 100, 250, 500, 1000, 5000, 10000}: Cascade `LowRankFisher` NUTS vs Cascade MAMS.
//! 2. Strongly Correlated 500D Gaussian (equicorrelated rho=0.95):
//!    Diagonal Fisher NUTS vs `LowRankFisher` NUTS vs MAMS.
//! 3. Bierkens et al. (2023) Sec 4.2 Sparse MRF Image Denoising at 32x32 (1,024D) and
//!    100x100 (10,000D) via Preconditioned Sticky Zig-Zag PDMP.
//! 4. Bierkens et al. (2023) Sec 4.3 Sparse Logistic Regression (d=965, N=48,250) via
//!    Preconditioned Sticky Zig-Zag with exact Dirac spike-and-slab + O(1) subsampling.
//! 5. Bierkens et al. (2023) Sec 4.4 Sparse Precision Matrix Cholesky at p=50 (1,275D),
//!    p=100 (5,050D), and p=200 (20,100D) via Preconditioned Sticky Zig-Zag PDMP.
//!
//! Usage:
//! ```bash
//! cargo run --release -p numenomics-engine --example highd_scale_bench
//! cargo run --release -p numenomics-engine --example highd_scale_bench -- --json-out results.json
//! ```

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::suboptimal_flops
)]

use core::f64::consts::LN_2;
use std::env;
use std::fmt::Write as _;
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
use numenomics_core::result::{InferenceResult, ResultPayload};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_engine::{
    CascadeConfig, CascadeRoute, MamsConfig, MetricAdaptation, NutsConfig, SparseGaussianMrfOracle,
    SparseLogisticSubsampleOracle, SparsePrecisionCholeskyOracle, StickyZigZagConfig,
    run_cascade_parallel, run_mams_parallel, run_nuts_parallel, run_sticky_zigzag,
};

// ============================================================================
// Helper Types & Metrics
// ============================================================================

struct ChainBenchRow {
    benchmark: String,
    dim: usize,
    method: String,
    wall_ms: f64,
    evals: u64,
    mean_z_err: f64,
    max_z_err: f64,
    sd_rel_err: f64,
    max_rhat: f64,
    min_ess: f64,
    ess_per_s: f64,
    divergences: u64,
}

struct PdmpBenchRow {
    benchmark: String,
    label: String,
    dim: usize,
    wall_ms: f64,
    events: u64,
    support_f1: f64,
    precision: f64,
    recall: f64,
    bg_rmse: Option<f64>,
    bound_violations: u64,
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".to_owned()
    }
}

fn json_opt_f64(v: Option<f64>) -> String {
    v.map_or_else(|| "null".to_owned(), json_f64)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn summarize_chain_result(
    result: &InferenceResult,
    true_mean: &[f64],
    true_sd: &[f64],
    wall_ms: f64,
) -> (f64, f64, f64, f64, f64, f64, u64) {
    match result.payload() {
        ResultPayload::ChainDraws { data, diagnostics } => {
            let n_draws = data.n_draws();
            let n_chains = data.n_chains();
            let n_params = data.n_params();
            let total_n = (n_draws * n_chains) as f64;

            let mut sum_z_err = 0.0_f64;
            let mut max_z_err = 0.0_f64;
            let mut sum_sd_err = 0.0_f64;

            for p in 0..n_params {
                let mut sum = 0.0_f64;
                let mut sum_sq = 0.0_f64;
                for c in 0..n_chains {
                    for d in 0..n_draws {
                        let x = data.get(d, c, p).unwrap_or(0.0);
                        sum += x;
                        sum_sq += x * x;
                    }
                }
                let mean = sum / total_n;
                let var = ((sum_sq / total_n) - mean * mean).max(0.0);
                let sd = var.sqrt();
                let ts = true_sd[p].max(1e-9);
                let z_err = (mean - true_mean[p]).abs() / ts;
                let sd_err = (sd - ts).abs() / ts;
                sum_z_err += z_err;
                if z_err > max_z_err {
                    max_z_err = z_err;
                }
                sum_sd_err += sd_err;
            }

            let mean_z_err = sum_z_err / (n_params as f64);
            let sd_rel_err = sum_sd_err / (n_params as f64);
            let max_rhat = diagnostics
                .split_rank_rhat
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max);
            let min_ess = diagnostics
                .ess_bulk
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f64::INFINITY, f64::min);
            let ess_per_s = if min_ess.is_finite() {
                min_ess / (wall_ms * 1e-3).max(1e-9)
            } else {
                0.0
            };

            (
                mean_z_err,
                max_z_err,
                sd_rel_err,
                if max_rhat.is_finite() {
                    max_rhat
                } else {
                    f64::NAN
                },
                if min_ess.is_finite() { min_ess } else { 0.0 },
                ess_per_s,
                diagnostics.n_divergent,
            )
        }
        _ => (f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0.0, 0.0, 0),
    }
}

fn compute_classification_metrics(truth_active: &[bool], pred_active: &[bool]) -> (f64, f64, f64) {
    let mut tp = 0_usize;
    let mut fp = 0_usize;
    let mut fn_cnt = 0_usize;
    for (&t, &p) in truth_active.iter().zip(pred_active.iter()) {
        match (t, p) {
            (true, true) => tp += 1,
            (false, true) => fp += 1,
            (true, false) => fn_cnt += 1,
            (false, false) => {}
        }
    }
    let precision = if tp + fp > 0 {
        (tp as f64) / ((tp + fp) as f64)
    } else {
        1.0
    };
    let recall = if tp + fn_cnt > 0 {
        (tp as f64) / ((tp + fn_cnt) as f64)
    } else {
        1.0
    };
    let f1 = if 2 * tp + fp + fn_cnt > 0 {
        (2 * tp) as f64 / ((2 * tp + fp + fn_cnt) as f64)
    } else {
        1.0
    };
    (f1, precision, recall)
}

// ============================================================================
// Oracle 1: Sinh-Arcsinh AR(1) (arXiv:2510.21598 Sec 4.2)
// ============================================================================

/// Numerically stable `ln(cosh(u))`.
#[inline]
fn log_cosh(u: f64) -> f64 {
    let a = u.abs();
    a + (-2.0 * a).exp().ln_1p() - LN_2
}

/// High-precision marginal `(mean, sd)` of `X = sinh((asinh(Y) + eps) / tau)` for `Y ~ N(0, 1)`.
fn sas_exact_marginal_moments(eps: f64, tau: f64) -> (f64, f64) {
    const N_GRID: usize = 4000;
    const Y_MAX: f64 = 10.0;
    let h = (2.0 * Y_MAX) / (N_GRID as f64);
    let inv_sqrt_2pi = (core::f64::consts::TAU).sqrt().recip();
    let mut w_sum = 0.0_f64;
    let mut m1 = 0.0_f64;
    let mut m2 = 0.0_f64;
    for k in 0..N_GRID {
        let y = -Y_MAX + ((k as f64) + 0.5) * h;
        let w = inv_sqrt_2pi * (-0.5 * y * y).exp() * h;
        let x = ((y.asinh() + eps) / tau).sinh();
        w_sum += w;
        m1 += w * x;
        m2 += w * x * x;
    }
    let mean = m1 / w_sum;
    let var = (m2 / w_sum - mean * mean).max(0.0);
    (mean, var.sqrt())
}

struct SasAr1Oracle {
    dim: usize,
    eps: f64,
    tau: f64,
    rho: f64,
    eval_counter: Arc<AtomicU64>,
}

impl SasAr1Oracle {
    fn new(dim: usize, eps: f64, tau: f64, rho: f64) -> Self {
        Self {
            dim,
            eps,
            tau,
            rho,
            eval_counter: Arc::new(AtomicU64::new(0)),
        }
    }

    fn eval_count(&self) -> u64 {
        self.eval_counter.load(Ordering::Relaxed)
    }

    fn reset_evals(&self) {
        self.eval_counter.store(0, Ordering::Relaxed);
    }
}

struct SasAr1Eval {
    dim: usize,
    eps: f64,
    tau: f64,
    rho: f64,
    y_buf: Vec<f64>,
    cosh_buf: Vec<f64>,
    tanh_buf: Vec<f64>,
    eval_counter: Arc<AtomicU64>,
}

impl SasAr1Eval {
    fn new(dim: usize, eps: f64, tau: f64, rho: f64, eval_counter: Arc<AtomicU64>) -> Self {
        Self {
            dim,
            eps,
            tau,
            rho,
            y_buf: vec![0.0; dim],
            cosh_buf: vec![0.0; dim],
            tanh_buf: vec![0.0; dim],
            eval_counter,
        }
    }
}

impl DensityEvaluator for SasAr1Eval {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_counter.fetch_add(1, Ordering::Relaxed);
        let d = self.dim;
        let inv_1m_r2 = 1.0 / (1.0 - self.rho * self.rho);
        let ln_tau = self.tau.ln();
        let mut log_jac = 0.0_f64;

        for i in 0..d {
            let x = theta[i];
            if !x.is_finite() {
                return Ok(EvalOutcome::OutsideSupport);
            }
            let u = self.tau * x.asinh() - self.eps;
            if u.abs() > 300.0 {
                return Ok(EvalOutcome::OutsideSupport);
            }
            self.y_buf[i] = u.sinh();
            log_jac += ln_tau + log_cosh(u) - 0.5 * (1.0 + x * x).ln();
        }

        let quad = if d == 1 {
            self.y_buf[0] * self.y_buf[0]
        } else {
            let mut sum_sq = 0.0_f64;
            let mut sum_adj = 0.0_f64;
            for i in 0..d {
                let yi = self.y_buf[i];
                let w = if i == 0 || i == d - 1 {
                    1.0
                } else {
                    1.0 + self.rho * self.rho
                };
                sum_sq += w * yi * yi;
                if i + 1 < d {
                    sum_adj += yi * self.y_buf[i + 1];
                }
            }
            inv_1m_r2 * (sum_sq - 2.0 * self.rho * sum_adj)
        };
        let lp = -0.5 * quad + log_jac;
        if lp.is_finite() {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl GradEvaluator for SasAr1Eval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_counter.fetch_add(1, Ordering::Relaxed);
        let d = self.dim;
        let r = self.rho;
        let inv_1m_r2 = 1.0 / (1.0 - r * r);
        let ln_tau = self.tau.ln();
        let mut log_jac = 0.0_f64;

        for i in 0..d {
            let x = theta[i];
            if !x.is_finite() {
                return Ok(EvalOutcome::OutsideSupport);
            }
            let u = self.tau * x.asinh() - self.eps;
            if u.abs() > 300.0 {
                return Ok(EvalOutcome::OutsideSupport);
            }
            self.y_buf[i] = u.sinh();
            self.cosh_buf[i] = u.cosh();
            self.tanh_buf[i] = u.tanh();
            log_jac += ln_tau + log_cosh(u) - 0.5 * (1.0 + x * x).ln();
        }

        let mut quad = 0.0_f64;
        for i in 0..d {
            let yi = self.y_buf[i];
            let py_i = if d == 1 {
                yi
            } else {
                let diag = if i == 0 || i == d - 1 {
                    1.0
                } else {
                    1.0 + r * r
                };
                let mut acc = diag * yi;
                if i > 0 {
                    acc -= r * self.y_buf[i - 1];
                }
                if i + 1 < d {
                    acc -= r * self.y_buf[i + 1];
                }
                acc * inv_1m_r2
            };
            quad += yi * py_i;

            let x = theta[i];
            let one_p_x2 = 1.0 + x * x;
            let inv_sqrt = one_p_x2.sqrt().recip();
            let g_i =
                (-py_i * self.cosh_buf[i] + self.tanh_buf[i]) * self.tau * inv_sqrt - x / one_p_x2;
            if !g_i.is_finite() {
                return Ok(EvalOutcome::OutsideSupport);
            }
            grad_out[i] = g_i;
        }

        let lp = -0.5 * quad + log_jac;
        if lp.is_finite() {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl LocalOracle for SasAr1Oracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: format!("sas_ar1_{}d", self.dim),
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

impl DensityOracle for SasAr1Oracle {
    type Evaluator<'a> = SasAr1Eval;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(SasAr1Eval::new(
            self.dim,
            self.eps,
            self.tau,
            self.rho,
            Arc::clone(&self.eval_counter),
        ))
    }
}

impl SyncOracle for SasAr1Oracle {
    type WorkerEvaluator = SasAr1Eval;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(SasAr1Eval::new(
            self.dim,
            self.eps,
            self.tau,
            self.rho,
            Arc::clone(&self.eval_counter),
        ))
    }
}

// ============================================================================
// Oracle 2: Equicorrelated 500D Gaussian (rho = 0.95)
// ============================================================================

struct EquicorrGaussianOracle {
    dim: usize,
    rho: f64,
    eval_counter: Arc<AtomicU64>,
}

impl EquicorrGaussianOracle {
    fn new(dim: usize, rho: f64) -> Self {
        Self {
            dim,
            rho,
            eval_counter: Arc::new(AtomicU64::new(0)),
        }
    }

    fn eval_count(&self) -> u64 {
        self.eval_counter.load(Ordering::Relaxed)
    }

    fn reset_evals(&self) {
        self.eval_counter.store(0, Ordering::Relaxed);
    }
}

struct EquicorrGaussianEval {
    dim: usize,
    alpha: f64,
    beta: f64,
    eval_counter: Arc<AtomicU64>,
}

impl EquicorrGaussianEval {
    fn new(dim: usize, rho: f64, eval_counter: Arc<AtomicU64>) -> Self {
        let one_m_r = 1.0 - rho;
        let alpha = 1.0 / one_m_r;
        let beta = rho / (one_m_r * (1.0 + ((dim - 1) as f64) * rho));
        Self {
            dim,
            alpha,
            beta,
            eval_counter,
        }
    }
}

impl DensityEvaluator for EquicorrGaussianEval {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_counter.fetch_add(1, Ordering::Relaxed);
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for &x in theta {
            s1 += x;
            s2 += x * x;
        }
        let quad = self.alpha * s2 - self.beta * s1 * s1;
        Ok(EvalOutcome::Finite(-0.5 * quad))
    }
}

impl GradEvaluator for EquicorrGaussianEval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.eval_counter.fetch_add(1, Ordering::Relaxed);
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for &x in theta {
            s1 += x;
            s2 += x * x;
        }
        let shift = self.beta * s1;
        for (g, &x) in grad_out.iter_mut().zip(theta.iter()) {
            *g = -(self.alpha * x - shift);
        }
        let quad = self.alpha * s2 - self.beta * s1 * s1;
        Ok(EvalOutcome::Finite(-0.5 * quad))
    }
}

impl LocalOracle for EquicorrGaussianOracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: format!("equicorr_{}d_rho{:.2}", self.dim, self.rho),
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

impl DensityOracle for EquicorrGaussianOracle {
    type Evaluator<'a> = EquicorrGaussianEval;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(EquicorrGaussianEval::new(
            self.dim,
            self.rho,
            Arc::clone(&self.eval_counter),
        ))
    }
}

impl SyncOracle for EquicorrGaussianOracle {
    type WorkerEvaluator = EquicorrGaussianEval;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(EquicorrGaussianEval::new(
            self.dim,
            self.rho,
            Arc::clone(&self.eval_counter),
        ))
    }
}

// ============================================================================
// Benchmark Runners
// ============================================================================

fn run_benchmark_1_sas(rows: &mut Vec<ChainBenchRow>) {
    println!(
        "\n=== 1. arXiv:2510.21598 Sec 4.2 Sinh-Arcsinh (eps=0.3, tau=0.7, AR(1) rho=0.5) ==="
    );
    println!(
        "{:>6} | {:<22} | {:>9} | {:>9} | {:>7} | {:>7} | {:>7} | {:>8} | {:>9} | {:>4}",
        "Dim", "Method", "wall_ms", "evals", "z_err", "sd_err", "maxRhat", "minESS", "ESS/s", "div"
    );
    println!("{}", "-".repeat(108));

    let eps = 0.3_f64;
    let tau = 0.7_f64;
    let rho = 0.5_f64;
    let (true_m, true_s) = sas_exact_marginal_moments(eps, tau);
    let device = ExecutionDevice::cpu();
    let dims = [50_usize, 100, 250, 500, 1000, 5000, 10000];

    for (idx, &dim) in dims.iter().enumerate() {
        let true_mean = vec![true_m; dim];
        let true_sd = vec![true_s; dim];
        let oracle = SasAr1Oracle::new(dim, eps, tau, rho);
        let plan = InferencePlan::nuts(4, 400, 400, 2026_5400 + idx as u64);

        // Method A: Cascade LowRankFisher NUTS
        oracle.reset_evals();
        let cfg_nuts = CascadeConfig {
            force_route: Some(CascadeRoute::FlattenedNuts),
            ..CascadeConfig::default()
        };
        let prep = plan.prepare_parallel(&oracle, &device).expect("prep nuts");
        let t0 = Instant::now();
        let out = run_cascade_parallel(prep, &cfg_nuts).expect("cascade nuts");
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (mean_z, max_z, sd_err, max_rhat, min_ess, ess_s, div) =
            summarize_chain_result(&out.result, &true_mean, &true_sd, wall_ms);
        let evals = oracle.eval_count();
        println!(
            "{dim:>6} | {:<22} | {wall_ms:>9.1} | {evals:>9} | {mean_z:>7.4} | {sd_err:>7.4} | {max_rhat:>7.4} | {min_ess:>8.1} | {ess_s:>9.1} | {div:>4}",
            "Cascade LowRank NUTS"
        );
        rows.push(ChainBenchRow {
            benchmark: "sas_ar1_sec42".to_owned(),
            dim,
            method: "cascade_lowrank_fisher_nuts".to_owned(),
            wall_ms,
            evals,
            mean_z_err: mean_z,
            max_z_err: max_z,
            sd_rel_err: sd_err,
            max_rhat,
            min_ess,
            ess_per_s: ess_s,
            divergences: div,
        });

        // Method B: Cascade MAMS
        oracle.reset_evals();
        let cfg_mams = CascadeConfig {
            force_route: Some(CascadeRoute::MicrocanonicalMams),
            enable_mams_highd: true,
            ..CascadeConfig::default()
        };
        let prep_m = plan.prepare_parallel(&oracle, &device).expect("prep mams");
        let t1 = Instant::now();
        let out_m = run_cascade_parallel(prep_m, &cfg_mams).expect("cascade mams");
        let wall_ms_m = t1.elapsed().as_secs_f64() * 1e3;
        let (mean_zm, max_zm, sd_errm, max_rhat_m, min_ess_m, ess_sm, div_m) =
            summarize_chain_result(&out_m.result, &true_mean, &true_sd, wall_ms_m);
        let evals_m = oracle.eval_count();
        println!(
            "{dim:>6} | {:<22} | {wall_ms_m:>9.1} | {evals_m:>9} | {mean_zm:>7.4} | {sd_errm:>7.4} | {max_rhat_m:>7.4} | {min_ess_m:>8.1} | {ess_sm:>9.1} | {div_m:>4}",
            "Cascade MAMS"
        );
        rows.push(ChainBenchRow {
            benchmark: "sas_ar1_sec42".to_owned(),
            dim,
            method: "cascade_mams".to_owned(),
            wall_ms: wall_ms_m,
            evals: evals_m,
            mean_z_err: mean_zm,
            max_z_err: max_zm,
            sd_rel_err: sd_errm,
            max_rhat: max_rhat_m,
            min_ess: min_ess_m,
            ess_per_s: ess_sm,
            divergences: div_m,
        });
    }
}

fn run_benchmark_2_corr500(rows: &mut Vec<ChainBenchRow>) {
    println!("\n=== 2. Strongly Correlated 500D Gaussian (equicorrelated rho=0.95) ===");
    println!(
        "{:>6} | {:<22} | {:>9} | {:>9} | {:>7} | {:>7} | {:>7} | {:>8} | {:>9} | {:>4}",
        "Dim", "Method", "wall_ms", "evals", "z_err", "sd_err", "maxRhat", "minESS", "ESS/s", "div"
    );
    println!("{}", "-".repeat(108));

    let dim = 500_usize;
    let rho = 0.95_f64;
    let oracle = EquicorrGaussianOracle::new(dim, rho);
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(4, 500, 500, 2026_5500);
    let true_mean = vec![0.0; dim];
    let true_sd = vec![1.0; dim];

    // 1. Diagonal Fisher NUTS
    oracle.reset_evals();
    let cfg_diag = NutsConfig {
        metric_adaptation: MetricAdaptation::FisherGeometricMean,
        ..NutsConfig::default()
    };
    let prep = plan.prepare_parallel(&oracle, &device).expect("prep diag");
    let t0 = Instant::now();
    let res_diag = run_nuts_parallel(prep, &cfg_diag).expect("diag nuts");
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let (mz, xz, se, mr, me, es, div) =
        summarize_chain_result(&res_diag, &true_mean, &true_sd, wall_ms);
    let evals = oracle.eval_count();
    println!(
        "{dim:>6} | {:<22} | {wall_ms:>9.1} | {evals:>9} | {mz:>7.4} | {se:>7.4} | {mr:>7.4} | {me:>8.1} | {es:>9.1} | {div:>4}",
        "Diagonal Fisher NUTS"
    );
    rows.push(ChainBenchRow {
        benchmark: "equicorr_500d_rho095".to_owned(),
        dim,
        method: "diagonal_fisher_nuts".to_owned(),
        wall_ms,
        evals,
        mean_z_err: mz,
        max_z_err: xz,
        sd_rel_err: se,
        max_rhat: mr,
        min_ess: me,
        ess_per_s: es,
        divergences: div,
    });

    // 2. LowRankFisher NUTS
    oracle.reset_evals();
    let cfg_lr = NutsConfig {
        metric_adaptation: MetricAdaptation::LowRankFisher,
        ..NutsConfig::default()
    };
    let prep_lr = plan.prepare_parallel(&oracle, &device).expect("prep lr");
    let t1 = Instant::now();
    let res_lr = run_nuts_parallel(prep_lr, &cfg_lr).expect("lowrank nuts");
    let wall_ms_lr = t1.elapsed().as_secs_f64() * 1e3;
    let (mz_lr, xz_lr, se_lr, mr_lr, me_lr, es_lr, div_lr) =
        summarize_chain_result(&res_lr, &true_mean, &true_sd, wall_ms_lr);
    let evals_lr = oracle.eval_count();
    println!(
        "{dim:>6} | {:<22} | {wall_ms_lr:>9.1} | {evals_lr:>9} | {mz_lr:>7.4} | {se_lr:>7.4} | {mr_lr:>7.4} | {me_lr:>8.1} | {es_lr:>9.1} | {div_lr:>4}",
        "LowRankFisher NUTS"
    );
    rows.push(ChainBenchRow {
        benchmark: "equicorr_500d_rho095".to_owned(),
        dim,
        method: "lowrank_fisher_nuts".to_owned(),
        wall_ms: wall_ms_lr,
        evals: evals_lr,
        mean_z_err: mz_lr,
        max_z_err: xz_lr,
        sd_rel_err: se_lr,
        max_rhat: mr_lr,
        min_ess: me_lr,
        ess_per_s: es_lr,
        divergences: div_lr,
    });

    // 3. Exact MAMS
    oracle.reset_evals();
    let cfg_mams = MamsConfig {
        n_warmup: 500,
        n_draws: 500,
        ..MamsConfig::default()
    };
    let prep_m = plan.prepare_parallel(&oracle, &device).expect("prep mams");
    let t2 = Instant::now();
    let res_m = run_mams_parallel(prep_m, &cfg_mams).expect("mams");
    let wall_ms_m = t2.elapsed().as_secs_f64() * 1e3;
    let (mz_m, xz_m, se_m, mr_m, me_m, es_m, div_m) =
        summarize_chain_result(&res_m, &true_mean, &true_sd, wall_ms_m);
    let evals_m = oracle.eval_count();
    println!(
        "{dim:>6} | {:<22} | {wall_ms_m:>9.1} | {evals_m:>9} | {mz_m:>7.4} | {se_m:>7.4} | {mr_m:>7.4} | {me_m:>8.1} | {es_m:>9.1} | {div_m:>4}",
        "MAMS"
    );
    rows.push(ChainBenchRow {
        benchmark: "equicorr_500d_rho095".to_owned(),
        dim,
        method: "mams".to_owned(),
        wall_ms: wall_ms_m,
        evals: evals_m,
        mean_z_err: mz_m,
        max_z_err: xz_m,
        sd_rel_err: se_m,
        max_rhat: mr_m,
        min_ess: me_m,
        ess_per_s: es_m,
        divergences: div_m,
    });
}

fn run_benchmark_3_mrf(rows: &mut Vec<PdmpBenchRow>) {
    println!(
        "\n=== 3. Bierkens et al. (2023) Sec 4.2 Sparse MRF Image Denoising (StickyZigZag) ==="
    );
    println!(
        "{:<16} | {:>7} | {:>9} | {:>10} | {:>7} | {:>7} | {:>7} | {:>8} | {:>5}",
        "Grid", "Dim", "wall_ms", "events", "F1", "Prec", "Rec", "bg_rmse", "viol"
    );
    println!("{}", "-".repeat(94));

    let noise_sd = 0.7_f64;
    for &(n, seed, total_time, burnin_time) in &[
        (32_usize, 2026_4201_u64, 120.0_f64, 20.0_f64),
        (100_usize, 2026_4202_u64, 80.0_f64, 15.0_f64),
    ] {
        let d = n * n;
        let mut truth = vec![0.0_f64; d];
        let lo = n / 3;
        let hi = (2 * n) / 3;
        for r in lo..hi {
            for c in lo..hi {
                truth[r * n + c] = 4.0;
            }
        }
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
        let obs: Vec<f64> = truth
            .iter()
            .map(|&t| t + noise_sd * rng.normal_f64())
            .collect();

        let oracle = SparseGaussianMrfOracle::new_square(n, obs, noise_sd, 0.5, 0.05, 0.02);
        let cfg = StickyZigZagConfig {
            total_time,
            burnin_time,
            max_events: 200_000_000,
            seed: seed + 100,
            chain_id: 0,
            n_snapshots: 0,
            init_x: None,
            init_sign: None,
        };

        let t0 = Instant::now();
        let res = run_sticky_zigzag(&oracle, &cfg);
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;

        let truth_active: Vec<bool> = truth.iter().map(|&v| v != 0.0).collect();
        let pred_active: Vec<bool> = res.inclusion_probs.iter().map(|&p| p > 0.5).collect();
        let (f1, prec, rec) = compute_classification_metrics(&truth_active, &pred_active);

        let mut bg_sq_sum = 0.0_f64;
        let mut bg_cnt = 0_usize;
        for k in 0..d {
            if !truth_active[k] {
                bg_sq_sum += res.posterior_mean[k] * res.posterior_mean[k];
                bg_cnt += 1;
            }
        }
        let bg_rmse = (bg_sq_sum / (bg_cnt.max(1) as f64)).sqrt();
        let label = format!("{n}x{n}");

        println!(
            "{label:<16} | {d:>7} | {wall_ms:>9.1} | {:>10} | {f1:>7.4} | {prec:>7.4} | {rec:>7.4} | {bg_rmse:>8.4} | {:>5}",
            res.n_events, res.n_bound_violations
        );
        rows.push(PdmpBenchRow {
            benchmark: "mrf_denoising_sec42".to_owned(),
            label,
            dim: d,
            wall_ms,
            events: res.n_events,
            support_f1: f1,
            precision: prec,
            recall: rec,
            bg_rmse: Some(bg_rmse),
            bound_violations: res.n_bound_violations,
        });
    }
}

/// Fast diagonal-preconditioned MAP initializer for sparse logistic control-variate centering.
fn fit_logistic_reference_point(
    dim: usize,
    rows: &[Vec<(usize, f64)>],
    labels: &[f64],
    prior_sd: f64,
    n_iters: usize,
) -> Vec<f64> {
    let inv_var = 1.0 / (prior_sd * prior_sd);
    let mut x = vec![0.0_f64; dim];
    let mut grad = vec![0.0_f64; dim];
    let mut hess = vec![0.0_f64; dim];
    for _ in 0..n_iters {
        grad.fill(0.0);
        hess.fill(inv_var);
        for (row, &y) in rows.iter().zip(labels.iter()) {
            let mut eta = 0.0_f64;
            for &(c, v) in row {
                eta += v * x[c];
            }
            let p = if eta >= 0.0 {
                1.0 / (1.0 + (-eta).exp())
            } else {
                let e = eta.exp();
                e / (1.0 + e)
            };
            let diff = p - y;
            let w = (p * (1.0 - p)).max(1e-4);
            for &(c, v) in row {
                grad[c] += v * diff;
                hess[c] += v * v * w;
            }
        }
        for j in 0..dim {
            grad[j] += inv_var * x[j];
            let step = (grad[j] / hess[j]).clamp(-1.0, 1.0);
            x[j] -= 0.5 * step;
        }
    }
    x
}

fn run_benchmark_4_logistic(rows_out: &mut Vec<PdmpBenchRow>) {
    println!(
        "\n=== 4. Bierkens et al. (2023) Sec 4.3 Sparse Logistic Regression (d=965, N=48,250) ==="
    );
    println!(
        "{:<16} | {:>7} | {:>9} | {:>10} | {:>7} | {:>7} | {:>7} | {:>5}",
        "Design", "Dim", "wall_ms", "events", "F1", "Prec", "Rec", "viol"
    );
    println!("{}", "-".repeat(83));

    let d = 965_usize;
    let n_obs = 48_250_usize;
    let n_cont = 15_usize;
    let n_cat = d - n_cont; // 950 sparse categorical indicators (~51 rows each <= 64)

    let mut beta_true = vec![0.0_f64; d];
    // 5 dense continuous signals + 5 sparse categorical signals.
    let cont_signals = [(0, 1.5), (1, -1.6), (2, 1.4), (3, -1.3), (4, 1.7)];
    for &(col, val) in &cont_signals {
        beta_true[col] = val;
    }
    let cat_signals = [
        (n_cont, 2.4),
        (n_cont + 1, -2.5),
        (n_cont + 2, 2.3),
        (n_cont + 3, -2.4),
        (n_cont + 4, 2.6),
    ];
    for &(col, val) in &cat_signals {
        beta_true[col] = val;
    }

    let mut rng = Substream::new(2026_4301, PhaseDomain::Pilot, 0, 0);
    let mut design_rows = Vec::with_capacity(n_obs);
    let mut labels = Vec::with_capacity(n_obs);

    for i in 0..n_obs {
        let mut row = Vec::with_capacity(n_cont + 1);
        let mut eta = 0.0_f64;
        for c in 0..n_cont {
            let x_ic = rng.normal_f64() * 0.5;
            row.push((c, x_ic));
            eta += x_ic * beta_true[c];
        }
        let cat_col = n_cont + (i % n_cat);
        row.push((cat_col, 1.0));
        eta += beta_true[cat_col];

        let p = 1.0 / (1.0 + (-eta).exp());
        let y = if rng.uniform_f64() < p { 1.0 } else { 0.0 };
        design_rows.push(row);
        labels.push(y);
    }

    let prior_sd = 2.0_f64;
    let kappa = 0.01_f64;
    let t0 = Instant::now();
    let x_ref = fit_logistic_reference_point(d, &design_rows, &labels, prior_sd, 12);
    let oracle = SparseLogisticSubsampleOracle::new(d, &design_rows, &labels, prior_sd, kappa)
        .with_reference_point(x_ref);

    let cfg = StickyZigZagConfig {
        total_time: 80.0,
        burnin_time: 20.0,
        max_events: 100_000_000,
        seed: 2026_4399,
        chain_id: 0,
        n_snapshots: 0,
        init_x: None,
        init_sign: None,
    };
    let res = run_sticky_zigzag(&oracle, &cfg);
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;

    let truth_active: Vec<bool> = beta_true.iter().map(|&b| b != 0.0).collect();
    let pred_active: Vec<bool> = res.inclusion_probs.iter().map(|&p| p > 0.5).collect();
    let (f1, prec, rec) = compute_classification_metrics(&truth_active, &pred_active);

    println!(
        "{:<16} | {d:>7} | {wall_ms:>9.1} | {:>10} | {f1:>7.4} | {prec:>7.4} | {rec:>7.4} | {:>5}",
        "d=965,N=48250", res.n_events, res.n_bound_violations
    );
    rows_out.push(PdmpBenchRow {
        benchmark: "sparse_logistic_sec43".to_owned(),
        label: "d965_N48250".to_owned(),
        dim: d,
        wall_ms,
        events: res.n_events,
        support_f1: f1,
        precision: prec,
        recall: rec,
        bg_rmse: None,
        bound_violations: res.n_bound_violations,
    });
}

fn run_benchmark_5_cholesky(rows: &mut Vec<PdmpBenchRow>) {
    println!(
        "\n=== 5. Bierkens et al. (2023) Sec 4.4 Sparse Precision Cholesky (StickyZigZag) ==="
    );
    println!(
        "{:<16} | {:>7} | {:>9} | {:>10} | {:>7} | {:>7} | {:>7} | {:>5}",
        "Size", "Dim", "wall_ms", "events", "F1", "Prec", "Rec", "viol"
    );
    println!("{}", "-".repeat(83));

    for &(p, n_obs, total_time, burnin_time, seed) in &[
        (50_usize, 1000_usize, 100.0_f64, 20.0_f64, 2026_4401_u64),
        (100_usize, 1000_usize, 80.0_f64, 20.0_f64, 2026_4402_u64),
        (200_usize, 1000_usize, 60.0_f64, 15.0_f64, 2026_4403_u64),
    ] {
        let d = p * (p + 1) / 2;
        // Ground-truth bidiagonal lower-triangular Cholesky factor:
        // X_{j,j} = 2.0, X_{j+1,j} = -0.8, all other entries = 0.0.
        // Back-substitution X^T Y = Z runs in O(p) per observation.
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
        let mut scatter = vec![0.0_f64; p * p];
        let mut z = vec![0.0_f64; p];
        let mut y = vec![0.0_f64; p];

        for _ in 0..n_obs {
            rng.fill_normal_f64(&mut z);
            y[p - 1] = z[p - 1] / 2.0;
            for r in (0..p - 1).rev() {
                y[r] = f64::midpoint(z[r], 0.8 * y[r + 1]);
            }
            for r in 0..p {
                let yr = y[r];
                let row_base = r * p;
                for c in 0..p {
                    scatter[row_base + c] += yr * y[c];
                }
            }
        }

        let oracle = SparsePrecisionCholeskyOracle::new(p, n_obs, scatter, 2.0, 0.005);
        let cfg = StickyZigZagConfig {
            total_time,
            burnin_time,
            max_events: 200_000_000,
            seed: seed + 100,
            chain_id: 0,
            n_snapshots: 0,
            init_x: None,
            init_sign: None,
        };

        let t0 = Instant::now();
        let res = run_sticky_zigzag(&oracle, &cfg);
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;

        // Evaluate off-diagonal support recovery.
        let mut truth_active = Vec::with_capacity(d - p);
        let mut pred_active = Vec::with_capacity(d - p);
        for col in 0..p {
            for row in (col + 1)..p {
                let idx = SparsePrecisionCholeskyOracle::lower_tri_index(p, row, col);
                truth_active.push(row == col + 1);
                pred_active.push(res.inclusion_probs[idx] > 0.5);
            }
        }
        let (f1, prec, rec) = compute_classification_metrics(&truth_active, &pred_active);
        let label = format!("p={p}");

        println!(
            "{label:<16} | {d:>7} | {wall_ms:>9.1} | {:>10} | {f1:>7.4} | {prec:>7.4} | {rec:>7.4} | {:>5}",
            res.n_events, res.n_bound_violations
        );
        rows.push(PdmpBenchRow {
            benchmark: "sparse_precision_cholesky_sec44".to_owned(),
            label,
            dim: d,
            wall_ms,
            events: res.n_events,
            support_f1: f1,
            precision: prec,
            recall: rec,
            bg_rmse: None,
            bound_violations: res.n_bound_violations,
        });
    }
}

fn format_results_json(chain_rows: &[ChainBenchRow], pdmp_rows: &[PdmpBenchRow]) -> String {
    let mut out = String::from("{\n  \"chain_benchmarks\": [\n");
    for (i, r) in chain_rows.iter().enumerate() {
        let comma = if i + 1 < chain_rows.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "    {{\"benchmark\": {}, \"dim\": {}, \"method\": {}, \"wall_ms\": {}, \"evals\": {}, \"mean_z_err\": {}, \"max_z_err\": {}, \"sd_rel_err\": {}, \"max_rhat\": {}, \"min_ess\": {}, \"ess_per_s\": {}, \"divergences\": {}}}{comma}",
            json_escape(&r.benchmark),
            r.dim,
            json_escape(&r.method),
            json_f64(r.wall_ms),
            r.evals,
            json_f64(r.mean_z_err),
            json_f64(r.max_z_err),
            json_f64(r.sd_rel_err),
            json_f64(r.max_rhat),
            json_f64(r.min_ess),
            json_f64(r.ess_per_s),
            r.divergences,
        );
    }
    out.push_str("  ],\n  \"pdmp_benchmarks\": [\n");
    for (i, r) in pdmp_rows.iter().enumerate() {
        let comma = if i + 1 < pdmp_rows.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "    {{\"benchmark\": {}, \"label\": {}, \"dim\": {}, \"wall_ms\": {}, \"events\": {}, \"support_f1\": {}, \"precision\": {}, \"recall\": {}, \"bg_rmse\": {}, \"bound_violations\": {}}}{comma}",
            json_escape(&r.benchmark),
            json_escape(&r.label),
            r.dim,
            json_f64(r.wall_ms),
            r.events,
            json_f64(r.support_f1),
            json_f64(r.precision),
            json_f64(r.recall),
            json_opt_f64(r.bg_rmse),
            r.bound_violations,
        );
    }
    out.push_str("  ]\n}\n");
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut json_out: Option<String> = None;
    let mut only_filter: Option<String> = None;

    let mut i = 1_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json-out" => {
                if i + 1 < args.len() {
                    json_out = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    eprintln!("Error: --json-out requires a file path");
                    std::process::exit(2);
                }
            }
            "--only" => {
                if i + 1 < args.len() {
                    only_filter = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    eprintln!(
                        "Error: --only requires a section name (sas|corr500|mrf|logistic|cholesky)"
                    );
                    std::process::exit(2);
                }
            }
            other => {
                eprintln!("Unknown argument: {other}");
                eprintln!(
                    "Usage: highd_scale_bench [--json-out <path>] [--only <sas|corr500|mrf|logistic|cholesky>]"
                );
                std::process::exit(2);
            }
        }
    }

    let run_section = |name: &str| only_filter.as_deref().is_none_or(|f| f == name);

    let mut chain_rows = Vec::new();
    let mut pdmp_rows = Vec::new();

    if run_section("sas") {
        run_benchmark_1_sas(&mut chain_rows);
    }
    if run_section("corr500") {
        run_benchmark_2_corr500(&mut chain_rows);
    }
    if run_section("mrf") {
        run_benchmark_3_mrf(&mut pdmp_rows);
    }
    if run_section("logistic") {
        run_benchmark_4_logistic(&mut pdmp_rows);
    }
    if run_section("cholesky") {
        run_benchmark_5_cholesky(&mut pdmp_rows);
    }

    let json = format_results_json(&chain_rows, &pdmp_rows);
    if let Some(path) = json_out {
        fs::write(&path, &json).unwrap_or_else(|e| {
            eprintln!("Failed to write JSON to {path}: {e}");
            std::process::exit(1);
        });
        println!("\nSaved JSON results to {path}");
    } else {
        println!("\n--- JSON ---\n{json}");
    }
}
