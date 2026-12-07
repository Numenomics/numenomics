//! Interactive CLI showcase for `Numenomics Cascade`.
//!
//! ```text
//! cargo run --release --locked -p numenomics-engine --example cascade_cli -- --model eight_schools
//! cargo run --release --locked -p numenomics-engine --example cascade_cli -- --model neals_funnel
//! cargo run --release --locked -p numenomics-engine --example cascade_cli -- --model gmm4 --evidence
//! cargo run --release --locked -p numenomics-engine --example cascade_cli -- \
//!     --model stan --stan-lib /path/to/model_model.so --stan-data /path/to/data.json
//! ```

#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use core::f64::consts::PI;
use std::env;
use std::process::ExitCode;

use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision, InferencePlan, OutputRequest};
use numenomics_core::result::{InferenceResult, ResultPayload};
use numenomics_engine::stan::{gq_seed_from_root, model_construction_seed_from_root};
use numenomics_engine::{
    BridgeStanConfig, BridgeStanOracle, CascadeConfig, CascadeOutcome, ConstantAttestation,
    NonThreadedPolicy, StanDomainAdapter, run_cascade_local, run_cascade_parallel,
};

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

// ============================================================================
// Built-in Concurrent Analytical Showcase Oracles
// ============================================================================

#[derive(Clone, Copy)]
enum BuiltinModel {
    EightSchools,
    NealsFunnel,
    Gmm4,
}

#[derive(Clone, Copy)]
struct BuiltinOracle {
    model: BuiltinModel,
}

#[derive(Clone, Copy)]
struct BuiltinEval {
    model: BuiltinModel,
}

impl BuiltinModel {
    const fn name(self) -> &'static str {
        match self {
            Self::EightSchools => "eight_schools_centered",
            Self::NealsFunnel => "neals_funnel_10d",
            Self::Gmm4 => "gmm4_2d",
        }
    }

    const fn dim(self) -> usize {
        match self {
            Self::EightSchools | Self::NealsFunnel => 10,
            Self::Gmm4 => 2,
        }
    }

    fn param_names(self) -> Vec<String> {
        match self {
            Self::EightSchools => {
                let mut names = vec!["mu".to_owned(), "log_tau".to_owned()];
                for j in 1..=8 {
                    names.push(format!("theta[{j}]"));
                }
                names
            }
            Self::NealsFunnel => {
                let mut names = vec!["v".to_owned()];
                for j in 1..=9 {
                    names.push(format!("x[{j}]"));
                }
                names
            }
            Self::Gmm4 => vec!["x[0]".to_owned(), "x[1]".to_owned()],
        }
    }

    fn eval_lp_grad(self, th: &[f64], g: &mut [f64]) -> EvalOutcome<f64> {
        match self {
            Self::EightSchools => {
                const Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
                const SIGMA: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
                let mu = th[0];
                let log_tau = th[1];
                if log_tau.abs() > 40.0 {
                    return EvalOutcome::OutsideSupport;
                }
                let tau = log_tau.exp();
                let inv_tau2 = (-2.0 * log_tau).exp();

                let mut lp = -HALF_LN_2PI - 5.0_f64.ln() - 0.5 * (mu * mu) / 25.0;
                let mut g_mu = -mu / 25.0;

                let tau_over_5 = tau / 5.0;
                let denom = 1.0 + tau_over_5 * tau_over_5;
                lp += (2.0 / (PI * 5.0)).ln() - denom.ln() + log_tau;
                let mut g_log_tau = 1.0 - (2.0 * tau_over_5 * tau_over_5) / denom;

                for j in 0..8 {
                    let tj = th[2 + j];
                    let diff_mu = tj - mu;
                    let diff_y = tj - Y[j];
                    let inv_sig2 = 1.0 / (SIGMA[j] * SIGMA[j]);

                    lp += -HALF_LN_2PI - log_tau - 0.5 * diff_mu * diff_mu * inv_tau2;
                    lp += -HALF_LN_2PI - SIGMA[j].ln() - 0.5 * diff_y * diff_y * inv_sig2;

                    g[2 + j] = -diff_mu * inv_tau2 - diff_y * inv_sig2;
                    g_mu += diff_mu * inv_tau2;
                    g_log_tau += -1.0 + diff_mu * diff_mu * inv_tau2;
                }
                g[0] = g_mu;
                g[1] = g_log_tau;
                EvalOutcome::Finite(lp)
            }
            Self::NealsFunnel => {
                let v = th[0];
                if v.abs() > 60.0 {
                    return EvalOutcome::OutsideSupport;
                }
                let inv_var = (-v).exp();
                let mut lp = -HALF_LN_2PI - 3.0_f64.ln() - 0.5 * (v * v) / 9.0;
                let mut sum_x2 = 0.0;
                for i in 1..10 {
                    let xi = th[i];
                    sum_x2 += xi * xi;
                    lp += -HALF_LN_2PI - 0.5 * v - 0.5 * xi * xi * inv_var;
                    g[i] = -xi * inv_var;
                }
                g[0] = -v / 9.0 - 4.5 + 0.5 * sum_x2 * inv_var;
                EvalOutcome::Finite(lp)
            }
            Self::Gmm4 => {
                const CENTERS: [[f64; 2]; 4] = [[-4.0, -4.0], [-4.0, 4.0], [4.0, -4.0], [4.0, 4.0]];
                let mut lps = [0.0; 4];
                let mut max_lp = f64::NEG_INFINITY;
                for (k, c) in CENTERS.iter().enumerate() {
                    let d0 = th[0] - c[0];
                    let d1 = th[1] - c[1];
                    lps[k] = -(4.0_f64.ln()) - 2.0 * HALF_LN_2PI - f64::midpoint(d0 * d0, d1 * d1);
                    if lps[k] > max_lp {
                        max_lp = lps[k];
                    }
                }
                let sum_e: f64 = lps.iter().map(|&lp| (lp - max_lp).exp()).sum();
                let total_lp = max_lp + sum_e.ln();
                let mut g0 = 0.0;
                let mut g1 = 0.0;
                for (k, c) in CENTERS.iter().enumerate() {
                    let r = (lps[k] - total_lp).exp();
                    g0 += r * (-(th[0] - c[0]));
                    g1 += r * (-(th[1] - c[1]));
                }
                g[0] = g0;
                g[1] = g1;
                EvalOutcome::Finite(total_lp)
            }
        }
    }
}

impl LocalOracle for BuiltinOracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: self.model.name().to_owned(),
            dim: self.model.dim(),
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: self.model.param_names(),
        }
    }
}

impl DensityEvaluator for BuiltinEval {
    fn dim(&self) -> usize {
        self.model.dim()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let mut g = vec![0.0; self.model.dim()];
        Ok(self.model.eval_lp_grad(theta, &mut g))
    }
}

impl GradEvaluator for BuiltinEval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        Ok(self.model.eval_lp_grad(theta, grad_out))
    }
}

impl DensityOracle for BuiltinOracle {
    type Evaluator<'a> = BuiltinEval;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(BuiltinEval { model: self.model })
    }
}

impl SyncOracle for BuiltinOracle {
    type WorkerEvaluator = BuiltinEval;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(BuiltinEval { model: self.model })
    }
}

// ============================================================================
// CLI Argument Parsing & Posterior Moment Summary
// ============================================================================

struct CliArgs {
    model: String,
    stan_lib: Option<String>,
    stan_data: Option<String>,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    request_evidence: bool,
    exact_constants: bool,
    show_progress: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut cli = CliArgs {
        model: "eight_schools".to_owned(),
        stan_lib: None,
        stan_data: None,
        n_chains: 4,
        n_warmup: 500,
        n_draws: 500,
        seed: 42,
        request_evidence: false,
        exact_constants: false,
        show_progress: false,
    };

    let mut iter = env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--model" => {
                cli.model = iter
                    .next()
                    .ok_or_else(|| "missing value after --model".to_owned())?;
            }
            "--stan-lib" => {
                cli.stan_lib = Some(
                    iter.next()
                        .ok_or_else(|| "missing value after --stan-lib".to_owned())?,
                );
            }
            "--stan-data" => {
                cli.stan_data = Some(
                    iter.next()
                        .ok_or_else(|| "missing value after --stan-data".to_owned())?,
                );
            }
            "--chains" => {
                let v = iter
                    .next()
                    .ok_or_else(|| "missing value after --chains".to_owned())?;
                cli.n_chains = v.parse().map_err(|_| format!("invalid --chains: {v}"))?;
            }
            "--warmup" => {
                let v = iter
                    .next()
                    .ok_or_else(|| "missing value after --warmup".to_owned())?;
                cli.n_warmup = v.parse().map_err(|_| format!("invalid --warmup: {v}"))?;
            }
            "--draws" => {
                let v = iter
                    .next()
                    .ok_or_else(|| "missing value after --draws".to_owned())?;
                cli.n_draws = v.parse().map_err(|_| format!("invalid --draws: {v}"))?;
            }
            "--seed" => {
                let v = iter
                    .next()
                    .ok_or_else(|| "missing value after --seed".to_owned())?;
                cli.seed = v.parse().map_err(|_| format!("invalid --seed: {v}"))?;
            }
            "--evidence" => {
                cli.request_evidence = true;
            }
            "--exact-constants" => {
                cli.exact_constants = true;
            }
            "--progress" => {
                cli.show_progress = true;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: cascade_cli [--model <eight_schools|neals_funnel|gmm4|stan>] \
                     [--stan-lib <path.so>] [--stan-data <data.json>] \
                     [--chains N] [--warmup N] [--draws N] [--seed S] \
                     [--evidence] [--exact-constants] [--progress]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(cli)
}

fn build_plan(cli: &CliArgs) -> InferencePlan {
    if cli.request_evidence {
        InferencePlan {
            method_name: "Numenomics Cascade".to_owned(),
            output_request: OutputRequest::AbsoluteEvidence,
            required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            execution_precision: ExecutionPrecision::Fp64,
            requires_continuous_lebesgue: true,
            requires_unconstrained_jacobian: true,
            n_chains: cli.n_chains.max(1),
            n_warmup: cli.n_warmup,
            n_draws: cli.n_draws.max(1),
            seed: cli.seed,
        }
    } else {
        let mut p = InferencePlan::nuts(
            cli.n_chains.max(1),
            cli.n_warmup,
            cli.n_draws.max(1),
            cli.seed,
        );
        "Numenomics Cascade".clone_into(&mut p.method_name);
        p
    }
}

fn posterior_mean_sd(res: &InferenceResult, param_idx: usize) -> (f64, f64) {
    match res.payload() {
        ResultPayload::ChainDraws { data, .. } => {
            let nd = data.n_draws();
            let nc = data.n_chains();
            let buf = data.draws_unconstrained();
            let base = param_idx * nd * nc;
            let slice = &buf[base..base + nd * nc];
            let n = slice.len() as f64;
            let mean = slice.iter().sum::<f64>() / n;
            let var =
                slice.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0).max(1.0);
            (mean, var.sqrt())
        }
        ResultPayload::WeightedParticles { data, .. } => {
            let n = data.n_particles;
            let np = data.n_params;
            let max_lw = data
                .log_weights
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut sum_w = 0.0;
            let mut sum_wx = 0.0;
            for i in 0..n {
                let lw = data.log_weights[i];
                if lw.is_finite() {
                    let w = (lw - max_lw).exp();
                    sum_w += w;
                    sum_wx += w * data.particles[i * np + param_idx];
                }
            }
            let mean = sum_wx / sum_w.max(1e-300);
            let mut weighted_sq_dev = 0.0;
            for i in 0..n {
                let lw = data.log_weights[i];
                if lw.is_finite() {
                    let w = (lw - max_lw).exp();
                    let d = data.particles[i * np + param_idx] - mean;
                    weighted_sq_dev += w * d * d;
                }
            }
            (mean, (weighted_sq_dev / sum_w.max(1e-300)).sqrt())
        }
        _ => (f64::NAN, f64::NAN),
    }
}

fn print_parameter_summary(param_names: &[String], outcome: &CascadeOutcome) {
    println!(
        "\nCascade summary: route={:?}, evals={}, log_z={}",
        outcome.route,
        outcome.eval_count,
        outcome
            .companion_log_evidence
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.6}")),
    );
    if let ResultPayload::ChainDraws { diagnostics, .. } = outcome.result.payload() {
        let max_rhat = diagnostics
            .split_rank_rhat
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let min_ess = diagnostics
            .ess_bulk
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        println!(
            "  Diagnostics: max_rhat={max_rhat:.4}, min_bulk_ess={min_ess:.1}, divergences={}",
            diagnostics.n_divergent
        );
    }
    println!(
        "\nPosterior summary (first {} parameters):",
        param_names.len().min(6)
    );
    println!("  {:<12} {:>10} {:>10}", "Parameter", "Mean", "SD");
    println!("  {}", "-".repeat(34));
    for (i, name) in param_names.iter().enumerate().take(6) {
        let (mean, sd) = posterior_mean_sd(&outcome.result, i);
        println!("  {name:<12} {mean:>10.4} {sd:>10.4}");
    }
}

fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let device = ExecutionDevice::cpu();
    let plan = build_plan(&cli);
    let config = CascadeConfig {
        show_progress: cli.show_progress,
        ..CascadeConfig::default()
    };

    let outcome_and_names: Result<(CascadeOutcome, Vec<String>), String> = match cli.model.as_str()
    {
        "eight_schools" | "neals_funnel" | "gmm4" => {
            let model = match cli.model.as_str() {
                "eight_schools" => BuiltinModel::EightSchools,
                "neals_funnel" => BuiltinModel::NealsFunnel,
                _ => BuiltinModel::Gmm4,
            };
            let oracle = BuiltinOracle { model };
            let names = oracle.descriptor().param_names;
            plan.prepare_parallel(&oracle, &device)
                .map_err(|e| e.to_string())
                .and_then(|prep| run_cascade_parallel(prep, &config).map_err(|e| e.to_string()))
                .map(|o| (o, names))
        }
        "stan" => {
            let Some(lib_path) = cli.stan_lib.as_deref() else {
                eprintln!("error: --model stan requires --stan-lib <path.so>");
                return ExitCode::FAILURE;
            };
            let mut bs_cfg = BridgeStanConfig::new(lib_path)
                .with_model_construction_seed(model_construction_seed_from_root(cli.seed))
                .with_gq_seed(gq_seed_from_root(cli.seed, 0))
                .with_propto(!(cli.request_evidence || cli.exact_constants))
                .with_jacobian(true)
                .with_non_threaded_policy(NonThreadedPolicy::ProcessGlobalLock);
            if let Some(data) = cli.stan_data.as_deref() {
                bs_cfg = bs_cfg.with_data_json(data);
            }
            if cli.exact_constants {
                bs_cfg = bs_cfg.with_attested_normalization(ConstantAttestation::Exact {
                    justification: "CLI caller explicitly passed --exact-constants (propto=false)"
                        .to_owned(),
                });
            }
            BridgeStanOracle::open(bs_cfg)
                .map(StanDomainAdapter::new)
                .map_err(|e| e.to_string())
                .and_then(|oracle| {
                    let desc = oracle.descriptor();
                    let names = desc.param_names;
                    let out = if desc.affinity == ExecutionAffinity::ConcurrentWorkers {
                        plan.prepare_parallel(&oracle, &device)
                            .map_err(|e| e.to_string())
                            .and_then(|prep| {
                                run_cascade_parallel(prep, &config).map_err(|e| e.to_string())
                            })?
                    } else {
                        plan.prepare(&oracle, &device)
                            .map_err(|e| e.to_string())
                            .and_then(|prep| {
                                run_cascade_local(prep, &config).map_err(|e| e.to_string())
                            })?
                    };
                    Ok((out, names))
                })
        }
        other => Err(format!(
            "unknown --model '{other}'; expected eight_schools, neals_funnel, gmm4, or stan"
        )),
    };

    match outcome_and_names {
        Ok((outcome, names)) => {
            print_parameter_summary(&names, &outcome);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
