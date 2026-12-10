//! Universal `BridgeStan` + optional `stanc3` MIR benchmark CLI for Cascade vNext vs. v0.2.
//!
//! Usage:
//! ```text
//! stan_bench --engine vnext|v02 --stan-lib model.so [--stan-data data.json] \
//!   [--stan-mir model.mir --stan-info model.info.json] \
//!   [--seed 0] [--epsilon 0.1] [--budget 5000000] [--n-chains 4] [--n-warmup 500] \
//!   [--n-draws 1000] [--json-out out.json]
//! ```

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use numenomics_engine::vnext::ClaimKind;
use numenomics_engine::{
    CascadeConfig, ExecutionDevice, HardwareProfile, InferencePlan, ResultPayload,
    StanVNextSession, UserContract, infer_vnext, run_cascade_parallel,
};
use serde::Serialize;

#[derive(Serialize)]
struct BenchOutput {
    engine: String,
    seed: u64,
    unc_dim: usize,
    constrained_dim: usize,
    param_names: Vec<String>,
    mir_level: Option<String>,
    route: String,
    completed: bool,
    wall_time_s: f64,
    n_evals: u64,
    n_divergences: u64,
    log_z: Option<f64>,
    draws_constrained: Vec<Vec<f64>>,
    draws_unconstrained: Vec<Vec<f64>>,
}

struct CliArgs {
    engine: String,
    stan_lib: PathBuf,
    stan_data: Option<PathBuf>,
    stan_mir: Option<PathBuf>,
    stan_info: Option<PathBuf>,
    seed: u64,
    epsilon: f64,
    budget: u64,
    n_chains: usize,
    n_warmup: usize,
    n_draws: usize,
    json_out: Option<PathBuf>,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut engine = "vnext".to_owned();
    let mut stan_lib: Option<PathBuf> = None;
    let mut stan_data: Option<PathBuf> = None;
    let mut stan_mir: Option<PathBuf> = None;
    let mut stan_info: Option<PathBuf> = None;
    let mut seed = 0_u64;
    let mut epsilon = 0.1_f64;
    let mut budget = 5_000_000_u64;
    let mut n_chains = 4_usize;
    let mut n_warmup = 500_usize;
    let mut n_draws = 1000_usize;
    let mut json_out: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let next_val =
            |flag: &str, it: &mut dyn Iterator<Item = String>| -> Result<String, String> {
                it.next().ok_or_else(|| format!("missing value for {flag}"))
            };
        match arg.as_str() {
            "--engine" => engine = next_val("--engine", &mut args)?,
            "--stan-lib" => stan_lib = Some(PathBuf::from(next_val("--stan-lib", &mut args)?)),
            "--stan-data" => stan_data = Some(PathBuf::from(next_val("--stan-data", &mut args)?)),
            "--stan-mir" => stan_mir = Some(PathBuf::from(next_val("--stan-mir", &mut args)?)),
            "--stan-info" => stan_info = Some(PathBuf::from(next_val("--stan-info", &mut args)?)),
            "--seed" => {
                seed = next_val("--seed", &mut args)?
                    .parse()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            "--epsilon" => {
                epsilon = next_val("--epsilon", &mut args)?
                    .parse()
                    .map_err(|e| format!("invalid --epsilon: {e}"))?;
            }
            "--budget" => {
                budget = next_val("--budget", &mut args)?
                    .parse()
                    .map_err(|e| format!("invalid --budget: {e}"))?;
            }
            "--n-chains" => {
                n_chains = next_val("--n-chains", &mut args)?
                    .parse()
                    .map_err(|e| format!("invalid --n-chains: {e}"))?;
            }
            "--n-warmup" => {
                n_warmup = next_val("--n-warmup", &mut args)?
                    .parse()
                    .map_err(|e| format!("invalid --n-warmup: {e}"))?;
            }
            "--n-draws" => {
                n_draws = next_val("--n-draws", &mut args)?
                    .parse()
                    .map_err(|e| format!("invalid --n-draws: {e}"))?;
            }
            "--json-out" => json_out = Some(PathBuf::from(next_val("--json-out", &mut args)?)),
            other => return Err(format!("unknown flag: {other}")),
        }
    }

    let stan_lib = stan_lib.ok_or_else(|| "--stan-lib is required".to_owned())?;
    Ok(CliArgs {
        engine,
        stan_lib,
        stan_data,
        stan_mir,
        stan_info,
        seed,
        epsilon,
        budget,
        n_chains,
        n_warmup,
        n_draws,
        json_out,
    })
}

#[allow(clippy::too_many_lines)]
fn run(cli: &CliArgs) -> Result<BenchOutput, String> {
    let data_json = match &cli.stan_data {
        Some(p) => Some(fs::read_to_string(p).map_err(|e| format!("read --stan-data: {e}"))?),
        None => None,
    };
    let mir_text = match &cli.stan_mir {
        Some(p) => Some(fs::read_to_string(p).map_err(|e| format!("read --stan-mir: {e}"))?),
        None => None,
    };
    let info_json = match &cli.stan_info {
        Some(p) => Some(fs::read_to_string(p).map_err(|e| format!("read --stan-info: {e}"))?),
        None => None,
    };

    #[allow(clippy::cast_possible_truncation)]
    let seed_u32 = cli.seed as u32;
    let memory_bytes = 2_usize << 30;
    let session = StanVNextSession::open(
        &cli.stan_lib,
        data_json.as_deref(),
        mir_text.as_deref(),
        info_json.as_deref(),
        seed_u32,
        memory_bytes,
    )
    .map_err(|e| format!("open BridgeStan session: {e}"))?;

    let mir_level = session.mir_level().map(|lvl| format!("{lvl:?}"));
    let unc_dim = session.unc_dim();
    let constrained_dim = session.constrained_dim();
    let param_names = session.param_names().to_vec();

    match cli.engine.as_str() {
        "vnext" => {
            let n_cores = std::thread::available_parallelism().map_or(2, std::num::NonZero::get);
            let hw = HardwareProfile::multicore(1.0, n_cores, n_cores.max(4), 1024);
            #[allow(clippy::cast_possible_truncation)]
            let contract = UserContract {
                epsilon: cli.epsilon,
                budget_evals: cli.budget as usize,
                seed: cli.seed,
                ..UserContract::default()
            };
            let t0 = Instant::now();
            let outcome = infer_vnext(session.model_input(), &hw, &contract)
                .map_err(|e| format!("vnext infer failed: {e}"))?;
            let wall_time_s = t0.elapsed().as_secs_f64();
            let completed = outcome.is_completed();
            let res = outcome.result();
            let draws_unconstrained = if res.full_draws.is_empty() {
                res.draws.clone()
            } else {
                res.full_draws.clone()
            };
            let draws_constrained = session
                .constrain_draws(&draws_unconstrained)
                .map_err(|e| format!("constrain draws: {e}"))?;
            Ok(BenchOutput {
                engine: "Cascade_vNext".to_owned(),
                seed: cli.seed,
                unc_dim,
                constrained_dim,
                param_names,
                mir_level,
                route: format!("{:?}", res.route),
                completed,
                wall_time_s,
                n_evals: res.diagnostics.n_evals,
                n_divergences: res.diagnostics.divergences,
                log_z: res.claim(ClaimKind::Evidence).map(|c| c.value),
                draws_constrained,
                draws_unconstrained,
            })
        }
        "v02" => {
            let device = ExecutionDevice::cpu();
            let plan = InferencePlan::nuts(cli.n_chains, cli.n_warmup, cli.n_draws, cli.seed);
            let cfg = CascadeConfig::default();
            let prep = plan
                .prepare_parallel(session.stan_oracle(), &device)
                .map_err(|e| format!("v0.2 prepare_parallel: {e}"))?;
            let t0 = Instant::now();
            let out = run_cascade_parallel(prep, &cfg)
                .map_err(|e| format!("v0.2 run_cascade_parallel: {e}"))?;
            let wall_time_s = t0.elapsed().as_secs_f64();
            let mut draws_unconstrained = Vec::with_capacity(cli.n_chains * cli.n_draws);
            let mut n_divergences = 0_u64;
            let n_evals = 0_u64;
            match out.result.payload() {
                ResultPayload::ChainDraws { data, diagnostics } => {
                    n_divergences = diagnostics.n_divergent;
                    for c in 0..cli.n_chains {
                        for d in 0..cli.n_draws {
                            let mut row = Vec::with_capacity(unc_dim);
                            for p in 0..unc_dim {
                                row.push(data.get(d, c, p).unwrap_or(f64::NAN));
                            }
                            draws_unconstrained.push(row);
                        }
                    }
                }
                ResultPayload::WeightedParticles { data, .. } => {
                    let n_total = cli.n_chains * cli.n_draws;
                    let n_p = data.n_particles;
                    if n_p > 0 && data.n_params == unc_dim && n_total > 0 {
                        let max_lw = data
                            .log_weights
                            .iter()
                            .copied()
                            .fold(f64::NEG_INFINITY, f64::max);
                        if max_lw.is_finite() {
                            let mut cdf: Vec<(usize, f64)> = Vec::with_capacity(n_p);
                            let mut acc = 0.0_f64;
                            for (i, &lw) in data.log_weights.iter().enumerate() {
                                let w = if lw.is_finite() {
                                    (lw - max_lw).exp()
                                } else {
                                    0.0
                                };
                                if w > 0.0 {
                                    acc += w;
                                    cdf.push((i, acc));
                                }
                            }
                            if acc.is_finite() && acc > 0.0 && !cdf.is_empty() {
                                // Deterministic SplitMix64 offset in [0, 1) for systematic resampling.
                                let mut z = cli.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                                z ^= z >> 31;
                                #[allow(clippy::cast_precision_loss)]
                                let u0 = ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
                                let mut pos = 0usize;
                                #[allow(clippy::cast_precision_loss)]
                                let denom = n_total as f64;
                                for k in 0..n_total {
                                    #[allow(clippy::cast_precision_loss)]
                                    let target = ((k as f64 + u0) / denom) * acc;
                                    while pos + 1 < cdf.len() && cdf[pos].1 <= target {
                                        pos += 1;
                                    }
                                    let start = cdf[pos].0 * unc_dim;
                                    draws_unconstrained
                                        .push(data.particles[start..start + unc_dim].to_vec());
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            let draws_constrained = session
                .constrain_draws(&draws_unconstrained)
                .map_err(|e| format!("constrain draws: {e}"))?;
            Ok(BenchOutput {
                engine: "Cascade_v02".to_owned(),
                seed: cli.seed,
                unc_dim,
                constrained_dim,
                param_names,
                mir_level,
                route: format!("{:?}", out.route),
                completed: true,
                wall_time_s,
                n_evals,
                n_divergences,
                log_z: None,
                draws_constrained,
                draws_unconstrained,
            })
        }
        other => Err(format!(
            "unknown --engine '{other}' (expected vnext or v02)"
        )),
    }
}

fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("stan_bench error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let out = match run(&cli) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("stan_bench failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let json = match serde_json::to_string(&out) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("json serialize failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(path) = &cli.json_out {
        if let Err(e) = fs::write(path, json) {
            eprintln!("write {} failed: {e}", path.display());
            return ExitCode::FAILURE;
        }
    } else {
        println!("{json}");
    }
    ExitCode::SUCCESS
}
