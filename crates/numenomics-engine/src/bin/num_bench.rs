//! Self-hosted native `.num` / zero-`stanc` `.stan` Cascade benchmark CLI.
//!
//! Emits the exact `BenchOutput` schema expected by `apin` (plus native compiler
//! observability fields) with zero `stanc3` / C++ / `BridgeStan` compilation at eval time.
//!
//! Usage:
//! ```text
//! num_bench (--num-model model.num | --stan-import model.stan) [--data data.json] \
//!   [--regime native|ported|blackbox] [--model-name NAME] [--rebase-1based a,b] \
//!   [--seed 0] [--budget 0] [--max-seconds S] [--n-chains 4] [--n-draws 1000] \
//!   [--warmup-frac 0.30] [--threads K] [--with-evidence] \
//!   [--force-kernel walnuts|row|bridge|imh] [--probe-parity probes.json] \
//!   [--json-out out.json]
//! ```

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use numenomics_engine::cascade::CascadeKernel;
use numenomics_engine::{CascadeRegime, NativeCascadeSession, NativeRunConfig};
use numenomics_model::Posterior;
use serde::Serialize;

struct CliArgs {
    num_model: Option<PathBuf>,
    stan_import: Option<PathBuf>,
    data: Option<PathBuf>,
    regime: Option<CascadeRegime>,
    model_name: Option<String>,
    rebase_1based: Vec<String>,
    seed: u64,
    max_evals: usize,
    max_seconds: Option<f64>,
    n_chains: usize,
    n_draws: usize,
    warmup_frac: f64,
    threads: Option<usize>,
    with_evidence: bool,
    force_kernel: Option<CascadeKernel>,
    probe_parity: Option<PathBuf>,
    json_out: Option<PathBuf>,
}

fn parse_kernel(raw: &str) -> Result<CascadeKernel, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "walnuts" | "adaptive_walnuts" | "adaptive-walnuts" => Ok(CascadeKernel::AdaptiveWalnuts),
        "row" | "row_mhmc" | "row-mhmc" => Ok(CascadeKernel::RowMhmc),
        "bridge" | "multichart" | "multi_chart_bridge" => Ok(CascadeKernel::MultiChartBridge),
        "imh" | "student_imh" | "frozen_student_imh" => Ok(CascadeKernel::FrozenStudentImh),
        other => Err(format!(
            "unknown --force-kernel '{other}' (expected walnuts, row, bridge, or imh)"
        )),
    }
}

#[allow(clippy::too_many_lines)]
fn parse_args() -> Result<CliArgs, String> {
    let mut num_model: Option<PathBuf> = None;
    let mut stan_import: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut regime: Option<CascadeRegime> = None;
    let mut model_name: Option<String> = None;
    let mut rebase_1based: Vec<String> = Vec::new();
    let mut seed = 0_u64;
    let mut max_evals = 0_usize;
    let mut max_seconds: Option<f64> = None;
    let mut n_chains = 4_usize;
    let mut n_draws = 1000_usize;
    let mut warmup_frac = 0.30_f64;
    let mut threads: Option<usize> = None;
    let mut with_evidence = false;
    let mut force_kernel: Option<CascadeKernel> = None;
    let mut probe_parity: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let next_val =
            |flag: &str, it: &mut dyn Iterator<Item = String>| -> Result<String, String> {
                it.next().ok_or_else(|| format!("missing value for {flag}"))
            };
        match arg.as_str() {
            "--num-model" => num_model = Some(PathBuf::from(next_val("--num-model", &mut args)?)),
            "--stan-import" => {
                stan_import = Some(PathBuf::from(next_val("--stan-import", &mut args)?));
            }
            "--data" => data = Some(PathBuf::from(next_val("--data", &mut args)?)),
            "--regime" => {
                regime = Some(CascadeRegime::parse(&next_val("--regime", &mut args)?)?);
            }
            "--model-name" => model_name = Some(next_val("--model-name", &mut args)?),
            "--rebase-1based" => {
                let raw = next_val("--rebase-1based", &mut args)?;
                rebase_1based.extend(
                    raw.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned),
                );
            }
            "--seed" => {
                seed = next_val("--seed", &mut args)?
                    .parse()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            "--budget" | "--max-evals" => {
                max_evals = next_val(&arg, &mut args)?
                    .parse()
                    .map_err(|e| format!("invalid {arg}: {e}"))?;
            }
            "--max-seconds" => {
                max_seconds = Some(
                    next_val("--max-seconds", &mut args)?
                        .parse()
                        .map_err(|e| format!("invalid --max-seconds: {e}"))?,
                );
            }
            "--n-chains" => {
                n_chains = next_val("--n-chains", &mut args)?
                    .parse()
                    .map_err(|e| format!("invalid --n-chains: {e}"))?;
            }
            "--n-draws" => {
                n_draws = next_val("--n-draws", &mut args)?
                    .parse()
                    .map_err(|e| format!("invalid --n-draws: {e}"))?;
            }
            "--warmup-frac" => {
                warmup_frac = next_val("--warmup-frac", &mut args)?
                    .parse()
                    .map_err(|e| format!("invalid --warmup-frac: {e}"))?;
            }
            "--threads" => {
                threads = Some(
                    next_val("--threads", &mut args)?
                        .parse()
                        .map_err(|e| format!("invalid --threads: {e}"))?,
                );
            }
            "--with-evidence" => with_evidence = true,
            "--force-kernel" => {
                force_kernel = Some(parse_kernel(&next_val("--force-kernel", &mut args)?)?);
            }
            "--probe-parity" => {
                probe_parity = Some(PathBuf::from(next_val("--probe-parity", &mut args)?));
            }
            "--json-out" => json_out = Some(PathBuf::from(next_val("--json-out", &mut args)?)),
            other => return Err(format!("unknown flag: {other}")),
        }
    }

    if num_model.is_none() && stan_import.is_none() {
        return Err("either --num-model or --stan-import is required".to_owned());
    }
    if num_model.is_some() && stan_import.is_some() {
        return Err("specify only one of --num-model or --stan-import".to_owned());
    }

    Ok(CliArgs {
        num_model,
        stan_import,
        data,
        regime,
        model_name,
        rebase_1based,
        seed,
        max_evals,
        max_seconds,
        n_chains,
        n_draws,
        warmup_frac,
        threads,
        with_evidence,
        force_kernel,
        probe_parity,
        json_out,
    })
}

#[derive(Serialize)]
struct ProbeReport {
    regime: String,
    unc_dim: usize,
    reduced_dim: usize,
    constrained_dim: usize,
    param_names: Vec<String>,
    reduced_param_names: Vec<String>,
    provenance: String,
    probes: Vec<numenomics_engine::ParityProbeResult>,
}

fn open_session(cli: &CliArgs) -> Result<NativeCascadeSession, String> {
    if let Some(num_path) = &cli.num_model {
        let regime = cli.regime.unwrap_or(CascadeRegime::FullNative);
        NativeCascadeSession::open_num_file_with_rebase(
            num_path,
            cli.data.as_deref(),
            regime,
            cli.model_name.as_deref(),
            &cli.rebase_1based,
        )
    } else if let Some(stan_path) = &cli.stan_import {
        if let Some(r) = cli.regime
            && r != CascadeRegime::Ported
        {
            return Err(format!(
                "--stan-import only supports --regime ported, got {}",
                r.as_str()
            ));
        }
        NativeCascadeSession::open_stan_import_file(
            stan_path,
            cli.data.as_deref(),
            cli.model_name.as_deref(),
            &cli.rebase_1based,
        )
    } else {
        Err("either --num-model or --stan-import is required".to_owned())
    }
}

fn emit_json(json: &str, out: Option<&PathBuf>) -> Result<(), String> {
    if let Some(path) = out {
        fs::write(path, json).map_err(|e| format!("write {} failed: {e}", path.display()))
    } else {
        println!("{json}");
        Ok(())
    }
}

fn run(cli: &CliArgs) -> Result<(), String> {
    let session = open_session(cli)?;

    if let Some(probe_path) = &cli.probe_parity {
        let raw = fs::read_to_string(probe_path)
            .map_err(|e| format!("read --probe-parity {}: {e}", probe_path.display()))?;
        let points: Vec<Vec<f64>> =
            serde_json::from_str(&raw).map_err(|e| format!("parse --probe-parity JSON: {e}"))?;
        let probes = session.probe_unconstrained(&points)?;
        let reduced_param_names: Vec<String> = session
            .posterior()
            .layout()
            .vars
            .iter()
            .flat_map(|v| {
                if v.len == 1 {
                    vec![v.name.clone()]
                } else {
                    (0..v.len)
                        .map(|i| format!("{}.{}", v.name, i + 1))
                        .collect()
                }
            })
            .collect();
        let report = ProbeReport {
            regime: session.regime().as_str().to_owned(),
            unc_dim: session.unc_dim(),
            reduced_dim: session.reduced_dim(),
            constrained_dim: session.constrained_dim(),
            param_names: session.param_names().to_vec(),
            reduced_param_names,
            provenance: format!("{:?}", session.provenance()),
            probes,
        };
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("serialize probe report: {e}"))?;
        return emit_json(&json, cli.json_out.as_ref());
    }

    let cfg = NativeRunConfig {
        seed: cli.seed,
        max_evals: cli.max_evals,
        max_seconds: cli.max_seconds,
        n_chains: cli.n_chains,
        draws_per_chain: cli.n_draws,
        warmup_frac: cli.warmup_frac,
        threads: cli.threads,
        parallel_chains: None,
        with_evidence: cli.with_evidence,
        force_kernel: cli.force_kernel,
        ..NativeRunConfig::default()
    };
    let result = session.run(&cfg)?;
    let json =
        serde_json::to_string(&result.bench).map_err(|e| format!("serialize BenchOutput: {e}"))?;
    emit_json(&json, cli.json_out.as_ref())
}

fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("num_bench error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = run(&cli) {
        eprintln!("num_bench failed: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
