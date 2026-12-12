//! CLI runner for the Complete Paper Eval & Anti-Overfitting Held-Out OOD Suite.

#![allow(clippy::cast_precision_loss)]

use std::env;
use std::fs;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use paper_evals::runners::{methods_for_suite, run_method};
use paper_evals::suites::build_targets;
use paper_evals::{EvalRecord, EvalTarget, Suite};

struct CliArgs {
    suite: Option<Suite>,
    target_filter: Option<String>,
    method_filter: Option<String>,
    seeds: u64,
    timeout_secs: u64,
    json_out: Option<String>,
    worker: bool,
    worker_seed: u64,
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().collect();
    let mut suite = None;
    let mut target_filter = None;
    let mut method_filter = None;
    let mut seeds = 3_u64;
    let mut timeout_secs = 30_u64;
    let mut json_out = None;
    let mut worker = false;
    let mut worker_seed = 0_u64;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" => {
                i += 1;
                let val = args.get(i).ok_or("--suite requires a value")?;
                if val != "all" {
                    suite =
                        Some(Suite::parse(val).ok_or_else(|| format!("unknown suite '{val}'"))?);
                }
            }
            "--target" => {
                i += 1;
                target_filter = Some(args.get(i).ok_or("--target requires a value")?.clone());
            }
            "--method" => {
                i += 1;
                method_filter = Some(args.get(i).ok_or("--method requires a value")?.clone());
            }
            "--seeds" => {
                i += 1;
                seeds = args
                    .get(i)
                    .ok_or("--seeds requires a value")?
                    .parse()
                    .map_err(|_| "--seeds must be an integer")?;
            }
            "--timeout-secs" => {
                i += 1;
                timeout_secs = args
                    .get(i)
                    .ok_or("--timeout-secs requires a value")?
                    .parse()
                    .map_err(|_| "--timeout-secs must be an integer")?;
            }
            "--json-out" => {
                i += 1;
                json_out = Some(args.get(i).ok_or("--json-out requires a value")?.clone());
            }
            "--worker" => {
                worker = true;
            }
            "--seed" => {
                i += 1;
                worker_seed = args
                    .get(i)
                    .ok_or("--seed requires a value")?
                    .parse()
                    .map_err(|_| "--seed must be an integer")?;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: paper_evals --suite <all|nuts_hmc|challenging_geometries|pathfinder|bayesflow_sbi|ood_heldout> (alias: nutpie) [--target <name>] [--seeds <N>] [--timeout-secs <S>] [--json-out <path>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    Ok(CliArgs {
        suite,
        target_filter,
        method_filter,
        seeds,
        timeout_secs,
        json_out,
        worker,
        worker_seed,
    })
}

fn run_subprocess_with_timeout(
    exe: &std::path::Path,
    target: &dyn EvalTarget,
    method: &str,
    seed: u64,
    timeout_secs: u64,
) -> EvalRecord {
    let suite = target.suite();
    let target_name = target.name();
    let dim = target.dim();
    let locked_ood = target.locked_ood();
    let t0 = Instant::now();
    let mut child = match Command::new(exe)
        .arg("--worker")
        .arg("--suite")
        .arg(suite.as_str())
        .arg("--target")
        .arg(target_name)
        .arg("--method")
        .arg(method)
        .arg("--seed")
        .arg(seed.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return EvalRecord {
                suite: suite.as_str().to_string(),
                target: target_name.to_string(),
                dim,
                locked_ood,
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
                status: format!("spawn_error:{e}"),
            };
        }
    };

    let deadline = Duration::from_secs(timeout_secs);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let output = child.wait_with_output();
                if let Ok(out) = output
                    && status.success()
                    && let Ok(rec) = serde_json::from_slice::<EvalRecord>(&out.stdout)
                {
                    return rec;
                }
                return EvalRecord {
                    suite: suite.as_str().to_string(),
                    target: target_name.to_string(),
                    dim,
                    locked_ood,
                    method: method.to_string(),
                    seed,
                    time_s: t0.elapsed().as_secs_f64(),
                    evals: 0,
                    divs: 0,
                    max_rhat: None,
                    min_ess: None,
                    ess_per_s: None,
                    mean_err: None,
                    sd_err: None,
                    sliced_w1: None,
                    draws: None,
                    status: format!("worker_failed:{}", status),
                };
            }
            Ok(None) => {
                if t0.elapsed() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return EvalRecord {
                        suite: suite.as_str().to_string(),
                        target: target_name.to_string(),
                        dim,
                        locked_ood,
                        method: method.to_string(),
                        seed,
                        time_s: t0.elapsed().as_secs_f64(),
                        evals: 0,
                        divs: 0,
                        max_rhat: None,
                        min_ess: None,
                        ess_per_s: None,
                        mean_err: None,
                        sd_err: None,
                        sliced_w1: None,
                        draws: None,
                        status: "timeout".to_string(),
                    };
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                return EvalRecord {
                    suite: suite.as_str().to_string(),
                    target: target_name.to_string(),
                    dim,
                    locked_ood,
                    method: method.to_string(),
                    seed,
                    time_s: t0.elapsed().as_secs_f64(),
                    evals: 0,
                    divs: 0,
                    max_rhat: None,
                    min_ess: None,
                    ess_per_s: None,
                    mean_err: None,
                    sd_err: None,
                    sliced_w1: None,
                    draws: None,
                    status: format!("wait_error:{e}"),
                };
            }
        }
    }
}

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Argument error: {e}");
            std::process::exit(2);
        }
    };

    if cli.worker {
        let targets = build_targets(cli.suite);
        let t_name = cli.target_filter.as_deref().unwrap_or("");
        let m_name = cli.method_filter.as_deref().unwrap_or("");
        let target = targets
            .into_iter()
            .find(|t| t.name() == t_name)
            .unwrap_or_else(|| {
                eprintln!("Unknown target '{t_name}'");
                std::process::exit(2);
            });
        let rec = run_method(&target, m_name, cli.worker_seed);
        println!(
            "{}",
            serde_json::to_string(&rec).expect("serialize EvalRecord")
        );
        return;
    }

    let exe = env::current_exe().expect("current_exe");
    let targets = build_targets(cli.suite);
    let mut records = Vec::new();

    for target in &targets {
        if let Some(ref tf) = cli.target_filter
            && target.name() != tf
        {
            continue;
        }
        let methods = methods_for_suite(target.suite());
        for &method in methods {
            if let Some(ref mf) = cli.method_filter
                && method != mf
            {
                continue;
            }
            for seed in 0..cli.seeds {
                let rec = run_subprocess_with_timeout(
                    &exe,
                    target.as_ref(),
                    method,
                    seed,
                    cli.timeout_secs,
                );
                eprintln!(
                    "[{}/{}] method={} seed={} status={} time={:.3}s evals={} rhat={:?} ess={:?}",
                    rec.suite,
                    rec.target,
                    rec.method,
                    rec.seed,
                    rec.status,
                    rec.time_s,
                    rec.evals,
                    rec.max_rhat,
                    rec.min_ess
                );
                records.push(rec);
            }
        }
    }

    let json = serde_json::to_string_pretty(&records).expect("serialize records");
    if let Some(path) = cli.json_out {
        if let Some(parent) = std::path::Path::new(&path).parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&path, &json).expect("write json_out");
        eprintln!("Wrote {} records to {path}", records.len());
    } else {
        println!("{json}");
    }
}
