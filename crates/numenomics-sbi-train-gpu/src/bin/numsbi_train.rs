//! Portable Burn GPU SBI trainer CLI exporting verified `.numsbi/v1` artifacts.
//!
//! Example:
//! ```bash
//! cargo run --release --bin numsbi-train -- \
//!   --input bank.json --output model.numsbi.json --report report.json --epochs 120
//! ```

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use burn::prelude::Device;
use numenomics_sbi_train_gpu::trainer::{TrainDataset, TrainOptions, fit_and_export};

fn usage() {
    eprintln!(
        "Usage: numsbi-train --input <bank.json> --output <model.numsbi.json> \
         [--report <report.json>] [--artifact-id <id>] [--epochs <N>] [--patience <N>] \
         [--batch-size <N>] [--lr <f64>] [--wd <f32>] [--seed <u64>] [--max-vram-mib <N>] \
         [--eval-draws <N>] [--allow-dev-cuda-022]"
    );
}

fn parse_args() -> Result<(PathBuf, PathBuf, Option<PathBuf>, TrainOptions), String> {
    let mut args = env::args().skip(1);
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut report: Option<PathBuf> = None;
    let mut opts = TrainOptions::default();

    while let Some(flag) = args.next() {
        let next_val =
            |args: &mut std::iter::Skip<env::Args>, name: &str| -> Result<String, String> {
                args.next()
                    .ok_or_else(|| format!("missing value for {name}"))
            };
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(next_val(&mut args, "--input")?)),
            "--output" => output = Some(PathBuf::from(next_val(&mut args, "--output")?)),
            "--report" => report = Some(PathBuf::from(next_val(&mut args, "--report")?)),
            "--artifact-id" => opts.artifact_id = next_val(&mut args, "--artifact-id")?,
            "--epochs" => {
                opts.epochs = next_val(&mut args, "--epochs")?
                    .parse()
                    .map_err(|e| format!("invalid --epochs: {e}"))?;
            }
            "--patience" => {
                opts.patience = next_val(&mut args, "--patience")?
                    .parse()
                    .map_err(|e| format!("invalid --patience: {e}"))?;
            }
            "--batch-size" => {
                opts.batch_size = Some(
                    next_val(&mut args, "--batch-size")?
                        .parse()
                        .map_err(|e| format!("invalid --batch-size: {e}"))?,
                );
            }
            "--lr" => {
                opts.learning_rate = Some(
                    next_val(&mut args, "--lr")?
                        .parse()
                        .map_err(|e| format!("invalid --lr: {e}"))?,
                );
            }
            "--wd" => {
                opts.weight_decay = Some(
                    next_val(&mut args, "--wd")?
                        .parse()
                        .map_err(|e| format!("invalid --wd: {e}"))?,
                );
            }
            "--seed" => {
                opts.seed = next_val(&mut args, "--seed")?
                    .parse()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            "--max-vram-mib" => {
                opts.max_vram_mib = next_val(&mut args, "--max-vram-mib")?
                    .parse()
                    .map_err(|e| format!("invalid --max-vram-mib: {e}"))?;
            }
            "--eval-draws" => {
                opts.eval_n_draws = next_val(&mut args, "--eval-draws")?
                    .parse()
                    .map_err(|e| format!("invalid --eval-draws: {e}"))?;
            }
            "--allow-dev-cuda-022" => opts.allow_dev_cuda_022 = true,
            "-h" | "--help" => {
                usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let input = input.ok_or_else(|| "missing required --input <bank.json>".to_owned())?;
    let output =
        output.ok_or_else(|| "missing required --output <model.numsbi.json>".to_owned())?;
    Ok((input, output, report, opts))
}

fn main() -> ExitCode {
    let (input_path, output_path, report_path, opts) = match parse_args() {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("error: {msg}");
            usage();
            return ExitCode::from(2);
        }
    };

    let raw = match fs::read_to_string(&input_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{}`: {e}", input_path.display());
            return ExitCode::FAILURE;
        }
    };
    let dataset: TrainDataset = match serde_json::from_str(&raw) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: failed to parse TrainDataset JSON: {e}");
            return ExitCode::FAILURE;
        }
    };

    let device = Device::default();
    let out = match fit_and_export(&dataset, &opts, &device) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: fit_and_export failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    let art_json = match serde_json::to_string_pretty(&out.artifact) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to serialize .numsbi/v1 artifact: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = fs::write(&output_path, art_json) {
        eprintln!("error: failed to write `{}`: {e}", output_path.display());
        return ExitCode::FAILURE;
    }

    let rep_json = serde_json::to_string_pretty(&out.report).unwrap_or_default();
    if let Some(rp) = report_path
        && let Err(e) = fs::write(&rp, &rep_json)
    {
        eprintln!("error: failed to write `{}`: {e}", rp.display());
        return ExitCode::FAILURE;
    }
    println!("{rep_json}");
    ExitCode::SUCCESS
}
