//! Verifiable speedup receipts (`numenomics bench --card --svg`).
//!
//! Inspired by `cargo bloodrust card --before --after --svg`, this command compiles
//! a model at `optimize = 0` (baseline) and `optimize = 6` (certified passes), replays
//! every emitted certificate, executes a live differential Bayes-factorization
//! parity check against the zero-shared-kernel Reference Interpreter, and renders
//! a compact terminal card, self-contained dark-slate SVG, and/or JSON report.

use crate::{
    AUDIT_TOL, build_theta_probes, compile_file, constrain_to_unconstrained, count_state_coords,
    differential_bayes_audit, fmt_json_string, load_json_data, probe_value_for_var,
    replay_all_certificates, short_hex,
};
use numenomics_model::{Model, Outcome, Posterior, Support};
use numenomics_passes::{BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan};
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Number of unmeasured warmup `value_grad` calls before timing.
const WARMUP_EVALS: usize = 5;

/// Default timed `value_grad` iterations per phase.
pub(crate) const DEFAULT_BENCH_ITERS: usize = 200;

/// Arguments for `numenomics bench`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Path to JSON data file.
    pub data: PathBuf,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Number of timed `value_grad` iterations per phase.
    pub iters: usize,
    /// Render the `bloodrust`-style terminal speedup receipt card.
    pub card: bool,
    /// Optional output path for a self-contained dark-slate SVG receipt card.
    pub svg: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Complete benchmark receipt combining timing, dimension collapse, certificates, and parity.
#[derive(Debug, Clone)]
struct BenchReceipt {
    model_name: String,
    model_hash: String,
    before_dim: usize,
    after_dim: usize,
    dim_reduction_pct: f64,
    before_us: Option<f64>,
    baseline_note: Option<String>,
    after_us: f64,
    speedup: Option<f64>,
    iters: usize,
    parity_passed: bool,
    max_diff: f64,
    certificates_verified: usize,
    hardware: String,
    reproduce: String,
}

/// Executes `numenomics bench`.
///
/// # Errors
/// Returns an error if compilation, certificate replay, binding, parity audit,
/// SVG writing, or JSON serialization fails.
pub(crate) fn cmd_bench(args: &BenchArgs) -> Result<String, String> {
    let receipt = run_bench(args)?;
    let card_text = format_card(&receipt);

    if let Some(svg_path) = &args.svg {
        let svg = render_svg(&receipt);
        write_svg(svg_path, &svg)?;
    }

    let output = if args.json {
        let doc = receipt_to_json(&receipt, &card_text, args.svg.as_deref());
        fmt_json_string(&doc)?
    } else {
        card_text
    };

    if receipt.parity_passed {
        Ok(output)
    } else {
        Err(output)
    }
}

fn run_bench(args: &BenchArgs) -> Result<BenchReceipt, String> {
    let model = compile_file(&args.file, args.model.as_deref())?;
    let bound = load_json_data(&args.data, &model)?;

    let (before_dim, before_us, baseline_note) = measure_baseline(&model, &bound, args.iters)?;

    let opt_plan = compile_plan(
        &model,
        CompileOptions {
            optimize: 6,
            certified: true,
        },
    )
    .map_err(|err| format!("optimized compile_plan (optimize=6) failed: {err}"))?;

    let (replayed, _, _) = replay_all_certificates(&opt_plan)?;
    let certificates_verified = replayed.len();

    let after_dim = count_state_coords(
        &opt_plan.post_constrained.state_vars,
        &opt_plan.model,
        &bound.dim_sizes,
    );
    let opt_posterior = ReducedPosterior::bind(opt_plan.clone(), &bound)?;
    let opt_probe = build_probe_q(&opt_plan, &opt_posterior);
    let after_us = time_value_grad(&opt_posterior, &opt_probe, args.iters)?;

    let max_diff = differential_bayes_audit(&opt_plan, &bound)?;
    let parity_passed = max_diff < AUDIT_TOL;

    let dim_reduction_pct = compute_dim_reduction_pct(before_dim, after_dim);
    let speedup = before_us.map(|base| base / after_us.max(1e-6));
    let hardware = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let reproduce = format_reproduce_cmd(args);

    Ok(BenchReceipt {
        model_name: model.name,
        model_hash: opt_plan.model_hash.to_hex(),
        before_dim,
        after_dim,
        dim_reduction_pct,
        before_us,
        baseline_note,
        after_us,
        speedup,
        iters: args.iters,
        parity_passed,
        max_diff,
        certificates_verified,
        hardware,
        reproduce,
    })
}

fn measure_baseline(
    model: &Model,
    bound: &BoundData,
    iters: usize,
) -> Result<(usize, Option<f64>, Option<String>), String> {
    let base_plan = compile_plan(
        model,
        CompileOptions {
            optimize: 0,
            certified: false,
        },
    )
    .map_err(|err| format!("baseline compile_plan (optimize=0) failed: {err}"))?;

    let before_dim = count_state_coords(
        &base_plan.pre_density.state_vars,
        &base_plan.model,
        &bound.dim_sizes,
    );

    match ReducedPosterior::bind(base_plan.clone(), bound) {
        Ok(posterior) => {
            let probe = build_probe_q(&base_plan, &posterior);
            let median_us = time_value_grad(&posterior, &probe, iters)?;
            Ok((before_dim, Some(median_us), None))
        }
        Err(bind_err) => {
            let note = if model_has_discrete_latent(model) {
                "requires Pass 3 discrete marginalization".to_owned()
            } else {
                bind_err
            };
            Ok((before_dim, None, Some(note)))
        }
    }
}

fn model_has_discrete_latent(model: &Model) -> bool {
    model
        .vars
        .iter()
        .any(|var| matches!(var.ty.support, Support::Finite(_)))
}

fn build_probe_q(plan: &CompiledPlan, posterior: &ReducedPosterior) -> Vec<f64> {
    let dim = posterior.layout().total_dim;
    if let Ok(probes) = build_theta_probes(plan, 1)
        && let Some(theta) = probes.first()
    {
        if !posterior.layout().unconstrained {
            return theta.clone();
        }
        if let Ok((unconstrained_q, _)) = constrain_to_unconstrained(plan, theta) {
            return unconstrained_q;
        }
    }
    if !posterior.layout().unconstrained {
        let mut fallback = Vec::with_capacity(dim);
        for (idx, var) in plan.post_constrained.state_vars.iter().enumerate() {
            fallback.push(probe_value_for_var(plan, var, idx, 0).unwrap_or(0.25));
        }
        if fallback.len() == dim {
            return fallback;
        }
    }
    vec![0.0_f64; dim]
}

fn time_value_grad(
    posterior: &ReducedPosterior,
    probe: &[f64],
    iters: usize,
) -> Result<f64, String> {
    let mut grad = vec![0.0_f64; probe.len()];
    let mut evaluator = posterior.evaluator();

    for _ in 0..WARMUP_EVALS {
        match evaluator.value_grad(probe, &mut grad) {
            Outcome::Finite(_) => {}
            Outcome::OutsideSupport => {
                return Err("benchmark probe landed outside model support".to_owned());
            }
            Outcome::Fault { kind, message, .. } => {
                return Err(format!("benchmark evaluator fault ({kind}): {message}"));
            }
        }
    }

    let mut timings = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        let outcome = evaluator.value_grad(probe, &mut grad);
        let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
        match outcome {
            Outcome::Finite(_) => timings.push(elapsed_us),
            Outcome::OutsideSupport => {
                return Err("benchmark probe landed outside model support".to_owned());
            }
            Outcome::Fault { kind, message, .. } => {
                return Err(format!("benchmark evaluator fault ({kind}): {message}"));
            }
        }
    }

    Ok(median_f64(&mut timings))
}

fn median_f64(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let len = values.len();
    if len == 0 {
        return 0.0;
    }
    let mid = len / 2;
    if len % 2 == 1 {
        values[mid]
    } else {
        f64::midpoint(values[mid - 1], values[mid])
    }
}

#[allow(clippy::cast_precision_loss)]
fn compute_dim_reduction_pct(before_dim: usize, after_dim: usize) -> f64 {
    if before_dim == 0 || after_dim >= before_dim {
        return 0.0;
    }
    ((before_dim - after_dim) as f64 / before_dim as f64) * 100.0
}

fn format_reproduce_cmd(args: &BenchArgs) -> String {
    let mut cmd = format!(
        "numenomics bench {} --data {}",
        args.file.display(),
        args.data.display()
    );
    if let Some(model) = &args.model {
        let _ = write!(cmd, " --model {model}");
    }
    let _ = write!(cmd, " --iters {} --card", args.iters);
    cmd
}

fn format_card(receipt: &BenchReceipt) -> String {
    let short_hash = short_hex_len(&receipt.model_hash, 12);
    let parity_label = if receipt.parity_passed {
        "PASS"
    } else {
        "FAIL"
    };

    let mut out = String::new();
    let _ = writeln!(out, "numenomics speedup receipt");
    let _ = writeln!(out, "model       {} ({short_hash})", receipt.model_name);
    let _ = writeln!(
        out,
        "dims        {} -> {}  ({:.2}% reduced)",
        receipt.before_dim, receipt.after_dim, receipt.dim_reduction_pct
    );

    if let Some(before_us) = receipt.before_us {
        let _ = writeln!(
            out,
            "before      {before_us:>7.3} us/grad  (optimize=0, {}d)",
            receipt.before_dim
        );
    } else {
        let note = receipt
            .baseline_note
            .as_deref()
            .unwrap_or("baseline bind unavailable");
        let _ = writeln!(
            out,
            "before      n/a  (optimize=0, {}d; {note})",
            receipt.before_dim
        );
    }

    let _ = writeln!(
        out,
        "after       {:>7.3} us/grad  (optimize=6, {}d)",
        receipt.after_us, receipt.after_dim
    );

    if let Some(speedup) = receipt.speedup {
        let _ = writeln!(
            out,
            "  {speedup:.2}x faster (wall median, {} iters)",
            receipt.iters
        );
    } else {
        let _ = writeln!(
            out,
            "  {:.2}% dims reduced (optimize=6 wall median, {} iters)",
            receipt.dim_reduction_pct, receipt.iters
        );
    }

    let _ = writeln!(
        out,
        "parity {parity_label} (max_diff {:.1e})   certs {} VERIFIED   hardware {}",
        receipt.max_diff, receipt.certificates_verified, receipt.hardware
    );
    let _ = writeln!(out, "reproduce: {}", receipt.reproduce);
    out
}

fn render_svg(receipt: &BenchReceipt) -> String {
    const BAR_MAX_W: f64 = 330.0;

    let short_hash = xml_escape(short_hex_len(&receipt.model_hash, 12));
    let model_name = xml_escape(&receipt.model_name);
    let hardware = xml_escape(&receipt.hardware);
    let parity_label = if receipt.parity_passed {
        "PASS"
    } else {
        "FAIL"
    };
    let parity_color = if receipt.parity_passed {
        "#34d399"
    } else {
        "#f87171"
    };

    let (before_bar_w, after_bar_w, before_label, after_label, badge_text) =
        compute_svg_metrics(receipt, BAR_MAX_W);
    let before_label_esc = xml_escape(&before_label);
    let after_label_esc = xml_escape(&after_label);
    let badge_esc = xml_escape(&badge_text);
    let subtitle = xml_escape(&format!(
        "{} -> {} dims ({:.2}% reduced)  |  {} iters",
        receipt.before_dim, receipt.after_dim, receipt.dim_reduction_pct, receipt.iters
    ));

    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="640" height="240" viewBox="0 0 640 240" role="img" aria-label="numenomics speedup receipt">
  <rect width="640" height="240" rx="14" fill="#0f172a"/>
  <rect x="1" y="1" width="638" height="238" rx="13" fill="none" stroke="#334155" stroke-width="1"/>
  <text x="28" y="38" fill="#94a3b8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12" letter-spacing="1">NUMENOMICS SPEEDUP RECEIPT</text>
  <text x="28" y="68" fill="#f8fafc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="22" font-weight="700">{model_name} <tspan fill="#64748b" font-size="14" font-weight="400">({short_hash})</tspan></text>
  <text x="28" y="91" fill="#cbd5e1" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">{subtitle}</text>
  <rect x="466" y="28" width="146" height="44" rx="10" fill="#1e293b" stroke="#38bdf8" stroke-width="1.5"/>
  <text x="539" y="55" text-anchor="middle" fill="#38bdf8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="16" font-weight="700">{badge_esc}</text>
  <text x="28" y="130" fill="#94a3b8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">before (opt=0)</text>
  <rect x="150" y="117" width="{BAR_MAX_W:.1}" height="18" rx="4" fill="#1e293b"/>
  <rect x="150" y="117" width="{before_bar_w:.1}" height="18" rx="4" fill="#64748b"/>
  <text x="492" y="130" fill="#e2e8f0" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">{before_label_esc}</text>
  <text x="28" y="164" fill="#38bdf8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">after  (opt=6)</text>
  <rect x="150" y="151" width="{BAR_MAX_W:.1}" height="18" rx="4" fill="#1e293b"/>
  <rect x="150" y="151" width="{after_bar_w:.1}" height="18" rx="4" fill="#38bdf8"/>
  <text x="492" y="164" fill="#f8fafc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">{after_label_esc}</text>
  <line x1="28" y1="190" x2="612" y2="190" stroke="#1e293b" stroke-width="1"/>
  <text x="28" y="214" fill="{parity_color}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12" font-weight="700">parity {parity_label} ({max_diff:.1e})</text>
  <text x="242" y="214" fill="#34d399" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">certs {certs} VERIFIED</text>
  <text x="612" y="214" text-anchor="end" fill="#94a3b8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">{hardware}</text>
</svg>
"##,
        max_diff = receipt.max_diff,
        certs = receipt.certificates_verified,
    )
}

#[allow(clippy::cast_precision_loss)]
fn compute_svg_metrics(
    receipt: &BenchReceipt,
    bar_max_w: f64,
) -> (f64, f64, String, String, String) {
    if let (Some(before_us), Some(speedup)) = (receipt.before_us, receipt.speedup) {
        let peak = before_us.max(receipt.after_us).max(1e-6);
        let before_w = ((before_us / peak) * bar_max_w).max(8.0);
        let after_w = ((receipt.after_us / peak) * bar_max_w).max(8.0);
        (
            before_w,
            after_w,
            format!("{before_us:.3} us/grad"),
            format!("{:.3} us/grad", receipt.after_us),
            format!("{speedup:.2}x faster"),
        )
    } else {
        let peak = receipt.before_dim.max(receipt.after_dim).max(1) as f64;
        let before_w = ((receipt.before_dim as f64 / peak) * bar_max_w).max(8.0);
        let after_w = ((receipt.after_dim as f64 / peak) * bar_max_w).max(8.0);
        (
            before_w,
            after_w,
            format!("{}d (n/a)", receipt.before_dim),
            format!("{:.3} us/grad", receipt.after_us),
            format!("-{:.1}% dims", receipt.dim_reduction_pct),
        )
    }
}

fn write_svg(path: &Path, svg: &str) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "failed to create SVG parent directory `{}`: {err}",
                parent.display()
            )
        })?;
    }
    fs::write(path, svg)
        .map_err(|err| format!("failed to write SVG receipt `{}`: {err}", path.display()))
}

fn receipt_to_json(receipt: &BenchReceipt, card_text: &str, svg_path: Option<&Path>) -> Value {
    json!({
        "model": receipt.model_name,
        "model_hash": receipt.model_hash,
        "model_hash_short": short_hex(&receipt.model_hash),
        "before_dim": receipt.before_dim,
        "after_dim": receipt.after_dim,
        "dim_reduction_pct": receipt.dim_reduction_pct,
        "before_us": receipt.before_us,
        "baseline_note": receipt.baseline_note,
        "after_us": receipt.after_us,
        "speedup": receipt.speedup,
        "iters": receipt.iters,
        "parity_passed": receipt.parity_passed,
        "max_diff": receipt.max_diff,
        "certificates_verified": receipt.certificates_verified,
        "hardware": receipt.hardware,
        "reproduce": receipt.reproduce,
        "card_text": card_text,
        "svg_path": svg_path.map(|path| path.display().to_string()),
    })
}

fn short_hex_len(hex: &str, max_len: usize) -> &str {
    if hex.len() > max_len {
        &hex[..max_len]
    } else {
        hex
    }
}

fn xml_escape(raw: &str) -> String {
    let mut escaped = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&#39;"),
            other => escaped.push(other),
        }
    }
    escaped
}
