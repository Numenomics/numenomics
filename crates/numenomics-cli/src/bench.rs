//! Verifiable speedup receipts (`numenomics bench --card --svg`).
//!
//! Inspired by `cargo bloodrust card --before --after --svg`, this command compiles
//! a model without marginalization (baseline, see [`Baseline`]) and at `optimize = 6`
//! (certified passes), replays
//! every emitted certificate, executes a live differential Bayes-factorization
//! parity check against the zero-shared-kernel Reference Interpreter, and renders
//! a compact terminal card, self-contained dark-slate SVG, and/or JSON report.

use crate::{compile_file, fmt_json_string, load_json_data, short_hex};
use numenomics_lower::{
    AUDIT_TOL, count_reduced_coords, count_state_coords, interior_point, max_discrepancy,
    replay_plan_certificates, with_charts,
};
use numenomics_model::{Model, Outcome, Posterior, Support};
use numenomics_passes::{
    AblatedPasses, BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan,
    compile_plan_for_data, non_center_one_with_reserved,
};
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Least duration of one timed batch of `value_grad` calls, in microseconds.
const MIN_BATCH_US: f64 = 10.0;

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
    /// Compiler passes disabled via repeatable `--ablate-pass <name>`.
    pub ablated: AblatedPasses,
    /// Emit structured JSON output.
    pub json: bool,
}

/// What `before_us` times. All modes evaluate the full posterior, with nothing marginalized.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Baseline {
    /// The model as written, on constrained coordinates.
    Direct,
    /// The runtime binds vector parameters only through Pass 6 charts.
    Charted,
    /// The runtime binds hierarchical effects only as Pass 5 non-centered state. This is the
    /// parameterization a Stan user would write by hand.
    NonCentered,
    /// No full-dimension form can be evaluated, for this reason.
    Unavailable(String),
}

impl Baseline {
    const fn label(&self) -> &'static str {
        match self {
            Self::Direct => "optimize=0",
            Self::Charted => "optimize=0 + charts",
            Self::NonCentered => "optimize=0 + non-centered charts",
            Self::Unavailable(_) => "optimize=0 unavailable",
        }
    }

    fn note(&self) -> Option<&str> {
        match self {
            Self::Unavailable(reason) => Some(reason),
            _ => None,
        }
    }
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
    baseline: Baseline,
    after_us: f64,
    speedup: Option<f64>,
    /// Both sides evaluate the same non-centered density, so `speedup` is timing noise.
    same_density: bool,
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

    let (before_dim, before_us, baseline) = measure_baseline(&model, &bound, args.iters)?;

    let opt_plan = compile_plan_for_data(
        &model,
        CompileOptions {
            optimize: 6,
            certified: true,
            ablated: args.ablated,
            ..CompileOptions::default()
        },
        Some(&bound),
    )
    .map_err(|err| format!("optimized compile_plan (optimize=6) failed: {err}"))?;

    let (replayed, _) = replay_plan_certificates(&opt_plan)?;
    let certificates_verified = replayed.len();

    let after_dim = count_reduced_coords(&opt_plan, &bound.dim_sizes);
    let model_hash = opt_plan.model_hash.to_hex();
    let same_density = baseline == Baseline::NonCentered
        && opt_plan.eliminations.is_empty()
        && opt_plan.multi_obs_eliminations.is_empty()
        && opt_plan.mv_eliminations.is_empty()
        && opt_plan.nc_mv_eliminations.is_empty()
        && opt_plan.nc_2d_eliminations.is_empty()
        && opt_plan.dense_gp_eliminations.is_empty()
        && opt_plan.kronecker_gp_eliminations.is_empty()
        && opt_plan.dynamic_block_eliminations.is_empty()
        && opt_plan.conjugate_eliminations.is_empty()
        && opt_plan.helmert_collapses.is_empty()
        && opt_plan.helmert_zero_means.is_empty()
        && opt_plan.thin_qr_rewrites.is_empty()
        && opt_plan.partial_centerings.is_empty();
    let opt_posterior = ReducedPosterior::bind(opt_plan, &bound)?;
    let opt_probe = interior_point(&opt_posterior, &bound)?;
    let after_us = time_value_grad(&opt_posterior, &opt_probe, args.iters)?;

    let max_diff = max_discrepancy(&opt_posterior, &bound)?;
    let parity_passed = max_diff < AUDIT_TOL;

    let dim_reduction_pct = compute_dim_reduction_pct(before_dim, after_dim);
    let speedup = before_us.map(|base| base / after_us.max(1e-6));
    let hardware = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let reproduce = format_reproduce_cmd(args);

    Ok(BenchReceipt {
        model_name: model.name,
        model_hash,
        before_dim,
        after_dim,
        dim_reduction_pct,
        before_us,
        baseline,
        after_us,
        speedup,
        same_density,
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
) -> Result<(usize, Option<f64>, Baseline), String> {
    let plan = compile_plan(
        model,
        CompileOptions {
            optimize: 0,
            certified: false,
            ..CompileOptions::default()
        },
    )
    .map_err(|err| format!("baseline compile_plan (optimize=0) failed: {err}"))?;
    let before_dim =
        count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes);

    if model
        .vars
        .iter()
        .any(|var| matches!(var.ty.support, Support::Finite(_)))
    {
        let reason = "requires Pass 3 discrete marginalization".to_owned();
        return Ok((before_dim, None, Baseline::Unavailable(reason)));
    }

    let candidates = [
        (Baseline::Direct, plan.clone()),
        (Baseline::Charted, with_charts(&plan)),
        (Baseline::NonCentered, with_charts(&non_centered(&plan)?)),
    ];
    let mut reason = String::new();
    for (mode, candidate) in candidates {
        match ReducedPosterior::bind(candidate, bound) {
            Ok(posterior) => {
                let probe = interior_point(&posterior, bound)?;
                let median_us = time_value_grad(&posterior, &probe, iters)?;
                return Ok((before_dim, Some(median_us), mode));
            }
            Err(err) => reason = err,
        }
    }
    Ok((before_dim, None, Baseline::Unavailable(reason)))
}

/// `plan` with every Pass 5 rewrite that applies and no Pass 3 or 4 rewrite.
fn non_centered(plan: &CompiledPlan) -> Result<CompiledPlan, String> {
    let mut out = plan.clone();
    let reserved: Vec<&str> = plan
        .model
        .vars
        .iter()
        .map(|v| v.name.as_str())
        .chain(plan.model.emits.iter().map(|e| e.name.as_str()))
        .collect();
    let mut done = Vec::new();
    while let Some(nc) = non_center_one_with_reserved(&out.post_constrained, &done, &reserved)
        .map_err(|err| format!("baseline non-centering failed: {err}"))?
    {
        done.push(nc.non_centered_var);
        out.post_constrained = nc.rewrite.post.clone();
        out.non_centerings.push(nc);
    }
    Ok(out)
}

/// Median wall time of one `value_grad` in microseconds, over `iters` timed batches.
fn time_value_grad(
    posterior: &ReducedPosterior,
    probe: &[f64],
    iters: usize,
) -> Result<f64, String> {
    let mut grad = vec![0.0_f64; probe.len()];
    let mut evaluator = posterior.evaluator();
    let mut time_batch = |calls: u32| -> Result<f64, String> {
        let start = Instant::now();
        for _ in 0..calls {
            match std::hint::black_box(evaluator.value_grad(probe, &mut grad)) {
                Outcome::Finite(_) => {}
                Outcome::OutsideSupport => {
                    return Err("benchmark probe landed outside model support".to_owned());
                }
                Outcome::Fault { kind, message, .. } => {
                    return Err(format!("benchmark evaluator fault ({kind}): {message}"));
                }
            }
        }
        Ok(start.elapsed().as_secs_f64() * 1e6)
    };

    // A small model takes less time than the clock call around it, so time whole batches.
    let mut calls = 1;
    while time_batch(calls)? < MIN_BATCH_US {
        calls *= 2;
    }
    let mut timings = (0..iters)
        .map(|_| Ok(time_batch(calls)? / f64::from(calls)))
        .collect::<Result<Vec<_>, String>>()?;
    Ok(numenomics_core::stats::median(&mut timings).unwrap_or(0.0))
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
    for name in args.ablated.names() {
        let _ = write!(cmd, " --ablate-pass {name}");
    }
    let _ = write!(cmd, " --iters {} --card", args.iters);
    cmd
}

/// Fewer dimensions do not always make one gradient cheaper, so name the direction.
fn speedup_label(speedup: f64) -> String {
    if speedup < 1.0 {
        format!("{:.2}x slower", 1.0 / speedup)
    } else {
        format!("{speedup:.2}x faster")
    }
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
            "before      {before_us:>7.3} us/grad  ({}, {}d)",
            receipt.baseline.label(),
            receipt.before_dim
        );
    } else {
        let note = receipt
            .baseline
            .note()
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

    if receipt.same_density {
        let _ = writeln!(
            out,
            "  no speedup: nothing was marginalized, both sides evaluate the same density"
        );
    } else if let Some(speedup) = receipt.speedup {
        let _ = writeln!(
            out,
            "  {} (wall median, {} iters)",
            speedup_label(speedup),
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
            if receipt.same_density {
                "same density".to_owned()
            } else {
                speedup_label(speedup)
            },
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
        "baseline": receipt.baseline.label(),
        "baseline_note": receipt.baseline.note(),
        "after_us": receipt.after_us,
        "speedup": receipt.speedup,
        "same_density": receipt.same_density,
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
