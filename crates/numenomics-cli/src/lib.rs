//! Unified zero-extra-dependency CLI library for the Numenomics PPL (RFC-000 §9.1).
//!
//! Exposes [`run_cli`] so both the thin `numenomics` binary and in-process
//! integration tests can exercise all subcommands: `doc`, `check`, `fmt`,
//! `explain`, `sample`, `predict`, `loo`, `priorsense`, `bench`, `sbc`, `bisect`, `audit`,
//! `import-stan`, and `mcp`.

#![forbid(unsafe_code)]

mod atomic_write;
mod audit;
mod bench;
mod diagnostic;
mod doc;
mod help;
pub mod mcp;
mod sbc_cache;

pub use bench::BenchArgs;

use atomic_write::write_atomic;
use audit::{AUDIT_TOL, max_discrepancy, with_charts};
use numenomics_cert::{
    AssumedEntry, AssumptionLedger, LedgerStatus, ProvenRewriteEntry, RECEIPT_SCHEMA_VERSION,
    RULE_FP_STABILIZE, RULE_HMM_MARGINAL, RULE_LOGQUAD_BLOCK_DIAG, RULE_LOGQUAD_BLOCK_DIAG_MV,
    RULE_NON_CENTER, UnverifiedEntry, VerificationReceipt,
};
use numenomics_lower::fit::{
    parse_json_tensor_f64, parse_json_tensor_i64, validate_json_tensor_shape,
};
use numenomics_lower::{
    DEFAULT_POWER_SCALE_ALPHA, LooResult, NumFit, PredictData, PredictKind, SampleConfig,
    SbcConfig, SbcMode, attach_emits, compute_loo, loo_compare, power_scale_sensitivity,
    predict_with_kind, sample_posterior, stacking_weights,
};
use numenomics_model::{
    BijectorKind, DecisionStatus, DimId, Dtype, Evidence, Model, Size, VarDecl, VarKind,
};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, CoordinateSpace, PlanCache, ReducedPosterior,
    compile_plan,
};
use numenomics_ref::DataEnv;
use numenomics_stan_import::import_stan;
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use sbc_cache::{SbcCache, SbcRun};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Most rows of a parameter table on a terminal. JSON and `.numfit` output is never cut.
const MAX_TABLE_ROWS: usize = 40;

/// Model name of an import that does not choose one.
pub(crate) const DEFAULT_IMPORT_MODEL: &str = "imported_model";

/// Parsed CLI command.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// Print offline agent-learnable `.num` documentation for a topic.
    Doc(DocArgs),
    /// Parse, lower, Pass-0 check, and print canonical SHA-256 IR hash.
    Check(CheckArgs),
    /// Canonically format a `.num` source file.
    Fmt(FmtArgs),
    /// Compile and display the RFC §5.2 `explain()` report.
    Explain(ExplainArgs),
    /// Benchmark `optimize=0` vs `optimize=6` and emit a verifiable speedup receipt.
    Bench(BenchArgs),
    /// Compile, bind, and sample posterior draws.
    Sample(SampleArgs),
    /// Compute posterior predictions (`linpred`, `epred`, or `predict`) from a `.numfit` artifact.
    Predict(PredictArgs),
    /// Compute PSIS-LOO and WAIC from a persisted `.numfit` artifact.
    Loo(LooArgs),
    /// Compare multiple models by PSIS-LOO ELPD and Bayesian stacking weights.
    LooCompare(LooCompareArgs),
    /// Run Kallioinen et al. (2024) `priorsense` power-scaling sensitivity.
    Priorsense(PriorsenseArgs),
    /// Run Simulation-Based Calibration (Talts / Säilynoja / Modrák + Primed-Prior SBC).
    Sbc(SbcArgs),
    /// Replay certificates and run differential Bayes-factorization audit.
    Audit(AuditArgs),
    /// Sweep optimization levels `0..=6` to isolate any discrepancy.
    Bisect(BisectArgs),
    /// Translate Stan or `brms` source to `.num`.
    ImportStan(ImportStanArgs),
    /// Run the JSON-RPC 2.0 MCP server on stdin/stdout.
    Mcp,
    /// Display help for all commands.
    Help,
    /// Display help for the named command.
    HelpFor(String),
    /// Display the version.
    Version,
}

/// Arguments for `numenomics doc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocArgs {
    /// Optional topic name (defaults to `overview`).
    pub topic: Option<String>,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics check`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Emit structured JSON output/diagnostics.
    pub json: bool,
}

/// Arguments for `numenomics fmt`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct FmtArgs {
    /// Paths to `.num` files or directories to format recursively.
    pub paths: Vec<PathBuf>,
    /// Read `.num` source from stdin instead of files.
    pub stdin: bool,
    /// Fail without writing if any input is not already canonically formatted.
    pub check: bool,
    /// Rewrite files in place with canonical formatting.
    pub write: bool,
    /// Emit structured JSON output for CI and agents.
    pub json: bool,
}

/// Arguments for `numenomics explain`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExplainArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Optional JSON data file for concrete dimension sizes.
    pub data: Option<PathBuf>,
    /// Pass stack optimization level (`0..=7`).
    pub optimize: u8,
    /// Emit a `lang.foundation`-style Mermaid `flowchart LR` rewrite graph.
    pub mermaid: bool,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics sample`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Path to JSON data file.
    pub data: PathBuf,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Number of Markov chains.
    pub chains: Option<usize>,
    /// Warmup iterations per chain.
    pub warmup: Option<usize>,
    /// Post-warmup draws per chain.
    pub draws: Option<usize>,
    /// Base PRNG seed.
    pub seed: Option<u64>,
    /// Optional path to write a self-contained `.numfit` JSON artifact.
    pub save_fit: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics predict`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredictArgs {
    /// Path to persisted `.numfit` artifact.
    pub fit: PathBuf,
    /// Path to out-of-sample JSON newdata file.
    pub newdata: PathBuf,
    /// Prediction quantity (`linpred`, `epred`, or `predict`).
    pub kind: PredictKind,
    /// Allow fresh random-effect draws for unseen `Set`-dim groups.
    pub allow_new_levels: bool,
    /// Base PRNG seed (default `42`).
    pub seed: u64,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics loo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LooArgs {
    /// Path to persisted `.numfit` artifact.
    pub fit: PathBuf,
    /// Path to JSON data file.
    pub data: PathBuf,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics loo-compare`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LooCompareArgs {
    /// Paths to persisted `.numfit` artifacts (with `--data`) or precomputed LOO JSON files.
    pub inputs: Vec<PathBuf>,
    /// Optional JSON data file required when comparing `.numfit` artifacts.
    pub data: Option<PathBuf>,
    /// Optional explicit model names matching `inputs`.
    pub names: Option<Vec<String>>,
    /// Optional path to a single JSON file mapping model names to precomputed `LooResult` objects.
    pub loos: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics priorsense`.
#[derive(Debug, Clone, PartialEq)]
pub struct PriorsenseArgs {
    /// Path to persisted `.numfit` artifact.
    pub fit: PathBuf,
    /// Path to JSON data file.
    pub data: PathBuf,
    /// Power-scaling exponent `alpha > 1.0` (default `1.05`).
    pub alpha: f64,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics sbc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SbcArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Path to JSON data file.
    pub data: PathBuf,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Number of SBC simulation replications (default `24`).
    pub sims: usize,
    /// Calibration mode (`prior` or data-conditioned `posterior`).
    pub mode: SbcMode,
    /// JSON file `{ "param": [lo, hi] }` of Primed-Prior SBC bounds (prior mode only).
    pub primed: Option<PathBuf>,
    /// Number of Markov chains per simulation (default `2`).
    pub chains: usize,
    /// Warmup iterations per chain (default `80`).
    pub warmup: usize,
    /// Post-warmup draws per chain (default `80`).
    pub draws: usize,
    /// Base PRNG seed (default `42`).
    pub seed: u64,
    /// Directory of cached reports (default `$XDG_CACHE_HOME/numenomics/sbc`, else
    /// `$HOME/.cache/numenomics/sbc`).
    pub cache_dir: Option<PathBuf>,
    /// Neither read nor write cached reports; wins over `cache_dir`.
    pub no_cache: bool,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics audit`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct AuditArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Path to JSON data file.
    pub data: PathBuf,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Emit an Anneal-style `numenomics-receipt/v1` verification receipt.
    pub receipt: bool,
    /// Emit Tenet-style newline-delimited JSON (`NDJSON`) verification receipt lines.
    pub ndjson: bool,
    /// Optional path to a Couplet-style `numenomics-ledger/v1` JSON assumption ledger.
    pub ledger: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics bisect`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BisectArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Path to JSON data file.
    pub data: PathBuf,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics import-stan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportStanArgs {
    /// Path to Stan or `brms` `.stan` source file.
    pub file: PathBuf,
    /// Name of the translated model.
    pub model: String,
    /// Optional `.num` module path.
    pub module: Option<String>,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Executes the `numenomics` CLI for `args` (excluding `argv[0]`).
///
/// # Errors
/// Returns a human-readable (or JSON, for `check --json` / `fmt --json`) error string on
/// argument, I/O, parse, check, certificate, audit, or sampling failures.
pub fn run_cli(args: &[String]) -> Result<String, String> {
    run_cli_with_stdin(args, None)
}

/// Executes the `numenomics` CLI using an optional in-memory stdin buffer (for `fmt -`/`--stdin`).
///
/// # Errors
/// Returns a human-readable (or JSON, for `check --json` / `fmt --json`) error string on
/// argument, I/O, parse, check, certificate, audit, or sampling failures.
pub fn run_cli_with_stdin(args: &[String], stdin_text: Option<&str>) -> Result<String, String> {
    let mut out = execute(parse_command(args)?, stdin_text)?;
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    Ok(out)
}

fn execute(command: Command, stdin_text: Option<&str>) -> Result<String, String> {
    match command {
        Command::Doc(a) => doc::render_doc(a.topic.as_deref(), a.json),
        Command::Check(a) => cmd_check(&a),
        Command::Fmt(a) => cmd_fmt(&a, stdin_text),
        Command::Explain(a) => cmd_explain(&a),
        Command::Bench(a) => bench::cmd_bench(&a),
        Command::Sample(a) => cmd_sample(&a),
        Command::Predict(a) => cmd_predict(&a),
        Command::Loo(a) => cmd_loo(&a),
        Command::LooCompare(a) => cmd_loo_compare(&a),
        Command::Priorsense(a) => cmd_priorsense(&a),
        Command::Sbc(a) => cmd_sbc(&a),
        Command::Audit(a) => cmd_audit(&a),
        Command::Bisect(a) => cmd_bisect(&a),
        Command::Mcp => mcp::serve_mcp_stdio().map(|()| String::new()),
        Command::ImportStan(a) => cmd_import_stan(&a),
        Command::Help => Ok(help::overview()),
        Command::HelpFor(name) => help::command(&name).ok_or_else(|| unknown_subcommand(&name)),
        Command::Version => Ok(format!("numenomics {}", env!("CARGO_PKG_VERSION"))),
    }
}

/// Parses CLI arguments (excluding `argv[0]`) into a typed [`Command`].
///
/// # Errors
/// Returns an error string if the subcommand is unknown, flags are invalid, or
/// required options/positionals are missing.
pub fn parse_command(args: &[String]) -> Result<Command, String> {
    let Some((first, rest)) = args.split_first() else {
        return Ok(Command::Help);
    };
    if rest.iter().any(|arg| arg == "--help" || arg == "-h") && help::command(first).is_some() {
        return Ok(Command::HelpFor(first.clone()));
    }
    match first.as_str() {
        "doc" => Ok(Command::Doc(parse_doc(rest)?)),
        "check" => Ok(Command::Check(parse_check(rest)?)),
        "fmt" => Ok(Command::Fmt(parse_fmt(rest)?)),
        "explain" => Ok(Command::Explain(parse_explain(rest)?)),
        "bench" => Ok(Command::Bench(parse_bench(rest)?)),
        "sample" => Ok(Command::Sample(parse_sample(rest)?)),
        "predict" => Ok(Command::Predict(parse_predict(rest)?)),
        "loo" => Ok(Command::Loo(parse_loo(rest)?)),
        "loo-compare" => Ok(Command::LooCompare(parse_loo_compare(rest)?)),
        "priorsense" => Ok(Command::Priorsense(parse_priorsense(rest)?)),
        "sbc" => Ok(Command::Sbc(parse_sbc(rest)?)),
        "audit" => Ok(Command::Audit(parse_audit(rest)?)),
        "bisect" => Ok(Command::Bisect(parse_bisect(rest)?)),
        "import-stan" => Ok(Command::ImportStan(parse_import_stan(rest)?)),
        "mcp" => {
            if let Some(extra) = rest.first() {
                Err(format!("unexpected argument `{extra}` for `mcp`"))
            } else {
                Ok(Command::Mcp)
            }
        }
        "help" => Ok(rest
            .first()
            .map_or(Command::Help, |name| Command::HelpFor(name.clone()))),
        "--help" | "-h" => Ok(Command::Help),
        "version" | "--version" | "-V" => Ok(Command::Version),
        other => Err(unknown_subcommand(other)),
    }
}

fn unknown_subcommand(name: &str) -> String {
    format!("unknown subcommand `{name}`\n\n{}", help::overview())
}

/// Loads bound data from a JSON file matching the declarations in `model`.
///
/// Accepted JSON shapes:
/// - `"dims": { "School": 8, "Obs": 24 }`
/// - Top-level integer scalars matching declared dynamic `Dim` names
/// - Arrays of numbers mapped to `reals`, or `ints` when the model's `VarDecl`
///   has `Dtype::Int` or `Dtype::Index(_)`
/// - Scalar numbers matching declared scalar data variables
///
/// # Errors
/// Returns an error string if the file cannot be read, JSON is malformed, or a
/// value does not match the expected type.
pub fn load_json_data(path: &Path, model: &Model) -> Result<BoundData, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read data file `{}`: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse JSON data `{}`: {e}", path.display()))?;
    load_json_value_data(&val, model)
}

/// Loads bound data from an in-memory JSON value matching the declarations in `model`.
///
/// Accepted JSON shapes match [`load_json_data`] so CLI commands and MCP tool calls
/// share the exact same validation and binding semantics without temporary files.
///
/// # Errors
/// Returns an error string if `val` is not a JSON object or any field does not match
/// the expected type.
pub fn load_json_value_data(val: &Value, model: &Model) -> Result<BoundData, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "JSON data root must be an object".to_owned())?;

    let mut bound = BoundData::new();

    if let Some(dims_val) = obj.get("dims") {
        let dims_obj = dims_val
            .as_object()
            .ok_or_else(|| "JSON field `dims` must be an object".to_owned())?;
        for (name, size_val) in dims_obj {
            let size = value_as_usize(size_val, &format!("dims.{name}"))?;
            bound.dim_sizes.insert(name.clone(), size);
        }
    }

    // Bind top-level dynamic dimension scalars first so nested array shapes can be
    // validated against all declared dimensions regardless of JSON key order.
    for (key, item) in obj {
        if key == "dims" {
            continue;
        }
        if item.is_number() && is_dynamic_dim_name(model, key) && model.var_by_name(key).is_none() {
            let size = value_as_usize(item, key)?;
            bound.dim_sizes.insert(key.clone(), size);
        }
    }

    let mut effective_dims = bound.dim_sizes.clone();

    for (key, item) in obj {
        if key == "dims" {
            continue;
        }
        match item {
            Value::Array(_) => {
                if is_int_like_var(model, key) {
                    let (ints, shape) = parse_json_tensor_i64(item, key)?;
                    validate_json_tensor_shape(model, key, &shape, &mut effective_dims)?;
                    bound.ints.insert(key.clone(), ints);
                } else {
                    let (reals, shape) = parse_json_tensor_f64(item, key)?;
                    validate_json_tensor_shape(model, key, &shape, &mut effective_dims)?;
                    bound.reals.insert(key.clone(), reals);
                }
            }
            Value::Number(_) => {
                if is_dynamic_dim_name(model, key) && model.var_by_name(key).is_none() {
                    continue;
                }
                if is_int_like_var(model, key) {
                    let v = value_as_i64(item, key)?;
                    bound.ints.insert(key.clone(), vec![v]);
                } else {
                    let v = value_as_f64(item, key)?;
                    bound.reals.insert(key.clone(), vec![v]);
                }
            }
            other => {
                return Err(format!(
                    "unsupported JSON value for key `{key}`: expected number or array, got {other}"
                ));
            }
        }
    }

    Ok(bound)
}

fn is_int_like_var(model: &Model, name: &str) -> bool {
    model
        .var_by_name(name)
        .is_some_and(|v| matches!(v.ty.dtype, Dtype::Int | Dtype::Index(_)))
}

fn is_dynamic_dim_name(model: &Model, name: &str) -> bool {
    model.dims.iter().any(|d| match &d.size {
        Size::Dynamic(dyn_name) => dyn_name == name || d.name == name,
        Size::Static(_) => false,
    })
}

fn value_as_usize(val: &Value, ctx: &str) -> Result<usize, String> {
    let raw = val
        .as_u64()
        .ok_or_else(|| format!("expected non-negative integer for `{ctx}`, got {val}"))?;
    usize::try_from(raw).map_err(|_| format!("integer overflow for `{ctx}`: {raw}"))
}

fn value_as_i64(val: &Value, ctx: &str) -> Result<i64, String> {
    val.as_i64()
        .ok_or_else(|| format!("expected integer for `{ctx}`, got {val}"))
}

fn value_as_f64(val: &Value, ctx: &str) -> Result<f64, String> {
    let f = val
        .as_f64()
        .ok_or_else(|| format!("expected number for `{ctx}`, got {val}"))?;
    if !f.is_finite() {
        return Err(format!("non-finite number for `{ctx}`"));
    }
    Ok(f)
}

pub(crate) fn bound_to_ref_data(bound: &BoundData) -> DataEnv {
    DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    }
}

fn read_source(path: &Path) -> Result<String, String> {
    fs::read_to_string(path)
        .map_err(|e| format!("failed to read source file `{}`: {e}", path.display()))
}

pub(crate) fn compile_file(path: &Path, entry_model: Option<&str>) -> Result<Model, String> {
    let src = read_source(path)?;
    compile_text(&src, entry_model, &path.display().to_string())
}

/// Compiles in-memory source; errors name `label` and point at `line:col`.
pub(crate) fn compile_text(
    source: &str,
    entry_model: Option<&str>,
    label: &str,
) -> Result<Model, String> {
    compile_source(source, &ModuleRegistry::new(), entry_model)
        .map_err(|e| diagnostic::render(label, source, &e))
}

// ============================================================================
// Subcommand Implementations
// ============================================================================

pub(crate) fn check_source_json(
    src: &str,
    entry_model: Option<&str>,
    file_label: Option<&str>,
) -> (bool, Value) {
    match compile_source(src, &ModuleRegistry::new(), entry_model) {
        Ok(model) => {
            let hash = model.content_hash().to_hex();
            let param_count = model
                .vars
                .iter()
                .filter(|v| v.kind == VarKind::Param)
                .count();
            let data_count = model
                .vars
                .iter()
                .filter(|v| v.kind == VarKind::Data)
                .count();
            let det_count = model
                .vars
                .iter()
                .filter(|v| v.kind == VarKind::Deterministic)
                .count();
            let dim_names: Vec<&str> = model.dims.iter().map(|d| d.name.as_str()).collect();

            let mut doc = json!({
                "ok": true,
                "model": model.name,
                "module": model.module,
                "hash": hash,
                "model_hash": hash,
                "dims": dim_names,
                "data_vars": data_count,
                "params": param_count,
                "deterministics": det_count,
                "factors": model.factors.len(),
                "emits": model.emits.len(),
            });
            if let (Some(label), Some(obj)) = (file_label, doc.as_object_mut()) {
                obj.insert("file".to_owned(), Value::String(label.to_owned()));
            }
            (true, doc)
        }
        Err(err) => {
            let mut doc = diagnostic::to_json(src, &err);
            if let Some(label) = file_label {
                doc["file"] = Value::String(label.to_owned());
            }
            (false, doc)
        }
    }
}

fn cmd_check(args: &CheckArgs) -> Result<String, String> {
    let src = read_source(&args.file)?;
    if args.json {
        let file_label = args.file.display().to_string();
        let (ok, doc) = check_source_json(&src, args.model.as_deref(), Some(&file_label));
        let text = serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("JSON serialization failed: {e}"))?;
        return if ok { Ok(text) } else { Err(text) };
    }

    match compile_source(&src, &ModuleRegistry::new(), args.model.as_deref()) {
        Ok(model) => {
            let hash = model.content_hash().to_hex();
            let param_count = model
                .vars
                .iter()
                .filter(|v| v.kind == VarKind::Param)
                .count();
            let data_count = model
                .vars
                .iter()
                .filter(|v| v.kind == VarKind::Data)
                .count();
            let det_count = model
                .vars
                .iter()
                .filter(|v| v.kind == VarKind::Deterministic)
                .count();
            let dim_names: Vec<&str> = model.dims.iter().map(|d| d.name.as_str()).collect();

            let mut out = String::new();
            let _ = writeln!(out, "OK: {}", model.name);
            if let Some(module) = &model.module {
                let _ = writeln!(out, "  module: {module}");
            }
            let _ = writeln!(out, "  hash:   {hash}");
            let _ = writeln!(
                out,
                "  dims:   {} [{}]",
                model.dims.len(),
                dim_names.join(", ")
            );
            let _ = writeln!(
                out,
                "  vars:   {param_count} param, {data_count} data, {det_count} deterministic"
            );
            let _ = writeln!(
                out,
                "  graph:  {} factors, {} emits",
                model.factors.len(),
                model.emits.len()
            );
            Ok(out)
        }
        Err(err) => Err(diagnostic::render(
            &args.file.display().to_string(),
            &src,
            &err,
        )),
    }
}

fn cmd_fmt(args: &FmtArgs, stdin_text: Option<&str>) -> Result<String, String> {
    if args.check && args.write {
        return Err("`fmt` accepts either `--check` or `--write`, not both".to_owned());
    }
    if args.stdin {
        if !args.paths.is_empty() {
            return Err(
                "`fmt` with `-`/`--stdin` does not accept file or directory paths".to_owned(),
            );
        }
        if args.write {
            return Err("`fmt --stdin` cannot be combined with `--write`".to_owned());
        }
        return cmd_fmt_stdin(args, stdin_text);
    }
    if args.paths.is_empty() {
        return Err("missing <file.num | dir | -> for `fmt`".to_owned());
    }

    let (files, saw_directory) = collect_num_files(&args.paths)?;
    let single_file = !saw_directory && args.paths.len() == 1 && files.len() == 1;

    if !args.check && !args.write {
        if single_file {
            return format_single_stdout(&files[0], args.json);
        }
        return Err(
            "formatting multiple files or a directory requires `--check` or `--write` (pass a single file or `-` to print formatted output to stdout)".to_owned(),
        );
    }

    format_batch(&files, args.check, args.write, args.json)
}

fn cmd_fmt_stdin(args: &FmtArgs, stdin_text: Option<&str>) -> Result<String, String> {
    let src = if let Some(text) = stdin_text {
        std::borrow::Cow::Borrowed(text)
    } else {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        std::borrow::Cow::Owned(buf)
    };

    let formatted = format_source(&src).map_err(|e| e.to_string())?;
    let changed = src.as_ref() != formatted.as_str();

    if args.check {
        let status = if changed { "needs_format" } else { "ok" };
        if args.json {
            let doc = json!({
                "ok": !changed,
                "checked": 1,
                "changed": usize::from(changed),
                "files": [{
                    "path": "<stdin>",
                    "status": status,
                    "changed": changed,
                }],
            });
            let text = fmt_json_string(&doc)?;
            return if changed { Err(text) } else { Ok(text) };
        }
        return if changed {
            Err("<stdin> is not canonically formatted (pipe through `numenomics fmt -`)".to_owned())
        } else {
            Ok("OK: <stdin> is canonically formatted\n".to_owned())
        };
    }

    if args.json {
        let status = if changed { "needs_format" } else { "ok" };
        let doc = json!({
            "ok": true,
            "checked": 1,
            "changed": usize::from(changed),
            "formatted": formatted,
            "files": [{
                "path": "<stdin>",
                "status": status,
                "changed": changed,
            }],
        });
        return fmt_json_string(&doc);
    }

    Ok(formatted)
}

fn format_single_stdout(path: &Path, emit_json: bool) -> Result<String, String> {
    let src = read_source(path)?;
    let formatted = format_source(&src).map_err(|e| format!("{}: {e}", path.display()))?;
    if !emit_json {
        return Ok(formatted);
    }
    let changed = src != formatted;
    let status = if changed { "needs_format" } else { "ok" };
    let doc = json!({
        "ok": true,
        "checked": 1,
        "changed": usize::from(changed),
        "formatted": formatted,
        "files": [{
            "path": path.display().to_string(),
            "status": status,
            "changed": changed,
        }],
    });
    fmt_json_string(&doc)
}

struct FmtFileOutcome {
    path_display: String,
    changed: bool,
    error: Option<String>,
}

fn format_batch(
    files: &[PathBuf],
    check: bool,
    write: bool,
    emit_json: bool,
) -> Result<String, String> {
    let mut outcomes = Vec::with_capacity(files.len());
    let mut changed_count = 0usize;
    let mut error_count = 0usize;

    for path in files {
        let path_display = path.display().to_string();
        match format_one_file(path, write) {
            Ok(changed) => {
                if changed {
                    changed_count += 1;
                }
                outcomes.push(FmtFileOutcome {
                    path_display,
                    changed,
                    error: None,
                });
            }
            Err(err) => {
                error_count += 1;
                outcomes.push(FmtFileOutcome {
                    path_display,
                    changed: false,
                    error: Some(err),
                });
            }
        }
    }

    let checked_count = files.len();
    let ok = error_count == 0 && (!check || changed_count == 0);

    let text = if emit_json {
        let entries: Vec<Value> = outcomes
            .iter()
            .map(|outcome| {
                let status = if outcome.error.is_some() {
                    "error"
                } else if !outcome.changed {
                    "ok"
                } else if write {
                    "formatted"
                } else {
                    "needs_format"
                };
                let mut entry = json!({
                    "path": outcome.path_display,
                    "status": status,
                    "changed": outcome.changed,
                });
                if let (Some(err), Some(obj)) = (&outcome.error, entry.as_object_mut()) {
                    obj.insert("error".to_owned(), Value::String(err.clone()));
                }
                entry
            })
            .collect();
        let doc = json!({
            "ok": ok,
            "checked": checked_count,
            "changed": changed_count,
            "files": entries,
        });
        fmt_json_string(&doc)?
    } else {
        fmt_text_report(&outcomes, checked_count, changed_count, error_count, check)
    };

    if ok { Ok(text) } else { Err(text) }
}

fn format_one_file(path: &Path, write: bool) -> Result<bool, String> {
    let src = read_source(path)?;
    let formatted = format_source(&src).map_err(|e| e.to_string())?;
    let changed = src != formatted;
    if write && changed {
        fs::write(path, &formatted)
            .map_err(|e| format!("failed to write `{}`: {e}", path.display()))?;
    }
    Ok(changed)
}

fn fmt_text_report(
    outcomes: &[FmtFileOutcome],
    checked_count: usize,
    changed_count: usize,
    error_count: usize,
    check: bool,
) -> String {
    if checked_count == 1 && error_count == 0 {
        let outcome = &outcomes[0];
        if check {
            return if outcome.changed {
                format!(
                    "{} is not canonically formatted (run `numenomics fmt {} --write`)",
                    outcome.path_display, outcome.path_display
                )
            } else {
                format!("OK: {} is canonically formatted\n", outcome.path_display)
            };
        }
        return if outcome.changed {
            format!("Formatted {}\n", outcome.path_display)
        } else {
            format!(
                "OK: {} already canonically formatted\n",
                outcome.path_display
            )
        };
    }

    let mut out = String::new();
    for outcome in outcomes {
        if let Some(err) = &outcome.error {
            let _ = writeln!(out, "error {}: {err}", outcome.path_display);
        } else if outcome.changed {
            if check {
                let _ = writeln!(out, "would reformat {}", outcome.path_display);
            } else {
                let _ = writeln!(out, "Formatted {}", outcome.path_display);
            }
        }
    }

    if error_count > 0 {
        let _ = writeln!(
            out,
            "{error_count} error(s) while formatting {checked_count} file(s)"
        );
    } else if check {
        if changed_count == 0 {
            let _ = writeln!(out, "OK: {checked_count} file(s) are canonically formatted");
        } else {
            let _ = writeln!(
                out,
                "{changed_count} of {checked_count} file(s) are not canonically formatted (run `numenomics fmt --write <paths>`)"
            );
        }
    } else {
        let _ = writeln!(out, "Formatted {changed_count} of {checked_count} file(s)");
    }
    out
}

pub(crate) fn fmt_json_string(doc: &Value) -> Result<String, String> {
    serde_json::to_string_pretty(doc).map_err(|e| format!("JSON serialization failed: {e}"))
}

fn collect_num_files(paths: &[PathBuf]) -> Result<(Vec<PathBuf>, bool), String> {
    let mut found = BTreeSet::new();
    let mut saw_directory = false;

    for path in paths {
        let meta = fs::metadata(path)
            .map_err(|e| format!("failed to access path `{}`: {e}", path.display()))?;
        if meta.is_dir() {
            saw_directory = true;
            visit_num_dir(path, &mut found)?;
        } else if meta.is_file() {
            found.insert(path.clone());
        } else {
            return Err(format!(
                "unsupported path `{}`: expected file or directory",
                path.display()
            ));
        }
    }

    Ok((found.into_iter().collect(), saw_directory))
}

fn visit_num_dir(dir: &Path, found: &mut BTreeSet<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory `{}`: {e}", dir.display()))?;
    let mut child_paths = Vec::new();
    for entry in entries {
        let entry =
            entry.map_err(|e| format!("failed to read entry in `{}`: {e}", dir.display()))?;
        child_paths.push(entry.path());
    }
    child_paths.sort();

    for child in child_paths {
        let file_type = fs::symlink_metadata(&child)
            .map_err(|e| format!("failed to inspect `{}`: {e}", child.display()))?
            .file_type();
        if file_type.is_dir() {
            let should_skip = child
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(should_skip_dir);
            if !should_skip {
                visit_num_dir(&child, found)?;
            }
        } else if file_type.is_file()
            && child.extension().and_then(|ext| ext.to_str()) == Some("num")
        {
            found.insert(child);
        }
    }
    Ok(())
}

fn should_skip_dir(name: &str) -> bool {
    name.starts_with('.') || matches!(name, "target" | "node_modules")
}

/// Renders a `lang.foundation`-style Mermaid `flowchart LR` graph for `plan`.
#[must_use]
pub fn plan_to_mermaid(plan: &CompiledPlan, dim_sizes: &BTreeMap<String, usize>) -> String {
    let orig_dim = try_count_state_coords(&plan.pre_density.state_vars, &plan.model, dim_sizes);
    let reduced_dim = try_count_reduced_coords(plan, dim_sizes);

    let mut out = String::from("flowchart LR\n");
    let model_label = escape_mermaid_label(&plan.model.name);
    let orig_coords = orig_dim.map_or_else(|| "symbolic".to_owned(), |n| n.to_string());
    let _ = writeln!(out, "  Model[\"{model_label} ({orig_coords} coords)\"]");

    let mut prev = String::from("Model");
    let mut step = 0usize;

    for fp in &plan.fp_stabilizations {
        step += 1;
        let id = format!("P1_{step}");
        let target = escape_mermaid_label(&format!("{} expr(s)", fp.sites_rewritten));
        let theorem = escape_mermaid_label(&fp.certificate.theorem);
        let digest_hex = fp.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 1: FP Stabilize {target}<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for hmm in &plan.hmm_marginals {
        step += 1;
        let id = format!("P3_{step}");
        let target = escape_mermaid_label(&hmm.discrete_name);
        let theorem = escape_mermaid_label(&hmm.certificate.theorem);
        let digest_hex = hmm.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 3: HMM Forward {target}<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for elim in &plan.eliminations {
        step += 1;
        let id = format!("P4_{step}");
        let target = escape_mermaid_label(&elim.eliminated_name);
        let theorem = escape_mermaid_label(&elim.certificate.theorem);
        let digest_hex = elim.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 4: LogQuad 1D {target}<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for mv in &plan.mv_eliminations {
        step += 1;
        let id = format!("P4MV_{step}");
        let target = escape_mermaid_label(&mv.eliminated_name);
        let feature_dim = escape_mermaid_label(&mv.feature_dim_name);
        let theorem = escape_mermaid_label(&mv.certificate.theorem);
        let digest_hex = mv.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 4: BlockDiag({feature_dim}) {target}<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for nc in &plan.non_centerings {
        step += 1;
        let id = format!("P5_{step}");
        let target = escape_mermaid_label(&nc.centered_name);
        let theorem = escape_mermaid_label(&nc.certificate.theorem);
        let digest_hex = nc.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 5: NonCenter {target}<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    if !plan.bijectors.is_empty() {
        step += 1;
        let id = format!("P6_{step}");
        let _ = writeln!(
            out,
            "  {id}[\"Pass 6: Bijectors ({} transforms)\"]",
            plan.bijectors.len()
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    let reduced_coords = reduced_dim.map_or_else(|| "symbolic".to_owned(), |n| n.to_string());
    let _ = writeln!(
        out,
        "  Reduced[\"ReducedPosterior ({reduced_coords} coords)\"]"
    );
    let _ = writeln!(out, "  Recon[\"Reconstruction Kernel K(q, seed)\"]");
    let _ = writeln!(out, "  {prev} --> Reduced");
    let _ = writeln!(out, "  Reduced --> Recon");
    out
}

fn escape_mermaid_label(raw: &str) -> String {
    raw.replace('"', "'").replace(['\n', '\r'], " ")
}

pub(crate) fn short_hex(hex: &str) -> &str {
    if hex.len() > 8 { &hex[..8] } else { hex }
}

pub(crate) fn explain_model_json(
    plans: &mut PlanCache,
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
    optimize: u8,
) -> Result<(Arc<CompiledPlan>, String, Value), String> {
    let t0 = Instant::now();
    let plan = plans
        .get_or_compile(
            model,
            CompileOptions {
                optimize,
                certified: true,
            },
        )
        .map_err(|e| e.to_string())?;
    let compile_us = t0.elapsed().as_micros();
    let orig_dim = try_count_state_coords(&plan.pre_density.state_vars, &plan.model, dim_sizes);
    let reduced_dim = try_count_reduced_coords(&plan, dim_sizes);
    let explain_text =
        normalize_explain_dim_header(&plan.explain(dim_sizes), orig_dim, reduced_dim);
    let mermaid = plan_to_mermaid(&plan, dim_sizes);
    let hash = plan.model_hash.to_hex();
    let decisions = collect_explain_decisions(&plan);

    let fp_stabilizations: Vec<Value> = plan
        .fp_stabilizations
        .iter()
        .map(|fp| {
            json!({
                "sites_rewritten": fp.sites_rewritten,
                "rule_id": fp.certificate.rule_id,
                "theorem": fp.certificate.theorem,
                "certificate_digest": fp.certificate.digest.to_hex(),
            })
        })
        .collect();

    let hmm_marginals: Vec<Value> = plan
        .hmm_marginals
        .iter()
        .map(|hmm| {
            json!({
                "discrete": hmm.discrete_name,
                "time_dim": hmm.time_dim_name,
                "state_dim": hmm.state_dim_name,
                "rule_id": hmm.certificate.rule_id,
                "theorem": hmm.certificate.theorem,
                "certificate_digest": hmm.certificate.digest.to_hex(),
            })
        })
        .collect();

    let mv_eliminations: Vec<Value> = plan
        .mv_eliminations
        .iter()
        .map(|mv| {
            json!({
                "eliminated": mv.eliminated_name,
                "group_dim": mv.group_dim_name,
                "feature_dim": mv.feature_dim_name,
                "obs_dim": mv.obs_dim_name,
                "rule_id": mv.certificate.rule_id,
                "theorem": mv.certificate.theorem,
                "certificate_digest": mv.certificate.digest.to_hex(),
            })
        })
        .collect();

    let compile_us_u64 = u64::try_from(compile_us).unwrap_or(u64::MAX);
    let doc = json!({
        "ok": true,
        "model": model.name,
        "optimize": optimize,
        "model_hash": hash,
        "orig_dim": orig_dim,
        "reduced_dim": reduced_dim,
        "compile_us": compile_us_u64,
        "explain": explain_text,
        "mermaid": mermaid,
        "fp_stabilizations": fp_stabilizations,
        "hmm_marginals": hmm_marginals,
        "mv_eliminations": mv_eliminations,
        "decisions": decisions,
    });
    Ok((plan, explain_text, doc))
}

fn collect_explain_decisions(plan: &CompiledPlan) -> Vec<Value> {
    let mut fp_iter = plan.fp_stabilizations.iter();
    let mut hmm_iter = plan.hmm_marginals.iter();
    let mut elim_iter = plan.eliminations.iter();
    let mut mv_iter = plan.mv_eliminations.iter();
    let mut nc_iter = plan.non_centerings.iter();
    plan.decisions
        .iter()
        .map(|d| {
            let status = match d.status {
                DecisionStatus::Fired => "fired",
                DecisionStatus::Refused => "refused",
                DecisionStatus::Skipped => "skipped",
            };
            let rule_str = d.rule.to_string();
            let cert_digest = if d.status == DecisionStatus::Fired {
                match (d.pass, rule_str.as_str()) {
                    (1, RULE_FP_STABILIZE) => {
                        fp_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (3, RULE_HMM_MARGINAL) => {
                        hmm_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (4, RULE_LOGQUAD_BLOCK_DIAG) => elim_iter
                        .next()
                        .map(|item| item.certificate.digest.to_hex()),
                    (4, RULE_LOGQUAD_BLOCK_DIAG_MV) => {
                        mv_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (5, RULE_NON_CENTER) => {
                        nc_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    _ => None,
                }
            } else {
                None
            };
            json!({
                "pass": d.pass,
                "rule": rule_str,
                "status": status,
                "reason": d.reason,
                "predicted_cost": d.predicted_cost,
                "certificate_digest": cert_digest,
            })
        })
        .collect()
}

pub(crate) fn count_state_coords(
    vars: &[VarDecl],
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> usize {
    let mut total = 0usize;
    for v in vars {
        let mut prod = 1usize;
        for &did in &v.ty.dims {
            prod *= resolve_dim_len(model, did, dim_sizes);
        }
        total += prod;
    }
    total
}

fn try_count_state_coords(
    vars: &[VarDecl],
    model: &Model,
    dim_sizes: &BTreeMap<String, usize>,
) -> Option<usize> {
    let mut total = 0usize;
    for v in vars {
        let mut prod = 1usize;
        for &did in &v.ty.dims {
            prod = prod.checked_mul(try_resolve_dim_len(model, did, dim_sizes)?)?;
        }
        total = total.checked_add(prod)?;
    }
    Some(total)
}

pub(crate) fn count_reduced_coords(
    plan: &CompiledPlan,
    dim_sizes: &BTreeMap<String, usize>,
) -> usize {
    try_count_reduced_coords(plan, dim_sizes).unwrap_or_else(|| {
        count_state_coords(&plan.post_constrained.state_vars, &plan.model, dim_sizes)
    })
}

fn try_count_reduced_coords(
    plan: &CompiledPlan,
    dim_sizes: &BTreeMap<String, usize>,
) -> Option<usize> {
    if plan.coordinates != CoordinateSpace::Unconstrained {
        return try_count_state_coords(&plan.post_constrained.state_vars, &plan.model, dim_sizes);
    }
    let mut total = 0usize;
    for v in &plan.post_constrained.state_vars {
        let mut c_len = 1usize;
        for &did in &v.ty.dims {
            c_len = c_len.checked_mul(try_resolve_dim_len(&plan.model, did, dim_sizes)?)?;
        }
        let bij = plan
            .bijectors
            .iter()
            .find(|b| b.var == v.id)
            .map(|b| &b.bijector);
        let u_len = match bij {
            Some(BijectorKind::Simplex { dim } | BijectorKind::ZeroSum { dim }) => {
                let k = try_resolve_dim_len(&plan.model, *dim, dim_sizes)?;
                if k > 0 && c_len.is_multiple_of(k) {
                    (c_len / k) * k.saturating_sub(1)
                } else {
                    c_len
                }
            }
            Some(BijectorKind::CholCorr { dim }) => {
                let k = try_resolve_dim_len(&plan.model, *dim, dim_sizes)?;
                if k > 0 && c_len.is_multiple_of(k * k) {
                    (c_len / (k * k)) * (k * k.saturating_sub(1) / 2)
                } else {
                    c_len
                }
            }
            Some(BijectorKind::SpdChol { dim }) => {
                let k = try_resolve_dim_len(&plan.model, *dim, dim_sizes)?;
                if k > 0 && c_len.is_multiple_of(k * k) {
                    (c_len / (k * k)) * (k * (k + 1) / 2)
                } else {
                    c_len
                }
            }
            _ => c_len,
        };
        total = total.checked_add(u_len)?;
    }
    Some(total)
}

fn normalize_explain_dim_header(
    explain: &str,
    orig_dim: Option<usize>,
    reduced_dim: Option<usize>,
) -> String {
    let header = match (orig_dim, reduced_dim) {
        (Some(orig), Some(reduced)) if orig > 0 => {
            #[allow(clippy::cast_precision_loss)]
            let pct = 100.0 * ((orig.saturating_sub(reduced)) as f64) / (orig as f64);
            format!("  {orig} → {reduced} sampling dimensions  ({pct:.2}% reduced)")
        }
        (Some(0), Some(0)) => "  0 → 0 sampling dimensions".to_owned(),
        _ => "  symbolic sampling dimensions (pass --data to compute concrete counts)".to_owned(),
    };
    match explain.split_once('\n') {
        Some((first, rest)) if first.contains("sampling dimensions") => {
            format!("{header}\n{rest}")
        }
        _ => explain.to_owned(),
    }
}

fn try_resolve_dim_len(
    model: &Model,
    dim_id: DimId,
    dim_sizes: &BTreeMap<String, usize>,
) -> Option<usize> {
    let d = model.dim(dim_id)?;
    match &d.size {
        Size::Static(n) => Some(*n),
        Size::Dynamic(name) => dim_sizes
            .get(name)
            .or_else(|| dim_sizes.get(&d.name))
            .copied(),
    }
}

fn resolve_dim_len(model: &Model, dim_id: DimId, dim_sizes: &BTreeMap<String, usize>) -> usize {
    try_resolve_dim_len(model, dim_id, dim_sizes).unwrap_or(1)
}

fn cmd_explain(args: &ExplainArgs) -> Result<String, String> {
    let model = compile_file(&args.file, args.model.as_deref())?;
    let dim_sizes = if let Some(data_path) = &args.data {
        load_json_data(data_path, &model)?.dim_sizes
    } else {
        BTreeMap::new()
    };

    let (plan, explain_text, doc) =
        explain_model_json(&mut PlanCache::new(), &model, &dim_sizes, args.optimize)?;
    if args.json {
        return serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }
    if args.mermaid {
        return Ok(plan_to_mermaid(&plan, &dim_sizes));
    }

    let compile_us = doc["compile_us"].as_u64().unwrap_or(0);
    let mut out = String::new();
    let _ = writeln!(out, "Model: {} (optimize={})", model.name, args.optimize);
    out.push_str(&explain_text);
    let _ = writeln!(out, "  SHA-256: {}", plan.model_hash.to_hex());
    let _ = writeln!(out, "  Compile time: {compile_us} µs");
    Ok(out)
}

pub(crate) fn sample_model_json_with_fit(
    model: &Model,
    num_source: &str,
    bound: &BoundData,
    config: &SampleConfig,
) -> Result<(String, numenomics_lower::SampleOutput, u128, Value, NumFit), String> {
    let t0 = Instant::now();
    let plan = compile_plan(model, CompileOptions::default()).map_err(|e| e.to_string())?;
    let model_hash_hex = plan.model_hash.to_hex();
    let orig_dim =
        try_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes);
    let reduced_dim = try_count_reduced_coords(&plan, &bound.dim_sizes);
    let explain_text =
        normalize_explain_dim_header(&plan.explain(&bound.dim_sizes), orig_dim, reduced_dim);
    let certs_verified = count_verified_certificates(&plan)?;
    let posterior = ReducedPosterior::bind(plan, bound)?;
    let local_compile_us = t0.elapsed().as_micros();

    let mut output = sample_posterior(&posterior, config, &model.name)?;
    let emit_warnings = attach_emits(model, bound, config, &mut output)?;
    let compile_us = if output.compile_us > 0 {
        output.compile_us
    } else {
        local_compile_us
    };
    let compile_us_u64 = u64::try_from(compile_us).unwrap_or(u64::MAX);
    let sample_ms_u64 = u64::try_from(output.sample_ms).unwrap_or(u64::MAX);
    let num_fit = NumFit::from_sample_result(
        &model.name,
        &model_hash_hex,
        num_source,
        bound.dim_sizes.clone(),
        explain_text,
        certs_verified,
        config,
        &output,
    )?;
    let mut doc = json!({
        "ok": true,
        "model": model.name,
        "model_hash": model_hash_hex,
        "reduced_dim": output.reduced_dim,
        "full_dim": output.full_dim,
        "n_chains": config.n_chains,
        "total_draws": output.total_draws,
        "divergences": output.divergences,
        "compile_us": compile_us_u64,
        "sample_ms": sample_ms_u64,
        "summaries": num_fit.summaries,
    });
    if !emit_warnings.is_empty() {
        doc["emit_warnings"] = json!(emit_warnings);
    }
    Ok((model_hash_hex, output, compile_us, doc, num_fit))
}

/// Replays every certificate of `plan` and returns their number. A failed replay is an error:
/// a count of `0` would read as "no rewrites" and let the unsound plan be sampled.
fn count_verified_certificates(plan: &CompiledPlan) -> Result<usize, String> {
    replay_all_certificates(plan).map(|(replayed, _, _)| replayed.len())
}

fn cmd_sample(args: &SampleArgs) -> Result<String, String> {
    let raw_src = read_source(&args.file)?;
    let model = compile_text(
        &raw_src,
        args.model.as_deref(),
        &args.file.display().to_string(),
    )?;
    let bound = load_json_data(&args.data, &model)?;

    let defaults = SampleConfig::default();
    let config = SampleConfig {
        n_chains: args.chains.unwrap_or(defaults.n_chains),
        n_warmup: args.warmup.unwrap_or(defaults.n_warmup),
        n_draws: args.draws.unwrap_or(defaults.n_draws),
        seed: args.seed.unwrap_or(defaults.seed),
    };

    let (model_hash_hex, output, compile_us, mut doc, num_fit) =
        sample_model_json_with_fit(&model, &raw_src, &bound, &config)?;
    if let Some(fit_path) = &args.save_fit {
        num_fit.save(fit_path)?;
        if let Some(obj) = doc.as_object_mut() {
            obj.insert(
                "fit_path".to_owned(),
                Value::String(fit_path.display().to_string()),
            );
        }
    }
    if args.json {
        return serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }

    let mut out = String::new();
    let _ = writeln!(out, "Model: {} ({})", model.name, &model_hash_hex[..12]);
    let _ = writeln!(
        out,
        "Dims: {} → {}  |  Draws: {}  |  Divergences: {}",
        output.full_dim, output.reduced_dim, output.total_draws, output.divergences
    );
    let _ = writeln!(
        out,
        "Compile: {compile_us} µs  |  Sample: {} ms",
        output.sample_ms
    );
    if let Some(fit_path) = &args.save_fit {
        let _ = writeln!(out, "Saved fit: {}", fit_path.display());
    }
    out.push('\n');
    out.push_str(&summary_table(&num_fit));
    if let Some(warnings) = doc["emit_warnings"].as_array() {
        for warning in warnings.iter().filter_map(Value::as_str) {
            let _ = writeln!(out, "warning: {warning}");
        }
    }
    Ok(out)
}

/// The first [`MAX_TABLE_ROWS`] summaries, and how many more there are.
fn summary_table(fit: &NumFit) -> String {
    let diagnostic =
        |v: Option<f64>, digits| v.map_or("n/a".to_owned(), |v| format!("{v:.digits$}"));
    let mut out = format!(
        "{:<24} | {:>10} | {:>10} | {:>8} | {:>8}\n",
        "param", "mean", "sd", "rhat", "ess_bulk"
    );
    let _ = writeln!(
        out,
        "{:-<24}-+-{:-<10}-+-{:-<10}-+-{:-<8}-+-{:-<8}",
        "", "", "", "", ""
    );
    for s in fit.summaries.iter().take(MAX_TABLE_ROWS) {
        let _ = writeln!(
            out,
            "{:<24} | {:>10.4} | {:>10.4} | {:>8} | {:>8}",
            s.name,
            s.mean,
            s.sd,
            diagnostic(s.rhat, 4),
            diagnostic(s.ess_bulk, 1)
        );
    }
    let hidden = fit.summaries.len().saturating_sub(MAX_TABLE_ROWS);
    if hidden > 0 {
        let _ = writeln!(
            out,
            "... ({hidden} more of {} parameters; `--json` and `--save-fit` have all)",
            fit.summaries.len()
        );
    }
    out
}

fn cmd_predict(args: &PredictArgs) -> Result<String, String> {
    let fit = NumFit::load(&args.fit)?;
    let model = compile_text(
        &fit.num_source,
        Some(&fit.model_name),
        &args.fit.display().to_string(),
    )?;
    let raw = fs::read_to_string(&args.newdata).map_err(|e| {
        format!(
            "failed to read newdata file `{}`: {e}",
            args.newdata.display()
        )
    })?;
    let val: Value = serde_json::from_str(&raw).map_err(|e| {
        format!(
            "failed to parse JSON newdata `{}`: {e}",
            args.newdata.display()
        )
    })?;
    let mut newdata = PredictData::from_json_value(&val, &model)?;
    newdata.allow_new_levels = args.allow_new_levels;
    let pred = predict_with_kind(&fit, &newdata, args.kind, args.seed)?;
    if args.json {
        return serde_json::to_string_pretty(&pred)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "Prediction ({}): {} ({})",
        pred.kind, pred.model_name, pred.observed_var
    );
    let _ = writeln!(
        out,
        "  Draws: {}  |  Obs: {}  |  Seen groups: {}  |  Unseen groups drawn: {}",
        pred.n_draws, pred.n_obs, pred.n_seen_groups, pred.n_unseen_groups_drawn
    );
    out.push('\n');
    let _ = writeln!(
        out,
        "{:>5} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10}",
        "obs", "mean", "sd", "q05", "q50", "q95"
    );
    let _ = writeln!(
        out,
        "{:-<5}-+-{:-<10}-+-{:-<10}-+-{:-<10}-+-{:-<10}-+-{:-<10}",
        "", "", "", "", "", ""
    );
    for row in &pred.summaries {
        let _ = writeln!(
            out,
            "{:>5} | {:>10.4} | {:>10.4} | {:>10.4} | {:>10.4} | {:>10.4}",
            row.obs_index, row.mean, row.sd, row.q05, row.q50, row.q95
        );
    }
    Ok(out)
}

fn cmd_loo(args: &LooArgs) -> Result<String, String> {
    let fit = NumFit::load(&args.fit)?;
    let model = compile_text(
        &fit.num_source,
        Some(&fit.model_name),
        &args.fit.display().to_string(),
    )?;
    let bound = load_json_data(&args.data, &model)?;
    let loo = compute_loo(&fit, &bound)?;
    if args.json {
        return serde_json::to_string_pretty(&loo)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }
    Ok(loo.to_text())
}

fn cmd_loo_compare(args: &LooCompareArgs) -> Result<String, String> {
    let named_loos = if let Some(loos_path) = &args.loos {
        let raw = fs::read_to_string(loos_path).map_err(|e| {
            format!(
                "failed to read LOO comparison file `{}`: {e}",
                loos_path.display()
            )
        })?;
        let val: Value = serde_json::from_str(&raw).map_err(|e| {
            format!(
                "failed to parse LOO comparison JSON `{}`: {e}",
                loos_path.display()
            )
        })?;
        parse_named_loos_value(&val)?
    } else {
        if let Some(names) = &args.names
            && names.len() != args.inputs.len()
        {
            return Err(format!(
                "`--names` supplied {} label(s) for {} input file(s)",
                names.len(),
                args.inputs.len()
            ));
        }
        let labels = resolve_compare_labels(&args.inputs, args.names.as_deref())?;
        let mut named = Vec::with_capacity(args.inputs.len());
        if let Some(data_path) = &args.data {
            for (path, label) in args.inputs.iter().zip(labels) {
                let fit = NumFit::load(path)?;
                let model = compile_text(
                    &fit.num_source,
                    Some(&fit.model_name),
                    &path.display().to_string(),
                )?;
                let bound = load_json_data(data_path, &model)?;
                let loo = compute_loo(&fit, &bound)?;
                named.push((label, loo));
            }
        } else {
            for (path, label) in args.inputs.iter().zip(labels) {
                let raw = fs::read_to_string(path)
                    .map_err(|e| format!("failed to read LOO input `{}`: {e}", path.display()))?;
                let val: Value = serde_json::from_str(&raw)
                    .map_err(|e| format!("failed to parse JSON input `{}`: {e}", path.display()))?;
                if val.get("schema_version").and_then(Value::as_str) == Some("numfit/v1") {
                    return Err(format!(
                        "missing required `--data <data.json>` to compute PSIS-LOO for `{}` (or pass precomputed LOO JSON files)",
                        path.display()
                    ));
                }
                let loo = parse_loo_result_value(&val, &label)?;
                named.push((label, loo));
            }
        }
        named
    };

    let (doc, text) = format_loo_compare(&named_loos)?;
    if args.json {
        return fmt_json_string(&doc);
    }
    Ok(text)
}

fn resolve_compare_labels(
    inputs: &[PathBuf],
    explicit: Option<&[String]>,
) -> Result<Vec<String>, String> {
    let mut seen = BTreeSet::new();
    if let Some(names) = explicit {
        let mut out = Vec::with_capacity(names.len());
        for raw in names {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err("`--names` entries must be non-empty".to_owned());
            }
            if !seen.insert(trimmed.to_owned()) {
                return Err(format!("duplicate model name `{trimmed}` in `--names`"));
            }
            out.push(trimmed.to_owned());
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity(inputs.len());
    for (idx, path) in inputs.iter().enumerate() {
        let base = path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("model_{}", idx + 1), str::to_owned);
        let label = if seen.insert(base.clone()) {
            base
        } else {
            let disambiguated = format!("{base}_{}", idx + 1);
            seen.insert(disambiguated.clone());
            disambiguated
        };
        out.push(label);
    }
    Ok(out)
}

pub(crate) fn parse_named_loos_value(val: &Value) -> Result<Vec<(String, LooResult)>, String> {
    match val {
        Value::Object(map) => {
            if map.is_empty() {
                return Err("LOO comparison requires at least one model".to_owned());
            }
            let mut seen = BTreeSet::new();
            let mut out = Vec::with_capacity(map.len());
            for (name, entry) in map {
                let trimmed = name.trim();
                if trimmed.is_empty() {
                    return Err("LOO comparison model names must be non-empty".to_owned());
                }
                if !seen.insert(trimmed.to_owned()) {
                    return Err(format!(
                        "duplicate model name `{trimmed}` in LOO comparison"
                    ));
                }
                out.push((trimmed.to_owned(), parse_loo_result_value(entry, trimmed)?));
            }
            Ok(out)
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err("LOO comparison requires at least one model".to_owned());
            }
            let mut seen = BTreeSet::new();
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let obj = item.as_object().ok_or_else(|| {
                    format!("loos[{idx}] must be an object with `name` and `loo`")
                })?;
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| format!("loos[{idx}] missing non-empty string field `name`"))?;
                if !seen.insert(name.to_owned()) {
                    return Err(format!("duplicate model name `{name}` in LOO comparison"));
                }
                let loo_val = obj
                    .get("loo")
                    .ok_or_else(|| format!("loos[{idx}] missing object field `loo`"))?;
                out.push((name.to_owned(), parse_loo_result_value(loo_val, name)?));
            }
            Ok(out)
        }
        other => Err(format!(
            "named LOO results must be a JSON object or array of {{name, loo}}, got {other}"
        )),
    }
}

/// Wire deserialization helper for [`LooResult`] so JSON `null` Pareto-k values decode to
/// `f64::INFINITY` (printing as `inf` and re-serializing as JSON `null`).
#[derive(Deserialize)]
struct LooResultWire {
    model_name: Option<String>,
    model: Option<String>,
    n_draws: usize,
    n_obs: usize,
    elpd_loo: f64,
    se_elpd_loo: f64,
    p_loo: f64,
    elpd_waic: f64,
    p_waic: f64,
    max_pareto_k: Option<f64>,
    n_k_good: usize,
    n_k_ok: usize,
    n_k_bad: usize,
    n_k_very_bad: usize,
    pointwise_elpd: Vec<f64>,
    pointwise_pareto_k: Vec<Option<f64>>,
}

pub(crate) fn parse_loo_result_value(val: &Value, label: &str) -> Result<LooResult, String> {
    let wire: LooResultWire = serde_json::from_value(val.clone())
        .map_err(|e| format!("invalid LOO result for model `{label}`: {e}"))?;
    let model_name = wire
        .model_name
        .or(wire.model)
        .unwrap_or_else(|| label.to_owned());
    Ok(LooResult {
        model_name,
        n_draws: wire.n_draws,
        n_obs: wire.n_obs,
        elpd_loo: wire.elpd_loo,
        se_elpd_loo: wire.se_elpd_loo,
        p_loo: wire.p_loo,
        elpd_waic: wire.elpd_waic,
        p_waic: wire.p_waic,
        max_pareto_k: wire.max_pareto_k.unwrap_or(f64::INFINITY),
        n_k_good: wire.n_k_good,
        n_k_ok: wire.n_k_ok,
        n_k_bad: wire.n_k_bad,
        n_k_very_bad: wire.n_k_very_bad,
        pointwise_elpd: wire.pointwise_elpd,
        pointwise_pareto_k: wire
            .pointwise_pareto_k
            .into_iter()
            .map(|k| k.unwrap_or(f64::INFINITY))
            .collect(),
    })
}

pub(crate) fn format_loo_compare(
    named_loos: &[(String, LooResult)],
) -> Result<(Value, String), String> {
    let mut seen = BTreeSet::new();
    for (name, _) in named_loos {
        if !seen.insert(name.as_str()) {
            return Err(format!("duplicate model name `{name}` in LOO comparison"));
        }
    }
    let compare_refs: Vec<(&str, &LooResult)> = named_loos
        .iter()
        .map(|(name, res)| (name.as_str(), res))
        .collect();
    let loo_refs: Vec<&LooResult> = named_loos.iter().map(|(_, res)| res).collect();
    let comparison = loo_compare(&compare_refs)?;
    let weights = stacking_weights(&loo_refs)?;
    let weight_map: BTreeMap<String, f64> = named_loos
        .iter()
        .zip(weights)
        .map(|((name, _), w)| (name.clone(), w))
        .collect();
    let n_obs = named_loos.first().map_or(0, |(_, res)| res.n_obs);

    let mut text = String::new();
    let _ = writeln!(
        text,
        "PSIS-LOO Model Comparison ({} models, {} obs)\n",
        comparison.len(),
        n_obs
    );
    let _ = writeln!(
        text,
        "{:<24} | {:>10} | {:>8} | {:>10} | {:>8} | {:>7} | {:>6} | {:>7}",
        "model", "elpd_loo", "se_elpd", "elpd_diff", "se_diff", "p_loo", "max_k", "weight"
    );
    let _ = writeln!(
        text,
        "{:-<24}-+-{:-<10}-+-{:-<8}-+-{:-<10}-+-{:-<8}-+-{:-<7}-+-{:-<6}-+-{:-<7}",
        "", "", "", "", "", "", "", ""
    );
    for row in &comparison {
        let weight = weight_map.get(&row.name).copied().unwrap_or(0.0);
        let _ = writeln!(
            text,
            "{:<24} | {:>10.3} | {:>8.3} | {:>10.3} | {:>8.3} | {:>7.3} | {:>6.3} | {:>7.4}",
            row.name,
            row.elpd_loo,
            row.se_elpd_loo,
            row.elpd_diff,
            row.se_diff,
            row.p_loo,
            row.max_pareto_k,
            weight
        );
    }

    let doc = json!({
        "ok": true,
        "n_obs": n_obs,
        "comparison": comparison,
        "stacking_weights": weight_map,
    });
    Ok((doc, text))
}

fn cmd_priorsense(args: &PriorsenseArgs) -> Result<String, String> {
    let fit = NumFit::load(&args.fit)?;
    let model = compile_text(
        &fit.num_source,
        Some(&fit.model_name),
        &args.fit.display().to_string(),
    )?;
    let bound = load_json_data(&args.data, &model)?;
    let result = power_scale_sensitivity(&fit, &bound, args.alpha)?;
    if args.json {
        return serde_json::to_string_pretty(&result)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }
    Ok(result.to_text())
}

fn cmd_sbc(args: &SbcArgs) -> Result<String, String> {
    let model = compile_file(&args.file, args.model.as_deref())?;
    let bound = load_json_data(&args.data, &model)?;
    let primed_bounds = match &args.primed {
        Some(path) => {
            let raw = fs::read_to_string(path)
                .map_err(|e| format!("failed to read bounds `{}`: {e}", path.display()))?;
            let doc: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse bounds `{}`: {e}", path.display()))?;
            parse_primed_bounds(&doc, "--primed")?
        }
        None => BTreeMap::new(),
    };
    let cfg = SbcConfig {
        n_sims: args.sims,
        primed_bounds,
        sample: SampleConfig {
            n_chains: args.chains,
            n_warmup: args.warmup,
            n_draws: args.draws,
            seed: args.seed,
        },
        ..SbcConfig::default()
    };

    let run = SbcRun::new(cfg, args.mode)?;
    let cache = if args.no_cache {
        None
    } else {
        SbcCache::locate(args.cache_dir.as_deref())
    };
    let (report, cached) = match &cache {
        Some(cache) => cache.get_or_execute(&run, &model, &bound)?,
        None => (run.execute(&model, &bound)?, false),
    };
    let text = if args.json {
        let mut doc = serde_json::to_value(&report)
            .map_err(|e| format!("failed to serialize SBC report JSON: {e}"))?;
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("cached".to_owned(), Value::Bool(cached));
        }
        fmt_json_string(&doc)?
    } else {
        let mut text = report.to_text();
        if cached {
            text.push_str(
                "(cached) report of an identical earlier run; --no-cache recomputes it\n",
            );
        }
        text
    };
    if report.passed { Ok(text) } else { Err(text) }
}

/// Reads Primed-Prior SBC bounds `{ "param": [lo, hi] }`; errors name `field`.
pub(crate) fn parse_primed_bounds(
    doc: &Value,
    field: &str,
) -> Result<BTreeMap<String, (f64, f64)>, String> {
    let entries = doc
        .as_object()
        .ok_or_else(|| format!("`{field}` must be a JSON object mapping param -> [lo, hi]"))?;
    entries
        .iter()
        .map(|(param, entry)| {
            let pair = entry.as_array().map(Vec::as_slice);
            match pair {
                Some([lo, hi]) => match (lo.as_f64(), hi.as_f64()) {
                    (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() && lo < hi => {
                        Ok((param.clone(), (lo, hi)))
                    }
                    _ => Err(format!(
                        "`{field}` bounds of `{param}` must be finite with lo < hi, got {entry}"
                    )),
                },
                _ => Err(format!(
                    "`{field}` bounds of `{param}` must be a 2-element array [lo, hi], got {entry}"
                )),
            }
        })
        .collect()
}

fn cmd_import_stan(args: &ImportStanArgs) -> Result<String, String> {
    let source = read_source(&args.file)?;
    let doc = import_stan_json(&source, &args.model, args.module.as_deref())
        .map_err(|e| format!("{}: {e}", args.file.display()))?;
    if args.json {
        return fmt_json_string(&doc);
    }
    // `#` starts a `.num` comment, so the text output stays a valid source file.
    let mut out = String::new();
    for warning in doc["warnings"].as_array().into_iter().flatten() {
        for line in warning.as_str().unwrap_or_default().lines() {
            let _ = writeln!(out, "# import-stan: {line}");
        }
    }
    out.push_str(doc["num_source"].as_str().unwrap_or_default());
    Ok(out)
}

/// Translates Stan source; shared by `import-stan` and the MCP tool `num_import_stan`.
pub(crate) fn import_stan_json(
    source: &str,
    model: &str,
    module: Option<&str>,
) -> Result<Value, String> {
    let imported = import_stan(source, model, module).map_err(|e| e.to_string())?;
    let hash = imported.model.content_hash().to_hex();
    Ok(json!({
        "ok": true,
        "model": imported.model.name,
        "module": imported.model.module,
        "hash": hash,
        "model_hash": hash,
        "num_source": imported.num_source,
        "evidence": imported.evidence,
        "warnings": imported.warnings,
    }))
}

pub(crate) struct ReplayedCert {
    pub(crate) pass: u8,
    pub(crate) rule_id: String,
    pub(crate) theorem: String,
    pub(crate) digest_hex: String,
    pub(crate) pre_hash: String,
    pub(crate) post_hash: String,
    pub(crate) target: String,
}

pub(crate) fn replay_all_certificates(
    plan: &CompiledPlan,
) -> Result<(Vec<ReplayedCert>, Vec<AssumedEntry>, String), String> {
    let steps = plan
        .replay_certificates()
        .map_err(|e| format!("certificate verification failed: {e}"))?;
    let mut replayed = Vec::with_capacity(steps.len());
    let mut assumed = Vec::new();
    let mut report = String::new();

    for step in steps {
        let cert = step.certificate;
        let pre_hash = cert.pre_density_hash.to_hex();
        let post_hash = cert.post_density_hash.to_hex();
        let digest_hex = cert.digest.to_hex();
        let target = step.target.into_owned();
        let _ = writeln!(
            report,
            "  [cert] {}@{} ({target}) VERIFIED",
            cert.rule_id,
            short_hex(&digest_hex)
        );
        if let Evidence::Assumed { by } = step.evidence {
            assumed.push(AssumedEntry {
                key: format!("{}:{target}", cert.rule_id),
                by: by.clone(),
                reason: format!(
                    "pass {} rewrite `{}` marked Assumed",
                    step.pass, cert.rule_id
                ),
            });
        }
        replayed.push(ReplayedCert {
            pass: step.pass,
            rule_id: cert.rule_id.clone(),
            theorem: cert.theorem.clone(),
            digest_hex,
            pre_hash,
            post_hash,
            target,
        });
    }

    Ok((replayed, assumed, report))
}

fn ledger_status_label(status: LedgerStatus) -> &'static str {
    match status {
        LedgerStatus::Accepted => "ACCEPTED",
        LedgerStatus::New => "NEW",
        LedgerStatus::Revised => "REVISED",
    }
}

fn load_assumption_ledger(ledger_path: &Path) -> Result<AssumptionLedger, String> {
    if !ledger_path.exists() {
        return Ok(AssumptionLedger::new());
    }
    let raw = fs::read_to_string(ledger_path)
        .map_err(|e| format!("failed to read ledger `{}`: {e}", ledger_path.display()))?;
    serde_json::from_str::<AssumptionLedger>(&raw)
        .map_err(|e| format!("failed to parse ledger `{}`: {e}", ledger_path.display()))
}

fn save_assumption_ledger(ledger_path: &Path, ledger: &AssumptionLedger) -> Result<(), String> {
    let encoded = serde_json::to_string_pretty(ledger)
        .map_err(|e| format!("failed to serialize ledger: {e}"))?;
    write_atomic(ledger_path, "ledger", encoded.as_bytes())
        .map_err(|e| format!("failed to write ledger `{}`: {e}", ledger_path.display()))
}

fn reconcile_ledger_file(
    ledger_path: &Path,
    receipt: &VerificationReceipt,
) -> Result<(String, Vec<Value>), String> {
    let mut ledger = load_assumption_ledger(ledger_path)?;

    let reconciled = if receipt.assumed.is_empty() {
        let tracking = VerificationReceipt::new(
            &receipt.model_name,
            &receipt.model_hash,
            receipt.proven.clone(),
            vec![AssumedEntry {
                key: format!("{}:model_hash", receipt.model_name),
                by: "numenomics-cert".to_owned(),
                reason: "model IR hash".to_owned(),
            }],
            receipt.unverified.clone(),
            receipt.all_certificates_verified,
        );
        ledger.reconcile_ledger(&tracking)
    } else {
        ledger.reconcile_ledger(receipt)
    };

    let saw_revised = reconciled.iter().any(|e| e.status == LedgerStatus::Revised);
    let saw_new = reconciled.iter().any(|e| e.status == LedgerStatus::New);
    let summary: Vec<Value> = reconciled
        .into_iter()
        .map(|entry| {
            json!({
                "key": entry.key,
                "by": entry.by,
                "reason": entry.reason,
                "model_hash": entry.model_hash,
                "status": ledger_status_label(entry.status),
            })
        })
        .collect();

    let overall_status = if saw_revised {
        "REVISED"
    } else if saw_new {
        "NEW"
    } else {
        "ACCEPTED"
    };
    save_assumption_ledger(ledger_path, &ledger)?;
    Ok((overall_status.to_owned(), summary))
}

pub(crate) struct AuditOutcome {
    pub(crate) model_hash: String,
    pub(crate) cert_report: String,
    pub(crate) verified_certs: usize,
    pub(crate) max_disc: f64,
    pub(crate) passed: bool,
    pub(crate) receipt: VerificationReceipt,
    pub(crate) doc: Value,
}

pub(crate) fn audit_model_json(
    plans: &mut PlanCache,
    model: &Model,
    bound: &BoundData,
) -> Result<AuditOutcome, String> {
    let plan = plans
        .get_or_compile(model, CompileOptions::default())
        .map_err(|e| e.to_string())?;
    let model_hash_hex = plan.model_hash.to_hex();

    // 1. Replay every emitted RewriteCertificate across all 5 certificate families.
    let (replayed, assumed, cert_report) = replay_all_certificates(&plan)?;
    let verified_certs = replayed.len();
    let certs_json: Vec<Value> = replayed
        .iter()
        .map(|item| {
            json!({
                "pass": item.pass,
                "rule_id": item.rule_id,
                "theorem": item.theorem,
                "digest": item.digest_hex,
                "pre_hash": item.pre_hash,
                "post_hash": item.post_hash,
                "eliminated": item.target,
                "verified": true,
            })
        })
        .collect();
    let proven: Vec<ProvenRewriteEntry> = replayed
        .into_iter()
        .map(|item| ProvenRewriteEntry {
            rule: item.rule_id,
            theorem: item.theorem,
            cert_digest: item.digest_hex,
            pre_hash: item.pre_hash,
            post_hash: item.post_hash,
        })
        .collect();
    let mut unverified = Vec::new();
    if !plan.bijectors.is_empty() {
        unverified.push(UnverifiedEntry {
            pass: 6,
            rule: "bijectors.apply".to_owned(),
            reason: format!(
                "{} unconstrained bijector transform(s) verified differentially against RefInterpreter",
                plan.bijectors.len()
            ),
        });
    }

    // 2. Differential Bayes-factorization audit against zero-shared-kernel RefInterpreter.
    let posterior = ReducedPosterior::bind(Arc::unwrap_or_clone(plan), bound)?;
    let max_disc = max_discrepancy(&posterior, bound)?;
    let passed = max_disc < AUDIT_TOL;

    // 3. Build tamper-evident Anneal-style verification receipt (`numenomics-receipt/v1`).
    let receipt = VerificationReceipt::new(
        &model.name,
        &model_hash_hex,
        proven,
        assumed,
        unverified,
        true,
    );
    let receipt_json = serde_json::to_value(&receipt)
        .map_err(|e| format!("failed to serialize verification receipt: {e}"))?;

    let doc = json!({
        "ok": passed,
        "model": model.name,
        "model_hash": model_hash_hex,
        "passed": passed,
        "max_diff": max_disc,
        "tolerance": AUDIT_TOL,
        "certificates_verified": verified_certs,
        "certificates": certs_json,
        "receipt": receipt_json,
    });
    Ok(AuditOutcome {
        model_hash: model_hash_hex,
        cert_report,
        verified_certs,
        max_disc,
        passed,
        receipt,
        doc,
    })
}

fn cmd_audit(args: &AuditArgs) -> Result<String, String> {
    let model = compile_file(&args.file, args.model.as_deref())?;
    let bound = load_json_data(&args.data, &model)?;
    let AuditOutcome {
        model_hash,
        cert_report,
        verified_certs,
        max_disc,
        passed,
        receipt,
        mut doc,
    } = audit_model_json(&mut PlanCache::new(), &model, &bound)?;

    let mut ledger_status_out: Option<String> = None;
    if let Some(ledger_path) = &args.ledger {
        let (status, entries) = reconcile_ledger_file(ledger_path, &receipt)?;
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("ledger_status".to_owned(), Value::String(status.clone()));
            obj.insert(
                "ledger_path".to_owned(),
                Value::String(ledger_path.display().to_string()),
            );
            obj.insert("ledger_entries".to_owned(), Value::Array(entries));
        }
        ledger_status_out = Some(status);
    }

    if args.json {
        if args.ndjson
            && let Some(obj) = doc.as_object_mut()
        {
            obj.insert("ndjson".to_owned(), Value::String(receipt.to_ndjson()));
        }
        let text = fmt_json_string(&doc)?;
        return if passed { Ok(text) } else { Err(text) };
    }
    if args.ndjson {
        let text = receipt.to_ndjson();
        return if passed { Ok(text) } else { Err(text) };
    }
    if args.receipt {
        let text = fmt_json_string(&doc["receipt"])?;
        return if passed { Ok(text) } else { Err(text) };
    }

    let mut out = String::new();
    let _ = writeln!(out, "Model: {} ({})", model.name, &model_hash[..12]);
    out.push_str(&cert_report);
    let _ = writeln!(
        out,
        "  [diff] max |log p_ref - (log p_eval - log|J| + log p_cond)| = {max_disc:.3e} (tol={AUDIT_TOL:.1e})"
    );
    let _ = writeln!(
        out,
        "  [receipt] {} ({})",
        RECEIPT_SCHEMA_VERSION,
        short_hex(&receipt.receipt_digest)
    );
    if let (Some(status), Some(ledger_path)) = (ledger_status_out, &args.ledger) {
        let _ = writeln!(out, "  [ledger] {status} ({})", ledger_path.display());
    }
    if passed {
        let _ = writeln!(
            out,
            "AUDIT PASSED ({verified_certs} cert(s) verified, max discrepancy {max_disc:.3e})"
        );
        Ok(out)
    } else {
        Err(format!(
            "{out}AUDIT FAILED: max discrepancy {max_disc:.3e} >= {AUDIT_TOL:.1e}"
        ))
    }
}

/// Audits the plan of one optimization level: `(status, JSON fields)`.
fn bisect_level(model: &Model, bound: &BoundData, opt: u8) -> Result<(LevelStatus, Value), String> {
    let plan = compile_plan(
        model,
        CompileOptions {
            optimize: opt,
            certified: true,
        },
    )
    .map_err(|e| format!("compile_plan failed at optimize={opt}: {e}"))?;

    let rewrites = plan.certificate_steps().len();
    if rewrites == 0 && opt < 6 {
        // No rewrite and no chart: the density must be the model density itself.
        let unchanged = plan.pre_density.state_vars == plan.post_constrained.state_vars
            && plan.pre_density.factors == plan.post_constrained.factors;
        return Ok(if unchanged {
            (
                LevelStatus::Ok,
                json!({ "mode": "identity", "max_diff": 0.0 }),
            )
        } else {
            let msg = "density changed without a certified rewrite";
            (LevelStatus::Fail, json!({ "message": msg }))
        });
    }

    // Below Pass 6 the runtime binds only scalar parameters; charts make vectors bindable.
    let needs_charts = opt < 6
        && plan
            .post_constrained
            .state_vars
            .iter()
            .any(|v| !v.ty.dims.is_empty());
    let (plan, mode) = if needs_charts {
        (with_charts(&plan), "charted")
    } else {
        (plan, "direct")
    };
    let posterior = match ReducedPosterior::bind(plan, bound) {
        Ok(posterior) => posterior,
        Err(msg) => {
            return Ok((LevelStatus::Skip, json!({ "mode": mode, "message": msg })));
        }
    };
    Ok(match max_discrepancy(&posterior, bound) {
        Ok(max_disc) if max_disc < AUDIT_TOL => (
            LevelStatus::Ok,
            json!({ "mode": mode, "max_diff": max_disc }),
        ),
        Ok(max_disc) => (
            LevelStatus::Fail,
            json!({
                "mode": mode,
                "max_diff": max_disc,
                "message": format!("max discrepancy = {max_disc:.3e} >= {AUDIT_TOL:.1e}"),
            }),
        ),
        Err(msg) => (LevelStatus::Fail, json!({ "mode": mode, "message": msg })),
    })
}

/// Whether the model without any rewrite has a finite density on `bound`. If it has, a final plan
/// that faults is a regression of some pass; otherwise the data are at fault.
fn baseline_evaluates(model: &Model, bound: &BoundData) -> bool {
    let options = CompileOptions {
        optimize: 0,
        certified: true,
    };
    compile_plan(model, options)
        .map_err(|e| e.to_string())
        .and_then(|plan| ReducedPosterior::bind(with_charts(&plan), bound))
        .and_then(|posterior| max_discrepancy(&posterior, bound))
        .is_ok()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LevelStatus {
    Ok,
    Fail,
    /// The runtime cannot evaluate this level, though it evaluates the final plan on the same
    /// data, so nothing was compared.
    Skip,
}

fn cmd_bisect(args: &BisectArgs) -> Result<String, String> {
    let model = compile_file(&args.file, args.model.as_deref())?;
    let bound = load_json_data(&args.data, &model)?;

    let mut out = String::new();
    let _ = writeln!(out, "Bisecting {} across optimize = 0..=6:", model.name);
    let mut first_bad: Option<(u8, String)> = None;
    let mut skipped: Vec<u8> = Vec::new();
    let mut passes_json = Vec::with_capacity(7);

    // The final plan decides whether the data can be evaluated at all. Only then does a level
    // that does not bind say something about the level instead of the data.
    let mut last = Some(bisect_level(&model, &bound, 6)?);
    if let Some((status, entry)) = &last {
        let unevaluated = match status {
            LevelStatus::Skip => true,
            LevelStatus::Fail => {
                entry.get("max_diff").is_none() && !baseline_evaluates(&model, &bound)
            }
            LevelStatus::Ok => false,
        };
        if unevaluated {
            let reason = entry["message"].as_str().unwrap_or_default();
            return Err(format!(
                "cannot evaluate `{}` on this data: {reason}",
                model.name
            ));
        }
    }

    for opt in 0..=6u8 {
        let (status, mut entry) = match last.take_if(|_| opt == 6) {
            Some(result) => result,
            None => bisect_level(&model, &bound, opt)?,
        };
        let message = entry["message"].as_str().unwrap_or_default().to_owned();
        let label = match status {
            LevelStatus::Ok => {
                let mode = entry["mode"].as_str().unwrap_or_default();
                let max_disc = entry["max_diff"].as_f64().unwrap_or(f64::NAN);
                let _ = writeln!(
                    out,
                    "  [pass {opt}] OK    ({mode}, max discrepancy = {max_disc:.3e})"
                );
                "ok"
            }
            LevelStatus::Fail => {
                let _ = writeln!(out, "  [pass {opt}] FAIL  ({message})");
                first_bad.get_or_insert((opt, message));
                "fail"
            }
            LevelStatus::Skip => {
                let _ = writeln!(out, "  [pass {opt}] SKIP  ({message})");
                skipped.push(opt);
                "skip"
            }
        };
        entry["pass"] = json!(opt);
        entry["status"] = json!(label);
        passes_json.push(entry);
    }

    if args.json {
        let text = fmt_json_string(&json!({
            "ok": first_bad.is_none(),
            "model": model.name,
            "clean": first_bad.is_none(),
            "first_regression": first_bad.as_ref().map(|(pass, reason)| json!({
                "pass": pass,
                "reason": reason,
            })),
            "skipped": skipped,
            "passes": passes_json,
        }))?;
        return if first_bad.is_none() {
            Ok(text)
        } else {
            Err(text)
        };
    }

    if let Some((pass, reason)) = first_bad {
        return Err(format!(
            "{out}BISECT FOUND REGRESSION at pass {pass}: {reason}"
        ));
    }
    if skipped.is_empty() {
        let _ = writeln!(
            out,
            "BISECT CLEAN: all passes 0..=6 agree with Reference Interpreter"
        );
    } else {
        let _ = writeln!(
            out,
            "BISECT CLEAN: every evaluated pass agrees with Reference Interpreter; not evaluated: {skipped:?}"
        );
    }
    Ok(out)
}

// ============================================================================
// Argument Parsing Helpers
// ============================================================================

fn parse_doc(args: &[String]) -> Result<DocArgs, String> {
    let mut topic: Option<String> = None;
    let mut json = false;

    for arg in args {
        if arg == "--json" {
            json = true;
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `doc`"));
        } else if topic.is_none() {
            topic = Some(arg.clone());
        } else {
            return Err(format!("unexpected positional argument `{arg}` for `doc`"));
        }
    }

    Ok(DocArgs { topic, json })
}

fn parse_bench(args: &[String]) -> Result<BenchArgs, String> {
    let mut file: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut iters = bench::DEFAULT_BENCH_ITERS;
    let mut card = true;
    let mut svg: Option<PathBuf> = None;
    let mut json = false;
    let mut idx = 0;

    while idx < args.len() {
        let arg = args[idx].as_str();
        if arg == "--json" {
            json = true;
            idx += 1;
        } else if arg == "--card" {
            card = true;
            idx += 1;
        } else if let Some(val) = consume_flag_value(args, &mut idx, "--model")? {
            model = Some(val.to_owned());
        } else if let Some(val) = consume_flag_value(args, &mut idx, "--data")? {
            data = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut idx, "--iters")? {
            let parsed = parse_usize_flag("--iters", val)?;
            if parsed == 0 {
                return Err("`--iters` must be >= 1".to_owned());
            }
            iters = parsed;
        } else if let Some(val) = consume_flag_value(args, &mut idx, "--svg")? {
            svg = Some(PathBuf::from(val));
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `bench`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            idx += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `bench`"
            ));
        }
    }

    Ok(BenchArgs {
        file: file.ok_or_else(|| "missing <file.num> for `bench`".to_owned())?,
        data: data.ok_or_else(|| "missing required `--data <data.json>` for `bench`".to_owned())?,
        model,
        iters,
        card,
        svg,
        json,
    })
}

fn parse_check(args: &[String]) -> Result<CheckArgs, String> {
    let mut file: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--model")? {
            model = Some(val.to_owned());
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `check`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `check`"
            ));
        }
    }

    Ok(CheckArgs {
        file: file.ok_or_else(|| "missing <file.num> for `check`".to_owned())?,
        model,
        json,
    })
}

fn parse_fmt(args: &[String]) -> Result<FmtArgs, String> {
    let mut paths = Vec::new();
    let mut stdin = false;
    let mut check = false;
    let mut write = false;
    let mut json = false;

    for arg in args {
        match arg.as_str() {
            "--check" => check = true,
            "--write" => write = true,
            "--json" => json = true,
            "-" | "--stdin" => stdin = true,
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}` for `fmt`")),
            s => paths.push(PathBuf::from(s)),
        }
    }

    if check && write {
        return Err("`fmt` accepts either `--check` or `--write`, not both".to_owned());
    }
    if stdin {
        if !paths.is_empty() {
            return Err(
                "`fmt` with `-`/`--stdin` does not accept file or directory paths".to_owned(),
            );
        }
        if write {
            return Err("`fmt --stdin` cannot be combined with `--write`".to_owned());
        }
    } else if paths.is_empty() {
        return Err("missing <file.num | dir | -> for `fmt`".to_owned());
    }

    Ok(FmtArgs {
        paths,
        stdin,
        check,
        write,
        json,
    })
}

fn parse_explain(args: &[String]) -> Result<ExplainArgs, String> {
    let mut file: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut data: Option<PathBuf> = None;
    let mut optimize = 6u8;
    let mut mermaid = false;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if arg == "--mermaid" {
            mermaid = true;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--model")? {
            model = Some(val.to_owned());
        } else if let Some(val) = consume_flag_value(args, &mut i, "--data")? {
            data = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "--optimize")? {
            let level: u8 = val
                .parse()
                .map_err(|_| format!("invalid `--optimize` value `{val}` (expected 0..=7)"))?;
            if level > 7 {
                return Err(format!("`--optimize` must be in 0..=7, got {level}"));
            }
            optimize = level;
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `explain`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `explain`"
            ));
        }
    }

    Ok(ExplainArgs {
        file: file.ok_or_else(|| "missing <file.num> for `explain`".to_owned())?,
        model,
        data,
        optimize,
        mermaid,
        json,
    })
}

fn parse_sample(args: &[String]) -> Result<SampleArgs, String> {
    let mut file: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut chains: Option<usize> = None;
    let mut warmup: Option<usize> = None;
    let mut draws: Option<usize> = None;
    let mut seed: Option<u64> = None;
    let mut save_fit: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--model")? {
            model = Some(val.to_owned());
        } else if let Some(val) = consume_flag_value(args, &mut i, "--data")? {
            data = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "--chains")? {
            chains = Some(parse_usize_flag("--chains", val)?);
        } else if let Some(val) = consume_flag_value(args, &mut i, "--warmup")? {
            warmup = Some(parse_usize_flag("--warmup", val)?);
        } else if let Some(val) = consume_flag_value(args, &mut i, "--draws")? {
            draws = Some(parse_usize_flag("--draws", val)?);
        } else if let Some(val) = consume_flag_value(args, &mut i, "--seed")? {
            seed = Some(
                val.parse()
                    .map_err(|_| format!("invalid `--seed` value `{val}`"))?,
            );
        } else if let Some(val) = consume_flag_value(args, &mut i, "--save-fit")? {
            save_fit = Some(PathBuf::from(val));
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `sample`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `sample`"
            ));
        }
    }

    Ok(SampleArgs {
        file: file.ok_or_else(|| "missing <file.num> for `sample`".to_owned())?,
        data: data
            .ok_or_else(|| "missing required `--data <data.json>` for `sample`".to_owned())?,
        model,
        chains,
        warmup,
        draws,
        seed,
        save_fit,
        json,
    })
}

fn parse_predict(args: &[String]) -> Result<PredictArgs, String> {
    let mut fit: Option<PathBuf> = None;
    let mut newdata: Option<PathBuf> = None;
    let mut kind = PredictKind::Predict;
    let mut allow_new_levels = true;
    let mut seed = 42u64;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if arg == "--allow-new-levels" {
            allow_new_levels = true;
            i += 1;
        } else if arg == "--no-allow-new-levels" {
            allow_new_levels = false;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--newdata")? {
            newdata = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "--kind")? {
            kind = PredictKind::parse(val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--seed")? {
            seed = val
                .parse()
                .map_err(|_| format!("invalid `--seed` value `{val}`"))?;
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `predict`"));
        } else if fit.is_none() {
            fit = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `predict`"
            ));
        }
    }

    Ok(PredictArgs {
        fit: fit.ok_or_else(|| "missing <fit.numfit> for `predict`".to_owned())?,
        newdata: newdata
            .ok_or_else(|| "missing required `--newdata <data.json>` for `predict`".to_owned())?,
        kind,
        allow_new_levels,
        seed,
        json,
    })
}

fn parse_loo(args: &[String]) -> Result<LooArgs, String> {
    let mut fit: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--data")? {
            data = Some(PathBuf::from(val));
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `loo`"));
        } else if fit.is_none() {
            fit = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!("unexpected positional argument `{arg}` for `loo`"));
        }
    }

    Ok(LooArgs {
        fit: fit.ok_or_else(|| "missing <fit.numfit> for `loo`".to_owned())?,
        data: data.ok_or_else(|| "missing required `--data <data.json>` for `loo`".to_owned())?,
        json,
    })
}

fn parse_loo_compare(args: &[String]) -> Result<LooCompareArgs, String> {
    let mut inputs = Vec::new();
    let mut data: Option<PathBuf> = None;
    let mut names: Option<Vec<String>> = None;
    let mut loos: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--data")? {
            data = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "--names")? {
            let parsed: Vec<String> = val.split(',').map(|s| s.trim().to_owned()).collect();
            if parsed.is_empty() || parsed.iter().any(String::is_empty) {
                return Err(
                    "`--names` must be a comma-separated list of non-empty names".to_owned(),
                );
            }
            names = Some(parsed);
        } else if let Some(val) = consume_flag_value(args, &mut i, "--loos")? {
            loos = Some(PathBuf::from(val));
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `loo-compare`"));
        } else {
            inputs.push(PathBuf::from(arg));
            i += 1;
        }
    }

    if loos.is_some() {
        if !inputs.is_empty() {
            return Err(
                "`--loos` cannot be combined with positional fit/LOO files in `loo-compare`"
                    .to_owned(),
            );
        }
        if data.is_some() {
            return Err("`--loos` cannot be combined with `--data` in `loo-compare`".to_owned());
        }
        if names.is_some() {
            return Err(
                "`--loos` cannot be combined with `--names` in `loo-compare` (names come from the `--loos` JSON)"
                    .to_owned(),
            );
        }
    } else if inputs.is_empty() {
        return Err(
            "missing <fit1.numfit> <fit2.numfit> [...] (or `--loos <loos.json>`) for `loo-compare`"
                .to_owned(),
        );
    }

    Ok(LooCompareArgs {
        inputs,
        data,
        names,
        loos,
        json,
    })
}

fn parse_priorsense(args: &[String]) -> Result<PriorsenseArgs, String> {
    let mut fit: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut alpha = DEFAULT_POWER_SCALE_ALPHA;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--data")? {
            data = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "--alpha")? {
            let parsed: f64 = val
                .parse()
                .map_err(|_| format!("invalid `--alpha` value `{val}` (expected number > 1.0)"))?;
            if !parsed.is_finite() || parsed <= 1.0 {
                return Err(format!("`--alpha` must be finite and > 1.0, got {parsed}"));
            }
            alpha = parsed;
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `priorsense`"));
        } else if fit.is_none() {
            fit = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `priorsense`"
            ));
        }
    }

    Ok(PriorsenseArgs {
        fit: fit.ok_or_else(|| "missing <fit.numfit> for `priorsense`".to_owned())?,
        data: data
            .ok_or_else(|| "missing required `--data <data.json>` for `priorsense`".to_owned())?,
        alpha,
        json,
    })
}

fn parse_sbc_mode(val: &str) -> Result<SbcMode, String> {
    if val.eq_ignore_ascii_case("prior") {
        Ok(SbcMode::Prior)
    } else if val.eq_ignore_ascii_case("posterior") {
        Ok(SbcMode::Posterior)
    } else {
        Err(format!(
            "invalid `--mode` value `{val}` (expected `prior` or `posterior`)"
        ))
    }
}

fn parse_sbc(args: &[String]) -> Result<SbcArgs, String> {
    let mut file: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut sims = 24usize;
    let mut mode = SbcMode::Prior;
    let mut primed: Option<PathBuf> = None;
    let mut chains = 2usize;
    let mut warmup = 80usize;
    let mut draws = 80usize;
    let mut seed = 42u64;
    let mut cache_dir: Option<PathBuf> = None;
    let mut no_cache = false;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if arg == "--no-cache" {
            no_cache = true;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--cache-dir")? {
            if val.is_empty() {
                return Err("`--cache-dir` must not be empty".to_owned());
            }
            cache_dir = Some(PathBuf::from(val));
        } else if arg == "--posterior" {
            mode = SbcMode::Posterior;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--model")? {
            model = Some(val.to_owned());
        } else if let Some(val) = consume_flag_value(args, &mut i, "--data")? {
            data = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "--mode")? {
            mode = parse_sbc_mode(val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--primed")? {
            primed = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "--sims")? {
            sims = parse_usize_flag("--sims", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--chains")? {
            chains = parse_usize_flag("--chains", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--warmup")? {
            warmup = parse_usize_flag("--warmup", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--draws")? {
            draws = parse_usize_flag("--draws", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--seed")? {
            seed = val
                .parse()
                .map_err(|_| format!("invalid `--seed` value `{val}`"))?;
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `sbc`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!("unexpected positional argument `{arg}` for `sbc`"));
        }
    }

    Ok(SbcArgs {
        file: file.ok_or_else(|| "missing <file.num> for `sbc`".to_owned())?,
        data: data.ok_or_else(|| "missing required `--data <data.json>` for `sbc`".to_owned())?,
        model,
        sims,
        mode,
        primed,
        chains,
        warmup,
        draws,
        seed,
        cache_dir,
        no_cache,
        json,
    })
}

fn parse_audit(args: &[String]) -> Result<AuditArgs, String> {
    let mut file: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut receipt = false;
    let mut ndjson = false;
    let mut ledger: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if arg == "--receipt" {
            receipt = true;
            i += 1;
        } else if arg == "--ndjson" {
            ndjson = true;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--model")? {
            model = Some(val.to_owned());
        } else if let Some(val) = consume_flag_value(args, &mut i, "--data")? {
            data = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "--ledger")? {
            ledger = Some(PathBuf::from(val));
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `audit`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `audit`"
            ));
        }
    }

    let file = file.ok_or_else(|| "missing <file.num> for `audit`".to_owned())?;
    let data =
        data.ok_or_else(|| "missing required `--data <data.json>` for `audit`".to_owned())?;
    Ok(AuditArgs {
        file,
        data,
        model,
        receipt,
        ndjson,
        ledger,
        json,
    })
}

fn parse_bisect(args: &[String]) -> Result<BisectArgs, String> {
    let (file, data, model, json) = parse_file_data_model(args, "bisect")?;
    Ok(BisectArgs {
        file,
        data,
        model,
        json,
    })
}

fn parse_import_stan(args: &[String]) -> Result<ImportStanArgs, String> {
    let mut file: Option<PathBuf> = None;
    let mut model = DEFAULT_IMPORT_MODEL.to_owned();
    let mut module: Option<String> = None;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--model")? {
            val.clone_into(&mut model);
        } else if let Some(val) = consume_flag_value(args, &mut i, "--module")? {
            module = Some(val.to_owned());
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `import-stan`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `import-stan`"
            ));
        }
    }

    Ok(ImportStanArgs {
        file: file.ok_or_else(|| "missing <file.stan> for `import-stan`".to_owned())?,
        model,
        module,
        json,
    })
}

fn parse_file_data_model(
    args: &[String],
    cmd: &str,
) -> Result<(PathBuf, PathBuf, Option<String>, bool), String> {
    let mut file: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--model")? {
            model = Some(val.to_owned());
        } else if let Some(val) = consume_flag_value(args, &mut i, "--data")? {
            data = Some(PathBuf::from(val));
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `{cmd}`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `{cmd}`"
            ));
        }
    }

    let file = file.ok_or_else(|| format!("missing <file.num> for `{cmd}`"))?;
    let data = data.ok_or_else(|| format!("missing required `--data <data.json>` for `{cmd}`"))?;
    Ok((file, data, model, json))
}

/// Matches either `--flag value` or `--flag=value`, advancing `*idx`.
fn consume_flag_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag: &str,
) -> Result<Option<&'a str>, String> {
    let cur = args[*idx].as_str();
    if cur == flag {
        let next = args
            .get(*idx + 1)
            .ok_or_else(|| format!("missing value for `{flag}`"))?;
        *idx += 2;
        Ok(Some(next.as_str()))
    } else if let Some(rest) = cur.strip_prefix(flag).and_then(|s| s.strip_prefix('=')) {
        *idx += 1;
        Ok(Some(rest))
    } else {
        Ok(None)
    }
}

fn parse_usize_flag(flag: &str, val: &str) -> Result<usize, String> {
    val.parse()
        .map_err(|_| format!("invalid `{flag}` value `{val}` (expected non-negative integer)"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCHOOLS_NUM: &str = r"module demo.schools

model schools[School, Obs](school: index[School][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
}
";

    const SCHOOLS_DATA_JSON: &str = r#"{
  "dims": { "School": 4, "Obs": 12 },
  "school": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
  "y": [1.1, 0.9, 1.4, -0.5, -0.8, -0.2, 2.0, 2.3, 1.8, 0.1, 0.4, -0.2]
}
"#;

    #[test]
    fn failed_certificate_replay_is_an_error_not_a_zero_count() {
        let model = compile_source(SCHOOLS_NUM, &ModuleRegistry::new(), None).expect("compile");
        let mut plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        assert_eq!(count_verified_certificates(&plan), Ok(1));
        plan.eliminations[0].certificate.digest.0[0] ^= 1;
        let err = count_verified_certificates(&plan).expect_err("tampered certificate");
        assert!(err.contains("digest mismatch"), "{err}");
    }

    #[test]
    fn audit_ndjson_emits_valid_lines_and_verifies_receipt_digest() {
        let dir =
            std::env::temp_dir().join(format!("numenomics_cli_ndjson_unit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let model_path = dir.join("schools.num");
        let data_path = dir.join("data.json");
        let ledger_path = dir.join("ledger.json");
        fs::write(&model_path, SCHOOLS_NUM).expect("write model");
        fs::write(&data_path, SCHOOLS_DATA_JSON).expect("write data");

        let args = vec![
            "audit".to_owned(),
            model_path.to_str().expect("utf8 model").to_owned(),
            "--model".to_owned(),
            "schools".to_owned(),
            "--data".to_owned(),
            data_path.to_str().expect("utf8 data").to_owned(),
            "--ledger".to_owned(),
            ledger_path.to_str().expect("utf8 ledger").to_owned(),
            "--ndjson".to_owned(),
        ];
        let ndjson = run_cli(&args).expect("audit --ndjson");
        assert!(ndjson.ends_with('\n'));
        let parsed: Vec<Value> = ndjson
            .lines()
            .map(|line| serde_json::from_str(line).expect("valid NDJSON line"))
            .collect();
        assert!(parsed.len() >= 2, "expected header + proven lines");
        assert_eq!(parsed[0]["kind"], "header");
        assert_eq!(parsed[0]["schema_version"], RECEIPT_SCHEMA_VERSION);
        assert_eq!(parsed[0]["model_name"], "schools");
        assert_eq!(parsed[0]["all_certificates_verified"], true);
        let proven_line = parsed
            .iter()
            .find(|v| v["kind"] == "proven")
            .expect("expected kind=proven line");
        assert_eq!(proven_line["rule"], RULE_LOGQUAD_BLOCK_DIAG);
        assert_eq!(
            proven_line["pre_hash"].as_str().expect("pre_hash").len(),
            64
        );
        assert_eq!(
            proven_line["post_hash"].as_str().expect("post_hash").len(),
            64
        );
        assert!(
            parsed.iter().any(|v| v["kind"] == "unverified"),
            "expected Pass 6 unverified bijector entry"
        );
        assert!(ledger_path.exists(), "expected --ledger reconciled");

        let receipt_args = vec![
            "audit".to_owned(),
            model_path.to_str().expect("utf8 model").to_owned(),
            "--model".to_owned(),
            "schools".to_owned(),
            "--data".to_owned(),
            data_path.to_str().expect("utf8 data").to_owned(),
            "--receipt".to_owned(),
        ];
        let receipt_str = run_cli(&receipt_args).expect("audit --receipt");
        let receipt: VerificationReceipt =
            serde_json::from_str(&receipt_str).expect("deserialize VerificationReceipt");
        assert!(receipt.verify_digest(), "receipt digest must verify");
        assert_eq!(
            receipt.receipt_digest,
            parsed[0]["receipt_digest"].as_str().expect("digest")
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
