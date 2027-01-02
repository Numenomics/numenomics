//! Unified zero-extra-dependency CLI library for the Numenomics PPL (RFC-000 §9.1).
//!
//! Exposes [`run_cli`] so both the thin `numenomics` binary and in-process
//! integration tests can exercise all subcommands: `doc`, `check`, `fmt`,
//! `explain`, `sample`, `predict`, `loo`, `priorsense`, `bench`, `sbc`, `bisect`, `audit`,
//! `import-stan`, and `mcp`.

#![forbid(unsafe_code)]

mod atomic_write;
mod bench;
mod diagnostic;
mod doc;
mod help;
pub mod mcp;
pub mod plan_emit;
mod sbc_cache;
pub mod sbi;
pub mod tabular_io;

pub use bench::BenchArgs;
pub use plan_emit::{
    PlanEmitOptions, PlanOutputFormat, emit_contract_program, emit_declarative_plan,
    emit_rewrite_pair,
};
pub use sbi::{SbiAction, SbiArgs};
pub use tabular_io::{
    DataFileKind, LoadedModelData, detect_data_file_kind, load_model_data_file,
    load_model_data_with_encodings, load_predict_data_file, load_table_file,
    load_tabular_data_file, read_parquet_table,
};

use atomic_write::write_atomic;
use numenomics_cert::{
    AssumedEntry, AssumptionLedger, LedgerStatus, RECEIPT_SCHEMA_VERSION, RULE_FP_STABILIZE,
    RULE_HELMERT_COLLAPSE, RULE_HELMERT_ZERO_MEAN, RULE_HMM_MARGINAL, RULE_KRONECKER_GP_MARGINAL,
    RULE_LOGQUAD_BLOCK_DIAG, RULE_LOGQUAD_BLOCK_DIAG_MV, RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG,
    RULE_LOGQUAD_NC_BLOCK_DIAG, RULE_LOGQUAD_NC_BLOCK_DIAG_MV, RULE_NON_CENTER,
    RULE_PARTIAL_CENTER, RULE_THIN_QR, VerificationReceipt,
};
use numenomics_lower::{
    AUDIT_TOL, DEFAULT_POWER_SCALE_ALPHA, EngineMeta, InferenceMode, LooResult, NumFit,
    OutputContract, PplLaplaceOptions, PplOptimizeOptions, PplPathfinderOptions, PredictKind,
    SampleConfig, SampleOptions, SbcConfig, SbcMode, TabularTable, TargetEssConfig,
    TargetEssExtensionMode, TargetEssTopologyPreference, attach_emits, audit_plan,
    bind_tabular_to_predict_data, compute_loo, laplace_posterior, loo_compare, max_discrepancy,
    normalize_explain_dim_header, optimize_posterior, parse_bound_data_str, parse_bound_data_value,
    parse_loo_result_value, parse_named_loos_value, pathfinder_posterior, power_scale_sensitivity,
    predict_with_kind, replay_plan_certificates, sample_reduced_posterior_with_options,
    stacking_weights, try_count_reduced_coords, try_count_state_coords, with_charts,
};
use numenomics_model::{DecisionStatus, FileId, Model, VarKind, check_model};
use numenomics_passes::{
    AblatablePass, AblatedPasses, BoundData, CompileOptions, CompiledPlan, PlanCache,
    ReducedPosterior, compile_plan, compile_plan_for_data, compile_plan_with_data,
};
use numenomics_ref::DataEnv;
use numenomics_stan_import::import_stan;
use numenomics_syntax::{
    CompileError, ModuleRegistry, compile_source, format_source, lower_file, parse_file,
};
use sbc_cache::{SbcCache, SbcRun};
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
    /// Emit a declarative `inference-plan/v3` / `contract-program/v3` JSON plan without running MCMC.
    Plan(PlanArgs),
    /// Benchmark `optimize=0` vs `optimize=6` and emit a verifiable speedup receipt.
    Bench(BenchArgs),
    /// Compile, bind, and sample posterior draws.
    Sample(SampleArgs),
    /// Compute MAP / penalized-MLE point estimate via L-BFGS.
    Optimize(OptimizeArgs),
    /// Compute Laplace Gaussian approximation at the MAP mode.
    Laplace(LaplaceArgs),
    /// Run multi-path Pathfinder with PSIS importance resampling.
    Pathfinder(PathfinderArgs),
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
    /// Run simulation-based and amortized inference (`fit`, `verify`, `sample`, `log-prob`, `compare`, `diagnose`).
    Sbi(SbiArgs),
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
    /// Emit a `plan_validator`-compatible `inference-plan/v3` JSON document without running MCMC.
    pub plan_json: bool,
    /// Compiler passes disabled via repeatable `--ablate-pass <name>`.
    pub ablated: AblatedPasses,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics plan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Optional JSON data file for concrete dimension sizes and verified data supports.
    pub data: Option<PathBuf>,
    /// Pass stack optimization level (`0..=7`, default `6`).
    pub optimize: u8,
    /// Number of Markov chains declared on `Sample` (default `4`).
    pub chains: usize,
    /// Inference engine (`cascade` [default] or `nuts`).
    pub mode: InferenceMode,
    /// Production output contract (`independent-batch` [default] or `integral-estimate`).
    pub output_contract: OutputContract,
    /// Optional explicit sampler kernel override (`hmc`, `adaptive-walnuts`, `mams`).
    pub kernel: Option<numenomics_cert::PlanSamplerKernel>,
    /// Output format (`plan`, `contract`, or `rewrite-pair`).
    pub format: PlanOutputFormat,
    /// Compiler passes disabled via repeatable `--ablate-pass <name>`.
    pub ablated: AblatedPasses,
    /// Emit structured JSON output (always JSON for `plan`; accepted for CLI symmetry).
    pub json: bool,
}

/// Arguments for `numenomics sample`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Path to JSON data file (required unless `--plan-json` is set on a static-dim model).
    pub data: Option<PathBuf>,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Inference engine / mode (`cascade` [default], `nuts`, `pathfinder`, `laplace`, `optimize`).
    pub mode: InferenceMode,
    /// Number of Markov chains.
    pub chains: Option<usize>,
    /// Warmup iterations per chain.
    pub warmup: Option<usize>,
    /// Post-warmup draws per chain.
    pub draws: Option<usize>,
    /// Optional target effective sample size (`--target-ess <N>`, `>= 100`).
    pub target_ess: Option<u64>,
    /// Optional `target_ess` extension mode (`--target-ess-mode discard-and-double|independent-pilot|bounded-geometric`).
    pub target_ess_mode: Option<TargetEssExtensionMode>,
    /// Optional execution topology preference (`--topology auto|single-chain|lockstep-w4|gpu-many-chain`).
    pub topology: Option<TargetEssTopologyPreference>,
    /// Base PRNG seed.
    pub seed: Option<u64>,
    /// Optional path to write a self-contained `.numfit` JSON artifact.
    pub save_fit: Option<PathBuf>,
    /// Emit a `plan_validator`-compatible `inference-plan/v3` JSON document without running MCMC.
    pub plan_json: bool,
    /// Compiler passes disabled via repeatable `--ablate-pass <name>`.
    pub ablated: AblatedPasses,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics optimize`.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizeArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Path to JSON data file.
    pub data: PathBuf,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Include Pass 6 support bijector Jacobian (`true` = MAP, `false` = penalized MLE).
    pub jacobian: bool,
    /// Maximum L-BFGS iterations.
    pub max_iters: usize,
    /// Euclidean gradient norm convergence tolerance.
    pub grad_tol: f64,
    /// Base PRNG seed.
    pub seed: u64,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics laplace`.
#[derive(Debug, Clone, PartialEq)]
pub struct LaplaceArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Path to JSON data file.
    pub data: PathBuf,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Number of Gaussian draws drawn from the Laplace approximation.
    pub draws: usize,
    /// Maximum L-BFGS iterations for mode finding.
    pub max_iters: usize,
    /// Euclidean gradient norm convergence tolerance.
    pub grad_tol: f64,
    /// Base PRNG seed.
    pub seed: u64,
    /// Optional path to write a self-contained `.numfit` JSON artifact.
    pub save_fit: Option<PathBuf>,
    /// Emit structured JSON output.
    pub json: bool,
}

/// Arguments for `numenomics pathfinder`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathfinderArgs {
    /// Path to `.num` source file.
    pub file: PathBuf,
    /// Path to JSON data file.
    pub data: PathBuf,
    /// Optional entry model name.
    pub model: Option<String>,
    /// Number of independent Pathfinder optimization paths.
    pub paths: usize,
    /// Number of PSIS-resampled posterior draws returned.
    pub draws: usize,
    /// Candidate draws per path (`0` = automatic).
    pub draws_per_path: usize,
    /// Maximum evaluations per path (`0` = automatic).
    pub max_evals_per_path: usize,
    /// Base PRNG seed.
    pub seed: u64,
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
    /// Optional output `.num` file path (defaults to stdout when omitted).
    pub out: Option<PathBuf>,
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
    let wants_json_errors = cli_wants_json_errors(args);
    match parse_command(args).and_then(|cmd| execute(cmd, stdin_text)) {
        Ok(mut out) => {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            Ok(out)
        }
        Err(err) => {
            if wants_json_errors {
                Err(format_cli_json_error(&err))
            } else {
                Err(err)
            }
        }
    }
}

fn cli_wants_json_errors(args: &[String]) -> bool {
    let Some(first) = args.first() else {
        return false;
    };
    if matches!(first.as_str(), "mcp" | "help" | "--help" | "-h") {
        return false;
    }
    args.iter().any(|a| a == "--json" || a == "--plan-json")
        && !args.iter().any(|a| a == "--help" || a == "-h")
}

fn format_cli_json_error(err: &str) -> String {
    let trimmed = err.trim();
    if trimmed.starts_with('{') && serde_json::from_str::<Value>(trimmed).is_ok() {
        return err.to_owned();
    }
    let doc = json!({
        "ok": false,
        "error": err,
    });
    serde_json::to_string_pretty(&doc).unwrap_or_else(|_| err.to_owned())
}

fn execute(command: Command, stdin_text: Option<&str>) -> Result<String, String> {
    match command {
        Command::Doc(a) => doc::render_doc(a.topic.as_deref(), a.json),
        Command::Check(a) => cmd_check(&a),
        Command::Fmt(a) => cmd_fmt(&a, stdin_text),
        Command::Explain(a) => cmd_explain(&a),
        Command::Plan(a) => cmd_plan(&a),
        Command::Bench(a) => bench::cmd_bench(&a),
        Command::Sample(a) => cmd_sample(&a),
        Command::Optimize(a) => cmd_optimize(&a),
        Command::Laplace(a) => cmd_laplace(&a),
        Command::Pathfinder(a) => cmd_pathfinder(&a),
        Command::Predict(a) => cmd_predict(&a),
        Command::Loo(a) => cmd_loo(&a),
        Command::LooCompare(a) => cmd_loo_compare(&a),
        Command::Priorsense(a) => cmd_priorsense(&a),
        Command::Sbc(a) => cmd_sbc(&a),
        Command::Audit(a) => cmd_audit(&a),
        Command::Bisect(a) => cmd_bisect(&a),
        Command::Sbi(a) => sbi::cmd_sbi(&a),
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
        "plan" => Ok(Command::Plan(parse_plan(rest)?)),
        "bench" => Ok(Command::Bench(parse_bench(rest)?)),
        "sample" => Ok(Command::Sample(parse_sample(rest)?)),
        "optimize" | "map" => Ok(Command::Optimize(parse_optimize(rest)?)),
        "laplace" => Ok(Command::Laplace(parse_laplace(rest)?)),
        "pathfinder" => Ok(Command::Pathfinder(parse_pathfinder(rest)?)),
        "predict" => Ok(Command::Predict(parse_predict(rest)?)),
        "loo" => Ok(Command::Loo(parse_loo(rest)?)),
        "loo-compare" => Ok(Command::LooCompare(parse_loo_compare(rest)?)),
        "priorsense" => Ok(Command::Priorsense(parse_priorsense(rest)?)),
        "sbc" => Ok(Command::Sbc(parse_sbc(rest)?)),
        "audit" => Ok(Command::Audit(parse_audit(rest)?)),
        "bisect" => Ok(Command::Bisect(parse_bisect(rest)?)),
        "sbi" => Ok(Command::Sbi(sbi::parse_sbi(rest)?)),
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
    load_model_data_file(path, model)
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
    parse_bound_data_value(val, model)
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

fn check_all_models_in_source(
    src: &str,
    entry_model: Option<&str>,
) -> Result<Vec<Model>, Vec<CompileError>> {
    let reg = ModuleRegistry::new();
    if entry_model.is_some() {
        return compile_source(src, &reg, entry_model)
            .map(|m| vec![m])
            .map_err(|e| vec![e]);
    }
    let ast = parse_file(src, FileId(0)).map_err(|e| vec![CompileError::Parse(e)])?;
    if ast.models.len() <= 1 {
        return compile_source(src, &reg, None)
            .map(|m| vec![m])
            .map_err(|e| vec![e]);
    }
    let mut seen_names = BTreeSet::new();
    for m_def in &ast.models {
        if !seen_names.insert(m_def.name.as_str()) {
            return Err(vec![CompileError::Lower(numenomics_syntax::LowerError {
                span: m_def.span,
                message: format!("duplicate model definition `{}`", m_def.name),
            })]);
        }
    }
    let mut models = Vec::with_capacity(ast.models.len());
    let mut errors = Vec::new();
    for m_def in &ast.models {
        match lower_file(&ast, &reg, Some(&m_def.name)) {
            Ok(model) => match check_model(&model) {
                Ok(_) => models.push(model),
                Err(errs) => errors.push(CompileError::Check(errs)),
            },
            Err(err) => errors.push(CompileError::Lower(err)),
        }
    }
    if errors.is_empty() {
        Ok(models)
    } else {
        Err(errors)
    }
}

fn model_check_summary_json(model: &Model) -> Value {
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
    json!({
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
    })
}

pub(crate) fn check_source_json(
    src: &str,
    entry_model: Option<&str>,
    file_label: Option<&str>,
) -> (bool, Value) {
    match check_all_models_in_source(src, entry_model) {
        Ok(models) => {
            let summaries: Vec<Value> = models.iter().map(model_check_summary_json).collect();
            let mut doc = summaries
                .last()
                .cloned()
                .unwrap_or_else(|| json!({ "ok": true }));
            if summaries.len() > 1
                && let Some(obj) = doc.as_object_mut()
            {
                obj.insert("models".to_owned(), Value::Array(summaries));
            }
            if let (Some(label), Some(obj)) = (file_label, doc.as_object_mut()) {
                obj.insert("file".to_owned(), Value::String(label.to_owned()));
            }
            (true, doc)
        }
        Err(errs) => {
            let mut combined_diags = Vec::new();
            let mut stage = "check".to_owned();
            for (idx, err) in errs.iter().enumerate() {
                let single = diagnostic::to_json(src, err);
                if idx == 0
                    && let Some(s) = single.get("stage").and_then(Value::as_str)
                {
                    s.clone_into(&mut stage);
                }
                if let Some(arr) = single.get("diagnostics").and_then(Value::as_array) {
                    combined_diags.extend(arr.iter().cloned());
                }
            }
            let mut doc = json!({
                "ok": false,
                "stage": stage,
                "diagnostics": combined_diags,
            });
            if let Some(label) = file_label {
                doc["file"] = Value::String(label.to_owned());
            }
            (false, doc)
        }
    }
}

fn format_model_check_text(model: &Model, out: &mut String) {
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

    match check_all_models_in_source(&src, args.model.as_deref()) {
        Ok(models) => {
            let mut out = String::new();
            for model in &models {
                format_model_check_text(model, &mut out);
            }
            Ok(out)
        }
        Err(errs) => {
            let label = args.file.display().to_string();
            let rendered: Vec<String> = errs
                .iter()
                .map(|err| diagnostic::render(&label, &src, err))
                .collect();
            Err(rendered.join("\n"))
        }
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
#[allow(clippy::too_many_lines)]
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

    for elim in &plan.multi_obs_eliminations {
        step += 1;
        let id = format!("P4MO_{step}");
        let target = escape_mermaid_label(&elim.eliminated_name);
        let n_obs = elim.obs_factors.len();
        let theorem = escape_mermaid_label(&elim.certificate.theorem);
        let digest_hex = elim.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 4: LogQuad MultiObs({n_obs}) {target}<br/>{theorem} ({short_digest})\"]"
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

    for nc_mv in &plan.nc_mv_eliminations {
        step += 1;
        let id = format!("P4NCMV_{step}");
        let names = nc_mv
            .terms
            .iter()
            .map(|t| t.eliminated_name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let target = escape_mermaid_label(&names);
        let k = nc_mv.terms.len();
        let theorem = escape_mermaid_label(&nc_mv.certificate.theorem);
        let digest_hex = nc_mv.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 4: NonCentered BlockDiag({k}) [{target}]<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for gp in &plan.dense_gp_eliminations {
        step += 1;
        let id = format!("P4GP_{step}");
        let target = escape_mermaid_label(&gp.eliminated_name);
        let theorem = escape_mermaid_label(&gp.certificate.theorem);
        let digest_hex = gp.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 4: DenseGP {target}<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for kgp in &plan.kronecker_gp_eliminations {
        step += 1;
        let id = format!("P4KGP_{step}");
        let target = escape_mermaid_label(
            kgp.eliminated_name
                .as_deref()
                .unwrap_or(kgp.obs_var_name.as_str()),
        );
        let theorem = escape_mermaid_label(&kgp.certificate.theorem);
        let digest_hex = kgp.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 4: KroneckerGP {target}<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for db in &plan.dynamic_block_eliminations {
        step += 1;
        let id = format!("P4DB_{step}");
        let names = db
            .vars
            .iter()
            .map(|v| v.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let target = escape_mermaid_label(&names);
        let theorem = escape_mermaid_label(&db.certificate.theorem);
        let digest_hex = db.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 4: DynamicBlock [{target}]<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for conj in &plan.conjugate_eliminations {
        step += 1;
        let id = format!("P4CONJ_{step}");
        let target = escape_mermaid_label(&conj.eliminated_name);
        let theorem = escape_mermaid_label(&conj.certificate.theorem);
        let digest_hex = conj.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 4: Conjugate {target}<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for qr in &plan.thin_qr_rewrites {
        step += 1;
        let id = format!("P5QR_{step}");
        let target = escape_mermaid_label(&qr.beta_name);
        let theorem = escape_mermaid_label(&qr.certificate.theorem);
        let digest_hex = qr.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 5: ThinQR {target}<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for hc in &plan.helmert_collapses {
        step += 1;
        let id = format!("P5HC_{step}");
        let target = escape_mermaid_label(&format!("{}+{}", hc.intercept_name, hc.group_name));
        let theorem = escape_mermaid_label(&hc.certificate.theorem);
        let digest_hex = hc.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 5: HelmertCollapse {target}<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for hz in &plan.helmert_zero_means {
        step += 1;
        let id = format!("P5HZM_{step}");
        let target = escape_mermaid_label(&hz.group_name);
        let theorem = escape_mermaid_label(&hz.certificate.theorem);
        let digest_hex = hz.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 5: HelmertZeroMean {target}<br/>{theorem} ({short_digest})\"]"
        );
        let _ = writeln!(out, "  {prev} --> {id}");
        prev = id;
    }

    for pc in &plan.partial_centerings {
        step += 1;
        let id = format!("P5PC_{step}");
        let target = escape_mermaid_label(&pc.centered_name);
        let theorem = escape_mermaid_label(&pc.certificate.theorem);
        let digest_hex = pc.certificate.digest.to_hex();
        let short_digest = short_hex(&digest_hex);
        let _ = writeln!(
            out,
            "  {id}[\"Pass 5: PartialCenter {target}<br/>{theorem} ({short_digest})\"]"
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
    bound: Option<&BoundData>,
    optimize: u8,
) -> Result<(Arc<CompiledPlan>, String, Value), String> {
    explain_model_json_with_ablated(plans, model, bound, optimize, AblatedPasses::EMPTY)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn explain_model_json_with_ablated(
    plans: &mut PlanCache,
    model: &Model,
    bound: Option<&BoundData>,
    optimize: u8,
    ablated: AblatedPasses,
) -> Result<(Arc<CompiledPlan>, String, Value), String> {
    let empty_dims = BTreeMap::new();
    let dim_sizes = bound.map_or(&empty_dims, |b| &b.dim_sizes);
    let opts = CompileOptions {
        optimize,
        certified: true,
        ablated,
        ..CompileOptions::default()
    };
    let t0 = Instant::now();
    // Strict `PlanCache` isolation: concrete bound data enables dataset-specific Pass 5
    // rewrites (`thin_qr`, `partial_center`, data-informed Helmert) that must never leak
    // into the data-independent `PlanCache`.
    let plan = match bound {
        Some(data) if !data.is_empty() => {
            Arc::new(compile_plan_with_data(model, opts, data).map_err(|e| e.to_string())?)
        }
        _ => plans
            .get_or_compile(model, opts)
            .map_err(|e| e.to_string())?,
    };
    let compile_us = t0.elapsed().as_micros();
    let (certs, _) = replay_plan_certificates(&plan)?;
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

    let mut mv_eliminations: Vec<Value> = plan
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
    mv_eliminations.extend(plan.nc_mv_eliminations.iter().map(|nc_mv| {
        let names: Vec<&str> = nc_mv
            .terms
            .iter()
            .map(|t| t.eliminated_name.as_str())
            .collect();
        json!({
            "eliminated": names,
            "group_dim": nc_mv.group_dim_name,
            "feature_dim": nc_mv.terms.len(),
            "obs_dim": nc_mv.obs_dim_name,
            "rule_id": nc_mv.certificate.rule_id,
            "theorem": nc_mv.certificate.theorem,
            "certificate_digest": nc_mv.certificate.digest.to_hex(),
        })
    }));

    let compile_us_u64 = u64::try_from(compile_us).unwrap_or(u64::MAX);
    let mut doc = json!({
        "ok": true,
        "model": model.name,
        "optimize": optimize,
        "model_hash": hash,
        "orig_dim": orig_dim,
        "reduced_dim": reduced_dim,
        "compile_us": compile_us_u64,
        "certificates_verified": certs.len(),
        "explain": explain_text,
        "mermaid": mermaid,
        "fp_stabilizations": fp_stabilizations,
        "hmm_marginals": hmm_marginals,
        "mv_eliminations": mv_eliminations,
        "decisions": decisions,
    });
    if !plan.ablated_passes.is_empty()
        && let Some(obj) = doc.as_object_mut()
    {
        obj.insert(
            "ablated_passes".to_owned(),
            json!(plan.ablated_passes.names()),
        );
    }
    Ok((plan, explain_text, doc))
}

fn collect_explain_decisions(plan: &CompiledPlan) -> Vec<Value> {
    let mut fp_iter = plan.fp_stabilizations.iter();
    let mut hmm_iter = plan.hmm_marginals.iter();
    let mut elim_iter = plan.eliminations.iter();
    let mut multi_obs_iter = plan.multi_obs_eliminations.iter();
    let mut mv_iter = plan.mv_eliminations.iter();
    let mut nc_mv_iter = plan.nc_mv_eliminations.iter();
    let mut gp_iter = plan.dense_gp_eliminations.iter();
    let mut kgp_iter = plan.kronecker_gp_eliminations.iter();
    let mut db_iter = plan.dynamic_block_eliminations.iter();
    let mut conj_iter = plan.conjugate_eliminations.iter();
    let mut qr_iter = plan.thin_qr_rewrites.iter();
    let mut hc_iter = plan.helmert_collapses.iter();
    let mut hz_iter = plan.helmert_zero_means.iter();
    let mut pc_iter = plan.partial_centerings.iter();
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
                    (4, RULE_LOGQUAD_BLOCK_DIAG | RULE_LOGQUAD_NC_BLOCK_DIAG) => elim_iter
                        .next()
                        .map(|item| item.certificate.digest.to_hex()),
                    (4, RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG) => multi_obs_iter
                        .next()
                        .map(|item| item.certificate.digest.to_hex()),
                    (4, RULE_LOGQUAD_BLOCK_DIAG_MV) => {
                        mv_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (4, RULE_LOGQUAD_NC_BLOCK_DIAG_MV) => nc_mv_iter
                        .next()
                        .map(|item| item.certificate.digest.to_hex()),
                    (4, numenomics_passes::RULE_DENSE_GP_MARGINAL) => {
                        gp_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (4, RULE_KRONECKER_GP_MARGINAL) => {
                        kgp_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (4, numenomics_passes::RULE_DYNAMIC_BLOCK_MARGINAL) => {
                        db_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (
                        4,
                        numenomics_passes::RULE_CONJUGATE_BETA_BINOMIAL
                        | numenomics_passes::RULE_CONJUGATE_GAMMA_POISSON
                        | numenomics_passes::RULE_CONJUGATE_DIRICHLET_MULTINOMIAL,
                    ) => conj_iter
                        .next()
                        .map(|item| item.certificate.digest.to_hex()),
                    (5, RULE_THIN_QR) => {
                        qr_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (5, RULE_HELMERT_COLLAPSE) => {
                        hc_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (5, RULE_HELMERT_ZERO_MEAN) => {
                        hz_iter.next().map(|item| item.certificate.digest.to_hex())
                    }
                    (5, RULE_PARTIAL_CENTER) => {
                        pc_iter.next().map(|item| item.certificate.digest.to_hex())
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

fn cmd_explain(args: &ExplainArgs) -> Result<String, String> {
    let model = compile_file(&args.file, args.model.as_deref())?;
    if args.plan_json {
        let bound = match &args.data {
            Some(data_path) => Some(load_json_data(data_path, &model)?),
            None => None,
        };
        let plan_doc = emit_declarative_plan(
            &model,
            bound.as_ref(),
            PlanEmitOptions {
                optimize: args.optimize,
                ablated: args.ablated,
                ..PlanEmitOptions::default()
            },
        )?;
        return serde_json::to_string_pretty(&plan_doc)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }
    let bound = match &args.data {
        Some(data_path) => Some(load_json_data(data_path, &model)?),
        None => None,
    };
    let empty_dims = BTreeMap::new();
    let dim_sizes = bound.as_ref().map_or(&empty_dims, |b| &b.dim_sizes);

    let (plan, explain_text, doc) = explain_model_json_with_ablated(
        &mut PlanCache::new(),
        &model,
        bound.as_ref(),
        args.optimize,
        args.ablated,
    )?;
    if args.json {
        return serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }
    if args.mermaid {
        return Ok(plan_to_mermaid(&plan, dim_sizes));
    }

    let compile_us = doc["compile_us"].as_u64().unwrap_or(0);
    let mut out = String::new();
    let _ = writeln!(out, "Model: {} (optimize={})", model.name, args.optimize);
    out.push_str(&explain_text);
    let _ = writeln!(out, "  SHA-256: {}", plan.model_hash.to_hex());
    let _ = writeln!(out, "  Compile time: {compile_us} µs");
    Ok(out)
}

fn cmd_plan(args: &PlanArgs) -> Result<String, String> {
    let model = compile_file(&args.file, args.model.as_deref())?;
    let bound = match &args.data {
        Some(data_path) => Some(load_json_data(data_path, &model)?),
        None => None,
    };
    let opts = PlanEmitOptions {
        optimize: args.optimize,
        n_chains: args.chains,
        mode: args.mode,
        output_contract: args.output_contract,
        kernel: args.kernel,
        ablated: args.ablated,
    };
    match args.format {
        PlanOutputFormat::Plan => {
            let doc = emit_declarative_plan(&model, bound.as_ref(), opts)?;
            serde_json::to_string_pretty(&doc)
                .map_err(|e| format!("JSON serialization failed: {e}"))
        }
        PlanOutputFormat::Contract => {
            let doc = emit_contract_program(&model, bound.as_ref(), opts)?;
            serde_json::to_string_pretty(&doc)
                .map_err(|e| format!("JSON serialization failed: {e}"))
        }
        PlanOutputFormat::RewritePair => {
            let doc = emit_rewrite_pair(&model, bound.as_ref(), opts)?;
            serde_json::to_string_pretty(&doc)
                .map_err(|e| format!("JSON serialization failed: {e}"))
        }
    }
}

pub(crate) fn sample_model_json_with_fit(
    model: &Model,
    num_source: &str,
    bound: &BoundData,
    config: &SampleConfig,
) -> Result<(String, numenomics_lower::SampleOutput, u128, Value, NumFit), String> {
    let (hash, out, compile_us, doc, fit, _) =
        sample_model_json_with_fit_mode(model, num_source, bound, config, InferenceMode::Cascade)?;
    Ok((hash, out, compile_us, doc, fit))
}

#[allow(clippy::too_many_lines)]
pub(crate) fn sample_model_json_with_fit_mode(
    model: &Model,
    num_source: &str,
    bound: &BoundData,
    config: &SampleConfig,
    mode: InferenceMode,
) -> Result<
    (
        String,
        numenomics_lower::SampleOutput,
        u128,
        Value,
        NumFit,
        EngineMeta,
    ),
    String,
> {
    sample_model_json_with_fit_mode_and_options(
        model,
        num_source,
        bound,
        config,
        mode,
        CompileOptions::default(),
    )
}

#[allow(clippy::too_many_lines)]
pub(crate) fn sample_model_json_with_fit_mode_and_options(
    model: &Model,
    num_source: &str,
    bound: &BoundData,
    config: &SampleConfig,
    mode: InferenceMode,
    compile_opts: CompileOptions,
) -> Result<
    (
        String,
        numenomics_lower::SampleOutput,
        u128,
        Value,
        NumFit,
        EngineMeta,
    ),
    String,
> {
    let mut sample_opts = SampleOptions::from(config.clone());
    sample_opts.mode = mode;
    sample_model_json_with_sample_options(model, num_source, bound, &sample_opts, compile_opts)
}

#[allow(clippy::too_many_lines)]
fn sample_model_json_with_sample_options(
    model: &Model,
    num_source: &str,
    bound: &BoundData,
    sample_opts: &SampleOptions,
    compile_opts: CompileOptions,
) -> Result<
    (
        String,
        numenomics_lower::SampleOutput,
        u128,
        Value,
        NumFit,
        EngineMeta,
    ),
    String,
> {
    let t0 = Instant::now();
    let plan =
        compile_plan_for_data(model, compile_opts, Some(bound)).map_err(|e| e.to_string())?;
    let model_hash_hex = plan.model_hash.to_hex();
    let orig_dim =
        try_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes);
    let reduced_dim = try_count_reduced_coords(&plan, &bound.dim_sizes);
    let explain_text =
        normalize_explain_dim_header(&plan.explain(&bound.dim_sizes), orig_dim, reduced_dim);
    let certs_verified = count_verified_certificates(&plan)?;
    let posterior = ReducedPosterior::bind(plan, bound)?;
    let local_compile_us = t0.elapsed().as_micros();

    let (mut output, meta) =
        sample_reduced_posterior_with_options(&posterior, Some(bound), sample_opts, &model.name)?;
    let base_cfg = sample_opts.to_sample_config();
    let effective_cfg = meta.effective_sample_config(&base_cfg);
    let emit_warnings = attach_emits(model, bound, &effective_cfg, &mut output)?;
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
        &effective_cfg,
        &output,
    )?
    .with_engine_meta(&meta);
    let mut doc = json!({
        "ok": true,
        "model": model.name,
        "model_hash": model_hash_hex,
        "engine": meta.engine,
        "route": meta.route,
        "reduced_dim": output.reduced_dim,
        "full_dim": output.full_dim,
        "certificates_verified": certs_verified,
        "n_chains": effective_cfg.n_chains,
        "total_draws": output.total_draws,
        "divergences": output.divergences,
        "compile_us": compile_us_u64,
        "sample_ms": sample_ms_u64,
        "summaries": num_fit.summaries,
    });
    if let Some(ref receipt) = meta.target_ess_receipt {
        doc["target_ess_receipt"] = json!(receipt);
    }
    if let Some(n_evals) = meta.n_evals {
        doc["n_evals"] = json!(n_evals);
    }
    if let Some(warmup_draws) = meta.warmup_draws {
        doc["warmup_draws"] = json!(warmup_draws);
    }
    if let Some(warmup_evals) = meta.warmup_evals {
        doc["warmup_evals"] = json!(warmup_evals);
    }
    if let Some(k) = meta.pareto_k {
        doc["pareto_k"] = json!(k);
    }
    if let Some(elbo) = meta.elbo {
        doc["elbo"] = json!(elbo);
    }
    if let Some(ldc) = meta.log_det_cov {
        doc["log_det_cov"] = json!(ldc);
    }
    if let Some(lz) = meta.laplace_log_z {
        doc["laplace_log_z"] = json!(lz);
    }
    if let Some(lpm) = meta.log_density_mode {
        doc["log_density_mode"] = json!(lpm);
    }
    if let Some(gn) = meta.grad_norm {
        doc["grad_norm"] = json!(gn);
    }
    if let Some(conv) = meta.converged {
        doc["converged"] = json!(conv);
    }
    if let Some(ref hm) = meta.hessian_method {
        doc["hessian_method"] = json!(hm);
    }
    if let Some(hr) = meta.hessian_regularized {
        doc["hessian_regularized"] = json!(hr);
    }
    if !emit_warnings.is_empty() {
        doc["emit_warnings"] = json!(emit_warnings);
    }
    Ok((model_hash_hex, output, compile_us, doc, num_fit, meta))
}

/// Replays every certificate of `plan` and returns their number. A failed replay is an error:
/// a count of `0` would read as "no rewrites" and let the unsound plan be sampled.
fn count_verified_certificates(plan: &CompiledPlan) -> Result<usize, String> {
    replay_plan_certificates(plan).map(|(replayed, _)| replayed.len())
}

#[allow(clippy::too_many_lines)]
fn cmd_sample(args: &SampleArgs) -> Result<String, String> {
    let raw_src = read_source(&args.file)?;
    let model = compile_text(
        &raw_src,
        args.model.as_deref(),
        &args.file.display().to_string(),
    )?;
    if args.plan_json {
        let bound = match &args.data {
            Some(data_path) => Some(load_json_data(data_path, &model)?),
            None => None,
        };
        let defaults = SampleConfig::default();
        let plan_doc = emit_declarative_plan(
            &model,
            bound.as_ref(),
            PlanEmitOptions {
                optimize: 6,
                n_chains: args.chains.unwrap_or(defaults.n_chains),
                mode: args.mode,
                output_contract: OutputContract::IndependentBatch,
                kernel: None,
                ablated: args.ablated,
            },
        )?;
        return serde_json::to_string_pretty(&plan_doc)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }
    let data_path = args
        .data
        .as_ref()
        .ok_or_else(|| "missing required `--data <data.json>` for `sample`".to_owned())?;
    let loaded = load_model_data_with_encodings(data_path, &model)?;
    let bound = loaded.bound;

    let defaults = SampleConfig::default();
    let target_ess_config =
        if args.target_ess.is_some() || args.target_ess_mode.is_some() || args.topology.is_some() {
            let mut te = TargetEssConfig::with_target_ess(args.target_ess.unwrap_or(400));
            if let Some(m) = args.target_ess_mode {
                te.extension_mode = m;
            }
            if let Some(t) = args.topology {
                te.topology = t;
            }
            Some(te)
        } else {
            None
        };
    let sample_opts = SampleOptions {
        n_chains: args.chains.unwrap_or(defaults.n_chains),
        n_warmup: args.warmup.unwrap_or(defaults.n_warmup),
        n_draws: args.draws.unwrap_or(defaults.n_draws),
        seed: args.seed.unwrap_or(defaults.seed),
        mode: args.mode,
        target_ess: args.target_ess,
        target_ess_config,
    };

    let (model_hash_hex, output, compile_us, mut doc, num_fit, meta) =
        sample_model_json_with_sample_options(
            &model,
            &raw_src,
            &bound,
            &sample_opts,
            CompileOptions::default().with_ablated_passes(args.ablated),
        )?;
    let num_fit = num_fit.with_tabular_encodings(loaded.group_encodings, loaded.dim_encodings);
    if !num_fit.group_encodings.is_empty()
        && let Some(obj) = doc.as_object_mut()
    {
        obj.insert("group_encodings".to_owned(), json!(num_fit.group_encodings));
        obj.insert("dim_encodings".to_owned(), json!(num_fit.dim_encodings));
    }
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
    let route_suffix = meta
        .route
        .as_deref()
        .map_or_else(String::new, |r| format!(" ({r})"));
    let _ = writeln!(
        out,
        "Engine: {}{route_suffix}  |  Dims: {} → {}  |  Draws: {}  |  Divergences: {}",
        meta.engine, output.full_dim, output.reduced_dim, output.total_draws, output.divergences
    );
    let _ = writeln!(
        out,
        "Compile: {compile_us} µs  |  Sample: {} ms",
        output.sample_ms
    );
    if let Some(receipt) = meta.target_ess_receipt.as_ref() {
        let rhat_label = if receipt.used_nested_rhat {
            "nested-Rhat"
        } else {
            "Rhat"
        };
        let _ = writeln!(
            out,
            "Target ESS: {} ({})  |  Topology: {}  |  Horizon: {} ({} ext)  |  min_ess: {:.1}  |  max_{}: {:.4}  |  Reached: {}",
            receipt.target_ess,
            receipt.receipt_tag.to_wire(),
            receipt.chosen_topology.to_wire(),
            receipt.committed_horizon,
            receipt.n_extensions,
            receipt.achieved_min_ess,
            rhat_label,
            receipt.achieved_max_rhat,
            receipt.target_reached
        );
    }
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

fn cmd_optimize(args: &OptimizeArgs) -> Result<String, String> {
    let raw_src = read_source(&args.file)?;
    let model = compile_text(
        &raw_src,
        args.model.as_deref(),
        &args.file.display().to_string(),
    )?;
    let bound = load_json_data(&args.data, &model)?;
    let plan = compile_plan_for_data(&model, CompileOptions::default(), Some(&bound))
        .map_err(|e| e.to_string())?;
    let certs_verified = count_verified_certificates(&plan)?;
    let posterior = ReducedPosterior::bind(plan, &bound)?;
    let opts = PplOptimizeOptions {
        jacobian: args.jacobian,
        max_iters: args.max_iters,
        grad_tol: args.grad_tol,
        seed: args.seed,
    };
    let res = optimize_posterior(&model, &posterior, &bound, certs_verified, &opts)?;
    if args.json {
        let mut doc =
            serde_json::to_value(&res).map_err(|e| format!("JSON serialization failed: {e}"))?;
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("ok".to_owned(), Value::Bool(true));
        }
        return serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "Model: {} ({})",
        res.model_name,
        short_hex(&res.model_hash)
    );
    let _ = writeln!(
        out,
        "Engine: optimize (jacobian={})  |  Dims: {} → {}  |  Converged: {}",
        res.jacobian, res.orig_dim, res.reduced_dim, res.converged
    );
    let _ = writeln!(
        out,
        "log_density: {:.6}  |  grad_norm: {:.3e}  |  Evals: {}  |  Wall: {} ms",
        res.log_density, res.grad_norm, res.n_evals, res.wall_ms
    );
    out.push('\n');
    let _ = writeln!(out, "{:<24} | {:>14}", "param", "mode");
    let _ = writeln!(out, "{:-<24}-+-{:-<14}", "", "");
    for (name, val) in res.param_names.iter().zip(&res.values).take(MAX_TABLE_ROWS) {
        let _ = writeln!(out, "{name:<24} | {val:>14.6}");
    }
    let hidden = res.param_names.len().saturating_sub(MAX_TABLE_ROWS);
    if hidden > 0 {
        let _ = writeln!(
            out,
            "... ({hidden} more of {} parameters; `--json` has all)",
            res.param_names.len()
        );
    }
    for warning in &res.emit_warnings {
        let _ = writeln!(out, "warning: {warning}");
    }
    Ok(out)
}

fn cmd_laplace(args: &LaplaceArgs) -> Result<String, String> {
    let raw_src = read_source(&args.file)?;
    let model = compile_text(
        &raw_src,
        args.model.as_deref(),
        &args.file.display().to_string(),
    )?;
    let loaded = load_model_data_with_encodings(&args.data, &model)?;
    let bound = loaded.bound;
    let plan = compile_plan_for_data(&model, CompileOptions::default(), Some(&bound))
        .map_err(|e| e.to_string())?;
    let orig_dim =
        try_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes);
    let reduced_dim = try_count_reduced_coords(&plan, &bound.dim_sizes);
    let explain_text =
        normalize_explain_dim_header(&plan.explain(&bound.dim_sizes), orig_dim, reduced_dim);
    let certs_verified = count_verified_certificates(&plan)?;
    let posterior = ReducedPosterior::bind(plan, &bound)?;
    let opts = PplLaplaceOptions {
        n_draws: args.draws,
        seed: args.seed,
        max_iters: args.max_iters,
        grad_tol: args.grad_tol,
    };
    let (num_fit, meta, emit_warnings) = laplace_posterior(
        &model,
        &raw_src,
        &posterior,
        &bound,
        explain_text,
        certs_verified,
        &opts,
    )?;
    let num_fit = num_fit.with_tabular_encodings(loaded.group_encodings, loaded.dim_encodings);
    let mut doc = json!({
        "ok": true,
        "model": num_fit.model_name,
        "model_hash": num_fit.model_hash,
        "engine": meta.engine,
        "route": meta.route,
        "orig_dim": num_fit.orig_dim,
        "reduced_dim": num_fit.reduced_dim,
        "certificates_verified": certs_verified,
        "total_draws": num_fit.draws.len(),
        "log_density_mode": meta.log_density_mode,
        "grad_norm": meta.grad_norm,
        "converged": meta.converged,
        "log_det_cov": meta.log_det_cov,
        "laplace_log_z": meta.laplace_log_z,
        "hessian_method": meta.hessian_method,
        "hessian_regularized": meta.hessian_regularized,
        "n_evals": meta.n_evals,
        "wall_ms": meta.wall_ms,
        "summaries": num_fit.summaries,
    });
    if !emit_warnings.is_empty() {
        doc["emit_warnings"] = json!(emit_warnings);
    }
    if let Some(fit_path) = &args.save_fit {
        num_fit.save(fit_path)?;
        doc["fit_path"] = Value::String(fit_path.display().to_string());
    }
    if args.json {
        return serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "Model: {} ({})",
        num_fit.model_name,
        short_hex(&num_fit.model_hash)
    );
    let _ = writeln!(
        out,
        "Engine: laplace ({})  |  Dims: {} → {}  |  Draws: {}",
        meta.hessian_method.as_deref().unwrap_or("hessian"),
        num_fit.orig_dim,
        num_fit.reduced_dim,
        num_fit.draws.len()
    );
    let log_z_label = meta
        .laplace_log_z
        .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.6}"));
    let _ = writeln!(
        out,
        "laplace_log_z: {log_z_label}  |  log_det_cov: {:.6}  |  grad_norm: {:.3e}  |  Wall: {} ms",
        meta.log_det_cov.unwrap_or(f64::NAN),
        meta.grad_norm.unwrap_or(f64::NAN),
        meta.wall_ms
    );
    if let Some(fit_path) = &args.save_fit {
        let _ = writeln!(out, "Saved fit: {}", fit_path.display());
    }
    out.push('\n');
    out.push_str(&summary_table(&num_fit));
    for warning in &emit_warnings {
        let _ = writeln!(out, "warning: {warning}");
    }
    Ok(out)
}

fn cmd_pathfinder(args: &PathfinderArgs) -> Result<String, String> {
    let raw_src = read_source(&args.file)?;
    let model = compile_text(
        &raw_src,
        args.model.as_deref(),
        &args.file.display().to_string(),
    )?;
    let loaded = load_model_data_with_encodings(&args.data, &model)?;
    let bound = loaded.bound;
    let plan = compile_plan_for_data(&model, CompileOptions::default(), Some(&bound))
        .map_err(|e| e.to_string())?;
    let orig_dim =
        try_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes);
    let reduced_dim = try_count_reduced_coords(&plan, &bound.dim_sizes);
    let explain_text =
        normalize_explain_dim_header(&plan.explain(&bound.dim_sizes), orig_dim, reduced_dim);
    let certs_verified = count_verified_certificates(&plan)?;
    let posterior = ReducedPosterior::bind(plan, &bound)?;
    let opts = PplPathfinderOptions {
        n_paths: args.paths,
        n_draws: args.draws,
        draws_per_path: args.draws_per_path,
        max_evals_per_path: args.max_evals_per_path,
        seed: args.seed,
    };
    let (num_fit, meta, emit_warnings) = pathfinder_posterior(
        &model,
        &raw_src,
        &posterior,
        &bound,
        explain_text,
        certs_verified,
        &opts,
    )?;
    let num_fit = num_fit.with_tabular_encodings(loaded.group_encodings, loaded.dim_encodings);
    let mut doc = json!({
        "ok": true,
        "model": num_fit.model_name,
        "model_hash": num_fit.model_hash,
        "engine": meta.engine,
        "route": meta.route,
        "orig_dim": num_fit.orig_dim,
        "reduced_dim": num_fit.reduced_dim,
        "certificates_verified": certs_verified,
        "n_paths": args.paths,
        "total_draws": num_fit.draws.len(),
        "pareto_k": meta.pareto_k,
        "elbo": meta.elbo,
        "n_evals": meta.n_evals,
        "wall_ms": meta.wall_ms,
        "summaries": num_fit.summaries,
    });
    if !emit_warnings.is_empty() {
        doc["emit_warnings"] = json!(emit_warnings);
    }
    if let Some(fit_path) = &args.save_fit {
        num_fit.save(fit_path)?;
        doc["fit_path"] = Value::String(fit_path.display().to_string());
    }
    if args.json {
        return serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "Model: {} ({})",
        num_fit.model_name,
        short_hex(&num_fit.model_hash)
    );
    let _ = writeln!(
        out,
        "Engine: pathfinder (paths={})  |  Dims: {} → {}  |  Draws: {}",
        args.paths,
        num_fit.orig_dim,
        num_fit.reduced_dim,
        num_fit.draws.len()
    );
    let _ = writeln!(
        out,
        "pareto_k: {:.4}  |  elbo: {:.4}  |  Evals: {}  |  Wall: {} ms",
        meta.pareto_k.unwrap_or(f64::NAN),
        meta.elbo.unwrap_or(f64::NAN),
        meta.n_evals.unwrap_or(0),
        meta.wall_ms
    );
    if let Some(fit_path) = &args.save_fit {
        let _ = writeln!(out, "Saved fit: {}", fit_path.display());
    }
    out.push('\n');
    out.push_str(&summary_table(&num_fit));
    for warning in &emit_warnings {
        let _ = writeln!(out, "warning: {warning}");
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
    let known_encodings = (!fit.dim_encodings.is_empty()).then_some(&fit.dim_encodings);
    let mut newdata = load_predict_data_file(&args.newdata, &model, known_encodings)?;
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

fn validate_no_unseen_dim_encodings(
    train_encodings: &BTreeMap<String, Vec<String>>,
    got_encodings: &BTreeMap<String, Vec<String>>,
    op: &str,
) -> Result<(), String> {
    for (dim_name, got_levels) in got_encodings {
        let Some(train_levels) = train_encodings.get(dim_name) else {
            return Err(format!(
                "`{op}` cannot encode categorical/string group labels for index dimension \
                 `{dim_name}` without a persisted training dictionary (`dim_encodings` missing \
                 for `{dim_name}`)"
            ));
        };
        if got_levels.len() > train_levels.len()
            && got_levels[..train_levels.len()] == train_levels[..]
        {
            let unseen = &got_levels[train_levels.len()..];
            return Err(format!(
                "`{op}` rejected unseen level(s) {unseen:?} for index dimension `{dim_name}` \
                 (training levels: {train_levels:?})"
            ));
        }
        if got_levels != train_levels {
            return Err(format!(
                "`{op}` group encoding mismatch for index dimension `{dim_name}` \
                 (expected {train_levels:?}, got {got_levels:?})"
            ));
        }
    }
    Ok(())
}

fn load_fit_bound_data(
    path: &Path,
    model: &Model,
    fit: &NumFit,
    op: &str,
) -> Result<BoundData, String> {
    let known_encodings = (!fit.dim_encodings.is_empty()).then_some(&fit.dim_encodings);
    let table = match detect_data_file_kind(path)? {
        DataFileKind::Csv | DataFileKind::Tsv | DataFileKind::Parquet => load_table_file(path)?,
        DataFileKind::Json => {
            let raw = fs::read_to_string(path)
                .map_err(|e| format!("failed to read data file `{}`: {e}", path.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse JSON data `{}`: {e}", path.display()))?;
            if TabularTable::is_tabular_json_value(&val) {
                TabularTable::from_json_value(&val)?
            } else {
                return parse_bound_data_value(&val, model);
            }
        }
    };
    let res = bind_tabular_to_predict_data(&table, model, None, known_encodings)?;
    validate_no_unseen_dim_encodings(&fit.dim_encodings, &res.dim_encodings, op)?;
    parse_bound_data_str(&res.newdata_json, model)
}

fn cmd_loo(args: &LooArgs) -> Result<String, String> {
    let fit = NumFit::load(&args.fit)?;
    let model = compile_text(
        &fit.num_source,
        Some(&fit.model_name),
        &args.fit.display().to_string(),
    )?;
    let bound = load_fit_bound_data(&args.data, &model, &fit, "loo")?;
    let loo = compute_loo(&fit, &bound)?;
    if args.json {
        return serde_json::to_string_pretty(&loo)
            .map_err(|e| format!("JSON serialization failed: {e}"));
    }
    Ok(loo.to_text())
}

fn load_shared_plain_json_if_applicable(path: &Path) -> Result<Option<Value>, String> {
    if detect_data_file_kind(path)? != DataFileKind::Json {
        return Ok(None);
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read data file `{}`: {e}", path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse JSON data `{}`: {e}", path.display()))?;
    if TabularTable::is_tabular_json_value(&val) {
        Ok(None)
    } else {
        Ok(Some(val))
    }
}

fn validate_shared_plain_json_dim_encodings(
    entries: &[(String, NumFit, BoundData)],
) -> Result<(), String> {
    let mut candidate_dims: BTreeSet<&str> = BTreeSet::new();
    for (_, fit, bound) in entries {
        for dim_name in fit.dim_encodings.keys() {
            candidate_dims.insert(dim_name.as_str());
        }
        for dim_name in bound.dim_sizes.keys() {
            candidate_dims.insert(dim_name.as_str());
        }
    }
    for dim_name in candidate_dims {
        let users: Vec<(&str, &NumFit)> = entries
            .iter()
            .filter(|(_, fit, bound)| {
                bound.dim_sizes.contains_key(dim_name) || fit.dim_encodings.contains_key(dim_name)
            })
            .map(|(label, fit, _)| (label.as_str(), fit))
            .collect();
        if users.len() < 2 {
            continue;
        }
        let first_label = users[0].0;
        let first_enc = users[0].1.dim_encodings.get(dim_name);
        if let Some((other_label, other_fit)) = users
            .iter()
            .skip(1)
            .find(|(_, f)| f.dim_encodings.get(dim_name) != first_enc)
        {
            let other_enc = other_fit.dim_encodings.get(dim_name);
            return Err(format!(
                "`loo-compare` cannot safely evaluate fits with differing `dim_encodings` \
                 against a shared plain integer JSON file for dimension `{dim_name}` \
                 (`{first_label}`: {first_enc:?}, `{other_label}`: {other_enc:?}); \
                 pass labeled tabular data (CSV, TSV, Parquet, or tabular JSON) so each fit \
                 encodes group labels against its own training dictionary"
            ));
        }
    }
    Ok(())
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
            if let Some(plain_json) = load_shared_plain_json_if_applicable(data_path)? {
                let mut entries = Vec::with_capacity(args.inputs.len());
                for (path, label) in args.inputs.iter().zip(labels) {
                    let fit = NumFit::load(path)?;
                    let model = compile_text(
                        &fit.num_source,
                        Some(&fit.model_name),
                        &path.display().to_string(),
                    )?;
                    let bound = parse_bound_data_value(&plain_json, &model)?;
                    entries.push((label, fit, bound));
                }
                validate_shared_plain_json_dim_encodings(&entries)?;
                for (label, fit, bound) in entries {
                    let loo = compute_loo(&fit, &bound)?;
                    named.push((label, loo));
                }
            } else {
                for (path, label) in args.inputs.iter().zip(labels) {
                    let fit = NumFit::load(path)?;
                    let model = compile_text(
                        &fit.num_source,
                        Some(&fit.model_name),
                        &path.display().to_string(),
                    )?;
                    let bound = load_fit_bound_data(data_path, &model, &fit, "loo-compare")?;
                    let loo = compute_loo(&fit, &bound)?;
                    named.push((label, loo));
                }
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

pub(crate) fn format_loo_compare(
    named_loos: &[(String, LooResult)],
) -> Result<(Value, String), String> {
    if named_loos.len() < 2 {
        return Err(format!(
            "loo-compare requires at least 2 models to compare, got {}",
            named_loos.len()
        ));
    }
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
    let bound = load_fit_bound_data(&args.data, &model, &fit, "priorsense")?;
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
    let mut doc = import_stan_json(&source, &args.model, args.module.as_deref())
        .map_err(|e| format!("{}: {e}", args.file.display()))?;
    // `#` starts a `.num` comment, so the text output stays a valid source file.
    let mut rendered = String::new();
    for warning in doc["warnings"].as_array().into_iter().flatten() {
        for line in warning.as_str().unwrap_or_default().lines() {
            let _ = writeln!(rendered, "# import-stan: {line}");
        }
    }
    rendered.push_str(doc["num_source"].as_str().unwrap_or_default());
    if !rendered.is_empty() && !rendered.ends_with('\n') {
        rendered.push('\n');
    }

    if let Some(out_path) = &args.out {
        write_atomic(out_path, "import_stan", rendered.as_bytes())
            .map_err(|e| format!("failed to write output `{}`: {e}", out_path.display()))?;
        if let Some(obj) = doc.as_object_mut() {
            obj.insert(
                "out".to_owned(),
                Value::String(out_path.display().to_string()),
            );
        }
        if args.json {
            return fmt_json_string(&doc);
        }
        let model_name = doc["model"].as_str().unwrap_or(&args.model);
        let mut msg = format!(
            "Wrote {} ({} bytes) -> {}\n",
            model_name,
            rendered.len(),
            out_path.display()
        );
        for warning in doc["warnings"].as_array().into_iter().flatten() {
            if let Some(text) = warning.as_str() {
                let _ = writeln!(msg, "warning: {text}");
            }
        }
        return Ok(msg);
    }

    if args.json {
        return fmt_json_string(&doc);
    }
    Ok(rendered)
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

fn cmd_audit(args: &AuditArgs) -> Result<String, String> {
    let model = compile_file(&args.file, args.model.as_deref())?;
    let bound = load_json_data(&args.data, &model)?;
    let plan = compile_plan_for_data(&model, CompileOptions::default(), Some(&bound))
        .map_err(|e| e.to_string())?;
    let report = audit_plan(&plan, &bound)?;
    let passed = report.passed;
    let mut doc = serde_json::to_value(&report)
        .map_err(|e| format!("failed to serialize audit report: {e}"))?;

    let mut ledger_status_out: Option<String> = None;
    if let Some(ledger_path) = &args.ledger {
        let (status, entries) = reconcile_ledger_file(ledger_path, &report.receipt)?;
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
            obj.insert(
                "ndjson".to_owned(),
                Value::String(report.receipt.to_ndjson()),
            );
        }
        let text = fmt_json_string(&doc)?;
        return if passed { Ok(text) } else { Err(text) };
    }
    if args.ndjson {
        let text = report.receipt.to_ndjson();
        return if passed { Ok(text) } else { Err(text) };
    }
    if args.receipt {
        let text = fmt_json_string(&doc["receipt"])?;
        return if passed { Ok(text) } else { Err(text) };
    }

    let mut out = String::new();
    let _ = writeln!(out, "Model: {} ({})", model.name, &report.model_hash[..12]);
    for cert in &report.certificates {
        let _ = writeln!(
            out,
            "  [cert] {}@{} ({}) VERIFIED",
            cert.rule_id,
            short_hex(&cert.digest),
            cert.eliminated
        );
    }
    let _ = writeln!(
        out,
        "  [diff] max |log p_ref - (log p_eval - log|J| + log p_cond)| = {:.3e} (tol={:.1e})",
        report.max_diff, report.tolerance
    );
    let _ = writeln!(
        out,
        "  [grad] max |grad_eval - grad_fd| = {:.3e} (tol={:.1e}, {} coord(s))",
        report.grad_max_diff, report.grad_tolerance, report.grad_coords_checked
    );
    let _ = writeln!(
        out,
        "  [receipt] {} ({})",
        RECEIPT_SCHEMA_VERSION,
        short_hex(&report.receipt.receipt_digest)
    );
    if let (Some(status), Some(ledger_path)) = (ledger_status_out, &args.ledger) {
        let _ = writeln!(out, "  [ledger] {status} ({})", ledger_path.display());
    }
    if passed {
        let _ = writeln!(
            out,
            "AUDIT PASSED ({} cert(s) verified, max discrepancy {:.3e}, grad discrepancy {:.3e})",
            report.certificates_verified, report.max_diff, report.grad_max_diff
        );
        Ok(out)
    } else {
        Err(format!(
            "{out}AUDIT FAILED: max discrepancy {:.3e} (tol {:.1e}), grad discrepancy {:.3e} (tol {:.1e})",
            report.max_diff, report.tolerance, report.grad_max_diff, report.grad_tolerance
        ))
    }
}

/// Audits the plan of one optimization level: `(status, JSON fields)`.
fn bisect_level(model: &Model, bound: &BoundData, opt: u8) -> Result<(LevelStatus, Value), String> {
    let plan = compile_plan_for_data(
        model,
        CompileOptions {
            optimize: opt,
            certified: true,
            ..CompileOptions::default()
        },
        Some(bound),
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
        ..CompileOptions::default()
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
    let mut ablated = AblatedPasses::EMPTY;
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
        } else if let Some(val) = consume_flag_value(args, &mut idx, "--ablate-pass")? {
            ablated.insert(AblatablePass::parse(val)?);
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
        ablated,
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
    let mut plan_json = false;
    let mut ablated = AblatedPasses::EMPTY;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if arg == "--plan-json" {
            plan_json = true;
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
        } else if let Some(val) = consume_flag_value(args, &mut i, "--ablate-pass")? {
            ablated.insert(AblatablePass::parse(val)?);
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
        plan_json,
        ablated,
        json,
    })
}

fn parse_plan(args: &[String]) -> Result<PlanArgs, String> {
    let mut file: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut data: Option<PathBuf> = None;
    let mut optimize = 6u8;
    let mut chains = SampleConfig::default().n_chains;
    let mut mode = InferenceMode::Cascade;
    let mut output_contract = OutputContract::IndependentBatch;
    let mut kernel: Option<numenomics_cert::PlanSamplerKernel> = None;
    let mut format = PlanOutputFormat::Plan;
    let mut ablated = AblatedPasses::EMPTY;
    let mut json = true;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" || arg == "--plan-json" {
            json = true;
            i += 1;
        } else if arg == "--evidence" {
            output_contract = OutputContract::IntegralEstimate;
            i += 1;
        } else if arg == "--contract" {
            format = PlanOutputFormat::Contract;
            i += 1;
        } else if arg == "--rewrite-pair" {
            format = PlanOutputFormat::RewritePair;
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
        } else if let Some(val) = consume_flag_value(args, &mut i, "--chains")? {
            chains = parse_usize_flag("--chains", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--engine")? {
            mode = InferenceMode::parse(val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--mode")? {
            mode = InferenceMode::parse(val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--output-contract")? {
            output_contract = plan_emit::parse_output_contract(val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--kernel")? {
            kernel = Some(plan_emit::parse_plan_kernel(val)?);
        } else if let Some(val) = consume_flag_value(args, &mut i, "--format")? {
            format = PlanOutputFormat::parse(val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--ablate-pass")? {
            ablated.insert(AblatablePass::parse(val)?);
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `plan`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!("unexpected positional argument `{arg}` for `plan`"));
        }
    }

    Ok(PlanArgs {
        file: file.ok_or_else(|| "missing <file.num> for `plan`".to_owned())?,
        model,
        data,
        optimize,
        chains,
        mode,
        output_contract,
        kernel,
        format,
        ablated,
        json,
    })
}

fn parse_sample(args: &[String]) -> Result<SampleArgs, String> {
    let mut file: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut mode = InferenceMode::Cascade;
    let mut chains: Option<usize> = None;
    let mut warmup: Option<usize> = None;
    let mut draws: Option<usize> = None;
    let mut target_ess: Option<u64> = None;
    let mut target_ess_mode: Option<TargetEssExtensionMode> = None;
    let mut topology: Option<TargetEssTopologyPreference> = None;
    let mut seed: Option<u64> = None;
    let mut save_fit: Option<PathBuf> = None;
    let mut plan_json = false;
    let mut ablated = AblatedPasses::EMPTY;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if arg == "--plan-json" {
            plan_json = true;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--model")? {
            model = Some(val.to_owned());
        } else if let Some(val) = consume_flag_value(args, &mut i, "--data")? {
            data = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "--engine")? {
            mode = InferenceMode::parse(val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--mode")? {
            mode = InferenceMode::parse(val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--chains")? {
            chains = Some(parse_usize_flag("--chains", val)?);
        } else if let Some(val) = consume_flag_value(args, &mut i, "--warmup")? {
            warmup = Some(parse_usize_flag("--warmup", val)?);
        } else if let Some(val) = consume_flag_value(args, &mut i, "--draws")? {
            draws = Some(parse_usize_flag("--draws", val)?);
        } else if let Some(val) = consume_flag_value(args, &mut i, "--target-ess")? {
            target_ess = Some(
                val.parse()
                    .map_err(|_| format!("invalid `--target-ess` value `{val}`"))?,
            );
        } else if let Some(val) = consume_flag_value(args, &mut i, "--target-ess-mode")? {
            target_ess_mode = Some(TargetEssExtensionMode::parse_flexible(val)?);
        } else if let Some(val) = consume_flag_value(args, &mut i, "--topology")? {
            topology = Some(TargetEssTopologyPreference::parse_flexible(val)?);
        } else if let Some(val) = consume_flag_value(args, &mut i, "--seed")? {
            seed = Some(
                val.parse()
                    .map_err(|_| format!("invalid `--seed` value `{val}`"))?,
            );
        } else if let Some(val) = consume_flag_value(args, &mut i, "--save-fit")? {
            save_fit = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "--ablate-pass")? {
            ablated.insert(AblatablePass::parse(val)?);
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

    if !plan_json && data.is_none() {
        return Err("missing required `--data <data.json>` for `sample`".to_owned());
    }

    Ok(SampleArgs {
        file: file.ok_or_else(|| "missing <file.num> for `sample`".to_owned())?,
        data,
        model,
        mode,
        chains,
        warmup,
        draws,
        target_ess,
        target_ess_mode,
        topology,
        seed,
        save_fit,
        plan_json,
        ablated,
        json,
    })
}

fn parse_optimize(args: &[String]) -> Result<OptimizeArgs, String> {
    let defaults = PplOptimizeOptions::default();
    let mut file: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut jacobian = defaults.jacobian;
    let mut max_iters = defaults.max_iters;
    let mut grad_tol = defaults.grad_tol;
    let mut seed = defaults.seed;
    let mut json = false;
    let mut i = 0;

    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if arg == "--jacobian" {
            jacobian = true;
            i += 1;
        } else if arg == "--no-jacobian" {
            jacobian = false;
            i += 1;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--model")? {
            model = Some(val.to_owned());
        } else if let Some(val) = consume_flag_value(args, &mut i, "--data")? {
            data = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "--max-iters")? {
            max_iters = parse_usize_flag("--max-iters", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--grad-tol")? {
            let parsed: f64 = val
                .parse()
                .map_err(|_| format!("invalid `--grad-tol` value `{val}`"))?;
            if !(parsed > 0.0 && parsed.is_finite()) {
                return Err(format!("`--grad-tol` must be finite and > 0, got {val}"));
            }
            grad_tol = parsed;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--seed")? {
            seed = val
                .parse()
                .map_err(|_| format!("invalid `--seed` value `{val}`"))?;
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `optimize`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `optimize`"
            ));
        }
    }

    Ok(OptimizeArgs {
        file: file.ok_or_else(|| "missing <file.num> for `optimize`".to_owned())?,
        data: data
            .ok_or_else(|| "missing required `--data <data.json>` for `optimize`".to_owned())?,
        model,
        jacobian,
        max_iters,
        grad_tol,
        seed,
        json,
    })
}

fn parse_laplace(args: &[String]) -> Result<LaplaceArgs, String> {
    let defaults = PplLaplaceOptions::default();
    let mut file: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut draws = defaults.n_draws;
    let mut max_iters = defaults.max_iters;
    let mut grad_tol = defaults.grad_tol;
    let mut seed = defaults.seed;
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
        } else if let Some(val) = consume_flag_value(args, &mut i, "--draws")? {
            draws = parse_usize_flag("--draws", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--max-iters")? {
            max_iters = parse_usize_flag("--max-iters", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--grad-tol")? {
            let parsed: f64 = val
                .parse()
                .map_err(|_| format!("invalid `--grad-tol` value `{val}`"))?;
            if !(parsed > 0.0 && parsed.is_finite()) {
                return Err(format!("`--grad-tol` must be finite and > 0, got {val}"));
            }
            grad_tol = parsed;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--seed")? {
            seed = val
                .parse()
                .map_err(|_| format!("invalid `--seed` value `{val}`"))?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--save-fit")? {
            save_fit = Some(PathBuf::from(val));
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `laplace`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `laplace`"
            ));
        }
    }

    Ok(LaplaceArgs {
        file: file.ok_or_else(|| "missing <file.num> for `laplace`".to_owned())?,
        data: data
            .ok_or_else(|| "missing required `--data <data.json>` for `laplace`".to_owned())?,
        model,
        draws,
        max_iters,
        grad_tol,
        seed,
        save_fit,
        json,
    })
}

fn parse_pathfinder(args: &[String]) -> Result<PathfinderArgs, String> {
    let defaults = PplPathfinderOptions::default();
    let mut file: Option<PathBuf> = None;
    let mut data: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut paths = defaults.n_paths;
    let mut draws = defaults.n_draws;
    let mut draws_per_path = defaults.draws_per_path;
    let mut max_evals_per_path = defaults.max_evals_per_path;
    let mut seed = defaults.seed;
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
        } else if let Some(val) = consume_flag_value(args, &mut i, "--paths")? {
            paths = parse_usize_flag("--paths", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--draws")? {
            draws = parse_usize_flag("--draws", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--draws-per-path")? {
            draws_per_path = parse_usize_flag("--draws-per-path", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--max-evals-per-path")? {
            max_evals_per_path = parse_usize_flag("--max-evals-per-path", val)?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--seed")? {
            seed = val
                .parse()
                .map_err(|_| format!("invalid `--seed` value `{val}`"))?;
        } else if let Some(val) = consume_flag_value(args, &mut i, "--save-fit")? {
            save_fit = Some(PathBuf::from(val));
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag `{arg}` for `pathfinder`"));
        } else if file.is_none() {
            file = Some(PathBuf::from(arg));
            i += 1;
        } else {
            return Err(format!(
                "unexpected positional argument `{arg}` for `pathfinder`"
            ));
        }
    }

    Ok(PathfinderArgs {
        file: file.ok_or_else(|| "missing <file.num> for `pathfinder`".to_owned())?,
        data: data
            .ok_or_else(|| "missing required `--data <data.json>` for `pathfinder`".to_owned())?,
        model,
        paths,
        draws,
        draws_per_path,
        max_evals_per_path,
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
    } else if inputs.len() < 2 {
        return Err(
            "loo-compare requires at least 2 <fit.numfit> or <loo.json> inputs (or `--loos <loos.json>` with >= 2 models)"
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
    let mut out: Option<PathBuf> = None;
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
        } else if let Some(val) = consume_flag_value(args, &mut i, "--out")? {
            if val.is_empty() {
                return Err("`--out` must not be empty".to_owned());
            }
            out = Some(PathBuf::from(val));
        } else if let Some(val) = consume_flag_value(args, &mut i, "-o")? {
            if val.is_empty() {
                return Err("`-o` must not be empty".to_owned());
            }
            out = Some(PathBuf::from(val));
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
        out,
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

    #[test]
    fn parse_import_stan_accepts_short_and_long_out_flags() {
        let s = |xs: &[&str]| xs.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();

        let short =
            parse_command(&s(&["import-stan", "model.stan", "-o", "model.num"])).expect("short -o");
        assert_eq!(
            short,
            Command::ImportStan(ImportStanArgs {
                file: PathBuf::from("model.stan"),
                model: DEFAULT_IMPORT_MODEL.to_owned(),
                module: None,
                out: Some(PathBuf::from("model.num")),
                json: false,
            })
        );

        let long = parse_command(&s(&[
            "import-stan",
            "model.stan",
            "--out=dir/model.num",
            "--model",
            "schools",
            "--json",
        ]))
        .expect("long --out=");
        assert_eq!(
            long,
            Command::ImportStan(ImportStanArgs {
                file: PathBuf::from("model.stan"),
                model: "schools".to_owned(),
                module: None,
                out: Some(PathBuf::from("dir/model.num")),
                json: true,
            })
        );

        let stdout_default =
            parse_command(&s(&["import-stan", "model.stan"])).expect("stdout default");
        assert_eq!(
            stdout_default,
            Command::ImportStan(ImportStanArgs {
                file: PathBuf::from("model.stan"),
                model: DEFAULT_IMPORT_MODEL.to_owned(),
                module: None,
                out: None,
                json: false,
            })
        );

        assert!(
            parse_command(&s(&["import-stan", "model.stan", "-o"]))
                .expect_err("missing -o value")
                .contains("missing value for `-o`")
        );
        assert!(
            parse_command(&s(&["import-stan", "model.stan", "--out"]))
                .expect_err("missing --out value")
                .contains("missing value for `--out`")
        );
        assert!(
            parse_command(&s(&["import-stan", "model.stan", "--out="]))
                .expect_err("empty --out value")
                .contains("must not be empty")
        );
    }

    #[allow(clippy::too_many_lines)]
    #[test]
    fn ablate_pass_flag_parses_across_subcommands_rejects_unknown_and_disables_passes() {
        let s = |xs: &[&str]| xs.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();

        // 1. Repeatable parsing across explain, plan, bench, and sample.
        let Command::Explain(ex) = parse_command(&s(&[
            "explain",
            "m.num",
            "--ablate-pass",
            "conjugate",
            "--ablate-pass=hoist_inv_div",
        ]))
        .expect("parse explain") else {
            panic!("expected Explain");
        };
        assert!(ex.ablated.contains(AblatablePass::Conjugate));
        assert!(ex.ablated.contains(AblatablePass::HoistInvDiv));
        assert!(!ex.ablated.contains(AblatablePass::SparseRows));

        let Command::Plan(pl) = parse_command(&s(&[
            "plan",
            "m.num",
            "--ablate-pass",
            "markov",
            "--ablate-pass",
            "sparse_rows",
        ]))
        .expect("parse plan") else {
            panic!("expected Plan");
        };
        assert!(pl.ablated.contains(AblatablePass::Markov));
        assert!(pl.ablated.contains(AblatablePass::SparseRows));

        let Command::Bench(bn) = parse_command(&s(&[
            "bench",
            "m.num",
            "--data",
            "d.json",
            "--ablate-pass",
            "dense_gp",
        ]))
        .expect("parse bench") else {
            panic!("expected Bench");
        };
        assert!(bn.ablated.contains(AblatablePass::DenseGp));

        let Command::Sample(sp) = parse_command(&s(&[
            "sample",
            "m.num",
            "--data",
            "d.json",
            "--ablate-pass",
            "non_center",
            "--ablate-pass",
            "affine_peel",
        ]))
        .expect("parse sample") else {
            panic!("expected Sample");
        };
        assert!(sp.ablated.contains(AblatablePass::NonCenter));
        assert!(sp.ablated.contains(AblatablePass::AffinePeel));

        // 2. Unknown pass name produces a clear error listing valid names.
        let err = parse_command(&s(&["explain", "m.num", "--ablate-pass", "bogus_pass"]))
            .expect_err("unknown pass must fail");
        assert!(err.contains("bogus_pass"), "err={err}");
        assert!(err.contains("conjugate"), "err={err}");
        assert!(err.contains("hoist_inv_div"), "err={err}");
        assert!(err.contains("sparse_rows"), "err={err}");

        // 3. `--help` lists valid `--ablate-pass` names on explain/plan/bench/sample.
        for sub in ["explain", "plan", "bench", "sample"] {
            let h = help::command(sub).expect("help");
            assert!(
                h.contains("--ablate-pass"),
                "{sub} help missing --ablate-pass"
            );
            assert!(h.contains("hoist_inv_div"), "{sub} help missing pass list");
        }

        // 4. End-to-end `explain` & `plan` reflect `--ablate-pass` and suppress elimination.
        let dir = std::env::temp_dir().join("numenomics_cli_ablate_pass_test");
        let _ = fs::create_dir_all(&dir);
        let num_path = dir.join("schools.num");
        let data_path = dir.join("schools.json");
        fs::write(
            &num_path,
            r"
model schools[School](y: real[School]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
        observe y[g] ~ normal(alpha[g], 1)
    }
}
",
        )
        .expect("write .num");
        fs::write(&data_path, r#"{"School": 4, "y": [1.0, 2.0, -0.5, 0.5]}"#).expect("write .json");

        let default_json = run_cli(&s(&[
            "explain",
            num_path.to_str().unwrap(),
            "--data",
            data_path.to_str().unwrap(),
            "--json",
        ]))
        .expect("explain default");
        let v_def: Value = serde_json::from_str(&default_json).expect("json");
        assert_eq!(v_def["reduced_dim"], 2);

        let ablated_json = run_cli(&s(&[
            "explain",
            num_path.to_str().unwrap(),
            "--data",
            data_path.to_str().unwrap(),
            "--ablate-pass",
            "logquad",
            "--ablate-pass",
            "non_center",
            "--json",
        ]))
        .expect("explain ablated");
        let v_abl: Value = serde_json::from_str(&ablated_json).expect("json");
        assert_eq!(v_abl["reduced_dim"], 6);
        assert_eq!(v_abl["ablated_passes"], json!(["logquad", "non_center"]));

        let plan_abl = run_cli(&s(&[
            "plan",
            num_path.to_str().unwrap(),
            "--data",
            data_path.to_str().unwrap(),
            "--ablate-pass",
            "logquad",
        ]))
        .expect("plan ablated");
        assert!(
            plan_abl.contains("Ablated compiler passes (--ablate-pass): logquad"),
            "plan output missing ablated pass note: {plan_abl}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn cli_loo_compare_and_priorsense_preserve_non_lexicographic_dim_encodings_and_reject_unseen() {
        let s = |args: &[&str]| -> Vec<String> { args.iter().map(|a| (*a).to_owned()).collect() };
        let dir = std::env::temp_dir().join("numenomics_cli_dim_encodings_loo_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        let src = r"
model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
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
        let num_path = dir.join("schools.num");
        fs::write(&num_path, src).expect("write .num");

        // Train fit1 with non-lexicographic factor order `["B", "A"]`:
        // "B" -> ID 0 (y ≈ -5), "A" -> ID 1 (y ≈ +5).
        let train_tab_ba = json!({
            "__numenomics_tabular__": true,
            "n_rows": 8,
            "columns": [
                {
                    "name": "school",
                    "kind": "categorical",
                    "levels": ["B", "A"],
                    "codes": [0, 0, 0, 0, 1, 1, 1, 1]
                },
                {
                    "name": "y",
                    "kind": "float",
                    "values": [-5.1, -4.9, -5.0, -5.05, 5.1, 4.9, 5.0, 5.05]
                }
            ]
        });
        let train_ba_path = dir.join("train_ba.json");
        fs::write(&train_ba_path, train_tab_ba.to_string()).expect("write train_ba");
        let fit_ba_path = dir.join("fit_ba.numfit");
        run_cli(&s(&[
            "sample",
            num_path.to_str().unwrap(),
            "--data",
            train_ba_path.to_str().unwrap(),
            "--chains",
            "2",
            "--warmup",
            "40",
            "--draws",
            "40",
            "--seed",
            "42",
            "--save-fit",
            fit_ba_path.to_str().unwrap(),
        ]))
        .expect("sample fit_ba");
        let loaded_ba = NumFit::load(&fit_ba_path).expect("load fit_ba");
        assert_eq!(
            loaded_ba.dim_encodings.get("School"),
            Some(&vec!["B".to_owned(), "A".to_owned()])
        );

        // Train fit2 with lexicographic factor order `["A", "B"]` on the exact same observations.
        let train_csv_ab = dir.join("train_ab.csv");
        fs::write(
            &train_csv_ab,
            "school,y\nA,5.1\nA,4.9\nA,5.0\nA,5.05\nB,-5.1\nB,-4.9\nB,-5.0\nB,-5.05\n",
        )
        .expect("write csv");
        let fit_ab_path = dir.join("fit_ab.numfit");
        run_cli(&s(&[
            "sample",
            num_path.to_str().unwrap(),
            "--data",
            train_csv_ab.to_str().unwrap(),
            "--chains",
            "2",
            "--warmup",
            "40",
            "--draws",
            "40",
            "--seed",
            "43",
            "--save-fit",
            fit_ab_path.to_str().unwrap(),
        ]))
        .expect("sample fit_ab");
        let loaded_ab = NumFit::load(&fit_ab_path).expect("load fit_ab");
        assert_eq!(
            loaded_ab.dim_encodings.get("School"),
            Some(&vec!["A".to_owned(), "B".to_owned()])
        );

        // Exact integer reference matching fit_ba's `["B", "A"]` order for `train_csv_ab` rows
        // (rows 0..4 are "A" -> ID 1, rows 4..8 are "B" -> ID 0).
        let int_ref_path = dir.join("ref_ba.json");
        fs::write(
            &int_ref_path,
            r#"{"dims":{"School":2,"Obs":8},"school":[1,1,1,1,0,0,0,0],"y":[5.1,4.9,5.0,5.05,-5.1,-4.9,-5.0,-5.05]}"#,
        )
        .expect("write ref_ba");
        let loo_ref: Value = serde_json::from_str(
            &run_cli(&s(&[
                "loo",
                fit_ba_path.to_str().unwrap(),
                "--data",
                int_ref_path.to_str().unwrap(),
                "--json",
            ]))
            .expect("loo ref"),
        )
        .expect("json");
        let loo_csv: Value = serde_json::from_str(
            &run_cli(&s(&[
                "loo",
                fit_ba_path.to_str().unwrap(),
                "--data",
                train_csv_ab.to_str().unwrap(),
                "--json",
            ]))
            .expect("loo csv"),
        )
        .expect("json");
        let diff =
            (loo_csv["elpd_loo"].as_f64().unwrap() - loo_ref["elpd_loo"].as_f64().unwrap()).abs();
        assert!(
            diff < 1e-9,
            "CLI loo on plain CSV must preserve fit_ba's [\"B\", \"A\"] encoding (csv={}, ref={})",
            loo_csv["elpd_loo"],
            loo_ref["elpd_loo"]
        );

        // `priorsense` must also preserve fit_ba's `["B", "A"]` encoding identically.
        let ps_ref: Value = serde_json::from_str(
            &run_cli(&s(&[
                "priorsense",
                fit_ba_path.to_str().unwrap(),
                "--data",
                int_ref_path.to_str().unwrap(),
                "--json",
            ]))
            .expect("priorsense ref"),
        )
        .expect("json");
        let ps_csv: Value = serde_json::from_str(
            &run_cli(&s(&[
                "priorsense",
                fit_ba_path.to_str().unwrap(),
                "--data",
                train_csv_ab.to_str().unwrap(),
                "--json",
            ]))
            .expect("priorsense csv"),
        )
        .expect("json");
        assert!(
            (ps_csv["lik_pareto_k_hi"].as_f64().unwrap()
                - ps_ref["lik_pareto_k_hi"].as_f64().unwrap())
            .abs()
                < 1e-9
                && (ps_csv["params"][0]["lik_sensitivity"].as_f64().unwrap()
                    - ps_ref["params"][0]["lik_sensitivity"].as_f64().unwrap())
                .abs()
                    < 1e-9,
            "priorsense on plain CSV must match integer reference"
        );

        // `loo-compare` across fit_ba (`["B", "A"]`) and fit_ab (`["A", "B"]`) on the same CSV
        // encodes each fit against its own `dim_encodings` so both achieve nearly equal ELPD!
        let cmp: Value = serde_json::from_str(
            &run_cli(&s(&[
                "loo-compare",
                fit_ba_path.to_str().unwrap(),
                fit_ab_path.to_str().unwrap(),
                "--data",
                train_csv_ab.to_str().unwrap(),
                "--json",
            ]))
            .expect("loo-compare"),
        )
        .expect("json");
        let rows = cmp["comparison"].as_array().expect("comparison rows");
        assert_eq!(rows.len(), 2);
        let elpd0 = rows[0]["elpd_loo"].as_f64().unwrap();
        let elpd1 = rows[1]["elpd_loo"].as_f64().unwrap();
        assert!(
            (elpd0 - elpd1).abs() < 5.0,
            "fits with opposite dim_encodings on same CSV should agree on ELPD, got {elpd0} vs {elpd1}"
        );

        // Shared plain integer JSON with reversed `dim_encodings` (`["B", "A"]` vs `["A", "B"]`)
        // MUST fail closed and advise labeled tabular input!
        let err_json_mismatch = run_cli(&s(&[
            "loo-compare",
            fit_ba_path.to_str().unwrap(),
            fit_ab_path.to_str().unwrap(),
            "--data",
            int_ref_path.to_str().unwrap(),
            "--json",
        ]))
        .expect_err("loo-compare on shared plain JSON with reversed dim_encodings must fail");
        let err_json_val: Value = serde_json::from_str(&err_json_mismatch).expect("error json");
        let err_json_msg = err_json_val["error"].as_str().unwrap_or("");
        assert!(
            err_json_msg.contains("dim_encodings")
                && err_json_msg.contains("School")
                && err_json_msg.contains("CSV"),
            "expected clear dim_encodings mismatch error advising CSV/tabular, got: {err_json_mismatch}"
        );

        // Shared plain integer JSON when one fit has categorical `dim_encodings` and another has
        // none for shared dim `School` MUST also fail closed.
        let fit_raw_path = dir.join("fit_raw.numfit");
        run_cli(&s(&[
            "sample",
            num_path.to_str().unwrap(),
            "--data",
            int_ref_path.to_str().unwrap(),
            "--chains",
            "2",
            "--warmup",
            "40",
            "--draws",
            "40",
            "--seed",
            "44",
            "--save-fit",
            fit_raw_path.to_str().unwrap(),
        ]))
        .expect("sample fit_raw");
        let err_json_missing = run_cli(&s(&[
            "loo-compare",
            fit_ba_path.to_str().unwrap(),
            fit_raw_path.to_str().unwrap(),
            "--data",
            int_ref_path.to_str().unwrap(),
            "--json",
        ]))
        .expect_err(
            "loo-compare on shared plain JSON with missing vs categorical dim_encodings must fail",
        );
        let err_missing_val: Value = serde_json::from_str(&err_json_missing).expect("error json");
        let err_missing_msg = err_missing_val["error"].as_str().unwrap_or("");
        assert!(
            err_missing_msg.contains("dim_encodings") && err_missing_msg.contains("School"),
            "expected missing dim_encodings conflict error, got: {err_json_missing}"
        );

        // Compatible shared plain integer JSON (same `dim_encodings`) still succeeds!
        let cmp_same_json: Value = serde_json::from_str(
            &run_cli(&s(&[
                "loo-compare",
                fit_ba_path.to_str().unwrap(),
                fit_ba_path.to_str().unwrap(),
                "--names",
                "ba_1,ba_2",
                "--data",
                int_ref_path.to_str().unwrap(),
                "--json",
            ]))
            .expect("loo-compare on shared plain JSON with identical dim_encodings must succeed"),
        )
        .expect("json");
        assert_eq!(cmp_same_json["comparison"].as_array().unwrap().len(), 2);

        // Unseen level `"C"` MUST be rejected by `loo`, `loo-compare`, and `priorsense`.
        let unseen_csv = dir.join("unseen.csv");
        fs::write(&unseen_csv, "school,y\nA,5.0\nB,-5.0\nC,0.0\n").expect("write unseen csv");
        for cmd in [
            vec![
                "loo",
                fit_ba_path.to_str().unwrap(),
                "--data",
                unseen_csv.to_str().unwrap(),
                "--json",
            ],
            vec![
                "priorsense",
                fit_ba_path.to_str().unwrap(),
                "--data",
                unseen_csv.to_str().unwrap(),
                "--json",
            ],
            vec![
                "loo-compare",
                fit_ba_path.to_str().unwrap(),
                fit_ab_path.to_str().unwrap(),
                "--data",
                unseen_csv.to_str().unwrap(),
                "--json",
            ],
        ] {
            let err = run_cli(&s(&cmd)).expect_err("unseen level C must fail");
            let err_val: Value = serde_json::from_str(&err).expect("error json");
            let err_msg = err_val["error"].as_str().unwrap_or("");
            assert!(
                err_msg.contains("unseen level") && err_msg.contains("\"C\""),
                "expected unseen level error for {cmd:?}, got: {err}"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sample_target_ess_400_cli_smoke_test() {
        let dir = std::env::temp_dir().join(format!(
            "numenomics_target_ess_cli_smoke_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let model_path = dir.join("gauss.num");
        let data_path = dir.join("data.json");
        let fit_path = dir.join("fit.numfit");
        fs::write(
            &model_path,
            r"
model gauss_te[N](y: real[N]) {
    mu: real ~ normal(0.0, 5.0)
    sigma: positive ~ half_normal(2.0)
    plate i in N {
        observe y[i] ~ normal(mu, sigma)
    }
}
",
        )
        .expect("write model");
        fs::write(
            &data_path,
            r#"{"N": 6, "y": [1.9, 2.1, 2.0, 1.8, 2.2, 2.05]}"#,
        )
        .expect("write data");

        let argv: Vec<String> = [
            "sample",
            model_path.to_str().unwrap(),
            "--data",
            data_path.to_str().unwrap(),
            "--target-ess",
            "400",
            "--target-ess-mode",
            "discard-and-double",
            "--topology",
            "auto",
            "--seed",
            "42",
            "--save-fit",
            fit_path.to_str().unwrap(),
            "--json",
        ]
        .iter()
        .map(|v| (*v).to_owned())
        .collect();
        let out_str = run_cli(&argv).expect("CLI --target-ess 400 must succeed");

        let doc: Value = serde_json::from_str(&out_str).expect("parse JSON output");
        assert_eq!(doc["ok"], Value::Bool(true));
        let receipt = &doc["target_ess_receipt"];
        assert_eq!(receipt["target_ess"], json!(400));
        assert_eq!(receipt["receipt_tag"], json!("ZeroBiasPrecommitted"));
        assert_eq!(receipt["gate_passed"], json!(true));
        assert_eq!(receipt["target_reached"], json!(true));
        assert!(
            receipt["achieved_min_ess"].as_f64().unwrap_or(0.0) >= 400.0,
            "expected achieved_min_ess >= 400, got {receipt}"
        );
        assert!(
            receipt["achieved_max_rhat"].as_f64().unwrap_or(99.0) <= 1.01,
            "expected achieved_max_rhat <= 1.01, got {receipt}"
        );

        let saved_fit = NumFit::load(&fit_path).expect("reload saved .numfit");
        assert!(saved_fit.target_ess_receipt.is_some());

        let _ = fs::remove_dir_all(&dir);
    }
}
